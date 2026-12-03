(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Framework Cache
 *
 * Provides a persistent on-disk cache for compiled kernels (SPIR-V, PTX, etc.)
 * to reduce startup time. Tracks statistics for monitoring cache effectiveness.
 ******************************************************************************)

(** Enable debug logging via environment variable *)
let debug_enabled =
  try
    let dbg = Sys.getenv "SAREK_DEBUG" in
    dbg = "all" || String.split_on_char ',' dbg |> List.mem "device"
  with Not_found -> false

let debugf fmt =
  if debug_enabled then Printf.eprintf ("[Cache] " ^^ fmt ^^ "\n%!")
  else Printf.ifprintf stderr fmt

let warnf fmt = Printf.eprintf ("[Cache] WARNING: " ^^ fmt ^^ "\n%!")

(** Cache statistics *)
type stats = {
  mutable hits : int;  (** Successful cache lookups *)
  mutable misses : int;  (** Failed cache lookups *)
  mutable puts : int;  (** Cache writes *)
  mutable errors : int;  (** I/O errors *)
}

let stats = {hits = 0; misses = 0; puts = 0; errors = 0}

(** Get current cache statistics *)
let get_stats () =
  {
    hits = stats.hits;
    misses = stats.misses;
    puts = stats.puts;
    errors = stats.errors;
  }

(** Reset statistics *)
let reset_stats () =
  stats.hits <- 0 ;
  stats.misses <- 0 ;
  stats.puts <- 0 ;
  stats.errors <- 0

(** Calculate hit rate (0.0 - 1.0) *)
let hit_rate () =
  let total = stats.hits + stats.misses in
  if total = 0 then 0.0 else float_of_int stats.hits /. float_of_int total

(** Print statistics to stdout *)
let print_stats () =
  let total = stats.hits + stats.misses in
  Printf.printf "Cache Statistics:\n" ;
  Printf.printf "  Hits:   %d\n" stats.hits ;
  Printf.printf "  Misses: %d\n" stats.misses ;
  Printf.printf "  Puts:   %d\n" stats.puts ;
  Printf.printf "  Errors: %d\n" stats.errors ;
  if total > 0 then Printf.printf "  Hit rate: %.1f%%\n" (hit_rate () *. 100.0)

let cache_dir_name = "spoc"

(** The on-disk cache is on unless [SAREK_DISK_CACHE=0] (exactly the string
    [0]). When off, {!get} reports a miss without touching the disk or the
    statistics and {!put} writes nothing (an invalid key is still refused and
    counted, see {!check_key}). Read on every call so a test or a wrapper script
    can flip it per process. *)
let enabled () = Sys.getenv_opt "SAREK_DISK_CACHE" <> Some "0"

(** The cache directory: [spoc] under [$XDG_CACHE_HOME], else under
    [$HOME/.cache], else under the temporary directory. *)
let cache_dir_path () =
  let base_dir =
    match Sys.getenv_opt "XDG_CACHE_HOME" with
    | Some dir -> dir
    | None -> (
        match Sys.getenv_opt "HOME" with
        | Some home -> Filename.concat home ".cache"
        | None -> Filename.get_temp_dir_name ())
  in
  Filename.concat base_dir cache_dir_name

(** Create [dir] and every missing parent, mode 0o700 (the mode the XDG base
    directory specification gives a directory it has to create). A directory
    that exists, or that another process creates meanwhile, is left as it is.
    Raises [Unix.Unix_error] when one cannot be created. *)
let rec mkdir_p dir =
  if not (Sys.file_exists dir) then begin
    let parent = Filename.dirname dir in
    if parent <> dir then mkdir_p parent ;
    try Unix.mkdir dir 0o700 with Unix.Unix_error (Unix.EEXIST, _, _) -> ()
  end

let create_cache_dir () =
  let dir = cache_dir_path () in
  if not (Sys.file_exists dir) then begin
    debugf "Creating cache directory: %s" dir ;
    mkdir_p dir
  end ;
  dir

(** Get the cache directory, creating it and any missing parent (a fresh account
    or container may have no [~/.cache] yet). Raises
    [Framework_error (Cache_error _)] when it cannot be created. *)
let get_cache_dir () =
  try create_cache_dir ()
  with e ->
    warnf "Failed to create cache directory: %s" (Printexc.to_string e) ;
    Framework_error.raise_error
      (Cache_error {operation = "get_cache_dir"; reason = Printexc.to_string e})

let untrusted_warned = Atomic.make false

let warn_untrusted fmt =
  if Atomic.compare_and_set untrusted_warned false true then warnf fmt
  else Printf.ifprintf stderr fmt

(** The directory entries may be read from and written to, or [None] when it
    cannot be trusted. Cached OpenCL entries are native device binaries that a
    driver loads, so a directory another user can write to would let them
    substitute code. Refused (at most one warning per process, whatever the
    cause): no [XDG_CACHE_HOME] and no [HOME] (the only fallback is the shared
    temporary directory), a directory not owned by the current user, a directory
    writable by group or others, and a directory that cannot be created or
    stat'ed. Never raises: an unusable directory turns the cache off, it never
    fails the compilation that asked. A directory this module creates is mode
    0o700, and so are the parents it creates. *)
let trusted_dir () =
  if Sys.getenv_opt "XDG_CACHE_HOME" = None && Sys.getenv_opt "HOME" = None then begin
    warn_untrusted "no XDG_CACHE_HOME or HOME: disk cache disabled" ;
    None
  end
  else
    match
      let dir = create_cache_dir () in
      (dir, Unix.stat dir)
    with
    | exception ((Unix.Unix_error _ | Sys_error _) as e) ->
        stats.errors <- stats.errors + 1 ;
        warn_untrusted
          "cache directory %s cannot be created or stat'ed (%s): disk cache \
           disabled"
          (cache_dir_path ())
          (Printexc.to_string e) ;
        None
    | dir, st ->
        if
          st.Unix.st_kind = Unix.S_DIR
          && st.Unix.st_uid = Unix.getuid ()
          && st.Unix.st_perm land 0o022 = 0
        then Some dir
        else begin
          warn_untrusted
            "cache directory %s is not owned by this user or is writable by \
             others: disk cache disabled"
            dir ;
          None
        end

(** On-disk key schema version. Bump this whenever the key inputs change so
    stale entries written under an older schema can never mis-hit - they simply
    become unreachable orphans (safe: just re-computed and rewritten under the
    new key). v2 adds the kernel/entry name to the digest (v1 keys omitted it,
    so two kernels sharing one source string collided). *)
let key_schema_version = "v2"

(** Compute cache key from device, driver, kernel/entry name, and source.

    [name] (the kernel/entry-point name) must be included: a single source
    string may define more than one kernel, and without the name in the key a
    second kernel compiled from the same source would return the first kernel's
    cached SPIR-V. The device identity is deliberately the device NAME + driver
    version (not an enumeration-order ordinal) so the key stays stable across
    process restarts where device enumeration order is not guaranteed.

    Delegates to {!Compile_cache.make_key} for the name/source component so this
    on-disk cache uses the same collision-resistant, digest-per-field join as
    every backend's in-memory compile cache. [dev_name] and [driver_version] are
    digested independently before being combined into the single [device]
    component [make_key] expects, so a value containing [':'] in either field
    can never shift bytes between them (the same class of bug
    [key_schema_version] concatenation used to have). The [key_schema_version]
    prefix is preserved as an outer wrapper around the digest so schema bumps
    still invalidate stale on-disk entries.

    This is {!compute_key} for a backend whose binary also depends on a
    build-option string (OpenCL): [options] is forwarded to
    {!Compile_cache.make_key}, so a different option set can never hit an entry
    built under another. *)
let compute_key_with_options ~options ~dev_name ~driver_version ~name ~source =
  let device =
    Printf.sprintf
      "%s:%s"
      (Digest.to_hex (Digest.string dev_name))
      (Digest.to_hex (Digest.string driver_version))
  in
  let inner_key =
    Spoc_framework.Compile_cache.make_key ~options ~device ~name ~source ()
  in
  let key = Printf.sprintf "%s:%s" key_schema_version inner_key in
  debugf
    "Cache key: %s (dev=%s, driver=%s, name=%s)"
    key
    dev_name
    driver_version
    name ;
  key

(** {!compute_key_with_options} for a backend with no build options. *)
let compute_key = compute_key_with_options ~options:[]

(** Longest key {!get} and {!put} accept. A {!compute_key} key is 134 bytes; the
    bound keeps every entry name well under the usual 255-byte limit of a file
    name. *)
let max_key_length = 200

let key_char = function
  | 'a' .. 'z' | 'A' .. 'Z' | '0' .. '9' | '_' | '-' | '.' | ':' -> true
  | _ -> false

(** A key names a file directly inside the cache directory, so it must not be
    able to name anything else. Accepted: 1 to {!max_key_length} bytes from
    [A-Z a-z 0-9 _ - . :], not starting with ['.']. That excludes a separator
    (['/'], ['\\']), NUL, [".."], ["."] and the hidden names of in-flight
    temporary files (see {!write_atomically}). Every key {!compute_key} returns
    is valid. *)
let valid_key key =
  let length = String.length key in
  length > 0 && length <= max_key_length
  && key.[0] <> '.'
  && String.for_all key_char key

(** Raise [Framework_error (Cache_error _)] for a key {!valid_key} refuses,
    counting it in [errors]. Such a key is a caller error, never a cache miss:
    reporting it as a miss would hide a key built from the wrong value. *)
let check_key ~operation key =
  if not (valid_key key) then begin
    stats.errors <- stats.errors + 1 ;
    Framework_error.raise_error
      (Cache_error
         {
           operation;
           reason =
             Printf.sprintf
               "invalid cache key %S%s (expected 1-%d bytes of \
                [A-Za-z0-9_.:-], not starting with '.')"
               (if String.length key > 64 then String.sub key 0 64 else key)
               (if String.length key > 64 then "..." else "")
               max_key_length;
         })
  end

(** Retrieve cached data by key; [None] when absent, when the cache is disabled
    (see {!enabled}) or when its directory is not trusted (see {!trusted_dir}).
    Raises [Framework_error (Cache_error _)] for a key {!valid_key} refuses,
    whether or not the cache is enabled. *)
let get ~key =
  check_key ~operation:"get" key ;
  if not (enabled ()) then None
  else
    match trusted_dir () with
    | None -> None
    | Some dir ->
        let filename = Filename.concat dir key in
        if Sys.file_exists filename then begin
          try
            let data = In_channel.with_open_bin filename In_channel.input_all in
            stats.hits <- stats.hits + 1 ;
            debugf "Cache hit: %s (%d bytes)" key (String.length data) ;
            Some data
          with e ->
            stats.errors <- stats.errors + 1 ;
            warnf "Cache read error for key %s: %s" key (Printexc.to_string e) ;
            None
        end
        else begin
          stats.misses <- stats.misses + 1 ;
          debugf "Cache miss: %s" key ;
          None
        end

(** Write [data] to a fresh temporary file in [dir] and rename it onto
    [filename]. The temporary name is unique per call ([Filename.temp_file]:
    exclusive creation, random suffix), so concurrent writers (threads, domains
    or processes) never share a file; the rename is atomic on a POSIX
    filesystem, so a reader opening [filename] sees one complete entry, either
    the previous one or a new one. *)
let write_atomically ~dir ~filename data =
  let tmp = Filename.temp_file ~temp_dir:dir ".entry" ".tmp" in
  try
    Out_channel.with_open_bin tmp (fun oc -> output_string oc data) ;
    Sys.rename tmp filename
  with e ->
    (try Sys.remove tmp with Sys_error _ -> ()) ;
    raise e

(** Store data in cache with given key; see {!write_atomically} for what a
    concurrent {!get} can observe. No-op when the cache is disabled (see
    {!enabled}) or its directory is not trusted (see {!trusted_dir}). Raises
    [Framework_error (Cache_error _)] for a key {!valid_key} refuses, whether or
    not the cache is enabled; I/O errors are still only logged. *)
let put ~key ~data =
  check_key ~operation:"put" key ;
  if not (enabled ()) then ()
  else
    match trusted_dir () with
    | None -> ()
    | Some dir -> (
        try
          write_atomically ~dir ~filename:(Filename.concat dir key) data ;
          stats.puts <- stats.puts + 1 ;
          debugf "Cache put: %s (%d bytes)" key (String.length data)
        with e ->
          stats.errors <- stats.errors + 1 ;
          warnf "Cache write error for key %s: %s" key (Printexc.to_string e))
