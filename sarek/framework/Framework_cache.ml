(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Framework Cache
 *
 * Provides a persistent on-disk cache for compiled kernels (SPIR-V, PTX, etc.)
 * to reduce startup time. Tracks statistics for monitoring cache effectiveness.
 * The directory is kept under a size budget, least recently used entries first.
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

let io_warned = Atomic.make false

(** Like {!warn_untrusted}, for read and write errors: at most one per process
    (the [errors] counter still counts each). *)
let warn_io fmt =
  if Atomic.compare_and_set io_warned false true then warnf fmt
  else Printf.ifprintf stderr fmt

(** Why [st], the [lstat] of the cache directory, is not acceptable: it must be
    a real directory (not a symlink), owned by [uid], not writable by group or
    others. *)
let dir_problem ~uid st =
  if st.Unix.st_kind <> Unix.S_DIR then
    Some "not a directory (or a symbolic link)"
  else if st.Unix.st_uid <> uid then Some "not owned by this user"
  else if st.Unix.st_perm land 0o022 <> 0 then
    Some "writable by group or others"
  else None

(** Why [st], the [stat] of the directory that holds the cache directory, is not
    acceptable. Whoever can write to it can rename the cache directory away and
    put another one in its place, unless the sticky bit stops them (the [/tmp]
    rule: only the owner of an entry can rename or remove it). Accepted: a
    directory owned by [uid] or by root that is either not writable by group and
    others, or sticky. A symlinked parent is followed (a symlinked [~/.cache] is
    common); only the directory it resolves to is judged. *)
let parent_problem ~uid st =
  if st.Unix.st_kind <> Unix.S_DIR then Some "parent is not a directory"
  else if st.Unix.st_uid <> uid && st.Unix.st_uid <> 0 then
    Some "parent is owned by another user"
  else if st.Unix.st_perm land 0o022 <> 0 && st.Unix.st_perm land 0o1000 = 0
  then Some "parent is writable by group or others and not sticky"
  else None

(** Why [st] is not an acceptable cache entry: a regular file owned by [uid],
    not writable by group or others. *)
let entry_problem ~uid st =
  if st.Unix.st_kind <> Unix.S_REG then Some "not a regular file"
  else if st.Unix.st_uid <> uid then Some "not owned by this user"
  else if st.Unix.st_perm land 0o022 <> 0 then
    Some "writable by group or others"
  else None

(** [true] when both stats describe the same file (device and inode). *)
let same_file a b =
  a.Unix.st_dev = b.Unix.st_dev && a.Unix.st_ino = b.Unix.st_ino

(** The problem with [dir] as a cache directory, if any, as the directory that
    failed (the cache directory or its parent) and why. May raise
    [Unix.Unix_error]. *)
let directory_problem dir =
  let uid = Unix.getuid () in
  match dir_problem ~uid (Unix.lstat dir) with
  | Some problem -> Some (dir, problem)
  | None -> (
      let parent = Filename.dirname dir in
      match parent_problem ~uid (Unix.stat parent) with
      | Some problem -> Some (parent, problem)
      | None -> None)

(** The directory entries may be read from and written to, or [None] when it
    cannot be trusted. Cached OpenCL and HIP entries are native device binaries
    that a driver loads, so a directory another user can write to would let them
    substitute code. Refused (at most one warning per process, whatever the
    cause): no [XDG_CACHE_HOME] and no [HOME] (the only fallback is the shared
    temporary directory), a cache directory that is a symlink or not a
    directory, not owned by the current user or writable by group or others, a
    parent that others could use to replace it (see {!parent_problem}), and a
    directory that cannot be created or inspected. Never raises: an unusable
    directory turns the cache off, it never fails the compilation that asked. A
    directory this module creates is mode 0o700, and so are the parents it
    creates. Once the directory and its parent pass, nobody else can swap the
    directory, so only the entries need a check at use (see {!read_entry}). *)
let trusted_dir () =
  if Sys.getenv_opt "XDG_CACHE_HOME" = None && Sys.getenv_opt "HOME" = None then begin
    warn_untrusted "no XDG_CACHE_HOME or HOME: disk cache disabled" ;
    None
  end
  else
    match
      let dir = create_cache_dir () in
      (dir, directory_problem dir)
    with
    | exception ((Unix.Unix_error _ | Sys_error _) as e) ->
        stats.errors <- stats.errors + 1 ;
        warn_untrusted
          "cache directory %s cannot be created or inspected (%s): disk cache \
           disabled"
          (cache_dir_path ())
          (Printexc.to_string e) ;
        None
    | dir, None -> Some dir
    | _, Some (failed, problem) ->
        stats.errors <- stats.errors + 1 ;
        warn_untrusted
          "%s is not trusted (%s): disk cache disabled. Fix its owner or \
           permissions (for example: chmod go-w %s) or set SAREK_DISK_CACHE=0"
          failed
          problem
          (Filename.quote failed) ;
        None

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

(** The problem with the opened entry [after], given the [lstat] [before] the
    open, if any: the {!entry_problem} rules again on what was really opened,
    and the same device and inode as before the open. *)
let opened_entry_problem ~uid ~before after =
  match entry_problem ~uid after with
  | Some _ as problem -> problem
  | None when not (same_file before after) -> Some "replaced while being opened"
  | None -> None

(** Outcome of {!read_entry}. *)
type read_outcome =
  | Found of string
  | Absent
  | Refused of string  (** the entry is not trustworthy, and why *)

(** Read the entry [filename] of a {!trusted_dir}. [lstat] first, so a symlink
    or a special file is refused without being opened; then open (no
    [O_NOFOLLOW] in OCaml's [Unix], and [O_NONBLOCK] so that a FIFO swapped in
    after the [lstat] cannot hang the open), [fstat] the descriptor, apply the
    same checks to what was really opened and require the same device and inode
    as the [lstat]: an entry swapped between check and use is refused, and the
    bytes come from the descriptor that was checked. May raise
    [Unix.Unix_error]. *)
let read_entry ~uid filename =
  match Unix.lstat filename with
  | exception Unix.Unix_error (Unix.ENOENT, _, _) -> Absent
  | before -> (
      match entry_problem ~uid before with
      | Some problem -> Refused problem
      | None -> (
          match
            Unix.openfile
              filename
              [Unix.O_RDONLY; Unix.O_CLOEXEC; Unix.O_NONBLOCK]
              0
          with
          (* Another process may evict the entry between lstat and open. *)
          | exception Unix.Unix_error (Unix.ENOENT, _, _) -> Absent
          | fd ->
              Fun.protect
                ~finally:(fun () -> Unix.close fd)
                (fun () ->
                  match opened_entry_problem ~uid ~before (Unix.fstat fd) with
                  | Some problem -> Refused problem
                  | None ->
                      Found (In_channel.input_all (Unix.in_channel_of_descr fd)))
          ))

(** Retrieve cached data by key; [None] when absent, when the cache is disabled
    (see {!enabled}), when its directory is not trusted (see {!trusted_dir}) or
    when the entry is not trustworthy (see {!read_entry}: counted in [errors],
    warned once). Raises [Framework_error (Cache_error _)] for a key
    {!valid_key} refuses, whether or not the cache is enabled. *)
let get ~key =
  check_key ~operation:"get" key ;
  if not (enabled ()) then None
  else
    match trusted_dir () with
    | None -> None
    | Some dir -> (
        let filename = Filename.concat dir key in
        match read_entry ~uid:(Unix.getuid ()) filename with
        | Found data ->
            (* Mark the entry as recently used, so that {!trim} removes it
               after the ones nobody reads. Both times at 0.0 means "now". *)
            (try Unix.utimes filename 0.0 0.0 with Unix.Unix_error _ -> ()) ;
            stats.hits <- stats.hits + 1 ;
            debugf "Cache hit: %s (%d bytes)" key (String.length data) ;
            Some data
        | Absent ->
            stats.misses <- stats.misses + 1 ;
            debugf "Cache miss: %s" key ;
            None
        | Refused problem ->
            stats.errors <- stats.errors + 1 ;
            warn_untrusted "cache entry %s refused (%s)" filename problem ;
            None
        | exception e ->
            stats.errors <- stats.errors + 1 ;
            warn_io "Cache read error for key %s: %s" key (Printexc.to_string e) ;
            None)

(** Name of an in-flight temporary file: hidden, so no key can name it. *)
let temp_prefix = ".entry"

let temp_suffix = ".tmp"

(** Create a new file in [dir] for an entry being written: exclusive creation
    ([O_EXCL] never follows a symlink and fails on an existing name), mode
    0o600, close-on-exec, random name (so concurrent writers never share one),
    retried on a name clash. Returns the path and the open descriptor. *)
let create_temp_entry dir =
  let rng = Random.State.make_self_init () in
  let rec attempt remaining =
    let path =
      Filename.concat
        dir
        (Printf.sprintf
           "%s%06x%s"
           temp_prefix
           (Random.State.bits rng land 0xffffff)
           temp_suffix)
    in
    match
      Unix.openfile
        path
        [Unix.O_WRONLY; Unix.O_CREAT; Unix.O_EXCL; Unix.O_CLOEXEC]
        0o600
    with
    | fd -> (path, fd)
    | exception Unix.Unix_error (Unix.EEXIST, _, _) when remaining > 0 ->
        attempt (remaining - 1)
  in
  attempt 100

(** Write [data] to a fresh temporary file in [dir] (see {!create_temp_entry})
    and rename it onto [filename]. The rename is atomic on a POSIX filesystem,
    so a reader opening [filename] sees one complete entry, either the previous
    one or a new one; if [filename] is a symlink, the rename replaces the link
    itself and never writes through it. *)
let write_atomically ~dir ~filename data =
  let tmp, fd = create_temp_entry dir in
  try
    let oc = Unix.out_channel_of_descr fd in
    (try
       output_string oc data ;
       close_out oc
     with e ->
       close_out_noerr oc ;
       raise e) ;
    Sys.rename tmp filename
  with e ->
    (try Sys.remove tmp with Sys_error _ -> ()) ;
    raise e

(** Size budget of the cache directory when [SAREK_DISK_CACHE_MAX_MB] is unset,
    in MiB. *)
let default_max_size_mb = 512

(** A temporary file whose last write is older than this (seconds) is taken to
    be left behind by a process killed between creating and renaming it. Age
    cannot prove that: a writer stalled for longer (a suspended process) loses
    the file too, and its {!put} then counts an error and stores nothing, so the
    next {!get} of that key is a miss. *)
let stale_temp_age = 3600.0

(** The size budget in bytes, or [None] for no limit. [SAREK_DISK_CACHE_MAX_MB]
    is a whole number of MiB. [0], and a number too large to count in bytes,
    mean no limit; a value that is not a whole number means
    {!default_max_size_mb}. Read on every store. *)
let max_size_bytes () =
  let mib = 1024 * 1024 in
  let is_digit = function '0' .. '9' -> true | _ -> false in
  match Sys.getenv_opt "SAREK_DISK_CACHE_MAX_MB" with
  | Some value when value <> "" && String.for_all is_digit value -> (
      match int_of_string_opt value with
      | Some megabytes when megabytes > 0 && megabytes <= max_int / mib ->
          Some (megabytes * mib)
      | Some _ | None -> None)
  | Some _ | None -> Some (default_max_size_mb * mib)

(** Remove [path]; [true] when it is gone, including when another process
    removed it first. *)
let remove_file path =
  match Unix.unlink path with
  | () -> true
  | exception Unix.Unix_error (Unix.ENOENT, _, _) -> true
  | exception Unix.Unix_error _ -> false

(** A regular file of the cache directory that counts against the size budget,
    as {!scan} saw it. *)
type cached_file = {
  name : string;
  size : int;
  last_used : float;  (** Modification time. *)
  dev : int;
  ino : int;
}

(** Remove stale temporary files from a {!trusted_dir} and list its entries.
    Only regular files owned by [uid] whose name is a {!valid_key} or a
    temporary file name are looked at: anything else in the directory is left
    alone. Never raises. *)
let scan ~uid dir =
  let now = Unix.gettimeofday () in
  let visit entries name =
    let path = Filename.concat dir name in
    match Unix.lstat path with
    | exception Unix.Unix_error _ -> entries
    | {Unix.st_kind = Unix.S_REG; st_uid; st_size; st_mtime; st_dev; st_ino; _}
      when st_uid = uid ->
        if
          String.starts_with ~prefix:temp_prefix name
          && String.ends_with ~suffix:temp_suffix name
        then begin
          if now -. st_mtime > stale_temp_age then ignore (remove_file path) ;
          entries
        end
        else if valid_key name then
          {
            name;
            size = st_size;
            last_used = st_mtime;
            dev = st_dev;
            ino = st_ino;
          }
          :: entries
        else entries
    | _ -> entries
  in
  match Sys.readdir dir with
  | names -> Array.fold_left visit [] names
  | exception Sys_error _ -> []

(** Remove [entry] from [dir] if the file under its name is still the one
    {!scan} saw: same device, inode and modification time. Returns how many
    bytes fewer that name now takes than [scan] counted: the size removed,
    [entry.size] when another process removed it first, 0 when it was hit since
    (or cannot be removed), and the difference in size when another file
    replaced it. Another process can still change the file between this check
    and the removal; closing that window needs a lock. *)
let evict_entry dir entry =
  let path = Filename.concat dir entry.name in
  match Unix.lstat path with
  | exception Unix.Unix_error (Unix.ENOENT, _, _) -> entry.size
  | exception Unix.Unix_error _ -> 0
  | st
    when st.Unix.st_dev = entry.dev && st.Unix.st_ino = entry.ino
         && st.Unix.st_mtime = entry.last_used ->
      if remove_file path then begin
        debugf "Cache evict: %s (%d bytes)" entry.name st.Unix.st_size ;
        st.Unix.st_size
      end
      else 0
  | st -> entry.size - st.Unix.st_size

(** Remove [entries] of [dir], least recently used first, until what is left
    fits [budget] bytes. The entry [keep] is never removed. *)
let evict ~budget ~keep dir entries =
  let step total entry =
    if total <= budget || entry.name = keep then total
    else total - evict_entry dir entry
  in
  let total = List.fold_left (fun sum e -> sum + e.size) 0 entries in
  let oldest_first =
    List.sort (fun a b -> Float.compare a.last_used b.last_used) entries
  in
  ignore (List.fold_left step total oldest_first)

(** {!scan} a {!trusted_dir}, then {!evict} down to {!max_size_bytes}. The entry
    [keep] (the one just written) stays, even when it is larger than the budget
    on its own. Never raises. Lists the whole directory, which is cheap next to
    the compilation that precedes a store. *)
let trim ~uid ~keep dir =
  let entries = scan ~uid dir in
  match max_size_bytes () with
  | None -> ()
  | Some budget -> evict ~budget ~keep dir entries

(** Store data in cache with given key; see {!write_atomically} for what a
    concurrent {!get} can observe. Then {!trim} the directory. No-op when the
    cache is disabled (see {!enabled}) or its directory is not trusted (see
    {!trusted_dir}). Raises [Framework_error (Cache_error _)] for a key
    {!valid_key} refuses, whether or not the cache is enabled; I/O errors are
    still only logged. *)
let put ~key ~data =
  check_key ~operation:"put" key ;
  if not (enabled ()) then ()
  else
    match trusted_dir () with
    | None -> ()
    | Some dir ->
        (try
           write_atomically ~dir ~filename:(Filename.concat dir key) data ;
           stats.puts <- stats.puts + 1 ;
           debugf "Cache put: %s (%d bytes)" key (String.length data)
         with e ->
           stats.errors <- stats.errors + 1 ;
           warn_io "Cache write error for key %s: %s" key (Printexc.to_string e)) ;
        (* Also after a failed write: a full disk is when trimming helps. *)
        trim ~uid:(Unix.getuid ()) ~keep:key dir
