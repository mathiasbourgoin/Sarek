(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * HIP persistent code-object cache - key, entry format and bypass rule (#481).
 *
 * hiprtc compiles every kernel from source in every process. The code object
 * it returns is stored through {!Spoc_framework_registry.Framework_cache}, the
 * on-disk store the OpenCL and Vulkan backends use, and reloaded with
 * hipModuleLoadData.
 *
 * This module is pure apart from {!file_id} (a [stat]) and {!keyed_env}
 * (environment reads): the identity of the device and of the toolchain is
 * passed in, so the key, the entry format and the [/proc/self/maps] parser are
 * testable without ROCm. [Hip_api] gathers the identity and does the HIP calls.
 ******************************************************************************)

module Cache = Spoc_framework_registry.Framework_cache

(** A library file as the key sees it. hiprtc is a thin front end: the compiler
    proper is libamd_comgr, which ships in a package of its own on some
    distributions, so both files are keyed. Size and mtime, not a content hash:
    hashing 176 MB of comgr would cost more than the compilations it saves. *)
type file_id = {size : int; mtime : float}

(** The device as the compiler sees it. [arch] is the full [gcnArchName] (e.g.
    [gfx1100], or [gfx90a:sramecc+:xnack-]): devices sharing a name or a compute
    capability can differ in it. The ordinal is not keyed, since enumeration
    order is not stable across processes. *)
type device = {
  name : string;
  arch : string;
  major : int;
  minor : int;
  integrated : bool;
}

(** The toolchain that turns source into a code object. *)
type toolchain = {
  runtime_version : int;  (** hipRuntimeGetVersion *)
  driver_version : int;  (** hipDriverGetVersion *)
  hiprtc_version : int * int;  (** hiprtcVersion, major and minor *)
  hiprtc_file : file_id;
  comgr_file : file_id;
  env : (string * string option) list;  (** {!keyed_env} *)
}

type target = {device : device; toolchain : toolchain}

(** Environment variables that change the code object hiprtc produces, or the
    toolchain it loads (found with [strings] in libhiprtc and libamd_comgr, ROCm
    7.2). Their values (or absence) are keyed. *)
let keyed_env_vars =
  [
    "HIPRTC_COMPILE_OPTIONS_APPEND";
    "HIPRTC_LINK_OPTIONS_APPEND";
    "HIP_FORCE_SPIRV_CODEOBJECT";
    "CLANG_CONFIG_PATH";
    "AMD_COMGR_USE_VFS";
    "GPU_ENABLE_WGP_MODE";
    "HSA_OVERRIDE_GFX_VERSION";
    "ROCM_PATH";
    "HIP_PATH";
    "HIP_PLATFORM";
  ]

let starts_with ~prefix s =
  String.length s >= String.length prefix
  && String.sub s 0 (String.length prefix) = prefix

(** Besides {!keyed_env_vars}, every variable present whose name starts with one
    of these is keyed too: libhiprtc embeds the whole ROCm runtime flag table
    ([GPU_ENABLE_WGP_MODE] adds [-mcumode], for one), so a hand-made list would
    miss some. A variable that does not change the code object only costs a
    miss. *)
let keyed_env_prefixes =
  ["HIPRTC_"; "HIP_"; "GPU_"; "AMD_"; "HSA_"; "ROCM_"; "CLANG_"]

(** Prefixed variables that only select devices or control logging and caching,
    so keying them would only split the cache. *)
let unkeyed_env_vars =
  [
    "HIP_VISIBLE_DEVICES";
    "GPU_DEVICE_ORDINAL";
    "AMD_LOG_LEVEL";
    "AMD_LOG_LEVEL_FILE";
    "AMD_LOG_LEVEL_SIZE";
    "AMD_LOG_MASK";
    "AMD_COMGR_CACHE";
    "AMD_COMGR_CACHE_DIR";
    "AMD_COMGR_EMIT_VERBOSE_LOGS";
    "AMD_COMGR_REDIRECT_LOGS";
  ]

(** The keyed environment of [environment] ([NAME=value] strings, as
    [Unix.environment] returns them): each of {!keyed_env_vars}, set or not,
    then every other variable with a {!keyed_env_prefixes} prefix, sorted by
    name. Pure. *)
let keyed_env_of environment =
  let pairs =
    Array.to_list environment
    |> List.filter_map (fun kv ->
        match String.index_opt kv '=' with
        | Some i ->
            Some
              ( String.sub kv 0 i,
                String.sub kv (i + 1) (String.length kv - i - 1) )
        | None -> None)
  in
  let listed = List.map (fun v -> (v, List.assoc_opt v pairs)) keyed_env_vars in
  let prefixed =
    pairs
    |> List.filter (fun (name, _) ->
        List.exists (fun prefix -> starts_with ~prefix name) keyed_env_prefixes
        && (not (List.mem name keyed_env_vars))
        && not (List.mem name unkeyed_env_vars))
    |> List.sort_uniq compare
    |> List.map (fun (name, value) -> (name, Some value))
  in
  listed @ prefixed

let keyed_env () = keyed_env_of (Unix.environment ())

(** Length-prefixed join: injective whatever the fields contain, so [["-a -b"]]
    and [["-a"; "-b"]] differ and no field can shift bytes into its neighbour.
*)
let encode fields =
  String.concat
    ""
    (List.map (fun f -> Printf.sprintf "%d:%s" (String.length f) f) fields)

let encode_file {size; mtime} = Printf.sprintf "%d/%h" size mtime

let encode_env env =
  List.concat_map
    (fun (var, value) ->
      match value with None -> [var; "unset"] | Some v -> [var; "set"; v])
    env

(** The cache key of kernel [name] compiled from [source] with the effective
    hiprtc option list [options] ({!Hip_rtc.hiprtc_options}) for [target].

    The options are passed as ONE value: {!Cache.compute_key_with_options} sorts
    its option pairs, and hiprtc resolves conflicting options by last
    occurrence, so their order is part of the input. There is no [arch]
    component: a compilation with an explicit [?arch] never uses the disk cache
    (see [Hip_api]). *)
let key (target : target) ~options ~name ~source =
  let d = target.device and t = target.toolchain in
  let dev_name =
    encode
      [
        "HIP";
        d.name;
        d.arch;
        string_of_int d.major;
        string_of_int d.minor;
        string_of_bool d.integrated;
      ]
  in
  let major, minor = t.hiprtc_version in
  let driver_version =
    encode
      ([
         string_of_int t.runtime_version;
         string_of_int t.driver_version;
         Printf.sprintf "%d.%d" major minor;
         encode_file t.hiprtc_file;
         encode_file t.comgr_file;
       ]
      @ encode_env t.env)
  in
  Cache.compute_key_with_options
    ~options:[("hiprtc_options", encode options)]
    ~dev_name
    ~driver_version
    ~name
    ~source

(** {1 Locating the loaded libraries} *)

let has_prefix ~prefix s =
  String.length s >= String.length prefix
  && String.sub s 0 (String.length prefix) = prefix

let deleted_suffix = " (deleted)"

let has_suffix ~suffix s =
  let n = String.length s and k = String.length suffix in
  n >= k && String.sub s (n - k) k = suffix

(** The path field of one [/proc/<pid>/maps] line, or [None] for an anonymous
    mapping. The path is everything after the inode column, so a path holding
    spaces is kept whole. *)
let maps_path line =
  match Scanf.sscanf line "%_s %_s %_s %_s %_s %[^\n]" (fun path -> path) with
  | path when path <> "" -> Some path
  | _ -> None
  | exception (Scanf.Scan_failure _ | End_of_file | Failure _) -> None

(** The one file mapped in [maps] whose basename starts with [prefix] (e.g.
    [libhiprtc.so], which accepts [libhiprtc.so.7.2.53211-3d9ef42] but not
    [libhiprtc-builtins.so.7]). [None] when there is no such mapping, when one
    is [(deleted)] (the file on disk is no longer the one running) or when two
    distinct files match (which one compiles is then unknown). *)
let mapped_library ~prefix maps =
  let matching =
    String.split_on_char '\n' maps
    |> List.filter_map maps_path
    |> List.filter (fun path ->
        let file =
          if has_suffix ~suffix:deleted_suffix path then
            String.sub path 0 (String.length path - String.length deleted_suffix)
          else path
        in
        has_prefix ~prefix (Filename.basename file))
    |> List.sort_uniq String.compare
  in
  match matching with
  | [path] when not (has_suffix ~suffix:deleted_suffix path) -> Some path
  | _ -> None

let hiprtc_prefix = "libhiprtc.so"

let comgr_prefix = "libamd_comgr.so"

(** Size and mtime of [path], or [None] if it cannot be [stat]ed. *)
let file_id path =
  match Unix.stat path with
  | st -> Some {size = st.Unix.st_size; mtime = st.Unix.st_mtime}
  | exception Unix.Unix_error _ -> None

(** {1 Bypass}

    The key covers the source text, not the files the compiler reads besides it.
    A compilation that may read such a file (a header, a response file, a
    toolchain directory) neither reads nor writes the disk cache. The option
    rule is an allowlist, so an option nobody thought of bypasses rather than
    risking a stale object. *)

(** Option prefixes that cannot make the compiler read a file: macros,
    optimisation and language levels, warnings, debug info, and [-f]/[-m] flags.
    A [-f]/[-m] flag whose value holds a [/] or a [.] might name a file
    ([-fprofile-use=x.prof]) and is not safe. *)
let safe_option opt =
  let starts prefix = has_prefix ~prefix opt in
  let no_path () = not (String.contains opt '/' || String.contains opt '.') in
  List.exists starts ["-D"; "-U"; "-O"; "-std="; "-W"; "-w"; "-g"]
  || ((starts "-f" || starts "-m") && no_path ())

(** Whitespace-separated words of an option string such as
    [HIPRTC_COMPILE_OPTIONS_APPEND]. *)
let words s =
  String.split_on_char
    ' '
    (String.map (function '\t' | '\n' -> ' ' | c -> c) s)
  |> List.filter (( <> ) "")

let is_space c = c = ' ' || c = '\t'

let drop_spaces s i =
  let n = String.length s in
  let rec go i = if i < n && is_space s.[i] then go (i + 1) else i in
  go i

let contains ~sub s =
  let n = String.length s and k = String.length sub in
  let rec scan i = i + k <= n && (String.sub s i k = sub || scan (i + 1)) in
  scan 0

let file_directives = ["include_next"; "include"; "import"; "embed"]

(** A preprocessor line ([#], optional blanks, then a file directive) whose
    operand is not a system header [<...>] (not an absolute [</...>] either): a
    quoted name, a macro, anything else. *)
let reads_user_file line =
  let i = drop_spaces line 0 in
  let n = String.length line in
  if i >= n || line.[i] <> '#' then false
  else
    let i = drop_spaces line (i + 1) in
    match
      List.find_opt
        (fun d ->
          let k = String.length d in
          i + k <= n && String.sub line i k = d)
        file_directives
    with
    | None -> false
    | Some d ->
        let j = drop_spaces line (i + String.length d) in
        not (j + 1 < n && line.[j] = '<' && line.[j + 1] <> '/')

(** Environment variables that add include directories behind the options. *)
let include_env_vars = ["CPATH"; "C_INCLUDE_PATH"; "CPLUS_INCLUDE_PATH"]

(** [true] when the compilation may read files the key does not cover:
    - a caller option outside {!safe_option}, or a word of
      [HIPRTC_COMPILE_OPTIONS_APPEND] in [env] outside it;
    - a non-empty [CPATH], [C_INCLUDE_PATH] or [CPLUS_INCLUDE_PATH] in [env];
    - a source line [#include], [#include_next], [#import] or [#embed] (blanks
      allowed around the [#]) whose operand is not [<...>], or any
      [__has_include]. [env] is {!keyed_env}-shaped: [(name, value)] pairs. A
      directive hidden by a comment between [#] and its name is not seen. *)
let bypasses ?(env = []) ~options ~source () =
  let value v = Option.join (List.assoc_opt v env) in
  let append =
    match value "HIPRTC_COMPILE_OPTIONS_APPEND" with
    | Some s -> words s
    | None -> []
  in
  List.exists (fun o -> not (safe_option o)) (options @ append)
  || List.exists
       (fun v -> match value v with Some s -> s <> "" | None -> false)
       include_env_vars
  || contains ~sub:"__has_include" source
  || List.exists reads_user_file (String.split_on_char '\n' source)

(** {1 Entries} *)

(** An entry is the code object prefixed by its own MD5, so a truncated or
    bit-rotted file is rejected here instead of being handed to the driver. MD5
    is for corruption, not for an adversary (the directory must be trusted, see
    {!Cache.trusted_dir}). *)
let seal code = Digest.string code ^ code

let digest_length = 16

let unseal entry =
  let length = String.length entry in
  if length <= digest_length then None
  else
    let code = String.sub entry digest_length (length - digest_length) in
    if String.equal (String.sub entry 0 digest_length) (Digest.string code) then
      Some code
    else None
