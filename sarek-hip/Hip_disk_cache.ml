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
    toolchain it loads. Their values (or absence) are keyed. *)
let keyed_env_vars =
  [
    "HIPRTC_COMPILE_OPTIONS_APPEND";
    "HSA_OVERRIDE_GFX_VERSION";
    "ROCM_PATH";
    "HIP_PATH";
    "HIP_PLATFORM";
  ]

let keyed_env () = List.map (fun v -> (v, Sys.getenv_opt v)) keyed_env_vars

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

(** {1 Bypass} *)

(** Option prefixes that make the code object depend on files the key cannot see
    (headers, a different toolchain root): [-I...], every [-i...] form
    ([-isystem], [-iquote], [-idirafter], [-include], [-imacros]), [--include],
    and the ROCm/HIP path overrides. *)
let include_option_prefixes =
  [
    "-I";
    "-i";
    "--include";
    "--rocm-path";
    "--hip-path";
    "--rocm-device-lib-path";
  ]

let contains ~sub s =
  let n = String.length s and k = String.length sub in
  let rec scan i = i + k <= n && (String.sub s i k = sub || scan (i + 1)) in
  scan 0

(** [true] when the compilation reads files the key does not cover: an include
    option, or a source that includes a quoted or absolute header. Such a
    compilation neither reads nor writes the disk cache. *)
let bypasses ~options ~source =
  List.exists
    (fun opt ->
      List.exists (fun prefix -> has_prefix ~prefix opt) include_option_prefixes)
    options
  || contains ~sub:"#include \"" source
  || contains ~sub:"#include </" source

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
