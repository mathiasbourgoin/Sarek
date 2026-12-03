(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * HIP persistent code-object cache - identity and the cached compile (#481).
 *
 * [Hip_disk_cache] (key, entries, maps parser) and [Hip_cache_bypass] (when
 * not to use the cache) are the pure parts.
 * This module gathers the identity it keys on from the running process and
 * wraps a compile-then-load in the disk cache:
 *
 * - hit: the stored code object is loaded; hiprtc does not run;
 * - miss: hiprtc runs and, once the object has loaded, it is stored;
 * - a stored object that fails to load or to resolve the kernel (corrupt,
 *   another ISA, another kernel) costs one compilation and is overwritten;
 * - [SAREK_DISK_CACHE=0], the include rule, an untrusted directory or an
 *   identity that cannot be read: hiprtc runs and the disk is not used.
 *
 * Every failure of the cache itself is a miss: the cache is an optimisation
 * and never turns a working compilation into an error.
 ******************************************************************************)

open Ctypes
module D = Hip_disk_cache
module Cache = Spoc_framework_registry.Framework_cache

(** The device fields the key needs that [Hip_api.Device.t] already holds;
    [gcnArchName] is read here. *)
type device = {
  ordinal : int;
  name : string;
  major : int;
  minor : int;
  integrated : bool;
}

(** {1 gcnArchName}

    [hipDeviceProp_tR0600] layout, measured with [offsetof] against ROCm 7.2.4's
    [hip_runtime_api.h]: [name] at 0 (256 bytes), [gcnArchName] at 1160 (256
    bytes), struct size 1472. The buffer is larger than the struct so a runtime
    with a longer struct cannot write past it, and the offsets are checked at
    run time: the name read at 0 must be the one [hipDeviceGetName] returned and
    the arch must look like [gfx<hex>], or there is no identity and the disk
    cache is off. *)

let props_buffer_size = 4096

let name_offset = 0

let arch_offset = 1160

let field_length = 256

let c_string buf ~offset =
  let raw = string_from_ptr (buf +@ offset) ~length:field_length in
  match String.index_opt raw '\000' with
  | Some n -> String.sub raw 0 n
  | None -> raw

let is_hex c = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')

(** [gfx] then at least one hex digit, then the end or a [:] feature list. *)
let plausible_arch arch =
  let n = String.length arch in
  let rec digits i =
    if i = n then i > 3
    else if is_hex arch.[i] then digits (i + 1)
    else i > 3 && arch.[i] = ':'
  in
  n > 3 && String.sub arch 0 3 = "gfx" && digits 3

let read_arch (device : device) =
  let buf = allocate_n char ~count:props_buffer_size in
  match Hip_bindings.hipGetDevicePropertiesR0600 buf device.ordinal with
  | Hip_types.HIP_SUCCESS ->
      let name = c_string buf ~offset:name_offset in
      let arch = c_string buf ~offset:arch_offset in
      if String.equal name device.name && plausible_arch arch then Some arch
      else None
  | _ -> None

(** {1 Toolchain} *)

let read_int f =
  let v = allocate int 0 in
  match f v with Hip_types.HIP_SUCCESS -> Some !@v | _ -> None

let read_maps () =
  try Some (In_channel.with_open_bin "/proc/self/maps" In_channel.input_all)
  with Sys_error _ -> None

let mapped_file ~prefix maps =
  Option.bind (D.mapped_library ~prefix maps) D.file_id

(* hiprtc loads libamd_comgr when it first compiles, so before the first
   compilation of the process comgr may not be mapped yet. Loading it by the
   soname hiprtc uses maps the file hiprtc will use (the loader shares one copy
   per soname). The handle is kept for the life of the process. The soname
   follows hiprtc's major version (ROCm 6 links comgr 2, ROCm 7 comgr 3):
   loading another major would key a file hiprtc never uses. *)
let comgr_soname ~hiprtc_major =
  match hiprtc_major with
  | 6 -> Some "libamd_comgr.so.2"
  | 7 -> Some "libamd_comgr.so.3"
  | _ -> None

let comgr_handle : Dl.library option ref = ref None

let load_comgr ~hiprtc_major =
  match comgr_soname ~hiprtc_major with
  | None -> ()
  | Some soname -> (
      match Dl.dlopen ~filename:soname ~flags:[Dl.RTLD_LAZY] with
      | lib -> comgr_handle := Some lib
      | exception Dl.DL_error _ -> ())

let library_files ~hiprtc_major =
  let ( let* ) = Option.bind in
  let* maps = read_maps () in
  let* hiprtc = mapped_file ~prefix:D.hiprtc_prefix maps in
  let comgr =
    match mapped_file ~prefix:D.comgr_prefix maps with
    | Some _ as found -> found
    | None ->
        load_comgr ~hiprtc_major ;
        Option.bind (read_maps ()) (mapped_file ~prefix:D.comgr_prefix)
  in
  let* comgr in
  Some (hiprtc, comgr)

(** The toolchain without the environment (read on every key, since a test or a
    wrapper may change it), or [None] when any part cannot be read. May raise (a
    binding missing from an older runtime raises [Dl.DL_error]); see
    {!toolchain}. *)
let read_toolchain () =
  let ( let* ) = Option.bind in
  if not (Hip_rtc.is_available ()) then None
  else
    let* runtime_version = read_int Hip_bindings.hipRuntimeGetVersion in
    let* driver_version = read_int Hip_bindings.hipDriverGetVersion in
    let hiprtc_version = Hip_rtc.version () in
    let* hiprtc_file, comgr_file =
      library_files ~hiprtc_major:(fst hiprtc_version)
    in
    Some
      {
        D.runtime_version;
        driver_version;
        hiprtc_version;
        hiprtc_file;
        comgr_file;
        env = [];
      }

(** Exceptions the cache absorbs, as a miss: everything but resource exhaustion
    and an interrupt. *)
let recoverable = function
  | Out_of_memory | Stack_overflow | Sys.Break -> false
  | _ -> true

(** {1 Memoised identity}

    Read once per process (per device for the arch) under one lock: several
    domains may compile at once, and a bare [Lazy] raises when forced
    concurrently. A read that raises is memoised as no identity. *)

let lock = Mutex.create ()

let toolchain_memo : D.toolchain option option ref = ref None

let arch_memo : (int, string option) Hashtbl.t = Hashtbl.create 4

let unknown_logged = Atomic.make false

let log_unknown what =
  if Atomic.compare_and_set unknown_logged false true then
    Spoc_core.Log.debugf
      Spoc_core.Log.Device
      "HIP code-object disk cache not used: %s cannot be read"
      what

let toolchain () =
  Mutex.protect lock (fun () ->
      match !toolchain_memo with
      | Some t -> t
      | None ->
          let t = try read_toolchain () with e when recoverable e -> None in
          toolchain_memo := Some t ;
          t)

let arch (device : device) =
  Mutex.protect lock (fun () ->
      match Hashtbl.find_opt arch_memo device.ordinal with
      | Some a -> a
      | None ->
          let a = try read_arch device with e when recoverable e -> None in
          Hashtbl.replace arch_memo device.ordinal a ;
          a)

let target (device : device) ~env =
  match (toolchain (), arch device) with
  | None, _ ->
      log_unknown
        "the toolchain identity (versions, libhiprtc, libamd_comgr), for the \
         whole process" ;
      None
  | _, None ->
      log_unknown
        (Printf.sprintf "the gcnArchName of HIP device %d" device.ordinal) ;
      None
  | Some toolchain, Some arch ->
      Some
        {
          D.device =
            {
              name = device.name;
              arch;
              major = device.major;
              minor = device.minor;
              integrated = device.integrated;
            };
          toolchain = {toolchain with env};
        }

(** {1 Cached compile} *)

let bypass_logged = Atomic.make false

let log_bypass reason =
  if Atomic.compare_and_set bypass_logged false true then
    Spoc_core.Log.debugf
      Spoc_core.Log.Device
      "HIP code-object disk cache bypassed (first case in this process): %s"
      reason

(** The disk-cache key of this compilation, or [None] when the disk cache is not
    used for it: [SAREK_DISK_CACHE=0] (checked before any identity work), the
    bypass rule ({!Hip_cache_bypass.bypasses}), or an identity that cannot be
    read. [options] are the caller's; the key is computed on the effective list.
    Never raises. *)
let key (device : device) ~name ~source ~options =
  if not (Cache.enabled ()) then None
  else
    let env = D.keyed_env () in
    let bypass_env =
      List.map (fun v -> (v, Sys.getenv_opt v)) Hip_cache_bypass.bypass_env_vars
    in
    match
      Hip_cache_bypass.bypass_reason ~env:(env @ bypass_env) ~options ~source ()
    with
    | Some reason ->
        log_bypass reason ;
        None
    | None -> (
        try
          Option.map
            (fun target ->
              D.key
                target
                ~options:(Hip_rtc.hiprtc_options options)
                ~name
                ~source)
            (target device ~env)
        with e when recoverable e -> None)

let lookup ~key =
  match Cache.get ~key with
  | Some entry -> D.unseal entry
  | None -> None
  | exception e when recoverable e -> None

let store ~key code =
  try Cache.put ~key ~data:(D.seal code) with e when recoverable e -> ()

(** [code_object device ~name ~source ~options ~compile ~load]: [load] the code
    object for this compilation, from the disk cache when it holds one, else
    from [compile ()]. A stored object whose [load] raises is replaced by a
    fresh compilation (once); an exception from [compile], or from [load] on a
    freshly compiled object, propagates as without the cache. [load] must
    release whatever it acquired before raising. *)
let code_object (device : device) ~name ~source ~options ~compile ~load =
  match key device ~name ~source ~options with
  | None -> load (compile ())
  | Some key -> (
      let compile_and_store () =
        let code = compile () in
        let loaded = load code in
        store ~key code ;
        loaded
      in
      match lookup ~key with
      | None -> compile_and_store ()
      | Some code -> (
          match load code with
          | loaded -> loaded
          | exception e when recoverable e ->
              Spoc_core.Log.debugf
                Spoc_core.Log.Kernel
                "HIP disk cache: stored code object for %s rejected (%s); \
                 recompiling"
                name
                (Printexc.to_string e) ;
              compile_and_store ()))
