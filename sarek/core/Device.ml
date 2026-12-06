(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Sarek Runtime - Unified Device Abstraction
 *
 * Provides a unified view of all available compute devices across backends.
 * Queries registered plugins and presents a single array of devices.
 ******************************************************************************)

open Spoc_framework
open Spoc_framework_registry

(** Device type from SDK *)
type t = Spoc_framework.Device_type.t = {
  id : int;
  backend_id : int;
  name : string;
  framework : string;
  capabilities : Framework_sig.capabilities;
}

(** Device initialization state *)
let devices : t array ref = ref [||]

let initialized = ref false

(** Resolve a requested framework name to registered backend names. An exact
    name matches itself; a family name ("CUDA") matches every backend registered
    as "<family>/<variant>" ("CUDA/PTX", "CUDA/C"), highest priority first.
    Keeps callers written against the historical family names working after the
    plugin split. *)
let resolve_framework fw_name =
  let all = Framework_registry.all_backend_names () in
  if List.mem fw_name all then [fw_name]
  else List.filter (String.starts_with ~prefix:(fw_name ^ "/")) all

(** Framework families enumerated by {!init} when no list is given, in
    enumeration (and therefore global id) order. Names that no linked backend
    registered are skipped. [Runtime.init_device] and [Runtime.all_devices] use
    the same default by not passing a list.

    WebGPU is deliberately absent (#600): its native backend is an inert stub
    whose [is_available ()] is always false, so it never registers and listing
    it would change nothing. The browser runtime ([sarek-web]) does not go
    through this registry. Add "WebGPU" after "Metal" once a native WebGPU
    backend with real devices exists, and teach [is_gpu] about it. *)
let default_frameworks =
  ["CUDA"; "HIP"; "OpenCL"; "Vulkan"; "Metal"; "Native"; "Interpreter"]

(** Initialize all available backends and enumerate devices *)
let init ?(frameworks = default_frameworks) () =
  if !initialized then !devices
  else begin
    let all_devices = ref [] in
    let global_id = ref 0 in
    let seen = Hashtbl.create 8 in

    frameworks
    |> List.concat_map (fun fw_name ->
        match resolve_framework fw_name with
        | [] ->
            Log.debugf Log.Device "Framework %s: not registered" fw_name ;
            []
        | names -> names)
    |> List.filter (fun fw_name ->
        if Hashtbl.mem seen fw_name then false
        else begin
          Hashtbl.add seen fw_name () ;
          true
        end)
    |> List.iter (fun fw_name ->
        match Framework_registry.find_backend fw_name with
        | None -> Log.debugf Log.Device "Framework %s: not registered" fw_name
        | Some (module B : Framework_sig.BACKEND) ->
            if B.is_available () then begin
              try
                B.Device.init () ;
                let count = B.Device.count () in
                Log.debugf Log.Device "Framework %s: %d device(s)" fw_name count ;
                for i = 0 to count - 1 do
                  let dev = B.Device.get i in
                  let device =
                    {
                      id = !global_id;
                      backend_id = i;
                      name = B.Device.name dev;
                      framework = B.name;
                      capabilities = B.Device.capabilities dev;
                    }
                  in
                  Log.debugf
                    Log.Device
                    "  [%d] %s (%s)"
                    !global_id
                    device.name
                    fw_name ;
                  all_devices := device :: !all_devices ;
                  incr global_id
                done
              with e ->
                Log.debugf
                  Log.Device
                  "Framework %s: init failed (%s)"
                  fw_name
                  (Printexc.to_string e)
            end
            else Log.debugf Log.Device "Framework %s: not available" fw_name) ;

    devices := Array.of_list (List.rev !all_devices) ;
    initialized := true ;
    !devices
  end

(** Get all initialized devices *)
let all () = if not !initialized then init () else !devices

(** Get device count *)
let count () = Array.length (all ())

(** Get device by global ID *)
let get id =
  let devs = all () in
  if id >= 0 && id < Array.length devs then Some devs.(id) else None

(** Get first available device (if any) *)
let first () =
  let devs = all () in
  if Array.length devs > 0 then Some devs.(0) else None

(** Filter devices by framework *)
let by_framework framework =
  all () |> Array.to_list
  |> List.filter (fun d -> d.framework = framework)
  |> Array.of_list

(** Filter devices by capability *)
let with_fp64 () =
  all () |> Array.to_list
  |> List.filter (fun d ->
      List.mem
        Sarek_ir_analysis.Float64
        d.capabilities.Framework_sig.device_features)
  |> Array.of_list

(** CUDA backends register as "CUDA/PTX" and "CUDA/C"; match the family name or
    its slash-separated variants (not arbitrary "CUDA*" names). *)
let is_cuda_framework framework =
  framework = "CUDA" || String.starts_with ~prefix:"CUDA/" framework

(** {2 Type Predicates} *)

let is_cuda d = is_cuda_framework d.framework

let is_opencl d = d.framework = "OpenCL"

let is_native d = d.framework = "Native"

let is_cpu d = d.capabilities.is_cpu || is_native d

let is_gpu d =
  (is_cuda d || is_opencl d || d.framework = "Vulkan" || d.framework = "HIP"
 || d.framework = "Metal")
  && not (is_cpu d)

(** Pick among [devices] the first CUDA device, else the first OpenCL device,
    else the first device in the array. *)
let pick_by_framework_order devices =
  match Array.find_opt (fun d -> is_cuda_framework d.framework) devices with
  | Some d -> Some d
  | None -> (
      match Array.find_opt (fun d -> d.framework = "OpenCL") devices with
      | Some d -> Some d
      | None -> if Array.length devices > 0 then Some devices.(0) else None)

(** The best of [devices]: among the GPUs ([is_gpu]), the first CUDA device,
    else the first OpenCL device, else the first GPU in array order; when there
    is no GPU, the same rule over every device (a CPU OpenCL runtime, then the
    first device). A CPU OpenCL runtime (pocl, for example) therefore never
    hides a HIP, Vulkan or Metal GPU (#600). [None] on an empty array. *)
let best_of devices =
  match
    pick_by_framework_order
      (Array.of_list (List.filter is_gpu (Array.to_list devices)))
  with
  | Some d -> Some d
  | None -> pick_by_framework_order devices

(** Get the best device: see {!best_of}. *)
let best () = best_of (all ())

(** Reset initialization state (for testing).

    Retires the global id space, so every cache keyed on it must be dropped in
    the same breath. [init] restarts [global_id] at 0 over whichever frameworks
    it is handed, so the same id routinely denotes a DIFFERENT physical device
    after a reset: with [~frameworks:["OpenCL"]] then
    [~frameworks:["Native"; "OpenCL"]], the single Native device shifts OpenCL
    down one and id 1 moves from the second OpenCL device to the first. A
    surviving entry keyed on id 1 is then served to the wrong device, silently —
    a compiled kernel carries no device check — which is exactly the aliasing
    class this cache was keyed by device to prevent.

    Only [Sarek.Runtime]'s outer memo is affected: it keys on the global
    [Device.t.id], while every per-backend cache keys on its own backend-local
    device index, which a reset does not perturb. So the notification here is
    enough, and it releases nothing — the listeners drop memoization only (see
    {!Spoc_framework.Cache_hooks}), so unlike [Kernel.clear_cache] this cannot
    invalidate a handle a caller still holds. *)
let reset () =
  Spoc_framework.Cache_hooks.notify_clear_all () ;
  devices := [||] ;
  initialized := false

(** Pretty-print device info *)
let to_string d =
  Printf.sprintf
    "[%d] %s (%s) - %s, %.1f GB, %d MPs"
    d.id
    d.name
    d.framework
    (let major, minor = d.capabilities.compute_capability in
     if major > 0 then Printf.sprintf "SM %d.%d" major minor else d.framework)
    (Int64.to_float d.capabilities.total_global_mem
    /. (1024.0 *. 1024.0 *. 1024.0))
    d.capabilities.multiprocessor_count

(** Print all devices *)
let print_all () = all () |> Array.iter (fun d -> print_endline (to_string d))

(** {1 Phase 4: Extended Device Queries} *)

(** {2 Capability Queries} *)

(* Derived from [device_features] rather than stored beside it, so the list
   stays the single source of truth (#142). The predecessor of this accessor
   read a [supports_fp64] bool that had no int64 counterpart, which is how an
   int64 kernel reached a device that had never enabled shaderInt64. *)
let provides d f = List.mem f d.capabilities.Framework_sig.device_features

let allows_fp64 d = provides d Sarek_ir_analysis.Float64

let allows_int64 d = provides d Sarek_ir_analysis.Int64

let allows_fp16 d = provides d Sarek_ir_analysis.Float16

let supports_atomics d = d.capabilities.supports_atomics

let compute_capability d = d.capabilities.compute_capability

let warp_size d = d.capabilities.warp_size

let max_threads_per_block d = d.capabilities.max_threads_per_block

let max_block_dims d = d.capabilities.max_block_dims

let max_grid_dims d = d.capabilities.max_grid_dims

let shared_mem_per_block d = d.capabilities.shared_mem_per_block

let total_memory d = d.capabilities.total_global_mem

let multiprocessor_count d = d.capabilities.multiprocessor_count

let clock_rate_khz d = d.capabilities.clock_rate_khz

let max_registers_per_block d = d.capabilities.max_registers_per_block

(** {2 Finders} *)

let find_cuda devices = Array.find_opt is_cuda devices

let find_opencl devices = Array.find_opt is_opencl devices

let find_native devices = Array.find_opt is_native devices

let find_by_name devices name = Array.find_opt (fun d -> d.name = name) devices

let find_by_id devices id = Array.find_opt (fun d -> d.id = id) devices

(** {2 Filters} *)

let filter_cuda () =
  all () |> Array.to_list |> List.filter is_cuda |> Array.of_list

let filter_opencl () = by_framework "OpenCL"

let filter_native () = by_framework "Native"

let with_atomics () =
  all () |> Array.to_list |> List.filter supports_atomics |> Array.of_list

let with_min_memory min_bytes =
  all () |> Array.to_list
  |> List.filter (fun d -> d.capabilities.total_global_mem >= min_bytes)
  |> Array.of_list

let with_compute_capability ~major ~minor =
  all () |> Array.to_list
  |> List.filter (fun d ->
      let maj, min = d.capabilities.compute_capability in
      maj > major || (maj = major && min >= minor))
  |> Array.of_list

(** {2 Runtime Memory Query} *)

(** Query current free memory on device (if supported by backend) *)
let free_memory d : int64 option =
  match Framework_registry.find_backend d.framework with
  | None -> None
  | Some (module B : Framework_sig.BACKEND) ->
      (* Note: Would need to extend BACKEND to support this *)
      (* For now, return None - backends can override *)
      Some d.capabilities.total_global_mem (* Placeholder *)

(** {2 Synchronization} *)

(* Hooks around a whole-device synchronisation, for layers above [Device]
   that track stream-ordered work ([Transfer] marks its keep-alive ledger
   before the sync and releases up to the marks after), so that every
   whole-device sync, whichever module the caller went through, tells them
   what has completed. *)
let sync_hooks_lock = Mutex.create ()

let sync_hooks : (t -> unit -> unit) list ref = ref []

(** [on_synchronize h] registers [h]. {!synchronize} calls [h d] before the
    backend's whole-device synchronisation of [d] (after deferred launches have
    been issued) and the function it returns after the backend returns.
    Everything enqueued on any stream of [d] before [h d] was called has then
    completed; work enqueued later, by another domain, may not have. Hooks run
    in registration order, outside any lock of this module. *)
let on_synchronize (h : t -> unit -> unit) : unit =
  Mutex.protect sync_hooks_lock (fun () -> sync_hooks := !sync_hooks @ [h])

(** [on_synchronized f] registers [f], called as [f d] after {!synchronize} has
    returned from the backend's whole-device synchronisation of [d]. Listeners
    run oldest-registered first, like every {!on_synchronize} hook. *)
let on_synchronized (f : t -> unit) : unit = on_synchronize (fun d () -> f d)

(** Wait for every operation enqueued on any stream of [d] (the backend's device
    sync covers all of them), running the {!on_synchronize} hooks around the
    wait. *)
let synchronize d =
  Spoc_framework.Launch_hooks.flush_pending () ;
  match Framework_registry.find_backend d.framework with
  | None -> failwith ("Unknown framework: " ^ d.framework)
  | Some (module B : Framework_sig.BACKEND) ->
      let backend_dev = B.Device.get d.backend_id in
      let hooks = Mutex.protect sync_hooks_lock (fun () -> !sync_hooks) in
      let after = List.map (fun h -> h d) hooks in
      B.Device.synchronize backend_dev ;
      List.iter (fun k -> k ()) after

let set_current d =
  match Framework_registry.find_backend d.framework with
  | None -> failwith ("Unknown framework: " ^ d.framework)
  | Some (module B : Framework_sig.BACKEND) ->
      let backend_dev = B.Device.get d.backend_id in
      B.Device.set_current backend_dev
