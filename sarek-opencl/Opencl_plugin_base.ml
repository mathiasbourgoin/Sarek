(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * OpenCL Plugin - Framework Implementation
 *
 * Implements the Framework_sig.S interface for OpenCL devices.
 * This plugin is auto-registered when loaded.
 ******************************************************************************)

[@@@warning "-69"]

open Spoc_framework

(** TEST-ONLY hooks and counters. Production behaviour never depends on them;
    the library only increments the counters. *)
module For_testing = struct
  (** When [true], [alloc_host_ptr] also accepts non-CPU devices, so the
      CL_MEM_USE_HOST_PTR synchronisation paths can be exercised on a GPU.
      Test-only: it breaks the production assumption "a host-pointer buffer
      implies a CPU device implies no launch deferral" (Execute.ml,
      [defers_device]). *)
  let host_ptr_on_any_device = ref false

  (** Number of host-pointer buffer releases that finished the device's queue
      first (see [Memory.free]). Set by the library; read by tests. *)
  let host_ptr_release_finishes = Atomic.make 0

  (** Number of per-device states (context, default queue) created. Set by the
      library; read by tests. *)
  let device_states_created = Atomic.make 0
end

module Opencl : Framework_sig.PLUGIN_BASE = struct
  let name = "OpenCL"

  let version = (3, 0, 0)

  (* Per-device state: context, default queue, and the queues of the live
     streams ([Stream.create] .. [Stream.destroy]), which [Device.synchronize]
     must finish too. [streams] is guarded by the device's [streams_lock]. *)
  type device_state = {
    device : Opencl_api.Device.t;
    context : Opencl_api.Context.t;
    queue : Opencl_api.CommandQueue.t;
    mutable streams : Opencl_api.CommandQueue.t list;
    streams_lock : Mutex.t;
  }

  let device_states : (int, device_state) Hashtbl.t = Hashtbl.create 8

  (** Current device for kernel compilation/execution *)
  let current_device : Opencl_api.Device.t option ref = ref None

  (* Guards [device_states]: lookup and creation happen under it, so domains
     using a device for the first time at once get the same state (one stream
     list, which [Device.synchronize] reads). *)
  let device_states_lock = Mutex.create ()

  let get_state device_id =
    Mutex.protect device_states_lock @@ fun () ->
    match Hashtbl.find_opt device_states device_id with
    | Some s -> s
    | None ->
        let device = Opencl_api.Device.get device_id in
        let context = Opencl_api.Context.create device in
        let queue = Opencl_api.CommandQueue.create context () in
        let state =
          {device; context; queue; streams = []; streams_lock = Mutex.create ()}
        in
        Hashtbl.add device_states device_id state ;
        Atomic.incr For_testing.device_states_created ;
        state

  module Device = struct
    type t = Opencl_api.Device.t

    type id = int

    let init = Opencl_api.Device.init

    let count = Opencl_api.Device.count

    let get = Opencl_api.Device.get

    let id (d : t) = d.Opencl_api.Device.id

    let name (d : t) = d.Opencl_api.Device.name

    (* The sub-group probe (Opencl_warp_probe), once per device. Only a device
       that lists the sub-group shuffle extensions is probed; a probe failure is
       cached as [None]. *)
    let warp_probes : (int, Opencl_warp_probe.t option) Hashtbl.t =
      Hashtbl.create 4

    let warp_probes_lock = Mutex.create ()

    let warp_probe (d : t) : Opencl_warp_probe.t option =
      if not d.Opencl_api.Device.supports_subgroup_shuffle then None
      else
        Mutex.protect warp_probes_lock @@ fun () ->
        match Hashtbl.find_opt warp_probes d.Opencl_api.Device.id with
        | Some r -> r
        | None ->
            let r = Opencl_warp_probe.probe d in
            Hashtbl.add warp_probes d.Opencl_api.Device.id r ;
            r

    let capabilities (d : t) : Framework_sig.capabilities =
      let open Opencl_api.Device in
      let warp = warp_probe d in
      let max_dims = d.max_work_item_dims in
      let max_sizes = d.max_work_item_sizes in
      {
        Framework_sig.max_threads_per_block = d.max_work_group_size;
        max_block_dims =
          ( (if max_dims >= 1 then max_sizes.(0) else 1),
            (if max_dims >= 2 then max_sizes.(1) else 1),
            if max_dims >= 3 then max_sizes.(2) else 1 );
        max_grid_dims = (max_int, max_int, max_int);
        (* OpenCL doesn't limit grid *)
        shared_mem_per_block = Int64.to_int d.local_mem_size;
        total_global_mem = d.global_mem_size;
        compute_capability = (0, 0);
        (* OpenCL doesn't have this concept *)
        (* BOTH entries are probed (Opencl_api reads CL_DEVICE_EXTENSIONS and
           CL_DEVICE_PROFILE): fp64 from [cl_khr_fp64]/[cl_amd_fp64], int64
           from the FULL profile or [cles_khr_int64].

           int64 was unconditional here in the first version of this change,
           on the reasoning that [long] is a core OpenCL C type. It is core
           only in the FULL profile, so that was the #142 defect reappearing
           inside its own fix — confidence about an API guarantee standing in
           for a device probe. Neither arm asserts anything the device did not
           report. *)
        device_features =
          (if d.supports_fp64 then [Sarek_ir_analysis.Float64] else [])
          @ (if d.supports_int64 then [Sarek_ir_analysis.Int64] else [])
          (* Int8: byte-addressable stores are core from OpenCL 1.1
             (cl_khr_byte_addressable_store in 1.0), so the device's reported
             version decides; an unparsable version (0, 0) claims nothing. *)
          @ (if d.version >= (1, 1) then [Sarek_ir_analysis.Int8] else [])
          (* Warp_shuffle: only when the sub-group probe measured
             lane = linear id mod W in the 1-D and 2-D shapes. The extension
             strings alone are a hint, not an authorisation. *)
          @ Opencl_warp_probe.features_of_probe warp;
        (* backlog-62: no cooperative-matrix probe on this backend. [None] is
           "not probed", which Sarek_coopmat.verdict maps to Unknown and therefore
           refuses; an empty list would be a positive claim nobody measured. *)
        coopmat = None;
        supports_atomics = true;
        (* Most OpenCL devices support atomics *)
        (* The sub-group size MEASURED by Opencl_warp_probe
           (get_sub_group_size()). It was the constant 32 here, which no
           shuffle guard may rely on (sub-groups are 8 to 64 wide). A device
           without sub-group support has no warp structure to report: 1. *)
        warp_size = Opencl_warp_probe.warp_size_of_probe warp;
        max_registers_per_block = 0;
        (* Not exposed in OpenCL *)
        clock_rate_khz = d.max_clock_freq * 1000;
        multiprocessor_count = d.max_compute_units;
        is_cpu = d.is_cpu;
      }

    let set_current (d : t) =
      let _ = get_state d.id in
      current_device := Some d

    let get_current_device () = !current_device

    (* Every queue of the device: the default one and each live stream's. The
       lock is held across the waits so that no stream queue is released while
       it is being finished. *)
    let synchronize (d : t) =
      let state = get_state d.id in
      Opencl_api.CommandQueue.finish state.queue ;
      Mutex.protect state.streams_lock (fun () ->
          List.iter Opencl_api.CommandQueue.finish state.streams)
  end

  module Memory = struct
    type 'a buffer = {buf : 'a Opencl_api.Memory.buffer; device_id : int}

    let alloc device size kind =
      let state = get_state device.Opencl_api.Device.id in
      let buf = Opencl_api.Memory.alloc state.context size kind in
      {buf; device_id = device.id}

    (* OpenCL devices have memory of their own, CPU devices included: a
       default buffer is a copy. Sharing the host array is [alloc_host_ptr]. *)
    let alloc_zero_copy _device _ba _kind = None

    let alloc_host_ptr device ba kind =
      (* Not Ctypes.bigarray_start: no Float16 arm. CL_MEM_USE_HOST_PTR keeps
         this address for the buffer's whole lifetime; [with_bigarray_ptr]
         roots [ba] only while the buffer is created, so the caller roots it
         afterwards (Host_ptr_buffer: the owning Vector.t). *)
      Spoc_core.Memory.with_bigarray_ptr ba (fun host_ptr ->
          let address = Ctypes.raw_address_of_ptr host_ptr in
          let byte_size = Bigarray.Array1.size_in_bytes ba in
          match
            Opencl_api.Memory.host_ptr_refusal
              ~accept_device:
                (device.Opencl_api.Device.is_cpu
                || !For_testing.host_ptr_on_any_device)
              ~align_bytes:device.Opencl_api.Device.mem_base_addr_align
              ~max_alloc_bytes:device.Opencl_api.Device.max_mem_alloc_size
              ~address
              ~byte_size
          with
          | Some refusal -> Error refusal
          | None ->
              let state = get_state device.Opencl_api.Device.id in
              let buf =
                Opencl_api.Memory.alloc_with_host_ptr
                  state.context
                  (Bigarray.Array1.dim ba)
                  kind
                  host_ptr
              in
              Ok {buf; device_id = device.id})

    (* Framework_sig: [true] means no transfers are needed. A USE_HOST_PTR
       buffer still needs map/unmap around host access, so OpenCL says
       [false] and the transfer layer calls [host_ptr_to_device] /
       [device_to_host_ptr], which do the synchronisation. *)
    let is_zero_copy _b = false

    let alloc_custom device ~size ~elem_size =
      let state = get_state device.Opencl_api.Device.id in
      let buf = Opencl_api.Memory.alloc_custom state.context ~size ~elem_size in
      {buf; device_id = device.id}

    (* A host-pointer buffer's memory belongs to the caller, who may free it
       as soon as the buffer is gone; clReleaseMemObject defers the release
       until queued commands complete, but not the caller's free. So finish
       the device's queue first: every kernel launched on it that still uses
       the memory has completed when this returns. It is the device's default
       queue, which carries every OpenCL launch (stream launches are refused,
       see Opencl_plugin.run_source_on_stream) and every map. Also
       reached from the vector's GC finaliser: clFinish waits for the
       runtime's own threads, never for the OCaml program, so it cannot
       deadlock there. *)
    let free b =
      if Option.is_some b.buf.Opencl_api.Memory.host_alias then begin
        Opencl_api.CommandQueue.finish (get_state b.device_id).queue ;
        Atomic.incr For_testing.host_ptr_release_finishes
      end ;
      Opencl_api.Memory.free b.buf

    let host_to_device ~src ~dst =
      let state = get_state dst.device_id in
      Opencl_api.Memory.host_to_device state.queue ~src ~dst:dst.buf

    let device_to_host ~src ~dst =
      let state = get_state src.device_id in
      Opencl_api.Memory.device_to_host state.queue ~src:src.buf ~dst

    let host_ptr_to_device ~src_ptr ~byte_size ~dst =
      let state = get_state dst.device_id in
      Opencl_api.Memory.host_ptr_to_device
        state.queue
        ~src_ptr:(Ctypes.ptr_of_raw_address src_ptr)
        ~byte_size
        ~dst:dst.buf

    let device_to_host_ptr ~src ~dst_ptr ~byte_size =
      let state = get_state src.device_id in
      Opencl_api.Memory.device_to_host_ptr
        state.queue
        ~src:src.buf
        ~dst_ptr:(Ctypes.ptr_of_raw_address dst_ptr)
        ~byte_size

    let device_to_device ~src ~dst =
      (* OpenCL doesn't have direct D2D copy across contexts *)
      (* Would need to implement via host staging *)
      ignore (src, dst) ;
      Opencl_error.raise_error
        (Opencl_error.feature_not_supported "device-to-device copy")

    let size b = b.buf.Opencl_api.Memory.size

    let device_ptr _b =
      (* OpenCL doesn't expose raw device pointers *)
      Nativeint.zero
  end

  module Stream = struct
    type t = {queue : Opencl_api.CommandQueue.t; device_id : int}

    let create device =
      let state = get_state device.Opencl_api.Device.id in
      let queue = Opencl_api.CommandQueue.create state.context () in
      Mutex.protect state.streams_lock (fun () ->
          state.streams <- queue :: state.streams) ;
      {queue; device_id = device.id}

    (* An OpenCL command queue is an independent in-order queue: there is no
       implicit ordering against the default queue to relax. *)
    let create_non_blocking = create

    let destroy stream =
      let state = get_state stream.device_id in
      Mutex.protect state.streams_lock (fun () ->
          state.streams <-
            List.filter (fun q -> q != stream.queue) state.streams) ;
      Opencl_api.CommandQueue.release stream.queue

    let synchronize stream = Opencl_api.CommandQueue.finish stream.queue

    let default device =
      let state = get_state device.Opencl_api.Device.id in
      {queue = state.queue; device_id = device.id}
  end

  module Event = struct
    type t = {mutable start_time : float; mutable end_time : float}

    let create () = {start_time = 0.0; end_time = 0.0}

    let destroy _event = ()

    let record event _stream = event.end_time <- Unix.gettimeofday ()

    let synchronize _event = ()

    let elapsed ~start ~stop = (stop.end_time -. start.start_time) *. 1000.0
  end

  module Kernel = struct
    type compiled = {
      kernel : Opencl_api.Kernel.t;
      program : Opencl_api.Program.t;
      device_id : int;
    }

    type t = compiled

    type arg =
      | ArgBuffer of {buf : Opencl_types.cl_mem; idx : int}
      | ArgInt32 of {value : int32; idx : int}
      | ArgInt64 of {value : int64; idx : int}
      | ArgFloat32 of {value : float; idx : int}
      | ArgFloat64 of {value : float; idx : int}

    (* Indexed by idx (last-set-wins) instead of accumulated by call order:
       see Spoc_framework.Kernel_args. *)
    type args = arg Spoc_framework.Kernel_args.t

    (* Cache: key -> compiled kernel. Guarded against concurrent multi-domain
       access by [Spoc_framework.Guarded_cache]: lookup/insert and clearing are
       atomic critical sections, while clBuildProgram runs outside the lock. *)
    let cache : (string, t) Spoc_framework.Guarded_cache.t =
      Spoc_framework.Guarded_cache.create
        ~destroy:(fun k ->
          Opencl_api.Kernel.release k.kernel ;
          Opencl_api.Program.release k.program)
        ()

    (* Per-device eviction, the model every backend cache follows (see
       Cache_hooks.mli). OpenCL exposes no device-destroy entry point, so
       nothing in this backend fires the notification today; registering anyway
       is what keeps the model uniform rather than "per-device on CUDA/HIP,
       global everywhere else", and it means the day an OpenCL teardown path
       appears the eviction is already wired. Match on the family name this
       backend would fire under, never on the index alone: backend-local
       indices collide across backends. *)
    let () =
      Spoc_framework.Cache_hooks.on_device_destroy (fun ~backend index ->
          if String.equal backend "OpenCL" then
            Spoc_framework.Guarded_cache.evict_device cache index)

    let compile device ~name ~source =
      let state = get_state device.Opencl_api.Device.id in
      let program =
        Opencl_api.Program.create_from_source state.context source
      in
      (* A kernel that uses sub-group built-ins (the warp shuffles) is built at
         the OpenCL C level the device implements; see
         {!Opencl_api.Device.subgroup_build_options}. *)
      let options =
        if Opencl_api.String.is_substring ~sub:"sub_group_" source then
          Opencl_api.Device.subgroup_build_options device
        else ""
      in
      Opencl_api.Program.build program ~options () ;
      let kernel = Opencl_api.Kernel.create program name in
      {kernel; program; device_id = device.id}

    let compile_cached device ~name ~source =
      (* Compile_cache.make_key gives the same collision-resistant,
         digest-per-field encoding every other backend uses (the July 2026
         cache-key standardization missed this hand-rolled join - audit
         finding; a ':' in a kernel name could shift bytes between fields). *)
      let key =
        Spoc_framework.Compile_cache.make_key
          ~device:(string_of_int device.Opencl_api.Device.id)
          ~name
          ~source
          ()
      in
      (* [~device_id] is the same backend-local index the key already carries;
         without it the entry is not grouped by device and [evict_device] can
         never reach it. *)
      Spoc_framework.Guarded_cache.find_or_build
        cache
        ~key
        ~device_id:device.Opencl_api.Device.id
        (fun () -> compile device ~name ~source)

    let clear_cache () =
      Spoc_framework.Cache_hooks.around_clear (fun () ->
          Spoc_framework.Guarded_cache.clear cache)

    let load_from_ptx ~name:_ ~ptx:_ =
      Opencl_error.raise_error
        (Opencl_error.feature_not_supported "PTX kernels")

    let create_args () = Spoc_framework.Kernel_args.create ()

    let logging () = Spoc_core.Log.(would_log Debug Kernel)

    let set_arg_buffer args idx buf =
      let logging = logging () in
      if logging then
        Spoc_core.Log.debugf
          Spoc_core.Log.Kernel
          "OpenCL set_arg_buffer idx=%d (before=%d)"
          idx
          (Spoc_framework.Kernel_args.count args) ;
      Spoc_framework.Kernel_args.set
        args
        idx
        (ArgBuffer {buf = buf.Memory.buf.Opencl_api.Memory.handle; idx}) ;
      if logging then
        Spoc_core.Log.debugf
          Spoc_core.Log.Kernel
          "OpenCL set_arg_buffer done (after=%d)"
          (Spoc_framework.Kernel_args.count args)

    let set_arg_int32 args idx value =
      if logging () then
        Spoc_core.Log.debugf
          Spoc_core.Log.Kernel
          "OpenCL set_arg_int32 idx=%d"
          idx ;
      Spoc_framework.Kernel_args.set args idx (ArgInt32 {value; idx})

    let set_arg_int64 args idx value =
      Spoc_framework.Kernel_args.set args idx (ArgInt64 {value; idx})

    let set_arg_float32 args idx value =
      Spoc_framework.Kernel_args.set args idx (ArgFloat32 {value; idx})

    let set_arg_float64 args idx value =
      Spoc_framework.Kernel_args.set args idx (ArgFloat64 {value; idx})

    let set_arg_ptr _args _idx _ptr =
      Opencl_error.raise_error
        (Opencl_error.feature_not_supported "raw pointer arguments")

    let launch kernel ~args ~grid ~block ~shared_mem:_ ~stream =
      let open Framework_sig in
      (* KNOWN GAP: OpenCL kernel handles carry no arity metadata in this
         plugin (CL_KERNEL_NUM_ARGS is queryable via clGetKernelInfo but not
         currently wired up), so -- as with Native/CUDA/Metal --
         expected_count falls back to the number of distinct indices
         actually set. This still rejects internal gaps/duplicates but
         cannot catch a caller that consistently omits a trailing
         argument. *)
      let expected_count = Spoc_framework.Kernel_args.count args in
      if logging () then
        Spoc_core.Log.debugf
          Spoc_core.Log.Kernel
          "OpenCL launch: args count=%d"
          expected_count ;
      let ordered_args =
        match
          Spoc_framework.Kernel_args.validate_and_extract args ~expected_count
        with
        | Ok arr -> arr
        | Error reason ->
            Opencl_error.raise_error
              (Opencl_error.kernel_launch_failed
                 (Printf.sprintf "device %d" kernel.device_id)
                 reason)
      in
      let state = get_state kernel.device_id in
      let queue =
        match stream with Some s -> s.Stream.queue | None -> state.queue
      in

      (* Set arguments -- last-set-wins per idx is already resolved by
         Kernel_args, so each idx is set exactly once here. *)
      Array.iter
        (function
          | ArgBuffer {buf; idx} ->
              Opencl_api.Kernel.set_arg_mem kernel.kernel idx buf
          | ArgInt32 {value; idx} ->
              Opencl_api.Kernel.set_arg_int32 kernel.kernel idx value
          | ArgInt64 {value; idx} ->
              Opencl_api.Kernel.set_arg_int64 kernel.kernel idx value
          | ArgFloat32 {value; idx} ->
              Opencl_api.Kernel.set_arg_float32 kernel.kernel idx value
          | ArgFloat64 {value; idx} ->
              Opencl_api.Kernel.set_arg_float64 kernel.kernel idx value)
        ordered_args ;

      (* Calculate global work size = grid * block *)
      let global = (grid.x * block.x, grid.y * block.y, grid.z * block.z) in
      let local = (block.x, block.y, block.z) in

      Opencl_api.Kernel.launch queue kernel.kernel ~global ~local
  end

  let profiling_enabled = ref false

  module Refused_async = Framework_sig.Async_refused (struct
    let backend = name

    type device = Device.t

    type stream = Stream.t

    type event = Event.t

    type 'a buffer = 'a Memory.buffer
  end)

  module Async = struct
    include Refused_async

    let support = {Framework_sig.no_async_support with ranged_copy = true}

    let host_to_device ~src_ptr ~dst ~dst_offset ~byte_size ~stream =
      match stream with
      | Some _ ->
          Refused_async.host_to_device
            ~src_ptr
            ~dst
            ~dst_offset
            ~byte_size
            ~stream
      | None ->
          let state = get_state dst.Memory.device_id in
          Opencl_api.Memory.host_to_device_range
            state.queue
            ~src_ptr
            ~dst:dst.buf
            ~dst_offset
            ~byte_size

    let device_to_host ~src ~src_offset ~dst_ptr ~byte_size ~stream =
      match stream with
      | Some _ ->
          Refused_async.device_to_host
            ~src
            ~src_offset
            ~dst_ptr
            ~byte_size
            ~stream
      | None ->
          let state = get_state src.Memory.device_id in
          Opencl_api.Memory.device_to_host_range
            state.queue
            ~src:src.buf
            ~src_offset
            ~dst_ptr
            ~byte_size
  end

  let enable_profiling () = profiling_enabled := true

  let disable_profiling () = profiling_enabled := false

  let is_available = Opencl_api.is_available
end

(* Legacy init retained for compatibility; backend registration now handled by
   Opencl_plugin. *)
let init () = ()
