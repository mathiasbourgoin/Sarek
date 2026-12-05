(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * OpenCL API - High-Level Wrappers
 *
 * Provides a safe, OCaml-friendly interface to OpenCL functionality.
 * Handles error checking, resource management, and type conversions.
 ******************************************************************************)

open Ctypes
open Opencl_types
open Opencl_bindings

(** {1 Exceptions} *)

(** Deprecated: no longer raised. [check] below now raises the canonical
    {!Opencl_error.Opencl_error} (a [Backend_error] alias) via the shared
    {!Sarek_backend_error.Backend_error.Make.check} funnel. Kept only so
    out-of-tree code matching on [Opencl_api.Opencl_error (code, ctx)] still
    compiles (this library is opam-published). *)
exception
  Opencl_error of cl_error * string
      [@ocaml.deprecated
        "no longer raised; Opencl_api.check now raises \
         Opencl_error.Opencl_error (Backend_error) - catch that instead"]

(** Check OpenCL result and raise a canonical {!Backend_error} on failure. *)
let check (ctx : string) (result : int32) : unit =
  Opencl_error.check
    ~is_success:(fun r -> cl_error_of_int32 r = CL_SUCCESS)
    ~to_string:(fun r -> string_of_cl_error (cl_error_of_int32 r))
    ctx
    result

(** {1 Platform Management} *)

module Platform = struct
  type t = cl_platform_id

  let get_all () =
    let num = allocate cl_uint Unsigned.UInt32.zero in
    check
      "clGetPlatformIDs(count)"
      (clGetPlatformIDs
         Unsigned.UInt32.zero
         (from_voidp cl_platform_id null)
         num) ;
    let count = Unsigned.UInt32.to_int !@num in
    if count = 0 then [||]
    else begin
      let platforms = CArray.make cl_platform_id count in
      check
        "clGetPlatformIDs"
        (clGetPlatformIDs
           (Unsigned.UInt32.of_int count)
           (CArray.start platforms)
           num) ;
      Array.init count (CArray.get platforms)
    end

  let get_info platform info_type =
    let size = allocate size_t Unsigned.Size_t.zero in
    check
      "clGetPlatformInfo(size)"
      (clGetPlatformInfo
         platform
         (Unsigned.UInt32.of_int (int_of_platform_info info_type))
         Unsigned.Size_t.zero
         (to_voidp null)
         size) ;
    let buf_size = Unsigned.Size_t.to_int !@size in
    let buf = allocate_n char ~count:buf_size in
    check
      "clGetPlatformInfo"
      (clGetPlatformInfo
         platform
         (Unsigned.UInt32.of_int (int_of_platform_info info_type))
         !@size
         (to_voidp buf)
         size) ;
    string_from_ptr buf ~length:(buf_size - 1)

  let name p = get_info p CL_PLATFORM_NAME

  let vendor p = get_info p CL_PLATFORM_VENDOR

  let version p = get_info p CL_PLATFORM_VERSION
end

(** {1 Device Management} *)

module Device = struct
  type t = {
    id : int;
    handle : cl_device_id;
    platform : Platform.t;
    name : string;
    vendor : string;
    max_compute_units : int;
    max_work_group_size : int;
    max_work_item_dims : int;
    max_work_item_sizes : int array;
    global_mem_size : int64;
    local_mem_size : int64;
    max_clock_freq : int;
    supports_fp64 : bool;
    version : int * int;
        (* CL_DEVICE_VERSION, "OpenCL <major>.<minor> ...": the OpenCL C
           language level a sub-group kernel must be built against
           ({!Device.subgroup_build_options}). (0, 0) when unparsable. *)
    supports_subgroup_shuffle : bool;
        (* The device lists [cl_khr_subgroup_shuffle] in CL_DEVICE_EXTENSIONS.
           A hint only: the
           plugin claims the warp-shuffle feature after
           {!Opencl_warp_probe.probe} has measured the lane mapping. *)
    supports_int64 : bool;
        (* 64-bit integer support. Core in the FULL profile; optional in
           EMBEDDED_PROFILE, where it is gated on [cles_khr_int64]. Probed
           rather than assumed — see the derivation at the call site. *)
    is_cpu : bool;
        (* CL_DEVICE_TYPE_CPU. The plugin accepts host-pointer buffers on
           these devices only ([Memory.host_ptr_refusal]). *)
    mem_base_addr_align : int;
        (* CL_DEVICE_MEM_BASE_ADDR_ALIGN converted to bytes: the alignment a
           host pointer must have for CL_MEM_USE_HOST_PTR to be aliased rather
           than privately copied. *)
    max_mem_alloc_size : int64;
        (* CL_DEVICE_MAX_MEM_ALLOC_SIZE: the largest single buffer, in bytes. *)
    single_fp_config : int64;
        (* CL_DEVICE_SINGLE_FP_CONFIG, verbatim. Read once at device
           construction because [Program.build] needs it on every compile to
           decide whether -cl-fp32-correctly-rounded-divide-sqrt is LEGAL on
           this device: the OpenCL spec makes passing that option an error
           (CL_INVALID_BUILD_OPTIONS) unless CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT
           is set here. Kept as the raw bitfield rather than a decoded bool so
           the other bits (notably CL_FP_DENORM, clear on both devices on this
           machine) stay available without a second query. See
           [Opencl_fp] for the full audit. *)
  }

  (** Whether the status of the counting [clGetDeviceIDs] call means "no device
      of this type on this platform". [CL_DEVICE_NOT_FOUND] (-1) is the
      specified answer. [CL_INVALID_VALUE] (-30) is what Apple's OpenCL returns
      for a platform that has none (a macOS virtual machine without a GPU): the
      call is made with [num_entries = 0], a NULL [devices] and a non-NULL
      [num_devices], the one shape the specification allows to count, so none of
      the conditions that make [CL_INVALID_VALUE] a caller error holds. Every
      other status, [CL_INVALID_PLATFORM] and [CL_INVALID_DEVICE_TYPE] included,
      is a real error. Applies to the count query only: the same code from the
      call that fills the array is still raised. *)
  let count_status_means_no_device status = status = -1l || status = -30l

  let get_devices platform device_type =
    let num = allocate cl_uint Unsigned.UInt32.zero in
    let result =
      clGetDeviceIDs
        platform
        device_type
        Unsigned.UInt32.zero
        (from_voidp cl_device_id null)
        num
    in
    if count_status_means_no_device result then [||]
    else begin
      check "clGetDeviceIDs(count)" result ;
      let count = Unsigned.UInt32.to_int !@num in
      if count = 0 then [||]
      else begin
        let devices = CArray.make cl_device_id count in
        check
          "clGetDeviceIDs"
          (clGetDeviceIDs
             platform
             device_type
             (Unsigned.UInt32.of_int count)
             (CArray.start devices)
             num) ;
        Array.init count (CArray.get devices)
      end
    end

  let get_info_string device info_type =
    let size = allocate size_t Unsigned.Size_t.zero in
    check
      "clGetDeviceInfo(size)"
      (clGetDeviceInfo
         device
         (Unsigned.UInt32.of_int (int_of_device_info info_type))
         Unsigned.Size_t.zero
         (to_voidp null)
         size) ;
    let buf_size = Unsigned.Size_t.to_int !@size in
    let buf = allocate_n char ~count:buf_size in
    check
      "clGetDeviceInfo"
      (clGetDeviceInfo
         device
         (Unsigned.UInt32.of_int (int_of_device_info info_type))
         !@size
         (to_voidp buf)
         size) ;
    string_from_ptr buf ~length:(buf_size - 1)

  let get_info_int device info_type =
    let value = allocate cl_uint Unsigned.UInt32.zero in
    check
      "clGetDeviceInfo"
      (clGetDeviceInfo
         device
         (Unsigned.UInt32.of_int (int_of_device_info info_type))
         (Unsigned.Size_t.of_int (sizeof cl_uint))
         (to_voidp value)
         (from_voidp size_t null)) ;
    Unsigned.UInt32.to_int !@value

  let get_info_long device info_type =
    let value = allocate cl_ulong Unsigned.UInt64.zero in
    check
      "clGetDeviceInfo"
      (clGetDeviceInfo
         device
         (Unsigned.UInt32.of_int (int_of_device_info info_type))
         (Unsigned.Size_t.of_int (sizeof cl_ulong))
         (to_voidp value)
         (from_voidp size_t null)) ;
    Unsigned.UInt64.to_int64 !@value

  let get_info_size device info_type =
    let value = allocate size_t Unsigned.Size_t.zero in
    check
      "clGetDeviceInfo"
      (clGetDeviceInfo
         device
         (Unsigned.UInt32.of_int (int_of_device_info info_type))
         (Unsigned.Size_t.of_int (sizeof size_t))
         (to_voidp value)
         (from_voidp size_t null)) ;
    Unsigned.Size_t.to_int !@value

  let make_device platform idx handle =
    let name = get_info_string handle CL_DEVICE_NAME in
    let vendor = get_info_string handle CL_DEVICE_VENDOR in
    let max_compute_units = get_info_int handle CL_DEVICE_MAX_COMPUTE_UNITS in
    let max_work_group_size =
      get_info_size handle CL_DEVICE_MAX_WORK_GROUP_SIZE
    in
    let max_work_item_dims =
      get_info_int handle CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS
    in
    let global_mem_size = get_info_long handle CL_DEVICE_GLOBAL_MEM_SIZE in
    let local_mem_size = get_info_long handle CL_DEVICE_LOCAL_MEM_SIZE in
    let max_clock_freq = get_info_int handle CL_DEVICE_MAX_CLOCK_FREQUENCY in

    (* Get max work item sizes *)
    let max_work_item_sizes = Array.make max_work_item_dims 0 in
    let sizes = CArray.make size_t max_work_item_dims in
    let _ =
      clGetDeviceInfo
        handle
        (Unsigned.UInt32.of_int
           (int_of_device_info CL_DEVICE_MAX_WORK_ITEM_SIZES))
        (Unsigned.Size_t.of_int (max_work_item_dims * sizeof size_t))
        (to_voidp (CArray.start sizes))
        (from_voidp size_t null)
    in
    for i = 0 to max_work_item_dims - 1 do
      max_work_item_sizes.(i) <- Unsigned.Size_t.to_int (CArray.get sizes i)
    done ;

    (* Check FP64 support *)
    let extensions = get_info_string handle CL_DEVICE_EXTENSIONS in
    let contains sub str =
      try
        let _ = Str.search_forward (Str.regexp_string sub) str 0 in
        true
      with Not_found -> false
    in
    let supports_fp64 =
      contains "cl_khr_fp64" extensions || contains "cl_amd_fp64" extensions
    in
    (* [cl_khr_subgroup_shuffle] depends on sub-group support and is listed
       alone by OpenCL 3.0 devices where sub-groups are an optional core feature
       ([__opencl_c_subgroups]) rather than the [cl_khr_subgroups] extension
       (rusticl on radeonsi). *)
    let version =
      try
        Scanf.sscanf
          (get_info_string handle CL_DEVICE_VERSION)
          "OpenCL %d.%d"
          (fun major minor -> (major, minor))
      with _ -> (0, 0)
    in
    let supports_subgroup_shuffle =
      contains "cl_khr_subgroup_shuffle" extensions
    in

    (* 64-bit integer support (#142 follow-up).

       This has to be PROBED, and the reason is the whole point of #142. The
       first version of the capability list wrote [Int64] unconditionally here,
       reasoning that [long] is a core OpenCL C type. That is true only of the
       FULL profile. An EMBEDDED_PROFILE device may omit 64-bit integers
       entirely, and advertises them — when it has them — through the
       [cles_khr_int64] extension.

       So the change that replaced "we ASSUME fp64" with "we PROBE fp64"
       reintroduced, one backend over, a fresh "we ASSUME int64". The model's
       failure mode is not ignorance about a DEVICE; it is misplaced confidence
       about an API's GUARANTEES. That is exactly what produced the shaderInt64
       hole, and it recurred inside the fix for it.

       CL_DEVICE_ADDRESS_BITS is deliberately NOT consulted: it describes
       pointer width, not the availability of the [long] type, and conflating
       the two is the same category error one level down. *)
    let profile = get_info_string handle CL_DEVICE_PROFILE in
    let supports_int64 =
      (* Full profile: [long]/[ulong] are core, no extension needed. *)
      profile = "FULL_PROFILE"
      (* Embedded profile: optional, gated on the KHR extension. *)
      || contains "cles_khr_int64" extensions
    in

    (* Check if device is CPU type *)
    let device_type = get_info_long handle CL_DEVICE_TYPE in
    let is_cpu = Int64.logand device_type 2L <> 0L in
    (* CL_DEVICE_TYPE_CPU = 2 *)

    (* cl_device_fp_config is a cl_bitfield, i.e. cl_ulong — the same width
       [get_info_long] already reads for CL_DEVICE_TYPE just above. *)
    let single_fp_config = get_info_long handle CL_DEVICE_SINGLE_FP_CONFIG in
    (* The query is in BITS. *)
    let mem_base_addr_align =
      max 1 (get_info_int handle CL_DEVICE_MEM_BASE_ADDR_ALIGN / 8)
    in
    let max_mem_alloc_size =
      get_info_long handle CL_DEVICE_MAX_MEM_ALLOC_SIZE
    in

    {
      id = idx;
      handle;
      platform;
      name;
      vendor;
      max_compute_units;
      max_work_group_size;
      max_work_item_dims;
      max_work_item_sizes;
      global_mem_size;
      local_mem_size;
      max_clock_freq;
      supports_fp64;
      version;
      supports_subgroup_shuffle;
      supports_int64;
      is_cpu;
      mem_base_addr_align;
      max_mem_alloc_size;
      single_fp_config;
    }

  (** Build options a SUB-GROUP kernel needs on [d]. The sub-group built-ins are
      invisible at the default language level (OpenCL C 1.2) of an OpenCL
      2.x/3.0 device, so the level is raised to what the device implements:
      OpenCL C 3.0 for a 3.0 device (where sub-groups are the optional core
      feature [__opencl_c_subgroups]), 2.0 for a 2.x device. Empty on a 1.x
      device, which has no sub-groups. *)
  let subgroup_build_options d =
    match d.version with
    | major, _ when major >= 3 -> "-cl-std=CL3.0"
    | 2, _ -> "-cl-std=CL2.0"
    | _ -> ""

  let init () = () (* OpenCL doesn't require explicit init *)

  let count () =
    let platforms = Platform.get_all () in
    Array.fold_left
      (fun acc p -> acc + Array.length (get_devices p cl_device_type_all))
      0
      platforms

  let get idx =
    let platforms = Platform.get_all () in
    let current = ref 0 in
    let result = ref None in
    Array.iter
      (fun p ->
        let devices = get_devices p cl_device_type_all in
        Array.iteri
          (fun _i d ->
            if !current = idx then result := Some (make_device p idx d) ;
            incr current)
          devices)
      platforms ;
    match !result with
    | Some d -> d
    | None ->
        let max_devices = count () in
        Opencl_error.raise_error (Opencl_error.device_not_found idx max_devices)
end

(** {1 Context Management} *)

module Context = struct
  type t = {handle : cl_context; device : Device.t}

  let create device =
    let err = allocate cl_int 0l in
    let devices = CArray.make cl_device_id 1 in
    CArray.set devices 0 device.Device.handle ;
    let ctx =
      clCreateContext
        (from_voidp cl_ulong null)
        Unsigned.UInt32.one
        (CArray.start devices)
        (from_voidp void null)
        (from_voidp void null)
        err
    in
    check "clCreateContext" !@err ;
    {handle = ctx; device}

  let release ctx = check "clReleaseContext" (clReleaseContext ctx.handle)
end

(** {1 Command Queue Management} *)

module CommandQueue = struct
  type t = {handle : cl_command_queue; context : Context.t}

  let create context ?(profiling = false) () =
    let err = allocate cl_int 0l in
    let queue =
      (* Try OpenCL 2.0+ API first *)
      let props =
        if profiling then cl_queue_profiling_enable else Unsigned.UInt64.zero
      in
      let props_arr = CArray.make cl_ulong 3 in
      CArray.set props_arr 0 (Unsigned.UInt64.of_int 0x1093) ;
      (* CL_QUEUE_PROPERTIES *)
      CArray.set props_arr 1 props ;
      CArray.set props_arr 2 Unsigned.UInt64.zero ;
      (* Terminator *)
      match
        clCreateCommandQueueWithProperties
          context.Context.handle
          context.device.Device.handle
          (CArray.start props_arr)
          err
      with
      | Some queue -> queue
      | None ->
          (* Fall back to OpenCL 1.x API (for macOS and older implementations) *)
          let props_bits =
            if profiling then Unsigned.UInt64.of_int 0x0002
            else Unsigned.UInt64.zero
          in
          (* CL_QUEUE_PROFILING_ENABLE = 0x0002 *)
          clCreateCommandQueue
            context.Context.handle
            context.device.Device.handle
            props_bits
            err
    in
    check "clCreateCommandQueue" !@err ;
    {handle = queue; context}

  let release queue =
    check "clReleaseCommandQueue" (clReleaseCommandQueue queue.handle)

  let finish queue = check "clFinish" (clFinish queue.handle)

  let flush queue = check "clFlush" (clFlush queue.handle)
end

(** {1 Memory Management} *)

module Memory = struct
  type 'a buffer = {
    handle : cl_mem;
    size : int;
    elem_size : int;
    context : Context.t;
    host_alias : nativeint option;
        (* [Some addr] for a CL_MEM_USE_HOST_PTR buffer over the host memory at
           [addr]. Such a buffer's contents are visible to the host only
           between a map and the following unmap, so every host access goes
           through [sync_host]. *)
  }

  (* Element sizes come from Spoc_core's pure table, NOT from
     Ctypes_static.sizeof (Ctypes.typ_of_bigarray_kind kind): ctypes' kind GADT
     has no Float16 arm and raises Failure "Unsupported bigarray kind", so
     [Vector.create Vector.float16 n] died here with an opaque ctypes error
     (#57 slice 1 review, MF2). *)
  let alloc context size kind =
    let elem_size = Spoc_core.Memory.bigarray_elem_size kind in
    let bytes = Unsigned.Size_t.of_int (size * elem_size) in
    let err = allocate cl_int 0l in
    let mem =
      clCreateBuffer
        context.Context.handle
        cl_mem_read_write
        bytes
        (from_voidp void null)
        err
    in
    check "clCreateBuffer" !@err ;
    {handle = mem; size; elem_size; context; host_alias = None}

  (** Whether USE_HOST_PTR over [addr] is aliased by the runtime rather than
      privately copied: the address must meet the device's alignment. *)
  let host_ptr_usable ~align_bytes addr =
    align_bytes > 0 && Nativeint.rem addr (Nativeint.of_int align_bytes) = 0n

  (** Why a USE_HOST_PTR buffer of [byte_size] bytes at [address] is refused,
      cheapest check first; [None] when it is accepted. [accept_device]: the
      device takes host-pointer buffers (a CPU device). Pure: no device is
      touched. *)
  let host_ptr_refusal ~accept_device ~align_bytes ~max_alloc_bytes ~address
      ~byte_size : Spoc_framework.Framework_sig.host_ptr_refusal option =
    let open Spoc_framework.Framework_sig in
    if not accept_device then Some Host_ptr_not_cpu_device
    else if byte_size = 0 then Some Host_ptr_empty
    else if not (host_ptr_usable ~align_bytes address) then
      Some (Host_ptr_misaligned {address; required_alignment = align_bytes})
    else if Int64.compare (Int64.of_int byte_size) max_alloc_bytes > 0 then
      Some
        (Host_ptr_too_large
           {byte_size; max_byte_size = Int64.to_int max_alloc_bytes})
    else None

  (** Allocate buffer over the host pointer (CL_MEM_USE_HOST_PTR). Host access
      must go through {!sync_host}. *)
  let alloc_with_host_ptr context size kind host_ptr =
    let elem_size = Spoc_core.Memory.bigarray_elem_size kind in
    let bytes = Unsigned.Size_t.of_int (size * elem_size) in
    let err = allocate cl_int 0l in
    (* CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR *)
    let flags = Unsigned.UInt64.logor cl_mem_read_write cl_mem_use_host_ptr in
    let mem = clCreateBuffer context.Context.handle flags bytes host_ptr err in
    check "clCreateBuffer (use_host_ptr)" !@err ;
    let alias = Some (Ctypes.raw_address_of_ptr host_ptr) in
    {handle = mem; size; elem_size; context; host_alias = alias}

  (** Allocate buffer for custom types with explicit element size in bytes *)
  let alloc_custom context ~size ~elem_size =
    let bytes = Unsigned.Size_t.of_int (size * elem_size) in
    let err = allocate cl_int 0l in
    let mem =
      clCreateBuffer
        context.Context.handle
        cl_mem_read_write
        bytes
        (from_voidp void null)
        err
    in
    check "clCreateBuffer (custom)" !@err ;
    {handle = mem; size; elem_size; context; host_alias = None}

  (** [aliases_host buf addr]: [buf] is a USE_HOST_PTR buffer over [addr], so
      host copies at [addr] become map/unmap synchronisation. *)
  let aliases_host buf addr = buf.host_alias = Some addr

  (* Make the host memory under a USE_HOST_PTR buffer coherent with the device:
     a blocking map waits for every command already queued (kernels still
     reading or writing the buffer), and the unmap hands the host's writes to
     the device. [flags] says which direction matters: [cl_map_read] to see the
     device's result, [cl_map_write_invalidate_region] to publish host writes
     without overwriting them. WRITE_INVALIDATE_REGION (OpenCL 1.2+) relies
     on the host writes made BEFORE the map being published by the unmap: the
     region's old contents are not refreshed. Blocks until the queue is idle
     again. *)
  let sync_host queue buf ~flags ~byte_size =
    let bytes =
      Unsigned.Size_t.of_int (min byte_size (buf.size * buf.elem_size))
    in
    let err = allocate cl_int 0l in
    let mapped =
      clEnqueueMapBuffer
        queue.CommandQueue.handle
        buf.handle
        cl_true
        flags
        Unsigned.Size_t.zero
        bytes
        Unsigned.UInt32.zero
        (from_voidp cl_event null)
        (from_voidp cl_event null)
        err
    in
    check "clEnqueueMapBuffer" !@err ;
    check
      "clEnqueueUnmapMemObject"
      (clEnqueueUnmapMemObject
         queue.CommandQueue.handle
         buf.handle
         mapped
         Unsigned.UInt32.zero
         (from_voidp cl_event null)
         (from_voidp cl_event null)) ;
    check "clFinish" (clFinish queue.CommandQueue.handle)

  let free buf = check "clReleaseMemObject" (clReleaseMemObject buf.handle)

  (* Blocking ranged copies. A USE_HOST_PTR allocation may alias a caller's
     pointer; OpenCL leaves a copy between overlapping host and buffer memory
     undefined. That is a caller error (copy from a separate array), so it
     raises Invalid_argument like the bounds check, never a silent copy. *)
  let check_range buf ~offset ~byte_size ~host =
    let total = buf.size * buf.elem_size in
    if
      offset < 0 || byte_size < 0 || offset > total
      || byte_size > total - offset
    then invalid_arg "OpenCL ranged copy: out of bounds" ;
    match buf.host_alias with
    | Some base when byte_size > 0 ->
        let stop = Nativeint.add host (Nativeint.of_int byte_size) in
        let limit = Nativeint.add base (Nativeint.of_int total) in
        if Nativeint.compare host limit < 0 && Nativeint.compare stop base > 0
        then
          invalid_arg
            "OpenCL ranged copy: the host range overlaps the memory of a \
             CL_MEM_USE_HOST_PTR buffer; copy from a separate array"
    | _ -> ()

  let host_to_device_range queue ~src_ptr ~dst ~dst_offset ~byte_size =
    check_range dst ~offset:dst_offset ~byte_size ~host:src_ptr ;
    if byte_size > 0 then
      check
        "clEnqueueWriteBuffer (range)"
        (clEnqueueWriteBuffer
           queue.CommandQueue.handle
           dst.handle
           cl_true
           (Unsigned.Size_t.of_int dst_offset)
           (Unsigned.Size_t.of_int byte_size)
           (Ctypes.ptr_of_raw_address src_ptr)
           Unsigned.UInt32.zero
           (from_voidp cl_event null)
           (from_voidp cl_event null))

  let device_to_host_range queue ~src ~src_offset ~dst_ptr ~byte_size =
    check_range src ~offset:src_offset ~byte_size ~host:dst_ptr ;
    if byte_size > 0 then
      check
        "clEnqueueReadBuffer (range)"
        (clEnqueueReadBuffer
           queue.CommandQueue.handle
           src.handle
           cl_true
           (Unsigned.Size_t.of_int src_offset)
           (Unsigned.Size_t.of_int byte_size)
           (Ctypes.ptr_of_raw_address dst_ptr)
           Unsigned.UInt32.zero
           (from_voidp cl_event null)
           (from_voidp cl_event null))

  let host_to_device queue ~src ~dst =
    let src_bytes = Bigarray.Array1.size_in_bytes src in
    if
      aliases_host
        dst
        (Ctypes.raw_address_of_ptr (Spoc_core.Memory.borrow_bigarray_ptr src))
    then
      sync_host
        queue
        dst
        ~flags:cl_map_write_invalidate_region
        ~byte_size:src_bytes
    else begin
      let bytes = Unsigned.Size_t.of_int src_bytes in
      (* Spoc_core.Memory.borrow_bigarray_ptr, not Ctypes.bigarray_start: the
         latter has no Float16 arm. The pointer does not root [src]; the
         [Sys.opaque_identity] below keeps it reachable across the blocking
         enqueue. *)
      let src_ptr = Spoc_core.Memory.borrow_bigarray_ptr src in
      check
        "clEnqueueWriteBuffer"
        (clEnqueueWriteBuffer
           queue.CommandQueue.handle
           dst.handle
           cl_true
           Unsigned.Size_t.zero
           bytes
           src_ptr
           Unsigned.UInt32.zero
           (from_voidp cl_event null)
           (from_voidp cl_event null)) ;
      ignore (Sys.opaque_identity src)
    end

  let device_to_host queue ~src ~dst =
    let dst_bytes = Bigarray.Array1.size_in_bytes dst in
    if
      aliases_host
        src
        (Ctypes.raw_address_of_ptr (Spoc_core.Memory.borrow_bigarray_ptr dst))
    then sync_host queue src ~flags:cl_map_read ~byte_size:dst_bytes
    else begin
      let bytes = Unsigned.Size_t.of_int dst_bytes in
      (* See host_to_device above: the [Sys.opaque_identity] below keeps [dst]
         reachable across this device->host WRITE. *)
      let dst_ptr = Spoc_core.Memory.borrow_bigarray_ptr dst in
      check
        "clEnqueueReadBuffer"
        (clEnqueueReadBuffer
           queue.CommandQueue.handle
           src.handle
           cl_true
           Unsigned.Size_t.zero
           bytes
           dst_ptr
           Unsigned.UInt32.zero
           (from_voidp cl_event null)
           (from_voidp cl_event null)) ;
      ignore (Sys.opaque_identity dst)
    end

  (** Transfer from raw pointer to device buffer (for custom types) *)
  let host_ptr_to_device queue ~src_ptr ~byte_size ~dst =
    if aliases_host dst (Ctypes.raw_address_of_ptr src_ptr) then
      sync_host queue dst ~flags:cl_map_write_invalidate_region ~byte_size
    else begin
      let bytes = Unsigned.Size_t.of_int byte_size in
      check
        "clEnqueueWriteBuffer (ptr)"
        (clEnqueueWriteBuffer
           queue.CommandQueue.handle
           dst.handle
           cl_true
           Unsigned.Size_t.zero
           bytes
           src_ptr
           Unsigned.UInt32.zero
           (from_voidp cl_event null)
           (from_voidp cl_event null))
    end

  (** Transfer from device buffer to raw pointer (for custom types) *)
  let device_to_host_ptr queue ~src ~dst_ptr ~byte_size =
    if aliases_host src (Ctypes.raw_address_of_ptr dst_ptr) then
      sync_host queue src ~flags:cl_map_read ~byte_size
    else begin
      let bytes = Unsigned.Size_t.of_int byte_size in
      check
        "clEnqueueReadBuffer (ptr)"
        (clEnqueueReadBuffer
           queue.CommandQueue.handle
           src.handle
           cl_true
           Unsigned.Size_t.zero
           bytes
           dst_ptr
           Unsigned.UInt32.zero
           (from_voidp cl_event null)
           (from_voidp cl_event null))
    end
end

(** {1 Program Management} *)

module Program = struct
  type t = {
    mutable handle : cl_program;
    context : Context.t;
    source : string;
    mutable _pinned :
      (char, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t;
  }

  (* A NUL-terminated copy of [text] in a Bigarray. The OCaml GC cannot move
     Bigarray data, so the pointer handed to the driver stays valid through the
     call that reads it. This fixes a GC-related corruption where ctypes
     'string' type pointers become stale on OCaml 5. *)
  let pin text =
    let len = String.length text in
    let ba = Bigarray.Array1.create Bigarray.char Bigarray.c_layout (len + 1) in
    for i = 0 to len - 1 do
      Bigarray.Array1.set ba i text.[i]
    done ;
    Bigarray.Array1.set ba len '\000' ;
    ba

  let create_from_source context source =
    let err = allocate cl_int 0l in
    let len = String.length source in
    let ba = pin source in
    let c_ptr = bigarray_start array1 ba in
    let src_ptrs = allocate (ptr char) c_ptr in
    let lengths = allocate size_t (Unsigned.Size_t.of_int len) in
    let prog =
      clCreateProgramWithSource
        context.Context.handle
        Unsigned.UInt32.one
        (coerce (ptr (ptr char)) (ptr string) src_ptrs)
        lengths
        err
    in
    check "clCreateProgramWithSource" !@err ;
    (* Store bigarray in record to prevent GC until after build *)
    {handle = prog; context; source; _pinned = ba}

  (** A program holding [binary], or [None] if the driver refuses it
      (CL_INVALID_BINARY, a binary built for another device or driver). Not yet
      built: {!build_status} does that. *)
  let create_from_binary context binary =
    let err = allocate cl_int 0l in
    let status = allocate cl_int 0l in
    let ba = pin binary in
    let bin_ptr = coerce (ptr char) (ptr uchar) (bigarray_start array1 ba) in
    let bins = allocate (ptr uchar) bin_ptr in
    let lengths =
      allocate size_t (Unsigned.Size_t.of_int (String.length binary))
    in
    let devices = CArray.make cl_device_id 1 in
    CArray.set devices 0 context.Context.device.Device.handle ;
    let prog =
      clCreateProgramWithBinary
        context.Context.handle
        Unsigned.UInt32.one
        (CArray.start devices)
        lengths
        bins
        status
        err
    in
    ignore (Sys.opaque_identity ba) ;
    if !@err = 0l && !@status = 0l then
      Some {handle = prog; context; source = ""; _pinned = ba}
    else None

  (** The binary the driver produced for the (single) device of the program's
      context, or [None] if the driver returns none (size 0). Only meaningful
      after a successful build. *)
  let binary program =
    let size = allocate size_t Unsigned.Size_t.zero in
    let size_result =
      clGetProgramInfo
        program.handle
        (Unsigned.UInt32.of_int cl_program_binary_sizes)
        (Unsigned.Size_t.of_int (sizeof size_t))
        (to_voidp size)
        (from_voidp size_t null)
    in
    let length = Unsigned.Size_t.to_int !@size in
    if size_result <> 0l || length <= 0 then None
    else begin
      let buf = allocate_n uchar ~count:length in
      let bins = allocate (ptr uchar) buf in
      let result =
        clGetProgramInfo
          program.handle
          (Unsigned.UInt32.of_int cl_program_binaries)
          (Unsigned.Size_t.of_int (sizeof (ptr uchar)))
          (to_voidp bins)
          (from_voidp size_t null)
      in
      (* [bins] holds a bare address into [buf]; keep [buf] reachable across the
         call that fills it. *)
      ignore (Sys.opaque_identity buf) ;
      if result <> 0l then None
      else Some (string_from_ptr (coerce (ptr uchar) (ptr char) buf) ~length)
    end

  (** The complete option string [clBuildProgram] receives for [caller].
      [caller] is what the CALLER wants; it is not what the driver gets.
      {!Opencl_fp.build_options} screens it - raising
      {!Opencl_fp.Fp_conformance_violation} on anything that would relax float
      semantics below docs/fp-contraction-policy.md §1 - and appends the options
      this backend requires on its own behalf, gated on the device's
      [CL_DEVICE_SINGLE_FP_CONFIG].

      [build_status] is the ONLY place an option string reaches
      [clBuildProgram], and every caller reaches it through this function: the
      guard sits here rather than at the caller on purpose, so it screens flags
      a FUTURE maintainer of this module adds itself, not merely a caller's.
      Same placement argument as [Cuda_nvrtc.compile_with_string_opts]
      (docs/fp-contraction-policy.md §5).

      Until backlog #136 the options passed straight through, and every caller
      in the tree passed nothing - so the effective option string was empty and
      Sarek silently accepted each vendor's default, including a [sqrt] of up to
      3 ulp. *)
  let effective_options program ~caller =
    Opencl_fp.build_options
      ~single_fp_config:program.context.device.Device.single_fp_config
      ~caller

  (** [clBuildProgram] with the already-screened [options]; the raw status. *)
  let build_status program ~options =
    let devices = CArray.make cl_device_id 1 in
    CArray.set devices 0 program.context.device.Device.handle ;
    Spoc_core.Log.debugf
      Spoc_core.Log.Kernel
      "OpenCL clBuildProgram options: %S (device fp_config 0x%Lx)"
      options
      program.context.device.Device.single_fp_config ;
    clBuildProgram
      program.handle
      Unsigned.UInt32.one
      (CArray.start devices)
      options
      (from_voidp void null)
      (from_voidp void null)

  let build_log program =
    let query size buf =
      clGetProgramBuildInfo
        program.handle
        program.context.device.handle
        (Unsigned.UInt32.of_int
           (int_of_program_build_info CL_PROGRAM_BUILD_LOG))
        size
        buf
    in
    let size = allocate size_t Unsigned.Size_t.zero in
    let _ = query Unsigned.Size_t.zero (to_voidp null) size in
    let log_size = Unsigned.Size_t.to_int !@size in
    (* A size of 0 (no log) or 1 (just the NUL) is an empty log. *)
    if log_size <= 1 then ""
    else begin
      let log_buf = allocate_n char ~count:log_size in
      let _ = query !@size (to_voidp log_buf) size in
      string_from_ptr log_buf ~length:(log_size - 1)
    end

  let release program =
    check "clReleaseProgram" (clReleaseProgram program.handle)

  (** The identity of what [program] is built for, as the disk cache keys it. *)
  let cache_target program ~options : Opencl_disk_cache.target =
    let device = program.context.device in
    let info kind = Device.get_info_string device.Device.handle kind in
    {
      platform_name = Platform.name device.Device.platform;
      platform_version = Platform.version device.Device.platform;
      device_name = device.Device.name;
      device_version = info CL_DEVICE_VERSION;
      driver_version = info CL_DRIVER_VERSION;
      build_options = options;
    }

  (** Replace [program]'s handle by a built-from-binary one if [key] names a
      usable cached binary. [false] leaves [program] untouched: a corrupt entry,
      a binary the driver refuses, or one that fails to build all mean "compile
      from source", never an error. *)
  let adopt_cached_binary program ~key ~options =
    (* Releasing a handle is cleanup on a path that already has its answer; a
       driver error there is logged, never raised, so it can neither leak the
       other program nor escape [build]. *)
    let release_quietly handle =
      let status = clReleaseProgram handle in
      if status <> 0l then
        Spoc_core.Log.warnf
          Spoc_core.Log.Kernel
          "OpenCL clReleaseProgram failed (%ld) while using the disk cache"
          status
    in
    match Opencl_disk_cache.load ~key with
    | None -> false
    | Some binary -> (
        match create_from_binary program.context binary with
        | None ->
            Spoc_core.Log.warnf
              Spoc_core.Log.Kernel
              "OpenCL: driver refused cached binary %s; compiling from source"
              key ;
            false
        | Some candidate ->
            if build_status candidate ~options = 0l then begin
              let replaced = program.handle in
              program.handle <- candidate.handle ;
              program._pinned <- candidate._pinned ;
              release_quietly replaced ;
              true
            end
            else begin
              Spoc_core.Log.warnf
                Spoc_core.Log.Kernel
                "OpenCL: cached binary %s failed to build (%s); compiling from \
                 source"
                key
                (build_log candidate) ;
              release_quietly candidate.handle ;
              false
            end)

  let build_from_source program ~options =
    if build_status program ~options <> 0l then
      Opencl_error.raise_error
        (Opencl_error.compilation_failed "OpenCL kernel" (build_log program))

  (** Build a program, through the persistent disk cache when the driver gives
      programs a binary. A hit skips the compiler; a miss (or an unusable entry)
      compiles [source] and (over)writes the entry. *)
  let build program ?(options = "") () =
    let options = effective_options program ~caller:options in
    let key =
      Opencl_disk_cache.key
        (cache_target program ~options)
        ~source:program.source
    in
    if not (adopt_cached_binary program ~key ~options) then begin
      build_from_source program ~options ;
      Option.iter (Opencl_disk_cache.store ~key) (binary program)
    end
end

(** {1 Kernel Management} *)

module Kernel = struct
  type t = {handle : cl_kernel; program : Program.t; name : string}

  let create program name =
    let err = allocate cl_int 0l in
    let kernel = clCreateKernel program.Program.handle name err in
    check "clCreateKernel" !@err ;
    {handle = kernel; program; name}

  let release kernel = check "clReleaseKernel" (clReleaseKernel kernel.handle)

  (** Bind a raw [cl_mem] handle directly, routed through the checked
      [clSetKernelArg] funnel so failures (e.g. [CL_INVALID_MEM_OBJECT],
      [CL_INVALID_ARG_INDEX]) raise the canonical {!Opencl_error}. *)
  let set_arg_mem kernel idx (mem : cl_mem) =
    let mem_ptr = allocate cl_mem mem in
    check
      "clSetKernelArg"
      (clSetKernelArg
         kernel.handle
         (Unsigned.UInt32.of_int idx)
         (Unsigned.Size_t.of_int (sizeof cl_mem))
         (to_voidp mem_ptr))

  let set_arg_buffer kernel idx buf = set_arg_mem kernel idx buf.Memory.handle

  let set_arg_int32 kernel idx value =
    let v = allocate int32_t value in
    check
      "clSetKernelArg"
      (clSetKernelArg
         kernel.handle
         (Unsigned.UInt32.of_int idx)
         (Unsigned.Size_t.of_int (sizeof int32_t))
         (to_voidp v))

  let set_arg_int64 kernel idx value =
    let v = allocate int64_t value in
    check
      "clSetKernelArg"
      (clSetKernelArg
         kernel.handle
         (Unsigned.UInt32.of_int idx)
         (Unsigned.Size_t.of_int (sizeof int64_t))
         (to_voidp v))

  let set_arg_float32 kernel idx value =
    let v = allocate float value in
    check
      "clSetKernelArg"
      (clSetKernelArg
         kernel.handle
         (Unsigned.UInt32.of_int idx)
         (Unsigned.Size_t.of_int (sizeof float))
         (to_voidp v))

  let set_arg_float64 kernel idx value =
    let v = allocate double value in
    check
      "clSetKernelArg"
      (clSetKernelArg
         kernel.handle
         (Unsigned.UInt32.of_int idx)
         (Unsigned.Size_t.of_int (sizeof double))
         (to_voidp v))

  let set_arg_local kernel idx bytes =
    check
      "clSetKernelArg"
      (clSetKernelArg
         kernel.handle
         (Unsigned.UInt32.of_int idx)
         (Unsigned.Size_t.of_int bytes)
         (from_voidp void null))

  let launch queue kernel ~global ~local =
    let work_dim = 3 in
    let global_arr = CArray.make size_t work_dim in
    let local_arr = CArray.make size_t work_dim in
    let gx, gy, gz = global in
    let lx, ly, lz = local in
    CArray.set global_arr 0 (Unsigned.Size_t.of_int gx) ;
    CArray.set global_arr 1 (Unsigned.Size_t.of_int gy) ;
    CArray.set global_arr 2 (Unsigned.Size_t.of_int gz) ;
    CArray.set local_arr 0 (Unsigned.Size_t.of_int lx) ;
    CArray.set local_arr 1 (Unsigned.Size_t.of_int ly) ;
    CArray.set local_arr 2 (Unsigned.Size_t.of_int lz) ;
    check
      "clEnqueueNDRangeKernel"
      (clEnqueueNDRangeKernel
         queue.CommandQueue.handle
         kernel.handle
         (Unsigned.UInt32.of_int work_dim)
         (from_voidp size_t null)
         (CArray.start global_arr)
         (CArray.start local_arr)
         Unsigned.UInt32.zero
         (from_voidp cl_event null)
         (from_voidp cl_event null))
end

(** {1 Utility Functions} *)

let is_available () =
  (* First check if the library is available at all *)
  if not (Opencl_bindings.is_available ()) then false
  else
    (* A platform without a device (a macOS virtual machine) is as good as no
       OpenCL: callers skip on [false], and [Device.get 0] would raise. *)
    try
      Array.exists
        (fun platform ->
          (* A platform whose query fails has no device for this purpose. *)
          try Array.length (Device.get_devices platform cl_device_type_all) > 0
          with _ -> false)
        (Platform.get_all ())
    with _ -> false

(* String helper *)
module String = struct
  include String

  let is_substring ~sub s =
    let len_sub = String.length sub in
    let len_s = String.length s in
    if len_sub > len_s then false
    else
      let rec check i =
        if i > len_s - len_sub then false
        else if String.sub s i len_sub = sub then true
        else check (i + 1)
      in
      check 0
end
