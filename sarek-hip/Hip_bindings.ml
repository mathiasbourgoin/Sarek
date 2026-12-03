(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * HIP Runtime/Driver API - Ctypes Bindings
 *
 * Direct FFI bindings to the AMD ROCm/HIP API (libamdhip64) via
 * ctypes-foreign. All bindings are lazy - they only dlopen the library when
 * first used, so this module links fine on machines without ROCm.
 *
 * This is the HIP analog of Cuda_bindings. We use HIP's runtime device model
 * (hipSetDevice) rather than the deprecated hipCtx* API, which keeps the
 * surface small and robust; module load/launch use the driver-style
 * hipModule* entry points, which are shape-identical to their CUDA cousins.
 ******************************************************************************)

open Ctypes
open Foreign
open Hip_types

(** {1 Library Loading} *)

let hip_lib : Dl.library option Lazy.t =
  lazy
    (try
       Some
         (Dl.dlopen
            ~filename:"libamdhip64.so"
            ~flags:[Dl.RTLD_LAZY; Dl.RTLD_GLOBAL])
     with _ -> (
       try
         Some
           (Dl.dlopen
              ~filename:"libamdhip64.so.7"
              ~flags:[Dl.RTLD_LAZY; Dl.RTLD_GLOBAL])
       with _ -> (
         try
           Some
             (Dl.dlopen
                ~filename:"libamdhip64.so.6"
                ~flags:[Dl.RTLD_LAZY; Dl.RTLD_GLOBAL])
         with _ -> None)))

let is_available () =
  match Lazy.force hip_lib with Some _ -> true | None -> false

let get_hip_lib () =
  match Lazy.force hip_lib with
  | Some lib -> lib
  | None ->
      Hip_error.raise_error
        (Hip_error.library_not_found
           "libamdhip64"
           ["libamdhip64.so"; "libamdhip64.so.7"; "libamdhip64.so.6"])

let foreign_hip_lazy name typ = lazy (foreign ~from:(get_hip_lib ()) name typ)

(** [foreign_hip_blocking_lazy name typ] is [foreign_hip_lazy name typ] with the
    OCaml runtime lock released for the duration of the call, for entry points
    that block on the device or run a compiler. While the lock is held, every
    other domain stops at its next minor collection until the call returns. This
    is the reference note for the blocking bindings of every backend.

    Releasing the lock is safe only because no argument of these entry points
    points into the OCaml heap: a [ptr] argument is C memory (driver handles,
    [allocate]d cells, bigarray data) that ctypes keeps reachable until the call
    returns, and a ctypes [string] argument is copied into C memory first.
    Memory reached through a raw address ([ptr_of_raw_address]) is not rooted by
    the call: other domains and their GC run during it, so the caller must keep
    that memory allocated until the call returns (SPOC's transfer paths end with
    [ignore (Sys.opaque_identity ba)] for this). *)
let foreign_hip_blocking_lazy name typ =
  lazy (foreign ~release_runtime_lock:true ~from:(get_hip_lib ()) name typ)

(** {1 Initialization} *)

let hipInit_lazy = foreign_hip_lazy "hipInit" (uint @-> returning hip_result)

let hipInit flags = Lazy.force hipInit_lazy flags

(** {1 Device Management} *)

let hipGetDeviceCount_lazy =
  foreign_hip_lazy "hipGetDeviceCount" (ptr int @-> returning hip_result)

let hipGetDeviceCount p = Lazy.force hipGetDeviceCount_lazy p

let hipDeviceGet_lazy =
  foreign_hip_lazy
    "hipDeviceGet"
    (ptr hip_device @-> int @-> returning hip_result)

let hipDeviceGet p i = Lazy.force hipDeviceGet_lazy p i

let hipSetDevice_lazy =
  foreign_hip_lazy "hipSetDevice" (int @-> returning hip_result)

let hipSetDevice d = Lazy.force hipSetDevice_lazy d

let hipGetDevice_lazy =
  foreign_hip_lazy "hipGetDevice" (ptr int @-> returning hip_result)

let hipGetDevice p = Lazy.force hipGetDevice_lazy p

let hipDeviceGetName_lazy =
  foreign_hip_lazy
    "hipDeviceGetName"
    (ptr char @-> int @-> hip_device @-> returning hip_result)

let hipDeviceGetName p len d = Lazy.force hipDeviceGetName_lazy p len d

let hipDeviceTotalMem_lazy =
  foreign_hip_lazy
    "hipDeviceTotalMem"
    (ptr size_t @-> hip_device @-> returning hip_result)

let hipDeviceTotalMem p d = Lazy.force hipDeviceTotalMem_lazy p d

let hipDeviceGetAttribute_lazy =
  foreign_hip_lazy
    "hipDeviceGetAttribute"
    (ptr int @-> int @-> int @-> returning hip_result)

let hipDeviceGetAttribute p attr d =
  Lazy.force hipDeviceGetAttribute_lazy p attr d

let hipDeviceComputeCapability_lazy =
  foreign_hip_lazy
    "hipDeviceComputeCapability"
    (ptr int @-> ptr int @-> hip_device @-> returning hip_result)

let hipDeviceComputeCapability major minor d =
  Lazy.force hipDeviceComputeCapability_lazy major minor d

let hipDeviceSynchronize_lazy =
  foreign_hip_blocking_lazy
    "hipDeviceSynchronize"
    (void @-> returning hip_result)

let hipDeviceSynchronize () = Lazy.force hipDeviceSynchronize_lazy ()

(** {1 Memory Management} *)

let hipMalloc_lazy =
  foreign_hip_lazy
    "hipMalloc"
    (ptr (ptr void) @-> size_t @-> returning hip_result)

let hipMalloc p size = Lazy.force hipMalloc_lazy p size

(** [hipExtMallocWithFlags]: [hipDeviceMallocUncached] (0x3) allocates device
    memory whose writes are not held back in the GPU caches (issue #427). *)
let hipExtMallocWithFlags_lazy =
  foreign_hip_lazy
    "hipExtMallocWithFlags"
    (ptr (ptr void) @-> size_t @-> uint @-> returning hip_result)

let hipExtMallocWithFlags p size flags =
  Lazy.force hipExtMallocWithFlags_lazy p size flags

let hip_device_malloc_uncached = Unsigned.UInt.of_int 0x3

let hipFree_lazy =
  foreign_hip_blocking_lazy "hipFree" (ptr void @-> returning hip_result)

let hipFree ptr = Lazy.force hipFree_lazy ptr

let hipMemcpyHtoD_lazy =
  foreign_hip_blocking_lazy
    "hipMemcpyHtoD"
    (hip_deviceptr @-> ptr void @-> size_t @-> returning hip_result)

let hipMemcpyHtoD dst src size = Lazy.force hipMemcpyHtoD_lazy dst src size

let hipMemcpyDtoH_lazy =
  foreign_hip_blocking_lazy
    "hipMemcpyDtoH"
    (ptr void @-> hip_deviceptr @-> size_t @-> returning hip_result)

let hipMemcpyDtoH dst src size = Lazy.force hipMemcpyDtoH_lazy dst src size

let hipMemcpyDtoD_lazy =
  foreign_hip_blocking_lazy
    "hipMemcpyDtoD"
    (hip_deviceptr @-> hip_deviceptr @-> size_t @-> returning hip_result)

let hipMemcpyDtoD dst src size = Lazy.force hipMemcpyDtoD_lazy dst src size

let hipMemsetD8_lazy =
  foreign_hip_blocking_lazy
    "hipMemsetD8"
    (hip_deviceptr @-> uchar @-> size_t @-> returning hip_result)

let hipMemsetD8 ptr value count = Lazy.force hipMemsetD8_lazy ptr value count

let hipMemGetInfo_lazy =
  foreign_hip_lazy
    "hipMemGetInfo"
    (ptr size_t @-> ptr size_t @-> returning hip_result)

let hipMemGetInfo free total = Lazy.force hipMemGetInfo_lazy free total

(** {1 Module Management} *)

let hipModuleLoadData_lazy =
  foreign_hip_blocking_lazy
    "hipModuleLoadData"
    (ptr hip_module_ptr @-> ptr void @-> returning hip_result)

let hipModuleLoadData p data = Lazy.force hipModuleLoadData_lazy p data

let hipModuleLoad_lazy =
  foreign_hip_blocking_lazy
    "hipModuleLoad"
    (ptr hip_module_ptr @-> string @-> returning hip_result)

let hipModuleLoad p fname = Lazy.force hipModuleLoad_lazy p fname

let hipModuleUnload_lazy =
  foreign_hip_lazy "hipModuleUnload" (hip_module_ptr @-> returning hip_result)

let hipModuleUnload m = Lazy.force hipModuleUnload_lazy m

let hipModuleGetFunction_lazy =
  foreign_hip_lazy
    "hipModuleGetFunction"
    (ptr hip_function_ptr @-> hip_module_ptr @-> string @-> returning hip_result)

let hipModuleGetFunction p m name =
  Lazy.force hipModuleGetFunction_lazy p m name

(** {1 Kernel Execution} *)

let hipModuleLaunchKernel_lazy =
  foreign_hip_lazy
    "hipModuleLaunchKernel"
    (hip_function_ptr @-> uint @-> uint @-> uint @-> uint @-> uint @-> uint
   @-> uint @-> hip_stream_ptr
    @-> ptr (ptr void)
    @-> ptr (ptr void)
    @-> returning hip_result)

let hipModuleLaunchKernel f gx gy gz bx by bz shm stream params extra =
  Lazy.force
    hipModuleLaunchKernel_lazy
    f
    gx
    gy
    gz
    bx
    by
    bz
    shm
    stream
    params
    extra

(** {1 Ranged / asynchronous copies and page-locked host memory} *)

let hipMemcpyHtoDAsync_lazy =
  foreign_hip_lazy
    "hipMemcpyHtoDAsync"
    (hip_deviceptr @-> ptr void @-> size_t @-> hip_stream_ptr
   @-> returning hip_result)

let hipMemcpyHtoDAsync dst src size s =
  Lazy.force hipMemcpyHtoDAsync_lazy dst src size s

let hipMemcpyDtoHAsync_lazy =
  foreign_hip_lazy
    "hipMemcpyDtoHAsync"
    (ptr void @-> hip_deviceptr @-> size_t @-> hip_stream_ptr
   @-> returning hip_result)

let hipMemcpyDtoHAsync dst src size s =
  Lazy.force hipMemcpyDtoHAsync_lazy dst src size s

let hipHostMalloc_lazy =
  foreign_hip_lazy
    "hipHostMalloc"
    (ptr (ptr void) @-> size_t @-> uint @-> returning hip_result)

let hipHostMalloc p size flags = Lazy.force hipHostMalloc_lazy p size flags

let hipHostFree_lazy =
  foreign_hip_lazy "hipHostFree" (ptr void @-> returning hip_result)

let hipHostFree p = Lazy.force hipHostFree_lazy p

let hipHostRegister_lazy =
  foreign_hip_lazy
    "hipHostRegister"
    (ptr void @-> size_t @-> uint @-> returning hip_result)

let hipHostRegister p size flags = Lazy.force hipHostRegister_lazy p size flags

let hipHostUnregister_lazy =
  foreign_hip_lazy "hipHostUnregister" (ptr void @-> returning hip_result)

let hipHostUnregister p = Lazy.force hipHostUnregister_lazy p

(** {1 Stream Management} *)

let hipStreamCreate_lazy =
  foreign_hip_lazy
    "hipStreamCreate"
    (ptr hip_stream_ptr @-> returning hip_result)

let hipStreamCreate p = Lazy.force hipStreamCreate_lazy p

let hipStreamCreateWithFlags_lazy =
  foreign_hip_lazy
    "hipStreamCreateWithFlags"
    (ptr hip_stream_ptr @-> uint @-> returning hip_result)

let hipStreamCreateWithFlags p flags =
  Lazy.force hipStreamCreateWithFlags_lazy p flags

let hipStreamDestroy_lazy =
  foreign_hip_lazy "hipStreamDestroy" (hip_stream_ptr @-> returning hip_result)

let hipStreamDestroy s = Lazy.force hipStreamDestroy_lazy s

let hipStreamSynchronize_lazy =
  foreign_hip_blocking_lazy
    "hipStreamSynchronize"
    (hip_stream_ptr @-> returning hip_result)

let hipStreamSynchronize s = Lazy.force hipStreamSynchronize_lazy s

let hipStreamWaitEvent_lazy =
  foreign_hip_lazy
    "hipStreamWaitEvent"
    (hip_stream_ptr @-> hip_event_ptr @-> uint @-> returning hip_result)

let hipStreamWaitEvent s e flags = Lazy.force hipStreamWaitEvent_lazy s e flags

(** {1 Event Management} *)

let hipEventCreate_lazy =
  foreign_hip_lazy "hipEventCreate" (ptr hip_event_ptr @-> returning hip_result)

let hipEventCreate p = Lazy.force hipEventCreate_lazy p

let hipEventDestroy_lazy =
  foreign_hip_lazy "hipEventDestroy" (hip_event_ptr @-> returning hip_result)

let hipEventDestroy e = Lazy.force hipEventDestroy_lazy e

let hipEventRecord_lazy =
  foreign_hip_lazy
    "hipEventRecord"
    (hip_event_ptr @-> hip_stream_ptr @-> returning hip_result)

let hipEventRecord e s = Lazy.force hipEventRecord_lazy e s

let hipEventSynchronize_lazy =
  foreign_hip_blocking_lazy
    "hipEventSynchronize"
    (hip_event_ptr @-> returning hip_result)

let hipEventSynchronize e = Lazy.force hipEventSynchronize_lazy e

let hipEventElapsedTime_lazy =
  foreign_hip_lazy
    "hipEventElapsedTime"
    (ptr float @-> hip_event_ptr @-> hip_event_ptr @-> returning hip_result)

let hipEventElapsedTime t start stop =
  Lazy.force hipEventElapsedTime_lazy t start stop

let hipEventQuery_lazy =
  foreign_hip_lazy "hipEventQuery" (hip_event_ptr @-> returning hip_result)

let hipEventQuery e = Lazy.force hipEventQuery_lazy e

(** {1 Version} *)

let hipRuntimeGetVersion_lazy =
  foreign_hip_lazy "hipRuntimeGetVersion" (ptr int @-> returning hip_result)

let hipRuntimeGetVersion p = Lazy.force hipRuntimeGetVersion_lazy p

let hipDriverGetVersion_lazy =
  foreign_hip_lazy "hipDriverGetVersion" (ptr int @-> returning hip_result)

let hipDriverGetVersion p = Lazy.force hipDriverGetVersion_lazy p

(** {1 Device properties}

    [hipGetDevicePropertiesR0600] fills a [hipDeviceProp_tR0600], whose layout
    the header defines and which is not bound field by field here: the caller
    passes a buffer larger than the struct and reads the fields it needs at
    measured offsets (see [Hip_code_cache]). *)

let hipGetDevicePropertiesR0600_lazy =
  foreign_hip_lazy
    "hipGetDevicePropertiesR0600"
    (ptr char @-> int @-> returning hip_result)

let hipGetDevicePropertiesR0600 p d =
  Lazy.force hipGetDevicePropertiesR0600_lazy p d
