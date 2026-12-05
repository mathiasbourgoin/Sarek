(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

open Ctypes
open Vulkan_types

(** memcpy from libc for memory transfers *)
let memcpy dst src size =
  let memcpy_c =
    Foreign.foreign
      "memcpy"
      (ptr void @-> ptr void @-> size_t @-> returning (ptr void))
  in
  memcpy_c dst src size

(** Helper to convert OCaml int to Unsigned.UInt32.t *)
let u32 = Unsigned.UInt32.of_int

(** {1 Exceptions} *)

(** Deprecated: no longer raised. [check] below now raises the canonical
    {!Vulkan_error.Vulkan_error} (a [Backend_error] alias) via the shared
    {!Sarek_backend_error.Backend_error.Make.check} funnel. Kept only so
    out-of-tree code matching on [Vulkan_api_base.Vk_result_error (code, ctx)]
    (or the re-exported [Vulkan_api.Vk_result_error]) still compiles (this
    library is opam-published). *)
exception
  Vk_result_error of vk_result * string
      [@ocaml.deprecated
        "no longer raised; Vulkan_api_base.check now raises \
         Vulkan_error.Vulkan_error (Backend_error) - catch that instead"]

(** Check Vulkan result and raise a canonical {!Backend_error} on failure. *)
let check (ctx : string) (result : vk_result) : unit =
  (match result with
  | VK_SUCCESS -> ()
  | err ->
      Spoc_core.Log.errorf
        Spoc_core.Log.Device
        "[Vulkan] %s failed with %s"
        ctx
        (string_of_vk_result err)) ;
  Vulkan_error.check
    ~is_success:(fun r -> r = VK_SUCCESS)
    ~to_string:string_of_vk_result
    ctx
    result

(** {1 Fences} *)

(** Interval between warnings while a fence wait goes on, in nanoseconds. *)
let fence_warn_interval_ns = 60_000_000_000L

(** Optional bound on a fence wait, from [SPOC_VULKAN_FENCE_TIMEOUT_S] (seconds,
    positive), read once when the library is loaded. Unset means unbounded: a
    wait on submitted work ends only when the work completes or the device
    reports an error, because a caller that gave up early could free memory the
    GPU still uses. The bound exists for tests that use it as a hang detector. A
    malformed value is kept as [Error] and refused by {!check_fence_wait_bound},
    called when a device is created, so it never surfaces after a submission. *)
let fence_wait_bound_parsed : (int64 option, string) result =
  match Sys.getenv_opt "SPOC_VULKAN_FENCE_TIMEOUT_S" with
  | None | Some "" -> Ok None
  | Some text -> (
      match float_of_string_opt text with
      | Some seconds when seconds > 0.0 ->
          Ok (Some (Int64.of_float (seconds *. 1e9)))
      | _ ->
          Error
            (Printf.sprintf
               "expected a positive number of seconds, got %S"
               text))

let check_fence_wait_bound () =
  match fence_wait_bound_parsed with
  | Ok _ -> ()
  | Error reason ->
      Vulkan_error.raise_error
        (Vulkan_error.context_error "SPOC_VULKAN_FENCE_TIMEOUT_S" reason)

(** Test hook: while [Some r], every fence wait fails with [r] before waiting
    (the caller should have made the queue idle first and clears the hook). *)
let inject_wait_failure : vk_result option ref = ref None

(** Test instrumentation, not an API: number of [vkWaitForFences] sequences
    started and of fence-carrying [vkQueueSubmit]s that succeeded, since the
    library was loaded. Instrumentation for tests that assert how many host
    waits a run of launches costs. *)
let fence_wait_count = Atomic.make 0

let submission_count = Atomic.make 0

(** Wait for [fence] on [device] until it is signalled. Logs a warning naming
    [ctx] every {!fence_warn_interval_ns}. Raises the canonical error of
    {!check} on a device error, and [Synchronization_failed] only when
    {!fence_wait_bound_parsed} sets a bound and it is reached. *)
let wait_fence (ctx : string) device fence =
  Atomic.incr fence_wait_count ;
  (match !inject_wait_failure with
  | Some result -> check ctx result
  | None -> ()) ;
  let bound = Result.value fence_wait_bound_parsed ~default:None in
  let fence_ptr = allocate vk_fence fence in
  let rec loop waited =
    let slice =
      match bound with
      | None -> fence_warn_interval_ns
      | Some b -> Int64.min fence_warn_interval_ns (Int64.sub b waited)
    in
    match
      Vulkan_bindings.vkWaitForFences
        device
        (u32 1)
        fence_ptr
        vk_true
        (Unsigned.UInt64.of_int64 slice)
    with
    | VK_TIMEOUT -> (
        let waited = Int64.add waited slice in
        let waited_ms = Int64.div waited 1_000_000L in
        match bound with
        | Some b when waited >= b ->
            Vulkan_error.raise_error
              (Vulkan_error.synchronization_failed
                 (Printf.sprintf
                    "%s: fence not signalled after %Ld ms \
                     (SPOC_VULKAN_FENCE_TIMEOUT_S)"
                    ctx
                    waited_ms))
        | _ ->
            Spoc_core.Log.warnf
              Spoc_core.Log.Device
              "[Vulkan] %s: fence still not signalled after %Ld ms"
              ctx
              waited_ms ;
            loop waited)
    | result -> check ctx result
  in
  loop 0L ;
  ignore (Sys.opaque_identity fence_ptr)

(** Test hook: while [Some r], every fence status query returns [r]. *)
let inject_status_failure : vk_result option ref = ref None

(** Whether [fence] has signalled, without blocking. Raises the canonical error
    of {!check} on a device error. *)
let fence_signalled (ctx : string) device fence =
  match
    match !inject_status_failure with
    | Some result -> result
    | None -> Vulkan_bindings.vkGetFenceStatus device fence
  with
  | VK_SUCCESS -> true
  | VK_NOT_READY -> false
  | result ->
      check ctx result ;
      false

(** Reset [fence] on [device]. The fence must not be pending in a queue. *)
let reset_fence (ctx : string) device fence =
  let fence_ptr = allocate vk_fence fence in
  check ctx (Vulkan_bindings.vkResetFences device (u32 1) fence_ptr) ;
  ignore (Sys.opaque_identity fence_ptr)

(** A fence with its submission state. Invariant: [pending = true] implies the
    fence was handed to a successful [vkQueueSubmit] and has not been waited for
    since. Waits happen only when [pending] is set, so a fence that was never
    submitted (or whose submission failed) is never waited on. *)
type tracked_fence = {handle : vk_fence; mutable pending : bool}

let create_tracked_fence device =
  let fence_info = make vk_fence_create_info in
  setf fence_info fence_create_sType (u32 vk_structure_type_fence_create_info) ;
  setf fence_info fence_create_pNext null ;
  setf fence_info fence_create_flags (u32 0) ;
  let fence = allocate vk_fence vk_null_handle in
  check
    "vkCreateFence"
    (Vulkan_bindings.vkCreateFence device (addr fence_info) null fence) ;
  {handle = !@fence; pending = false}

(** Wait for [fence] if it is pending, then mark it not pending. *)
let await_fence (ctx : string) device fence =
  if fence.pending then begin
    wait_fence ctx device fence.handle ;
    fence.pending <- false
  end

(** Reset [fence] and pass it to [submit]; mark it pending only when [submit]
    returns [VK_SUCCESS]. The fence must not be pending. *)
let submit_with_fence (ctx : string) device fence submit =
  if fence.pending then
    Vulkan_error.raise_error
      (Vulkan_error.context_error ctx "fence is still pending") ;
  reset_fence ctx device fence.handle ;
  check ctx (submit fence.handle) ;
  Atomic.incr submission_count ;
  fence.pending <- true

(** Wait out a pending submission, then destroy [fence]
    (VUID-vkDestroyFence-fence-01120). *)
let destroy_tracked_fence (ctx : string) device fence =
  await_fence ctx device fence ;
  Vulkan_bindings.vkDestroyFence device fence.handle null

(** {1 SPIR-V Compilation} *)

(** A shader that uses subgroup operations ([GL_KHR_shader_subgroup_*], emitted
    by the warp shuffles) needs SPIR-V 1.3, i.e. the Vulkan 1.1 target
    environment. It is requested for those shaders ONLY: Vulkan 1.1 changes the
    storage class of buffer blocks, which the note below keeps away from every
    other shader. The device side is already at 1.2 (Vulkan_api_device). *)
let needs_vulkan_1_1 (glsl_source : string) : bool =
  let needle = "GL_KHR_shader_subgroup" in
  let n = String.length needle and m = String.length glsl_source in
  let rec at i =
    i + n <= m && (String.sub glsl_source i n = needle || at (i + 1))
  in
  at 0

(** Run [prog] with [args] (no shell: [prog] is looked up in [PATH] and every
    argument is passed as is) and return its exit status with its standard
    output and standard error, merged. *)
let run_capturing_output (prog : string) (args : string list) :
    Unix.process_status * string =
  let read_fd, write_fd = Unix.pipe ~cloexec:true () in
  let pid =
    try
      Unix.create_process
        prog
        (Array.of_list (prog :: args))
        Unix.stdin
        write_fd
        write_fd
    with e ->
      Unix.close read_fd ;
      Unix.close write_fd ;
      raise e
  in
  Unix.close write_fd ;
  let ic = Unix.in_channel_of_descr read_fd in
  let output = Buffer.create 256 in
  let rec wait () =
    match Unix.waitpid [] pid with
    | _, status -> status
    | exception Unix.Unix_error (Unix.EINTR, _, _) -> wait ()
  in
  (* The pipe is closed and the child reaped even if reading fails. *)
  let read_result =
    match
      while true do
        Buffer.add_channel output ic 1
      done
    with
    | () -> Ok ()
    | exception End_of_file -> Ok ()
    | exception e -> Error e
  in
  close_in_noerr ic ;
  let status = wait () in
  (match read_result with Ok () -> () | Error e -> raise e) ;
  (status, Buffer.contents output)

let read_binary_file path =
  let ic = open_in_bin path in
  Fun.protect
    ~finally:(fun () -> close_in_noerr ic)
    (fun () -> really_input_string ic (in_channel_length ic))

(** Write [contents] to [path]. The final close flushes the buffer, so it is not
    the [_noerr] variant: a failed flush (a full disk) raises instead of leaving
    a truncated file behind. *)
let write_binary_file path contents =
  let oc = open_out_bin path in
  match
    output_string oc contents ;
    close_out oc
  with
  | () -> ()
  | exception e ->
      close_out_noerr oc ;
      raise e

let remove_quietly path = try Sys.remove path with Sys_error _ -> ()

(** With device logging on, keep a copy of the GLSL and SPIR-V of the last
    compilation in fresh temporary files, and log their paths. *)
let save_debug_copies ~glsl_source ~spirv =
  try
    let debug_glsl = Filename.temp_file "sarek_debug_" ".comp" in
    let debug_spirv = Filename.temp_file "sarek_debug_" ".spv" in
    write_binary_file debug_glsl glsl_source ;
    write_binary_file debug_spirv spirv ;
    Spoc_core.Log.debugf
      Spoc_core.Log.Device
      "[Vulkan] Saved SPIR-V to %s and GLSL to %s for debugging"
      debug_spirv
      debug_glsl
  with Sys_error msg ->
    Spoc_core.Log.debugf
      Spoc_core.Log.Device
      "[Vulkan] Could not save debug copies: %s"
      msg

(** Compile GLSL to SPIR-V with glslangValidator, which must be in [PATH]. The
    tool is run without a shell, so the entry point and the file names reach it
    as single arguments whatever characters they hold. *)
let compile_glsl_to_spirv_cli ~(entry_point : string) (glsl_source : string) :
    string =
  let glsl_file = Filename.temp_file "sarek_" ".comp" in
  let spirv_file = Filename.temp_file "sarek_" ".spv" in
  Fun.protect
    ~finally:(fun () ->
      remove_quietly glsl_file ;
      remove_quietly spirv_file)
    (fun () ->
      write_binary_file glsl_file glsl_source ;
      (* NOTE: Don't use --target-env vulkan1.1 unless needed - it changes
         storage classes from Uniform to StorageBuffer which may cause issues
         with some drivers *)
      let args =
        ["-V"]
        @ (if needs_vulkan_1_1 glsl_source then ["--target-env"; "vulkan1.1"]
           else [])
        @ ["-S"; "comp"; "-e"; entry_point; "-o"; spirv_file; glsl_file]
      in
      Spoc_core.Log.debugf
        Spoc_core.Log.Device
        "[Vulkan] Compiling GLSL to SPIR-V: glslangValidator %s"
        (String.concat " " (List.map Filename.quote args)) ;
      let status, output =
        try run_capturing_output "glslangValidator" args
        with Unix.Unix_error (err, _, _) ->
          (* e.g. ENOENT when glslangValidator is not in PATH: report it as
             the compilation failure callers expect, as the shell's exit
             status 127 used to be *)
          Vulkan_error.raise_error
            (Vulkan_error.compilation_failed
               ""
               (Printf.sprintf
                  "glslangValidator could not be run: %s"
                  (Unix.error_message err)))
      in
      match status with
      | Unix.WEXITED 0 ->
          let spirv = read_binary_file spirv_file in
          Spoc_core.Log.debugf
            Spoc_core.Log.Device
            "[Vulkan] SPIR-V compilation succeeded, file size: %d bytes"
            (String.length spirv) ;
          if Spoc_core.Log.is_enabled Spoc_core.Log.Device then
            save_debug_copies ~glsl_source ~spirv ;
          spirv
      | _ ->
          Vulkan_error.raise_error
            (Vulkan_error.compilation_failed
               ""
               (Printf.sprintf "glslangValidator failed:\n%s" output)))

(** Compile GLSL to SPIR-V using Shaderc if available, otherwise fallback to CLI
*)
let compile_glsl_to_spirv ~(entry_point : string) (glsl_source : string) :
    string =
  if Shaderc.is_available () then begin
    Spoc_core.Log.debug
      Spoc_core.Log.Device
      "[Vulkan] Compiling with libshaderc" ;
    try
      Shaderc.compile_glsl_to_spirv
        ~vulkan_1_1:(needs_vulkan_1_1 glsl_source)
        ~entry_point
        glsl_source
    with e ->
      Spoc_core.Log.errorf
        Spoc_core.Log.Device
        "[Vulkan] libshaderc failed: %s"
        (Printexc.to_string e) ;
      compile_glsl_to_spirv_cli ~entry_point glsl_source
  end
  else begin
    Spoc_core.Log.debug
      Spoc_core.Log.Device
      "[Vulkan] libshaderc not found, using glslangValidator" ;
    compile_glsl_to_spirv_cli ~entry_point glsl_source
  end

(** Check if glslangValidator is available *)
let glslang_available () : bool =
  match run_capturing_output "glslangValidator" ["--version"] with
  | Unix.WEXITED 0, _ -> true
  | _ -> false
  | exception (Unix.Unix_error _ | Sys_error _) -> false
