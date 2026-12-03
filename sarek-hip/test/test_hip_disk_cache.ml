(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * The HIP persistent code-object cache across processes (#481).
 *
 * The test re-executes itself as a child process for every compilation it
 * observes, with its own fresh cache directory, and reads back how many hiprtc
 * compilations the child's own compile performed (the child may compile other
 * things at start-up, so it reports the difference around its compile only).
 *
 * Runs on the first HIP device, which must be a discrete GPU: an integrated
 * one is skipped, never loaded. The wrong-ISA case only cross-compiles for
 * gfx1036; that object is planted in the cache and the discrete GPU must
 * reject it. Self-skips without HIP.
 ******************************************************************************)

module H = Sarek_hip.Hip_api
module Code_cache = Sarek_hip.Hip_code_cache
module D = Sarek_hip.Hip_disk_cache
module Cache = Spoc_framework_registry.Framework_cache
module Device = Spoc_core.Device
module Memory = Spoc_core.Memory
module Runtime = Spoc_core.Runtime

let () = Sarek_hip.Hip_plugin.register ()

let name = "k"

let source =
  {|extern "C" __global__ void k(float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = (float)(i * 3 + 1);
}|}

(* Same program, another kernel name: loads, but has no [k]. *)
let other_source =
  {|extern "C" __global__ void other(float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = 0.0f;
}|}

let n = 256

let failures = ref 0

let report label ok detail =
  if not ok then incr failures ;
  Printf.printf
    "    %-58s : %s%s\n%!"
    label
    (if ok then "OK" else "FAIL")
    detail

let hip_device () =
  match Array.to_list (Device.by_framework "HIP") with
  | dev :: _ -> Some dev
  | [] -> None

(* ---------------------------------------------------------------- *)
(* Child: one counted compile, then (plain mode) one launch.        *)
(* ---------------------------------------------------------------- *)

let checksum dev =
  let buf = Memory.alloc dev n Bigarray.float32 in
  Runtime.run
    dev
    ~name
    ~source
    ~args:[Runtime.ArgBuffer buf; Runtime.ArgInt32 (Int32.of_int n)]
    ~grid:(Runtime.dims1d 1)
    ~block:(Runtime.dims1d n)
    () ;
  let out = Bigarray.Array1.create Bigarray.float32 Bigarray.c_layout n in
  Memory.device_to_host ~src:buf ~dst:out ;
  String.concat
    ","
    (List.init n (fun i -> Printf.sprintf "%h" (Bigarray.Array1.get out i)))
  |> Digest.string |> Digest.to_hex

let child mode =
  match hip_device () with
  | None ->
      print_endline "RESULT none" ;
      exit 2
  | Some dev ->
      let hd = H.Device.get dev.Device.backend_id in
      let options =
        match mode with
        | "include" -> ["-I" ^ Filename.get_temp_dir_name ()]
        | _ -> []
      in
      let before = Sarek_hip.Hip_rtc.compilation_count () in
      let t0 = Unix.gettimeofday () in
      ignore (H.Kernel.compile_with_options hd ~name ~source ~options) ;
      let elapsed = Unix.gettimeofday () -. t0 in
      let delta = Sarek_hip.Hip_rtc.compilation_count () - before in
      (* Information only (not asserted): the compile time, for measuring the
         cache by hand with [child plain]. *)
      Printf.printf "COMPILE_MS %.3f\n" (elapsed *. 1000.) ;
      let sum = if mode = "plain" then checksum dev else "-" in
      Printf.printf "RESULT %d %s\n%!" delta sum ;
      exit 0

(* ---------------------------------------------------------------- *)
(* Parent                                                            *)
(* ---------------------------------------------------------------- *)

type outcome = {compilations : int; sum : string}

let run_child ?(env = []) mode =
  let base =
    Array.to_list (Unix.environment ())
    |> List.filter (fun kv ->
        not
          (List.exists
             (fun (k, _) -> String.starts_with ~prefix:(k ^ "=") kv)
             env))
  in
  let env = Array.of_list (base @ List.map (fun (k, v) -> k ^ "=" ^ v) env) in
  let out_read, out_write = Unix.pipe ~cloexec:true () in
  let pid =
    Unix.create_process_env
      Sys.executable_name
      [|Sys.executable_name; "child"; mode|]
      env
      Unix.stdin
      out_write
      Unix.stderr
  in
  Unix.close out_write ;
  let text = In_channel.input_all (Unix.in_channel_of_descr out_read) in
  Unix.close out_read ;
  let _, status = Unix.waitpid [] pid in
  let result =
    List.find_map
      (fun line ->
        match String.split_on_char ' ' line with
        | ["RESULT"; c; s] -> Some {compilations = int_of_string c; sum = s}
        | _ -> None)
      (String.split_on_char '\n' text)
  in
  match (status, result) with
  | Unix.WEXITED 0, Some r -> r
  | _ ->
      Printf.printf "child %s failed; output:\n%s\n%!" mode text ;
      exit 1

let cache_dir () = Filename.concat (Sys.getenv "XDG_CACHE_HOME") "spoc"

let entries () =
  let dir = cache_dir () in
  if Sys.file_exists dir then
    Sys.readdir dir |> Array.to_list
    |> List.filter (fun f -> not (String.starts_with ~prefix:"." f))
    |> List.sort compare
  else []

let read_file path = In_channel.with_open_bin path In_channel.input_all

let write_file path data =
  Out_channel.with_open_bin path (fun oc -> output_string oc data)

(* EF_AMDGPU_MACH, the low byte of an AMDGPU ELF64 header's e_flags (offset
   48, little-endian): 0x45 is gfx1036, 0x41 gfx1100. *)
let elf_mach code =
  if String.length code >= 52 && String.sub code 0 4 = "\127ELF" then
    Some (Char.code code.[48])
  else None

let gfx1036_mach = 0x45

(* A rewritten entry is a sealed code object (hiprtc output is not assumed to
   be byte-identical from run to run). *)
let valid_entry path =
  match D.unseal (read_file path) with
  | Some code -> elf_mach code <> None
  | None -> false

let check_compiles label expected (r : outcome) =
  report
    label
    (r.compilations = expected)
    (Printf.sprintf
       " — %d hiprtc compilation(s), expected %d"
       r.compilations
       expected)

let rec remove_tree path =
  if Sys.is_directory path then begin
    Array.iter
      (fun f -> remove_tree (Filename.concat path f))
      (Sys.readdir path) ;
    Sys.rmdir path
  end
  else Sys.remove path

let parent dev =
  let hd = H.Device.get dev.Device.backend_id in
  let cdev = H.Kernel.cache_device hd in
  let dir = Filename.temp_dir ~perms:0o700 "sarek-hip-disk-cache" "" in
  (* Removed on every exit, early failures included. *)
  at_exit (fun () ->
      if Sys.file_exists dir then
        try
          (try Unix.chmod (Filename.concat dir "spoc") 0o700
           with Unix.Unix_error _ -> ()) ;
          remove_tree dir
        with Sys_error _ | Unix.Unix_error _ -> ()) ;
  Unix.putenv "XDG_CACHE_HOME" dir ;
  Unix.putenv "SAREK_DISK_CACHE" "1" ;
  Printf.printf
    "  HIP code-object disk cache (%s, cache %s)\n%!"
    hd.H.Device.name
    dir ;
  let arch = Code_cache.arch cdev in
  report
    "gcnArchName read through hipGetDevicePropertiesR0600"
    (arch <> None)
    (Printf.sprintf " — %s" (Option.value arch ~default:"none")) ;
  let key =
    match Code_cache.key cdev ~name ~source ~options:[] with
    | Some k -> k
    | None ->
        report "identity available (key computed)" false "" ;
        exit 1
  in
  let entry = Filename.concat (cache_dir ()) key in
  (* AC-2 first, on an empty directory: the reference output, no entry. *)
  let reference = run_child ~env:[("SAREK_DISK_CACHE", "0")] "plain" in
  check_compiles "SAREK_DISK_CACHE=0: compiles" 1 reference ;
  report "SAREK_DISK_CACHE=0: writes nothing" (entries () = []) "" ;
  (* AC-1: miss then hit in a new process. *)
  let first = run_child "plain" in
  check_compiles "first process: compiles" 1 first ;
  report "first process: stores one entry" (entries () = [key]) "" ;
  let second = run_child "plain" in
  check_compiles "second process: loads from disk, no hiprtc" 0 second ;
  report
    "cached object computes what a fresh one does"
    (second.sum = reference.sum)
    "" ;
  let stored = read_file entry in
  let disabled = run_child ~env:[("SAREK_DISK_CACHE", "0")] "plain" in
  check_compiles "SAREK_DISK_CACHE=0 with an entry: compiles" 1 disabled ;
  report
    "SAREK_DISK_CACHE=0 with an entry: entry untouched"
    (read_file entry = stored && entries () = [key])
    "" ;
  (* AC-5: truncated entry. *)
  write_file entry (String.sub stored 0 (String.length stored / 2)) ;
  check_compiles "truncated entry: one recompilation" 1 (run_child "plain") ;
  report "truncated entry: rewritten" (valid_entry entry) "" ;
  (* AC-6: an entry with a valid seal holding another ISA. *)
  let foreign =
    Sarek_hip.Hip_rtc.compile_to_code_object ~name ~arch:"gfx1036" source
  in
  let mach = elf_mach foreign in
  report
    "planted object really is gfx1036 (ELF e_flags)"
    (mach = Some gfx1036_mach)
    (Printf.sprintf
       " — EF_AMDGPU_MACH %s"
       (match mach with Some m -> Printf.sprintf "0x%02x" m | None -> "none")) ;
  if mach = Some gfx1036_mach then begin
    write_file entry (D.seal foreign) ;
    let r = run_child "plain" in
    check_compiles "gfx1036 entry on this GPU: one recompilation" 1 r ;
    report "gfx1036 entry: output correct" (r.sum = reference.sum) "" ;
    report
      "gfx1036 entry: overwritten"
      (valid_entry entry && D.unseal (read_file entry) <> Some foreign)
      ""
  end ;
  (* AC-11: an entry that loads but has no such kernel. *)
  let other =
    Sarek_hip.Hip_rtc.compile_to_code_object ~name:"other" other_source
  in
  write_file entry (D.seal other) ;
  let r = run_child "plain" in
  check_compiles "entry without the kernel: one recompilation" 1 r ;
  report
    "entry without the kernel: overwritten"
    (valid_entry entry && D.unseal (read_file entry) <> Some other)
    "" ;
  check_compiles "after recovery: hit again" 0 (run_child "plain") ;
  (* AC-8: include options bypass the cache. *)
  check_compiles
    "include option, first process: compiles"
    1
    (run_child "include") ;
  check_compiles
    "include option, second process: compiles again"
    1
    (run_child "include") ;
  report "include option: no entry written" (entries () = [key]) "" ;
  (* AC-10: an untrusted directory is neither read nor written. *)
  Unix.chmod (cache_dir ()) 0o777 ;
  Unix.rename entry (entry ^ ".hidden") ;
  check_compiles "untrusted dir: compiles" 1 (run_child "plain") ;
  report "untrusted dir: no entry written" (entries () = [key ^ ".hidden"]) "" ;
  Unix.rename (entry ^ ".hidden") entry ;
  check_compiles "untrusted dir, entry present: not read" 1 (run_child "plain") ;
  Unix.chmod (cache_dir ()) 0o700 ;
  report "untrusted dir: nothing written" (entries () = [key]) "" ;
  (* AC-7: a source that does not compile propagates and stores nothing. *)
  let bad = "extern \"C\" __global__ void k(float* x) { x[0] = ; }" in
  let raised =
    match H.Kernel.compile hd ~name ~source:bad with
    | _ -> false
    | exception Sarek_hip.Hip_error.Hip_error _ -> true
  in
  report "bad source: compile error propagates" raised "" ;
  report "bad source: nothing written" (entries () = [key]) "" ;
  if !failures = 0 then begin
    print_endline "  HIP code-object disk cache: PASS" ;
    exit 0
  end
  else begin
    Printf.printf "  HIP code-object disk cache: %d FAILURE(S)\n" !failures ;
    exit 1
  end

let () =
  match Array.to_list Sys.argv with
  | [_; "child"; mode] -> child mode
  | _ -> (
      if Sarek_hip.Hip_shared.is_disabled () || not (H.is_available ()) then begin
        print_endline "test_hip_disk_cache SKIPPED (no HIP)" ;
        exit 0
      end ;
      match hip_device () with
      | None ->
          print_endline "test_hip_disk_cache SKIPPED (no HIP device)" ;
          exit 0
      | Some dev when (H.Device.get dev.Device.backend_id).H.Device.integrated
        ->
          print_endline
            "test_hip_disk_cache SKIPPED (first HIP device is integrated)" ;
          exit 0
      | Some dev -> parent dev)
