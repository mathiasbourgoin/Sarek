(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* #600: [Device.best_of] prefers a GPU over a CPU device, keeps the framework
   order (CUDA, then OpenCL, then enumeration order) among GPUs, and falls back
   to the CPU devices when there is no GPU. Stub devices only; no backend is
   touched. *)

open Spoc_core

let caps ~is_cpu : Spoc_framework.Framework_sig.capabilities =
  {
    max_threads_per_block = 256;
    max_block_dims = (256, 256, 64);
    max_grid_dims = (65535, 65535, 65535);
    shared_mem_per_block = 16384;
    total_global_mem = 1073741824L;
    compute_capability = (0, 0);
    device_features = [];
    coopmat = None;
    supports_atomics = true;
    warp_size = 32;
    max_registers_per_block = 16384;
    clock_rate_khz = 1000000;
    multiprocessor_count = 4;
    is_cpu;
  }

let dev ~id ~framework ~is_cpu : Device.t =
  {
    id;
    backend_id = 0;
    name = Printf.sprintf "%s-%d" framework id;
    framework;
    capabilities = caps ~is_cpu;
  }

let check name cond = if not cond then failwith ("test_device_best: " ^ name)

let best_id devices =
  match Device.best_of (Array.of_list devices) with
  | Some d -> d.Device.id
  | None -> -1

let () =
  check "empty gives None" (Device.best_of [||] = None) ;
  (* The #600 case: a CPU OpenCL runtime enumerated before a HIP GPU. *)
  check
    "CPU OpenCL + HIP GPU gives the HIP GPU"
    (best_id
       [
         dev ~id:0 ~framework:"OpenCL" ~is_cpu:true;
         dev ~id:1 ~framework:"HIP" ~is_cpu:false;
       ]
    = 1) ;
  check
    "CPU OpenCL + Vulkan GPU + Native gives the Vulkan GPU"
    (best_id
       [
         dev ~id:0 ~framework:"OpenCL" ~is_cpu:true;
         dev ~id:1 ~framework:"Vulkan" ~is_cpu:false;
         dev ~id:2 ~framework:"Native" ~is_cpu:true;
       ]
    = 1) ;
  (* No GPU: CPU fallback, with the CPU OpenCL runtime first as before. *)
  check
    "only CPU devices: CPU OpenCL preferred"
    (best_id
       [
         dev ~id:0 ~framework:"Native" ~is_cpu:true;
         dev ~id:1 ~framework:"OpenCL" ~is_cpu:true;
       ]
    = 1) ;
  check
    "only CPU devices without OpenCL: first device"
    (best_id
       [
         dev ~id:0 ~framework:"Native" ~is_cpu:true;
         dev ~id:1 ~framework:"Interpreter" ~is_cpu:true;
       ]
    = 0) ;
  (* GPU order is preserved. *)
  check
    "CUDA beats OpenCL and HIP GPUs"
    (best_id
       [
         dev ~id:0 ~framework:"HIP" ~is_cpu:false;
         dev ~id:1 ~framework:"OpenCL" ~is_cpu:false;
         dev ~id:2 ~framework:"CUDA/PTX" ~is_cpu:false;
       ]
    = 2) ;
  check
    "OpenCL GPU beats HIP GPU"
    (best_id
       [
         dev ~id:0 ~framework:"HIP" ~is_cpu:false;
         dev ~id:1 ~framework:"OpenCL" ~is_cpu:false;
       ]
    = 1) ;
  check
    "other GPUs keep enumeration order"
    (best_id
       [
         dev ~id:0 ~framework:"HIP" ~is_cpu:false;
         dev ~id:1 ~framework:"Vulkan" ~is_cpu:false;
         dev ~id:2 ~framework:"Metal" ~is_cpu:false;
       ]
    = 0) ;
  check
    "first of two OpenCL GPUs"
    (best_id
       [
         dev ~id:0 ~framework:"OpenCL" ~is_cpu:false;
         dev ~id:1 ~framework:"OpenCL" ~is_cpu:false;
       ]
    = 0) ;
  print_endline "Device.best_of: OK"
