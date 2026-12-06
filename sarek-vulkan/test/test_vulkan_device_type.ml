(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* #628: [VkPhysicalDeviceProperties.deviceType] to [is_cpu], with no device and
   no driver call. Software rasterisers (lavapipe, SwiftShader) report
   VK_PHYSICAL_DEVICE_TYPE_CPU (4) and must not count as GPUs. *)

open Alcotest

let is_cpu = Sarek_vulkan.Vulkan_api_device.is_cpu_device_type

let test_cpu () = check bool "CPU (4)" true (is_cpu 4)

let test_gpus () =
  check bool "OTHER (0)" false (is_cpu 0) ;
  check bool "INTEGRATED_GPU (1)" false (is_cpu 1) ;
  check bool "DISCRETE_GPU (2)" false (is_cpu 2) ;
  check bool "VIRTUAL_GPU (3)" false (is_cpu 3)

let () =
  run
    "vulkan_device_type"
    [
      ( "is_cpu",
        [test_case "cpu" `Quick test_cpu; test_case "gpus" `Quick test_gpus] );
    ]
