(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* #134: the Vulkan backend has no device-to-device copy of its own. Its
   [Memory.device_to_device] refuses with a structured Feature_not_supported
   error, before it reads either buffer, instead of copying anything.
   [Spoc_core.Memory.device_to_device] does not use it: it copies through the
   host on every backend. No Vulkan device is needed. *)

module E = Sarek_backend_error.Backend_error

let test_refused () =
  match Sarek_vulkan.Vulkan_api.Memory.device_to_device ~src:() ~dst:() with
  | () -> Alcotest.fail "device_to_device did not refuse"
  | exception
      E.Backend_error
        (E.Plugin
           {backend = "Vulkan"; error = E.Feature_not_supported {feature; _}})
    ->
      Alcotest.(check string)
        "the refused feature"
        "device_to_device transfer"
        feature

let () =
  Alcotest.run
    "Vulkan device_to_device"
    [("unsupported", [Alcotest.test_case "refused" `Quick test_refused])]
