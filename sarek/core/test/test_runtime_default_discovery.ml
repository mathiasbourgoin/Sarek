(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* #518: with no [?framework], [Runtime.all_devices] and [Runtime.init_device]
   must discover every backend [Device.init] knows by default, not only CUDA and
   OpenCL. Only the Native backend is linked here, so the old
   [["CUDA"; "OpenCL"]] default found no device at all. No GPU is touched. *)

open Spoc_core

(* Force registration of the Native backend before Device.init. *)
let () = ignore (Lazy.force Sarek_native.Native_plugin.registered_backend)

let check name cond =
  if not cond then failwith ("test_runtime_default_discovery: " ^ name)

let () =
  Device.reset () ;
  let devs = Runtime.all_devices () in
  check "Native device discovered by all_devices ()" (Array.length devs > 0) ;
  check
    "only Native devices are present"
    (Array.for_all (fun (d : Device.t) -> Device.is_native d) devs) ;
  Device.reset () ;
  let dev = Runtime.init_device () in
  check "init_device () picks the Native device" (Device.is_native dev) ;
  (* An explicit framework keeps its meaning. *)
  Device.reset () ;
  check
    "explicit framework with no backend gives no device"
    (Array.length (Runtime.all_devices ~framework:"CUDA" ()) = 0) ;
  Device.reset () ;
  check
    "init_device fails when nothing is found"
    (match Runtime.init_device ~framework:"CUDA" () with
    | _ -> false
    | exception Failure _ -> true) ;
  Device.reset () ;
  print_endline "Runtime default discovery: OK"
