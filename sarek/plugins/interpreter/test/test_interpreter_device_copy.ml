(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* #134: the backend-level [Memory.device_to_device] copies the whole source or
   refuses. It used to copy [min src dst] elements, silently dropping the tail
   of a source larger than its destination. *)

module M = Sarek_interpreter.Interpreter_plugin_base.Interpreter
module E = Spoc_framework.Backend_error

let device () =
  M.Device.init () ;
  M.Device.get 0

let float32_buffer dev values =
  let buf = M.Memory.alloc dev (Array.length values) Bigarray.float32 in
  M.Memory.host_to_device
    ~src:(Bigarray.Array1.of_array Bigarray.float32 Bigarray.c_layout values)
    ~dst:buf ;
  buf

let read buf =
  let host =
    Bigarray.Array1.create
      Bigarray.float32
      Bigarray.c_layout
      (M.Memory.size buf)
  in
  M.Memory.device_to_host ~src:buf ~dst:host ;
  Array.init (Bigarray.Array1.dim host) (Bigarray.Array1.get host)

let expect_copy_refused what f =
  match f () with
  | () -> Alcotest.failf "%s: copy was not refused" what
  | exception
      E.Backend_error
        (E.Runtime {error = E.Memory_copy_failed {direction; _}; _}) ->
      Alcotest.(check string) what "device-to-device" direction

let test_larger_source_refused () =
  let dev = device () in
  let src = float32_buffer dev [|1.; 2.; 3.; 4.|] in
  let dst = float32_buffer dev [|0.; 0.|] in
  expect_copy_refused "4 floats into 2" (fun () ->
      M.Memory.device_to_device ~src ~dst) ;
  Alcotest.(check (array (float 0.)))
    "destination untouched"
    [|0.; 0.|]
    (read dst)

let test_smaller_source_copied () =
  let dev = device () in
  let src = float32_buffer dev [|1.; 2.|] in
  let dst = float32_buffer dev [|9.; 9.; 9.|] in
  M.Memory.device_to_device ~src ~dst ;
  Alcotest.(check (array (float 0.)))
    "source copied to the start, tail kept"
    [|1.; 2.; 9.|]
    (read dst)

let test_custom_larger_source_refused () =
  let dev = device () in
  let src : unit M.Memory.buffer =
    M.Memory.alloc_custom dev ~size:4 ~elem_size:8
  in
  let dst : unit M.Memory.buffer =
    M.Memory.alloc_custom dev ~size:3 ~elem_size:8
  in
  expect_copy_refused "32 bytes into 24" (fun () ->
      M.Memory.device_to_device ~src ~dst)

let test_custom_elem_size_differs () =
  let dev = device () in
  let src : unit M.Memory.buffer =
    M.Memory.alloc_custom dev ~size:2 ~elem_size:4
  in
  let dst : unit M.Memory.buffer =
    M.Memory.alloc_custom dev ~size:4 ~elem_size:8
  in
  expect_copy_refused "element size 4 into 8" (fun () ->
      M.Memory.device_to_device ~src ~dst)

let () =
  Alcotest.run
    "Interpreter device_to_device"
    [
      ( "size",
        [
          Alcotest.test_case
            "larger source refused"
            `Quick
            test_larger_source_refused;
          Alcotest.test_case
            "smaller source copied"
            `Quick
            test_smaller_source_copied;
          Alcotest.test_case
            "custom larger source refused"
            `Quick
            test_custom_larger_source_refused;
          Alcotest.test_case
            "custom element size differs"
            `Quick
            test_custom_elem_size_differs;
        ] );
    ]
