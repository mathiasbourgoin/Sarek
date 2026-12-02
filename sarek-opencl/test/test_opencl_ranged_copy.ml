(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

open Sarek_opencl
module Backend = Opencl_plugin_base.Opencl

let ptr a = Ctypes.raw_address_of_ptr (Spoc_core.Memory.borrow_bigarray_ptr a)

let is_refusal f =
  try
    f () ;
    false
  with
  | Sarek_backend_error.Backend_error.Backend_error
      (Sarek_backend_error.Backend_error.Plugin
         {error = Sarek_backend_error.Backend_error.Feature_not_supported _; _})
  ->
    true

let is_invalid f =
  try
    f () ;
    false
  with Invalid_argument _ -> true

let check_device device =
  let open Bigarray in
  let buffer = Backend.Memory.alloc device 8 int32 in
  let original = Array1.create int32 c_layout 8 in
  let input = Array1.create int32 c_layout 3 in
  let output = Array1.create int32 c_layout 8 in
  for i = 0 to 7 do
    original.{i} <- Int32.of_int (10 + i)
  done ;
  for i = 0 to 2 do
    input.{i} <- Int32.of_int (100 + i)
  done ;
  Backend.Memory.host_to_device ~src:original ~dst:buffer ;
  Backend.Async.host_to_device
    ~src_ptr:(ptr input)
    ~dst:buffer
    ~dst_offset:8
    ~byte_size:12
    ~stream:None ;
  Backend.Async.device_to_host
    ~src:buffer
    ~src_offset:0
    ~dst_ptr:(ptr output)
    ~byte_size:32
    ~stream:None ;
  Array.iteri
    (fun i value ->
      Alcotest.(check int32)
        (Printf.sprintf "write index %d" i)
        value
        output.{i})
    [|10l; 11l; 100l; 101l; 102l; 15l; 16l; 17l|] ;
  for i = 0 to 7 do
    output.{i} <- -1l
  done ;
  Backend.Async.device_to_host
    ~src:buffer
    ~src_offset:12
    ~dst_ptr:(Nativeint.add (ptr output) 4n)
    ~byte_size:8
    ~stream:None ;
  Alcotest.(check (list int32))
    "read range and sentinels"
    [-1l; 101l; 102l; -1l]
    [output.{0}; output.{1}; output.{2}; output.{3}] ;
  Backend.Async.host_to_device
    ~src_ptr:(ptr input)
    ~dst:buffer
    ~dst_offset:32
    ~byte_size:0
    ~stream:None ;
  Alcotest.check_raises
    "bounds"
    (Invalid_argument "OpenCL ranged copy: out of bounds")
    (fun () ->
      Backend.Async.host_to_device
        ~src_ptr:(ptr input)
        ~dst:buffer
        ~dst_offset:31
        ~byte_size:4
        ~stream:None) ;
  let stream = Backend.Stream.create device in
  let refused =
    is_refusal (fun () ->
        Backend.Async.host_to_device
          ~src_ptr:(ptr input)
          ~dst:buffer
          ~dst_offset:0
          ~byte_size:4
          ~stream:(Some stream))
  in
  Alcotest.(check bool) "asynchronous copy refused" true refused ;
  Backend.Stream.destroy stream ;
  Backend.Memory.free buffer ;
  (* An overlapping USE_HOST_PTR range is a caller error in both directions
     (OpenCL leaves the copy undefined): Invalid_argument, never a copy. *)
  let raw = Opencl_api.Device.get (Backend.Device.id device) in
  let align = raw.Opencl_api.Device.mem_base_addr_align in
  let backing = Array1.create int32 c_layout (8 + (align / 4) + 1) in
  let rec aligned i =
    let a = Array1.sub backing i 8 in
    if Nativeint.rem (ptr a) (Nativeint.of_int align) = 0n then a
    else aligned (i + 1)
  in
  if align > 0 then begin
    let a = aligned 0 in
    let allocated =
      Opencl_plugin_base.For_testing.host_ptr_on_any_device := true ;
      Fun.protect
        ~finally:(fun () ->
          Opencl_plugin_base.For_testing.host_ptr_on_any_device := false)
        (fun () -> Backend.Memory.alloc_host_ptr device a int32)
    in
    match allocated with
    | Error _ -> Alcotest.fail "aligned host allocation refused"
    | Ok alias ->
        Alcotest.(check bool)
          "aliased upload refused"
          true
          (is_invalid (fun () ->
               Backend.Async.host_to_device
                 ~src_ptr:(ptr a)
                 ~dst:alias
                 ~dst_offset:4
                 ~byte_size:8
                 ~stream:None)) ;
        Alcotest.(check bool)
          "aliased download refused"
          true
          (is_invalid (fun () ->
               Backend.Async.device_to_host
                 ~src:alias
                 ~src_offset:4
                 ~dst_ptr:(ptr a)
                 ~byte_size:8
                 ~stream:None)) ;
        Backend.Memory.free alias
  end

let all_devices () =
  if not (Backend.is_available ()) then Alcotest.skip () ;
  Backend.Device.init () ;
  for i = 0 to Backend.Device.count () - 1 do
    let device = Backend.Device.get i in
    Printf.printf "checking %s\n%!" (Backend.Device.name device) ;
    check_device device
  done

let () =
  Alcotest.run
    "OpenCL ranged transfers"
    [("transfers", [Alcotest.test_case "all devices" `Quick all_devices])]
