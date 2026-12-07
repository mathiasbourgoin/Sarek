(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* #134: [Cuda_api.Memory.device_to_device] copied [src.size * src.elem_size]
   bytes whatever the destination's size, writing past the end of a smaller
   destination. It now refuses before it touches the driver, so the refusal is
   checked here on buffers that name no real allocation, without a GPU. *)

module C = Sarek_cuda.Cuda_api
module E = Sarek_backend_error.Backend_error

let fake_device : C.Device.t =
  {
    id = 0;
    handle = 0;
    context = Ctypes.from_voidp Sarek_cuda.Cuda_types.cu_context Ctypes.null;
    name = "no device";
    total_mem = 0L;
    compute_capability = (0, 0);
    max_threads_per_block = 0;
    max_block_dims = (0, 0, 0);
    max_grid_dims = (0, 0, 0);
    shared_mem_per_block = 0;
    warp_size = 32;
    multiprocessor_count = 0;
  }

let fake_buffer ~size ~elem_size : float C.Memory.buffer =
  {ptr = Unsigned.UInt64.zero; size; elem_size; device = fake_device}

let expect_refused what ~src ~dst =
  match C.Memory.device_to_device ~src ~dst with
  | () -> Alcotest.failf "%s: copy was not refused" what
  | exception
      E.Backend_error
        (E.Runtime
           {backend = "CUDA"; error = E.Memory_copy_failed {direction; _}}) ->
      Alcotest.(check string) what "device-to-device" direction
  | exception e ->
      Alcotest.failf
        "%s: expected a CUDA Memory_copy_failed refusal before any driver \
         call, got %s"
        what
        (Printexc.to_string e)

let test_larger_source () =
  expect_refused
    "16 floats into 8"
    ~src:(fake_buffer ~size:16 ~elem_size:4)
    ~dst:(fake_buffer ~size:8 ~elem_size:4)

let test_elem_size_differs () =
  expect_refused
    "element size 4 into 8"
    ~src:(fake_buffer ~size:4 ~elem_size:4)
    ~dst:(fake_buffer ~size:4 ~elem_size:8)

let () =
  Alcotest.run
    "CUDA device_to_device size"
    [
      ( "refusal",
        [
          Alcotest.test_case "larger source" `Quick test_larger_source;
          Alcotest.test_case
            "element size differs"
            `Quick
            test_elem_size_differs;
        ] );
    ]
