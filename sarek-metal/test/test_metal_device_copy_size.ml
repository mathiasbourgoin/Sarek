(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * #134, structural check runnable without a Mac: the Metal backend's
 * [Memory.device_to_device] used to copy [min src dst] bytes, silently
 * truncating a source larger than its destination. It must now run the shared
 * size check ([check_device_copy_fits], tested behaviourally in
 * spoc/framework/test/test_backend_error.ml and on the Native and Interpreter
 * backends) before its memcpy. The Metal buffer type is abstract behind
 * PLUGIN_BASE and libobjc does not exist off macOS, so the check reads
 * Metal_plugin_base.ml.
 ******************************************************************************)

let source =
  In_channel.with_open_bin "../Metal_plugin_base.ml" In_channel.input_all

let find ?(from = 0) sub =
  try Str.search_forward (Str.regexp_string sub) source from
  with Not_found -> Alcotest.failf "Metal_plugin_base.ml has no %S" sub

(* Text of the definition, from its [let] to its memcpy. *)
let before_copy () =
  let start = find "let device_to_device ~src ~dst =" in
  let copy = find ~from:start "Metal_api.memcpy" in
  String.sub source start (copy - start)

let contains ~sub s =
  try
    ignore (Str.search_forward (Str.regexp_string sub) s 0) ;
    true
  with Not_found -> false

let test_checked_before_copy () =
  Alcotest.(check bool)
    "check_device_copy_fits runs before the memcpy"
    true
    (contains ~sub:"Metal_error.check_device_copy_fits" (before_copy ()))

(* After the memcpy: its arguments. *)
let copy_call () =
  let copy =
    find ~from:(find "let device_to_device ~src ~dst =") "Metal_api.memcpy"
  in
  String.sub source copy (min 200 (String.length source - copy))

let test_check_arguments () =
  let text = before_copy () in
  List.iter
    (fun sub ->
      Alcotest.(check bool)
        ("the check is given " ^ sub)
        true
        (contains ~sub text))
    [
      "~src_elem_size:src.buf.elem_size";
      "~dst_elem_size:dst.buf.elem_size";
      "~src_bytes:byte_size";
      "~dst_bytes:(dst.buf.size * dst.buf.elem_size)";
    ] ;
  Alcotest.(check bool)
    "the memcpy copies the checked size"
    true
    (contains ~sub:"~size:byte_size" (copy_call ()))

let test_no_truncation () =
  Alcotest.(check bool)
    "the copy size is not a min of the two buffers"
    false
    (try
       ignore (Str.search_forward (Str.regexp "\\bmin\\b") (before_copy ()) 0) ;
       true
     with Not_found -> false)

let () =
  Alcotest.run
    "Metal device_to_device size"
    [
      ( "structure",
        [
          Alcotest.test_case
            "size checked before copy"
            `Quick
            test_checked_before_copy;
          Alcotest.test_case "check arguments" `Quick test_check_arguments;
          Alcotest.test_case "no truncating min" `Quick test_no_truncation;
        ] );
    ]
