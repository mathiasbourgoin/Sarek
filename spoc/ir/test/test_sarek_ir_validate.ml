(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

open Sarek_ir_types

let var ?(mutable_ = false) var_id var_name =
  {var_name; var_id; var_type = TInt32; var_mutable = mutable_}

let i32 n = EConst (CInt32 n)

let loop v body = SFor (v, i32 0l, i32 3l, Upto, body)

let test_rejects_loop_counter_assignment () =
  let i = var 1 "i" in
  let stmt = loop i (SAssign (LVar i, i32 2l)) in
  Alcotest.(check bool)
    "loop counter assignment is rejected"
    true
    (match Sarek_ir_validate.validate_stmt stmt with
    | Error (Assigned_loop_variable {name = "i"; id = 1; _}) -> true
    | Ok () | Error _ -> false)

let test_rejects_same_name_unmatched_id () =
  let i = var 1 "i" in
  let mismatched_reference = var 9 "i" in
  let stmt = loop i (SAssign (LVar mismatched_reference, i32 2l)) in
  Alcotest.(check bool)
    "same-name assignment with an unmatched ID is rejected"
    true
    (match Sarek_ir_validate.validate_stmt stmt with
    | Error (Assigned_loop_variable {name = "i"; id = 9; _}) -> true
    | Ok () | Error _ -> false)

let test_allows_shadowing_mutable_binding () =
  let i = var 1 "i" in
  (* Hand-built test IR often leaves var_id at its default value, so exercise
     lexical shadowing even when the IDs collide. *)
  let shadow = var ~mutable_:true 1 "i" in
  let stmt = loop i (SLetMut (shadow, i32 0l, SAssign (LVar shadow, i32 1l))) in
  Alcotest.(check bool)
    "a distinct shadowing binding remains assignable"
    true
    (Sarek_ir_validate.validate_stmt stmt = Ok ())

let test_allows_different_id_shadow_assignment () =
  let i = var 1 "i" in
  let inner_i = var ~mutable_:true 2 "i" in
  let stmt =
    loop i (SLetMut (inner_i, i32 0l, SAssign (LVar inner_i, i32 1l)))
  in
  Alcotest.(check bool)
    "assignment to the different-ID inner binding is allowed"
    true
    (Sarek_ir_validate.validate_stmt stmt = Ok ())

let test_rejects_outer_counter_assignment_in_nested_loop () =
  let i = var 1 "i" in
  let j = var 2 "j" in
  let stmt = loop i (loop j (SAssign (LVar i, i32 2l))) in
  Alcotest.(check bool)
    "nested loop cannot assign to outer counter"
    true
    (match Sarek_ir_validate.validate_stmt stmt with
    | Error (Assigned_loop_variable {name = "i"; id = 1; _}) -> true
    | Ok () | Error _ -> false)

let test_rejects_outer_counter_assignment_through_same_name_let () =
  let i = var 1 "i" in
  let inner_i = var ~mutable_:true 2 "i" in
  let stmt = loop i (SLetMut (inner_i, i32 0l, SAssign (LVar i, i32 2l))) in
  Alcotest.(check bool)
    "same-name let with a different ID does not hide the outer counter"
    true
    (match Sarek_ir_validate.validate_stmt stmt with
    | Error (Assigned_loop_variable {name = "i"; id = 1; _}) -> true
    | Ok () | Error _ -> false)

let test_rejects_assignment_under_if_and_while () =
  let i = var 1 "i" in
  let assign = SAssign (LVar i, i32 2l) in
  let stmt =
    loop
      i
      (SIf
         ( EConst (CBool true),
           SWhile (EConst (CBool false), assign),
           Some assign ))
  in
  Alcotest.(check bool)
    "assignments under if and while remain visible"
    true
    (match Sarek_ir_validate.validate_stmt stmt with
    | Error (Assigned_loop_variable {name = "i"; id = 1; _}) -> true
    | Ok () | Error _ -> false)

let test_match_pattern_shadows_loop_name () =
  let i = var 1 "i" in
  let pattern_var = var 2 "i" in
  let stmt =
    loop
      i
      (SMatch
         ( i32 0l,
           [(PConstr ("Some", ["i"]), SAssign (LVar pattern_var, i32 2l))] ))
  in
  Alcotest.(check bool)
    "pattern binding shadows the loop counter name"
    true
    (Sarek_ir_validate.validate_stmt stmt = Ok ())

let test_validates_helper_bodies () =
  let i = var 1 "i" in
  let kernel =
    {
      kern_name = "helper_loop";
      kern_params = [];
      kern_locals = [];
      kern_body = SEmpty;
      kern_types = [];
      kern_variants = [];
      kern_funcs =
        [
          {
            hf_name = "helper";
            hf_params = [];
            hf_ret_type = TUnit;
            hf_body = loop i (SAssign (LVar i, i32 2l));
          };
        ];
      kern_native_fn = None;
      kern_launch_bounds = None;
    }
  in
  Alcotest.(check bool)
    "helper loop counter assignment is rejected"
    true
    (match Sarek_ir_validate.validate_kernel kernel with
    | Error (Assigned_loop_variable {name = "i"; id = 1; _}) -> true
    | Ok () | Error _ -> false)

let () =
  Alcotest.run
    "Sarek_ir_validate"
    [
      ( "loop-counter immutability",
        [
          Alcotest.test_case
            "reject assignment"
            `Quick
            test_rejects_loop_counter_assignment;
          Alcotest.test_case
            "reject same-name unmatched ID"
            `Quick
            test_rejects_same_name_unmatched_id;
          Alcotest.test_case
            "allow distinct shadow"
            `Quick
            test_allows_shadowing_mutable_binding;
          Alcotest.test_case
            "allow different-ID shadow write"
            `Quick
            test_allows_different_id_shadow_assignment;
          Alcotest.test_case
            "nested outer assignment"
            `Quick
            test_rejects_outer_counter_assignment_in_nested_loop;
          Alcotest.test_case
            "same-name let preserves outer identity"
            `Quick
            test_rejects_outer_counter_assignment_through_same_name_let;
          Alcotest.test_case
            "assignments under if and while"
            `Quick
            test_rejects_assignment_under_if_and_while;
          Alcotest.test_case
            "match pattern shadowing"
            `Quick
            test_match_pattern_shadows_loop_name;
          Alcotest.test_case
            "validate helper body"
            `Quick
            test_validates_helper_bodies;
        ] );
    ]
