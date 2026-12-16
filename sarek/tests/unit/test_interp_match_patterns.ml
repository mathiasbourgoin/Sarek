(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** The Interpreter's variable and tuple match patterns (found with #605).

    The lowering encodes [match e with x -> ...] as [PConstr ("", [x])] and a
    tuple pattern as [PConstr ("tuple", vars)]. The Interpreter read both as
    constructors: [variant_tag_of_ctor ""] is [0], so a variable arm was
    selected WITHOUT binding its variable when the scrutinee decoded to tag 0 (a
    float, a record, a tuple, the int 0) and failed with "Unbound variable"; any
    other scrutinee raised "Pattern match failure". Hand-built IR, value and
    statement position, and the clean errors of a malformed tuple pattern. *)

open Sarek_ir_types
module Interp = Sarek.Sarek_ir_interp

let mk_var name id ty =
  {var_name = name; var_id = id; var_type = ty; var_mutable = false}

let o_var = mk_var "o" 0 (TVec TFloat32)

let o_param =
  DParam (o_var, Some {arr_elttype = TFloat32; arr_memspace = Global})

let a_var = mk_var "a" 1 TFloat32

let kernel name body =
  {
    default_kernel with
    kern_name = name;
    kern_params = [o_param];
    kern_body = body;
  }

let run k =
  let out = Array.make 4 (Interp.VFloat32 0.0) in
  Interp.run_kernel
    k
    ~block:(1, 1, 1)
    ~grid:(1, 1, 1)
    [("o", Interp.ArgArray out)] ;
  out

let f32 x = Interp.VFloat32 x

(* o.(1) <- (match 2.5 with a -> a) *)
let test_ematch_float () =
  let out =
    run
      (kernel
         "ematch_float"
         (SAssign
            ( LArrayElem ("o", EConst (CInt32 1l)),
              EMatch (EConst (CFloat32 2.5), [(PConstr ("", ["a"]), EVar a_var)])
            )))
  in
  Alcotest.(check bool) "o.(1) = 2.5" true (out.(1) = f32 2.5)

(* o.(match 0 with a -> a) <- 1.0: the scrutinee decodes to tag 0, the case
   that used to select the arm without binding [a]. *)
let test_ematch_int_zero () =
  let a = mk_var "a" 1 TInt32 in
  let out =
    run
      (kernel
         "ematch_int_zero"
         (SAssign
            ( LArrayElem
                ( "o",
                  EMatch (EConst (CInt32 0l), [(PConstr ("", ["a"]), EVar a)])
                ),
              EConst (CFloat32 1.0) )))
  in
  Alcotest.(check bool) "o.(0) = 1.0" true (out.(0) = f32 1.0)

(* o.(1) <- (match (1.5, 3.5) with (a, b) -> b), statement position. *)
let test_smatch_tuple () =
  let b = mk_var "b" 2 TFloat32 in
  let out =
    run
      (kernel
         "smatch_tuple"
         (SMatch
            ( ETuple [EConst (CFloat32 1.5); EConst (CFloat32 3.5)],
              [
                ( PConstr ("tuple", ["a"; "b"]),
                  SAssign (LArrayElem ("o", EConst (CInt32 1l)), EVar b) );
              ] )))
  in
  Alcotest.(check bool) "o.(1) = 3.5" true (out.(1) = f32 3.5)

let contains s sub =
  let n = String.length s and m = String.length sub in
  let rec go i = i + m <= n && (String.sub s i m = sub || go (i + 1)) in
  go 0

let refused ~expect scrut vars () =
  let k =
    kernel "tuple_refused" (SMatch (scrut, [(PConstr ("tuple", vars), SEmpty)]))
  in
  match run k with
  | _ -> Alcotest.failf "accepted; expected a %S failure" expect
  | exception e ->
      let msg = Printexc.to_string e in
      if not (contains msg expect) then
        Alcotest.failf "expected a %S failure, got %s" expect msg

let () =
  Alcotest.run
    "interp_match_patterns"
    [
      ( "variable pattern",
        [
          Alcotest.test_case "EMatch on a float" `Quick test_ematch_float;
          Alcotest.test_case "EMatch on the int 0" `Quick test_ematch_int_zero;
        ] );
      ( "tuple pattern",
        [
          Alcotest.test_case
            "SMatch binds the components"
            `Quick
            test_smatch_tuple;
          Alcotest.test_case
            "arity mismatch is a clean error"
            `Quick
            (refused
               ~expect:"tuple pattern arity"
               (ETuple [EConst (CInt32 1l); EConst (CInt32 2l)])
               ["a"]);
          Alcotest.test_case
            "a non-tuple scrutinee is a clean error"
            `Quick
            (refused
               ~expect:"tuple pattern on a non-tuple"
               (EConst (CInt32 1l))
               ["a"; "b"]);
        ] );
    ]
