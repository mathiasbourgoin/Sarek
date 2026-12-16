(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** Issue #605: on PTX, a pattern variable bound by a statement-level [match]
    shared the register of the scrutinee. When an arm assigned the scrutinee's
    source, the pattern variable saw the new value:

    {v
    let n = mut p in match n with a -> n := n + 8l; o.(a) <- 1.0
    v}

    stored to [o[p + 8]] instead of [o[p]]. The same class as #574 (an [SLet]
    alias), through [SMatch]. The scrutinee is now copied at the match when a
    pattern binds a variable and the scrutinee's source (or a pattern variable)
    is assigned in the kernel.

    Each witness has an Interpreter half (the value oracle: [o[p] = 1.0],
    [o[p + 8]] untouched) and a PTX half (the store index register is written
    once, by a copy made before the update). The negative control checks that an
    unassigned scrutinee is still bound without a copy. CPU-only: PTX is text
    generation. *)

open Sarek_ir_types
module Interp = Sarek.Sarek_ir_interp
module Std = Sarek_stdlib.Std

(** {1 Kernels} *)

(* The kernel of the issue, through the PPX. *)
let issue_kernel =
  [%kernel
    fun (o : float32 vector) (p : int32) ->
      let n = mut p in
      match n with
      | a ->
          n := n + 8l ;
          o.(a) <- 1.0]

(* Negative control: the scrutinee is a parameter nothing assigns. *)
let unassigned_kernel =
  [%kernel
    fun (o : float32 vector) (p : int32) -> match p with a -> o.(a) <- 1.0]

let ir_of (_, kirc) =
  match kirc.Sarek.Kirc_types.body_ir with
  | Some ir -> ir
  | None -> Alcotest.fail "kernel has no IR"

let mk_var name id ty =
  {var_name = name; var_id = id; var_type = ty; var_mutable = false}

let o_param =
  DParam
    ( mk_var "o" 0 (TVec TFloat32),
      Some {arr_elttype = TFloat32; arr_memspace = Global} )

let p_var = mk_var "p" 1 TInt32

let add8 e = EBinop (Add, e, EConst (CInt32 8l))

let store a = SAssign (LArrayElem ("o", EVar a), EConst (CFloat32 1.0))

let tup = TRecord ("_tup_int32_int32", [("_0", TInt32); ("_1", TInt32)])

let tuple_of e =
  ERecord ("_tup_int32_int32", [("_0", e); ("_1", EConst (CInt32 0l))])

(* Hand-built (not reached from source): a tuple pattern over an assigned
   tuple variable.
   [let r = mut (p, 0) in match r with (a, b) -> r := (p + 8, 0); o.(a) <- 1] *)
let tuple_kernel () =
  let r = mk_var "r" 2 tup in
  let a = mk_var "a" 3 TInt32 in
  {
    default_kernel with
    kern_name = "match_tuple_assigned";
    kern_params = [o_param; DParam (p_var, None)];
    kern_body =
      SLetMut
        ( r,
          tuple_of (EVar p_var),
          SMatch
            ( EVar r,
              [
                ( PConstr ("tuple", ["a"; "b"]),
                  SSeq [SAssign (LVar r, tuple_of (add8 (EVar p_var))); store a]
                );
              ] ) );
  }

let opt_decl = ("m605_opt", [("Pick", [TInt32]); ("Nothing", [])])

let opt_ty = TVariant (fst opt_decl, snd opt_decl)

let pick e = EVariant ("m605_opt", "Pick", [e])

let variant_arms a assign =
  [
    (PConstr ("Pick", ["a"]), SSeq [assign; store a]);
    (PConstr ("Nothing", []), SEmpty);
  ]

(* Hand-built: a variant payload over an assigned variant variable.
   [let s = mut (Pick p) in match s with Pick a -> s := Pick (p + 8); o.(a) <- 1
                                        | Nothing -> ()] *)
let variant_var_kernel () =
  let s = mk_var "s" 2 opt_ty in
  let a = mk_var "a" 3 TInt32 in
  {
    default_kernel with
    kern_name = "match_variant_assigned";
    kern_params = [o_param; DParam (p_var, None)];
    kern_variants = [opt_decl];
    kern_body =
      SLetMut
        ( s,
          pick (EVar p_var),
          SMatch
            (EVar s, variant_arms a (SAssign (LVar s, pick (add8 (EVar p_var)))))
        );
  }

(* Hand-built: the scrutinee is a constructor whose payload is an assigned
   variable ([emit_variant] binds the payload to that variable's register).
   [let n = mut p in match Pick n with Pick a -> n := n + 8; o.(a) <- 1
                                      | Nothing -> ()] *)
let variant_ctor_kernel () =
  let n = mk_var "n" 2 TInt32 in
  let a = mk_var "a" 3 TInt32 in
  {
    default_kernel with
    kern_name = "match_variant_ctor_assigned";
    kern_params = [o_param; DParam (p_var, None)];
    kern_variants = [opt_decl];
    kern_body =
      SLetMut
        ( n,
          EVar p_var,
          SMatch
            (pick (EVar n), variant_arms a (SAssign (LVar n, add8 (EVar n)))) );
  }

(** {1 PTX text} *)

let ptx_of k = Sarek_codegen.Sarek_ir_ptx.generate ~sm_target:"sm_75" k

(** [(opcode, operands)] of every instruction line, in order. *)
let instructions ptx =
  String.split_on_char '\n' ptx
  |> List.filter_map (fun line ->
      let line = String.trim line in
      let line =
        if String.ends_with ~suffix:";" line then
          String.sub line 0 (String.length line - 1)
        else line
      in
      match
        String.map (function ',' -> ' ' | c -> c) line
        |> String.split_on_char ' '
        |> List.filter (( <> ) "")
      with
      | op :: operands
        when op.[0] <> '.'
             && op.[0] <> '/'
             && not (String.ends_with ~suffix:":" op) ->
          Some (op, operands)
      | _ -> None)

let starts_with prefix s = String.starts_with ~prefix s

(** The register the single global f32 store is indexed by: the source of
    [mul.wide.s32 %rd, idx, 4]. *)
let store_index insns =
  match
    List.filter_map
      (function "mul.wide.s32", [_; idx; "4"] -> Some idx | _ -> None)
      insns
  with
  | [idx] -> idx
  | l ->
      Alcotest.failf
        "expected one store address multiply, got %d"
        (List.length l)

let index_of pred insns =
  let rec go i = function
    | [] -> None
    | x :: rest -> if pred x then Some i else go (i + 1) rest
  in
  go 0 insns

(** The store index register is written exactly once, by a [mov] (the copy at
    the match), and that write precedes the first [add] (the update). Before the
    fix the index was the scrutinee's own register, written a second time by the
    update. *)
let check_copied name k =
  let insns = instructions (ptx_of k) in
  let idx = store_index insns in
  let writes =
    List.filter
      (fun (op, operands) ->
        (not (starts_with "st." op))
        && match operands with dst :: _ -> dst = idx | [] -> false)
      insns
  in
  (match writes with
  | [(op, _)] ->
      Alcotest.(check bool)
        (name ^ ": the store index is written by a mov (the copy)")
        true
        (starts_with "mov." op)
  | _ ->
      Alcotest.failf
        "%s: the store index %s is written %d times, expected once (the copy)"
        name
        idx
        (List.length writes)) ;
  let copy_i =
    index_of
      (fun (op, operands) ->
        starts_with "mov." op && List.nth_opt operands 0 = Some idx)
      insns
  and update_i = index_of (fun (op, _) -> starts_with "add." op) insns in
  match (copy_i, update_i) with
  | Some c, Some u ->
      Alcotest.(check bool)
        (name ^ ": the copy precedes the update")
        true
        (c < u)
  | _ -> Alcotest.failf "%s: no copy or no update in the PTX" name

(** {1 Interpreter} *)

let check_interp name k =
  let out = Array.make 16 (Interp.VFloat32 0.0) in
  Interp.run_kernel
    k
    ~block:(1, 1, 1)
    ~grid:(1, 1, 1)
    [("o", Interp.ArgArray out); ("p", Interp.ArgScalar (Interp.VInt32 2l))] ;
  let is v = function Interp.VFloat32 x -> Float.equal x v | _ -> false in
  Alcotest.(check bool) (name ^ ": o[p] = 1.0") true (is 1.0 out.(2)) ;
  Alcotest.(check bool) (name ^ ": o[p + 8] untouched") true (is 0.0 out.(10))

(** {1 Negative control} *)

(* The store index is the parameter's own [ld.param] register: no copy. *)
let test_unassigned () =
  let k = ir_of unassigned_kernel in
  let insns = instructions (ptx_of k) in
  let idx = store_index insns in
  let p_reg =
    match
      List.find_map
        (function
          | op, [dst; "[param_p]"] when starts_with "ld.param" op -> Some dst
          | _ -> None)
        insns
    with
    | Some r -> r
    | None -> Alcotest.fail "no ld.param for p"
  in
  Alcotest.(check string) "the store index is p's own register" p_reg idx ;
  Alcotest.(check bool)
    "no mov reads p's register"
    false
    (List.exists
       (fun (op, operands) -> starts_with "mov." op && List.mem p_reg operands)
       insns) ;
  check_interp "unassigned" k

let () =
  let both name mk =
    [
      Alcotest.test_case (name ^ " (Interpreter)") `Quick (fun () ->
          check_interp name (mk ()));
      Alcotest.test_case (name ^ " (PTX)") `Quick (fun () ->
          check_copied name (mk ()));
    ]
  in
  Alcotest.run
    "ptx_match_copy"
    [
      ("issue kernel", both "match n with a" (fun () -> ir_of issue_kernel));
      ("tuple pattern", both "match r with (a, b)" tuple_kernel);
      ("variant variable", both "match s with Pick a" variant_var_kernel);
      ( "variant constructor",
        both "match Pick n with Pick a" variant_ctor_kernel );
      ( "negative control",
        [Alcotest.test_case "unassigned scrutinee" `Quick test_unassigned] );
    ]
