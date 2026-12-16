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

(* Shapes reachable from source, each wrong before the fix. *)

(* The match in a loop body. *)
let loop_kernel =
  [%kernel
    fun (o : float32 vector) (p : int32) ->
      let n = mut p in
      let k = mut 0l in
      while k < 1l do
        (match n with
        | a ->
            n := n + 8l ;
            o.(a) <- 1.0) ;
        k := k + 1l
      done]

(* An assignment to the scrutinee before the match, in a while body: the store
   goes to o[p + 1]. *)
let assigned_before_kernel =
  [%kernel
    fun (o : float32 vector) (p : int32) ->
      let n = mut p in
      let k = mut 0l in
      while k < 1l do
        n := n + 1l ;
        (match n with
        | a ->
            n := n + 8l ;
            o.(a) <- 1.0) ;
        k := k + 1l
      done]

(* Nested matches: the inner scrutinee is the outer pattern variable. *)
let nested_kernel =
  [%kernel
    fun (o : float32 vector) (p : int32) ->
      let n = mut p in
      match n with
      | a -> (
          match a with
          | b ->
              n := n + 8l ;
              o.(b) <- 1.0)]

(* The match inside a helper. *)
let helper_kernel =
  [%kernel
    let h (x : int32) : int32 =
      let n = mut x in
      match n with
      | a ->
          n := n + 8l ;
          a
    in
    fun (o : float32 vector) (p : int32) -> o.(h p) <- 1.0]

type rm = {mutable mx : int32; my : int32} [@@sarek.type]

(* A record field as the scrutinee's root. *)
let field_root_kernel =
  [%kernel
    fun (o : float32 vector) (p : int32) ->
      let r = mut {mx = p; my = 0l} in
      match r.mx with
      | a ->
          r.mx <- r.mx + 8l ;
          o.(a) <- 1.0]

(* The whole record as the scrutinee: [x] is the value [r] had at the match,
   on the Interpreter too (its binder detaches the record). *)
let whole_record_kernel =
  [%kernel
    fun (o : float32 vector) (p : int32) ->
      let r = mut {mx = p; my = 0l} in
      match r with
      | x ->
          r.mx <- p + 8l ;
          o.(x.mx) <- 1.0]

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

(* Hand-built: the pattern variable itself is assigned; the scrutinee is not.
   [match p with a -> a := a + 8; o.(p) <- 1]. Without the copy [a] is [p]'s
   register and the assignment moves [p]: the store lands at o[p + 8]. *)
let assigned_pattern_var_kernel () =
  let a = mk_var "a" 2 TInt32 in
  {
    default_kernel with
    kern_name = "match_pattern_var_assigned";
    kern_params = [o_param; DParam (p_var, None)];
    kern_body =
      SMatch
        ( EVar p_var,
          [
            ( PConstr ("", ["a"]),
              SSeq [SAssign (LVar a, add8 (EVar a)); store p_var] );
          ] );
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

(** The instructions that write [reg] (its first operand), with their positions.
    Stores have an address, not a destination, as first operand. *)
let writes_of insns reg =
  List.mapi (fun i x -> (i, x)) insns
  |> List.filter (fun (_, (op, operands)) ->
      (not (starts_with "st." op))
      && match operands with dst :: _ -> dst = reg | [] -> false)

(** The store index register is written exactly once. Following single-write
    [mov]s back from it, the chain must reach a [mov] whose SOURCE is a register
    the kernel writes again later: that is the copy of the scrutinee made at the
    match, and the later write is the update. Before the fix the store index was
    the scrutinee's own register, written a second time by the update. A copy of
    an immediate ([mov %r, 8]) or a chain that never meets an updated register
    fails. *)
let check_copied name k =
  let insns = instructions (ptx_of k) in
  let idx = store_index insns in
  let rec trace reg depth =
    if depth > 8 then
      Alcotest.failf "%s: no copy of an updated register behind %s" name idx ;
    match writes_of insns reg with
    | [(copy_i, (op, [_; src]))]
      when starts_with "mov." op && String.length src > 0 && src.[0] = '%' -> (
        match List.filter (fun (i, _) -> i > copy_i) (writes_of insns src) with
        | _ :: _ -> ()
        | [] -> trace src (depth + 1))
    | [(_, (op, _))] ->
        Alcotest.failf
          "%s: %s is written by %s, not by a copy of an updated register"
          name
          reg
          op
    | writes ->
        Alcotest.failf
          "%s: %s is written %d times, expected once (the copy)"
          name
          reg
          (List.length writes)
  in
  trace idx 0

(** {1 Interpreter} *)

(** Run with [p = 2]: the store must land at [o[p + at]] and nowhere else (in
    particular not at [o[p + at + 8]], where the update moves the scrutinee). *)
let check_interp ?(at = 0) name k =
  let out = Array.make 16 (Interp.VFloat32 0.0) in
  Interp.run_kernel
    k
    ~block:(1, 1, 1)
    ~grid:(1, 1, 1)
    [("o", Interp.ArgArray out); ("p", Interp.ArgScalar (Interp.VInt32 2l))] ;
  let expected =
    Array.init 16 (fun i -> Interp.VFloat32 (if i = 2 + at then 1.0 else 0.0))
  in
  Alcotest.(check bool)
    (Printf.sprintf "%s: only o[p + %d] = 1.0" name at)
    true
    (out = expected)

(** The store index is [p]'s [ld.param] register and nothing else writes it. *)
let p_reg_untouched name k =
  let insns = instructions (ptx_of k) in
  let idx = store_index insns in
  match writes_of insns idx with
  | [(_, (op, [_; "[param_p]"]))] when starts_with "ld.param" op -> ()
  | writes ->
      Alcotest.failf
        "%s: the store index %s is written %d times, expected only by its \
         ld.param"
        name
        idx
        (List.length writes)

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
  let both ?at name mk =
    [
      Alcotest.test_case (name ^ " (Interpreter)") `Quick (fun () ->
          check_interp ?at name (mk ()));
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
      ( "assigned pattern variable",
        [
          Alcotest.test_case
            "match p with a -> a := a + 8 (Interpreter)"
            `Quick
            (fun () ->
              check_interp
                "assigned pattern variable"
                (assigned_pattern_var_kernel ()));
          Alcotest.test_case
            "match p with a -> a := a + 8 (PTX)"
            `Quick
            (fun () ->
              p_reg_untouched
                "assigned pattern variable"
                (assigned_pattern_var_kernel ()));
        ] );
      ( "in a loop",
        both "while ... match n with a" (fun () -> ir_of loop_kernel) );
      ( "assigned before the match",
        both ~at:1 "n := n + 1; match n with a" (fun () ->
            ir_of assigned_before_kernel) );
      ("nested matches", both "match a with b" (fun () -> ir_of nested_kernel));
      ("in a helper", both "helper h" (fun () -> ir_of helper_kernel));
      ( "record field root",
        both "match r.mx with a" (fun () -> ir_of field_root_kernel) );
      ( "whole record",
        both "match r with x" (fun () -> ir_of whole_record_kernel) );
      ( "negative control",
        [Alcotest.test_case "unassigned scrutinee" `Quick test_unassigned] );
    ]
