(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** Issue #572: a [let] or [for] binding leaked out of its scope in the PTX
    statement emitter.

    [emit_stmt] walks the IR with one mutable [env]; [SLet]/[SLetMut]/[SFor]
    bound their variable with [Hashtbl.replace] and never put the previous
    binding back. A later use of the shadowed name therefore read the inner
    binding's register: [let i = n * 2 in for i = 0 to 3 do () done; o.(i) <- 7]
    stored through the dead loop counter, not [n * 2], and an [if] branch that
    shadowed a [let] left the later read pointing at a register that is
    undefined on the path that skips the branch.

    The kernels below are the issue's three shapes. The Interpreter is the value
    oracle (what each kernel must compute); the PTX text check pins the scope
    decision itself, since no PTX executes on a CPU-only host. Each case has an
    [Interpreter] half and a [PTX] half so a regression names the half that
    broke. *)

open Sarek_ir_types
module Interp = Sarek.Sarek_ir_interp

(* The Interpreter binds variables by [var_id], so each binding needs its own
   id even when two scopes reuse a name. *)
let next_id = ref 0

let make_var name ty =
  incr next_id ;
  {var_name = name; var_id = !next_id; var_type = ty; var_mutable = false}

let i32 n = EConst (CInt32 (Int32.of_int n))

let vec_param name elt =
  let v = make_var name (TVec elt) in
  (v, DParam (v, Some {arr_elttype = elt; arr_memspace = Global}))

(* ------------------------------------------------------------------------- *)
(* The three kernels of the issue                                            *)
(* ------------------------------------------------------------------------- *)

(* let i = n * 2 in
   for i = 0 to lim do () done ;
   o.(i) <- 7
   The bound is a parameter, not a literal: [Sarek_ir_ptx_unroll] expands a
   constant-trip loop before the statement emitter, which would remove the
   [SFor] the scope bug lives in. *)
let for_shadow_kernel () =
  let n = make_var "n" TInt32 in
  let lim = make_var "lim" TInt32 in
  let o, o_decl = vec_param "o" TInt32 in
  let i_let = make_var "i" TInt32 in
  let i_loop = make_var "i" TInt32 in
  let body =
    SLet
      ( i_let,
        EBinop (Mul, EVar n, i32 2),
        SSeq
          [
            SFor (i_loop, i32 0, EVar lim, Upto, SEmpty);
            SAssign (LArrayElem ("o", EVar i_let), i32 7);
          ] )
  in
  ( {
      default_kernel with
      kern_name = "let_shadowed_by_for";
      kern_params = [DParam (n, None); DParam (lim, None); o_decl];
      kern_body = body;
    },
    n,
    o )

(* let i = n * 2 in
   (if c then let i = 99 in ()) ;
   o.(i) <- 7 *)
let if_shadow_kernel () =
  let c = make_var "c" TInt32 in
  let n = make_var "n" TInt32 in
  let o, o_decl = vec_param "o" TInt32 in
  let i_let = make_var "i" TInt32 in
  let i_branch = make_var "i" TInt32 in
  let body =
    SLet
      ( i_let,
        EBinop (Mul, EVar n, i32 2),
        SSeq
          [
            SIf (EVar c, SLet (i_branch, i32 99, SEmpty), Some SEmpty);
            SAssign (LArrayElem ("o", EVar i_let), i32 7);
          ] )
  in
  ( {
      default_kernel with
      kern_name = "let_shadowed_by_if_branch";
      kern_params = [DParam (c, None); DParam (n, None); o_decl];
      kern_body = body;
    },
    c,
    n,
    o )

(* for i = 0 to lim_outer do
     for i = 0 to lim_inner do () done ;
     o.(i) <- 1
   done
   Runtime bounds for the same reason as [for_shadow_kernel]. *)
let nested_for_kernel () =
  let o, o_decl = vec_param "o" TInt32 in
  let lim_outer = make_var "lim_outer" TInt32 in
  let lim_inner = make_var "lim_inner" TInt32 in
  let i_outer = make_var "i" TInt32 in
  let i_inner = make_var "i" TInt32 in
  let body =
    SFor
      ( i_outer,
        i32 0,
        EVar lim_outer,
        Upto,
        SSeq
          [
            SFor (i_inner, i32 0, EVar lim_inner, Upto, SEmpty);
            SAssign (LArrayElem ("o", EVar i_outer), i32 1);
          ] )
  in
  ( {
      default_kernel with
      kern_name = "nested_for_reuses_i";
      kern_params = [DParam (lim_outer, None); DParam (lim_inner, None); o_decl];
      kern_body = body;
    },
    o )

(* let i = n * 2 in
   (create_array 4 <space> : i) ;
   o.(i) <- 7
   The specialized shared/local array [SLet] arms bind the array base to [i];
   it must not survive that scope either. *)
let array_shadow_kernel space name =
  let n = make_var "n" TInt32 in
  let _o, o_decl = vec_param "o" TInt32 in
  let i_let = make_var "i" TInt32 in
  let i_arr = make_var "i" (TArray (TInt32, space)) in
  let body =
    SLet
      ( i_let,
        EBinop (Mul, EVar n, i32 2),
        SSeq
          [
            SLet (i_arr, EArrayCreate (TInt32, i32 4, space), SEmpty);
            SAssign (LArrayElem ("o", EVar i_let), i32 7);
          ] )
  in
  {
    default_kernel with
    kern_name = name;
    kern_params = [DParam (n, None); o_decl];
    kern_body = body;
  }

(* Two sibling arrays with the same name must still be rejected: PTX symbols
   are function-scoped, so the duplicate guard may not forget a declaration
   when that declaration's scope ends. *)
let sibling_duplicate_arrays_kernel space name =
  let _o, o_decl = vec_param "o" TInt32 in
  let a1 = make_var "a" (TArray (TInt32, space)) in
  let a2 = make_var "a" (TArray (TInt32, space)) in
  let body =
    SSeq
      [
        SLet (a1, EArrayCreate (TInt32, i32 4, space), SEmpty);
        SLet (a2, EArrayCreate (TInt32, i32 4, space), SEmpty);
      ]
  in
  {
    default_kernel with
    kern_name = name;
    kern_params = [o_decl];
    kern_body = body;
  }

(* ------------------------------------------------------------------------- *)
(* Interpreter oracle                                                        *)
(* ------------------------------------------------------------------------- *)

let scalar name v = (name, Interp.ArgScalar (Interp.VInt32 (Int32.of_int v)))

let array name a = (name, Interp.ArgArray a)

let run k args = Interp.run_kernel k ~block:(4, 1, 1) ~grid:(1, 1, 1) args

let make_out n = Array.make n (Interp.VInt32 (-1l))

let int32s a = Array.map (function Interp.VInt32 v -> v | _ -> -2l) a

let expect_int32 label expected actual =
  Alcotest.(check (array int32)) label expected actual

let test_for_shadow_interp () =
  let k, n, o = for_shadow_kernel () in
  let out = make_out 16 in
  run k [scalar "n" 3; scalar "lim" 3; array "o" out] ;
  let expected = Array.make 16 (-1l) in
  expected.(6) <- 7l ;
  expect_int32 "o[2n] <- 7 (n = 3)" expected (int32s out) ;
  ignore (n, o)

let test_if_shadow_interp () =
  let k, c, n, o = if_shadow_kernel () in
  List.iter
    (fun cv ->
      let out = make_out 128 in
      run k [scalar "c" cv; scalar "n" 3; array "o" out] ;
      let expected = Array.make 128 (-1l) in
      expected.(6) <- 7l ;
      expect_int32
        (Printf.sprintf "the branch (c = %d) does not move the later store" cv)
        expected
        (int32s out))
    [0; 1] ;
  ignore (c, n, o)

let test_nested_for_interp () =
  let k, o = nested_for_kernel () in
  let out = make_out 16 in
  run k [scalar "lim_outer" 2; scalar "lim_inner" 13; array "o" out] ;
  let expected = Array.make 16 (-1l) in
  expected.(0) <- 1l ;
  expected.(1) <- 1l ;
  expected.(2) <- 1l ;
  expect_int32 "the store uses the outer loop's i" expected (int32s out) ;
  ignore o

(* ------------------------------------------------------------------------- *)
(* PTX scope checks                                                          *)
(* ------------------------------------------------------------------------- *)

let ptx_of k = Sarek_codegen.Sarek_ir_ptx.generate k

let is_prefix p s =
  let np = String.length p and ns = String.length s in
  ns >= np && String.sub s 0 np = p

(* Split a PTX line into tokens on spaces, commas, brackets and ';'. *)
let tokens line =
  let buf = Buffer.create 16 in
  let out = ref [] in
  let flush () =
    if Buffer.length buf > 0 then begin
      out := Buffer.contents buf :: !out ;
      Buffer.clear buf
    end
  in
  String.iter
    (fun c ->
      match c with
      | ' ' | ',' | '[' | ']' | ';' -> flush ()
      | _ -> Buffer.add_char buf c)
    line ;
  flush () ;
  List.rev !out

let lines_of ptx = String.split_on_char '\n' ptx |> List.map String.trim

(* Register incremented in place: the loop counter ([add/sub.u32 r, r, 1]),
   paired with its line index. *)
let loop_counters lines =
  List.mapi
    (fun i line ->
      match tokens line with
      | ("add.u32" | "sub.u32") :: dst :: src :: _ when dst = src ->
          Some (dst, i)
      | _ -> None)
    lines
  |> List.filter_map (fun x -> x)

(* Destination of the [mul] that computes [n * 2], not the [mul.wide] of an
   address. *)
let mul_dest lines =
  List.find_map
    (fun line ->
      match tokens line with
      | op :: dst :: _ when is_prefix "mul." op && not (is_prefix "mul.wide" op)
        ->
          Some dst
      | _ -> None)
    lines

(* Register initialised to the literal [v] by [mov.u32 r, v]. *)
let const_reg lines v =
  let s = string_of_int v in
  List.find_map
    (fun line ->
      match tokens line with
      | "mov.u32" :: dst :: lit :: _ when lit = s -> Some dst
      | _ -> None)
    lines

(* Every [st.global.s32] as (index register, line index). The address is
   [mul.wide.s32 %rd_off, %r_idx, 4] then [add.u64 %rd_addr, base, %rd_off];
   the index register is that [%r_idx]. *)
let store_indexes lines =
  List.mapi
    (fun i line ->
      match tokens line with
      | "st.global.s32" :: addr :: _ when is_prefix "%rd" addr ->
          let off =
            List.find_map
              (fun l ->
                match tokens l with
                | "add.u64" :: dst :: _base :: off :: _ when dst = addr ->
                    Some off
                | _ -> None)
              lines
          in
          let idx =
            Option.bind off (fun off ->
                List.find_map
                  (fun l ->
                    match tokens l with
                    | "mul.wide.s32" :: dst :: idx :: _ when dst = off ->
                        Some idx
                    | _ -> None)
                  lines)
          in
          Option.map (fun idx -> (idx, i)) idx
      | _ -> None)
    lines
  |> List.filter_map (fun x -> x)

let one_store label ptx =
  match store_indexes (lines_of ptx) with
  | [s] -> s
  | ss ->
      Alcotest.failf
        "%s: expected exactly one st.global.s32, found %d"
        label
        (List.length ss)

let test_for_shadow_ptx () =
  let k, _, _ = for_shadow_kernel () in
  let ptx = ptx_of k in
  let lines = lines_of ptx in
  let idx, _ = one_store "let/for" ptx in
  match (mul_dest lines, loop_counters lines) with
  | Some mul, (loop, _) :: _ ->
      Alcotest.(check string)
        "o.(i) indexes with the [let i = n*2] register"
        mul
        idx ;
      Alcotest.(check bool)
        "o.(i) no longer indexes with the dead for-loop counter"
        true
        (idx <> loop)
  | _ ->
      Alcotest.fail "let/for: could not identify the mul result / loop counter"

let test_if_shadow_ptx () =
  let k, _, _, _ = if_shadow_kernel () in
  let ptx = ptx_of k in
  let lines = lines_of ptx in
  let idx, _ = one_store "let/if" ptx in
  match (mul_dest lines, const_reg lines 99) with
  | Some mul, Some branch ->
      Alcotest.(check string)
        "the post-branch o.(i) indexes with the [let i = n*2] register"
        mul
        idx ;
      Alcotest.(check bool)
        "the post-branch o.(i) no longer indexes with the branch's [i = 99]"
        true
        (idx <> branch)
  | _ ->
      Alcotest.fail
        "let/if: could not identify the mul result / branch constant"

let test_nested_for_ptx () =
  let k, _ = nested_for_kernel () in
  let ptx = ptx_of k in
  let lines = lines_of ptx in
  let idx, store_line = one_store "nested for" ptx in
  (* The outer loop increments after its body (the store); the inner loop's
     increment is before it. That is the outer counter without reading the
     start constants. *)
  let outer =
    List.find_opt (fun (_, line) -> line > store_line) (loop_counters lines)
  in
  (match outer with
  | Some (outer_reg, _) ->
      Alcotest.(check string)
        "o.(i) indexes with the outer loop's counter"
        outer_reg
        idx
  | None ->
      Alcotest.fail "nested for: no loop counter is incremented after the store") ;
  Alcotest.(check int)
    "both loops are emitted (two in-place counters)"
    2
    (List.length (loop_counters lines))

(* The [mov.<w> %r, i] that binds the array symbol [i] to its base register. *)
let array_base_reg lines =
  List.find_map
    (fun line ->
      match tokens line with
      | ("mov.u32" | "mov.u64") :: dst :: src :: _ when src = "i" -> Some dst
      | _ -> None)
    lines

let test_array_shadow_ptx label k =
  let ptx = ptx_of k in
  let lines = lines_of ptx in
  let idx, _ = one_store label ptx in
  match (mul_dest lines, array_base_reg lines) with
  | Some mul, Some base ->
      Alcotest.(check string)
        (label ^ ": store uses the outer [let i] register")
        mul
        idx ;
      Alcotest.(check bool)
        (label ^ ": store does not use the array base")
        true
        (idx <> base)
  | _ ->
      Alcotest.failf "%s: could not identify the mul result / array base" label

let test_sibling_duplicate_arrays label k =
  match ptx_of k with
  | _ ->
      Alcotest.fail
        (label ^ ": sibling arrays with the same name must be rejected")
  | exception Sarek_codegen.Sarek_ir_ptx_types.Ptx_codegen_error _ -> ()

(* ------------------------------------------------------------------------- *)

let () =
  Alcotest.run
    "ptx_scope"
    [
      ( "let shadowed by for",
        [
          Alcotest.test_case
            "Interpreter: o[2n] <- 7"
            `Quick
            test_for_shadow_interp;
          Alcotest.test_case
            "PTX: store uses the let, not the loop counter"
            `Quick
            test_for_shadow_ptx;
        ] );
      ( "let shadowed by if branch",
        [
          Alcotest.test_case
            "Interpreter: the branch does not move the later store"
            `Quick
            test_if_shadow_interp;
          Alcotest.test_case
            "PTX: store uses the let, not the branch binding"
            `Quick
            test_if_shadow_ptx;
        ] );
      ( "nested for reusing the loop name",
        [
          Alcotest.test_case
            "Interpreter: the store uses the outer i"
            `Quick
            test_nested_for_interp;
          Alcotest.test_case
            "PTX: store uses the outer loop counter"
            `Quick
            test_nested_for_ptx;
        ] );
      ( "array shadowing the let name",
        [
          Alcotest.test_case
            "PTX: a shared array base does not outlive its scope"
            `Quick
            (fun () ->
              test_array_shadow_ptx
                "shared array"
                (array_shadow_kernel Shared "shared_array_shadows_let"));
          Alcotest.test_case
            "PTX: a local array base does not outlive its scope"
            `Quick
            (fun () ->
              test_array_shadow_ptx
                "local array"
                (array_shadow_kernel Local "local_array_shadows_let"));
        ] );
      ( "sibling array names",
        [
          Alcotest.test_case
            "PTX: duplicate shared declarations are rejected"
            `Quick
            (fun () ->
              test_sibling_duplicate_arrays
                "shared duplicate"
                (sibling_duplicate_arrays_kernel Shared "sibling_shared"));
          Alcotest.test_case
            "PTX: duplicate local declarations are rejected"
            `Quick
            (fun () ->
              test_sibling_duplicate_arrays
                "local duplicate"
                (sibling_duplicate_arrays_kernel Local "sibling_local"));
        ] );
    ]
