(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** The PTX address facts (#540) are flow-insensitive: an index
    [let v = atom + c] folds into [atom + c] as an immediate offset, and a write
    to [atom] after the folded use reaches that use again through the loop
    back-edge, where the later [forget_name] cannot help.

    The first witnesses (W1-W6) are hand-built IR: kernel source cannot build
    them (the PPX always lowers [kern_locals = []], no pass declares a
    [DLocal]/[DShared] under a new name, and an immutable binding is not
    assignable), but the IR API can, so the generator must not trust a register
    the kernel writes. The alias directions the [SLet] emitter must copy (W7,
    W8), the record/tuple constructor-leaf and field-projection forms (W9-W11),
    and the variant-constructor and intrinsic forms (W12, W13) are also valid
    kernel shapes.

    Device-free: the fact is visible in the PTX as a folded store address
    ([st.global.f32 [%rd+4]]) instead of a store through [v]'s own register
    ([st.global.f32 [%rd]]). *)

open Sarek_ir_types
open Sarek_codegen
module Interp = Sarek.Sarek_ir_interp

let contains s sub =
  let n = String.length s and m = String.length sub in
  let rec go i = i + m <= n && (String.sub s i m = sub || go (i + 1)) in
  go 0

let ptx_of (k : kernel) =
  Sarek_ir_ptx.generate ~sm_target:"sm_75" ~block:(256, 1, 1) k

(** The address operand of every global f32 store, with its brackets removed. *)
let store_addresses ptx =
  String.split_on_char '\n' ptx
  |> List.filter_map (fun line ->
      if not (contains line "st.global.f32") then None
      else
        match (String.index_opt line '[', String.index_opt line ']') with
        | Some i, Some j when j > i ->
            Some (String.sub line (i + 1) (j - i - 1))
        | _ -> None)

(** Zero immediate offset: the fold [atom + c] is what would print as [%rd+4].
    Without the fold the store goes through [v]'s own register. *)
let check_not_folded name k =
  match store_addresses (ptx_of k) with
  | [addr] ->
      Alcotest.(check bool)
        (name ^ ": store goes through v's own register, not atom + c")
        false
        (String.contains addr '+')
  | addrs ->
      Alcotest.failf
        "%s: expected one global f32 store, got %d (addresses: %s)"
        name
        (List.length addrs)
        (String.concat ", " addrs)

let mk_var name id ty =
  {var_name = name; var_id = id; var_type = ty; var_mutable = false}

let vec_param name id =
  DParam
    ( mk_var name id (TVec TFloat32),
      Some {arr_elttype = TFloat32; arr_memspace = Global} )

let scalar_param name id = DParam (mk_var name id TInt32, None)

(* [for i = 0 to lim do store o.(v) <- 1.0 ; atom := atom + 8 done]. The bound
   is a parameter, not a literal: a constant-trip loop is expanded by
   [Sarek_ir_ptx_unroll] before emission, and the folded use then no longer sits
   in the loop body. The body has no global read, so runtime-trip unrolling
   leaves it alone too. *)
let loop ~idx ~lim ~store ~assign =
  SFor
    ( idx,
      EConst (CInt32 0l),
      EVar lim,
      Upto,
      SSeq [SAssign (store, EConst (CFloat32 1.0)); assign] )

let store_v v = LArrayElem ("o", EVar v)

let add_int32 v n = EBinop (Add, EVar v, EConst (CInt32 n))

(** W1: a [DLocal n] (init 5) declared next to the scalar [DParam n]; the
    parameter's [stable_vars] entry used to survive the declaration. *)
let witness_local_shadows_param () =
  let n_local = mk_var "n" 2 TInt32 in
  let v = mk_var "v" 4 TInt32 in
  let i = mk_var "i" 5 TInt32 in
  {
    default_kernel with
    kern_name = "w1_local_shadows_param";
    kern_params = [vec_param "o" 0; scalar_param "n" 1; scalar_param "lim" 3];
    kern_locals = [DLocal (n_local, Some (EConst (CInt32 5l)))];
    kern_body =
      SLet
        ( v,
          add_int32 n_local 1l,
          loop
            ~idx:i
            ~lim:(mk_var "lim" 3 TInt32)
            ~store:(store_v v)
            ~assign:(SAssign (LVar n_local, add_int32 n_local 8l)) );
  }

(** W2: the scalar parameter itself is assigned. *)
let witness_assigned_param () =
  let n = mk_var "n" 1 TInt32 in
  let v = mk_var "v" 2 TInt32 in
  let i = mk_var "i" 3 TInt32 in
  {
    default_kernel with
    kern_name = "w2_assigned_param";
    kern_params = [vec_param "o" 0; scalar_param "n" 1; scalar_param "lim" 4];
    kern_body =
      SLet
        ( v,
          add_int32 n 1l,
          loop
            ~idx:i
            ~lim:(mk_var "lim" 4 TInt32)
            ~store:(store_v v)
            ~assign:(SAssign (LVar n, add_int32 n 8l)) );
  }

(** W3: an immutable [let a = n * 2] is assigned. The [let] itself would be
    recorded as stable when emitted, so the exclusion has to be known before
    emission, not undone by the later [forget_name]. *)
let witness_assigned_let () =
  let n = mk_var "n" 1 TInt32 in
  let a = mk_var "a" 2 TInt32 in
  let v = mk_var "v" 3 TInt32 in
  let i = mk_var "i" 4 TInt32 in
  {
    default_kernel with
    kern_name = "w3_assigned_let";
    kern_params = [vec_param "o" 0; scalar_param "n" 1; scalar_param "lim" 5];
    kern_body =
      SLet
        ( a,
          EBinop (Mul, EVar n, EConst (CInt32 2l)),
          SLet
            ( v,
              add_int32 a 1l,
              loop
                ~idx:i
                ~lim:(mk_var "lim" 5 TInt32)
                ~store:(store_v v)
                ~assign:(SAssign (LVar a, add_int32 a 8l)) ) );
  }

(** W4: the folded [let v = a + 1] lives inside a helper that assigns [a]; the
    exclusion must scan [kern_funcs], not only [kern_body]. *)
let witness_helper_assigns () =
  let o = mk_var "o" 0 (TVec TFloat32) in
  let n = mk_var "n" 1 TInt32 in
  let lim = mk_var "lim" 2 TInt32 in
  let a = mk_var "a" 3 TInt32 in
  let v = mk_var "v" 4 TInt32 in
  let i = mk_var "i" 5 TInt32 in
  let p = mk_var "p" 7 TInt32 in
  let l = mk_var "l" 8 TInt32 in
  let h = mk_var "h" 9 TUnit in
  let helper =
    {
      hf_name = "h";
      hf_params = [mk_var "o" 6 (TVec TFloat32); p; l];
      hf_ret_type = TUnit;
      hf_body =
        SLet
          ( a,
            EBinop (Mul, EVar p, EConst (CInt32 2l)),
            SLet
              ( v,
                add_int32 a 1l,
                SFor
                  ( i,
                    EConst (CInt32 0l),
                    EVar l,
                    Upto,
                    SSeq
                      [
                        SAssign (store_v v, EConst (CFloat32 1.0));
                        SAssign (LVar a, add_int32 a 8l);
                      ] ) ) );
    }
  in
  {
    default_kernel with
    kern_name = "w4_helper_assigns";
    kern_params = [vec_param "o" 0; scalar_param "n" 1; scalar_param "lim" 2];
    kern_funcs = [helper];
    kern_body = SExpr (EApp (EVar h, [EVar o; EVar n; EVar lim]));
  }

(** W5: the write is under a nested [if] in the loop body. *)
let witness_nested_branch () =
  let n = mk_var "n" 1 TInt32 in
  let c = mk_var "c" 2 TInt32 in
  let lim = mk_var "lim" 3 TInt32 in
  let v = mk_var "v" 4 TInt32 in
  let i = mk_var "i" 5 TInt32 in
  {
    default_kernel with
    kern_name = "w5_nested_branch_assigns";
    kern_params =
      [
        vec_param "o" 0;
        scalar_param "n" 1;
        scalar_param "c" 2;
        scalar_param "lim" 3;
      ];
    kern_body =
      SLet
        ( v,
          add_int32 n 1l,
          SFor
            ( i,
              EConst (CInt32 0l),
              EVar lim,
              Upto,
              SSeq
                [
                  SAssign (store_v v, EConst (CFloat32 1.0));
                  SIf (EVar c, SAssign (LVar n, add_int32 n 8l), None);
                ] ) );
  }

(** W6: the write is in a nested loop. *)
let witness_nested_loop () =
  let n = mk_var "n" 1 TInt32 in
  let lim = mk_var "lim" 2 TInt32 in
  let v = mk_var "v" 3 TInt32 in
  let i = mk_var "i" 4 TInt32 in
  let j = mk_var "j" 5 TInt32 in
  {
    default_kernel with
    kern_name = "w6_nested_loop_assigns";
    kern_params = [vec_param "o" 0; scalar_param "n" 1; scalar_param "lim" 2];
    kern_body =
      SLet
        ( v,
          add_int32 n 1l,
          SFor
            ( i,
              EConst (CInt32 0l),
              EVar lim,
              Upto,
              SSeq
                [
                  SAssign (store_v v, EConst (CFloat32 1.0));
                  SFor
                    ( j,
                      EConst (CInt32 0l),
                      EVar lim,
                      Upto,
                      SAssign (LVar n, add_int32 n 8l) );
                ] ) );
  }

(** W7: an immutable [let v = n] is assigned. [v] aliases [n]'s register, so the
    assignment to [v] writes [n]; a folded [let u = n + 1] then reads the
    changed register. Copying [v]'s initializer keeps [n] stable. *)
let witness_assigned_alias () =
  let n = mk_var "n" 1 TInt32 in
  let v = mk_var "v" 2 TInt32 in
  let u = mk_var "u" 3 TInt32 in
  let i = mk_var "i" 4 TInt32 in
  {
    default_kernel with
    kern_name = "w7_assigned_alias";
    kern_params = [vec_param "o" 0; scalar_param "n" 1; scalar_param "lim" 5];
    kern_body =
      SLet
        ( v,
          EVar n,
          SLet
            ( u,
              add_int32 n 1l,
              loop
                ~idx:i
                ~lim:(mk_var "lim" 5 TInt32)
                ~store:(store_v u)
                ~assign:(SAssign (LVar v, add_int32 v 8l)) ) );
  }

let strip_semi s =
  let s = String.trim s in
  if s <> "" && s.[String.length s - 1] = ';' then
    String.sub s 0 (String.length s - 1)
  else s

let split_args s =
  String.split_on_char ',' s |> List.map String.trim
  |> List.filter (fun x -> x <> "")

let fields line =
  match String.index_opt line ' ' with
  | None -> (line, [])
  | Some i ->
      ( String.sub line 0 i,
        split_args (String.sub line (i + 1) (String.length line - i - 1)) )

let mov_dst_of ptx src =
  let rec go = function
    | [] -> None
    | l :: rest -> (
        match fields (strip_semi l) with
        | "mov.u32", [dst; s] when String.equal s src -> Some dst
        | _ -> go rest)
  in
  go (String.split_on_char '\n' ptx)

let has_mov ptx dst src =
  List.exists
    (fun l ->
      match fields (strip_semi l) with
      | "mov.u32", [d; s] -> String.equal d dst && String.equal s src
      | _ -> false)
    (String.split_on_char '\n' ptx)

let line_index ptx pred =
  let rec go i = function
    | [] -> None
    | l :: rest -> if pred l then Some i else go (i + 1) rest
  in
  go 0 (String.split_on_char '\n' ptx)

let mov_line ptx dst src =
  line_index ptx (fun l ->
      match fields (strip_semi l) with
      | "mov.u32", [d; s] -> String.equal d dst && String.equal s src
      | _ -> false)

(* The first instruction that reads [src] into a register; for an update
   [mov t, k; add tmp, src, t; mov src, tmp] that is the write-back
   [mov src, tmp]. *)
let mov_from_line ptx src =
  line_index ptx (fun l ->
      match fields (strip_semi l) with
      | "mov.u32", [_; s] -> String.equal s src
      | _ -> false)

(* Passing a copy that runs AFTER the update would still satisfy [has_mov] but
   would copy the updated value, so pin the order too. *)
let check_copy_precedes name ptx ~copy_dst ~copy_src ~update_src =
  let copy_i =
    match mov_line ptx copy_dst copy_src with
    | Some i -> i
    | None ->
        Alcotest.failf
          "%s: no [mov %s, %s] copy in the PTX"
          name
          copy_dst
          copy_src
  in
  let update_i =
    match mov_from_line ptx update_src with
    | Some i -> i
    | None ->
        Alcotest.failf
          "%s: no update writing back through [%s] in the PTX"
          name
          update_src
  in
  Alcotest.(check bool)
    (name ^ ": the copy precedes the source update")
    true
    (copy_i < update_i)

let test_assigned_alias_copy () =
  let ptx = ptx_of (witness_assigned_alias ()) in
  (* [v := v + 8] emits [mov.u32 t8, 8; add.u32 tmp, v_reg, t8;
     mov.u32 v_reg, tmp]. *)
  let t8 =
    let rec go = function
      | [] -> Alcotest.fail "no [8] constant in the PTX"
      | l :: rest -> (
          match fields (strip_semi l) with
          | "mov.u32", [dst; "8"] -> dst
          | _ -> go rest)
    in
    go (String.split_on_char '\n' ptx)
  in
  let tmp =
    let rec go = function
      | [] -> Alcotest.fail "no [v + 8] update in the PTX"
      | l :: rest -> (
          match fields (strip_semi l) with
          | "add.u32", [dst; _; r] when String.equal r t8 -> dst
          | _ -> go rest)
    in
    go (String.split_on_char '\n' ptx)
  in
  let v_reg =
    match mov_dst_of ptx tmp with
    | Some r -> r
    | None -> Alcotest.fail "the [v + 8] update does not write a register"
  in
  (* The property the copy protects: [n]'s own register (its ld.param
     destination) is never written, so the folded store address keeps its
     value across the assignment. *)
  let n_reg =
    let rec go = function
      | [] -> Alcotest.fail "no ld.param for n"
      | l :: rest -> (
          match fields (strip_semi l) with
          | "ld.param.u32", [dst; "[param_n]"] -> dst
          | _ -> go rest)
    in
    go (String.split_on_char '\n' ptx)
  in
  Alcotest.(check bool)
    "v's own register is written by a mov from n's register (the copy)"
    true
    (has_mov ptx v_reg n_reg) ;
  check_copy_precedes "W7" ptx ~copy_dst:v_reg ~copy_src:n_reg ~update_src:tmp ;
  let writes_reg reg =
    List.exists
      (fun l ->
        match fields (strip_semi l) with
        | op, dst :: _ when String.equal dst reg ->
            not (String.length op >= 8 && String.sub op 0 8 = "ld.param")
        | _ -> false)
      (String.split_on_char '\n' ptx)
  in
  Alcotest.(check bool)
    "n's register is never written, only read"
    false
    (writes_reg n_reg) ;
  Alcotest.(check bool)
    "the store address stays folded on the stable register"
    true
    (match store_addresses ptx with
    | [addr] -> String.contains addr '+'
    | addrs ->
        Alcotest.failf "expected one folded store, got %d" (List.length addrs))

(** W8: [let n = mut p in let v = n in n := n + 8l; o.(v) <- 1.0]. [v] aliases
    [n]'s register in the other direction: the write to [n] moves it, so the
    store would land at [o[p + 8]] instead of [o[p]]. The Interpreter is the
    value oracle; the PTX check pins the registers. *)
let witness_assigned_source () =
  let p = mk_var "p" 1 TInt32 in
  let n = mk_var "n" 2 TInt32 in
  let v = mk_var "v" 3 TInt32 in
  {
    default_kernel with
    kern_name = "w8_assigned_source";
    kern_params = [vec_param "o" 0; scalar_param "p" 1];
    kern_body =
      SLetMut
        ( n,
          EVar p,
          SLet
            ( v,
              EVar n,
              SSeq
                [
                  SAssign (LVar n, EBinop (Add, EVar n, EConst (CInt32 8l)));
                  SAssign (store_v v, EConst (CFloat32 1.0));
                ] ) );
  }

let test_assigned_source_interp () =
  let out = Array.make 16 (Interp.VFloat32 0.0) in
  Interp.run_kernel
    (witness_assigned_source ())
    ~block:(1, 1, 1)
    ~grid:(1, 1, 1)
    [("o", Interp.ArgArray out); ("p", Interp.ArgScalar (Interp.VInt32 2l))] ;
  Alcotest.(check bool)
    "the store lands at o[p] (2), not o[p + 8] (10)"
    true
    (match out.(2) with Interp.VFloat32 x -> Float.equal x 1.0 | _ -> false) ;
  Alcotest.(check bool)
    "out.(10) remains 0.0"
    true
    (match out.(10) with Interp.VFloat32 x -> Float.equal x 0.0 | _ -> false)

let test_assigned_source_ptx () =
  let ptx = ptx_of (witness_assigned_source ()) in
  (* [n := n + 8l] emits [mov.u32 t8, 8; add.u32 tmp, n_reg, t8;
     mov.u32 n_reg, tmp]; the store index is [mul.wide.s32 %rd, idx, 4]. *)
  let t8 =
    let rec go = function
      | [] -> Alcotest.fail "no [8] constant in the PTX"
      | l :: rest -> (
          match fields (strip_semi l) with
          | "mov.u32", [dst; "8"] -> dst
          | _ -> go rest)
    in
    go (String.split_on_char '\n' ptx)
  in
  let tmp =
    let rec go = function
      | [] -> Alcotest.fail "no [n + 8] update in the PTX"
      | l :: rest -> (
          match fields (strip_semi l) with
          | "add.u32", [dst; _; r] when String.equal r t8 -> dst
          | _ -> go rest)
    in
    go (String.split_on_char '\n' ptx)
  in
  let n_reg =
    match mov_dst_of ptx tmp with
    | Some r -> r
    | None -> Alcotest.fail "the [n + 8] update does not write a register"
  in
  let idx =
    let rec go = function
      | [] -> Alcotest.fail "no wide multiply for the store address"
      | l :: rest -> (
          match fields (strip_semi l) with
          | "mul.wide.s32", [_dst; src; "4"] -> src
          | _ -> go rest)
    in
    go (String.split_on_char '\n' ptx)
  in
  Alcotest.(check bool)
    "the store index is v's copy, not n's register"
    false
    (String.equal idx n_reg) ;
  Alcotest.(check bool)
    "v is copied out of n's register before the update"
    true
    (has_mov ptx idx n_reg) ;
  check_copy_precedes "W8" ptx ~copy_dst:idx ~copy_src:n_reg ~update_src:tmp

(** W9:
    [let n = mut p in let r = {ix = n; iy = 0l} in n := n + 8l; o.(r.ix) <- 1.0].
    The alias is a record leaf, not the whole initializer, so copying only a
    bare [EVar]/[ECast] would leave [r.ix] on [n]'s register and store at
    [o[p + 8]]. *)
let witness_assigned_record () =
  let p = mk_var "p" 1 TInt32 in
  let n = mk_var "n" 2 TInt32 in
  let r =
    mk_var "r" 3 (TRecord ("w9_point", [("ix", TInt32); ("iy", TInt32)]))
  in
  {
    default_kernel with
    kern_name = "w9_assigned_record";
    kern_params = [vec_param "o" 0; scalar_param "p" 1];
    kern_body =
      SLetMut
        ( n,
          EVar p,
          SLet
            ( r,
              ERecord ("w9_point", [("ix", EVar n); ("iy", EConst (CInt32 0l))]),
              SSeq
                [
                  SAssign (LVar n, add_int32 n 8l);
                  SAssign
                    ( LArrayElem ("o", ERecordField (EVar r, "ix")),
                      EConst (CFloat32 1.0) );
                ] ) );
  }

(** W10: the tuple form, as the PPX lowers it — a synthesized [_tup_*] record
    with positional fields [_0], [_1], and [let (a, _) = r] becomes a
    projection. [a] aliases [n]'s register only if the constructor leaves were
    not copied. *)
let witness_assigned_tuple () =
  let p = mk_var "p" 1 TInt32 in
  let n = mk_var "n" 2 TInt32 in
  let r =
    mk_var
      "r"
      3
      (TRecord ("_tup_int32_int32", [("_0", TInt32); ("_1", TInt32)]))
  in
  let a = mk_var "a" 4 TInt32 in
  {
    default_kernel with
    kern_name = "w10_assigned_tuple";
    kern_params = [vec_param "o" 0; scalar_param "p" 1];
    kern_body =
      SLetMut
        ( n,
          EVar p,
          SLet
            ( r,
              ERecord
                ( "_tup_int32_int32",
                  [("_0", EVar n); ("_1", EConst (CInt32 0l))] ),
              SSeq
                [
                  SAssign (LVar n, add_int32 n 8l);
                  SLet
                    ( a,
                      ERecordField (EVar r, "_0"),
                      SAssign (LArrayElem ("o", EVar a), EConst (CFloat32 1.0))
                    );
                ] ) );
  }

(** W11:
    [let r = {ix = p; iy = 0} in let v = r.ix in r := {ix = p + 8; iy = 0};
     o.(v) <- 1.0]. [p] is a stable parameter, so [r]'s construction is not
    copied and [r.ix] aliases [p]'s register. [r] itself is assigned, though, so
    the projection [v] must be copied before [r]'s rewrite; otherwise [v] sees
    [p + 8] and the store lands at [o[p + 8]]. *)
let witness_assigned_record_projection () =
  let p = mk_var "p" 1 TInt32 in
  let r =
    mk_var "r" 2 (TRecord ("w9_point", [("ix", TInt32); ("iy", TInt32)]))
  in
  let v = mk_var "v" 3 TInt32 in
  {
    default_kernel with
    kern_name = "w11_assigned_record_projection";
    kern_params = [vec_param "o" 0; scalar_param "p" 1];
    kern_body =
      SLet
        ( r,
          ERecord ("w9_point", [("ix", EVar p); ("iy", EConst (CInt32 0l))]),
          SLet
            ( v,
              ERecordField (EVar r, "ix"),
              SSeq
                [
                  SAssign
                    ( LVar r,
                      ERecord
                        ( "w9_point",
                          [("ix", add_int32 p 8l); ("iy", EConst (CInt32 0l))]
                        ) );
                  SAssign (store_v v, EConst (CFloat32 1.0));
                ] ) );
  }

(** W12: the variant constructor form.
    [let s = Pick n in n := n + 8; match s with Pick a -> o.(a) <- 1.0]. [s]'s
    payload aliases [n]'s register unless the constructor is copied; the
    statement [match] then binds [a] to that payload, so the store follows [n]'s
    update. (Statement-level [match] binding is #605; here [s] is already a
    copy, so [a] aliases the copy.) *)
let witness_assigned_variant () =
  let p = mk_var "p" 1 TInt32 in
  let n = mk_var "n" 2 TInt32 in
  let a = mk_var "a" 4 TInt32 in
  let s =
    mk_var "s" 3 (TVariant ("w12_opt", [("Pick", [TInt32]); ("None", [])]))
  in
  {
    default_kernel with
    kern_name = "w12_assigned_variant";
    kern_params = [vec_param "o" 0; scalar_param "p" 1];
    kern_variants = [("w12_opt", [("Pick", [TInt32]); ("None", [])])];
    kern_body =
      SLetMut
        ( n,
          EVar p,
          SLet
            ( s,
              EVariant ("w12_opt", "Pick", [EVar n]),
              SSeq
                [
                  SAssign (LVar n, add_int32 n 8l);
                  SMatch
                    ( EVar s,
                      [
                        ( PConstr ("Pick", ["a"]),
                          SAssign (store_v a, EConst (CFloat32 1.0)) );
                        (PConstr ("None", []), SEmpty);
                      ] );
                ] ) );
  }

(** W13: the intrinsic form. [let f = to_int32 n in n := n + 8; o.(f) <- 1.0].
    [to_int32] on an int32 is an identity cast: the emitter hands back the
    argument's own register, so [f] aliases [n] unless the initializer is
    copied. PTX-only: the interpreter has no [to_int32] dispatch on this path.
*)
let witness_assigned_intrinsic () =
  let p = mk_var "p" 1 TInt32 in
  let n = mk_var "n" 2 TInt32 in
  let f = mk_var "f" 3 TInt32 in
  {
    default_kernel with
    kern_name = "w13_assigned_intrinsic";
    kern_params = [vec_param "o" 0; scalar_param "p" 1];
    kern_body =
      SLetMut
        ( n,
          EVar p,
          SLet
            ( f,
              EIntrinsic ([], "to_int32", [EVar n]),
              SSeq
                [
                  SAssign (LVar n, add_int32 n 8l);
                  SAssign (store_v f, EConst (CFloat32 1.0));
                ] ) );
  }

(** The register the [n := n + k] update writes:
    [mov t, k; add tmp, n, t; mov n, tmp], so it is the destination of the [mov]
    from [tmp]. *)
let add_result_after ptx k =
  let imm =
    let rec go = function
      | [] -> Alcotest.failf "no [%s] constant in the PTX" k
      | l :: rest -> (
          match fields (strip_semi l) with
          | "mov.u32", [dst; v] when String.equal v k -> dst
          | _ -> go rest)
    in
    go (String.split_on_char '\n' ptx)
  in
  let rec go = function
    | [] -> Alcotest.failf "no [n + %s] update in the PTX" k
    | l :: rest -> (
        match fields (strip_semi l) with
        | "add.u32", [dst; _; r] when String.equal r imm -> dst
        | _ -> go rest)
  in
  go (String.split_on_char '\n' ptx)

let assigned_reg_after_add ptx k =
  let tmp = add_result_after ptx k in
  match mov_dst_of ptx tmp with
  | Some r -> r
  | None -> Alcotest.failf "the [n + %s] update does not write a register" k

let store_index ptx =
  let rec go = function
    | [] -> Alcotest.fail "no wide multiply for the store address"
    | l :: rest -> (
        match fields (strip_semi l) with
        | "mul.wide.s32", [_dst; src; "4"] -> src
        | _ -> go rest)
  in
  go (String.split_on_char '\n' ptx)

(** The store must go through a register copied out of the assigned source
    before its update, not through the source's own register. *)
let check_store_index_copied name ptx =
  let src_reg = assigned_reg_after_add ptx "8" in
  let idx = store_index ptx in
  Alcotest.(check bool)
    (name ^ ": the store index is the copy, not the source register")
    false
    (String.equal idx src_reg) ;
  Alcotest.(check bool)
    (name ^ ": the copy is a mov from the source register before its update")
    true
    (has_mov ptx idx src_reg) ;
  check_copy_precedes
    name
    ptx
    ~copy_dst:idx
    ~copy_src:src_reg
    ~update_src:(add_result_after ptx "8")

let check_constructor_interp name k =
  let out = Array.make 16 (Interp.VFloat32 0.0) in
  Interp.run_kernel
    k
    ~block:(1, 1, 1)
    ~grid:(1, 1, 1)
    [("o", Interp.ArgArray out); ("p", Interp.ArgScalar (Interp.VInt32 2l))] ;
  Alcotest.(check bool)
    (name ^ ": the store lands at o[p] (2), not o[p + 8] (10)")
    true
    (match out.(2) with Interp.VFloat32 x -> Float.equal x 1.0 | _ -> false) ;
  Alcotest.(check bool)
    (name ^ ": out.(10) remains 0.0")
    true
    (match out.(10) with Interp.VFloat32 x -> Float.equal x 0.0 | _ -> false)

(* [eval_composite_expr] resolves a named record field through either the type
   helpers or the record registry; the hand-built W9 type has no helper, so
   register it for the Interpreter oracle. Unique name, so it cannot clobber a
   type another test registers. *)
let () =
  Sarek_registry.register_record
    "w9_point"
    ~fields:
      [
        {
          Sarek_registry.field_name = "ix";
          field_type = "int32";
          field_mutable = false;
        };
        {
          Sarek_registry.field_name = "iy";
          field_type = "int32";
          field_mutable = false;
        };
      ]
    ~size:2

let () =
  Alcotest.run
    "ptx_stable_vars"
    [
      ( "address folding",
        [
          Alcotest.test_case
            "W1: DLocal shadows a scalar parameter"
            `Quick
            (fun () -> check_not_folded "W1" (witness_local_shadows_param ()));
          Alcotest.test_case
            "W2: the scalar parameter is assigned"
            `Quick
            (fun () -> check_not_folded "W2" (witness_assigned_param ()));
          Alcotest.test_case
            "W3: an immutable let is assigned"
            `Quick
            (fun () -> check_not_folded "W3" (witness_assigned_let ()));
          Alcotest.test_case "W4: a helper assigns the name" `Quick (fun () ->
              check_not_folded "W4" (witness_helper_assigns ()));
          Alcotest.test_case
            "W5: the write is under a nested if"
            `Quick
            (fun () -> check_not_folded "W5" (witness_nested_branch ()));
          Alcotest.test_case
            "W6: the write is in a nested loop"
            `Quick
            (fun () -> check_not_folded "W6" (witness_nested_loop ()));
          Alcotest.test_case
            "W7: an assigned alias is copied"
            `Quick
            test_assigned_alias_copy;
          Alcotest.test_case
            "W8: the store index is the alias copy"
            `Quick
            test_assigned_source_ptx;
        ] );
      ( "assigned alias source",
        [
          Alcotest.test_case
            "W8: the store lands at o[p] (Interpreter)"
            `Quick
            test_assigned_source_interp;
        ] );
      ( "assigned constructor leaves",
        [
          Alcotest.test_case
            "W9: a record leaf aliases an assigned source (Interpreter)"
            `Quick
            (fun () ->
              check_constructor_interp "W9" (witness_assigned_record ()));
          Alcotest.test_case
            "W9: a record leaf aliases an assigned source (PTX)"
            `Quick
            (fun () ->
              check_store_index_copied
                "W9"
                (ptx_of (witness_assigned_record ())));
          Alcotest.test_case
            "W10: a tuple projection aliases an assigned source (Interpreter)"
            `Quick
            (fun () ->
              check_constructor_interp "W10" (witness_assigned_tuple ()));
          Alcotest.test_case
            "W10: a tuple projection aliases an assigned source (PTX)"
            `Quick
            (fun () ->
              check_store_index_copied
                "W10"
                (ptx_of (witness_assigned_tuple ())));
        ] );
      ( "assigned record projection",
        [
          Alcotest.test_case
            "W11: a field projection aliases an assigned record (Interpreter)"
            `Quick
            (fun () ->
              check_constructor_interp
                "W11"
                (witness_assigned_record_projection ()));
          Alcotest.test_case
            "W11: a field projection aliases an assigned record (PTX)"
            `Quick
            (fun () ->
              check_store_index_copied
                "W11"
                (ptx_of (witness_assigned_record_projection ())));
        ] );
      ( "assigned variant projection",
        [
          Alcotest.test_case
            "W12: a variant payload aliases an assigned source (Interpreter)"
            `Quick
            (fun () ->
              check_constructor_interp "W12" (witness_assigned_variant ()));
          Alcotest.test_case
            "W12: a variant payload aliases an assigned source (PTX)"
            `Quick
            (fun () ->
              check_store_index_copied
                "W12"
                (ptx_of (witness_assigned_variant ())));
        ] );
      ( "assigned intrinsic source",
        [
          Alcotest.test_case
            "W13: an intrinsic initializer aliases an assigned source (PTX)"
            `Quick
            (fun () ->
              check_store_index_copied
                "W13"
                (ptx_of (witness_assigned_intrinsic ())));
        ] );
    ]
