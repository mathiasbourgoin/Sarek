(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** The PTX address facts (#540) are flow-insensitive: an index
    [let v = atom + c] folds into [atom + c] as an immediate offset, and a write
    to [atom] after the folded use reaches that use again through the loop
    back-edge, where the later [forget_name] cannot help. Kernel source cannot
    build these witnesses (the PPX always lowers [kern_locals = []], no pass
    declares a [DLocal]/[DShared] under a new name, and an immutable binding is
    not assignable), but the IR API can, so the generator must not trust a
    register the kernel writes.

    Device-free: the fact is visible in the PTX as a folded store address
    ([st.global.f32 [%rd+4]]) instead of a store through [v]'s own register
    ([st.global.f32 [%rd]]). The three witnesses are those of issue #574. *)

open Sarek_ir_types
open Sarek_codegen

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
        ] );
    ]
