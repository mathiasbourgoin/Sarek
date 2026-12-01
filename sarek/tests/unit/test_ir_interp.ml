(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** Unit tests for Sarek_ir_interp - IR-based interpreter *)

open Sarek.Sarek_ir_interp
open Sarek_ir_types
open Alcotest

(** Helper to create a test environment *)
let make_env () =
  {
    vars = Hashtbl.create 16;
    vars_by_name = Hashtbl.create 16;
    arrays = Hashtbl.create 8;
    shared = Hashtbl.create 8;
    funcs = Hashtbl.create 8;
    policy = Sarek_policy.budget ~kernels:[];
    coopmats = Hashtbl.create 4;
  }

(** Helper to create a test thread state *)
let make_state ?(thread_idx = (0, 0, 0)) ?(block_idx = (0, 0, 0))
    ?(block_dim = (1, 1, 1)) ?(grid_dim = (1, 1, 1)) () =
  {thread_idx; block_idx; block_dim; grid_dim}

(** {1 Tests for eval_array_expr} *)

let test_array_read () =
  let env = make_env () in
  let state = make_state () in
  (* Create array: [10, 20, 30] *)
  let arr = Array.map (fun n -> VInt32 (Int32.of_int n)) [|10; 20; 30|] in
  Hashtbl.add env.arrays "data" arr ;
  (* Test: data[1] should return 20 *)
  let expr = EArrayRead ("data", EConst (CInt32 1l)) in
  let result = eval_expr state env expr in
  check
    (module struct
      type t = value

      let pp fmt = function
        | VInt32 n -> Format.fprintf fmt "VInt32 %ld" n
        | _ -> Format.fprintf fmt "<other>"

      let equal a b =
        match (a, b) with VInt32 x, VInt32 y -> x = y | _ -> false
    end)
    "array read"
    (VInt32 20l)
    result

let test_array_bounds () =
  let env = make_env () in
  let state = make_state () in
  let arr = Array.make 5 (VInt32 0l) in
  Hashtbl.add env.arrays "data" arr ;
  (* Test: data[10] should raise an error *)
  let expr = EArrayRead ("data", EConst (CInt32 10l)) in
  let raised_error = ref false in
  (try ignore (eval_expr state env expr) with _ -> raised_error := true) ;
  check bool "array bounds raises error" true !raised_error

let test_array_create () =
  let env = make_env () in
  let state = make_state () in
  (* Create array of size 5 *)
  let expr = EArrayCreate (TInt32, EConst (CInt32 5l), Global) in
  match eval_expr state env expr with
  | VArray arr ->
      check int "array length" 5 (Array.length arr) ;
      check
        (module struct
          type t = value

          let pp fmt = function
            | VInt32 n -> Format.fprintf fmt "VInt32 %ld" n
            | _ -> Format.fprintf fmt "<other>"

          let equal a b =
            match (a, b) with VInt32 x, VInt32 y -> x = y | _ -> false
        end)
        "array init"
        (VInt32 0l)
        arr.(0)
  | _ -> fail "expected VArray"

let test_array_len () =
  let env = make_env () in
  let state = make_state () in
  let arr = Array.make 7 (VInt32 0l) in
  Hashtbl.add env.arrays "data" arr ;
  (* Test: length(data) should return 7 *)
  let expr = EArrayLen "data" in
  match eval_expr state env expr with
  | VInt32 n -> check int32 "array length" 7l n
  | _ -> fail "expected VInt32"

(** {1 Tests for eval_composite_expr} *)

let test_record_creation () =
  let env = make_env () in
  let state = make_state () in
  (* Create record: {x = 10; y = 20} *)
  let expr =
    ERecord ("point", [("x", EConst (CInt32 10l)); ("y", EConst (CInt32 20l))])
  in
  match eval_expr state env expr with
  | VRecord (name, fields) ->
      check string "record type" "point" name ;
      check int "record fields" 2 (Array.length fields) ;
      check
        (module struct
          type t = value

          let pp fmt = function
            | VInt32 n -> Format.fprintf fmt "VInt32 %ld" n
            | _ -> Format.fprintf fmt "<other>"

          let equal a b =
            match (a, b) with VInt32 x, VInt32 y -> x = y | _ -> false
        end)
        "first field"
        (VInt32 10l)
        fields.(0)
  | _ -> fail "expected VRecord"

let test_variant_creation () =
  let env = make_env () in
  let state = make_state () in
  (* Create variant: Some(42) *)
  let expr = EVariant ("option", "Some", [EConst (CInt32 42l)]) in
  match eval_expr state env expr with
  | VVariant (ty, _tag, args) ->
      check string "variant type" "option" ty ;
      check int "variant args" 1 (List.length args) ;
      check
        (module struct
          type t = value

          let pp fmt = function
            | VInt32 n -> Format.fprintf fmt "VInt32 %ld" n
            | _ -> Format.fprintf fmt "<other>"

          let equal a b =
            match (a, b) with VInt32 x, VInt32 y -> x = y | _ -> false
        end)
        "variant arg"
        (VInt32 42l)
        (List.hd args)
  | _ -> fail "expected VVariant"

(** {1 Tests for eval_control_flow} *)

let test_if_then_else () =
  let env = make_env () in
  let state = make_state () in
  (* if true then 10 else 20 *)
  let expr =
    EIf (EConst (CBool true), EConst (CInt32 10l), EConst (CInt32 20l))
  in
  match eval_expr state env expr with
  | VInt32 n -> check int32 "if true" 10l n
  | _ -> fail "expected VInt32"

let test_if_false () =
  let env = make_env () in
  let state = make_state () in
  (* if false then 10 else 20 *)
  let expr =
    EIf (EConst (CBool false), EConst (CInt32 10l), EConst (CInt32 20l))
  in
  match eval_expr state env expr with
  | VInt32 n -> check int32 "if false" 20l n
  | _ -> fail "expected VInt32"

(** {1 Tests for eval_special_expr} *)

let test_cast_int32_to_float () =
  let env = make_env () in
  let state = make_state () in
  (* cast 42 to float32 *)
  let expr = ECast (TFloat32, EConst (CInt32 42l)) in
  match eval_expr state env expr with
  | VFloat32 f -> check (float 0.001) "cast to float" 42.0 f
  | _ -> fail "expected VFloat32"

let test_cast_float_to_int () =
  let env = make_env () in
  let state = make_state () in
  (* cast 42.7 to int32 *)
  let expr = ECast (TInt32, EConst (CFloat32 42.7)) in
  match eval_expr state env expr with
  | VInt32 n -> check int32 "cast to int" 42l n
  | _ -> fail "expected VInt32"

(** {1 Tests for binary operations} *)

let test_binop_add () =
  let env = make_env () in
  let state = make_state () in
  (* 10 + 20 = 30 *)
  let expr = EBinop (Add, EConst (CInt32 10l), EConst (CInt32 20l)) in
  match eval_expr state env expr with
  | VInt32 n -> check int32 "add" 30l n
  | _ -> fail "expected VInt32"

let test_binop_mul () =
  let env = make_env () in
  let state = make_state () in
  (* 5 * 7 = 35 *)
  let expr = EBinop (Mul, EConst (CInt32 5l), EConst (CInt32 7l)) in
  match eval_expr state env expr with
  | VInt32 n -> check int32 "multiply" 35l n
  | _ -> fail "expected VInt32"

let test_binop_lt () =
  let env = make_env () in
  let state = make_state () in
  (* 10 < 20 = true *)
  let expr = EBinop (Lt, EConst (CInt32 10l), EConst (CInt32 20l)) in
  match eval_expr state env expr with
  | VBool b -> check bool "less than true" true b
  | _ -> fail "expected VBool"

let test_binop_shr_negative_is_arithmetic () =
  (* Ir.Shr is arithmetic (sign-extending) on every consumer - see G phase 1
     in the unpublished fix-critical-semantics-evidence.md note. (-16) >> 2 must be -4,
     not the logical-shift result 1073741820. *)
  let env = make_env () in
  let state = make_state () in
  let expr = EBinop (Shr, EConst (CInt32 (-16l)), EConst (CInt32 2l)) in
  match eval_expr state env expr with
  | VInt32 n -> check int32 "(-16) shr 2 is arithmetic" (-4l) n
  | _ -> fail "expected VInt32"

let test_binop_int64_compare_above_bit31 () =
  (* Regression (2026-07 audit M4): int64 comparisons used to route through
     to_int32, truncating operands. 2^32 > 0 must hold; truncated it would
     compare 0 > 0 = false. Also covers Lt/Le/Ge via the same arms. *)
  let env = make_env () in
  let state = make_state () in
  let big =
    4294967296L
    (* 2^32: truncates to 0l *)
  in
  let check_cmp op a b expected label =
    let expr = EBinop (op, EConst (CInt64 a), EConst (CInt64 b)) in
    match eval_expr state env expr with
    | VBool r -> check bool label expected r
    | _ -> fail "expected VBool"
  in
  check_cmp Gt big 0L true "2^32 > 0" ;
  check_cmp Lt 0L big true "0 < 2^32" ;
  check_cmp Le big 0L false "2^32 <= 0 is false" ;
  check_cmp Ge Int64.min_int Int64.max_int false "min_int64 >= max_int64" ;
  check_cmp Lt Int64.min_int Int64.max_int true "min_int64 < max_int64"

let test_binop_int64_bitwise_and_shift () =
  (* Regression (2026-07 audit M4): 64-bit shift/bitwise ops used to truncate
     to 32 bits, diverging from the PTX/CUDA/OpenCL backends' 64-bit ops. *)
  let env = make_env () in
  let state = make_state () in
  let eval e = eval_expr state env e in
  (match eval (EBinop (Shl, EConst (CInt64 1L), EConst (CInt32 40l))) with
  | VInt64 n -> check int64 "1L shl 40" 1099511627776L n
  | _ -> fail "expected VInt64") ;
  (match
     eval (EBinop (Shr, EConst (CInt64 (-1099511627776L)), EConst (CInt32 40l)))
   with
  | VInt64 n -> check int64 "arithmetic shr 40" (-1L) n
  | _ -> fail "expected VInt64") ;
  (match
     eval
       (EBinop
          (BitAnd, EConst (CInt64 0xFF00000000L), EConst (CInt64 0x0F00000000L)))
   with
  | VInt64 n -> check int64 "band above bit31" 0x0F00000000L n
  | _ -> fail "expected VInt64") ;
  (match eval (EUnop (BitNot, EConst (CInt64 0L))) with
  | VInt64 n -> check int64 "bnot 0L" (-1L) n
  | _ -> fail "expected VInt64") ;
  (match
     eval
       (EBinop
          (BitOr, EConst (CInt64 0xF000000000L), EConst (CInt64 0x0F00000000L)))
   with
  | VInt64 n -> check int64 "bor above bit31" 0xFF00000000L n
  | _ -> fail "expected VInt64") ;
  (match
     eval
       (EBinop
          (BitXor, EConst (CInt64 0xFF00000000L), EConst (CInt64 0x0F00000000L)))
   with
  | VInt64 n -> check int64 "bxor above bit31" 0xF000000000L n
  | _ -> fail "expected VInt64") ;
  (* Mixed-width promotion arm: VInt32 promotes to Int64 for the compare. *)
  match eval (EBinop (Lt, EConst (CInt32 0l), EConst (CInt64 4294967296L))) with
  | VBool b -> check bool "mixed 0l < 2^32" true b
  | _ -> fail "expected VBool"

let test_binop_float_mod_is_fmod () =
  (* Regression (audit M1 follow-up): float Mod had no float arms and
     truncated operands to ints. It must be C fmod (Float.rem). *)
  let env = make_env () in
  let state = make_state () in
  (match
     eval_expr
       state
       env
       (EBinop (Mod, EConst (CFloat64 1e17), EConst (CFloat64 3.0)))
   with
  | VFloat64 f -> check (float 0.0) "1e17 fmod 3" 1.0 f
  | _ -> fail "expected VFloat64") ;
  match
    eval_expr
      state
      env
      (EBinop (Mod, EConst (CFloat64 (-7.5)), EConst (CFloat64 2.0)))
  with
  | VFloat64 f -> check (float 0.0) "-7.5 fmod 2 keeps dividend sign" (-1.5) f
  | _ -> fail "expected VFloat64"

let test_fmod_intrinsic () =
  (* Float32.fmod / Float64.fmod (float-mod-intrinsic): the explicit function
     form reaches the eval_float{32,64}_math_intrinsic "fmod" arms and returns
     C fmod (Float.rem) — sign of the dividend, magnitude < |divisor|. Probes
     all four sign quadrants and a large-|x| case. *)
  let env = make_env () in
  let state = make_state () in
  let f64 x y =
    EIntrinsic (["Float64"], "fmod", [EConst (CFloat64 x); EConst (CFloat64 y)])
  in
  let f32 x y =
    EIntrinsic (["Float32"], "fmod", [EConst (CFloat32 x); EConst (CFloat32 y)])
  in
  let ck64 name x y expected =
    match eval_expr state env (f64 x y) with
    | VFloat64 f -> check (float 0.0) name expected f
    | _ -> fail "expected VFloat64"
  in
  let ck32 name x y expected =
    match eval_expr state env (f32 x y) with
    | VFloat32 f -> check (float 1e-6) name expected f
    | _ -> fail "expected VFloat32"
  in
  (* Four sign quadrants: result sign follows the dividend, not the divisor. *)
  ck64 "f64 +7.5 % +2" 7.5 2.0 1.5 ;
  ck64 "f64 -7.5 % +2" (-7.5) 2.0 (-1.5) ;
  ck64 "f64 +7.5 % -2" 7.5 (-2.0) 1.5 ;
  ck64 "f64 -7.5 % -2" (-7.5) (-2.0) (-1.5) ;
  (* |x| >> |y|: exact for this magnitude. *)
  ck64 "f64 1e17 % 3" 1e17 3.0 1.0 ;
  ck32 "f32 +7.5 % +2" 7.5 2.0 1.5 ;
  ck32 "f32 -7.5 % -2" (-7.5) (-2.0) (-1.5) ;
  (* Review-raised edge cases (the GLSL/WGSL single-pass form got these wrong;
     the interpreter's Float.rem is C-conformant and is the golden reference). *)
  (* Infinite divisor: C fmod(x, +/-inf) = x for finite x. *)
  ck64 "f64 5 % +inf" 5.0 Float.infinity 5.0 ;
  ck64 "f64 -5 % -inf" (-5.0) Float.neg_infinity (-5.0) ;
  (* Huge |x/y| ratio (>> 2^53): the truncated-quotient single pass fails; the
     exact remainder is well-defined. *)
  ck64 "f64 1e30 % 3" 1e30 3.0 (Float.rem 1e30 3.0) ;
  (* NaN domain: y = 0 and |x| = inf both yield NaN per C. *)
  let is_nan64 name x y =
    match eval_expr state env (f64 x y) with
    | VFloat64 f -> check bool name true (Float.is_nan f)
    | _ -> fail "expected VFloat64"
  in
  is_nan64 "f64 1 % 0 = nan" 1.0 0.0 ;
  is_nan64 "f64 inf % 3 = nan" Float.infinity 3.0

let test_binop_eq () =
  let env = make_env () in
  let state = make_state () in
  (* 42 = 42 = true *)
  let expr = EBinop (Eq, EConst (CInt32 42l), EConst (CInt32 42l)) in
  match eval_expr state env expr with
  | VBool b -> check bool "equals" true b
  | _ -> fail "expected VBool"

(** {1 Tests for unary operations} *)

let test_unop_neg () =
  let env = make_env () in
  let state = make_state () in
  (* -42 *)
  let expr = EUnop (Neg, EConst (CInt32 42l)) in
  match eval_expr state env expr with
  | VInt32 n -> check int32 "negate" (-42l) n
  | _ -> fail "expected VInt32"

let test_unop_not () =
  let env = make_env () in
  let state = make_state () in
  (* not true = false *)
  let expr = EUnop (Not, EConst (CBool true)) in
  match eval_expr state env expr with
  | VBool b -> check bool "not" false b
  | _ -> fail "expected VBool"

(** {1 Tests for statement execution} *)

let test_stmt_assign () =
  let env = make_env () in
  let state = make_state () in
  let arr = Array.make 5 (VInt32 0l) in
  Hashtbl.add env.arrays "output" arr ;
  (* output[2] <- 99 *)
  let stmt =
    SAssign (LArrayElem ("output", EConst (CInt32 2l)), EConst (CInt32 99l))
  in
  exec_stmt state env stmt ;
  match arr.(2) with
  | VInt32 n -> check int32 "assign" 99l n
  | _ -> fail "expected VInt32"

(* An out-of-range store through LArrayElem must be the INTERPRETER's error, not
   OCaml's. Both arms of assign_lvalue reject it — OCaml bounds-checks arrays, so
   nothing was ever corrupted and the backlog entry claiming memory unsafety was
   wrong — but LArrayElem raised a bare Invalid_argument naming neither the
   array, the index nor the length, while the LArrayElemExpr arm beside it
   raised Array_bounds_error naming all three. Matching the CONSTRUCTOR rather
   than the rendered message: a reworded error_to_string must not silently
   reclassify this. *)
let test_stmt_assign_out_of_bounds () =
  let env = make_env () in
  let state = make_state () in
  Hashtbl.add env.arrays "output" (Array.make 5 (VInt32 0l)) ;
  let stmt =
    SAssign (LArrayElem ("output", EConst (CInt32 7l)), EConst (CInt32 99l))
  in
  match exec_stmt state env stmt with
  | () -> fail "expected an out-of-bounds store to raise"
  | exception
      Sarek.Interp_error.Interpreter_error
        (Sarek.Interp_error.Array_bounds_error {array_name; index; length}) ->
      check string "names the array" "output" array_name ;
      check int "names the index" 7 index ;
      check int "names the length" 5 length
  | exception Invalid_argument _ ->
      fail
        "raised OCaml's Invalid_argument: the store is caught, but the \
         diagnostic names neither array, index nor length"

(* Uncaught, an interpreter error used to print as an opaque constructor with
   none of error_to_string's detail, so every test reporting one carried its own
   `describe` wrapper. The three sibling error modules register a printer; this
   one did not. Asserts the printer is REACHED (the message is the detailed one)
   rather than that some string is non-empty — Printexc always returns
   something, so a length check would pass without the printer. *)
let test_interp_error_has_printer () =
  let e =
    Sarek.Interp_error.Interpreter_error
      (Sarek.Interp_error.Array_bounds_error
         {array_name = "buf"; index = 9; length = 4})
  in
  let s = Printexc.to_string e in
  let contains hay needle =
    let nh = String.length hay and nn = String.length needle in
    let rec go i =
      i + nn <= nh && (String.sub hay i nn = needle || go (i + 1))
    in
    nn > 0 && go 0
  in
  check
    bool
    "printer reached (not the opaque constructor)"
    true
    (contains s "buf" && contains s "9" && contains s "4")

let test_stmt_let () =
  let env = make_env () in
  let state = make_state () in
  (* let x = 42 in () *)
  let var =
    {var_name = "x"; var_id = 1; var_type = TInt32; var_mutable = false}
  in
  let stmt = SLet (var, EConst (CInt32 42l), SEmpty) in
  exec_stmt state env stmt ;
  match lookup_var env var with
  | VInt32 n -> check int32 "let binding" 42l n
  | _ -> fail "expected VInt32"

(* Issue #441: an [SReturn] nested inside an [SIf] must abort the REST of the
   kernel body, not merely skip itself. Before the Return effect the
   interpreter treated a nested [SReturn] as a no-op, so execution fell through
   to the following statement and thread 0 wrote [x.(0) <- 1]. *)
let test_early_return_in_if () =
  let x =
    {var_name = "x"; var_id = 0; var_type = TVec TInt32; var_mutable = false}
  in
  let tid = EIntrinsic ([], "thread_idx_x", []) in
  let ir =
    {
      default_kernel with
      kern_name = "p1_sreturn";
      kern_params =
        [DParam (x, Some {arr_elttype = TInt32; arr_memspace = Global})];
      kern_body =
        SSeq
          [
            SIf
              ( EBinop (Eq, tid, EConst (CInt32 0l)),
                SReturn (EConst CUnit),
                None );
            SAssign (LArrayElem ("x", tid), EConst (CInt32 1l));
          ];
    }
  in
  let arr = Array.make 4 (VInt32 0l) in
  run_kernel ir ~block:(4, 1, 1) ~grid:(1, 1, 1) [("x", ArgArray arr)] ;
  check
    (module struct
      type t = value

      let pp fmt = function
        | VInt32 n -> Format.fprintf fmt "VInt32 %ld" n
        | _ -> Format.fprintf fmt "<other>"

      let equal a b =
        match (a, b) with VInt32 x, VInt32 y -> x = y | _ -> false
    end)
    "thread 0 returned before the store"
    (VInt32 0l)
    arr.(0) ;
  check
    (module struct
      type t = value

      let pp fmt = function
        | VInt32 n -> Format.fprintf fmt "VInt32 %ld" n
        | _ -> Format.fprintf fmt "<other>"

      let equal a b =
        match (a, b) with VInt32 x, VInt32 y -> x = y | _ -> false
    end)
    "other threads stored"
    (VInt32 1l)
    arr.(3)

(* A thread that returns early is finished and will never arrive at a later
   block barrier. The completion accounting must reflect that, so the barrier
   reports BSP_deadlock instead of releasing for a thread that already exited.
   Kernel: if tid = 0 then return; barrier; x.(tid) <- 1 with two threads. *)
let test_early_return_then_barrier_deadlock () =
  let x =
    {var_name = "x"; var_id = 0; var_type = TVec TInt32; var_mutable = false}
  in
  let tid = EIntrinsic ([], "thread_idx_x", []) in
  let ir =
    {
      default_kernel with
      kern_name = "p1_sreturn_barrier";
      kern_params =
        [DParam (x, Some {arr_elttype = TInt32; arr_memspace = Global})];
      kern_body =
        SSeq
          [
            SIf
              ( EBinop (Eq, tid, EConst (CInt32 0l)),
                SReturn (EConst CUnit),
                None );
            SBarrier;
            SAssign (LArrayElem ("x", tid), EConst (CInt32 1l));
          ];
    }
  in
  let arr = Array.make 2 (VInt32 0l) in
  try
    run_kernel ir ~block:(2, 1, 1) ~grid:(1, 1, 1) [("x", ArgArray arr)] ;
    fail "expected BSP_deadlock: thread 0 returned before the barrier"
  with
  | Sarek.Interp_error.Interpreter_error (Sarek.Interp_error.BSP_deadlock _) ->
      ()
  | e ->
      fail
        (Printf.sprintf "expected BSP_deadlock, got %s" (Printexc.to_string e))

let test_stmt_if () =
  let env = make_env () in
  let state = make_state () in
  Hashtbl.add env.vars_by_name "counter" (VInt32 0l) ;
  (* if true then () else () *)
  let stmt = SIf (EConst (CBool true), SEmpty, Some SEmpty) in
  exec_stmt state env stmt ;
  check bool "if executed" true true

let test_stmt_while () =
  let env = make_env () in
  let state = make_state () in
  let counter_var =
    {var_name = "i"; var_id = 1; var_type = TInt32; var_mutable = true}
  in
  bind_var env counter_var (VInt32 0l) ;
  (* while i < 3 do i <- i + 1 *)
  let cond = EBinop (Lt, EVar counter_var, EConst (CInt32 3l)) in
  let body =
    SAssign
      (LVar counter_var, EBinop (Add, EVar counter_var, EConst (CInt32 1l)))
  in
  let stmt = SWhile (cond, body) in
  exec_stmt state env stmt ;
  match lookup_var env counter_var with
  | VInt32 n -> check int32 "while loop" 3l n
  | _ -> fail "expected VInt32"

let test_stmt_for () =
  let env = make_env () in
  let state = make_state () in
  let i_var =
    {var_name = "i"; var_id = 1; var_type = TInt32; var_mutable = true}
  in
  let sum_var =
    {var_name = "sum"; var_id = 2; var_type = TInt32; var_mutable = true}
  in
  bind_var env sum_var (VInt32 0l) ;
  (* for i = 0 to 4 do sum <- sum + i *)
  let body = SAssign (LVar sum_var, EBinop (Add, EVar sum_var, EVar i_var)) in
  let stmt = SFor (i_var, EConst (CInt32 0l), EConst (CInt32 4l), Upto, body) in
  exec_stmt state env stmt ;
  match lookup_var env sum_var with
  | VInt32 n -> check int32 "for loop sum" 10l n (* 0+1+2+3+4 = 10 *)
  | _ -> fail "expected VInt32"

(** {1 Tests for value conversions} *)

let test_to_int32 () =
  check int32 "int32" 42l (to_int32 (VInt32 42l)) ;
  check int32 "int64" 100l (to_int32 (VInt64 100L)) ;
  check int32 "float32" 42l (to_int32 (VFloat32 42.9)) ;
  check int32 "bool true" 1l (to_int32 (VBool true)) ;
  check int32 "bool false" 0l (to_int32 (VBool false))

let test_to_bool () =
  check bool "true" true (to_bool (VBool true)) ;
  check bool "false" false (to_bool (VBool false)) ;
  check bool "int32 nonzero" true (to_bool (VInt32 42l)) ;
  check bool "int32 zero" false (to_bool (VInt32 0l))

(** {1 Test suite} *)

let () =
  run
    "Sarek_ir_interp"
    [
      ( "array_operations",
        [
          test_case "array_read" `Quick test_array_read;
          test_case "array_bounds" `Quick test_array_bounds;
          test_case "array_create" `Quick test_array_create;
          test_case "array_len" `Quick test_array_len;
        ] );
      ( "composite_types",
        [
          test_case "record_creation" `Quick test_record_creation;
          test_case "variant_creation" `Quick test_variant_creation;
        ] );
      ( "control_flow",
        [
          test_case "if_then_else" `Quick test_if_then_else;
          test_case "if_false" `Quick test_if_false;
        ] );
      ( "special_operations",
        [
          test_case "cast_int_to_float" `Quick test_cast_int32_to_float;
          test_case "cast_float_to_int" `Quick test_cast_float_to_int;
        ] );
      ( "binary_operations",
        [
          test_case "add" `Quick test_binop_add;
          test_case "multiply" `Quick test_binop_mul;
          test_case "less_than" `Quick test_binop_lt;
          test_case
            "int64_compare_above_bit31"
            `Quick
            test_binop_int64_compare_above_bit31;
          test_case
            "int64_bitwise_and_shift"
            `Quick
            test_binop_int64_bitwise_and_shift;
          test_case "equals" `Quick test_binop_eq;
          test_case "float_mod_is_fmod" `Quick test_binop_float_mod_is_fmod;
          test_case "fmod_intrinsic" `Quick test_fmod_intrinsic;
          test_case
            "shr_negative_is_arithmetic"
            `Quick
            test_binop_shr_negative_is_arithmetic;
        ] );
      ( "unary_operations",
        [
          test_case "negate" `Quick test_unop_neg;
          test_case "not" `Quick test_unop_not;
        ] );
      ( "statements",
        [
          test_case "assign" `Quick test_stmt_assign;
          test_case "assign_out_of_bounds" `Quick test_stmt_assign_out_of_bounds;
          test_case "error_has_printer" `Quick test_interp_error_has_printer;
          test_case "let_binding" `Quick test_stmt_let;
          test_case "if_stmt" `Quick test_stmt_if;
          test_case "early_return_in_if" `Quick test_early_return_in_if;
          test_case
            "early_return_then_barrier_deadlock"
            `Quick
            test_early_return_then_barrier_deadlock;
          test_case "while_loop" `Quick test_stmt_while;
          test_case "for_loop" `Quick test_stmt_for;
        ] );
      ( "value_conversions",
        [
          test_case "to_int32" `Quick test_to_int32;
          test_case "to_bool" `Quick test_to_bool;
        ] );
    ]
