(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Sarek_ir_cuda - CUDA Code Generation from Sarek IR
 *
 * Generates CUDA C source code from Sarek_ir.kernel.
 * This is the Phase 4 replacement for the Kirc_Ast-based Gen.ml generator.
 *
 * Features:
 * - Direct generation from clean IR (not legacy Kirc_Ast)
 * - Intrinsic registry support for extensible builtins
 * - Record/variant type support with C struct generation
 * - Pragma support for optimization hints
 ******************************************************************************)

open Sarek_ir_types

(** Local error module — same raised exception as the package-level
    [Cuda_error]. *)
module Codegen_error = Sarek_backend_error.Backend_error.Make (struct
  let name = "CUDA"
end)

let reject_loop_counter_assignments =
  Sarek_ir_codegen.reject_loop_counter_assignments
    ~raise_:(fun reason ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct "loop-counter assignment" reason))
    ~backend:"CUDA"

module Dispatch = Sarek_ir_intrinsic_dispatch
module C_arith = Sarek_ir_c_arith

(** Raise a located invalid-argument-count error (atomic-arity helper for the
    shared {!Dispatch.emit_atomic}). *)
let bad_arity n e g =
  Codegen_error.raise_error (Codegen_error.invalid_arg_count n e g)

(** Everything one run of {!generate_with_types} needs to know that is not
    reachable from the IR node it is currently emitting. It is a VALUE threaded
    through the emit functions, not module state, and that is the whole point of
    backlog-185/200: the field below used to be a module-level [ref], so a
    second generation — on another domain, or simply a later one after
    {!Sarek_transpile} had written it — read the first one's value.

    [variants] is the kernel's own [kern_variants], read by the
    [SMatch]/[EMatch] arms to recover a constructor's payload types. Derived
    from the kernel, so it could be re-derived at each use site; it is carried
    here because that is where the ref it replaces was read from.

    It is the ONLY field. A mid-refactor draft also carried the framework tag,
    threaded in as [?framework] so a caller could pick the registry spelling;
    that was dropped once it was clear every caller passed this backend its own
    name. The record survives the shrink deliberately — a one-field record is
    the honest shape for "one run's state", and the next thing that needs
    threading has somewhere to go. *)
type state = {
  variants : (string * (string * elttype list) list) list;
  coopmat : Sarek_ir_cuda_coopmat.context;
      (** what the [SCoopmat] arm reads from the whole kernel: buffer element
          types (to refuse a fragment loaded from the wrong one) and each
          operand fragment's load layout *)
  narrowing : narrowing;
      (** which f32 -> f16 narrowings of the function being emitted go through
          [sarek_f32_barrier] *)
  sites : narrowing_sites;
      (** the narrowings met so far in this generation (kernel and helpers), for
          the explain report; shared by the states of its helpers *)
  arith : Sarek_ir_c_arith.env;
      (** operand types for wrapping signed arithmetic (Sarek_ir_c_arith) *)
  float_int : Sarek_ir_float_int.t;
      (** saturating or raw float -> integer conversion, and the conversions
          used so far (shared by the states of the helpers) *)
}

(** [Barrier_unless_exact facts]: every narrowing keeps the barrier unless
    {!Sarek_ir_f16_narrowing.needs_barrier} proves one rounding equals two.
    [Barrier_always]: every narrowing keeps it, the proof being switched off
    ([Sarek_policy.restrict Narrowing_proof]). [Single_rounding]: none does, by
    the [Single_rounding] grant of the kernel's budget
    ({!Sarek_f16_policy.accept_single_rounding};
    specs/f16-narrowing-barrier.md). *)
and narrowing =
  | Barrier_unless_exact of Sarek_ir_f16_narrowing.facts
  | Barrier_always
  | Single_rounding

and narrowing_sites = {mutable total : int; mutable proven : int}

(* The kernel's budget, so that a fused kernel holds the grant only if all its
   members do (Sarek_policy.register_fused). *)
let single_rounding (k : kernel) =
  Sarek_policy.Budget.permits
    (Sarek_policy.budget ~kernels:[k.kern_name])
    (Sarek_policy.Deviation Sarek_policy.Single_rounding)

let proven_narrowing (k : kernel) =
  if Sarek_policy.restricted Sarek_policy.Narrowing_proof then Barrier_always
  else Barrier_unless_exact (Sarek_ir_f16_narrowing.of_kernel k)

(** The state for emitting [k]. *)
let state ?block ?records (k : kernel) : state =
  {
    variants = k.kern_variants;
    coopmat = Sarek_ir_cuda_coopmat.kernel_context ?block k;
    narrowing =
      (if single_rounding k then Single_rounding else proven_narrowing k);
    sites = {total = 0; proven = 0};
    arith = Sarek_ir_c_arith.env_of_kernel ?records k;
    float_int = Sarek_ir_float_int.of_kernel k;
  }

(** The state for emitting helper [hf] of the kernel whose state is [st]. *)
let helper_state st (hf : helper_func) =
  match st.narrowing with
  | Single_rounding | Barrier_always -> st
  | Barrier_unless_exact _ ->
      {
        st with
        narrowing = Barrier_unless_exact (Sarek_ir_f16_narrowing.of_helper hf);
      }

let narrowing_form st e : Sarek_ir_f16_narrowing.form =
  let form : Sarek_ir_f16_narrowing.form =
    match st.narrowing with
    | Single_rounding -> Plain
    | Barrier_always -> Barrier
    | Barrier_unless_exact facts -> Sarek_ir_f16_narrowing.form facts e
  in
  st.sites.total <- st.sites.total + 1 ;
  (match form with
  | Barrier -> ()
  | Plain | Signed_product _ -> st.sites.proven <- st.sites.proven + 1) ;
  form

(* The explain record of one kernel generation, once the narrowings are counted.
   A kernel with no f32 -> f16 narrowing is not reported. *)
let report_narrowing (k : kernel) st =
  if st.sites.total > 0 && Sarek_policy.reporting () then
    let decision =
      match st.narrowing with
      | Single_rounding ->
          let grant = Sarek_policy.Deviation Sarek_policy.Single_rounding in
          Sarek_policy.Applied
            (Sarek_policy.Granted
               {
                 grants = [grant];
                 reason =
                   Option.value
                     ~default:""
                     (Sarek_policy.Budget.reason
                        (Sarek_policy.budget ~kernels:[k.kern_name])
                        grant);
                 lowering = None;
               })
      | Barrier_always ->
          Sarek_policy.decide
            (Sarek_policy.effective ~kernel:k.kern_name)
            Sarek_policy.Narrowing_proof
            ~backend:"cuda-c"
      | Barrier_unless_exact _ when st.sites.proven = 0 ->
          Sarek_policy.Refused
            (Printf.sprintf
               "0/%d narrowings proven exact, the barrier is kept"
               st.sites.total)
      | Barrier_unless_exact _ ->
          Sarek_policy.Applied
            (Sarek_policy.Proof
               (Printf.sprintf
                  "%d/%d narrowings proven exact"
                  st.sites.proven
                  st.sites.total))
    in
    Sarek_policy.report
      {
        kernel = k.kern_name;
        target = "gen:cuda-c";
        optimisation = Sarek_policy.Narrowing_proof;
        decision;
      }

(** {1 Type Mapping} *)

let mangle_name = Sarek_ir_codegen.mangle_name

(** Map Sarek IR element type to CUDA C type string *)
let rec cuda_type_of_elttype = function
  | TInt32 -> "int"
  | TInt64 -> "long long"
  | TFloat16 -> "__half"
  | TFloat32 -> "float"
  | TFloat64 -> "double"
  | TUint8 ->
      (* 8-bit storage (Sarek_ir_int8). C promotes an [unsigned char] operand
         to [int] by zero extension and converts an [int] stored into one
         modulo 2^8, which is the storage semantics exactly, so reads, stores
         and [ECast] need no arm of their own. Also the element type of an
         8-bit cooperative-matrix operand buffer; Sarek_ir_cuda_coopmat reads
         it as unsigned char (u8) or signed char (s8) as the fragment says. *)
      "unsigned char"
  | TInt8 ->
      (* Promotion sign-extends. The conversion of an out-of-range [int] to
         [signed char] is implementation-defined before C++20; clang (HIP) and
         nvcc both define it as modulo 2^8, which C++20 made normative, and
         test_int8_storage_e2e measures it against the interpreter. *)
      "signed char"
  | TBool -> "int"
  | TUnit -> "void"
  | TRecord (name, _) -> mangle_name name
  | TVariant (name, _) -> mangle_name name
  | TArray (elt, _) -> cuda_type_of_elttype elt ^ "*"
  | TVec elt -> cuda_type_of_elttype elt ^ "*"

(** Map Sarek IR element type to CUDA C type for kernel parameters *)
let cuda_param_type = function
  | TVec elt -> cuda_type_of_elttype elt ^ "* __restrict__"
  | TArray (elt, _) -> cuda_type_of_elttype elt ^ "*"
  | t -> cuda_type_of_elttype t

(** {1 Thread Intrinsics} *)

let cuda_thread_intrinsic name =
  match name with
  (* Support both idx and id naming conventions *)
  | "thread_id_x" | "thread_idx_x" -> Dispatch.c_signed_int "threadIdx.x"
  | "thread_id_y" | "thread_idx_y" -> Dispatch.c_signed_int "threadIdx.y"
  | "thread_id_z" | "thread_idx_z" -> Dispatch.c_signed_int "threadIdx.z"
  | "block_id_x" | "block_idx_x" -> Dispatch.c_signed_int "blockIdx.x"
  | "block_id_y" | "block_idx_y" -> Dispatch.c_signed_int "blockIdx.y"
  | "block_id_z" | "block_idx_z" -> Dispatch.c_signed_int "blockIdx.z"
  | "block_dim_x" -> Dispatch.c_signed_int "blockDim.x"
  | "block_dim_y" -> Dispatch.c_signed_int "blockDim.y"
  | "block_dim_z" -> Dispatch.c_signed_int "blockDim.z"
  | "grid_dim_x" -> Dispatch.c_signed_int "gridDim.x"
  | "grid_dim_y" -> Dispatch.c_signed_int "gridDim.y"
  | "grid_dim_z" -> Dispatch.c_signed_int "gridDim.z"
  | "global_thread_id" | "global_idx" | "global_idx_x" ->
      Dispatch.c_signed_int "(threadIdx.x + blockIdx.x * blockDim.x)"
  | "global_idx_y" ->
      Dispatch.c_signed_int "(threadIdx.y + blockIdx.y * blockDim.y)"
  | "global_idx_z" ->
      Dispatch.c_signed_int "(threadIdx.z + blockIdx.z * blockDim.z)"
  | "global_size" -> Dispatch.c_signed_int "(blockDim.x * gridDim.x)"
  | name -> Codegen_error.raise_error (Codegen_error.unknown_intrinsic name)

(** {1 Expression Generation} *)

(* Every node goes through [C_arith.visit], which hands it the typing its
   parent computed: the wrapping arithmetic types each node once. *)
let rec gen_expr st buf e =
  C_arith.visit st.arith e (fun () -> gen_expr_node st buf e)

and gen_expr_node st buf = function
  | EConst (CInt32 n) -> Buffer.add_string buf (Dispatch.c_int32_literal n)
  | EConst (CInt64 n) ->
      Buffer.add_string buf (Dispatch.c_int64_literal ~suffix:"LL" n)
  | EConst (CFloat32 f) ->
      let s = Printf.sprintf "%.17g" f in
      (* Ensure decimal point for valid C/CUDA float literal *)
      let s =
        if String.contains s '.' || String.contains s 'e' then s else s ^ ".0"
      in
      Buffer.add_string buf (s ^ "f")
  | EConst (CFloat64 f) -> Buffer.add_string buf (Printf.sprintf "%.17g" f)
  | EConst (CBool true) -> Buffer.add_string buf "1"
  | EConst (CBool false) -> Buffer.add_string buf "0"
  | EConst CUnit -> Buffer.add_string buf "(void)0"
  | EVar v -> Buffer.add_string buf v.var_name
  | EBinop (((Lshr32 | Lshr64) as op), e1, e2) ->
      let signed, unsigned =
        match op with
        | Lshr64 -> ("long long", "unsigned long long")
        | _ -> ("int", "unsigned int")
      in
      Sarek_ir_codegen.gen_c_logical_shift
        ~signed
        ~unsigned
        ~gen_expr:(gen_expr st)
        buf
        e1
        e2
  | EBinop (op, _, _) as e ->
      (* Signed int +, -, * and lsl wrap as in OCaml (Sarek_ir_c_arith). *)
      C_arith.emit_binop_arm
        st.arith
        C_arith.cuda
        ~gen_expr:(gen_expr st)
        ~operator_text:(gen_binop op)
        buf
        e
  | EUnop (op, _) as e ->
      C_arith.emit_unop_arm
        st.arith
        C_arith.cuda
        ~gen_expr:(gen_expr st)
        ~operator_text:(gen_unop op)
        buf
        e
  | EArrayRead (arr, idx) ->
      Buffer.add_string buf arr ;
      Buffer.add_char buf '[' ;
      gen_index st buf idx ;
      Buffer.add_char buf ']'
  | EArrayReadExpr (base, idx) ->
      Buffer.add_char buf '(' ;
      gen_expr st buf base ;
      Buffer.add_string buf ")[" ;
      gen_index st buf idx ;
      Buffer.add_char buf ']'
  | ERecordField (e, field) ->
      gen_expr st buf e ;
      Buffer.add_char buf '.' ;
      Buffer.add_string buf field
  | EIntrinsic (path, name, args) ->
      Dispatch.gen_intrinsic (cuda_backend st) buf path name args
  | ECast (TFloat16, e) -> (
      (* f16 is a storage type: narrow through the documented intrinsic rather
         than a C cast, so the round-to-nearest-even mode is explicit and
         identical on CUDA and HIP. The widening direction (__half -> float,
         int, ...) needs no intrinsic: __half carries an implicit conversion
         operator to float in both toolchains, so a plain C cast is correct and
         is left to the generic arm below.

         The argument goes through [sarek_f32_barrier] because the narrowing is
         exactly where the AMDGPU backend fuses away the f32 intermediate the
         DSL promises. See [sarek_f32_barrier_decl] for the measured ISA and why
         neither -ffp-contract=off nor `#pragma clang fp contract` reaches it.
         It is left out where one rounding provably equals two, or where the
         program accepted single rounding (narrowing_form). *)
      match narrowing_form st e with
      | Barrier ->
          Buffer.add_string buf "__float2half(sarek_f32_barrier(" ;
          gen_expr st buf e ;
          Buffer.add_string buf "))"
      | Plain ->
          Buffer.add_string buf "__float2half(" ;
          gen_expr st buf e ;
          Buffer.add_char buf ')'
      | Signed_product (a, b) ->
          Buffer.add_string buf "sarek_narrow_exact_product(" ;
          gen_expr st buf a ;
          Buffer.add_string buf ", " ;
          gen_expr st buf b ;
          Buffer.add_char buf ')')
  | ECast (TInt8, e) ->
      (* Sarek_ir_int8.c_signed_narrowing: the conversion of an out-of-range
         int to a signed 8-bit type is implementation-defined in this dialect,
         so the low byte is sign-extended with int arithmetic instead. *)
      let operand = Buffer.create 32 in
      gen_expr st operand e ;
      Buffer.add_string
        buf
        (Sarek_ir_int8.c_signed_narrowing (Buffer.contents operand))
  | ECast (ty, e) -> (
      match Sarek_ir_float_int.of_typed_cast st.float_int st.arith ty e with
      | Some c ->
          (* A float -> integer conversion saturates (Sarek_ir_float_int). *)
          Sarek_ir_float_int.emit_cast
            ~callee:(Sarek_ir_float_int.use st.float_int)
            ~gen_expr:(gen_expr st)
            buf
            c
            e
      | None ->
          Buffer.add_char buf '(' ;
          Buffer.add_string buf (cuda_type_of_elttype ty) ;
          Buffer.add_char buf ')' ;
          gen_expr st buf e)
  | ETuple _ ->
      (* backlog-194. This arm used to print a bare brace list, which is
         not an expression in CUDA: measured, clang -x cl rejected the
         emitted `{a, b} == {a, b}` with "expected ';' after
         expression". The frontend no longer produces [ETuple] at all, so
         reaching here means the IR was built directly. Refusing is what
         the PTX emitter already did; relying on the vendor compiler to
         catch our own malformed output is the failure mode this
         project has been removing. *)
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "ETuple"
           "a tuple value reached the emitter. A tuple has no device type of \
            its own: the frontend lowers a scalar-component tuple to its \
            synthesized _tup_* record and refuses every other tuple, so this \
            node can only come from directly-constructed IR. Emitting it as a \
            brace list produced source no device compiler accepts \
            (backlog-194). Use a registered record type.")
  | EApp (fn, args) ->
      gen_expr st buf fn ;
      Buffer.add_char buf '(' ;
      List.iteri
        (fun i e ->
          if i > 0 then Buffer.add_string buf ", " ;
          gen_expr st buf e)
        args ;
      Buffer.add_char buf ')'
  | ERecord (name, fields) ->
      (* CUDA doesn't support designated initializers in compound literals.
         Use constructor-style initialization with positional values. *)
      Buffer.add_string buf ("(" ^ mangle_name name ^ "){") ;
      List.iteri
        (fun i (_f, e) ->
          if i > 0 then Buffer.add_string buf ", " ;
          gen_expr st buf e)
        fields ;
      Buffer.add_string buf "}"
  | EVariant (_, constr, []) -> Buffer.add_string buf constr
  | EVariant (type_name, constr, args) ->
      Buffer.add_string buf ("make_" ^ type_name ^ "_" ^ constr ^ "(") ;
      List.iteri
        (fun i e ->
          if i > 0 then Buffer.add_string buf ", " ;
          gen_expr st buf e)
        args ;
      Buffer.add_char buf ')'
  | EArrayLen arr -> Buffer.add_string buf ("sarek_" ^ arr ^ "_length")
  | EArrayCreate _ ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "EArrayCreate"
           "should be handled in gen_stmt SLet")
  | EIf (cond, then_, else_) ->
      (* Ternary operator for value-returning if *)
      Buffer.add_char buf '(' ;
      gen_expr st buf cond ;
      Buffer.add_string buf " ? " ;
      gen_expr st buf then_ ;
      Buffer.add_string buf " : " ;
      gen_expr st buf else_ ;
      Buffer.add_char buf ')'
  | EMatch (scrut, cases) when Sarek_ir_codegen.ematch_binds_payload cases ->
      (* #75: a match EXPRESSION lowers to a nested ternary, which has nowhere to
         declare a payload binder — bind it by substituting the same payload
         read the [SMatch] arm declares (the C-family tagged union), then emit the
         (now binder-free) match. One shared, capture-avoiding pass for every
         backend; see {!Sarek_ir_codegen.subst_ematch_payloads}. *)
      gen_expr
        st
        buf
        (EMatch
           ( scrut,
             Sarek_ir_codegen.subst_ematch_payloads
               ~layout:Sarek_ir_codegen.c_family_payload_layout
               ~raise_:(fun msg ->
                 Codegen_error.raise_error
                   (Codegen_error.unsupported_construct
                      "match-expression payload binding"
                      msg))
               scrut
               cases ))
  | EMatch (_, []) ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct "EMatch" "empty match expression")
  | EMatch (_, [(_, body)]) ->
      (* Single case - just emit the body *)
      gen_expr st buf body
  | EMatch (e, cases) ->
      (* Multi-case match as nested ternary - check tag field *)
      let rec gen_cases = function
        | [] ->
            Codegen_error.raise_error
              (Codegen_error.unsupported_construct
                 "EMatch"
                 "empty match cases after filtering")
        | [(_, body)] -> gen_expr st buf body
        | (pat, body) :: rest ->
            Buffer.add_char buf '(' ;
            (match pat with
            | PConstr (name, _) ->
                Buffer.add_char buf '(' ;
                gen_expr st buf e ;
                Buffer.add_string buf (".tag == " ^ name ^ ")")
            | PWild -> Buffer.add_string buf "1") ;
            Buffer.add_string buf " ? " ;
            gen_expr st buf body ;
            Buffer.add_string buf " : " ;
            gen_cases rest ;
            Buffer.add_char buf ')'
      in
      gen_cases cases

(* Index arithmetic (array subscripts, matrix offsets, [for] bounds) keeps C's
   signed [+], [-], [*] and [<<] at its root (Sarek_ir_c_arith.emit_index). *)
and gen_index st buf idx =
  C_arith.emit_index st.arith ~gen_expr:(gen_expr st) buf idx

and gen_binop = function
  | Add -> " + "
  | Sub -> " - "
  | Mul -> " * "
  | Div -> " / "
  | Mod -> " % "
  | Eq -> " == "
  | Ne -> " != "
  | Lt -> " < "
  | Le -> " <= "
  | Gt -> " > "
  | Ge -> " >= "
  | And -> " && "
  | Or -> " || "
  | Shl -> " << "
  | Shr -> " >> "
  | Lshr32 | Lshr64 ->
      (* Unreachable: gen_expr emits these in its own EBinop arm, which needs
         a cast around the left operand that an infix string cannot carry. *)
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "logical shift"
           "internal: Lshr32/Lshr64 reached the infix operator table")
  | BitAnd -> " & "
  | BitOr -> " | "
  | BitXor -> " ^ "

and gen_unop = function Neg -> "-" | Not -> "!" | BitNot -> "~"

and cuda_backend st =
  {
    Dispatch.framework = (fun () -> "CUDA");
    gen_expr = gen_expr st;
    thread_intrinsic = cuda_thread_intrinsic;
    pre_hook =
      (fun buf ~full_name:_ path name args ->
        Sarek_ir_float_int.emit_intrinsic
          st.float_int
          ~callee:(Sarek_ir_float_int.use st.float_int)
          ~gen_expr:(gen_expr st)
          ~invalid_arg_count:bad_arity
          buf
          path
          name
          args);
    post_hook =
      (fun buf path name args ->
        (* Same framework tag the pure-registry lookup uses: without it this
           fallback emitted the CUDA spelling on every backend. *)
        Dispatch.emit_registry_template
          ~gen_expr:(gen_expr st)
          ~framework:"CUDA"
          ~invalid_arg_count:bad_arity
          buf
          path
          name
          args);
    warp_dialect = Sarek_ir_warp_text.Cuda;
    invalid_arg_count = bad_arity;
    on_unknown =
      (fun full ->
        Codegen_error.raise_error (Codegen_error.unknown_intrinsic full));
    arm =
      (fun name ->
        match name with
        | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh"
        | "tanh" | "exp" | "exp2" | "log" | "log2" | "log10" | "sqrt" | "rsqrt"
        | "cbrt" | "floor" | "ceil" | "round" | "trunc" | "fabs" | "atan2"
        | "pow" | "fma" | "min" | "max" ->
            Some
              (fun buf args ->
                Dispatch.emit_call ~gen_expr:(gen_expr st) buf name args)
        | "block_barrier" ->
            Some (fun buf _ -> Buffer.add_string buf "__syncthreads()")
        | "atomic_add" | "atomic_add_int32" | "atomic_add_global_int32" ->
            Some
              (fun buf args ->
                Dispatch.emit_atomic
                  ~gen_expr:(gen_expr st)
                  ~invalid_arg_count:bad_arity
                  buf
                  ~callee:"atomicAdd"
                  ~prefix:"&"
                  ~suffix:")"
                  ~opname:"atomic_add"
                  ~expected:3
                  ~allow_array:true
                  args)
        | "atomic_sub" ->
            Some
              (fun buf args ->
                Dispatch.emit_atomic
                  ~gen_expr:(gen_expr st)
                  ~invalid_arg_count:bad_arity
                  buf
                  ~callee:"atomicSub"
                  ~prefix:"&"
                  ~suffix:")"
                  ~opname:"atomic_sub"
                  ~expected:2
                  ~allow_array:false
                  args)
        | "atomic_min" ->
            Some
              (fun buf args ->
                Dispatch.emit_atomic
                  ~gen_expr:(gen_expr st)
                  ~invalid_arg_count:bad_arity
                  buf
                  ~callee:"atomicMin"
                  ~prefix:"&"
                  ~suffix:")"
                  ~opname:"atomic_min"
                  ~expected:2
                  ~allow_array:false
                  args)
        | "atomic_max" ->
            Some
              (fun buf args ->
                Dispatch.emit_atomic
                  ~gen_expr:(gen_expr st)
                  ~invalid_arg_count:bad_arity
                  buf
                  ~callee:"atomicMax"
                  ~prefix:"&"
                  ~suffix:")"
                  ~opname:"atomic_max"
                  ~expected:2
                  ~allow_array:false
                  args)
        | _ -> None);
  }

(** {1 L-value Generation} *)

let gen_lvalue st buf lv =
  Sarek_ir_codegen.gen_lvalue
    ~gen_expr:(gen_expr st)
    ~gen_index:(gen_index st)
    buf
    lv

(** {1 Statement Generation} *)

let rec gen_stmt st buf indent = function
  | SEmpty -> ()
  | SSeq stmts -> List.iter (gen_stmt st buf indent) stmts
  | SAssign (lv, e) -> (
      (* Special case: CUDA doesn't support compound literals in assignments.
         For record assignments, generate field-by-field initialization. *)
      match e with
      | ERecord (_, fields) -> gen_record_assign st buf indent lv fields
      | _ ->
          Buffer.add_string buf indent ;
          gen_lvalue st buf lv ;
          Buffer.add_string buf " = " ;
          gen_expr st buf e ;
          Buffer.add_string buf ";\n")
  | SIf (cond, then_, else_opt) -> (
      Buffer.add_string buf indent ;
      Buffer.add_string buf "if (" ;
      gen_expr st buf cond ;
      Buffer.add_string buf ") {\n" ;
      gen_stmt st buf (indent ^ "  ") then_ ;
      Buffer.add_string buf indent ;
      Buffer.add_string buf "}" ;
      match else_opt with
      | None -> Buffer.add_char buf '\n'
      | Some else_ ->
          Buffer.add_string buf " else {\n" ;
          gen_stmt st buf (indent ^ "  ") else_ ;
          Buffer.add_string buf indent ;
          Buffer.add_string buf "}\n")
  | SWhile (cond, body) ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf "while (" ;
      gen_expr st buf cond ;
      Buffer.add_string buf ") {\n" ;
      gen_stmt st buf (indent ^ "  ") body ;
      Buffer.add_string buf indent ;
      Buffer.add_string buf "}\n"
  | SFor (v, start, stop, dir, body) ->
      (* OCaml 'for i = a to b' is inclusive, so use <= not < *)
      let op, incr =
        match dir with Upto -> ("<=", "++") | Downto -> (">=", "--")
      in
      Buffer.add_string buf indent ;
      Buffer.add_string buf "for (" ;
      Buffer.add_string buf (cuda_type_of_elttype v.var_type) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf v.var_name ;
      Buffer.add_string buf " = " ;
      gen_index st buf start ;
      Buffer.add_string buf "; " ;
      Buffer.add_string buf v.var_name ;
      Buffer.add_string buf (" " ^ op ^ " ") ;
      gen_index st buf stop ;
      Buffer.add_string buf "; " ;
      Buffer.add_string buf v.var_name ;
      Buffer.add_string buf incr ;
      Buffer.add_string buf ") {\n" ;
      gen_stmt st buf (indent ^ "  ") body ;
      Buffer.add_string buf indent ;
      Buffer.add_string buf "}\n"
  | SMatch (e, cases) ->
      (* Generate scrutinee into a temp buffer to get its string representation *)
      let scrutinee_buf = Buffer.create 64 in
      gen_expr st scrutinee_buf e ;
      let scrutinee = Buffer.contents scrutinee_buf in
      Buffer.add_string buf indent ;
      Buffer.add_string buf "switch (" ;
      Buffer.add_string buf scrutinee ;
      Buffer.add_string buf ".tag) {\n" ;
      List.iter
        (fun (pattern, body) ->
          gen_match_case st buf indent scrutinee pattern body)
        cases ;
      Buffer.add_string buf indent ;
      Buffer.add_string buf "}\n"
  | SReturn e ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf "return " ;
      gen_expr st buf e ;
      Buffer.add_string buf ";\n"
  | SBarrier ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf "__syncthreads();\n"
  | SWarpBarrier ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf "__syncwarp();\n"
  | SMemFence ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf "__threadfence();\n"
  | SNative _ ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "[%native]"
           Sarek_ir_codegen.native_block_refusal)
  | SExpr e ->
      Buffer.add_string buf indent ;
      gen_expr st buf e ;
      Buffer.add_string buf ";\n"
  | SLet (_, EArrayCreate (_, _, Global), _) ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "EArrayCreate(Global)"
           Sarek_ir_codegen.global_array_refusal)
  | SLet (v, EArrayCreate (elem_ty, size, mem), body) ->
      (* Array declaration: type arr[size]; *)
      Buffer.add_string buf indent ;
      gen_array_decl st buf v elem_ty size mem ;
      gen_stmt st buf indent body
  | SLet (v, e, body) ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf (cuda_type_of_elttype v.var_type) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf v.var_name ;
      Buffer.add_string buf " = " ;
      C_arith.emit_let_init st.arith ~gen_expr:(gen_expr st) buf v e ;
      Buffer.add_string buf ";\n" ;
      gen_stmt st buf indent body
  | SLetMut (v, e, body) ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf (cuda_type_of_elttype v.var_type) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf v.var_name ;
      Buffer.add_string buf " = " ;
      gen_expr st buf e ;
      Buffer.add_string buf ";\n" ;
      gen_stmt st buf indent body
  | SPragma ([hint], body)
    when hint = Sarek_ir_coopmat_align.aligned_hint
         || hint = Sarek_ir_coopmat_align.checked_hint ->
      (* read by [proven_ops]; not a C pragma *)
      gen_stmt st buf indent body
  | SPragma (hints, body) ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf "#pragma " ;
      Buffer.add_string buf (String.concat " " hints) ;
      Buffer.add_char buf '\n' ;
      gen_stmt st buf indent body
  | SBlock body ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf "{\n" ;
      gen_stmt st buf (indent ^ "  ") body ;
      Buffer.add_string buf indent ;
      Buffer.add_string buf "}\n"
  | SCoopmat op ->
      (* index, stride and scale positions are element offsets: subscripts *)
      let expr_str e =
        let b = Buffer.create 32 in
        gen_index st b e ;
        Buffer.contents b
      in
      Buffer.add_string
        buf
        (Sarek_ir_cuda_coopmat.gen_op ~indent ~ctx:st.coopmat ~expr_str op)

(** Helper: Generate record field assignment *)
and gen_record_assign st buf indent lv fields =
  List.iter
    (fun (fname, fexpr) ->
      Buffer.add_string buf indent ;
      gen_lvalue st buf lv ;
      Buffer.add_char buf '.' ;
      Buffer.add_string buf fname ;
      Buffer.add_string buf " = " ;
      gen_expr st buf fexpr ;
      Buffer.add_string buf ";\n")
    fields

(** Helper: Generate switch case for pattern match *)
and gen_match_case st buf indent scrutinee pattern body =
  Buffer.add_string buf indent ;
  (match pattern with
  | PConstr (cname, bindings) -> (
      (* Lookup constructor types from the kernel's variants *)
      let find_constr_types cname =
        List.find_map
          (fun (_vname, constrs) ->
            List.find_map
              (fun (cn, args) -> if cn = cname then Some args else None)
              constrs)
          st.variants
      in
      Buffer.add_string buf ("  case " ^ cname ^ ": {\n") ;
      (* Generate bindings: extract payload from scrutinee *)
      match (bindings, find_constr_types cname) with
      | [var_name], Some [ty] ->
          (* Single payload: access data.Constructor_v *)
          Buffer.add_string buf (indent ^ "    ") ;
          Buffer.add_string buf (cuda_type_of_elttype ty) ;
          Buffer.add_string buf " " ;
          Buffer.add_string buf var_name ;
          Buffer.add_string buf " = " ;
          Buffer.add_string buf scrutinee ;
          Buffer.add_string
            buf
            (Sarek_ir_codegen.payload_suffix
               Sarek_ir_codegen.c_family_payload_layout
               ~cname
               ~arity:1
               0) ;
          Buffer.add_string buf ";\n"
      | vars, Some types when List.length vars = List.length types ->
          (* Multiple payloads: access data.Constructor_v._0, ._1, etc. *)
          List.iteri
            (fun i (var_name, ty) ->
              Buffer.add_string buf (indent ^ "    ") ;
              Buffer.add_string buf (cuda_type_of_elttype ty) ;
              Buffer.add_string buf " " ;
              Buffer.add_string buf var_name ;
              Buffer.add_string buf " = " ;
              Buffer.add_string buf scrutinee ;
              Buffer.add_string
                buf
                (Sarek_ir_codegen.payload_suffix
                   Sarek_ir_codegen.c_family_payload_layout
                   ~cname
                   ~arity:(List.length vars)
                   i) ;
              Buffer.add_string buf ";\n")
            (List.combine vars types)
      | [], _ | _, None | _, Some [] -> () (* No bindings needed *)
      | _ ->
          Codegen_error.raise_error
            (Codegen_error.type_error
               "pattern match"
               "matching bindings and constructor"
               "mismatched bindings/args"))
  | PWild -> Buffer.add_string buf "  default: {\n") ;
  gen_stmt st buf (indent ^ "    ") body ;
  Buffer.add_string buf (indent ^ "    break;\n") ;
  Buffer.add_string buf (indent ^ "  }\n")

(** Helper: Generate array declaration for SLet with EArrayCreate *)
and gen_array_decl st buf v elem_ty size mem =
  (match mem with Shared -> Buffer.add_string buf "__shared__ " | _ -> ()) ;
  Buffer.add_string buf (cuda_type_of_elttype elem_ty) ;
  Buffer.add_string buf " " ;
  Buffer.add_string buf v.var_name ;
  Buffer.add_char buf '[' ;
  gen_expr st buf size ;
  Buffer.add_string buf "];\n"

(** {1 Declaration Generation} *)

(* CUDA's array parameter uses [cuda_param_type] (which already carries the
   [__restrict__] spelling and pointer syntax) and, unlike OpenCL/Metal, emits
   no address-space qualifier, so it supplies its own [gen_array_param] rather
   than the shared {!Sarek_ir_codegen.gen_global_array_param}. *)
let gen_param buf decl =
  Sarek_ir_codegen.gen_param
    ~param_type:cuda_param_type
    ~gen_array_param:(fun buf (v : var) _arr ->
      Buffer.add_string buf (cuda_param_type v.var_type) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf v.var_name)
    ~invalid:(fun () ->
      Codegen_error.raise_error
        (Codegen_error.invalid_memory_space "gen_param" "DLocal or DShared"))
    buf
    decl

let gen_local st buf indent = function
  | DLocal (v, None) ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf (cuda_type_of_elttype v.var_type) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf v.var_name ;
      Buffer.add_string buf ";\n"
  | DLocal (v, Some e) ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf (cuda_type_of_elttype v.var_type) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf v.var_name ;
      Buffer.add_string buf " = " ;
      gen_expr st buf e ;
      Buffer.add_string buf ";\n"
  | DShared (name, elt, None) ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf "__shared__ " ;
      Buffer.add_string buf (cuda_type_of_elttype elt) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf name ;
      Buffer.add_string buf "[];\n"
  | DShared (name, elt, Some size) ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf "__shared__ " ;
      Buffer.add_string buf (cuda_type_of_elttype elt) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf name ;
      Buffer.add_char buf '[' ;
      gen_expr st buf size ;
      Buffer.add_string buf "];\n"
  | DParam _ ->
      Codegen_error.raise_error
        (Codegen_error.invalid_memory_space "gen_local" "DParam")

(** {1 Helper Function Generation} *)

(** Generate a device helper function *)
let gen_helper_func st buf (hf : helper_func) =
  let st = {st with arith = C_arith.for_helper st.arith hf} in
  (* __device__ ret_type name(params) { body } *)
  Buffer.add_string buf "__device__ " ;
  Buffer.add_string buf (cuda_type_of_elttype hf.hf_ret_type) ;
  Buffer.add_char buf ' ' ;
  Buffer.add_string buf hf.hf_name ;
  Buffer.add_char buf '(' ;
  (* Parameters *)
  List.iteri
    (fun i (v : var) ->
      if i > 0 then Buffer.add_string buf ", " ;
      Buffer.add_string buf (cuda_type_of_elttype v.var_type) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf v.var_name)
    hf.hf_params ;
  Buffer.add_string buf ") {\n" ;
  (* Body *)
  gen_stmt
    (helper_state st hf)
    buf
    "  "
    (Sarek_ir_codegen.fold_local_array_lengths hf.hf_body) ;
  Buffer.add_string buf "}\n\n"

(** {1 Kernel Generation} *)

(** Generate the CUDA kernel header *)
let cuda_header = {|
extern "C" {
|}

(** f16 feature declaration, emitted only for kernels that actually use f16 —
    the same conditional-emission discipline the OpenCL/GLSL backends apply to
    fp64 via {!Sarek_ir_analysis.kernel_uses_float64}. Kernels without f16 are
    byte-identical to before.

    The guard is NOT decoration. This generator is shared verbatim by the HIP
    backend ([sarek-hip/Hip_shared.ml]), and the two toolchains disagree:

    - CUDA needs [#include <cuda_fp16.h>] for [__half] and [__float2half].
      Emitting the include is NECESSARY but not by itself SUFFICIENT under
      nvrtc: nvrtc is a library, not a driver, so it has no default include path
      and [__half] is not one of its builtins. Without an explicit
      [--include-path] the very include below fails with
      [NVRTC_ERROR_COMPILATION] / "could not open source file \"cuda_fp16.h\"
      (no directories in search list)". Supplying that path is
      [Cuda_nvrtc.cuda_include_paths]' job; nvcc, by contrast, adds the toolkit
      include directory itself.
    - HIP compiles through hiprtc, which pre-provides [__half], [half] and
      [__float2half] with no include at all, and which cannot resolve ANY f16
      header — neither [cuda_fp16.h] nor [hip/hip_fp16.h] exists on its search
      path. Emitting an unconditional include therefore breaks every HIP f16
      kernel. Verified empirically against hiprtc on gfx1100: bare [__half] +
      [__float2half] compile; both include forms fail with "file not found";
      this negative guard compiles.

    [__HIP__] / [__HIP_PLATFORM_AMD__] are both defined under hiprtc (also
    verified), so the include is skipped there and taken on CUDA. *)
let cuda_fp16_include =
  {|#if !defined(__HIP__) && !defined(__HIP_PLATFORM_AMD__)
#include <cuda_fp16.h>
#endif
|}

(** An optimisation barrier that forces an f32 value to be MATERIALISED as a
    correctly-rounded binary32 register before it is consumed.

    WHY THIS EXISTS. Sarek's f16 surface promises that arithmetic happens in f32
    and that narrowing to binary16 is a separate, explicit,
    round-to-nearest-even step — that is what makes the device agree with the
    interpreter bit-for-bit. The AMDGPU backend breaks that promise: it fuses a
    narrowing into the operation that feeds it. Measured on gfx1100 for
    [__float2half((float)__float2half((float)inp[tid] * 1.1f) + 1000.0f)]:

    v_fma_mixlo_f16 v0, v0, s2, 0 <- f32 multiply AND the narrowing, fused
    v_add_f16_e32 v0.l, 0x63d0, v0.l <- the f32 ADD demoted to binary16

    Both fusions skip a mandated rounding. The first is what made x = 5.68359375
    return 1006.5 on HIP where the interpreter, the native path and the host
    reference all return 1006.0: the fused form rounds the EXACT product once to
    binary16 instead of rounding to f32 first, and the exact product sits just
    above a binary16 tie that the correctly-rounded f32 value sits exactly on.

    Both halves are individually CORRECT — verified in isolation: the device's
    f32 product is bit-identical to the host's (0x40c81000), and the device's
    f32->f16 narrowing is round-to-nearest-even on exact ties in both directions
    and on negatives. The defect is purely the FUSION.

    WHY A BARRIER AND NOT A FLAG. Verified at ISA level, the emitted code is
    byte-identical under [-ffp-contract=off], [=on] and [=fast], and under
    [#pragma clang fp contract(off)]: this is an AMDGPU ISel combine that the
    standard FP-contraction controls do not reach. [-ffp-contract=off] is still
    set on the hiprtc path (see [Hip_rtc.base_options]) because it DOES fix
    ordinary f32 [a*b+c] contraction, but it is necessary-not-sufficient and
    does nothing for this pattern.

    COST. The [asm volatile] constraint pins the value in a register and
    clobbers nothing, so it costs no memory traffic — ScratchSize stays 0. A
    [volatile] local also works but spills to scratch, which is why it is not
    used. The price is the un-fused instruction count: 6 VALU ops instead of 2
    per f16 round-trip. Paid only inside kernels that actually narrow to f16 —
    the declaration is emitted only under [kernel_uses_float16] — and only at
    the narrowings {!Sarek_ir_f16_narrowing.form} cannot prove need none
    (specs/f16-narrowing-barrier.md).

    NVIDIA BRANCH: DELIBERATELY EMPTY, and that is a statement about NVIDIA, not
    an oversight. The non-HIP branch previously carried a PTX-flavoured
    [asm volatile("" : "+f"(x))]. AT A NARROWING it bought nothing, and it was
    removed because a call site reading [sarek_f32_barrier(...)] on the CUDA
    path advertised a protection that did not exist — the gap between assumed
    and actual FP semantics is exactly what produced this bug class.

    Measured for this file's current output on CUDA 13.3 (nvcc/ptxas/nvdisasm
    V13.3.73, host-side, no NVIDIA device) for sm_75, sm_80, sm_86, sm_89,
    sm_90, sm_100, sm_120 and sm_121: [cmp] on the cubin says byte-identical on
    all eight, and the arithmetic stream stays
    [HADD2.F32 / FMUL / F2FP.F16.F32 / HADD2.F32 / FADD / F2FP.F16.F32] — the
    f32 multiply and the f32 add both intact and the narrowings separate — with
    the asm and without it.

    WHY, precisely. The first version of this note got it wrong twice, and both
    corrections matter to anyone reusing this function:

    - NVVM does NOT erase the block. The barriered PTX keeps the
      [// begin/end inline asm] marker pair and allocates more virtual registers
      ([%f<9>] against [%f<5>]). What it contributes is ZERO PTX INSTRUCTIONS,
      so ptxas receives an identical instruction stream either way — which makes
      the identical cubins structural, not a 13.3 accident.
    - The barrier is NOT inert in general. On
      [out[i] = sarek_f32_barrier(a[i]*b[i]) + c[i]] it IS a real NVVM-level
      contraction barrier: [mul.f32]+[add.f32] with it, [fma.rn.f32] without.
      Measured at sm_90. But ptxas -O1 and above RE-CONTRACT that back to [FFMA]
      under the default [-fmad=true] ([-O0] and [--fmad=false] do not), so the
      cubins are byte-identical there too.

    CONSEQUENCE, and it is a trap: do NOT reach for [sarek_f32_barrier] to fix
    the caller-side df64 contraction hazard on NVIDIA. It protects the PTX and
    ptxas undoes it. [Sarek_df64]'s [mul_rn] works because an fma cannot be
    fused a second time — a property of the instruction, not of a barrier.

    At the f16 narrowing there is nothing for either level to fuse in the first
    place: NVIDIA has no fused multiply-and-convert-to-f16 instruction, which is
    why the emitted code is unchanged there under every flag tried.

    WHAT ACTUALLY HOLDS THE GUARANTEE ON NVIDIA: [ptxas] declines to absorb
    [cvt.rn.f16.f32] into the operation feeding it — hand-written PTX with no
    inline asm at all gives the same unfused SASS. That is a property of the
    assembler, not of anything Sarek emits, so it is machine-checked rather than
    assumed: [sarek-cuda/test/test_cuda_f16_sass.ml] walks generated CUDA ->
    nvrtc -> PTX -> ptxas -> cubin -> nvdisasm -> SASS on every architecture the
    local ptxas knows and fails if the discipline breaks. See
    [docs/fp-contraction-policy.md] and
    [docs/optimization/cuda-f16-fusion-sass-audit.md]. NO f16 kernel has been
    EXECUTED on NVIDIA hardware; the claim is a machine-code claim.

    WHY THE GUARD NAMES THE PLATFORM AND NOT THE LANGUAGE (backlog #146). The
    guard is [defined(__HIP_PLATFORM_AMD__)] alone. It used to be
    [defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)], and the second form
    reads as though it admits HIP compiled for an NVIDIA target, where ["+v"] is
    not a valid constraint. Measured on this host, ROCm 7.2.53211:

    - hiprtc predefines BOTH [__HIP__] and [__HIP_PLATFORM_AMD__], and neither
      [__HIP_PLATFORM_NVIDIA__] nor the legacy [__HIP_PLATFORM_HCC__]. All three
      candidate guards select the AMD arm and compile the ["+v"] asm — checked
      with [#error] in the other arm, so "it compiled" proves which arm was
      taken. Evidence: EXECUTED (hiprtc).
    - [hip/hip_common.h] auto-enables [__HIP_PLATFORM_AMD__] whenever
      [__clang__ && __HIP__], and auto-enables [__HIP_PLATFORM_NVIDIA__] only
      for [__NVCC__] or clang-CUDA WITHOUT [__HIP__]. [hip/linker_types.h] then
      hard-[#error]s unless exactly one platform macro is set. So under HIP's
      own headers [__HIP__] IMPLIES the AMD platform: the removed disjunct was
      redundant, not load-bearing, and the NVIDIA-target-with-[__HIP__]
      configuration those headers describe cannot arise. Evidence:
      BY-CONSTRUCTION (the shipped headers).
    - Both ROCm clang 22.0.0git and upstream clang 22.1.6 refuse
      [-x hip --offload-arch=sm_61] outright ("unsupported HIP gpu
      architecture"), so that configuration is not reachable with either
      compiler on this host either. Evidence: EXECUTED.
    - ["+v"] IS invalid on NVPTX, independently of HIP: clang rejects
      [asm volatile("" : "+v"(x))] for [--target=nvptx64-nvidia-cuda] with
      "invalid output constraint '+v' in asm", and accepts ["+f"]. Evidence:
      EXECUTED. This is the part that was previously inferred from the
      constraint vocabulary alone.

    So this is a CLARITY change, not a bug fix: no reachable configuration was
    mis-served by the old guard. It is made because the asm is AMD-ISA-specific
    and the guard should say so — [__HIP__] is a LANGUAGE predicate that
    constrains no target — and because the redundant disjunct has now twice led
    a reader to conclude the barrier ships to NVPTX. STILL UNVERIFIED: ROCm
    older than the 4.x rename, where [__HIP_PLATFORM_HCC__] was the platform
    macro; no such toolchain exists here. If one is ever in play the AMD arm
    would be skipped and the f16 discipline would fail silently, which is the
    one direction this file cares about — [test_f16_barrier_is_amd_scoped] pins
    the guard so the change cannot happen unnoticed. *)
let sarek_f32_barrier_decl =
  {|#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float sarek_f32_barrier(float x) {
  asm volatile("" : "+v"(x));
  return x;
}
#else
/* NVIDIA: intentionally an identity. A PTX opacity barrier here contributes
   zero PTX instructions at a narrowing, so ptxas sees the same instruction
   stream and the cubins are byte-identical (measured on CUDA 13.3, sm_75..
   sm_121). What keeps the f32 multiply out of the narrowing on NVIDIA is ptxas
   itself, checked by test_cuda_f16_sass.ml — not this function. NOTE the same
   barrier IS load-bearing at PTX level for mul->add, but ptxas re-contracts
   that under the default -fmad=true; do not reuse it as a general contraction
   barrier here. See docs/fp-contraction-policy.md. */
__device__ __forceinline__ float sarek_f32_barrier(float x) {
  return x;
}
#endif
|}

(** The narrowing of an exact f32 product [a * b]
    ({!Sarek_ir_f16_narrowing.Signed_product}). The bare narrowing lets the
    AMDGPU backend fuse the product ([v_fma_mixlo_f16]), computed as
    [a * b + (+0)]: exact here, so equal to the two-step result except that a
    [-0] product comes out [+0]. The sign of the exact product is
    [sign a xor sign b] in every case (a nonzero value rounds with its sign), so
    or-ing it into the result restores the interpreter's bits. A NaN result may
    get its sign bit set; NaN bits are not part of the f16 discipline. *)
let sarek_narrow_exact_product_decl =
  {|__device__ __forceinline__ __half sarek_narrow_exact_product(float a, float b) {
  __half h = __float2half(a * b);
  unsigned short s =
      (unsigned short)(((__float_as_uint(a) ^ __float_as_uint(b)) >> 16) & 0x8000u);
  return __ushort_as_half((unsigned short)(__half_as_ushort(h) | s));
}
|}

(** A kernel generated under {!Sarek_f16_policy.accept_single_rounding} says so
    in its source. *)
let single_rounding_comment (k : kernel) =
  if single_rounding k then
    "/* Sarek: Sarek_f16_policy.accept_single_rounding covers this kernel: its \
     f32->f16 narrowings carry no barrier and may round once where the \
     interpreter rounds twice (specs/f16-narrowing-barrier.md). */\n"
  else ""

(** Prefix for a kernel's generated source: the f16 include (only when the
    kernel uses f16) followed by the standard header. *)
let cuda_header_for (k : kernel) =
  let coopmat =
    if Sarek_ir_analysis.kernel_has_coopmat_op k then
      Sarek_ir_cuda_coopmat.relaxed_comment k ^ Sarek_ir_cuda_coopmat.preamble k
    else ""
  in
  if Sarek_ir_analysis.kernel_uses_float16 k then
    cuda_fp16_include ^ sarek_f32_barrier_decl ^ sarek_narrow_exact_product_decl
    ^ single_rounding_comment k ^ coopmat ^ cuda_header
  else coopmat ^ cuda_header

(** Generate CUDA source with custom type definitions.

    Registry lookups are made under the constant tag ["CUDA"]. An earlier draft
    of backlog-185/200 threaded a [?framework] argument here so a caller could
    override it; it was dropped, because every caller passed this backend its
    own name — exactly the value the constant already is — and the one consumer
    that would have distinguished them, [SNative], now refuses outright. *)
let generate_with_types ?block
    ~(types : (string * (string * elttype) list) list) (k : kernel) : string =
  reject_loop_counter_assignments k ;
  Sarek_ir_codegen.reject_int8_misuse
    ~raise_:(fun reason ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct "int8" reason))
    ~backend:"CUDA"
    k ;
  (* A cooperative-matrix kernel must run whole 32-wide waves/warps. Checked
     here, where the launch block is known (Execute passes it), so a bad block
     is refused before any compile. *)
  Option.iter (Sarek_ir_cuda_coopmat.check_block k) block ;
  (* Names the target cannot take as written (a shadowing [let], a reserved
     word); see Sarek_ir_names. Before every other pass, so they see final
     names. *)
  let k =
    Sarek_ir_names.legalize
      ~reserved:Sarek_reserved_words.cuda
      ~rename_params:true
      k
  in
  (* Signed 8-bit narrowing without an implementation-defined conversion
     (Sarek_ir_int8.define_signed_narrowing); no-op for a kernel without int8. *)
  let k = Sarek_ir_int8.define_signed_narrowing k in
  (* A [for] bound is evaluated once (Sarek_ir_for_bound), then unroll hints
     for small constant-trip loops (Sarek_ir_unroll). *)
  let k = Sarek_ir_for_bound.hoist k in
  let k = Sarek_ir_unroll.annotate ~generator:"cuda-c" k in
  let st = state ?block ~records:types k in
  let buf = Buffer.create 4096 in
  (* The body as it is emitted, so the alignment proof names its own nodes. *)
  let body = Sarek_ir_codegen.fold_local_array_lengths k.kern_body in
  st.coopmat.proven <- Sarek_ir_coopmat_align.proven_ops body ;

  (* Header *)
  Buffer.add_string buf (cuda_header_for k) ;
  (* where the cooperative-matrix staging buffer is declared, if used *)
  let tiles_pos = Buffer.length buf in

  (* Warp shuffle helpers, one per (operation, value type) the kernel uses *)
  let warp_calls = Sarek_ir_analysis.kernel_warp_calls k in
  Buffer.add_string buf (Sarek_ir_warp_text.helpers Cuda warp_calls) ;

  (* Record and variant type definitions, ordered TOGETHER in one pass: a
     variant with a record payload and a record with a variant-typed field are
     both reachable, and two per-kind loops order neither (backlog-211). *)
  Sarek_ir_codegen.gen_c_type_decls
    ~type_of_elttype:cuda_type_of_elttype
    ~constructor_prefix:"__device__ __host__ inline"
    buf
    ~records:types
    ~variants:k.kern_variants ;

  (* Generate helper functions before kernel *)
  List.iter (gen_helper_func st buf) k.kern_funcs ;

  (* Kernel signature *)
  Buffer.add_string buf "__global__ " ;
  (* [pragma ["sarek.max_threads N"]]: lets the compiler lift the register cap
     it applies for the worst-case 1024-thread block. Absent hint, absent text. *)
  Option.iter
    (fun (lb : launch_bounds) ->
      Printf.bprintf buf "__launch_bounds__(%d) " lb.max_threads)
    k.kern_launch_bounds ;
  Buffer.add_string buf "void " ;
  Buffer.add_string buf k.kern_name ;
  Buffer.add_char buf '(' ;

  (* Parameters *)
  List.iteri
    (fun i p ->
      if i > 0 then Buffer.add_string buf ", " ;
      gen_param buf p)
    k.kern_params ;

  Buffer.add_string buf ") {\n" ;

  (* Local declarations *)
  List.iter (gen_local st buf "  ") k.kern_locals ;

  (* Body *)
  gen_stmt st buf "  " body ;

  (* Close kernel *)
  Buffer.add_string buf "}\n" ;

  (* Close extern "C" *)
  Buffer.add_string buf "}\n" ;

  report_narrowing k st ;
  let source = Buffer.contents buf in
  (* The saturating conversion functions (Sarek_ir_float_int) are declared
     with the staging buffer: after the header, before any use. *)
  let float_int_decl =
    Sarek_ir_float_int.raw_comment st.float_int
    ^ Sarek_ir_float_int.declarations Sarek_ir_float_int.Cuda st.float_int
  in
  match float_int_decl ^ Sarek_ir_cuda_coopmat.tiles_declaration st.coopmat with
  | "" -> source
  | decl ->
      String.sub source 0 tiles_pos
      ^ decl
      ^ String.sub source tiles_pos (String.length source - tiles_pos)

(** Generate complete CUDA source for a kernel.

    A special case of {!generate_with_types} with the kernel's OWN type
    declarations, which is the only thing every production caller ever passed:
    [~types] has exactly the type of the [kern_types] field
    ([Sarek_ir_types.kernel]), so the parameter was redundant with the record it
    travels in. This used to be a separate 30-80 line copy of the emit sequence
    that silently omitted record typedefs, variant typedefs and the kernel's
    variants — source referencing an undeclared struct, with no error.
    Delegating keeps one emit path per backend. *)
let generate (k : kernel) : string = generate_with_types ~types:k.kern_types k
