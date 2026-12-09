(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Sarek_ir_metal - Metal Code Generation from Sarek IR
 *
 * Generates Metal C source code from Sarek_ir.kernel.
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
    [Metal_error]. *)
module Codegen_error = Sarek_backend_error.Backend_error.Make (struct
  let name = "Metal"
end)

let reject_loop_counter_assignments =
  Sarek_ir_codegen.reject_loop_counter_assignments
    ~raise_:(fun reason ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct "loop-counter assignment" reason))
    ~backend:"Metal"

module Dispatch = Sarek_ir_intrinsic_dispatch
module C_arith = Sarek_ir_c_arith

(** Raise a located invalid-argument-count error (atomic-arity helper for the
    shared {!Dispatch.emit_atomic}). *)
let bad_arity n e g =
  Codegen_error.raise_error (Codegen_error.invalid_arg_count n e g)

let array_info_of_type = function
  | TVec elt -> Some {arr_elttype = elt; arr_memspace = Global}
  | TArray (elt, memspace) -> Some {arr_elttype = elt; arr_memspace = memspace}
  | _ -> None

let array_info_of_var ?init (v : var) =
  let info =
    match init with
    | Some (EArrayCreate (elt, _, memspace)) ->
        Some {arr_elttype = elt; arr_memspace = memspace}
    | _ -> array_info_of_type v.var_type
  in
  Option.map (fun info -> (v.var_name, info)) info

let bind_array_info arrays ?init (v : var) =
  let arrays = List.remove_assoc v.var_name arrays in
  match array_info_of_var ?init v with
  | Some info -> info :: arrays
  | None -> arrays

let array_infos_of_decl = function
  | DParam (v, Some info) -> [(v.var_name, info)]
  | DParam (v, None) | DLocal (v, None) -> Option.to_list (array_info_of_var v)
  | DLocal (v, Some init) -> Option.to_list (array_info_of_var ~init v)
  | DShared (name, elt, _) ->
      [(name, {arr_elttype = elt; arr_memspace = Shared})]

let array_info_for_expr arrays expr =
  let rec find = function
    | EVar v -> (
        match List.assoc_opt v.var_name arrays with
        | Some info -> Some info
        | None -> array_info_of_type v.var_type)
    | EArrayRead (name, _) -> List.assoc_opt name arrays
    | EArrayReadExpr (base, _) -> find base
    | EIf (_, then_e, else_e) -> (
        match (find then_e, find else_e) with
        | Some a, Some b when a = b -> Some a
        | _ -> None)
    | EMatch (_, cases) -> (
        match List.map (fun (_, body) -> find body) cases with
        | Some info :: rest
          when List.for_all (fun item -> item = Some info) rest ->
            Some info
        | _ -> None)
    | _ -> None
  in
  find expr

(** Everything one run of {!generate_with_types} needs to know that is not
    reachable from the IR node it is currently emitting. It is a VALUE threaded
    through the emit functions, not module state, and that is the whole point of
    backlog-185/200: the field below used to be a module-level [ref], so a
    second generation — on another domain, or simply a later one after
    {!Sarek_transpile} had written it — read the first one's value.

    [variants] is the kernel's own [kern_variants], read by the [SMatch] arm to
    recover a constructor's payload types. Derived from the kernel, so it could
    be re-derived at each use site; it is carried here because that is where the
    ref it replaces was read from.

    It carries the kernel's variant metadata, arithmetic environment, array
    address-space metadata, and whether the kernel needs the CAS helper. A
    mid-refactor draft also carried the framework tag, threaded in as
    [?framework] so a caller could pick the registry spelling; that was dropped
    once it was clear every caller passed this backend its own name. *)
type state = {
  variants : (string * (string * elttype list) list) list;
  arith : Sarek_ir_c_arith.env;
  arrays : (string * array_info) list;
  has_atomic_cas : bool;
  float_int : Sarek_ir_float_int.t;
      (** saturating or raw float -> integer conversion, and the conversions
          used so far (Sarek_ir_float_int) *)
}

(** The state for emitting [k]. *)
let state ?records (k : kernel) : state =
  {
    variants = k.kern_variants;
    arith = Sarek_ir_c_arith.env_of_kernel ?records k;
    float_int = Sarek_ir_float_int.of_kernel k;
    (* Kernel declarations establish the outer scope. Statement-local array
       bindings are added while emitting their lexical SLet/SLetMut bodies. *)
    arrays =
      List.concat_map array_infos_of_decl k.kern_locals
      @ List.concat_map array_infos_of_decl k.kern_params;
    has_atomic_cas =
      List.exists
        (fun name -> Sarek_ir_analysis.kernel_uses_intrinsic name k)
        ["atomic_cas"; "atomic_cas_int32"; "atomic_cas_global_int32"];
  }

(** Resolve the array being atomically accessed. The 2-argument primitive passes
    an [EArrayRead] as its first operand; the 3- and 4-argument forms pass the
    array and index separately. Address space comes from the IR type or the
    declaration metadata, never from the intrinsic's name. *)
let metal_atomic_prefix st opname args =
  let info =
    match args with
    | array :: _ -> array_info_for_expr st.arrays array
    | [] -> None
  in
  match info with
  | None ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           opname
           "cannot determine the atomic array's element type and memory space")
  | Some {arr_elttype; _} when arr_elttype <> TInt32 ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           opname
           "Metal currently supports atomic operations only on int32 arrays")
  | Some {arr_memspace = Global; _} -> "(volatile device atomic_int*)&"
  | Some {arr_memspace = Shared; _} -> "(volatile threadgroup atomic_int*)&"
  | Some {arr_memspace = Local; _} ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           opname
           "Metal atomics require device or threadgroup memory; Local arrays \
            are not supported")

(** {1 Type Mapping} *)

let mangle_name = Sarek_ir_codegen.mangle_name

(** Map Sarek IR element type to Metal C type string *)
let rec metal_type_of_elttype = function
  | TInt32 -> "int"
  | TInt64 -> "long"
  | TFloat16 ->
      (* Storage type: arithmetic is done in f32 through explicit casts, and the
         f32 -> f16 narrowing does not fuse on Metal (0/63488 against the
         interpreter on an Apple M4, docs/fp-contraction-policy.md §10.14), so
         the plain [half] cast needs no barrier. *)
      "half"
  | TUint8 ->
      (* 8-bit storage (Sarek_ir_int8). MSL is C++14-based: a [uchar] operand
         is promoted to [int] by zero extension and an [int] stored into one is
         converted modulo 2^8, so reads, stores and [ECast] are the generic
         arms. An integer cooperative-matrix fragment is still refused, by
         Sarek_ir_metal_coopmat.check_kernel (no integer simdgroup_matrix). *)
      "uchar"
  | TInt8 ->
      (* MSL [char] is signed. The conversion of an out-of-range [int] to it is
         implementation-defined in C++14; the Metal compiler is clang, which
         defines it as modulo 2^8. Not executed: no Apple device here. *)
      "char"
  | TFloat32 -> "float"
  | TFloat64 ->
      (* Until #64 slice 1 this arm was `"float"`, with a comment saying Metal
         does not support double precision — and no refusal anywhere on the
         path. Metal genuinely has no `double`, so this is Backend_structural
         and belongs at codegen, not at a launch gate: no device can supply it.

         #141 established that the cost is WORSE than the halved precision this
         comment originally claimed, and the correction matters because it moves
         the defect from quality-of-result to wrong-answer. The IR element type
         also fixes the BUFFER STRIDE: a `float64 vector` is 8 bytes per element
         on the host (Spoc_core.Vector.float64), so `device float* v` strode it
         at 4 and every element after the first was a bit-half of its neighbour.
         The kernel did not lose precision — it read a different array. Captured
         before the fix, the emitted kernel for out.(i) <- inp.(i) * 2.0 in
         float64 was, verbatim,
         `kernel void f64_scale(device float* out ..., device float* inp ...)`,
         with no diagnostic on any channel.

         Same family as the `[@@sarek.type]` payload emitted as `int` and the
         `Char` vector read at 4-byte stride: a type computed and then narrowed
         without saying so. The class validator over the whole backend
         type-mapping surface is
         sarek/tests/codegen_golden/test_backend_type_width_totality.ml. *)
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "f64"
           (Sarek_capability.explain
              ~target:"Metal"
              Sarek_capability.float64_absent_metal))
  | TBool ->
      (* "int", not "bool", and this is a width fix, not a style choice. The
         host gives a Sarek `bool` a 4-byte slot everywhere it has a layout:
         Sarek_ppx's field-size mapping returns 4 for `bool`, and
         Sarek_ir_layout.scalar_size TBool is 4 to match it. MSL `bool` is ONE
         byte (MSL spec, size/alignment of scalar data types), so a
         [@@sarek.type] record with bool fields desynced silently — host
         {bool;bool;int} lays out at 0/4/8, size 12, while the emitted
         `typedef struct { bool a; bool b; int n; }` lays out at 0/1/4, size 8.
         CUDA and OpenCL both already emit `int` here for exactly this reason;
         Metal was the odd one out. GLSL/WGSL also spell it `bool`, but neither
         is a silent case: glslang lowers a storage-buffer bool to a 32-bit uint
         (verified — OpMemberDecorate Offset 0/4, ArrayStride 8), and naga
         refuses a bool in a storage struct outright ("The type is not
         host-shareable").

         Deliberately NOT a {!Sarek_capability} entry. The test that decides it
         is docs/design/capability-model.md §5.1, and it is NOT "is it silent"
         nor "is it a width mismatch" — both are equally true of this arm and of
         the TFloat64 one above. It is: DOES A CORRECT LOWERING EXIST IN THE
         TARGET LANGUAGE? For f64 there is none, so it is a capability. For
         bool there is — `int`, at the host's width, which CUDA and OpenCL
         already emit — so it is a codegen bug and the fix belongs here. Filing
         it as Backend_structural would make the table claim Metal cannot
         express booleans, which is false, and would remove a working feature
         from users of this backend. *)
      "int"
  | TUnit -> "void"
  | TRecord (name, _) -> mangle_name name
  | TVariant (name, _) -> mangle_name name
  | TArray (elt, _) -> metal_type_of_elttype elt ^ "*"
  | TVec elt -> metal_type_of_elttype elt ^ "*"

(** Map memory space to Metal qualifier *)
let metal_memspace = function
  | Global -> "device"
  | Shared -> "threadgroup"
  | Local -> ""

(** Map Sarek IR element type to Metal C type for kernel parameters *)
let metal_param_type = function
  | TVec elt -> "device " ^ metal_type_of_elttype elt ^ "* restrict"
  | TArray (elt, ms) ->
      metal_memspace ms ^ " " ^ metal_type_of_elttype elt ^ "*"
  | t -> metal_type_of_elttype t

(** Map Sarek IR element type to Metal C type for helper function parameters *)
let metal_helper_param_type = function
  | TVec elt -> "device " ^ metal_type_of_elttype elt ^ "*"
  | TArray (elt, ms) ->
      metal_memspace ms ^ " " ^ metal_type_of_elttype elt ^ "*"
  | t -> metal_type_of_elttype t

(** {1 Thread Intrinsics} *)

let metal_thread_intrinsic = function
  (* Support both idx and id naming conventions *)
  | "thread_id_x" | "thread_idx_x" -> Dispatch.c_signed_int "__metal_tid.x"
  | "thread_id_y" | "thread_idx_y" -> Dispatch.c_signed_int "__metal_tid.y"
  | "thread_id_z" | "thread_idx_z" -> Dispatch.c_signed_int "__metal_tid.z"
  | "block_id_x" | "block_idx_x" -> Dispatch.c_signed_int "__metal_bid.x"
  | "block_id_y" | "block_idx_y" -> Dispatch.c_signed_int "__metal_bid.y"
  | "block_id_z" | "block_idx_z" -> Dispatch.c_signed_int "__metal_bid.z"
  | "block_dim_x" -> Dispatch.c_signed_int "__metal_tpg.x"
  | "block_dim_y" -> Dispatch.c_signed_int "__metal_tpg.y"
  | "block_dim_z" -> Dispatch.c_signed_int "__metal_tpg.z"
  | "grid_dim_x" -> Dispatch.c_signed_int "__metal_num_groups.x"
  | "grid_dim_y" -> Dispatch.c_signed_int "__metal_num_groups.y"
  | "grid_dim_z" -> Dispatch.c_signed_int "__metal_num_groups.z"
  | "global_thread_id" | "global_idx" | "global_idx_x" ->
      Dispatch.c_signed_int "__metal_gid.x"
  | "global_idx_y" -> Dispatch.c_signed_int "__metal_gid.y"
  | "global_idx_z" -> Dispatch.c_signed_int "__metal_gid.z"
  | "global_size" ->
      Dispatch.c_signed_int "(__metal_tpg.x * __metal_num_groups.x)"
  | name -> Codegen_error.raise_error (Codegen_error.unknown_intrinsic name)

(** {1 Expression Generation} *)

(* Every node goes through [C_arith.visit], which hands it the typing its
   parent computed: the wrapping arithmetic types each node once. *)
let rec gen_expr st buf e =
  C_arith.visit st.arith e (fun () -> gen_expr_node st buf e)

and gen_expr_node st buf = function
  | EConst (CInt32 n) -> Buffer.add_string buf (Dispatch.c_int32_literal n)
  | EConst (CInt64 n) ->
      Buffer.add_string buf (Dispatch.c_int64_literal ~suffix:"L" n)
  | EConst (CFloat32 f) ->
      let s = Printf.sprintf "%.17g" f in
      (* Ensure decimal point for Metal compatibility *)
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
        match op with Lshr64 -> ("long", "ulong") | _ -> ("int", "uint")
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
        C_arith.metal
        ~gen_expr:(gen_expr st)
        ~operator_text:(gen_binop op)
        buf
        e
  | EUnop (op, _) as e ->
      C_arith.emit_unop_arm
        st.arith
        C_arith.metal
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
      Dispatch.gen_intrinsic (metal_backend st) buf path name args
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
          Buffer.add_string buf (metal_type_of_elttype ty) ;
          Buffer.add_char buf ')' ;
          gen_expr st buf e)
  | ETuple _ ->
      (* backlog-194. This arm used to print a bare brace list, which is
         not an expression in Metal: measured, clang -x cl rejected the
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
      Buffer.add_string buf ("(" ^ mangle_name name ^ "){") ;
      List.iteri
        (fun i (f, e) ->
          if i > 0 then Buffer.add_string buf ", " ;
          Buffer.add_string buf ("." ^ f ^ " = ") ;
          gen_expr st buf e)
        fields ;
      Buffer.add_string buf "}"
  | EVariant (type_name, constr, []) ->
      (* Nullary constructor - use constructor function for proper struct init *)
      let mangled = mangle_name type_name in
      Buffer.add_string buf ("make_" ^ mangled ^ "_" ^ constr ^ "()")
  | EVariant (type_name, constr, args) ->
      let mangled = mangle_name type_name in
      Buffer.add_string buf ("make_" ^ mangled ^ "_" ^ constr ^ "(") ;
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
        (Codegen_error.unsupported_construct "match" "empty match expression")
  | EMatch (_, [(_, body)]) ->
      (* Single case - just emit the body *)
      gen_expr st buf body
  | EMatch (e, cases) ->
      (* Multi-case match as nested ternary - check tag field *)
      let rec gen_cases = function
        | [] ->
            Codegen_error.raise_error
              (Codegen_error.unsupported_construct "match" "empty match cases")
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

(** MSL has no [cbrt]/[hypot]/[expm1]/[log1p] builtins under any name (unlike
    [fabs]/[rsqrt]/[atan2], which MSL does define — see Table 6.4 of the Metal
    Shading Language Specification). These need a multi-token expression instead
    of a function-name substitution, so they're special-cased here ahead of both
    the unqualified match arms and the pure registry, applying uniformly to
    qualified (Float32.cbrt) and unqualified calls alike. [cbrt] uses
    [sign(x)*pow(abs(x),...)] rather than bare [pow] because [pow] is undefined
    for a negative base. *)
and gen_metal_polyfill st buf name args =
  match (name, args) with
  | "cbrt", [x] ->
      Buffer.add_string buf "(sign(" ;
      gen_expr st buf x ;
      Buffer.add_string buf ") * pow(abs(" ;
      gen_expr st buf x ;
      Buffer.add_string buf "), 1.0 / 3.0))"
  | "hypot", [x; y] ->
      Buffer.add_string buf "sqrt((" ;
      gen_expr st buf x ;
      Buffer.add_string buf ") * (" ;
      gen_expr st buf x ;
      Buffer.add_string buf ") + (" ;
      gen_expr st buf y ;
      Buffer.add_string buf ") * (" ;
      gen_expr st buf y ;
      Buffer.add_string buf "))"
  | "expm1", [x] ->
      Buffer.add_string buf "(exp(" ;
      gen_expr st buf x ;
      Buffer.add_string buf ") - 1.0)"
  | "log1p", [x] ->
      Buffer.add_string buf "log(1.0 + (" ;
      gen_expr st buf x ;
      Buffer.add_string buf "))"
  | _ ->
      Codegen_error.raise_error
        (Codegen_error.unknown_intrinsic
           (Printf.sprintf "%s (wrong arity for Metal polyfill)" name))

and metal_backend st =
  let emit_atomic buf ~callee ~opname ~suffix ~expected ~allow_array args =
    let array_arity_ok =
      match args with [_; _] -> true | [_; _; _] -> allow_array | _ -> false
    in
    let prefix =
      if array_arity_ok then metal_atomic_prefix st opname args else ""
    in
    Dispatch.emit_atomic
      ~gen_expr:(gen_expr st)
      ~invalid_arg_count:bad_arity
      buf
      ~callee
      ~prefix
      ~suffix
      ~opname
      ~expected
      ~allow_array
      args
  in
  let emit_atomic_cas buf ~opname args =
    match args with
    | [array; index; compare; replacement] ->
        let prefix = metal_atomic_prefix st opname args in
        let helper =
          match prefix with
          | "(volatile device atomic_int*)&" -> "sarek_atomic_cas_device"
          | "(volatile threadgroup atomic_int*)&" ->
              "sarek_atomic_cas_threadgroup"
          | _ ->
              Codegen_error.raise_error
                (Codegen_error.unsupported_construct
                   opname
                   "unsupported address space for Metal compare-and-exchange")
        in
        Buffer.add_string buf helper ;
        Buffer.add_char buf '(' ;
        Buffer.add_string buf prefix ;
        gen_expr st buf array ;
        Buffer.add_char buf '[' ;
        gen_index st buf index ;
        Buffer.add_string buf "], " ;
        gen_expr st buf compare ;
        Buffer.add_string buf ", " ;
        gen_expr st buf replacement ;
        Buffer.add_char buf ')'
    | _ -> bad_arity opname 4 (List.length args)
  in
  {
    Dispatch.framework = (fun () -> "Metal");
    gen_expr = gen_expr st;
    thread_intrinsic = metal_thread_intrinsic;
    pre_hook =
      (fun buf ~full_name:_ path name args ->
        if List.mem name ["cbrt"; "hypot"; "expm1"; "log1p"] then (
          gen_metal_polyfill st buf name args ;
          true)
        else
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
          ~framework:"Metal"
          ~invalid_arg_count:bad_arity
          buf
          path
          name
          args);
    warp_dialect = Sarek_ir_warp_text.Metal;
    invalid_arg_count = bad_arity;
    on_unknown =
      (fun full ->
        Codegen_error.raise_error (Codegen_error.unknown_intrinsic full));
    arm =
      (fun name ->
        match name with
        | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh"
        | "tanh" | "exp" | "exp2" | "log" | "log2" | "log10" | "sqrt" | "rsqrt"
        | "floor" | "ceil" | "round" | "trunc" | "fabs" | "atan2" | "pow"
        | "fma" | "min" | "max" ->
            Some
              (fun buf args ->
                Dispatch.emit_call ~gen_expr:(gen_expr st) buf name args)
        | "block_barrier" ->
            Some
              (fun buf _ ->
                Buffer.add_string
                  buf
                  "threadgroup_barrier(mem_flags::mem_threadgroup)")
        (* The two-argument forms take an indexed element (EArrayRead), while
           the _int32 forms take (array, index, value). In both cases the
           address space and element width are resolved from the operand. *)
        | "atomic_add" | "atomic_sub" | "atomic_min" | "atomic_max"
        | "atomic_and" | "atomic_or" | "atomic_xor" | "atomic_exch" ->
            let callee =
              match name with
              | "atomic_add" -> "atomic_fetch_add_explicit"
              | "atomic_sub" -> "atomic_fetch_sub_explicit"
              | "atomic_min" -> "atomic_fetch_min_explicit"
              | "atomic_max" -> "atomic_fetch_max_explicit"
              | "atomic_and" -> "atomic_fetch_and_explicit"
              | "atomic_or" -> "atomic_fetch_or_explicit"
              | "atomic_xor" -> "atomic_fetch_xor_explicit"
              | "atomic_exch" -> "atomic_exchange_explicit"
              | _ -> assert false
            in
            Some
              (fun buf args ->
                emit_atomic
                  buf
                  ~callee
                  ~opname:name
                  ~suffix:", memory_order_relaxed)"
                  ~expected:2
                  ~allow_array:(String.equal name "atomic_add")
                  args)
        | "atomic_add_int32" | "atomic_add_global_int32" | "atomic_sub_int32"
        | "atomic_min_int32" | "atomic_max_int32" | "atomic_and_int32"
        | "atomic_and_global_int32" | "atomic_or_int32"
        | "atomic_or_global_int32" | "atomic_xor_int32"
        | "atomic_xor_global_int32" | "atomic_exch_int32"
        | "atomic_exch_global_int32" | "atomic_xchg_global_int32" ->
            let callee =
              match name with
              | "atomic_add_int32" | "atomic_add_global_int32" ->
                  "atomic_fetch_add_explicit"
              | "atomic_sub_int32" -> "atomic_fetch_sub_explicit"
              | "atomic_min_int32" -> "atomic_fetch_min_explicit"
              | "atomic_max_int32" -> "atomic_fetch_max_explicit"
              | "atomic_and_int32" | "atomic_and_global_int32" ->
                  "atomic_fetch_and_explicit"
              | "atomic_or_int32" | "atomic_or_global_int32" ->
                  "atomic_fetch_or_explicit"
              | "atomic_xor_int32" | "atomic_xor_global_int32" ->
                  "atomic_fetch_xor_explicit"
              | "atomic_exch_int32" | "atomic_exch_global_int32"
              | "atomic_xchg_global_int32" ->
                  "atomic_exchange_explicit"
              | _ -> assert false
            in
            Some
              (fun buf args ->
                emit_atomic
                  buf
                  ~callee
                  ~opname:name
                  ~suffix:", memory_order_relaxed)"
                  ~expected:2
                  ~allow_array:true
                  args)
        | "atomic_cas" | "atomic_cas_int32" | "atomic_cas_global_int32" ->
            Some (fun buf args -> emit_atomic_cas buf ~opname:name args)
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

(** Nested indentation level *)
let indent_nested indent = indent ^ "  "

(** Generate match case pattern with variable bindings *)
and gen_match_pattern buf indent scrutinee cname bindings find_constr_types =
  Buffer.add_string buf ("  case " ^ cname ^ ": {\n") ;
  match (bindings, find_constr_types cname) with
  | [var_name], Some [ty] ->
      (* Single payload: access data.Constructor_v *)
      Buffer.add_string buf (indent ^ "    ") ;
      Buffer.add_string buf (metal_type_of_elttype ty) ;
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
          Buffer.add_string buf (metal_type_of_elttype ty) ;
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
        (Codegen_error.unsupported_construct
           "pattern"
           "mismatch between pattern bindings and constructor args")

(** Generate variable declaration with initialization *)
and gen_var_decl ?(index = false) st buf indent v_name v_type init_expr =
  Buffer.add_string buf indent ;
  Buffer.add_string buf (metal_type_of_elttype v_type) ;
  Buffer.add_char buf ' ' ;
  Buffer.add_string buf v_name ;
  Buffer.add_string buf " = " ;
  (* an index let keeps C's operators (Sarek_ir_c_arith) *)
  if index then gen_index st buf init_expr else gen_expr st buf init_expr ;
  Buffer.add_string buf ";\n"

(** Generate array declaration *)
and gen_array_decl st buf indent v_name elem_ty size memspace =
  Buffer.add_string buf indent ;
  if memspace <> "" then (
    Buffer.add_string buf memspace ;
    Buffer.add_char buf ' ') ;
  Buffer.add_string buf (metal_type_of_elttype elem_ty) ;
  Buffer.add_char buf ' ' ;
  Buffer.add_string buf v_name ;
  Buffer.add_char buf '[' ;
  gen_expr st buf size ;
  Buffer.add_string buf "];\n"

let rec gen_stmt st buf indent = function
  | SEmpty -> ()
  | SSeq stmts -> List.iter (gen_stmt st buf indent) stmts
  | SAssign (lv, e) ->
      Buffer.add_string buf indent ;
      gen_lvalue st buf lv ;
      Buffer.add_string buf " = " ;
      gen_expr st buf e ;
      Buffer.add_string buf ";\n"
  | SIf (cond, then_, else_opt) -> (
      Buffer.add_string buf indent ;
      Buffer.add_string buf "if (" ;
      gen_expr st buf cond ;
      Buffer.add_string buf ") {\n" ;
      gen_stmt st buf (indent_nested indent) then_ ;
      Buffer.add_string buf indent ;
      Buffer.add_string buf "}" ;
      match else_opt with
      | None -> Buffer.add_char buf '\n'
      | Some else_ ->
          Buffer.add_string buf " else {\n" ;
          gen_stmt st buf (indent_nested indent) else_ ;
          Buffer.add_string buf indent ;
          Buffer.add_string buf "}\n")
  | SWhile (cond, body) ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf "while (" ;
      gen_expr st buf cond ;
      Buffer.add_string buf ") {\n" ;
      gen_stmt st buf (indent_nested indent) body ;
      Buffer.add_string buf indent ;
      Buffer.add_string buf "}\n"
  | SFor (v, start, stop, dir, body) ->
      (* OCaml 'for i = a to b' is inclusive, so use <= not < *)
      let op, incr =
        match dir with Upto -> ("<=", "++") | Downto -> (">=", "--")
      in
      Buffer.add_string buf indent ;
      Buffer.add_string buf "for (" ;
      Buffer.add_string buf (metal_type_of_elttype v.var_type) ;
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
      gen_stmt st buf (indent_nested indent) body ;
      Buffer.add_string buf indent ;
      Buffer.add_string buf "}\n"
  | SMatch (e, cases) ->
      let scrutinee_buf = Buffer.create 64 in
      gen_expr st scrutinee_buf e ;
      let scrutinee = Buffer.contents scrutinee_buf in
      let find_constr_types cname =
        List.find_map
          (fun (_vname, constrs) ->
            List.find_map
              (fun (cn, args) -> if cn = cname then Some args else None)
              constrs)
          st.variants
      in
      Buffer.add_string buf indent ;
      Buffer.add_string buf "switch (" ;
      Buffer.add_string buf scrutinee ;
      Buffer.add_string buf ".tag) {\n" ;
      List.iter
        (fun (pattern, body) ->
          Buffer.add_string buf indent ;
          (match pattern with
          | PConstr (cname, bindings) ->
              gen_match_pattern
                buf
                indent
                scrutinee
                cname
                bindings
                find_constr_types
          | PWild -> Buffer.add_string buf "  default: {\n") ;
          gen_stmt st buf (indent ^ "    ") body ;
          Buffer.add_string buf (indent ^ "    break;\n") ;
          Buffer.add_string buf (indent ^ "  }\n"))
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
      Buffer.add_string buf "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  | SWarpBarrier ->
      (* MSL's warp-level ("SIMD-group") barrier is simdgroup_barrier. The old
         text here, sub_group_threadgroup_barrier, is an OpenCL-shaped name that
         MSL does not declare, so it would have been a hard MSL compile error.
         It survived because nothing constructs SWarpBarrier from PPX syntax
         yet, so the arm has never reached a Metal compiler --- and because the
         repo's own Metal plugin table (sarek-metal/Metal_plugin.ml) already
         said simdgroup_barrier, the two disagreed in silence. Pinned by
         sarek/tests/unit/test_sync_stmt_emission.ml. *)
      Buffer.add_string buf indent ;
      Buffer.add_string buf "simdgroup_barrier(mem_flags::mem_threadgroup);\n"
  | SMemFence ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf "threadgroup_barrier(mem_flags::mem_device);\n"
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
      let ms = match mem with Shared -> "threadgroup" | _ -> "" in
      gen_array_decl st buf indent v.var_name elem_ty size ms ;
      let st =
        {
          st with
          arrays =
            bind_array_info
              st.arrays
              ~init:(EArrayCreate (elem_ty, size, mem))
              v;
        }
      in
      gen_stmt st buf indent body
  | SLet (v, e, body) ->
      gen_var_decl
        ~index:(C_arith.is_index_let st.arith v)
        st
        buf
        indent
        v.var_name
        v.var_type
        e ;
      gen_stmt
        {st with arrays = bind_array_info st.arrays ~init:e v}
        buf
        indent
        body
  | SLetMut (v, e, body) ->
      gen_var_decl st buf indent v.var_name v.var_type e ;
      gen_stmt
        {st with arrays = bind_array_info st.arrays ~init:e v}
        buf
        indent
        body
  | SPragma (hints, body) ->
      (* Metal uses #pragma for hints *)
      Buffer.add_string buf indent ;
      Buffer.add_string buf "#pragma " ;
      Buffer.add_string buf (String.concat " " hints) ;
      Buffer.add_char buf '\n' ;
      gen_stmt st buf indent body
  | SBlock body ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf "{\n" ;
      gen_stmt st buf (indent_nested indent) body ;
      Buffer.add_string buf indent ;
      Buffer.add_string buf "}\n"
  | SCoopmat op ->
      (* index, stride and scale positions are element offsets: subscripts *)
      let expr_str e =
        let b = Buffer.create 32 in
        gen_index st b e ;
        Buffer.contents b
      in
      Buffer.add_string buf (Sarek_ir_metal_coopmat.gen_op ~indent ~expr_str op)

(** {1 Declaration Generation} *)

(** Check if a type is a vector (requires length parameter). Still used by the
    Metal-specific {!gen_param_metal} below (buffer-index variant). *)
let is_vec_type = Sarek_ir_codegen.is_vec_type

(* "Will [metal_type_of_elttype] hand back a pointer?" — a different question
   from {!is_vec_type}, which asks "does this carry a trailing length argument?"
   and answers [true] for [TVec] alone. Conflating the two is what let [TArray]
   parameters reach the scalar arm and emit [constant T* &v]. *)
let is_pointer_type (t : elttype) =
  match t with TVec _ | TArray _ -> true | _ -> false

(* A buffer parameter: pointer into an address space, plus its length.

   ADDRESS SPACE IS [device], NOT [constant], and that is a decision rather than
   an accident (#139). Metal has no default address space for a pointer
   parameter, so the choice has to be made explicitly; [constant] is the wrong
   half of it for a Sarek [vec]:

   - MSL 3.2 §4.2/§4.3: objects in [constant] are read-only for the whole
     lifetime of the kernel. Sarek vecs are read-write — [record_kernel] writes
     [pts[idx] = ...] and [variant_kernel] writes [out[idx] = ...] — so
     [constant] would not compile even if the reference form below were fixed.
   - [constant] additionally carries an implementation-defined size limit and
     wants argument data that does not change per dispatch; a Sarek vec is a
     general MTLBuffer bound with [setBuffer:].
   - Every other backend already maps a vec param to a mutable global pointer
     (CUDA [T* __restrict__], OpenCL [__global T* restrict]), and Metal's own
     {!metal_param_type} and [metal_memspace Global] already say [device]. The
     [DParam (_, None)] arm was the single place in the backend that disagreed.

   The defect this replaces: that arm treated EVERY [DParam (v, None)] as a
   scalar and emitted [constant <ty> &name]. For a vec-typed [v],
   [metal_type_of_elttype] returns a pointer type, so the emission was
   [constant Point2* &pts] — a reference to a pointer whose POINTEE has no
   address space, which Metal rejects outright ("must have address space
   qualifier"). Both such goldens (record_kernel, variant_kernel) had never
   compiled; nothing on Linux could see it. *)
let gen_buffer_param buf idx v ~memspace ~elttype ~with_length =
  (* [metal_memspace Local] is [""], so a Local buffer parameter would emit a
     leading space and then a pointer with NO address space — the other half of
     MSL 3.2 §4.2, and exactly the shape Metal_gate.Metal_addrspace rejects. The
     emitter would be producing source its own gate refuses.

     Unreachable from the current corpus, but reachable in principle, and newly
     so: the [DParam (v, None)] arm above derives the space from the variable's
     type and passes [TArray (elt, Local)] straight through. Rejecting here
     keeps the invariant in the emitter, where it belongs, rather than resting
     on the corpus happening not to contain the case. *)
  (match memspace with
  | Local ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "gen_buffer_param"
           "Metal kernel buffer parameters need an explicit address space \
            (device or threadgroup); Local has none")
  | Global | Shared -> ()) ;
  Buffer.add_string buf (metal_memspace memspace) ;
  Buffer.add_char buf ' ' ;
  (* Always a plain pointer. Buffers that take atomics keep this plain type
     and get cast at the atomic call site itself — [emit_atomic] emits a
     [volatile] cast to [atomic_int] on the operand — so a buffer used both
     atomically and with plain reads (#545) still compiles: a [device
     atomic_int*] parameter would reject every plain [ctrl[i]] access in MSL. *)
  let type_str = metal_type_of_elttype elttype in
  Buffer.add_string buf type_str ;
  Buffer.add_string buf "* " ;
  Buffer.add_string buf v.var_name ;
  Buffer.add_string buf " [[buffer(" ;
  Buffer.add_string buf (string_of_int idx) ;
  Buffer.add_string buf ")]]" ;
  (* Only a [TVec] carries the implicit trailing [sarek_<name>_length] argument
     — that is the documented meaning of {!Sarek_ir_codegen.is_vec_type}. A
     [TArray] has a size known at codegen time and no length argument, so
     emitting one here would shift every following buffer index past what the
     host binds. *)
  if with_length then begin
    Buffer.add_string buf ", constant int &sarek_" ;
    Buffer.add_string buf v.var_name ;
    Buffer.add_string buf "_length [[buffer(" ;
    Buffer.add_string buf (string_of_int (idx + 1)) ;
    Buffer.add_string buf ")]]" ;
    idx + 2
  end
  else idx + 1

(** Generate parameter with Metal buffer attributes, returns next buffer index
*)
let gen_param_metal buf idx = function
  (* Any POINTER-typed parameter carrying no [array_info]. The element type and
     the memory space come from the variable's own type; a bare [TVec] is a
     global buffer, exactly as {!metal_param_type} already assumed.

     The test is deliberately NOT [is_vec_type]: that predicate means "carries a
     trailing length argument" and is [TVec] only, so guarding on it left
     [TArray] parameters falling through to the scalar arm below — which emits
     [constant float* &a], the very #139 reference-to-pointer shape this change
     exists to remove, in a second constructor. Caught by the Local-address-space
     test in sarek-metal/test/test_sarek_ir_metal.ml. What matters here is
     whether [metal_type_of_elttype] will produce a pointer, so that is what is
     asked. *)
  | DParam (v, None) when is_pointer_type v.var_type ->
      let memspace, elttype, with_length =
        match v.var_type with
        | TVec elt -> (Global, elt, true)
        | TArray (elt, ms) -> (ms, elt, false)
        | _ ->
            (* unreachable: [is_pointer_type] is exactly TVec | TArray *)
            Codegen_error.raise_error
              (Codegen_error.unsupported_construct
                 "gen_param_metal"
                 "is_pointer_type accepted a non-pointer type")
      in
      gen_buffer_param buf idx v ~memspace ~elttype ~with_length
  | DParam (v, None) ->
      (* Scalar parameter - wrap in constant buffer. A scalar genuinely is
         uniform and read-only per dispatch, so [constant T &] is right here. *)
      Buffer.add_string buf "constant " ;
      Buffer.add_string buf (metal_type_of_elttype v.var_type) ;
      Buffer.add_string buf " &" ;
      Buffer.add_string buf v.var_name ;
      Buffer.add_string buf " [[buffer(" ;
      Buffer.add_string buf (string_of_int idx) ;
      Buffer.add_string buf ")]]" ;
      idx + 1
  | DParam (v, Some arr) ->
      (* Array with explicit info - always needs length *)
      gen_buffer_param
        buf
        idx
        v
        ~memspace:arr.arr_memspace
        ~elttype:arr.arr_elttype
        ~with_length:true
  | DLocal _ | DShared _ ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "gen_param_metal"
           "expected DParam")

let gen_param buf decl =
  Sarek_ir_codegen.gen_param
    ~param_type:metal_param_type
    ~gen_array_param:
      (Sarek_ir_codegen.gen_global_array_param
         ~memspace:metal_memspace
         ~type_of_elttype:metal_type_of_elttype)
    ~invalid:(fun () ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct "gen_param" "expected DParam"))
    buf
    decl

let gen_local st buf indent = function
  | DLocal (v, None) ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf (metal_type_of_elttype v.var_type) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf v.var_name ;
      Buffer.add_string buf ";\n"
  | DLocal (v, Some e) ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf (metal_type_of_elttype v.var_type) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf v.var_name ;
      Buffer.add_string buf " = " ;
      gen_expr st buf e ;
      Buffer.add_string buf ";\n"
  | DShared (name, elt, None) ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf "threadgroup " ;
      (* Always a plain element type, like the buffer parameters (#560). A
         shared array used both atomically and with plain reads would otherwise
         be declared [threadgroup atomic_int sh[N]], which Metal rejects on the
         plain access ("no viable conversion from threadgroup metal::atomic_int
         to int"). The atomic call site already casts its operand to [volatile
         threadgroup atomic_int*], so keeping the declaration plain is enough. *)
      Buffer.add_string buf (metal_type_of_elttype elt) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf name ;
      Buffer.add_string buf "[];\n"
  | DShared (name, elt, Some size) ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf "threadgroup " ;
      (* Plain element type for the same reason as the unsized arm above. *)
      Buffer.add_string buf (metal_type_of_elttype elt) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf name ;
      Buffer.add_char buf '[' ;
      gen_expr st buf size ;
      Buffer.add_string buf "];\n"
  | DParam _ ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "gen_local"
           "expected DLocal or DShared")

(** {1 Helper Function Generation} *)

(** Generate a helper function (Metal device function) *)
let gen_helper_func st buf (hf : helper_func) =
  let st =
    {
      st with
      arith = C_arith.for_helper st.arith hf;
      arrays = List.filter_map array_info_of_var hf.hf_params @ st.arrays;
    }
  in
  (* In Metal, helper functions don't need any special decoration *)
  Buffer.add_string buf (metal_type_of_elttype hf.hf_ret_type) ;
  Buffer.add_char buf ' ' ;
  Buffer.add_string buf hf.hf_name ;
  Buffer.add_char buf '(' ;
  (* Parameters - use metal_helper_param_type *)
  List.iteri
    (fun i (v : var) ->
      if i > 0 then Buffer.add_string buf ", " ;
      Buffer.add_string buf (metal_helper_param_type v.var_type) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf v.var_name)
    hf.hf_params ;
  Buffer.add_string buf ") {\n" ;
  (* Body *)
  gen_stmt st buf "  " (Sarek_ir_codegen.fold_local_array_lengths hf.hf_body) ;
  Buffer.add_string buf "}\n\n"

(** {1 Kernel Generation} *)

(** Pretty-print Metal source code *)
let pretty_print_metal (source : string) : string =
  let lines = String.split_on_char '\n' source in
  let buf = Buffer.create (String.length source + 1024) in
  let rec process_lines indent = function
    | [] -> ()
    | line :: rest ->
        let trimmed = String.trim line in
        (* Decrease indent for closing braces *)
        let new_indent =
          if String.length trimmed > 0 && trimmed.[0] = '}' then
            max 0 (indent - 2)
          else indent
        in
        (* Add indentation *)
        if String.length trimmed > 0 then (
          for _ = 1 to new_indent do
            Buffer.add_char buf ' '
          done ;
          Buffer.add_string buf trimmed ;
          Buffer.add_char buf '\n')
        else Buffer.add_char buf '\n' ;
        (* Increase indent for opening braces *)
        let next_indent =
          if
            String.length trimmed > 0
            && trimmed.[String.length trimmed - 1] = '{'
          then new_indent + 2
          else new_indent
        in
        process_lines next_indent rest
  in
  process_lines 0 lines ;
  Buffer.contents buf

(* Whole-kernel f64 gate (#64 slice 1). The per-element-type arm above catches
   every type that reaches the emitter, but not every f64 in a kernel reaches
   it: a whole-kernel gate on top of the per-type arm is needed
   for the same reason as at {!Sarek_ir_codegen.reject_feature}. Having both means the refusal cannot be routed around by
   a path that formats a type some other way.

   This does NOT go through [Sarek_ir_codegen.reject_feature]: that composer
   says "not YET supported (#57 slice 2)", a claim about a queue position.
   Metal will never have `double`, so promising future support would be
   false.

   CONVERGENT: #141 arrived at this same second entry point independently, from
   the opposite direction — auditing the emitted source rather than the
   capability model — and reached the identical detector
   ([Sarek_ir_analysis.kernel_uses Float64], already the driver of the
   OpenCL/GLSL fp64 pragma/extension) with the identical placement at both
   [generate] entries. #141's route in was the f64 LOCAL, captured verbatim from
   the pre-fix emitter as `float x = 0.10000000000000001;`; #64's was the f64
   LITERAL assigned into an f32 buffer, which the type arm never sees at all.
   Two searches, two motivating shapes, one gate. That agreement is the reason
   to believe {arm, whole-kernel} is the COMPLETE set of entry points rather
   than the two somebody happened to think of. *)

let reject_float64_kernel =
  Sarek_capability.refuse_if_used
    ~raise_:(fun reason ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct "f64" reason))
    ~target:"Metal"
    Sarek_capability.float64_absent_metal
    Sarek_ir_analysis.Float64

(** The ONLY thing measured to stop Metal contracting [a*b+c].

    Metal's compile options do NOT do it. Measured on Apple M4 / macOS 15.6.1
    (24G90) / Apple clang 17.0.0, on [o = a*b + c] over 65536 inputs, restricted
    to the 8773 elements where the DEVICE's own [fma] differs from the
    separately-rounded value (so contraction is observable at all):

    | build | contracted | |---|---| | default options | 8773 / 8773 | |
    [mathMode = MTLMathModeSafe] | **8773 / 8773** | | [mathMode=Safe] +
    [mathFloatingPointFunctions=Precise] | **8773 / 8773** | |
    [fastMathEnabled = NO] | **8773 / 8773** | | **this pragma** | **0 / 8773**
    |

    That is §1 corollary 2 again — "a flag that names the hazard is not a
    mechanism that prevents it" — and it is why the compile options set in
    [Metal_bindings.mtl_compile_options_conformant] are NOT a contraction
    defence and are not described as one. They buy math-function precision; this
    pragma buys the rounding.

    [#pragma clang fp contract(off)], a [volatile thread] local, a
    [threadgroup volatile] round-trip and an [as_type] bitcast round-trip were
    all measured to work too. The pragma is chosen because it is file-scoped,
    costs no register or memory traffic, and needs no per-expression codegen
    change — the same reasoning that put [precise] on GLSL locals (§6).
    [#pragma METAL fp math_mode(safe)] does NOT work: like the [mathMode]
    property it leaves contraction on. Sweep:
    [tools/probes/metal_contraction_barrier_probe.m].

    Sarek's rule is IEEE-754 with every operation rounded as written
    (docs/fp-contraction-policy.md §1), so this is a conformance requirement,
    not a tuning choice. *)
let metal_fp_contract_pragma = "#pragma METAL fp contract(off)\n"

let metal_atomic_cas_helpers =
  {|
inline int sarek_atomic_cas_device(
    volatile device atomic_int* address,
    int compare,
    int replacement) {
  int expected = compare;
  while (!atomic_compare_exchange_weak_explicit(
      address,
      &expected,
      replacement,
      memory_order_relaxed,
      memory_order_relaxed)) {
    if (expected != compare) {
      break;
    }
  }
  return expected;
}

inline int sarek_atomic_cas_threadgroup(
    volatile threadgroup atomic_int* address,
    int compare,
    int replacement) {
  int expected = compare;
  while (!atomic_compare_exchange_weak_explicit(
      address,
      &expected,
      replacement,
      memory_order_relaxed,
      memory_order_relaxed)) {
    if (expected != compare) {
      break;
    }
  }
  return expected;
}
|}

(** Refuse a warp operation inside a user helper function: the Metal lane and
    SIMD-group width are kernel-entry attributes that a helper cannot read, and
    a located refusal here beats a Metal compiler error on an undeclared
    identifier. A warp operation in the kernel body is unaffected. *)
let reject_warp_in_helpers (k : kernel) : unit =
  List.iter
    (fun hf ->
      if Sarek_ir_analysis.helper_warp_calls hf <> [] then
        Codegen_error.raise_error
          (Codegen_error.unsupported_construct
             "warp shuffle in a helper function"
             (Printf.sprintf
                "Metal: helper %S uses a warp operation, but the SIMD-group \
                 lane and width are kernel-entry attributes that a helper \
                 cannot read. Call the shuffle from the kernel body and pass \
                 the result to the helper."
                hf.hf_name)))
    k.kern_funcs

(** Generate Metal source with custom type definitions.

    Registry lookups are made under the constant tag ["Metal"]. An earlier draft
    of backlog-185/200 threaded a [?framework] argument here so a caller could
    override it; it was dropped, because every caller passed this backend its
    own name — exactly the value the constant already is — and the one consumer
    that would have distinguished them, [SNative], now refuses outright. *)
let generate_with_types ?block
    ~(types : (string * (string * elttype) list) list) (k : kernel) : string =
  reject_loop_counter_assignments k ;
  reject_float64_kernel k ;
  Sarek_ir_codegen.reject_int8_misuse
    ~raise_:(fun reason ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct "int8" reason))
    ~backend:"Metal"
    k ;
  (* Whole-kernel cooperative-matrix check: every fragment, configuration and
     buffer, and the launch block when it is known. A statement-walk refusal
     would name whichever node the emitter reached first. *)
  Sarek_ir_metal_coopmat.check_kernel k ;
  Option.iter (Sarek_ir_metal_coopmat.check_block k) block ;
  (* Names the target cannot take as written (a shadowing [let], a reserved
     word); see Sarek_ir_names. Before every other pass, so they see final
     names. *)
  let k =
    Sarek_ir_names.legalize
      ~reserved:Sarek_reserved_words.metal
      ~rename_params:true
      k
  in
  (* Signed 8-bit narrowing without an implementation-defined conversion
     (Sarek_ir_int8.define_signed_narrowing); no-op for a kernel without int8. *)
  let k = Sarek_ir_int8.define_signed_narrowing k in
  (* A [for] bound is evaluated once (Sarek_ir_for_bound), then unroll hints
     for small constant-trip loops (Sarek_ir_unroll). *)
  let k = Sarek_ir_for_bound.hoist k in
  let k = Sarek_ir_unroll.annotate ~generator:"metal" k in
  let st = state ~records:types k in
  let buf = Buffer.create 4096 in

  (* Metal header *)
  Buffer.add_string buf "#include <metal_stdlib>\n" ;
  if Sarek_ir_analysis.kernel_has_coopmat_op k then
    Buffer.add_string buf "#include <metal_simdgroup_matrix>\n" ;
  Buffer.add_string buf "using namespace metal;\n" ;
  Buffer.add_string buf metal_fp_contract_pragma ;
  Buffer.add_string buf "\n" ;

  if st.has_atomic_cas then Buffer.add_string buf metal_atomic_cas_helpers ;
  Buffer.add_string buf (Sarek_ir_float_int.raw_comment st.float_int) ;
  (* The saturating conversion functions are spliced in here once the body has
     said which it uses. *)
  let float_int_pos = Buffer.length buf in

  (* Record and variant type definitions, ordered TOGETHER in one pass: a
     variant with a record payload and a record with a variant-typed field are
     both reachable, and two per-kind loops order neither (backlog-211). The
     variant declarations were once omitted here entirely, unlike the
     CUDA/OpenCL backends, so Metal kernels using variant types emitted no
     typedef; emitting them keeps Metal consistent with the rest of the
     C family. *)
  Sarek_ir_codegen.gen_c_type_decls
    ~type_of_elttype:metal_type_of_elttype
    ~constructor_prefix:"static inline"
    buf
    ~records:types
    ~variants:k.kern_variants ;

  (* Warp shuffle helpers. They take the lane and the SIMD-group width as
     arguments (attributes of the kernel entry, unreadable from a helper), so
     a user helper function, which has neither in scope, cannot call one. *)
  let warp_calls = Sarek_ir_analysis.kernel_warp_calls k in
  reject_warp_in_helpers k ;
  Buffer.add_string buf (Sarek_ir_warp_text.helpers Metal warp_calls) ;

  (* Generate helper functions before kernel *)
  List.iter (gen_helper_func st buf) k.kern_funcs ;

  (* Kernel signature *)
  Option.iter
    (fun (lb : launch_bounds) ->
      Printf.bprintf
        buf
        "[[max_total_threads_per_threadgroup(%d)]] "
        lb.max_threads)
    k.kern_launch_bounds ;
  Buffer.add_string buf "kernel void " ;
  Buffer.add_string buf k.kern_name ;
  Buffer.add_char buf '(' ;

  (* Parameters with buffer attributes *)
  let buffer_idx = ref 0 in
  List.iteri
    (fun i p ->
      if i > 0 then Buffer.add_string buf ", " ;
      buffer_idx := gen_param_metal buf !buffer_idx p)
    k.kern_params ;

  (* Add thread position parameters *)
  if !buffer_idx > 0 then Buffer.add_string buf ", " ;
  Buffer.add_string buf "\n  uint3 __metal_gid [[thread_position_in_grid]],\n" ;
  Buffer.add_string
    buf
    "  uint3 __metal_tid [[thread_position_in_threadgroup]],\n" ;
  Buffer.add_string
    buf
    "  uint3 __metal_bid [[threadgroup_position_in_grid]],\n" ;
  Buffer.add_string buf "  uint3 __metal_tpg [[threads_per_threadgroup]],\n" ;
  Buffer.add_string buf "  uint3 __metal_num_groups [[threadgroups_per_grid]]" ;
  Buffer.add_string buf (Sarek_ir_warp_text.metal_params warp_calls) ;

  Buffer.add_string buf ") {\n" ;

  (* Local declarations *)
  List.iter (gen_local st buf "  ") k.kern_locals ;

  (* Body *)
  gen_stmt st buf "  " (Sarek_ir_codegen.fold_local_array_lengths k.kern_body) ;

  (* Close kernel *)
  Buffer.add_string buf "}\n" ;

  let source = Buffer.contents buf in
  let source =
    String.sub source 0 float_int_pos
    ^ Sarek_ir_float_int.declarations Sarek_ir_float_int.Metal st.float_int
    ^ String.sub source float_int_pos (String.length source - float_int_pos)
  in
  (* Pretty-print the generated code *)
  pretty_print_metal source

(** Generate complete Metal source for a kernel.

    A special case of {!generate_with_types} with the kernel's OWN type
    declarations, which is the only thing every production caller ever passed:
    [~types] has exactly the type of the [kern_types] field
    ([Sarek_ir_types.kernel]), so the parameter was redundant with the record it
    travels in. This used to be a separate 30-80 line copy of the emit sequence
    that silently omitted record typedefs, variant typedefs and the kernel's
    variants — source referencing an undeclared struct, with no error.
    Delegating keeps one emit path per backend. *)
let generate (k : kernel) : string = generate_with_types ~types:k.kern_types k
