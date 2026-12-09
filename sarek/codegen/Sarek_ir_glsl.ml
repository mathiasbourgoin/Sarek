(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Sarek_ir_glsl - GLSL Compute Shader Generation from Sarek IR
 *
 * Generates GLSL compute shader source code from Sarek_ir.kernel.
 * The output is compatible with Vulkan compute shaders and can be compiled
 * to SPIR-V using glslangValidator.
 *
 * Features:
 * - Direct generation from clean IR
 * - Storage buffer bindings for arrays
 * - Record/variant type support with GLSL structs
 * - Workgroup size configuration
 ******************************************************************************)

open Sarek_ir_types

(** Local error module — same raised exception as the package-level
    [Vulkan_error]. *)
module Codegen_error = Sarek_backend_error.Backend_error.Make (struct
  let name = "Vulkan"
end)

let reject_loop_counter_assignments =
  Sarek_ir_codegen.reject_loop_counter_assignments
    ~raise_:(fun reason ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct "loop-counter assignment" reason))
    ~backend:"Vulkan"

module Dispatch = Sarek_ir_intrinsic_dispatch

(** Raise a located invalid-argument-count error (atomic-arity helper for the
    shared {!Dispatch.emit_atomic}). *)
let bad_arity n e g =
  Codegen_error.raise_error (Codegen_error.invalid_arg_count n e g)

(** Everything one run of {!generate_with_types} needs to know that is not
    reachable from the IR node it is currently emitting. It is a VALUE threaded
    through the emit functions as their first argument, not module state, and
    that is the whole point of backlog-185/200: these eight fields were seven
    module-level [ref]s and one module-level [Hashtbl.t]. Being module-level
    made the emitter non-reentrant in two ways. Two generations running at once
    (two domains, or a nested call) interleaved their writes, so one read the
    other's helper names, variants and vec-param indices. And any caller
    entering below {!generate_with_types} — {!gen_expr} or {!gen_stmt} directly,
    as the unit tests do — saw whatever the last full generation happened to
    leave behind. Sequential whole-kernel generation was the one safe case, and
    only because {!generate_with_types} overwrote all seven refs and cleared the
    table on entry; that reset is what this record makes unnecessary.

    Every field is per-generation. Seven are IMMUTABLE, computed once by
    {!state} from the kernel before any byte is emitted:

    - [variants] — the kernel's own [kern_variants]. Read at exactly one site:
      the [find_constr_types] lookup in {!gen_stmt}'s [SMatch] arm, recovering a
      constructor's payload types so the binders can be declared. The [EMatch]
      arm needs no such lookup — it rewrites its binders through
      {!Sarek_ir_codegen.subst_ematch_payloads}, which derives the payload field
      names from the layout and never consults the variant table.
    - [smod_name] — name of the integer-remainder helper ([sarek_smod] by
      default), from {!compute_smod_name}, chosen so it cannot collide with a
      user identifier. Both the declaration ({!gen_smod_helper}) and the call
      site ({!gen_expr}'s [Mod] arm) read this one field, so they cannot
      disagree.
    - [copysign_name] — same for the sign-copy helper ([sarek_copysign]), from
      {!compute_copysign_name}: declared by {!gen_copysign_helper}, called from
      the [copysign] arm of {!glsl_backend}'s [pre_hook].
    - [fmod_name] — same for the C-[fmod] helper ([sarek_fmod]), from
      {!compute_fmod_name}. GLSL's [mod()] builtin is floor-based
      (divisor-signed remainder), NOT the truncated C [fmod] the
      [Float32.fmod]/[Float64.fmod] intrinsics contract for, and GLSL has no
      [fmod] builtin — so both spellings lower to this helper, declared by
      {!gen_fmod_helper} and called from the [fmod] arm of [pre_hook].
    - [f64_helpers] — the software f64-transcendental helper family
      ({!Sarek_ir_softmath}) this kernel needs, transitively closed over
      cross-calls, from {!compute_f64_softmath}. GLSL core has no
      double-precision overload for sin/cos/exp/log/pow/… so [Float64]
      transcendentals lower to calls into this family, emitted forward-declared
      in the preamble by {!gen_f64_softmath_helpers}. Empty for kernels with no
      f64 transcendental.
    - [needs_int64] — whether this generation needs 64-bit integers, gating the
      [GL_ARB_gpu_shader_int64] extension line. Three independent triggers, all
      ORed together by {!compute_f64_softmath}: a member of [f64_helpers] that
      manipulates exponent/mantissa fields via [f64_bits]/[bits_f64], a
      non-finite f64 constant (spelled [int64BitsToDouble]), or the user's own
      [int64]. The pure-polynomial softmath members (sin, cos, tan, atan, atan2)
      contribute nothing.
    - [f64_needs_copysign] — whether any member of [f64_helpers] calls
      [copysign] (sinh/tanh/atan/atan2/asin/acos). The kernel IR carries no
      [copysign] node in that case, so {!Sarek_ir_analysis.kernel_uses_copysign}
      would miss it; this field forces the helper to be emitted anyway so the
      softmath bodies find it.

    The eighth, [helper_vec_param_indices], is the one field that is still
    MUTABLE, because it is not derivable up-front: it maps a helper's name to
    the indices of its vector parameters, is written as each helper is emitted
    ({!gen_helper_func}) and read later in the same generation at the [EApp]
    call sites ({!gen_expr}) that must drop those arguments — in GLSL a buffer
    array cannot be passed as a function parameter. It is a FRESH table
    allocated per generation by {!state}, not one table shared by every
    generation: nothing outside the [state] value that {!generate_with_types}
    built can reach it, and it dies with that value. That is why there is no
    [Hashtbl.clear] anywhere — there is never anything left over from a previous
    kernel to clear. *)
type state = {
  variants : (string * (string * elttype list) list) list;
  smod_name : string;
  copysign_name : string;
  fmod_name : string;
  f64_helpers : Sarek_ir_types.helper_func list;
  needs_int64 : bool;
  f64_needs_copysign : bool;
  helper_vec_param_indices : (string, int list) Hashtbl.t;
  byte_arrays : (string * elttype) list;
      (** The kernel's 8-bit arrays ({!Sarek_ir_int8.byte_arrays}). GLSL has no
          implicit conversion between [uint8_t]/[int8_t] and [int], so a read
          must be widened and a store narrowed by name. *)
  float_int : Sarek_ir_float_int.t;
      (** saturating or raw float -> integer conversion, and the conversions
          used so far (Sarek_ir_float_int) *)
}

(** {1 Type Mapping} *)

let mangle_name = Sarek_ir_codegen.mangle_name

(** GLSL reserved keywords that cannot be used as identifiers *)
let glsl_reserved_keywords =
  [
    (* Storage qualifiers *)
    "input";
    "output";
    "uniform";
    "buffer";
    "shared";
    "attribute";
    "varying";
    "const";
    (* Types *)
    "void";
    "bool";
    "int";
    "uint";
    "float";
    "double";
    "vec2";
    "vec3";
    "vec4";
    "ivec2";
    "ivec3";
    "ivec4";
    "uvec2";
    "uvec3";
    "uvec4";
    "bvec2";
    "bvec3";
    "bvec4";
    "mat2";
    "mat3";
    "mat4";
    "sampler2D";
    "sampler3D";
    "samplerCube";
    (* Control flow *)
    "if";
    "else";
    "for";
    "while";
    "do";
    "switch";
    "case";
    "default";
    "break";
    "continue";
    "return";
    "discard";
    (* Other reserved *)
    "true";
    "false";
    "struct";
    "layout";
    "in";
    "out";
    "inout";
    "lowp";
    "mediump";
    "highp";
    "precision";
    "invariant";
    "flat";
    "smooth";
    "centroid";
    "noperspective";
    "patch";
    "sample";
    "subroutine";
    "common";
    "partition";
    "active";
    "asm";
    "class";
    "union";
    "enum";
    "typedef";
    "template";
    "this";
    "packed";
    "goto";
    "inline";
    "noinline";
    "volatile";
    "public";
    "static";
    "extern";
    "external";
    "interface";
    "long";
    "short";
    "half";
    "fixed";
    "unsigned";
    "superp";
    "cast";
    "namespace";
    "using";
    "row_major";
    "gl_FragCoord";
    "gl_FragColor";
    "main";
  ]

(** The software f64-transcendental helpers ({!Sarek_ir_softmath}) are named
    [__sarek_f64_<fn>] — a valid PTX identifier, but GLSL reserves identifiers
    containing consecutive underscores (GLSL 4.5 §3.7), so glslang warns and a
    stricter compiler may reject them. Re-spell the leading [__] as a single
    [sarek_f64_] prefix for GLSL emission only; the shared IR (and thus PTX
    output) keeps the [__sarek_f64_*] names unchanged. Applied at every point
    GLSL emits such a name — the [EVar] cross-calls and call sites (via
    {!escape_glsl_name}) and the function definitions/prototypes. Lookup keys
    (helper_by_name, the vec-param table) stay on the raw name. *)
let softmath_glsl_prefix = "__sarek_f64_"

let mangle_softmath_ident name =
  let p = softmath_glsl_prefix in
  let pl = String.length p in
  if String.length name >= pl && String.sub name 0 pl = p then
    "sarek_f64_" ^ String.sub name pl (String.length name - pl)
  else name

(** Escape reserved GLSL keywords by adding 'v' suffix (avoids double underscore
    with the [_length] suffix of {!glsl_array_length_name}), and re-spell
    software-transcendental helper names ({!mangle_softmath_ident}). *)
let escape_glsl_name name =
  let name = mangle_softmath_ident name in
  if List.mem name glsl_reserved_keywords then name ^ "v" else name

(** The GLSL identifier carrying the length of vector parameter [name].

    {b One definition, deliberately.} This name has two halves that must agree:
    {!gen_push_constants} {e declares} it (a push-constant field plus a
    [#define] alias), and {!gen_expr} {e uses} it for [EArrayLen]. Before
    backlog-156 those were two separate string constructions in this same file —
    [<name>_len] on the declaring side, [sarek_<name>_length] on the using side
    — and nothing compared them, so every kernel taking a length emitted GLSL
    naming an identifier the shader never declared. Both halves go through here
    so the disagreement is not expressible.

    The shadowing sets that {!rename_pc_shadowing_locals} matches against are
    the same name and would be a third place to spell it, so they do not spell
    it either: {!param_macro_names} calls this, and {!generate} and
    {!generate_with_types} both call {!param_macro_names}.

    The spelling is the cross-backend one: CUDA, OpenCL, Metal and WGSL all call
    this [sarek_<name>_length], and so does PTX, via
    {!Sarek_ir_ptx_types.length_param_name} — five of the six emitters, with
    GLSL the odd one out until now. The [sarek_] prefix also keeps the
    identifier out of the user namespace, unlike the old bare [<name>_len]. *)
let glsl_array_length_name name = "sarek_" ^ escape_glsl_name name ^ "_length"

(** Map Sarek IR element type to GLSL type string *)
let rec glsl_type_of_elttype = function
  | TInt32 -> "int"
  | TInt64 -> "int64_t" (* Requires GL_ARB_gpu_shader_int64 *)
  | TFloat16 ->
      (* Still rejected after #57 slice 2b, and — as with OpenCL in slice 2a —
         NOT for the reason originally recorded here. The old comment said the
         arm was "deferred" and named
         GL_EXT_shader_explicit_arithmetic_types_float16 as what was missing.
         Measured false: that extension compiles through this backend's own
         glslang/shaderc path and runs on both local RADV devices. The codegen
         is small ("float16_t" here, a narrowing arm, and two #extension lines).

         What blocks it is that RADV cannot hold Sarek's f16 contract. Slice 1
         defines f16 as "store f16, compute f32, round on every narrowing", and
         gates it on BIT-EXACT agreement with the interpreter. RADV's ACO
         backend absorbs the f32->f16 narrowing into whatever arithmetic feeds
         it, via v_fma_mixlo_f16 — one rounding where the DSL mandates two.

         This is the SAME backend compiler as the rusticl defect (ACO, Mesa's
         shader compiler), reached through a second front end — and the same
         defect CLASS as HIP, which reaches it through a different compiler
         entirely (LLVM's AMDGPU backend; see docs/fp-contraction-policy.md §2,
         "Two AMD compilers"). It is NOT the same
         severity. On HIP/OpenCL the fusion swallows the multiply only. Here it
         also swallows the f32 add, and — when an f32 barrier is placed around
         the multiply — it drops the intermediate narrowing altogether rather
         than materialising a binary16 value. Measured, both local devices,
         exhaustive over all 63488 finite binary16 inputs:

           kernel shape / source-level defence   disagreements with interpreter
           f16(x*1.1), plain                                     2912/63488
           f16(x*1.1), `precise` on the f32 local                2912/63488
           f16(f16(x*1.1) + 1000), plain                         5075/63488
           f16(f16(x*1.1) + 1000), `precise` (what this
             backend already emits on every float local)         4776/63488
           ... with an f16 bitcast round-trip                    5075/63488
           ... with a volatile SSBO round-trip on the f32s       4774/63488
           ... volatile SSBO round-trip incl. the f16 bits          0/63488

         The `precise` row is the load-bearing one. This backend already
         prefixes every float local with `precise`, which glslang lowers to
         SPIR-V NoContraction — and that IS honoured: the f32 multiply survives
         as its own rounding. It simply does not reach the narrowing, because
         absorbing a conversion is a different combine from contracting a*b+c.
         So "we already emit precise" is not an argument for enabling f16, and
         the #106/#126 f32 result (0 of 7 contraction shapes on RADV) does not
         transfer either — it measured the combine that `precise` does stop.

         The only defence measured to work costs a global-memory round-trip per
         narrowing, of the f16 bit pattern itself, which this backend cannot
         emit without a scratch buffer it does not control.

         Measured 2026-07-26 on RX 7900 XTX (RADV NAVI31) AND the integrated
         Raphael iGPU (RADV RAPHAEL_MENDOCINO), Mesa 26.1.4-arch3.1, Vulkan
         1.4.354; both devices report identical counts. Gate:
         sarek-vulkan/test/test_vulkan_f16_tripwire.ml. Full table, ISA and
         method: docs/fp-contraction-policy.md, "Vulkan / RADV (f16
         narrowing)". *)
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "f16"
           Sarek_ir_codegen.glsl_float16_refusal)
  | TUint8 ->
      (* Spelled under GL_EXT_shader_explicit_arithmetic_types_int8, which
         {!glsl_header} emits whenever the kernel uses an 8-bit type at all
         (or a cooperative matrix). The extension is not optional in the way
         the fp64 one is: [uint8_t] does not parse under plain [#version 450].

         8-bit storage (Sarek_ir_int8): nothing arithmetic is generated at
         this type. GLSL has no implicit conversion to or from [int], so the
         emitter widens every read ([int(a[i])], zero extension), narrows
         every store ([a[i] = uint8_t(e)], low 8 bits) and spells [ECast] as
         the round trip [int(uint8_t(e))]. Also the component type of a uint8
         cooperative-matrix fragment. *)
      "uint8_t"
  | TInt8 ->
      (* As [TUint8]; [int(int8_t)] sign-extends. *)
      "int8_t"
  | TFloat32 -> "float"
  | TFloat64 -> "double" (* Requires GL_ARB_gpu_shader_fp64 *)
  | TBool -> "bool"
  | TUnit -> "void"
  | TRecord (name, _) -> mangle_name name
  | TVariant (name, _) -> mangle_name name
  | TArray (elt, _) -> glsl_type_of_elttype elt (* Arrays are special in GLSL *)
  | TVec elt -> glsl_type_of_elttype elt

(** {1 Thread Intrinsics} *)

let glsl_thread_intrinsic = function
  | "thread_id_x" | "thread_idx_x" -> "int(gl_LocalInvocationID.x)"
  | "thread_id_y" | "thread_idx_y" -> "int(gl_LocalInvocationID.y)"
  | "thread_id_z" | "thread_idx_z" -> "int(gl_LocalInvocationID.z)"
  | "block_id_x" | "block_idx_x" -> "int(gl_WorkGroupID.x)"
  | "block_id_y" | "block_idx_y" -> "int(gl_WorkGroupID.y)"
  | "block_id_z" | "block_idx_z" -> "int(gl_WorkGroupID.z)"
  | "block_dim_x" -> "int(gl_WorkGroupSize.x)"
  | "block_dim_y" -> "int(gl_WorkGroupSize.y)"
  | "block_dim_z" -> "int(gl_WorkGroupSize.z)"
  | "grid_dim_x" -> "int(gl_NumWorkGroups.x)"
  | "grid_dim_y" -> "int(gl_NumWorkGroups.y)"
  | "grid_dim_z" -> "int(gl_NumWorkGroups.z)"
  | "global_thread_id" | "global_idx" | "global_idx_x" ->
      "int(gl_GlobalInvocationID.x)"
  | "global_idx_y" -> "int(gl_GlobalInvocationID.y)"
  | "global_idx_z" -> "int(gl_GlobalInvocationID.z)"
  | "global_size" -> "int(gl_WorkGroupSize.x * gl_NumWorkGroups.x)"
  | name -> Codegen_error.raise_error (Codegen_error.unknown_intrinsic name)

(** Format an f64 literal exactly as [gen_expr]'s [EConst (CFloat64 _)] arm does
    (the GLSL lowercase [lf] double suffix), for the composition constants used
    by the exp2/log2/cbrt lowerings below. *)
let f64_lit v =
  let s = Printf.sprintf "%.17g" v in
  let s =
    if String.contains s '.' || String.contains s 'e' then s else s ^ ".0"
  in
  s ^ "lf"

(** Root {!Sarek_ir_softmath} helpers a [Float64] transcendental [name] needs,
    or [None] if [name] has a native GLSL f64 builtin (sqrt/floor/…/fma/min/max)
    or is not a transcendental. The direct cases resolve through
    [Sarek_ir_softmath.helper_name]; exp2/log2/cbrt have no dedicated helper and
    are lowered by composition over exp/log/pow, so their roots are those. This
    is the single source of truth shared by the call-site emission
    ({!gen_f64_transcendental}) and the per-generation family closure
    ({!compute_f64_softmath}) — they must agree on which names are routed. *)
let f64_root_helpers name =
  match Sarek_ir_softmath.helper_name name with
  | Some h -> Some [h]
  | None -> (
      match name with
      | "exp2" -> Some ["__sarek_f64_exp"]
      | "log2" -> Some ["__sarek_f64_log"]
      | "cbrt" -> Some ["__sarek_f64_pow"]
      | _ -> None)

(** {1 Expression Generation} *)

(** The [Float64] scalar conversion intrinsics that every implementation agrees
    on: [of_int], [of_int32], [of_float32], [to_int32].

    They are declared in Sarek_float64/Float64.ml and type-check in the DSL, but
    had no GLSL arm at all, so any kernel using one died with "Unknown
    intrinsic" — notably [Float64.of_int32], which is the conversion user code
    reaches for first since int32 is the DSL's integer type.

    Issue 531: the float to int32 conversions ([to_int], [to_int32],
    [int_of_float]...) saturate; by default {!Sarek_ir_float_int} lowers them,
    ahead of this table, to a saturating function. Only a kernel holding
    [Raw_float_to_int_cast] reaches the [to_int32] arm below (the raw
    constructor).

    One is DELIBERATELY ABSENT. [to_float32] is declared with a device template
    that rounds while its [ocaml] field — which is what Sarek_float64_native.ml
    mirrors and executes — is the IDENTITY, and the raw [to_int] has no arm. So
    implementations already answer differently, and adding GLSL arms would make
    that disagreement reachable on another backend rather than resolve it.
    Deciding those two semantics is tracked separately.

    This lives in [pre_hook] rather than [arm] because the module path is needed
    to scope it, and only [pre_hook] receives it. The scoping is deliberate: the
    match is on bare NAME, and [pre_hook] runs BEFORE the path-qualified pure
    registry, so without the [is_f64] guard any module declaring [of_int] or
    [to_int32] would be silently captured here and lowered as a GLSL constructor
    cast, shadowing its own device template. Float32 declares both names today.
*)
let glsl_conversions = ["of_int"; "of_int32"; "of_float32"; "to_int32"]

let gen_glsl_conversion buf ~gen_expr name args =
  let target = match name with "to_int32" -> "int" | _ -> "double" in
  match args with
  | [e] ->
      Buffer.add_string buf target ;
      Buffer.add_char buf '(' ;
      gen_expr buf e ;
      Buffer.add_char buf ')'
  | _ ->
      Codegen_error.raise_error
        (Codegen_error.invalid_arg_count name 1 (List.length args))

let rec gen_expr st buf = function
  | EConst (CInt32 n) -> Buffer.add_string buf (Dispatch.c_int32_literal n)
  | EConst (CInt64 n) ->
      Buffer.add_string buf (Dispatch.c_int64_literal ~suffix:"L" n)
  | EConst (CFloat32 f) ->
      let s = Printf.sprintf "%.17g" f in
      let s =
        if String.contains s '.' || String.contains s 'e' then s else s ^ ".0"
      in
      Buffer.add_string buf s
  | EConst (CFloat64 f) when not (Float.is_finite f) ->
      (* GLSL has no [inf]/[nan] literal, so [%.17g]'s "inf"/"nan" spelling is
         invalid source. Reconstruct the exact IEEE-754 value from its bit
         pattern via [int64BitsToDouble], which needs GL_ARB_gpu_shader_int64 —
         emitted by [glsl_header] whenever the kernel contains such a constant
         ([compute_f64_softmath] ORs [kernel_uses_nonfinite_float64] into the
         [needs_int64] field of {!type:state}, so this is covered even for a
         user-written
         non-finite literal with no transcendental, not only the software f64
         helpers). The decimal (possibly negative) bit literal avoids the
         >int64-max hex forms glslang rejects. Finite doubles keep the plain
         [%.17g … lf] form below, so no existing golden moves. *)
      Buffer.add_string
        buf
        (Printf.sprintf "int64BitsToDouble(%LdL)" (Int64.bits_of_float f))
  | EConst (CFloat64 f) ->
      let s = Printf.sprintf "%.17g" f in
      let s =
        if String.contains s '.' || String.contains s 'e' then s else s ^ ".0"
      in
      Buffer.add_string buf (s ^ "lf")
  | EConst (CBool true) -> Buffer.add_string buf "true"
  | EConst (CBool false) -> Buffer.add_string buf "false"
  | EConst CUnit -> Buffer.add_string buf "/* unit */"
  | EVar v -> Buffer.add_string buf (escape_glsl_name v.var_name)
  | EBinop (Mod, e1, e2) ->
      (* Integer remainder with C (dividend-signed, truncated) semantics.
         GLSL's [%] is undefined for negative operands and lowers to OpSMod
         (divisor-signed) on RADV, so [-7 % 2] yields +1 instead of C's -1.
         Delegate to the [sarek_smod] helper (emitted in the preamble by
         [gen_smod_helper]) rather than inlining [a - b * (a / b)]: a GLSL
         function call evaluates each argument exactly once, so operands that
         carry side effects (a value-returning atomic intrinsic, an effectful
         helper call) fire once - inlining the arithmetic form would emit each
         operand twice and double any such effect. Float [mod] never reaches
         this arm (the frontend lowers it to the [fmod]/[mod] intrinsic, not
         [Ir.Mod]). *)
      Buffer.add_string buf st.smod_name ;
      Buffer.add_char buf '(' ;
      gen_expr st buf e1 ;
      Buffer.add_string buf ", " ;
      gen_expr st buf e2 ;
      Buffer.add_char buf ')'
  | EBinop (((Lshr32 | Lshr64) as op), e1, e2) ->
      (* Logical shift: shift the operand as unsigned, convert back. GLSL
         int <-> uint conversions keep the bit pattern. *)
      let signed, unsigned =
        match op with Lshr64 -> ("int64_t", "uint64_t") | _ -> ("int", "uint")
      in
      Buffer.add_string buf (signed ^ "(" ^ unsigned ^ "(") ;
      gen_expr st buf e1 ;
      Buffer.add_string buf ") >> uint(" ;
      gen_expr st buf e2 ;
      Buffer.add_string buf "))"
  | EBinop (op, e1, e2) ->
      Buffer.add_char buf '(' ;
      gen_expr st buf e1 ;
      Buffer.add_string buf (gen_binop op) ;
      gen_expr st buf e2 ;
      Buffer.add_char buf ')'
  | EUnop (op, e) -> (
      match Dispatch.int_negation_constant op e with
      | Some c -> gen_expr st buf (EConst c)
      | None -> Dispatch.emit_unop ~gen_expr:(gen_expr st) buf (gen_unop op) e)
  | EArrayRead (arr, idx) when List.mem_assoc arr st.byte_arrays ->
      (* An 8-bit element reads as an int32 (Sarek_ir_int8): widen it. *)
      Buffer.add_string buf "int(" ;
      Buffer.add_string buf (escape_glsl_name arr) ;
      Buffer.add_char buf '[' ;
      gen_expr st buf idx ;
      Buffer.add_string buf "])"
  | EArrayRead (arr, idx) ->
      Buffer.add_string buf (escape_glsl_name arr) ;
      Buffer.add_char buf '[' ;
      gen_expr st buf idx ;
      Buffer.add_char buf ']'
  | EArrayReadExpr ((EVar v as base), idx)
    when Option.is_some (Sarek_ir_int8.byte_elt_of_type v.var_type) ->
      Buffer.add_string buf "int((" ;
      gen_expr st buf base ;
      Buffer.add_string buf ")[" ;
      gen_expr st buf idx ;
      Buffer.add_string buf "])"
  | EArrayReadExpr (base, idx) ->
      Buffer.add_char buf '(' ;
      gen_expr st buf base ;
      Buffer.add_char buf ')' ;
      Buffer.add_char buf '[' ;
      gen_expr st buf idx ;
      Buffer.add_char buf ']'
  | ERecordField (e, field) ->
      gen_expr st buf e ;
      Buffer.add_char buf '.' ;
      Buffer.add_string buf field
  | EIntrinsic (path, name, args) ->
      Dispatch.gen_intrinsic (glsl_backend st) buf path name args
  | ECast (((TUint8 | TInt8) as ty), e) ->
      (* The int32 a store followed by a read gives back (Sarek_ir_int8):
         narrow, then widen with the extension of the type. *)
      Buffer.add_string buf "int(" ;
      Buffer.add_string buf (glsl_type_of_elttype ty) ;
      Buffer.add_char buf '(' ;
      gen_expr st buf e ;
      Buffer.add_string buf "))"
  | ECast (ty, e) ->
      Buffer.add_string buf (glsl_type_of_elttype ty) ;
      Buffer.add_char buf '(' ;
      gen_expr st buf e ;
      Buffer.add_char buf ')'
  | ETuple _ ->
      (* backlog-194. This arm used to print a bare brace list, which is
         not an expression in GLSL: measured, clang -x cl rejected the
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
      (* Extract function name to check for vector parameter filtering *)
      let fn_name = match fn with EVar v -> Some v.var_name | _ -> None in
      let vec_indices =
        match fn_name with
        | Some name -> Hashtbl.find_opt st.helper_vec_param_indices name
        | None -> None
      in
      gen_expr st buf fn ;
      Buffer.add_char buf '(' ;
      let filtered_args =
        match vec_indices with
        | Some indices ->
            (* Filter out vector arguments at registered indices *)
            List.mapi (fun i e -> (i, e)) args
            |> List.filter (fun (i, _) -> not (List.mem i indices))
            |> List.map snd
        | None -> args
      in
      List.iteri
        (fun i e ->
          if i > 0 then Buffer.add_string buf ", " ;
          gen_expr st buf e)
        filtered_args ;
      Buffer.add_char buf ')'
  | ERecord (name, fields) ->
      Buffer.add_string buf (mangle_name name ^ "(") ;
      List.iteri
        (fun i (_, e) ->
          if i > 0 then Buffer.add_string buf ", " ;
          gen_expr st buf e)
        fields ;
      Buffer.add_char buf ')'
  | EVariant (type_name, constr, args) ->
      Buffer.add_string
        buf
        ("make_" ^ mangle_name type_name ^ "_" ^ constr ^ "(") ;
      List.iteri
        (fun i e ->
          if i > 0 then Buffer.add_string buf ", " ;
          gen_expr st buf e)
        args ;
      Buffer.add_char buf ')'
  | EArrayLen arr -> Buffer.add_string buf (glsl_array_length_name arr)
  | EArrayCreate _ ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "EArrayCreate"
           "should be handled in gen_stmt SLet")
  | EIf (cond, then_, else_) ->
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
         read the [SMatch] arm declares (GLSL payloads are struct fields), then emit the
         (now binder-free) match. One shared, capture-avoiding pass for every
         backend; see {!Sarek_ir_codegen.subst_ematch_payloads}. *)
      gen_expr
        st
        buf
        (EMatch
           ( scrut,
             Sarek_ir_codegen.subst_ematch_payloads
               ~layout:Sarek_ir_codegen.glsl_payload_layout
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
  | EMatch (_, [(_, body)]) -> gen_expr st buf body
  | EMatch (e, cases) ->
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
            | PWild -> Buffer.add_string buf "true") ;
            Buffer.add_string buf " ? " ;
            gen_expr st buf body ;
            Buffer.add_string buf " : " ;
            gen_cases rest ;
            Buffer.add_char buf ')'
      in
      gen_cases cases

and gen_binop = function
  | Add -> " + "
  | Sub -> " - "
  | Mul -> " * "
  | Div -> " / "
  (* [Mod] is intercepted by [gen_expr] and lowered to the [sarek_smod] helper
     call; this arm is unreachable and kept only for match exhaustiveness. *)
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
      (* Unreachable: gen_expr emits these in its own EBinop arm. *)
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "logical shift"
           "internal: Lshr32/Lshr64 reached the infix operator table")
  | BitAnd -> " & "
  | BitOr -> " | "
  | BitXor -> " ^ "

and gen_unop = function Neg -> "-" | Not -> "!" | BitNot -> "~"

(** GLSL has no [cbrt]/[hypot]/[expm1]/[log1p]/[log10] builtins under any name
    (unlike [fabs]/[rsqrt]/[atan2], which are simple renames — see
    [Sarek_pure_registry.glsl_override_name]). These need a multi-token
    expression instead of a function-name substitution, so they're special-cased
    here ahead of both the unqualified match arms and the pure registry,
    applying uniformly to qualified (Float32.cbrt) and unqualified calls alike.
    [cbrt] uses [sign(x)*pow(abs(x),...)] rather than bare [pow] because GLSL's
    [pow] is undefined for a negative base. [log10] is derived from the natural
    [log] builtin: GLSL exposes [log] (base e) and [log2] but no base-10 form,
    so [log10(x) = log(x)/log(10)]. Routing [log10] through here (ahead of the
    pure registry) is required: [log10] IS present in the pure-registry
    float32/float64 tables and would otherwise emit the raw un-suffixed
    [log10(...)] that glslang rejects — the same latent-invalid-GLSL class as
    [fabs]/[copysign] (#246/#256).

    [is_f64] carries the operand precision (derived from the intrinsic path — a
    [Float64] component). It governs the precision of any numeric LITERAL that a
    builtin then computes on: on the [double] route the literal must carry the
    GLSL double suffix (GLSL 4.5 §4.1.4), otherwise it defaults to [float] and
    pins the result to single precision even where the [double] overload of the
    surrounding builtin exists. The suffix is spelled lowercase [lf] to match
    the generator's own [EConst (CFloat64 _)] output (see {!gen_expr}); GLSL
    accepts [lf] and [LF] interchangeably, so a single casing keeps every double
    literal in the emitted shader uniform. This bites exactly the two polyfills
    that feed a literal into a transcendental / irrational computation:
    - [log10]: [log(10.0)] — an irrational, evaluated by the [float] [log]
      overload; [log(10.0lf)] uses the [double] overload.
    - [cbrt]: the exponent [1.0/3.0] — a non-terminating fraction; [1.0/3.0] is
      a [float] division (~7 digits), [1.0lf/3.0lf] a [double] one. [hypot] (no
      literal), [expm1] and [log1p] (their only literal is [1.0], which is
      exactly representable and promotes to [double] losslessly, and is never
      itself the argument of a builtin) are precision-safe as-is and left
      byte-for-byte unchanged so their existing goldens do not move. *)
and gen_glsl_polyfill st buf ~is_f64 name args =
  let flit s = if is_f64 then s ^ "lf" else s in
  match (name, args) with
  | "log10", [x] ->
      Buffer.add_string buf "(log(" ;
      gen_expr st buf x ;
      Buffer.add_string buf (Printf.sprintf ") / log(%s))" (flit "10.0"))
  | "cbrt", [x] ->
      Buffer.add_string buf "(sign(" ;
      gen_expr st buf x ;
      Buffer.add_string buf ") * pow(abs(" ;
      gen_expr st buf x ;
      Buffer.add_string
        buf
        (Printf.sprintf "), %s / %s))" (flit "1.0") (flit "3.0"))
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
      (* [gen_glsl_polyfill] is only ever entered for a KNOWN polyfill name
         (guarded by the [List.mem name [...]] test in {!gen_intrinsic}), so a
         fall-through here is always an arity mismatch — not an unknown
         intrinsic. Report it as such: every polyfill above is unary except
         [hypot], which is binary. *)
      let expected = if name = "hypot" then 2 else 1 in
      Codegen_error.raise_error
        (Codegen_error.invalid_arg_count name expected (List.length args))

(** Lower a [Float64] transcendental (identified by {!f64_root_helpers}) to the
    software {!Sarek_ir_softmath} family. The direct cases emit a call to the
    reserved [__sarek_f64_<name>] helper; exp2/log2/cbrt have no dedicated
    helper and are composed over exp/log/pow (matching PTX's own exp2/log2
    handling and the f32 [cbrt] polyfill shape, but with the f64 [pow]). The
    helper bodies themselves are emitted, forward-declared, in the preamble by
    {!gen_f64_softmath_helpers}, gated on this generation's [st.f64_helpers]
    (see {!type:state}). *)
and gen_f64_transcendental st buf name args =
  let emit_call fn =
    Buffer.add_string buf (mangle_softmath_ident fn) ;
    Buffer.add_char buf '(' ;
    List.iteri
      (fun i e ->
        if i > 0 then Buffer.add_string buf ", " ;
        gen_expr st buf e)
      args ;
    Buffer.add_char buf ')'
  in
  match Sarek_ir_softmath.helper_name name with
  | Some hname -> emit_call hname
  | None -> (
      match (name, args) with
      | "exp2", [x] ->
          (* 2^x = exp(x·ln2) *)
          Buffer.add_string buf "sarek_f64_exp((" ;
          gen_expr st buf x ;
          Buffer.add_string
            buf
            (Printf.sprintf ") * %s)" (f64_lit 0.6931471805599453))
      | "log2", [x] ->
          (* log2(x) = log(x)·log2(e) *)
          Buffer.add_string buf "(sarek_f64_log(" ;
          gen_expr st buf x ;
          Buffer.add_string
            buf
            (Printf.sprintf ") * %s)" (f64_lit 1.4426950408889634))
      | "cbrt", [x] ->
          (* sign(x)·pow(|x|, 1/3): GLSL [pow] is undefined for a negative base,
             and here [pow] is the software f64 helper. *)
          Buffer.add_string buf "(sign(" ;
          gen_expr st buf x ;
          Buffer.add_string buf ") * sarek_f64_pow(abs(" ;
          gen_expr st buf x ;
          Buffer.add_string
            buf
            (Printf.sprintf "), %s / %s))" (f64_lit 1.0) (f64_lit 3.0))
      | _ ->
          Codegen_error.raise_error
            (Codegen_error.unknown_intrinsic
               (Printf.sprintf "%s (wrong arity for f64 transcendental)" name)))

and glsl_backend st =
  {
    Dispatch.framework = (fun () -> "GLSL");
    gen_expr = gen_expr st;
    thread_intrinsic = glsl_thread_intrinsic;
    pre_hook =
      (fun buf ~full_name:_ path name args ->
        let is_f64 = List.mem "Float64" path in
        if
          Sarek_ir_float_int.emit_intrinsic
            st.float_int
            ~callee:(Sarek_ir_float_int.use st.float_int)
            ~gen_expr:(gen_expr st)
            ~invalid_arg_count:bad_arity
            buf
            path
            name
            args
        then true
        else if is_f64 && f64_root_helpers name <> None then (
          gen_f64_transcendental st buf name args ;
          true)
        else if List.mem name ["cbrt"; "hypot"; "expm1"; "log1p"; "log10"] then (
          gen_glsl_polyfill st buf ~is_f64 name args ;
          true)
        else if name = "copysign" then (
          Dispatch.emit_call ~gen_expr:(gen_expr st) buf st.copysign_name args ;
          true)
        else if name = "fmod" then (
          Dispatch.emit_call ~gen_expr:(gen_expr st) buf st.fmod_name args ;
          true)
        else if is_f64 && List.mem name glsl_conversions then (
          gen_glsl_conversion buf ~gen_expr:(gen_expr st) name args ;
          true)
        else
          (* Int32.float_of_bits / bits_of_float: core GLSL since 3.30. *)
          Dispatch.emit_int32_bitcast
            ~gen_expr:(gen_expr st)
            ~invalid_arg_count:bad_arity
            ~to_float:"intBitsToFloat"
            ~to_int:"floatBitsToInt"
            buf
            path
            name
            args);
    (* INERT ON PURPOSE (backlog-159), not an unfinished symmetry. The three
       C-family backends wire [Dispatch.emit_registry_template] here; doing the
       same for GLSL would route intrinsics through
       [Sarek_registry.cuda_or_opencl], a TWO-WAY C-family dispatch whose
       wildcard is the CUDA branch — so all 133 stdlib intrinsics registered
       through it would hand GLSL `sinf`/`fabsf`/`powf`, names no shader
       compiler declares. Returning [false] means fall-through raises
       [unknown_intrinsic] instead: loud, and correct. That registry now REFUSES
       GLSL rather than guessing, so wiring this fails by name. *)
    post_hook = (fun _ _ _ _ -> false);
    warp_dialect = Sarek_ir_warp_text.Glsl;
    invalid_arg_count = bad_arity;
    on_unknown =
      (fun full ->
        Codegen_error.raise_error (Codegen_error.unknown_intrinsic full));
    arm =
      (fun name ->
        match name with
        | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh"
        | "tanh" | "exp" | "exp2" | "log" | "log2" | "sqrt" | "floor" | "ceil"
        | "round" | "trunc" | "abs" | "atan2" | "pow" | "min" | "max" | "fma" ->
            Some
              (fun buf args ->
                Dispatch.emit_call ~gen_expr:(gen_expr st) buf name args)
        | "fabs" | "abs_float" ->
            Some
              (fun buf args ->
                Dispatch.emit_call ~gen_expr:(gen_expr st) buf "abs" args)
        | "rsqrt" ->
            Some
              (fun buf args ->
                Dispatch.emit_call
                  ~gen_expr:(gen_expr st)
                  buf
                  "inversesqrt"
                  args)
        | "f64_bits" | "bits_f64" ->
            Some
              (fun buf args ->
                let fn =
                  if name = "f64_bits" then "doubleBitsToInt64"
                  else "int64BitsToDouble"
                in
                Buffer.add_string buf fn ;
                Buffer.add_char buf '(' ;
                (match args with
                | [e] -> gen_expr st buf e
                | _ ->
                    Codegen_error.raise_error
                      (Codegen_error.invalid_arg_count
                         name
                         1
                         (List.length args))) ;
                Buffer.add_char buf ')')
        | "block_barrier" ->
            Some (fun buf _ -> Buffer.add_string buf "barrier()")
        | "atomic_add" | "atomic_add_int32" | "atomic_add_global_int32" ->
            Some
              (fun buf args ->
                Dispatch.emit_atomic
                  ~gen_expr:(gen_expr st)
                  ~invalid_arg_count:bad_arity
                  buf
                  ~callee:"atomicAdd"
                  ~prefix:""
                  ~suffix:")"
                  ~opname:"atomic_add"
                  ~expected:2
                  ~allow_array:true
                  args)
        | "atomic_min" ->
            Some
              (fun buf args ->
                Dispatch.emit_atomic
                  ~gen_expr:(gen_expr st)
                  ~invalid_arg_count:bad_arity
                  buf
                  ~callee:"atomicMin"
                  ~prefix:""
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
                  ~prefix:""
                  ~suffix:")"
                  ~opname:"atomic_max"
                  ~expected:2
                  ~allow_array:false
                  args)
        | "float" ->
            Some
              (fun buf args ->
                Dispatch.emit_unary
                  ~gen_expr:(gen_expr st)
                  ~invalid_arg_count:bad_arity
                  buf
                  ~prefix:"float("
                  ~suffix:")"
                  ~opname:"float"
                  args)
        | "int_of_float" ->
            Some
              (fun buf args ->
                Dispatch.emit_unary
                  ~gen_expr:(gen_expr st)
                  ~invalid_arg_count:bad_arity
                  buf
                  ~prefix:"int("
                  ~suffix:")"
                  ~opname:"int_of_float"
                  args)
        | _ -> None);
  }

(** {1 L-value Generation} *)

let rec gen_lvalue st buf = function
  | LVar v -> Buffer.add_string buf (escape_glsl_name v.var_name)
  | LArrayElem (arr, idx) ->
      Buffer.add_string buf (escape_glsl_name arr) ;
      Buffer.add_char buf '[' ;
      gen_expr st buf idx ;
      Buffer.add_char buf ']'
  | LArrayElemExpr (base, idx) ->
      Buffer.add_char buf '(' ;
      gen_expr st buf base ;
      Buffer.add_char buf ')' ;
      Buffer.add_char buf '[' ;
      gen_expr st buf idx ;
      Buffer.add_char buf ']'
  | LRecordField (lv, field) ->
      gen_lvalue st buf lv ;
      Buffer.add_char buf '.' ;
      Buffer.add_string buf field

(** {1 Statement Generation} *)

(** The 8-bit element type a store into [lv] narrows to, if any. *)
let byte_store_elt st = function
  | LArrayElem (arr, _) -> List.assoc_opt arr st.byte_arrays
  | LArrayElemExpr (EVar v, _) -> Sarek_ir_int8.byte_elt_of_type v.var_type
  | LArrayElemExpr _ | LVar _ | LRecordField _ -> None

(** Nested indentation level *)
let indent_nested indent = indent ^ "  "

(** Generate match case pattern with variable bindings *)
and gen_match_pattern buf indent scrutinee cname bindings find_constr_types =
  Buffer.add_string buf ("  case " ^ cname ^ ": {\n") ;
  match (bindings, find_constr_types cname) with
  | [var_name], Some [ty] ->
      let vn = escape_glsl_name var_name in
      Buffer.add_string buf (indent ^ "    ") ;
      Buffer.add_string buf (glsl_type_of_elttype ty) ;
      Buffer.add_string buf " " ;
      Buffer.add_string buf vn ;
      Buffer.add_string buf " = " ;
      Buffer.add_string buf scrutinee ;
      Buffer.add_string
        buf
        (Sarek_ir_codegen.payload_suffix
           Sarek_ir_codegen.glsl_payload_layout
           ~cname
           ~arity:1
           0) ;
      Buffer.add_string buf ";\n"
  | vars, Some types when List.length vars = List.length types ->
      List.iteri
        (fun i (var_name, ty) ->
          let vn = escape_glsl_name var_name in
          Buffer.add_string buf (indent ^ "    ") ;
          Buffer.add_string buf (glsl_type_of_elttype ty) ;
          Buffer.add_string buf " " ;
          Buffer.add_string buf vn ;
          Buffer.add_string buf " = " ;
          Buffer.add_string buf scrutinee ;
          Buffer.add_string
            buf
            (Sarek_ir_codegen.payload_suffix
               Sarek_ir_codegen.glsl_payload_layout
               ~cname
               ~arity:(List.length vars)
               i) ;
          Buffer.add_string buf ";\n")
        (List.combine vars types)
  | [], _ | _, None | _, Some [] -> ()
  | _ ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "pattern"
           "mismatch between pattern bindings and constructor args")

(** Generate variable declaration with optional initialization *)
and gen_var_decl st buf indent v_name v_type init_expr =
  let vn = escape_glsl_name v_name in
  Buffer.add_string buf indent ;
  (* [precise] forbids contraction/reassociation on float locals (SPIR-V
     NoContraction). Without it some drivers (observed: RADV via glslang)
     simplify error-free transformations like Dekker/Knuth TwoSum, breaking
     algorithms that rely on IEEE-exact rounding of each operation. This
     matches CUDA/OpenCL codegen semantics (no fast-math contraction).

     WHAT THIS DOES AND DOES NOT BUY, precisely. The FRONT END honours it:
     measured with glslc 2026.2 / SPIRV-Tools 1.4.350.1 on the generated
     matrix_mul shader, the SPIR-V carries 2 NoContraction decorations with
     [precise] and 0 without. NoContraction is then a requirement on the SPIR-V
     CONSUMER, i.e. the driver, and whether a given driver honours it is NOT
     established in this repository — the note above and the campaign notes
     disagree, and neither has a reproducible in-tree measurement behind it.
     docs/fp-contraction-policy.md section 6 records the disagreement and the
     experiment that would settle it. Do not restate either side as fact.

     Separately and independently: RADV's GLSL [fma] is not correctly rounded,
     so Sarek_df64 mul/div sit at ~5.8e-08 there whatever this qualifier does
     (RX 7900 XTX, Mesa 26.1.4-arch3.1). *)
  (match v_type with
  | TFloat32 | TFloat64 -> Buffer.add_string buf "precise "
  | _ -> ()) ;
  Buffer.add_string buf (glsl_type_of_elttype v_type) ;
  Buffer.add_char buf ' ' ;
  Buffer.add_string buf vn ;
  Buffer.add_string buf " = " ;
  gen_expr st buf init_expr ;
  Buffer.add_string buf ";\n"

(** Generate array declaration *)
and gen_array_decl st buf indent v_name elem_ty size =
  let vn = escape_glsl_name v_name in
  Buffer.add_string buf indent ;
  Buffer.add_string buf (glsl_type_of_elttype elem_ty) ;
  Buffer.add_char buf ' ' ;
  Buffer.add_string buf vn ;
  Buffer.add_char buf '[' ;
  gen_expr st buf size ;
  Buffer.add_string buf "];\n"

(** {1 Cooperative matrix — backlog-62 slice 3}

    The GLSL surface is [GL_KHR_cooperative_matrix]: a
    [coopmat<T, scope, rows, cols, use>] type, [coopMatLoad] / [coopMatStore]
    against a storage buffer, and [coopMatMulAdd]. Every one of these functions
    is total on the IR it is given and raises where the IR admits something this
    extension cannot spell, rather than emitting text that glslang would reject
    with a message about a line the user never wrote. *)

(** The GLSL scalar type of a fragment component.

    Deliberately NOT routed through {!glsl_type_of_elttype}: the IR element
    types and the cooperative-matrix component types are different alphabets
    that happen to overlap, and there is no [elttype] at all for [s8], [u32] or
    [f16]-as-a-coopmat-component. Mapping them through a shared function would
    force one of the two to grow constructors it has no other use for. *)
let glsl_coopmat_component (c : Sarek_coopmat_types.component_type) =
  match c with
  | Sarek_coopmat_types.Uint8 -> "uint8_t"
  | Sarek_coopmat_types.Sint8 -> "int8_t"
  | Sarek_coopmat_types.Uint32 -> "uint32_t"
  | Sarek_coopmat_types.Sint32 -> "int32_t"
  | Sarek_coopmat_types.Float16 ->
      (* The f16 REFUSAL is not lifted by this slice, and this is where it is
         enforced for the coopmat path specifically. Slice 4a's numeric contract
         — the gamma_16 bound of docs/design/f16-relaxed-accuracy.md §5.2 and
         its two positive controls — is entirely unmeasured, and §7 is explicit
         that slice 3 must not lift a refusal past what a model has been
         measured for. The integer configurations need none of it:
         SPV_KHR_cooperative_matrix states integer accumulation is exact, so
         they land under the EXISTING strict contract. *)
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "f16 cooperative matrix"
           "GLSL: the float cooperative-matrix lowering is not written; the \
            bounded contract of docs/design/f16-relaxed-accuracy.md §5 is \
            measured on HIP only (specs/coopmat-hip-wmma.md). The INTEGER \
            configurations are available and are under the strict contract.")
  | Sarek_coopmat_types.BFloat16 ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "bf16 cooperative matrix"
           "GLSL: the bf16 operand (loaded from a float32 buffer with \
            rounding, specs/matrix-pattern-rewrite.md) is lowered on HIP gfx11 \
            only.")
  | Sarek_coopmat_types.Float32 ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "f32 cooperative matrix"
           "GLSL: the float cooperative-matrix lowering is not written; the \
            bounded contract of docs/design/f16-relaxed-accuracy.md §5 is \
            measured on HIP only (specs/coopmat-hip-wmma.md). The INTEGER \
            configurations are available and are under the strict contract.")

let glsl_coopmat_scope (sc : Sarek_coopmat_types.scope) =
  match sc with
  | Sarek_coopmat_types.Subgroup -> "gl_ScopeSubgroup"
  | Sarek_coopmat_types.Workgroup ->
      (* Modelled in the IR because an unrepresentable scope must not be
         silently rewritten to Subgroup (see Sarek_coopmat's interface), and
         refused here because nothing has executed one: every configuration
         measured on the local device is subgroup scope, and an emitted scope no
         hardware has run is a claim without evidence. *)
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "workgroup-scope cooperative matrix"
           "no local device advertises a workgroup-scope configuration, so \
            none has been measured")
  | Sarek_coopmat_types.Device_scope | Sarek_coopmat_types.Queue_family ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "cooperative-matrix scope"
           "device and queue-family scopes have no GL_KHR_cooperative_matrix \
            spelling")

let glsl_coopmat_use (u : Sarek_coopmat_types.use) =
  match u with
  | Sarek_coopmat_types.Matrix_a -> "gl_MatrixUseA"
  | Sarek_coopmat_types.Matrix_b -> "gl_MatrixUseB"
  | Sarek_coopmat_types.Accumulator -> "gl_MatrixUseAccumulator"

(** The full [coopmat<...>] type of a fragment.

    Rows and columns come from {!Sarek_coopmat_types.fragment_dims}, which
    DERIVES them from the use and the shape (A is m x k, B is k x n, an
    accumulator is m x n). Emitting [m] and [n] here regardless of use — the
    obvious wrong version — produces a shader that compiles and computes
    nonsense on any non-square shape, which is exactly the class of defect the
    derived dimensions exist to make unspellable. *)
let glsl_coopmat_type (f : Sarek_coopmat_types.fragment) =
  let rows, cols = Sarek_coopmat_types.fragment_dims f in
  Printf.sprintf
    "coopmat<%s, %s, %d, %d, %s>"
    (glsl_coopmat_component f.Sarek_coopmat_types.frag_component)
    (glsl_coopmat_scope f.Sarek_coopmat_types.frag_scope)
    rows
    cols
    (glsl_coopmat_use f.Sarek_coopmat_types.frag_use)

(** GL_KHR_cooperative_matrix's layout operand of [coopMatLoad] /
    [coopMatStore]: the stride separates rows (row-major) or columns
    (column-major), as in [CM_load]. *)
let glsl_coopmat_layout = function
  | Sarek_coopmat_types.Row_major -> "gl_CooperativeMatrixLayoutRowMajor"
  | Sarek_coopmat_types.Col_major -> "gl_CooperativeMatrixLayoutColumnMajor"

(** Why the Vulkan (GLSL) backend refuses {!Sarek_ir_types.CM_scale_add}. *)
let scale_add_refusal =
  "Vulkan: CM_scale_add is not lowered. This lowering has no f32 \
   cooperative-matrix fragment (it emits the integer configurations only), and \
   the portable routes of docs/design/coopmat-scaled-accumulate.md §3 \
   (component-wise products with stride-0 broadcast loads of the scales, or a \
   shared-memory round trip) have not been validated on a driver: whether RADV \
   accepts stride 0 and component-wise arithmetic on cooperative matrices, \
   honours NoContraction on it, and offers RoundingModeRTE and DenormPreserve \
   for 32-bit floats"

let gen_coopmat_op st op =
  let expr_str e =
    let b = Buffer.create 32 in
    gen_expr st b e ;
    Buffer.contents b
  in
  match op with
  | CM_decl {name; frag} ->
      (* Zero-initialised, as [CM_decl] requires on every backend: a bare
         [coopmat<..> x;] has undefined contents in GLSL. The scalar
         constructor fills every component and converts [0] to the component
         type. Only the integer component types reach this point (int8_t,
         uint8_t, int32_t, uint32_t): [glsl_coopmat_type] refuses the float
         ones. *)
      let ty = glsl_coopmat_type frag in
      Printf.sprintf "%s %s = %s(0);" ty (escape_glsl_name name) ty
  | CM_load {dst; frag; src; index; stride; layout} ->
      ignore frag ;
      Printf.sprintf
        "coopMatLoad(%s, %s, %s, %s, %s);"
        (escape_glsl_name dst)
        (escape_glsl_name src)
        (expr_str index)
        (expr_str stride)
        (glsl_coopmat_layout layout)
  | CM_store {src; frag; dst; index; stride; layout} ->
      ignore frag ;
      Printf.sprintf
        "coopMatStore(%s, %s, %s, %s, %s);"
        (escape_glsl_name src)
        (escape_glsl_name dst)
        (expr_str index)
        (expr_str stride)
        (glsl_coopmat_layout layout)
  | CM_muladd {dst; a; b; c; cfg} ->
      (* [coopMatMulAdd]'s optional fourth argument is the operand-saturation
         flag. It is emitted from the CONFIGURATION rather than left to a
         default because saturating and non-saturating are two distinct
         advertised configurations computing two different functions, and the
         device gate is keyed on which one the kernel asked for — a codegen that
         dropped the flag would run the wrong one of the two while the gate
         reported the right one available. *)
      let sat =
        if cfg.Sarek_coopmat_types.cfg_saturating then
          ", gl_CooperativeMatrixOperandsSaturatingAccumulationKHR"
        else ""
      in
      Printf.sprintf
        "%s = coopMatMulAdd(%s, %s, %s%s);"
        (escape_glsl_name dst)
        (escape_glsl_name a)
        (escape_glsl_name b)
        (escape_glsl_name c)
        sat
  | CM_scale_add _ ->
      (* docs/design/coopmat-scaled-accumulate.md §3. Refused rather than
         emitted unvalidated: the accumulator layout of KHR cooperative
         matrices is implementation-defined, so only a whole-matrix route is
         portable, and none has been run here. *)
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct "CM_scale_add" scale_add_refusal)

(** An ["unroll"] hint placed directly on a [for] or [while] loop. *)
let is_unroll_loop hints body =
  hints = ["unroll"] && match body with SFor _ | SWhile _ -> true | _ -> false

let rec gen_stmt st buf indent = function
  | SEmpty -> ()
  | SSeq stmts -> List.iter (gen_stmt st buf indent) stmts
  | SAssign (lv, e) -> (
      Buffer.add_string buf indent ;
      gen_lvalue st buf lv ;
      Buffer.add_string buf " = " ;
      match byte_store_elt st lv with
      | Some t ->
          (* An int32 stored into an 8-bit element keeps its low 8 bits
             (Sarek_ir_int8); GLSL wants the conversion spelled. A value that
             already is the cast to this type is narrowed once, not
             narrowed-widened-narrowed. *)
          let e = match e with ECast (t', x) when t' = t -> x | _ -> e in
          Buffer.add_string buf (glsl_type_of_elttype t) ;
          Buffer.add_char buf '(' ;
          gen_expr st buf e ;
          Buffer.add_string buf ");\n"
      | None ->
          gen_expr st buf e ;
          Buffer.add_string buf ";\n")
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
      let op, incr =
        match dir with Upto -> ("<=", "++") | Downto -> (">=", "--")
      in
      let loop_var = escape_glsl_name v.var_name in
      Buffer.add_string buf indent ;
      Buffer.add_string buf "for (" ;
      Buffer.add_string buf (glsl_type_of_elttype v.var_type) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf loop_var ;
      Buffer.add_string buf " = " ;
      gen_expr st buf start ;
      Buffer.add_string buf "; " ;
      Buffer.add_string buf loop_var ;
      Buffer.add_string buf (" " ^ op ^ " ") ;
      gen_expr st buf stop ;
      Buffer.add_string buf "; " ;
      Buffer.add_string buf loop_var ;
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
      Buffer.add_string buf "barrier();\n"
  | SWarpBarrier ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf "subgroupBarrier();\n"
  | SMemFence ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf "memoryBarrier();\n"
  | SNative _ ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "[%native]"
           Sarek_ir_codegen.native_block_refusal)
  | SExpr e ->
      Buffer.add_string buf indent ;
      gen_expr st buf e ;
      Buffer.add_string buf ";\n"
  | SLet (_v, EArrayCreate (_, _, Shared), body) ->
      (* Shared declarations are hoisted to module scope, so just emit the body *)
      gen_stmt st buf indent body
  | SLet (_, EArrayCreate (_, _, Global), _) ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct
           "EArrayCreate(Global)"
           Sarek_ir_codegen.global_array_refusal)
  | SLet (v, EArrayCreate (elem_ty, size, _), body) ->
      gen_array_decl st buf indent v.var_name elem_ty size ;
      gen_stmt st buf indent body
  | SLet (v, e, body) ->
      gen_var_decl st buf indent v.var_name v.var_type e ;
      gen_stmt st buf indent body
  | SLetMut (v, e, body) ->
      gen_var_decl st buf indent v.var_name v.var_type e ;
      gen_stmt st buf indent body
  | SPragma (hints, body) ->
      (* GLSL has no #pragma for loops. An ["unroll"] hint directly on a loop
         becomes the [[unroll]] attribute of GL_EXT_control_flow_attributes
         (declared by glsl_header); every other hint is dropped. *)
      if is_unroll_loop hints body then begin
        Buffer.add_string buf indent ;
        Buffer.add_string buf "[[unroll]]\n"
      end ;
      gen_stmt st buf indent body
  | SBlock body ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf "{\n" ;
      gen_stmt st buf (indent_nested indent) body ;
      Buffer.add_string buf indent ;
      Buffer.add_string buf "}\n"
  | SCoopmat op ->
      Buffer.add_string buf indent ;
      Buffer.add_string buf (gen_coopmat_op st op) ;
      Buffer.add_char buf '\n'

(** {1 Helper Function Generation} *)

(** Alpha-rename kernel-body binders whose name collides with a push-constant
    macro.

    Scalar params are exposed to the body as preprocessor macros
    ([#define width pc.width]), and each vector param exposes a length macro
    ([#define sarek_v_length pc.sarek_v_length]); a macro rewrites {e every}
    matching token in [main] — including the declared name of a local. A helper
    inlined at its call site (e.g. a [[@sarek.module]] function whose formal is
    named like a kernel scalar) emits a self-binding [int width = width;], which
    the macro turns into [int pc.width = pc.width;] — a syntax error
    ("unexpected DOT"). Helper {e functions} are guarded too, but only partly by
    the [#undef]/[#define] dance in {!gen_helper_func}: that dance is computed
    from PARAMETER names alone, so a helper whose BODY declares a local named
    like a scalar kernel param was never covered. That is why {!gen_helper_func}
    now runs this pass over every helper body it emits — on GLSL the symptom is
    a hard glslang rejection, and on the WGSL twin (which has no macros but does
    substitute) it is a silently wrong value.

    Both scalar-param macros ([pc_names]) and vector-length macros ([len_names])
    are treated as collisions; a colliding binder is rewritten to a fresh
    [sarek_pc_shadow_*] name that no macro touches, so semantics are preserved
    and the declaration is valid. Delegates the shared traversal to
    {!Sarek_ir_codegen.rename_shadowing_locals}, supplying only the GLSL
    collision set (escaped-name membership in [pc_names]/[len_names]) and
    fresh-name scheme. GLSL-only: no other backend uses macros for params. *)
let rename_pc_shadowing_locals ~pc_names ~len_names body =
  Sarek_ir_codegen.rename_shadowing_locals
    ~collides:(fun name ->
      (* A local collides if its escaped name matches a scalar-param macro
         ([#define name pc.name]) or a vector-length macro
         ([#define sarek_vec_length pc.sarek_vec_length]); either would rewrite
         the declared identifier to [pc....]. *)
      let n = escape_glsl_name name in
      List.mem n pc_names || List.mem n len_names)
    ~fresh_name:(fun orig n ->
      Printf.sprintf "sarek_pc_shadow_%s_%d" (escape_glsl_name orig) n)
    body

(** Generate helper function with #undef/#define guards to avoid macro
    collisions. Push constant macros (e.g., #define max_iter pc.max_iter) would
    otherwise expand function parameters with the same name, causing syntax
    errors.
    @param pc_names Set of push constant names that have macros defined *)
let gen_helper_func st ~pc_names ~len_names buf (hf : helper_func) =
  (* Body locals, not just parameters. [colliding_names] below is computed from
     parameter names, so before this a helper whose body declared a local named
     like a scalar kernel param emitted [int pc.n = ...] and glslang rejected
     the shader. Renaming here covers user helpers AND the generated softmath
     family in one place, keyed on the ACTUAL macro set rather than on a naming
     convention. *)
  let hf =
    {
      hf with
      hf_body = rename_pc_shadowing_locals ~pc_names ~len_names hf.hf_body;
    }
  in
  (* Filter out vector parameters - in GLSL, buffer arrays can't be passed as
     function parameters. They are accessed directly via global buffer names. *)
  let vec_indices =
    List.mapi (fun i (v : var) -> (i, v)) hf.hf_params
    |> List.filter_map (fun (i, v) ->
        match v.var_type with TVec _ -> Some i | _ -> None)
  in
  (* Register vector param indices for call site filtering. The table belongs to
     [st], so what is written here is visible only to the [EApp] arm of THIS
     generation. *)
  Hashtbl.replace st.helper_vec_param_indices hf.hf_name vec_indices ;
  let non_vec_params =
    List.filter
      (fun (v : var) -> match v.var_type with TVec _ -> false | _ -> true)
      hf.hf_params
  in
  (* Find parameter names that collide with push constant macros *)
  let param_names =
    List.map (fun (v : var) -> escape_glsl_name v.var_name) non_vec_params
  in
  (* [len_names] as well as [pc_names]: a vector-length macro
     ([#define sarek_v_length pc.sarek_v_length]) rewrites a colliding parameter
     name exactly as a scalar-param macro does. Checking only [pc_names] left
     that half unguarded. *)
  let colliding_names =
    List.filter
      (fun name -> List.mem name pc_names || List.mem name len_names)
      param_names
  in
  (* #undef colliding names before the function *)
  List.iter
    (fun name -> Buffer.add_string buf (Printf.sprintf "#undef %s\n" name))
    colliding_names ;
  (* Generate function (softmath helper names are re-spelled for GLSL; user
     helper names pass through unchanged — see {!mangle_softmath_ident}). *)
  Buffer.add_string buf (glsl_type_of_elttype hf.hf_ret_type) ;
  Buffer.add_char buf ' ' ;
  Buffer.add_string buf (mangle_softmath_ident hf.hf_name) ;
  Buffer.add_char buf '(' ;
  List.iteri
    (fun i (v : var) ->
      if i > 0 then Buffer.add_string buf ", " ;
      Buffer.add_string buf (glsl_type_of_elttype v.var_type) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf (escape_glsl_name v.var_name))
    non_vec_params ;
  Buffer.add_string buf ") {\n" ;
  gen_stmt st buf "  " (Sarek_ir_codegen.fold_local_array_lengths hf.hf_body) ;
  Buffer.add_string buf "}\n" ;
  (* Re-#define the colliding macros after the function *)
  List.iter
    (fun name ->
      Buffer.add_string buf (Printf.sprintf "#define %s pc.%s\n" name name))
    colliding_names ;
  Buffer.add_char buf '\n'

(** {1 Kernel Generation} *)

(** Whether the kernel has an ["unroll"] pragma directly on a loop, which
    [gen_stmt] prints as [[[unroll]]] and which needs
    [GL_EXT_control_flow_attributes]. *)
let kernel_has_unroll_loop k =
  let stmt_leaf = function
    | SPragma (hints, body) -> is_unroll_loop hints body
    | _ -> false
  in
  Sarek_ir_analysis.kernel_fold
    (Sarek_ir_analysis.exists_folder
       ~leaf:(fun _ -> false)
       ~stmt_leaf
       ~native:false
       ())
    false
    k

(** Generate GLSL compute shader header.
    @param block Optional workgroup dimensions (x, y, z). Defaults to 256x1x1.
    @param uses_float64
      Whether the kernel uses [double] (Sarek [float64]) anywhere. When [true],
      emits [#extension GL_ARB_gpu_shader_fp64 : require]. glslang does not
      strictly require this pragma to compile [double] under [#version 450]
      targeting SPIR-V (it auto-adds the SPIR-V [Float64] capability), but
      declaring it explicitly keeps the generated source correct against
      stricter/non-glslang GLSL compilers and documents the requirement in the
      emitted shader. Defaults to [false] so kernels that do not use float64
      never carry the extension.
    @param uses_int64
      Whether the kernel needs [int64_t] — either as a user element type, or for
      the bit manipulation the software f64 transcendentals and the non-finite
      f64 literal path perform. When [true], emits
      [#extension GL_ARB_gpu_shader_int64 : require]. Unlike the fp64 line this
      one is NOT optional: [int64_t] does not parse under plain [#version 450]
      without it (glslangValidator: "syntax error, unexpected IDENTIFIER").
      Defaults to [false] on the same byte-identity grounds as [uses_float64].
*)
let glsl_header ~kernel_name ?(block = (256, 1, 1)) ?(uses_float64 = false)
    ?(uses_int64 = false) ?(uses_coopmat = false) ?(uses_uint8 = false)
    ?(uses_loop_attributes = false) ?(warp_calls = []) () =
  let bx, by, bz = block in
  let fp64_extension =
    if uses_float64 then "#extension GL_ARB_gpu_shader_fp64 : require\n" else ""
  in
  (* [GL_ARB_gpu_shader_int64] has THREE triggers, and this comment used to name
     only the first two — which is precisely how #141's defect survived:

       1. the software f64 transcendentals, which reinterpret a double's bits as
          an [int64_t] to extract its exponent/mantissa;
       2. a non-finite f64 constant, spelled via [int64BitsToDouble];
       3. the user's own [int64] — a plain [int64 vector] kernel, no float64
          anywhere.

     The old comment also asserted that "a kernel that needs int64 necessarily
     uses fp64". That was false, and it was load-bearing: it is the reason the
     extension was gated on the two float64 conditions alone, so trigger 3
     emitted [int64_t] with no [#extension] line and glslang rejected the
     shader. Both claims are corrected here rather than deleted, because the
     ORDERING below still depends on one of them being read correctly: the int64
     line is emitted after the fp64 line so that a kernel using neither, or only
     fp64, stays byte-identical to its committed golden. That is a statement
     about the ORDER of two independent lines, not about one implying the
     other. *)
  let int64_extension =
    if uses_int64 then "#extension GL_ARB_gpu_shader_int64 : require\n" else ""
  in
  (* backlog-62 slice 3. Each of these is REQUIRED rather than declared for
     tidiness, and the set was read off the SPIR-V rather than guessed: glslc on
     a 16x16x16 u8 coopMatMulAdd emits OpCapability Int8,
     StorageBuffer8BitAccess, VulkanMemoryModel and CooperativeMatrixKHR.
     GL_KHR_memory_scope_semantics is what produces the third, and glslang makes
     it a prerequisite of GL_KHR_cooperative_matrix — so it belongs to the
     coopmat line and not to the int8 one, and a float coopmat kernel would need
     it too.

     The two are separate conditions rather than one, because they are separate
     facts: a kernel may declare a uint8 buffer without reaching a multiply-add.
     Emitting the coopmat extension for such a kernel would put a requirement in
     the shader that the device gate was never asked about. *)
  let coopmat_extension =
    if uses_coopmat then
      "#extension GL_KHR_cooperative_matrix : require\n\
       #extension GL_KHR_memory_scope_semantics : require\n"
    else ""
  in
  let uint8_extension =
    if uses_uint8 then
      "#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require\n\
       #extension GL_EXT_shader_explicit_arithmetic_types_int32 : require\n"
    else ""
  in
  (* [[unroll]] on a loop (Sarek_ir_unroll). Last, so a kernel without one
     keeps its previous header byte for byte. *)
  let loop_attributes_extension =
    if uses_loop_attributes then
      "#extension GL_EXT_control_flow_attributes : require\n"
    else ""
  in
  Printf.sprintf
    {|#version 450
%s%s%s%s%s%s
// Sarek-generated compute shader: %s
layout(local_size_x = %d, local_size_y = %d, local_size_z = %d) in;

|}
    fp64_extension
    int64_extension
    coopmat_extension
    uint8_extension
    loop_attributes_extension
    (Sarek_ir_warp_text.glsl_extensions warp_calls)
    kernel_name
    bx
    by
    bz

(** Generate buffer binding for a vector parameter *)
let gen_buffer_binding buf binding_idx v elem_type =
  let name = escape_glsl_name v.var_name in
  Buffer.add_string
    buf
    (Printf.sprintf
       "layout(std430, set=0, binding = %d) buffer Buffer_%s {\n"
       binding_idx
       name) ;
  Buffer.add_string
    buf
    (Printf.sprintf "  %s %s[];\n" (glsl_type_of_elttype elem_type) name) ;
  Buffer.add_string buf "};\n"

let gen_push_constants buf params =
  let vectors = ref [] in
  let scalars = ref [] in
  List.iter
    (fun decl ->
      match decl with
      | DParam (v, _) -> (
          match v.var_type with
          | TVec _ -> vectors := v :: !vectors
          | _ -> scalars := v :: !scalars)
      | _ -> ())
    params ;
  let vectors = List.rev !vectors in
  let scalars = List.rev !scalars in
  (* Generate push constants if we have vectors (for lengths) or scalars *)
  if vectors <> [] || scalars <> [] then begin
    Buffer.add_string buf "layout(push_constant) uniform PushConstants {\n" ;
    (* Add length parameter for each vector *)
    List.iter
      (fun v ->
        let name = glsl_array_length_name v.var_name in
        Buffer.add_string buf (Printf.sprintf "  int %s;\n" name))
      vectors ;
    (* Add user-defined scalar parameters *)
    List.iter
      (fun v ->
        let name = escape_glsl_name v.var_name in
        Buffer.add_string
          buf
          (Printf.sprintf "  %s %s;\n" (glsl_type_of_elttype v.var_type) name))
      scalars ;
    Buffer.add_string buf "} pc;\n\n" ;
    (* Define convenience aliases for push constants *)
    List.iter
      (fun v ->
        let name = glsl_array_length_name v.var_name in
        Buffer.add_string buf (Printf.sprintf "#define %s pc.%s\n" name name))
      vectors ;
    List.iter
      (fun v ->
        let name = escape_glsl_name v.var_name in
        Buffer.add_string buf (Printf.sprintf "#define %s pc.%s\n" name name))
      scalars ;
    Buffer.add_string buf "\n"
  end

(** Collect shared array declarations from a statement tree. Returns list of
    (name, elem_type, size_expr) *)
let rec collect_shared_decls (s : stmt) : (string * elttype * expr) list =
  match s with
  | SLet (v, EArrayCreate (elem_ty, size, Shared), body) ->
      (escape_glsl_name v.var_name, elem_ty, size) :: collect_shared_decls body
  | SLet (_, _, body) | SLetMut (_, _, body) -> collect_shared_decls body
  | SSeq stmts -> List.concat_map collect_shared_decls stmts
  | SFor (_, _, _, _, body) -> collect_shared_decls body
  | SWhile (_, body) -> collect_shared_decls body
  | SIf (_, st, sf_opt) ->
      let sf_decls =
        match sf_opt with Some sf -> collect_shared_decls sf | None -> []
      in
      collect_shared_decls st @ sf_decls
  | SBlock body -> collect_shared_decls body
  | SPragma (_, body) -> collect_shared_decls body
  | SMatch (_, cases) ->
      List.concat_map (fun (_, body) -> collect_shared_decls body) cases
  | SEmpty | SBarrier | SWarpBarrier | SMemFence | SNative _ | SExpr _
  | SAssign _ | SReturn _ ->
      []
  | SCoopmat _ ->
      (* A cooperative-matrix statement never introduces a shared array: a
         fragment is a subgroup-cooperative value with no storage this pass can
         hoist, and the buffers it loads from are parameters, already declared.
         This is the final answer, not a slice-3 placeholder. *)
      []

(** Generate shared declarations at module scope *)
let gen_shared_decls st buf (decls : (string * elttype * expr) list) =
  if decls <> [] then begin
    Buffer.add_string buf "// Shared memory\n" ;
    List.iter
      (fun (name, elem_ty, size) ->
        Buffer.add_string buf "shared " ;
        Buffer.add_string buf (glsl_type_of_elttype elem_ty) ;
        Buffer.add_char buf ' ' ;
        Buffer.add_string buf name ;
        Buffer.add_char buf '[' ;
        gen_expr st buf size ;
        Buffer.add_string buf "];\n")
      decls ;
    Buffer.add_char buf '\n'
  end

(** Emit the [sarek_smod] integer-remainder helper when the kernel uses [mod].

    Integer [Mod] is lowered (in [gen_expr]) to a call to this helper rather
    than to the GLSL [%] operator: [%] is undefined for negative operands and
    lowers to OpSMod (divisor-signed) on RADV, giving [-7 % 2 = +1] instead of
    C's [-1]. The helper computes the C-truncated, dividend-signed remainder as
    [a - b * (a / b)]; GLSL integer [/] truncates toward zero, so the result
    carries the dividend's sign and matches OCaml [Int32.rem] / the interpreter
    / PTX [rem.s32] / OpenCL [%]. Routing through a function (not inlining the
    arithmetic) guarantees each operand is evaluated exactly once - critical for
    operands with side effects (value-returning atomics, effectful helper calls)
    that are legal integer expressions and reach the [Mod] node unguarded.

    [int]-only for now: int64 on the Vulkan backend is unwired (no
    [GL_ARB_gpu_shader_int64] extension is emitted anywhere), so an int64 kernel
    already fails to compile independently of [mod]. If int64 Vulkan lands, add
    an [int64_t <name>(int64_t, int64_t)] overload here (GLSL resolves the
    overload by argument type at the call site) and gate the extension on int64
    usage, mirroring the float64 path in [glsl_header].

    The helper name is this generation's [st.smod_name] field (see
    {!compute_smod_name} and {!type:state}), not a literal, so it cannot collide
    with a user param or helper identifier. *)
let gen_smod_helper st buf (k : kernel) =
  if Sarek_ir_analysis.kernel_uses_int_mod k then
    Buffer.add_string
      buf
      (Printf.sprintf
         "int %s(int a, int b) { return a - b * (a / b); }\n\n"
         st.smod_name)

(** Choose a collision-safe name for the integer-remainder helper of kernel [k].

    The helper is declared at GLSL top level and called from expressions, so its
    name must avoid every identifier sharing that scope. Two collision sources
    (both observed by CodeRabbit on PR #255):

    - {b param names}: a scalar param becomes a push-constant alias
      [#define <name> pc.<name>], which would macro-expand the helper
      declaration and every call; a vector param becomes the storage-buffer
      array identifier [<name>]. Both use [escape_glsl_name].
    - {b helper-function names}: emitted verbatim as [hf.hf_name] (see
      {!gen_helper_func}); a user helper named [sarek_smod] would duplicate the
      symbol.

    If the default [sarek_smod] is taken, return the first free [sarek_smod_1],
    [sarek_smod_2], ... Local ([SLet]) names are function-scoped, not top-level,
    and are left to the future reserved-prefix policy noted in the impl brief
    (the same class already affects the [sarek_<arr>_length] intrinsic name). *)
let compute_collision_safe_name (k : kernel) ~(base : string) : string =
  let reserved : (string, unit) Hashtbl.t = Hashtbl.create 16 in
  List.iter
    (fun decl ->
      match decl with
      | DParam (v, _) ->
          Hashtbl.replace reserved (escape_glsl_name v.var_name) ()
      | _ -> ())
    k.kern_params ;
  List.iter
    (fun (hf : helper_func) -> Hashtbl.replace reserved hf.hf_name ())
    k.kern_funcs ;
  if not (Hashtbl.mem reserved base) then base
  else
    let rec find i =
      let cand = Printf.sprintf "%s_%d" base i in
      if Hashtbl.mem reserved cand then find (i + 1) else cand
    in
    find 1

let compute_smod_name (k : kernel) : string =
  compute_collision_safe_name k ~base:"sarek_smod"

(** Choose a collision-safe name for the sign-copy helper of kernel [k]. Same
    scope and collision rules as {!compute_smod_name} (see its doc); the two
    helpers use distinct bases ([sarek_smod] / [sarek_copysign]) so they never
    collide with each other, only with user param/helper identifiers. *)
let compute_copysign_name (k : kernel) : string =
  compute_collision_safe_name k ~base:"sarek_copysign"

(** Choose a collision-safe name for the C-[fmod] helper of kernel [k]. Same
    scope and collision rules as {!compute_smod_name}; the distinct base
    ([sarek_fmod]) keeps it from colliding with the other helpers, only with
    user param/helper identifiers. *)
let compute_fmod_name (k : kernel) : string =
  compute_collision_safe_name k ~base:"sarek_fmod"

(** Emit the [sarek_copysign] sign-copy helper when the kernel uses [copysign].

    GLSL has no [copysign] builtin. The exact, branch-free lowering transfers
    the IEEE-754 sign bit of [y] onto the magnitude of [x] via integer bit ops,
    correct for every input including [±0] (where [abs(x)*sign(y)] fails, since
    GLSL [sign(0)=0]) and NaN sign transfer.

    Two overloads are emitted, resolved by argument type at the call site:

    - [float]: always emitted when [copysign] is used. [floatBitsToUint] /
      [uintBitsToFloat] are core since GLSL 3.30, so this needs no extension.
    - [double]: emitted only when the kernel also uses float64, because it uses
      [unpackDouble2x32] / [packDouble2x32] and the [double] type itself, all
      gated behind [GL_ARB_gpu_shader_fp64] — the extension [glsl_header]
      already emits under the same [kernel_uses_float64] condition. A
      [Float64.copysign] kernel is float64 by construction, so its call always
      finds the double overload; the (then-unused) float overload is harmless
      dead code. A [Float32.copysign]-only kernel gets just the float overload.

    The helper name is this generation's [st.copysign_name] field (see
    {!compute_copysign_name} and {!type:state}), not a literal, so it cannot
    collide with a user param or helper identifier. *)
let gen_copysign_helper st buf (k : kernel) =
  (* Emitted when the kernel uses [copysign] directly, OR when a needed software
     f64 transcendental does (sinh/tanh/atan/atan2/asin/acos): those helpers call
     [copysign] internally, but the original kernel IR carries no [copysign]
     node, so [kernel_uses_copysign] alone would miss it and leave the softmath
     body referencing an undeclared [sarek_copysign]. *)
  if Sarek_ir_analysis.kernel_uses_copysign k || st.f64_needs_copysign then begin
    Buffer.add_string
      buf
      (Printf.sprintf
         "float %s(float x, float y) { return \
          uintBitsToFloat((floatBitsToUint(x) & 0x7FFFFFFFu) | \
          (floatBitsToUint(y) & 0x80000000u)); }\n\n"
         st.copysign_name) ;
    if Sarek_ir_analysis.kernel_uses_float64 k then
      Buffer.add_string
        buf
        (Printf.sprintf
           "double %s(double x, double y) { uvec2 ux = unpackDouble2x32(x); \
            uvec2 uy = unpackDouble2x32(y); ux.y = (ux.y & 0x7FFFFFFFu) | \
            (uy.y & 0x80000000u); return packDouble2x32(ux); }\n\n"
           st.copysign_name)
  end

(** Emit the [sarek_fmod] C-conformant [fmod] helper when the kernel uses
    [fmod].

    GLSL has no [fmod] builtin, and its [mod()] is floor-based (divisor-signed),
    so it cannot implement the truncated C [fmod] the intrinsic contracts for.
    The earlier single-pass [x - y * trunc(x / y)] was wrong two ways (both
    caught in review): (1) for an infinite divisor it gives [x - inf*trunc(0)] =
    [x - inf*0] = NaN, where C defines [fmod(x, ±inf) = x]; (2) for large [|x/y|]
    the quotient [x/y] loses integer precision, so [trunc] is wrong and the
    result can leave [0,|y|) — exactly why #252's PTX [emit_float_fmod] is an
    ITERATIVE reduction, not a single pass.

    This emits a C-conformant body instead:

    - domain guards, per C: NaN operand, [|x| = inf], or [y = 0] → NaN;
      [|y| = inf] (finite [x]) → [x]; [|x| < |y|] → [x];
    - otherwise an exact reduction by power-of-two scaling: scale [d = |y|] up by
      [×2] (exact) to the largest [|y|·2^k ≤ |x|], then walk it back down to
      [|y|] subtracting whenever [r ≥ d]. Every [×2]/[×0.5] is exact, and each
      subtraction runs with [d ≤ r < 2d] so it is exact by Sterbenz — the result
      is therefore bit-exact vs C [fmod] (stronger than the PTX path's
      correctly-rounded div/fma reduction). The two loops each run at most
      [exp(|x|) − exp(|y|)] ≤ ~277 (f32) / ~2098 (f64) iterations — bounded by
      the exponent span, so termination is guaranteed (the same bound argument as
      the PTX reduction, which shrinks [|r|] by the mantissa width per round).
      The dividend's sign (incl. [-0]) is restored with a bit-level copy.

    Two overloads are emitted, resolved by argument type at the call site (same
    scheme as {!gen_copysign_helper}):

    - [float]: always emitted when [fmod] is used. [isnan]/[isinf]/[floatBitsTo*]
      are core since GLSL 3.30/4.10, needing no extension.
    - [double]: emitted only when the kernel also uses float64. It uses the
      genDType [isnan]/[isinf] overloads and [un/packDouble2x32], all gated
      behind [GL_ARB_gpu_shader_fp64] (already emitted under the same
      [kernel_uses_float64] condition, as for {!gen_copysign_helper}).

    The helper name is this generation's [st.fmod_name] field (see
    {!compute_fmod_name} and {!type:state}), never a literal, so it cannot
    collide with a user param or helper identifier. *)
let gen_fmod_helper st buf (k : kernel) =
  if Sarek_ir_analysis.kernel_uses_intrinsic "fmod" k then begin
    Buffer.add_string
      buf
      (Printf.sprintf
         "float %s(float x, float y) {\n\
         \  float ay = abs(y);\n\
         \  if (isnan(x) || isnan(y) || isinf(x) || ay == 0.0) return \
          uintBitsToFloat(0x7fc00000u);\n\
         \  if (isinf(y)) return x;\n\
         \  float ax = abs(x);\n\
         \  if (ax < ay) return x;\n\
         \  float r = ax; float d = ay;\n\
         \  while (d <= 0.5 * r) d *= 2.0;\n\
         \  while (true) { if (r >= d) r -= d; if (d == ay) break; d *= 0.5; }\n\
         \  return uintBitsToFloat((floatBitsToUint(r) & 0x7fffffffu) | \
          (floatBitsToUint(x) & 0x80000000u));\n\
          }\n\n"
         st.fmod_name) ;
    if Sarek_ir_analysis.kernel_uses_float64 k then
      Buffer.add_string
        buf
        (Printf.sprintf
           "double %s(double x, double y) {\n\
           \  double ay = abs(y);\n\
           \  if (isnan(x) || isnan(y) || isinf(x) || ay == 0.0lf) return \
            packDouble2x32(uvec2(0u, 0x7ff80000u));\n\
           \  if (isinf(y)) return x;\n\
           \  double ax = abs(x);\n\
           \  if (ax < ay) return x;\n\
           \  double r = ax; double d = ay;\n\
           \  while (d <= 0.5lf * r) d *= 2.0lf;\n\
           \  while (true) { if (r >= d) r -= d; if (d == ay) break; d *= \
            0.5lf; }\n\
           \  uvec2 ur = unpackDouble2x32(r); uvec2 ux = unpackDouble2x32(x);\n\
           \  ur.y = (ur.y & 0x7fffffffu) | (ux.y & 0x80000000u);\n\
           \  return packDouble2x32(ur);\n\
            }\n\n"
           st.fmod_name)
  end

(** Resolve the software f64-transcendental helper family a kernel needs, as the
    triple [(f64_helpers, needs_int64, f64_needs_copysign)] that {!state} stores
    in the three same-named fields of the per-generation {!type:state}. Collects
    the [Float64] transcendental intrinsics the kernel invokes
    ({!Sarek_ir_analysis.kernel_float64_intrinsics}), maps each to its root
    helper(s) ({!f64_root_helpers}), and closes the set over softmath
    cross-calls (tan→sin/cos, pow→exp/log, log10→log, …). The retained order is
    [Sarek_ir_softmath.all_helpers]'s stable family order, so the emitted
    preamble is deterministic across runs. *)
let compute_f64_softmath (k : kernel) :
    Sarek_ir_types.helper_func list * bool * bool =
  let roots =
    List.concat_map
      (fun n -> Option.value ~default:[] (f64_root_helpers n))
      (Sarek_ir_analysis.kernel_float64_intrinsics k)
  in
  let needed : (string, unit) Hashtbl.t = Hashtbl.create 16 in
  let rec add name =
    if not (Hashtbl.mem needed name) then begin
      Hashtbl.replace needed name () ;
      match Sarek_ir_softmath.helper_by_name name with
      | Some hf -> List.iter add (Sarek_ir_softmath.callees hf)
      | None -> ()
    end
  in
  List.iter add roots ;
  let helpers =
    List.filter
      (fun (hf : helper_func) -> Hashtbl.mem needed hf.hf_name)
      (Sarek_ir_softmath.all_helpers ())
  in
  (* int64 is needed by any helper that manipulates the exponent/mantissa
     fields AND, independently of the helpers, by any non-finite Float64
     constant (emitted via int64BitsToDouble in gen_expr — GLSL has no inf/nan
     literal). Gating on both keeps a user-reachable [Float64.infinity] with no
     transcendental from emitting int64 ops without the extension. *)
  (* AND, third, by the user's own int64: [glsl_type_of_elttype] maps [TInt64]
     to "int64_t" at the correct width, but that spelling does not EXIST under
     plain #version 450. Before #141 the extension was gated on the two f64
     conditions above only, so a kernel over a plain `int64 vector` emitted

       layout(std430, ...) buffer Buffer_outv { int64_t outv[]; };

     with no #extension line, which glslangValidator rejects with
     "'' : syntax error, unexpected IDENTIFIER" — reproduced, exit 2. Loud
     rather than silent, so not the #141 narrowing class, but found by the same
     sweep and broken all the same. [kernel_uses Int64] is the general detector
     ([Sarek_ir_analysis.Int64], added with this fix); the two f64-specific
     conditions stay because a kernel can need int64 OPS without an int64 TYPE
     (the softmath helpers bit-cast a double, and int64BitsToDouble spells a
     non-finite f64 literal). *)
  let needs_int64 =
    List.exists Sarek_ir_softmath.uses_int64 helpers
    || Sarek_ir_analysis.kernel_uses_nonfinite_float64 k
    || Sarek_ir_analysis.kernel_uses Sarek_ir_analysis.Int64 k
  in
  let f64_needs_copysign =
    List.exists Sarek_ir_softmath.uses_copysign helpers
  in
  (helpers, needs_int64, f64_needs_copysign)

(** The per-generation {!type:state} for emitting [k]: the seven derived fields,
    plus a table for [helper_vec_param_indices] freshly allocated here, so no
    two calls share one. *)
let state (k : kernel) : state =
  let f64_helpers, needs_int64, f64_needs_copysign = compute_f64_softmath k in
  {
    variants = k.kern_variants;
    smod_name = compute_smod_name k;
    copysign_name = compute_copysign_name k;
    fmod_name = compute_fmod_name k;
    f64_helpers;
    needs_int64;
    f64_needs_copysign;
    helper_vec_param_indices = Hashtbl.create 16;
    byte_arrays = Sarek_ir_int8.byte_arrays k;
    float_int = Sarek_ir_float_int.of_kernel k;
  }

(** Emit the needed software f64-transcendental helpers ([st.f64_helpers]). The
    whole family is forward-declared first, so cross-calls resolve regardless of
    definition order, then the bodies are emitted via {!gen_helper_func} (which
    applies the same push-constant-macro [#undef]/[#define] guarding as user
    helpers). Emitted after [sarek_copysign] (which the bodies may call) and
    before user helpers (which may call these). *)
let gen_f64_softmath_helpers st ~pc_names ~len_names buf =
  match st.f64_helpers with
  | [] -> ()
  | helpers ->
      List.iter
        (fun (hf : helper_func) ->
          Buffer.add_string buf (glsl_type_of_elttype hf.hf_ret_type) ;
          Buffer.add_char buf ' ' ;
          Buffer.add_string buf (mangle_softmath_ident hf.hf_name) ;
          Buffer.add_char buf '(' ;
          List.iteri
            (fun i (v : var) ->
              if i > 0 then Buffer.add_string buf ", " ;
              Buffer.add_string buf (glsl_type_of_elttype v.var_type))
            hf.hf_params ;
          Buffer.add_string buf ");\n")
        helpers ;
      Buffer.add_char buf '\n' ;
      List.iter (gen_helper_func st ~pc_names ~len_names buf) helpers

(** The two macro-name sets a kernel's parameter list induces, as one value:
    [(pc_names, len_names)].

    {b One construction, deliberately.} {!gen_push_constants} emits a
    [#define <s> pc.<s>] for every scalar parameter and a
    [#define sarek_<v>_length pc.sarek_<v>_length] for every vector parameter;
    {!rename_pc_shadowing_locals} needs both sets to know which body locals
    those macros would rewrite. Both {!generate} and {!generate_with_types} need
    them, and until backlog-156's close-out each built them by its own copy of
    this [filter_map] pair. That is the same two-halves-one-concept shape
    {!glsl_array_length_name} exists to close, one level up: reverting either
    copy alone left the whole tree green while the other entry point emitted
    GLSL glslangValidator rejects with "unexpected DOT". So there is one
    construction and both entry points call it — the copies cannot drift because
    there are no copies.

    Note which entry point production uses: [Vulkan_plugin] calls
    {!generate_with_types}; {!generate} is reached only from the transpiler and
    the benchmark generator. A check that exercises only one of them is checking
    the other one's twin. *)
let param_macro_names params =
  let pc_names =
    List.filter_map
      (fun decl ->
        match decl with
        | DParam (v, _) -> (
            match v.var_type with
            | TVec _ -> None (* vectors don't get macros, only their length *)
            | _ -> Some (escape_glsl_name v.var_name))
        | _ -> None)
      params
  in
  let len_names =
    List.filter_map
      (fun decl ->
        match decl with
        | DParam (v, _) -> (
            match v.var_type with
            | TVec _ -> Some (glsl_array_length_name v.var_name)
            | _ -> None)
        | _ -> None)
      params
  in
  (pc_names, len_names)

(* GLSL f16 refusal. Like OpenCL's (#57 slice 2a) and unlike Metal's and
   WGSL's, this deliberately does NOT go through
   {!Sarek_ir_codegen.reject_feature}, and the divergence is the point.

   [reject_feature] composes "<backend>: float16 not yet supported (#57 slice
   2 — <hint>)". Both halves were false here, and #57 slice 2b measured them
   false rather than inferring it:

   - "not YET supported" describes a queue position. GLSL is not in the queue.
   - the old hint, "needs GL_EXT_shader_explicit_arithmetic_types_float16",
     named the wrong blocker: that extension compiles and runs on both local
     RADV devices, and enabling it changes nothing about why f16 is refused.

   The actual blocker, and the reason `precise` does not rescue it, is
   documented at length on the [TFloat16] arm of {!glsl_type_of_elttype}. The
   whole-kernel rationale for gating here as well (rather than relying on the
   per-element-type arm) lives once, at {!Sarek_ir_codegen.reject_feature}.

   Metal and WGSL keep the shared composer precisely so THEY still reword
   together: those two are genuinely unimplemented, and filing a measured,
   possibly-permanent refusal under the same heading would lose that
   distinction.

   Named [_kernel] to distinguish it from [Sarek_typer.reject_float16], which
   rejects an f16 OPERAND — a different concept at a different layer. *)
let reject_float16_kernel (k : kernel) : unit =
  if Sarek_ir_analysis.kernel_uses Sarek_ir_analysis.Float16 k then
    Codegen_error.raise_error
      (Codegen_error.unsupported_construct
         "f16"
         Sarek_ir_codegen.glsl_float16_refusal)

(** Generate GLSL record type definition - simple struct without tag *)
let gen_record_def buf (name, fields) =
  let mangled = mangle_name name in
  Buffer.add_string buf (Printf.sprintf "struct %s {\n" mangled) ;
  List.iter
    (fun (fname, ftype) ->
      Buffer.add_string buf "  " ;
      Buffer.add_string buf (glsl_type_of_elttype ftype) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf fname ;
      Buffer.add_string buf ";\n")
    fields ;
  Buffer.add_string buf "};\n\n"

(** Generate GLSL variant type definition *)
let gen_variant_def buf v =
  Sarek_ir_codegen.gen_variant_def_glsl
    ~type_of_elttype:glsl_type_of_elttype
    buf
    v

(** Generate GLSL source with custom type definitions.
    @param block Optional workgroup dimensions (x, y, z). Defaults to 256x1x1.
*)
let generate_with_types ?block ?(log : string -> unit = fun _ -> ())
    ~(types : (string * (string * elttype) list) list) (k : kernel) : string =
  reject_loop_counter_assignments k ;
  reject_float16_kernel k ;
  Sarek_ir_codegen.reject_int8_misuse
    ~raise_:(fun reason ->
      Codegen_error.raise_error
        (Codegen_error.unsupported_construct "int8" reason))
    ~backend:"Vulkan"
    k ;
  (* A local that redeclares a local, or is not an identifier; reserved words
     and parameter shadowing have the escapers of this backend. See
     Sarek_ir_names. *)
  let k = Sarek_ir_names.legalize_shader k in
  (* Inline vector-parameter helpers (buffers cannot be passed as GLSL function
     arguments — see Sarek_ir_inline_vec). *)
  let k = Sarek_ir_inline_vec.inline_vec_helpers ~backend:"Vulkan" k in
  (* An 8-bit local scalar becomes an int holding the narrowed value: GLSL has
     no implicit conversion between uint8_t/int8_t and int (Sarek_ir_int8). *)
  let k = Sarek_ir_int8.lower_scalars k in
  (* A [for] bound is evaluated once (Sarek_ir_for_bound), then unroll hints
     for small constant-trip loops (Sarek_ir_unroll). *)
  let k = Sarek_ir_for_bound.hoist k in
  let k = Sarek_ir_unroll.annotate ~generator:"glsl" k in
  (* Build this generation's state. Derived from [k] AFTER the vec-helper
     inlining above, which rewrites [kern_funcs] and so changes the identifier
     set the collision-safe helper names are chosen against. *)
  let st = state k in

  let buf = Buffer.create 1024 in
  let warp_calls = Sarek_ir_analysis.kernel_warp_calls k in
  Buffer.add_string
    buf
    (glsl_header
       ~kernel_name:k.kern_name
       ?block
       ~uses_float64:(Sarek_ir_analysis.kernel_uses_float64 k)
       ~uses_int64:st.needs_int64
       ~uses_coopmat:(Sarek_ir_analysis.kernel_has_coopmat_op k)
       ~uses_uint8:
         (Sarek_ir_analysis.kernel_uses Sarek_ir_analysis.Int8 k
         || Sarek_ir_analysis.kernel_uses Sarek_ir_analysis.Coopmat k)
       ~uses_loop_attributes:(kernel_has_unroll_loop k)
       ~warp_calls
       ()) ;

  (* Generate record (plain struct) and variant (struct with tag) definitions
     from ONE dependency-ordered pass: GLSL requires a struct type to be
     declared before the field that names it (backlog-203), and that holds for a
     record naming a variant just as much as for a record naming a record — two
     per-kind loops order neither direction of the cross edge (backlog-211). *)
  Sarek_ir_codegen.gen_type_decls
    ~emit_record:gen_record_def
    ~emit_variant:gen_variant_def
    ~tie_break:Sarek_ir_codegen.Records_first
    buf
    ~records:types
    ~variants:k.kern_variants ;

  (* Generate buffer bindings *)
  let binding_idx = ref 0 in
  List.iter
    (fun decl ->
      match decl with
      | DParam (v, _) -> (
          match v.var_type with
          | TVec elem_type ->
              gen_buffer_binding buf !binding_idx v elem_type ;
              incr binding_idx
          | _ -> ())
      | _ -> ())
    k.kern_params ;

  (* Generate push constants and collect scalar names for macro collision handling *)
  gen_push_constants buf k.kern_params ;
  (* Scalar-param macros and vector-length macros, from the single
     construction both entry points share (see [param_macro_names]). *)
  let pc_names, len_names = param_macro_names k.kern_params in

  (* Generate shared declarations at module scope (GLSL requirement) *)
  let shared_decls = collect_shared_decls k.kern_body in
  gen_shared_decls st buf shared_decls ;

  (* Emit the integer-remainder helper (before user helpers, which may call
     it) when the kernel uses [mod]. *)
  gen_smod_helper st buf k ;

  (* Emit the sign-copy helper (before user helpers, which may call it) when
     the kernel uses [copysign]. *)
  gen_copysign_helper st buf k ;

  (* Emit the C-fmod helper (before user helpers, which may call it) when the
     kernel uses [fmod]. *)
  gen_fmod_helper st buf k ;

  (* The saturating float -> integer functions (Sarek_ir_float_int) are spliced
     in here, once the body has said which it uses. *)
  Buffer.add_string buf (Sarek_ir_float_int.raw_comment st.float_int) ;
  let float_int_pos = Buffer.length buf in

  (* Emit the software f64-transcendental helper family (forward-declared,
     after copysign which they may call, before user helpers which may call
     them) when the kernel invokes a [Float64] transcendental. *)
  gen_f64_softmath_helpers st ~pc_names ~len_names buf ;

  (* Warp shuffle helpers (they read gl_SubgroupSize / gl_SubgroupInvocationID,
     which are visible in every function) *)
  Buffer.add_string buf (Sarek_ir_warp_text.helpers Glsl warp_calls) ;

  (* Generate helper functions *)
  List.iter (gen_helper_func st ~pc_names ~len_names buf) k.kern_funcs ;

  (* Generate main function. Alpha-rename any body local that shadows a scalar
     push-constant macro first (see rename_pc_shadowing_locals). *)
  Buffer.add_string buf "void main() {\n" ;
  gen_stmt
    st
    buf
    "  "
    (rename_pc_shadowing_locals
       ~pc_names
       ~len_names
       (Sarek_ir_codegen.fold_local_array_lengths k.kern_body)) ;
  Buffer.add_string buf "}\n" ;

  let shader = Buffer.contents buf in
  let shader =
    String.sub shader 0 float_int_pos
    ^ Sarek_ir_float_int.declarations Sarek_ir_float_int.Glsl st.float_int
    ^ String.sub shader float_int_pos (String.length shader - float_int_pos)
  in
  log (Printf.sprintf "[GLSL] Generated shader:\n%s" shader) ;
  shader

(** Generate complete GLSL source for a kernel.

    A special case of {!generate_with_types} with the kernel's OWN type
    declarations, which is the only thing every production caller ever passed:
    [~types] has exactly the type of the [kern_types] field
    ([Sarek_ir_types.kernel]), so the parameter was redundant with the record it
    travels in. This used to be a separate 30-80 line copy of the emit sequence
    that silently omitted record typedefs, variant typedefs and the kernel's
    variants — source referencing an undeclared struct, with no error.
    Delegating keeps one emit path per backend. *)
let generate ?block ?log (k : kernel) : string =
  generate_with_types ?block ?log ~types:k.kern_types k
