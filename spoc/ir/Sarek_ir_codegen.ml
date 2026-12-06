(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Sarek_ir_codegen - Shared code-generation helpers for GPU backends
 *
 * Hosts logic that was previously duplicated verbatim across the CUDA, OpenCL,
 * Metal, and Vulkan IR generators: type-name mangling and variant type emission.
 ******************************************************************************)

(** {1 Whole-kernel feature rejection}

    A backend that has not implemented a numeric width yet must refuse a kernel
    that uses it, at the [generate] entry point, rather than rely on its
    per-element-type match arms firing somewhere downstream. Those arms only run
    when the emitter actually asks for a type string, and several positions
    never do: PTX validated aggregate vector element types through a [| _ -> ()]
    fall-through and never inspected [hf_ret_type], so an f16 vector parameter
    the body did not read, or an f16 helper return type, produced a complete,
    valid, silently-wrong module with no diagnostic at all.
    {!Sarek_ir_analysis.kernel_uses} is the choke point that closes the whole
    class: it folds params, locals, body, helper params AND return types, and
    record and variant field types.

    This is THE place the next width gets wired in. Adding bf16 should be a
    constructor in {!Sarek_ir_analysis.feature} plus one partial application per
    backend — not another copy of this explanation.

    [raise_] is a parameter because each backend raises through its own error
    functor ([Sarek_backend_error.Backend_error.Make], which stamps the backend
    tag) and [spoc/ir] deliberately has no backend dependencies. It receives the
    composed reason string. Backends whose deferral has no actionable hint (e.g.
    Metal, where the arm is a one-liner once it can be tested) omit [?hint].

    Intended use, once per backend, partially applied so the [generate] entries
    stay one-liners:
    {[
      let reject_float16_kernel =
        Sarek_ir_codegen.reject_feature
          ~raise_:(fun reason ->
            Codegen_error.raise_error
              (Codegen_error.unsupported_construct "f16" reason))
          ~backend:"WGSL"
          ~hint:"needs a module-top `enable f16;` directive"
          Sarek_ir_analysis.Float16
    ]}

    {b Only for backends that are genuinely unimplemented.} The composed
    sentence says "not YET supported", which is a claim about a queue position,
    and the hint names what is missing. Two backends have left this composer
    because both halves became false for them — OpenCL in #57 slice 2a and GLSL
    in slice 2b — and each now raises its own diagnostic naming a {e measured}
    blocker (see [Sarek_ir_opencl.reject_float16_kernel] and
    [Sarek_ir_glsl.reject_float16_kernel]). The example above deliberately uses
    WGSL rather than OpenCL for that reason. If you are about to add a backend
    here, check that "not yet supported" is true of it. *)
let reject_feature ~raise_ ~backend ?hint (feature : Sarek_ir_analysis.feature)
    (k : Sarek_ir_types.kernel) : unit =
  if Sarek_ir_analysis.kernel_uses feature k then
    let detail = match hint with None -> "" | Some h -> " — " ^ h in
    raise_
      (Printf.sprintf
         "%s: %s not yet supported (#57 slice 2%s)"
         backend
         (Sarek_ir_analysis.feature_name feature)
         detail)

(** Refuse a kernel that uses an 8-bit type outside the positions
    {!Sarek_ir_int8} supports (a scalar binder, a record field, a private array,
    an ambiguous array name). One choke point for every backend, so the same
    kernel is refused with the same sentence everywhere and the interpreter
    (which raises the same {!Sarek_ir_int8.refusal}) cannot accept what a
    backend refuses. *)
let reject_int8_misuse ~raise_ ~backend (k : Sarek_ir_types.kernel) : unit =
  match Sarek_ir_int8.refusal k with
  | None -> ()
  | Some why -> raise_ (Printf.sprintf "%s: %s" backend why)

(** Reject assignments to [SFor] variables at every backend's public generation
    boundary. The validator is shared with the Interpreter; this helper only
    composes the backend label and forwards its structured error through the
    backend's own error type. *)
let reject_loop_counter_assignments ~raise_ ~backend (k : Sarek_ir_types.kernel)
    : unit =
  match Sarek_ir_validate.validate_kernel k with
  | Ok () -> ()
  | Error error ->
      raise_
        (Printf.sprintf
           "%s: %s"
           backend
           (Sarek_ir_validate.error_message ~kernel_name:k.kern_name error))

(** {1 Measured f16 refusals (#57 slices 2a/2b, single-sourced by #138)}

    Two backends left {!reject_feature} because "not yet supported" was false of
    them: their refusal is a MEASUREMENT, not a queue position. Each is refused
    in two places — the per-element-type arm of [<backend>_type_of_elttype] and
    the whole-kernel [reject_float16_kernel] — and each sentence used to be
    written out at both sites.

    That is not a DRY nit. The sentence carries the number that justifies the
    refusal, and the two OpenCL copies had already drifted apart before this
    constant existed: one opened "float16 is not supported — not because the
    codegen is missing", the other "float16 is refused by measurement, not
    pending implementation", and only the second was the wording the docs and
    the goldens cite. Two copies of a measured claim become two claims.

    Single-sourcing also fixes the direction that matters next: when Mesa stops
    fusing and one of these refusals is lifted, one constant makes every
    remaining reference to it obviously stale. Duplicates just rot.

    The verbatim expectations in
    sarek/tests/codegen_golden/test_cuda_f16_golden.ml are NOT a third copy in
    that sense — they are the golden, deliberately spelled out so that
    re-folding a backend into the shared composer breaks a test rather than
    passing silently, and one case there asserts both sites of each backend
    agree. *)

(* Measured 2026-07-26 on RX 7900 XTX (navi31) AND the integrated Raphael iGPU
   (gfx1036), rusticl/radeonsi. Reproducer:
   tools/probes/opencl_f16_contraction_probe.c. Full table and method:
   docs/fp-contraction-policy.md, "OpenCL / rusticl (f16 narrowing)". The long
   rationale — why the codegen is NOT what is missing, and which barriers were
   measured not to work — lives on the [TFloat16] arm of
   [Sarek_ir_opencl.opencl_type_of_elttype]. *)
let opencl_float16_refusal =
  "OpenCL: float16 is refused by measurement, not pending implementation — \
   rusticl/radeonsi fuses the f32 multiply into the f32->f16 narrowing, so \
   620/63488 binary16 inputs disagree with the interpreter, and no affordable \
   barrier exists on this path. See docs/fp-contraction-policy.md (#57 slice \
   2a)."

(* Measured 2026-07-26 on RX 7900 XTX (RADV NAVI31) AND the integrated Raphael
   iGPU (RADV RAPHAEL_MENDOCINO), Mesa 26.1.4-arch3.1, Vulkan 1.4.354; both
   devices report identical counts, and the two-narrowing shape fails worse
   (5075/63488). Gate: sarek-vulkan/test/test_vulkan_f16_tripwire.ml. Full
   table, ISA and method: docs/fp-contraction-policy.md, "Vulkan / RADV (f16
   narrowing)". Rationale, and why `precise` does not rescue it, on the
   [TFloat16] arm of [Sarek_ir_glsl.glsl_type_of_elttype]. *)
let glsl_float16_refusal =
  "GLSL: float16 is refused by measurement, not pending implementation — \
   RADV's ACO backend absorbs the f32->f16 narrowing into the arithmetic that \
   feeds it, so 2912/63488 binary16 inputs disagree with the interpreter on a \
   single narrowing, and `precise` does not prevent it. See \
   docs/fp-contraction-policy.md (#57 slice 2b)."

(** {1 The [%native] refusal, shared by all five source backends}

    A [SNative] node carries a closure that produces device source for a named
    target. The five source generators have no target to name: they are reached
    through [Sarek_transpile.of_source], through each backend plugin's
    [generate_source], and directly via each backend's [generate]/
    [generate_with_types] — the golden tests and the backend unit tests call
    those entry points straight, bypassing both of the above — and none of these
    callers supplies one. Before backlog-185/200 the tag came from a
    module-level ref that {!Sarek_transpile} wrote as a side effect of an
    unrelated generation — which is the bug this work removes, not a mechanism
    to preserve.

    So the five disagreed about a construct none of them could actually serve.
    GLSL and WGSL emitted [/* native code not supported in <lang> */] and
    CONTINUED — a shader missing the operation the kernel asked for, with no
    diagnostic. CUDA, OpenCL and Metal branched on that ref instead: they raised
    while it held [None] and otherwise emitted with whatever it held. So "they
    raised" is only half true. It took two calls to reach the other half,
    because [Sarek_transpile.of_source] rejects [%native] in the frontend before
    codegen and so never reaches these arms itself: an earlier transpile of some
    other kernel to leave the tag, then a direct [generate] on a [%native] one
    to read it. And because [set_framework] wrote the same name into the CUDA,
    OpenCL, Metal and WGSL refs whichever backend was asked for, the tag it then
    emitted under was that earlier call's backend — which need not be its own.
    One refusal replaces all five.

    Deliberately NOT shared with PTX: [Sarek_ir_ptx_stmt] passes the closure its
    own ["PTX"] tag and emits the result, which is a real path and stays.

    Written for the person who hit it. It names no parameter, no backlog item
    and no function they cannot call — the previous CUDA/OpenCL/Metal wording
    ("pass ~framework to generate/generate_with_types") named a real argument
    accurately and was still useless, because no reachable caller passes it. *)
let native_block_refusal =
  "a [%native] block cannot be emitted as device source here. Inline native \
   code is an opaque string this generator can neither translate nor check, \
   and it is written for one specific target — which this path has no way to \
   identify. The PTX backend can serve it directly, since it always knows its \
   own target and passes it to the closure; the five source generators cannot. \
   Express the operation in Sarek so it can be generated for every backend."

(** Why [create_array n Global] is refused by the source generators. The PPX
    already rejects it; this is the backstop for IR built by hand, which these
    generators used to turn silently into a per-thread private array. *)
let global_array_refusal =
  "create_array with the Global memory space cannot be declared in a kernel \
   body: device memory is allocated by the host. Pass the buffer in as a \
   kernel vector parameter."

(** Replace [EArrayLen a] by the literal extent when [a] is bound by an
    enclosing [SLet (a, EArrayCreate (_, EConst (CInt32 n), _), _)].

    Only vector PARAMETERS have a length symbol ([sarek_a_length] /
    [params.sarek_a_length]); a created array's extent is its (constant, PPX
    enforced) size, so the symbol would name something no emitter declares. A
    rebinding of the same name by any other binder ends the mapping. *)
let fold_local_array_lengths (body : Sarek_ir_types.stmt) : Sarek_ir_types.stmt
    =
  let open Sarek_ir_types in
  let module SM = Map.Make (String) in
  let rec ex env e =
    match e with
    | EConst _ | EVar _ -> e
    | EArrayLen n -> (
        match SM.find_opt n env with
        | Some len -> EConst (CInt32 len)
        | None -> e)
    | EBinop (op, a, b) -> EBinop (op, ex env a, ex env b)
    | EUnop (op, a) -> EUnop (op, ex env a)
    | EArrayRead (a, i) -> EArrayRead (a, ex env i)
    | EArrayReadExpr (b, i) -> EArrayReadExpr (ex env b, ex env i)
    | ERecordField (r, f) -> ERecordField (ex env r, f)
    | EIntrinsic (ns, n, args) -> EIntrinsic (ns, n, List.map (ex env) args)
    | ECast (t, a) -> ECast (t, ex env a)
    | ETuple es -> ETuple (List.map (ex env) es)
    | EApp (f, args) -> EApp (ex env f, List.map (ex env) args)
    | ERecord (n, fs) -> ERecord (n, List.map (fun (k, v) -> (k, ex env v)) fs)
    | EVariant (t, c, args) -> EVariant (t, c, List.map (ex env) args)
    | EArrayCreate (t, sz, m) -> EArrayCreate (t, ex env sz, m)
    | EIf (c, t, f) -> EIf (ex env c, ex env t, ex env f)
    | EMatch (sc, cases) ->
        EMatch (ex env sc, List.map (fun (p, b) -> (p, ex env b)) cases)
  in
  let rec lv env = function
    | LVar _ as l -> l
    | LArrayElem (a, i) -> LArrayElem (a, ex env i)
    | LArrayElemExpr (b, i) -> LArrayElemExpr (ex env b, ex env i)
    | LRecordField (l, f) -> LRecordField (lv env l, f)
  in
  let rec st env s =
    match s with
    | SAssign (l, e) -> SAssign (lv env l, ex env e)
    | SSeq ss -> SSeq (List.map (st env) ss)
    | SIf (c, t, eo) -> SIf (ex env c, st env t, Option.map (st env) eo)
    | SWhile (c, b) -> SWhile (ex env c, st env b)
    | SFor (v, lo, hi, dir, b) ->
        SFor (v, ex env lo, ex env hi, dir, st (SM.remove v.var_name env) b)
    | SMatch (e, cases) ->
        SMatch (ex env e, List.map (fun (p, b) -> (p, st env b)) cases)
    | SReturn e -> SReturn (ex env e)
    | SExpr e -> SExpr (ex env e)
    | SLet (v, (EArrayCreate (_, EConst (CInt32 n), _) as e), b) ->
        SLet (v, e, st (SM.add v.var_name n env) b)
    | SLet (v, e, b) -> SLet (v, ex env e, st (SM.remove v.var_name env) b)
    | SLetMut (v, e, b) -> SLetMut (v, ex env e, st (SM.remove v.var_name env) b)
    | SPragma (ss, b) -> SPragma (ss, st env b)
    | SBlock b -> SBlock (st env b)
    | SCoopmat (CM_load r) ->
        SCoopmat
          (CM_load {r with index = ex env r.index; stride = ex env r.stride})
    | SCoopmat (CM_store r) ->
        SCoopmat
          (CM_store {r with index = ex env r.index; stride = ex env r.stride})
    | SCoopmat (CM_scale_add _ as op) ->
        SCoopmat (Sarek_coopmat_scale.map_exprs (ex env) op)
    | (SBarrier | SWarpBarrier | SMemFence | SEmpty | SNative _ | SCoopmat _) as
      s ->
        s
  in
  st SM.empty body

(** Mangle OCaml type name to valid C/GLSL identifier (e.g., "Module.point" ->
    "Module_point") *)
let mangle_name name = String.map (fun c -> if c = '.' then '_' else c) name

(** Alpha-rename kernel-body binders whose name collides with a backend-reserved
    identifier, so a colliding local no longer aliases a param/macro.

    Backends expose scalar params to the body through a mechanism that keys on
    the {e name} (a GLSL [#define] macro, or WGSL's [gen_expr] check against the
    scalar-param-name list its per-generation state carries); a local binder
    sharing that name is silently captured — the GLSL macro rewrites the
    declared identifier to [pc....] (a syntax error), and WGSL redirects every
    read to the uniform. This pass rewrites each colliding binder (and its
    in-scope references) to a fresh name that the exposing mechanism never
    touches. Initializers, evaluated in the outer scope, still expand to the
    param, so semantics are preserved.

    Covered binder forms: [SLet], [SLetMut], [SFor], and match pattern binders
    (both [SMatch] and [EMatch]). It is a no-op unless a binder genuinely
    shadows — collision-free kernels are byte-identical.

    Backend-specific inputs, and only these, are parameters:
    - [collides name]: whether [name] (as written in the IR, before any escape)
      is a reserved identifier for this backend. GLSL escapes then checks its
      scalar-macro and vector-[_len]-macro sets; WGSL checks the raw
      scalar-param set (it has no [_len] macro).
    - [fresh_name orig n]: mint the [n]-th shadow name for original binder
      [orig] ([n] is 1-based, incremented once per colliding binder). GLSL uses
      [sarek_pc_shadow_<esc>_<n>], WGSL uses [sarek_scalar_shadow_<esc>_<n>].

    The per-call counter starts at 0 and is threaded internally, so each
    invocation (one per kernel) numbers shadows from 1 — matching the backends'
    former reset-then-generate discipline exactly. *)
let rename_shadowing_locals ~collides ~fresh_name body =
  let open Sarek_ir_types in
  let module SM = Map.Make (String) in
  let counter = ref 0 in
  let mint orig =
    incr counter ;
    fresh_name orig !counter
  in
  let ren env name =
    match SM.find_opt name env with Some n -> n | None -> name
  in
  (* Rebind a match pattern's binders: rename each that collides with a reserved
     identifier to a fresh name — used both in the destructuring declaration
     emitted by [gen_match_pattern] and in case-body references (via [env]) — and
     drop any same-named outer mapping for non-colliding binders (they shadow
     it). *)
  let bind_pattern env = function
    | PWild -> (PWild, env)
    | PConstr (cname, names) ->
        let env, names =
          List.fold_left_map
            (fun env name ->
              if collides name then
                let nn = mint name in
                (SM.add name nn env, nn)
              else (SM.remove name env, name))
            env
            names
        in
        (PConstr (cname, names), env)
  in
  let rec re_expr env e =
    match e with
    | EConst _ -> e
    | EVar v -> EVar {v with var_name = ren env v.var_name}
    | EBinop (op, a, b) -> EBinop (op, re_expr env a, re_expr env b)
    | EUnop (op, a) -> EUnop (op, re_expr env a)
    | EArrayRead (arr, i) -> EArrayRead (ren env arr, re_expr env i)
    | EArrayReadExpr (b, i) -> EArrayReadExpr (re_expr env b, re_expr env i)
    | ERecordField (e, f) -> ERecordField (re_expr env e, f)
    | EIntrinsic (ns, n, args) -> EIntrinsic (ns, n, List.map (re_expr env) args)
    | ECast (t, e) -> ECast (t, re_expr env e)
    | ETuple es -> ETuple (List.map (re_expr env) es)
    | EApp (f, args) -> EApp (re_expr env f, List.map (re_expr env) args)
    | ERecord (n, fs) ->
        ERecord (n, List.map (fun (k, v) -> (k, re_expr env v)) fs)
    | EVariant (t, c, args) -> EVariant (t, c, List.map (re_expr env) args)
    | EArrayLen n -> EArrayLen (ren env n)
    | EArrayCreate (t, s, m) -> EArrayCreate (t, re_expr env s, m)
    | EIf (c, t, e) -> EIf (re_expr env c, re_expr env t, re_expr env e)
    | EMatch (s, cases) ->
        (* Rebind pattern binders before each case body (mirrors [SMatch]): a
           binder shadowing a reserved identifier is renamed and its body refs
           follow, otherwise an outer mapping would wrongly substitute them. *)
        EMatch
          ( re_expr env s,
            List.map
              (fun (p, b) ->
                let p, env = bind_pattern env p in
                (p, re_expr env b))
              cases )
  in
  let rec re_lvalue env lv =
    match lv with
    | LVar v -> LVar {v with var_name = ren env v.var_name}
    | LArrayElem (arr, i) -> LArrayElem (ren env arr, re_expr env i)
    | LArrayElemExpr (b, i) -> LArrayElemExpr (re_expr env b, re_expr env i)
    | LRecordField (lv, f) -> LRecordField (re_lvalue env lv, f)
  in
  (* Bind a local: rename it when it collides with a reserved identifier;
     otherwise drop any same-named outer mapping (this fresh local shadows it). *)
  let bind env (v : var) =
    if collides v.var_name then
      let nn = mint v.var_name in
      ({v with var_name = nn}, SM.add v.var_name nn env)
    else (v, SM.remove v.var_name env)
  in
  let rec re_stmt env s =
    match s with
    | SAssign (lv, e) -> SAssign (re_lvalue env lv, re_expr env e)
    | SSeq ss -> SSeq (List.map (re_stmt env) ss)
    | SIf (c, t, eo) ->
        SIf (re_expr env c, re_stmt env t, Option.map (re_stmt env) eo)
    | SWhile (c, b) -> SWhile (re_expr env c, re_stmt env b)
    | SFor (v, lo, hi, dir, b) ->
        let lo = re_expr env lo and hi = re_expr env hi in
        let v', env' = bind env v in
        SFor (v', lo, hi, dir, re_stmt env' b)
    | SMatch (e, cases) ->
        SMatch
          ( re_expr env e,
            List.map
              (fun (p, b) ->
                let p, env = bind_pattern env p in
                (p, re_stmt env b))
              cases )
    | SReturn e -> SReturn (re_expr env e)
    | (SBarrier | SWarpBarrier | SMemFence | SEmpty) as s -> s
    | SExpr e -> SExpr (re_expr env e)
    | SLet (v, e, body) ->
        let e = re_expr env e in
        let v', env' = bind env v in
        SLet (v', e, re_stmt env' body)
    | SLetMut (v, e, body) ->
        let e = re_expr env e in
        let v', env' = bind env v in
        SLetMut (v', e, re_stmt env' body)
    | SPragma (ss, b) -> SPragma (ss, re_stmt env b)
    | SBlock b -> SBlock (re_stmt env b)
    | SNative _ as s -> s
    | SCoopmat op ->
        (* Fragment names are NOT [var]s and are not in [env], so they are not
           renamed. Only the index and stride EXPRESSIONS can mention a renamed
           variable, and they are rewritten. Renaming a fragment here would be
           wrong in the direction that matters: [env] maps variable names, and a
           fragment that happened to share a name with a shadowed variable would
           be silently redirected. *)
        SCoopmat
          (match op with
          | CM_decl _ -> op
          | CM_load r ->
              CM_load
                {
                  r with
                  index = re_expr env r.index;
                  stride = re_expr env r.stride;
                }
          | CM_store r ->
              CM_store
                {
                  r with
                  index = re_expr env r.index;
                  stride = re_expr env r.stride;
                }
          | CM_muladd _ -> op
          | CM_scale_add _ -> Sarek_coopmat_scale.map_exprs (re_expr env) op)
  in
  re_stmt SM.empty body

(** {1 Match-expression payload bindings}

    A match STATEMENT ([SMatch]) lowers to a [switch] whose arms are blocks, so
    each backend's [gen_match_pattern] opens the arm with real destructuring
    declarations ([T r = <scrut>.data.C_v;]). A match EXPRESSION ([EMatch]) has
    no such place: every backend lowers it to a nested ternary / [select()],
    which is an expression, and C has no declaration in expression position.

    Every backend therefore used to emit the case body with its payload binders
    left dangling, i.e. [(<scrut>.tag == C) ? (r * r) : ...] with no [r] in
    scope. On the shader backends that is a device-compiler error; on the
    C-family backends it is SILENT-WRONG whenever an unrelated variable of the
    same name happens to be in scope — the kernel computes with a stale value
    and returns a plausible wrong answer, with no diagnostic anywhere (#75).

    Expression position admits exactly one binding mechanism: SUBSTITUTING each
    binder by the payload read. {!payload_layout} is the single description of
    where a payload lives, and it feeds BOTH this substitution and each
    backend's [SMatch] declaration ({!payload_suffix}), so the two paths cannot
    drift apart (#94) — they are the same function, not two spellings that
    happen to agree. *)

(** Where a constructor's payloads live inside the emitted variant value. The
    backends genuinely differ, and an earlier version of this code assumed they
    did not: WGSL flattens a multi-payload constructor into INDEXED SIBLING
    fields ([C_v_0], [C_v_1]), while the C family and GLSL nest ([C_v._0]).
    Emitting the nested spelling for WGSL produces
    ["invalid field accessor 'C_v'"] from naga. Keep the three side by side so
    the next backend has to state which one it is. *)
type payload_layout = {
  union : string option;
      (** Member the payloads sit under ([Some "data"] for the C-family tagged
          union, [None] where they are fields of the variant struct itself). *)
  indexed : bool;
      (** [true] when payload [i] of a multi-payload constructor is the sibling
          field [<C>_v_<i>]; [false] when it is [<C>_v._<i>]. *)
}

(** CUDA / OpenCL / Metal: [<scrut>.data.<C>_v] and [<scrut>.data.<C>_v._<i>].
    The three emit byte-identical variant preambles. *)
let c_family_payload_layout = {union = Some "data"; indexed = false}

(** GLSL: no union (payloads are struct fields), multi-payload hoisted to a
    named nested struct — [<scrut>.<C>_v._<i>]. See {!gen_variant_def_glsl}. *)
let glsl_payload_layout = {union = None; indexed = false}

(** WGSL: no union AND no nested struct — payload [i] is its own top-level field
    [<C>_v_<i>], as declared by the WGSL variant emitter. *)
let wgsl_payload_layout = {union = None; indexed = true}

(** Field chain from a scrutinee value down to payload [i] of constructor
    [cname], whose pattern binds [arity] names. A one-payload constructor is
    always [<C>_v] regardless of layout. *)
let payload_fields layout ~cname ~arity i =
  let leaf =
    if arity <= 1 then [cname ^ "_v"]
    else if layout.indexed then [Printf.sprintf "%s_v_%d" cname i]
    else [cname ^ "_v"; Printf.sprintf "_%d" i]
  in
  match layout.union with None -> leaf | Some u -> u :: leaf

(** The payload chain as a source suffix ([".data.C_v._0"]) to append to an
    already-rendered scrutinee. This is what the [SMatch] declaration path
    emits; {!subst_ematch_payloads} builds the same chain as an expression. *)
let payload_suffix layout ~cname ~arity i =
  String.concat
    ""
    (List.map (fun f -> "." ^ f) (payload_fields layout ~cname ~arity i))

(** The payload chain as an IR projection off [scrut]. *)
let payload_access layout ~cname ~arity i scrut =
  List.fold_left
    (fun e f -> Sarek_ir_types.ERecordField (e, f))
    scrut
    (payload_fields layout ~cname ~arity i)

(** [true] iff some case of a match expression binds at least one name, i.e. iff
    {!subst_ematch_payloads} would change anything. Backends use it as the guard
    on the rewrite arm; the rewrite clears the binder lists THROUGHOUT the
    subtree, so the guard is false on every node of the result and the rewrite
    neither loops nor runs twice. *)
let ematch_binds_payload (cases : (Sarek_ir_types.pattern * 'a) list) =
  let open Sarek_ir_types in
  List.exists (function PConstr (_, _ :: _), _ -> true | _ -> false) cases

(** [subst_ematch_payloads ~layout ~raise_ scrutinee cases] replaces every
    payload binder in [cases] — and in every match expression NESTED inside them
    — by the corresponding payload read, and clears the binder lists (backends
    only need the constructor name, for the tag test).

    WHY ONE PASS OVER THE WHOLE SUBTREE, and not one per node as the backend
    walks down. Substitution injects a term built from the OUTER scrutinee, and
    that term has free variables. If an inner match were rewritten by a separate
    later call, its own binders would be substituted into those injected
    variables and capture them. That is not hypothetical: with

    {[
      match if tid < n then Circle src.(tid) else Square 99. with
      | Circle r -> ( match p with Pick tid -> r | NoPick -> 0.)
      | Square q -> q
    ]}

    the inner binder [tid] captured the [tid] inside the injected scrutinee and
    the kernel read [src[p.data.Pick_v]] where the source says [src.(tid)] —
    compiling cleanly and returning wrong numbers on all four GPU paths while
    the CPU oracles disagreed. Rewriting the entire subtree in one traversal
    binds each binder exactly once, in its own scope: a replacement term is
    installed at a leaf and never revisited.

    [layout] says where payloads live (see {!payload_layout}); it is shared with
    the [SMatch] declaration path.

    Capture-avoidance covers both directions: an inner binder shadows an outer
    mapping (dropped from the environment), and an inner binder never rewrites
    an outer replacement term (never traversed again).

    The variable pattern [match e with x -> ...], which the PPX lowers to
    [PConstr ("", [x])], binds the whole scrutinee rather than a payload, so [x]
    is substituted by [scrutinee] itself.

    [raise_] reports a binder shape that has no lowering, and must not return
    (it exists because each backend raises through its own error functor and
    [spoc/ir] deliberately has no backend dependencies — same convention as
    {!reject_feature}). Two shapes qualify, both requiring a vector-typed
    payload and so unreachable from the current DSL, whose variant payloads are
    scalars: [EArrayLen] of a binder (a payload has no companion
    [sarek_<name>_length] argument) and [EArrayRead] of a binder. #73's guard
    covered both; they are refused rather than assumed away.

    SCRUTINEE DUPLICATION. [scrutinee] is re-emitted once per substituted
    occurrence, on top of the once-per-case the tag test already did, and this
    nests multiplicatively. It is not free: it costs code size and register
    pressure, and it is only SEMANTICALLY safe because the expressions Sarek
    lowers into a match scrutinee are pure. That is a property of the lowering,
    NOT of the [expr] type — [EIntrinsic] covers the atomics, which are
    side-effecting expressions — so a scrutinee containing an atomic is refused
    through [raise_] rather than silently executed several times. *)
let subst_ematch_payloads ~(layout : payload_layout) ~(raise_ : string -> unit)
    (scrutinee : Sarek_ir_types.expr)
    (cases : (Sarek_ir_types.pattern * Sarek_ir_types.expr) list) :
    (Sarek_ir_types.pattern * Sarek_ir_types.expr) list =
  let open Sarek_ir_types in
  let module SM = Map.Make (String) in
  (* [raise_] must not return; the backstop turns a backend that forgets to
     raise into a loud failure rather than silently-wrong output. *)
  let fail msg =
    raise_ msg ;
    failwith ("Sarek_ir_codegen.subst_ematch_payloads: " ^ msg)
  in
  (* An atomic intrinsic in the scrutinee would be executed once per emitted
     copy. Refuse rather than duplicate a side effect. *)
  let rec has_atomic e =
    let starts_with_atomic n =
      String.length n >= 6 && String.sub n 0 6 = "atomic"
    in
    match e with
    | EIntrinsic (_, name, args) ->
        starts_with_atomic name || List.exists has_atomic args
    | EConst _ | EVar _ | EArrayLen _ -> false
    | EUnop (_, a) | ECast (_, a) | ERecordField (a, _) -> has_atomic a
    | EBinop (_, a, b) | EArrayReadExpr (a, b) -> has_atomic a || has_atomic b
    | EArrayRead (_, i) -> has_atomic i
    | EArrayCreate (_, s, _) -> has_atomic s
    | ETuple es | EVariant (_, _, es) -> List.exists has_atomic es
    | EApp (f, args) -> has_atomic f || List.exists has_atomic args
    | ERecord (_, fs) -> List.exists (fun (_, v) -> has_atomic v) fs
    | EIf (c, t, f) -> has_atomic c || has_atomic t || has_atomic f
    | EMatch (s, cs) ->
        has_atomic s || List.exists (fun (_, b) -> has_atomic b) cs
  in
  let rec rewrite env e =
    match e with
    | EConst _ -> e
    | EVar v -> (
        match SM.find_opt v.var_name env with Some r -> r | None -> e)
    | EBinop (op, a, b) -> EBinop (op, rewrite env a, rewrite env b)
    | EUnop (op, a) -> EUnop (op, rewrite env a)
    | EArrayRead (arr, i) ->
        if SM.mem arr env then
          fail
            (Printf.sprintf
               "the match arm indexes into its payload binder %S; a \
                vector-typed constructor payload has no lowering in expression \
                position"
               arr)
        else EArrayRead (arr, rewrite env i)
    | EArrayLen n ->
        if SM.mem n env then
          fail
            (Printf.sprintf
               "the match arm takes the length of its payload binder %S; a \
                payload carries no companion sarek_%s_length argument"
               n
               n)
        else e
    | EArrayReadExpr (b, i) -> EArrayReadExpr (rewrite env b, rewrite env i)
    | ERecordField (e, f) -> ERecordField (rewrite env e, f)
    | EIntrinsic (ns, n, args) -> EIntrinsic (ns, n, List.map (rewrite env) args)
    | ECast (t, e) -> ECast (t, rewrite env e)
    | ETuple es -> ETuple (List.map (rewrite env) es)
    | EApp (f, args) -> EApp (rewrite env f, List.map (rewrite env) args)
    | ERecord (n, fs) ->
        ERecord (n, List.map (fun (k, x) -> (k, rewrite env x)) fs)
    | EVariant (t, c, args) -> EVariant (t, c, List.map (rewrite env) args)
    | EArrayCreate (t, s, m) -> EArrayCreate (t, rewrite env s, m)
    | EIf (c, t, f) -> EIf (rewrite env c, rewrite env t, rewrite env f)
    | EMatch (s, cs) ->
        (* Bind the inner match HERE, against its own (already rewritten)
           scrutinee. Deferring it to a later per-node call is what allowed
           inner binders to capture outer replacement terms. *)
        let s = rewrite env s in
        EMatch (s, List.map (bind_case env s) cs)
  and bind_case env scrut (pat, body) =
    match pat with
    | PWild | PConstr (_, []) -> (pat, rewrite env body)
    | PConstr ("", [x]) ->
        (* [match e with x -> ..]: the whole scrutinee, not a payload. *)
        (PConstr ("", []), rewrite (SM.add x scrut env) body)
    | PConstr (cname, names) ->
        if has_atomic scrut then
          fail
            "the match scrutinee performs an atomic operation, which binding a \
             payload would duplicate (the lowering re-emits the scrutinee per \
             use)"
        else
          let arity = List.length names in
          let env, _ =
            List.fold_left
              (fun (env, i) n ->
                (* [_] is the throwaway binder: never referenced, and mapping it
                   would rewrite an unrelated identifier if one existed. It
                   still SHADOWS, so drop any outer mapping. *)
                let env =
                  if n = "_" then SM.remove n env
                  else
                    SM.add n (payload_access layout ~cname ~arity i scrut) env
                in
                (env, i + 1))
              (env, 0)
              names
          in
          (PConstr (cname, []), rewrite env body)
  in
  List.map (bind_case SM.empty scrutinee) cases

(** Emit a C/MSL tagged-union variant type (enum + typedef struct + union +
    inline constructors). [type_of_elttype] and [constructor_prefix] are the
    only backend-specific inputs. *)
let gen_variant_def ~type_of_elttype ~constructor_prefix buf (name, constrs) =
  let mangled = mangle_name name in
  (* Enum for tags - use simple names for switch case labels *)
  Buffer.add_string buf "enum { " ;
  List.iteri
    (fun i (cname, _) ->
      if i > 0 then Buffer.add_string buf ", " ;
      Buffer.add_string buf cname ;
      Buffer.add_string buf " = " ;
      Buffer.add_string buf (string_of_int i))
    constrs ;
  Buffer.add_string buf " };\n" ;
  (* Struct with tag and union *)
  Buffer.add_string buf "typedef struct {\n  int tag;\n" ;
  (* Generate union if any constructor has payload *)
  let has_payload = List.exists (fun (_, args) -> args <> []) constrs in
  if has_payload then begin
    Buffer.add_string buf "  union {\n" ;
    List.iter
      (fun (cname, args) ->
        match args with
        | [] -> () (* No payload for this constructor *)
        | [ty] ->
            Buffer.add_string buf "    " ;
            Buffer.add_string buf (type_of_elttype ty) ;
            Buffer.add_string buf (" " ^ cname ^ "_v;\n")
        | _ ->
            (* Multiple args - generate struct *)
            Buffer.add_string buf "    struct { " ;
            List.iteri
              (fun i ty ->
                if i > 0 then Buffer.add_string buf " " ;
                Buffer.add_string buf (type_of_elttype ty) ;
                Buffer.add_string buf (Printf.sprintf " _%d;" i))
              args ;
            Buffer.add_string buf (" } " ^ cname ^ "_v;\n"))
      constrs ;
    Buffer.add_string buf "  } data;\n"
  end ;
  Buffer.add_string buf ("} " ^ mangled ^ ";\n\n") ;
  (* Constructor functions *)
  List.iteri
    (fun _i (cname, args) ->
      Buffer.add_string
        buf
        (constructor_prefix ^ " " ^ mangled ^ " make_" ^ mangled ^ "_" ^ cname
       ^ "(") ;
      (match args with
      | [] -> ()
      | [ty] ->
          Buffer.add_string buf (type_of_elttype ty) ;
          Buffer.add_string buf " v"
      | _ ->
          List.iteri
            (fun j ty ->
              if j > 0 then Buffer.add_string buf ", " ;
              Buffer.add_string buf (type_of_elttype ty) ;
              Buffer.add_string buf (Printf.sprintf " v%d" j))
            args) ;
      Buffer.add_string buf (") {\n  " ^ mangled ^ " r;\n") ;
      Buffer.add_string buf ("  r.tag = " ^ cname ^ ";\n") ;
      (match args with
      | [] -> ()
      | [_] -> Buffer.add_string buf ("  r.data." ^ cname ^ "_v = v;\n")
      | _ ->
          List.iteri
            (fun j _ ->
              Buffer.add_string
                buf
                (Printf.sprintf "  r.data.%s_v._%d = v%d;\n" cname j j))
            args) ;
      Buffer.add_string buf "  return r;\n}\n\n")
    constrs

(** {1 C-family shared helpers}

    Emitters shared by the C-family backends (CUDA, OpenCL, Metal), whose
    generated syntax for l-values, kernel parameters, and record typedefs is
    identical up to a handful of backend-specific spellings threaded in as
    callbacks. GLSL/WGSL and PTX diverge too much to share these. *)

(** Whether a parameter type carries an implicit trailing [sarek_<name>_length]
    argument. Only vectors do. Shared verbatim by the C-family backends. *)
let is_vec_type (t : Sarek_ir_types.elttype) =
  match t with TVec _ -> true | _ -> false

(** Emit an l-value (assignment target / read path). Identical across the
    C-family backends; [gen_expr] (used for array-index subexpressions) is the
    only backend-specific input. *)
let gen_lvalue ~gen_expr ?(gen_index = gen_expr) buf lv =
  let open Sarek_ir_types in
  let rec go = function
    | LVar v -> Buffer.add_string buf v.var_name
    | LArrayElem (arr, idx) ->
        Buffer.add_string buf arr ;
        Buffer.add_char buf '[' ;
        gen_index buf idx ;
        Buffer.add_char buf ']'
    | LArrayElemExpr (base, idx) ->
        Buffer.add_char buf '(' ;
        gen_expr buf base ;
        Buffer.add_string buf ")[" ;
        gen_index buf idx ;
        Buffer.add_char buf ']'
    | LRecordField (lv, field) ->
        go lv ;
        Buffer.add_char buf '.' ;
        Buffer.add_string buf field
  in
  go lv

(** Emit the array-parameter head [<memspace> <elttype>* restrict <name>] — the
    shape shared by the OpenCL and Metal backends. CUDA spells [restrict]
    differently and emits no memspace qualifier, so it supplies its own
    [gen_array_param] to {!gen_param} instead of using this. *)
let gen_global_array_param ~memspace ~type_of_elttype buf
    (v : Sarek_ir_types.var) (arr : Sarek_ir_types.array_info) =
  Buffer.add_string buf (memspace arr.arr_memspace) ;
  Buffer.add_char buf ' ' ;
  Buffer.add_string buf (type_of_elttype arr.arr_elttype) ;
  Buffer.add_string buf "* restrict " ;
  Buffer.add_string buf v.var_name

(** Emit a kernel parameter declaration. The vector length-suffix and the
    overall match structure are shared; the backend-specific inputs are:
    - [param_type]: scalar/pointer type spelling for the no-array-info case;
    - [gen_array_param]: emit the array-parameter head when [array_info] is
      present (see {!gen_global_array_param} for the OpenCL/Metal spelling);
    - [invalid]: reject a [DLocal]/[DShared] declaration by raising the
      backend's located error (never returns). *)
let gen_param ~param_type ~gen_array_param ~invalid buf decl =
  let open Sarek_ir_types in
  let emit_length name =
    Buffer.add_string buf ", int sarek_" ;
    Buffer.add_string buf name ;
    Buffer.add_string buf "_length"
  in
  match decl with
  | DParam (v, None) ->
      Buffer.add_string buf (param_type v.var_type) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf v.var_name ;
      if is_vec_type v.var_type then emit_length v.var_name
  | DParam (v, Some arr) ->
      gen_array_param buf v arr ;
      emit_length v.var_name
  | DLocal _ | DShared _ -> invalid ()

exception Type_decl_cycle of string list

(* The whole point of the payload is the diagnostic, and this exception now
   escapes five backends' [generate_with_types] (it used to reach only two).
   Without a printer OCaml renders it [Type_decl_cycle(_)] and the names are
   lost — the Vulkan plugin deliberately lets codegen exceptions propagate to the
   caller, so what the user sees is whatever [Printexc.to_string] produces. *)
let () =
  Printexc.register_printer (function
    | Type_decl_cycle names ->
        Some
          (Printf.sprintf
             "Sarek_ir_codegen.Type_decl_cycle: no valid emission order for \
              the type declarations [%s] — they form a dependency cycle"
             (String.concat "; " names))
    | _ -> None)

exception Undeclared_type_ref of string list

(* Same reasoning as {!Type_decl_cycle}'s printer: the payload IS the
   diagnostic, and without a printer OCaml renders it
   [Undeclared_type_ref(_)], losing the one thing that makes this refusal
   useful — which declaration named which missing type. *)
let () =
  Printexc.register_printer (function
    | Undeclared_type_ref msgs ->
        Some
          (Printf.sprintf
             "Sarek_ir_codegen.Undeclared_type_ref: %s"
             (String.concat "; " msgs))
    | _ -> None)

(** One record or variant type declaration. The two kinds are carried in a
    SINGLE list so that {!sort_type_decls_by_dependency} can order a record
    against a variant, which is the whole point of backlog-211: before it, each
    backend family sorted records inside its own loop and emitted variants from
    a second loop, so an edge crossing between the two kinds was ordered by
    neither. *)
type type_decl =
  | Record_decl of string * (string * Sarek_ir_types.elttype) list
  | Variant_decl of string * (string * Sarek_ir_types.elttype list) list

let type_decl_name = function Record_decl (n, _) | Variant_decl (n, _) -> n

(* The kind, for the cycle diagnostic. This pass treats a record and a variant
   with the same mangled name as two DISTINCT nodes — that is the whole point of
   keying identity on the position — so a cycle between such a pair carries the
   same name twice and [t; t] names neither declaration. Tagging the kind is
   what makes the message say which two things cannot be ordered. *)
let type_decl_kind = function
  | Record_decl _ -> "record"
  | Variant_decl _ -> "variant"

(** Mangled names of every record AND variant type mentioned anywhere inside
    [ty]'s type tree, including through arrays, vectors, variant payloads and
    the fields of a nested record. Sorted and deduplicated. The walk is over a
    graph, not a guaranteed-finite tree, so it terminates on a cyclic
    {!Sarek_ir_types.elttype} value.

    [seen] is keyed on PHYSICAL IDENTITY of the node, not on a type name. A
    name-keyed guard only closes cycles that pass through a node of the kind it
    keys on, and a cyclic value need not pass through any named node at all —
    [let rec t = TVec t], [let rec t = TRecord ("r", [("f", t)])] and
    [let rec t = TVariant ("c", [("C", [t])])] are all accepted by OCaml's
    recursive-value rule, and the first has neither a record nor a variant on
    the cycle. Which of the three a name-keyed guard hangs on depends on which
    names it holds: keyed on record names alone, the [TVec] and [TVariant]
    shapes looped forever (that is the measured regression backlog-203 fixed);
    keyed on record AND variant names, the [TVec] shape still does. Identity
    closes all three unconditionally, and skipping a physically re-visited node
    cannot lose a name — everything reachable from it is accumulated by the walk
    that first entered it — so the general guard does not narrow the result. *)
let referenced_type_names (ty : Sarek_ir_types.elttype) : string list =
  let open Sarek_ir_types in
  let acc = ref [] in
  let seen = ref [] in
  let rec go ty =
    if not (List.exists (fun s -> s == ty) !seen) then begin
      seen := ty :: !seen ;
      match ty with
      | TRecord (name, fields) ->
          acc := mangle_name name :: !acc ;
          List.iter (fun (_, fty) -> go fty) fields
      | TVariant (name, constrs) ->
          acc := mangle_name name :: !acc ;
          List.iter (fun (_, args) -> List.iter go args) constrs
      | TArray (elt, _) | TVec elt -> go elt
      | TInt32 | TInt64 | TFloat16 | TFloat32 | TFloat64 | TUint8 | TInt8
      | TBool | TUnit ->
          ()
    end
  in
  go ty ;
  List.sort_uniq String.compare !acc

(** Order record and variant declarations so that a declaration is emitted only
    after every declaration its own types reference — records against records,
    variants against variants, and either against the other.

    The emission loops used to walk [kern_types] in list order, and that order
    is not a dependency order: the PPX prepends the types reachable through the
    registry to the ones declared in the kernel's own payload, so a record with
    a record-typed field could be emitted ahead of the struct it names
    (backlog-203). Sorting records inside each family's own loop left the
    CROSS-KIND edge unordered (backlog-211), and the two halves of that gap are
    measured in the {!gen_type_decls} comment.

    {b What "stable" means here, exactly.} At each step the READY declaration
    with the lowest incoming index is placed — ties break on the input position,
    never on the name or the kind. Two consequences, and they are the whole
    guarantee:

    - an input already in a valid emission order comes back UNCHANGED (every
      prefix is placeable in turn), and an edge-free input is a special case of
      that. This is what keeps committed goldens from churning, and it is why
      {!gen_type_decls} takes a [~tie_break] naming the order each backend
      family already emitted its two loops in.
    - it is NOT stable in the general sense. A blocked declaration is overtaken
      by later independent ones, so two declarations with no dependency between
      them can still swap: [[a (needs c); b; c]] comes out [[b; c; a]] — [a] and
      [b] are unrelated and their order is reversed. The order is a valid
      topological one; the relative order of unrelated declarations is preserved
      only among those ready at the same step.

    {b Node identity is the POSITION in the list, not the type name.} Names
    match a reference against the declarations that could satisfy it; the edge
    itself, the self-edge drop and the placed set are all keyed on the incoming
    index. Keying them on the name collapses two same-named declarations into
    one node — reachable, because {!mangle_name} maps [M.t] and [M_t] to the
    same string and fusion concatenates two kernels' type lists without
    deduplicating — and, worse, drops a GENUINE cross-kind edge whenever a
    record and a variant share a name, which is exactly the edge class this pass
    exists to order.

    {b A reference to something not in the list is not an edge — it is now a
       refusal.} (backlog-212; before it, this paragraph read "not an edge and
    not an error either", and that was the gap.) Only declared types can be
    ordered, so before any placement this function first checks that every name
    any declaration's fields/payloads reference resolves to SOME declaration in
    the same list, by mangled name, either kind (a field/payload typed
    [TVariant "t"] is satisfied by a [Record_decl "t"] and vice versa — the same
    kind-blind resolution {!deps_of} already uses for ordering edges, kept for
    consistency with the "a record's edge to a same-named variant is kept"
    guarantee below; a set that is COMPLETE by this check can still emit a
    struct whose member names a same-mangled-name declaration of the wrong kind,
    which compiles but names the wrong type — a residual this check does not
    close). A name that resolves to nothing raises {!Undeclared_type_ref} naming
    the referencing declaration, the field or constructor site, and the missing
    type — rather than silently falling through to the backend's own "unknown
    type name" on whichever compiler the generated source happens to reach. (PTX
    and Metal are NOT both examples of a silent generator: Metal goes through
    {!gen_c_type_decls} like every other struct-emitting backend and is fully
    covered by this check; PTX ([Sarek_ir_ptx_kernel.generate_with_types])
    ignores its [~types] argument and never calls {!gen_type_decls} at all, so
    it stays exactly as silent on an undeclared reference after this fix as
    before — this closes the gap for every backend that DECLARES struct types,
    not for the one that declares none.) The hole this closes is reachable from
    ordinary [[@@sarek.type]] source: the PPX registers a variant's constructor
    payload from the constructor's own declared type — independent of whether
    the record instance it is constructed from was ever separately registered —
    so a record whose only occurrence in a kernel is as a value extracted from a
    differently-typed source (never literal-constructed, never a parameter type,
    never a local array element type) never enters [kern_types] at all. See
    sarek/tests/e2e/test_undeclared_variant_payload_record.ml.

    {b Cycles.} A declaration cycle has no valid emission order, so it raises
    {!Type_decl_cycle} with the names still unplaced rather than falling back to
    input order — a silently wrong order is the very defect this function exists
    to remove. Note the check is a backstop, not a live guard: the PPX resolves
    a record field's alignment from a registry populated when the field's own
    type declaration was processed, so a record whose field type is itself or a
    later type is refused there first ("unknown alignment for field type
    '...'"), and no cycle can reach codegen through the PPX front end. It is
    kept for the IR-constructed-by-hand path (fusion, tests, a future front
    end), where nothing else would notice.

    Exported for the tests: no production caller outside this module uses it —
    {!gen_type_decls} is the only one — and the order it produces is far easier
    to assert on directly than through five backends' emitted source. *)
let sort_type_decls_by_dependency (decls : type_decl list) : type_decl list =
  let indexed = List.mapi (fun i d -> (i, d)) decls in
  (* Every type this declaration's own field/payload types reference. A record's
     field types and a variant's payload types are walked by the same function,
     so an edge is found whichever kind sits at either end. *)
  let referenced = function
    | Record_decl (_, fields) ->
        List.concat_map (fun (_, fty) -> referenced_type_names fty) fields
    | Variant_decl (_, constrs) ->
        List.concat_map
          (fun (_, args) -> List.concat_map referenced_type_names args)
          constrs
  in
  (* Same walk, but keeping the SITE a reference came from (a field name or a
     constructor name) alongside the mangled name it names — the completeness
     check below needs both: the name to look up, the site to name in the
     diagnostic. *)
  let referenced_with_sites = function
    | Record_decl (_, fields) ->
        List.concat_map
          (fun (fname, fty) ->
            List.map
              (fun n -> (Printf.sprintf "field %S" fname, n))
              (referenced_type_names fty))
          fields
    | Variant_decl (_, constrs) ->
        List.concat_map
          (fun (cname, args) ->
            List.concat_map
              (fun fty ->
                List.map
                  (fun n -> (Printf.sprintf "constructor %S" cname, n))
                  (referenced_type_names fty))
              args)
          constrs
  in
  (* COMPLETENESS: every type name any declaration's own fields/payloads
     reference must resolve to SOME declaration in this same list — a record
     or a variant, either kind, matched by mangled name exactly as
     [deps_of] below matches an edge. A name that resolves to nothing is not
     an edge for the sort to place; it is a type the PPX (or fusion, or a
     hand-built IR) referenced but never declared, and no ordering pass can
     invent a declaration for it. Left unchecked, it silently reaches the
     backend as a reference to a struct/union member type with no
     [typedef]/[struct] above it, and the backend compiler is the one that
     eventually complains, if it complains at all (see the doc comment on this
     function). Checked before the topological placement loop, so a caller
     gets this refusal rather than a superficially-successful order over an
     incomplete set. A self-reference always passes: the declaration
     supplying the name is itself in [declared_mangled_names]. *)
  let declared_mangled_names =
    List.map (fun (_, d) -> mangle_name (type_decl_name d)) indexed
  in
  let missing =
    List.concat_map
      (fun (_, d) ->
        List.filter_map
          (fun (site, name) ->
            if List.mem name declared_mangled_names then None
            else
              (* Both names in the message are MANGLED, including the
                 referencing declaration's — [name] (from
                 [referenced_type_names]) always is, and printing
                 [type_decl_name d] unmangled beside it would pair a
                 dotted source name with an underscored one, naming the
                 same declaration two different ways in one sentence. *)
              Some
                (Printf.sprintf
                   "%s %S's %s references undeclared type %S"
                   (type_decl_kind d)
                   (mangle_name (type_decl_name d))
                   site
                   name))
          (referenced_with_sites d))
      indexed
  in
  if missing <> [] then raise (Undeclared_type_ref missing) ;
  (* Dependencies of one entry, as INCOMING INDICES: every OTHER declaration in
     the list whose name this one references. Dropping index [i] itself is what
     makes a self-referencing declaration emittable in place (a self-reference
     cannot be satisfied by ordering) while KEEPING a record's edge to a
     same-named variant, which a name-keyed drop would lose. Computed once per
     declaration, before the placement loop, not re-walked on every placement. *)
  let deps_of (i, d) =
    let refs = referenced d in
    List.filter_map
      (fun (j, e) ->
        if j <> i && List.mem (mangle_name (type_decl_name e)) refs then Some j
        else None)
      indexed
  in
  let entries = List.map (fun e -> (e, deps_of e)) indexed in
  let remaining = ref entries and placed = ref [] and out = ref [] in
  let rec loop () =
    if !remaining <> [] then
      match
        List.find_opt
          (fun (_, ds) -> List.for_all (fun j -> List.mem j !placed) ds)
          !remaining
      with
      | Some (((i, d), _) as entry) ->
          out := d :: !out ;
          placed := i :: !placed ;
          remaining := List.filter (fun e -> e != entry) !remaining ;
          loop ()
      | None ->
          raise
            (Type_decl_cycle
               (List.map
                  (fun ((_, d), _) ->
                    Printf.sprintf "%s %s" (type_decl_kind d) (type_decl_name d))
                  !remaining))
  in
  loop () ;
  List.rev !out

(** Which of the two kinds a backend family emitted first, back when it ran two
    loops. This decides the TIE-BREAK only — {!sort_type_decls_by_dependency}
    reorders anything with a real edge either way — but passing the order a
    family's loops already produced is what keeps every edge-free kernel's
    emitted source byte-identical, so committed goldens do not churn. *)
type tie_break =
  | Variants_first  (** CUDA, OpenCL, Metal, and HIP via the CUDA generator. *)
  | Records_first  (** GLSL and WGSL. *)

(* Emit one C-family record declaration: [typedef struct { ... } name;], one
   field per line. Shared by CUDA/OpenCL/Metal; only [type_of_elttype] differs.
   Deliberately NOT exported: a bare record-list emitter with no sort in it is
   exactly the shape backlog-203 fixed, and a caller who reached for this one
   directly would silently reintroduce it. {!gen_c_type_decls} is the only way
   in from outside. *)
let gen_record_typedef ~type_of_elttype buf (name, fields) =
  Buffer.add_string buf "typedef struct {\n" ;
  List.iter
    (fun (fname, ftype) ->
      Buffer.add_string buf "  " ;
      Buffer.add_string buf (type_of_elttype ftype) ;
      Buffer.add_char buf ' ' ;
      Buffer.add_string buf fname ;
      Buffer.add_string buf ";\n")
    fields ;
  Buffer.add_string buf "} " ;
  Buffer.add_string buf (mangle_name name) ;
  Buffer.add_string buf ";\n\n"

(** Emit a backend's record AND variant declarations from ONE interleaved
    dependency-ordered pass over a single declaration list, dispatching each
    entry to [emit_record] or [emit_variant].

    This replaces the two per-kind loops every backend family used to run, and
    the reason it has to is that each family was red on exactly the shape the
    other family was green on (backlog-211), measured on this host:

    - the C family emitted variants then records, so a variant with a RECORD
      payload named a struct declared later. Measured on both OpenCL devices
      (radeonsi navi31 and raphael_mendocino):
      [error: unknown type name 'Test_record_variant_decl_order_probe_pt'] at
      the union member — while the same kernel compiled and ran on both Vulkan
      devices.
    - GLSL and WGSL emitted records then variants, so a record with a
      VARIANT-TYPED field named a struct declared later. Measured on both Vulkan
      devices (RADV NAVI31 and RADV RAPHAEL_MENDOCINO):
      [syntax error, unexpected IDENTIFIER] at the field line — while the same
      kernel compiled and ran on both OpenCL devices.

    Both shapes are reachable from ordinary [[@@sarek.type]] source, and
    reaching them needs a RUNTIME-SELECTED constructor: static tag erasure
    (Sarek_tag_erasure, L14 S1/S2) reduces a variant-typed local or record field
    written by a literal constructor application, and an erased variant never
    reaches [kern_variants] at all. The e2e reproducer for both halves is
    sarek/tests/e2e/test_record_variant_decl_order.ml; the device-independent
    order pin, including the families this host has no hardware for, is
    sarek/tests/codegen_golden/test_decl_order_all_backends.ml.

    {b What this orders, and what it does not.} It orders the two declaration
    lists it is handed, by the type references inside their own fields and
    payloads, in all four edge directions. It does NOT reorder anything else a
    backend emits — headers, bindings and helper functions are the caller's
    sequencing — and it does not make an unorderable or incomplete input
    emittable: a cycle between distinct declarations raises {!Type_decl_cycle};
    a declaration referencing ITSELF is emitted in place with the self-edge
    dropped, so a self-referential field is still reported by the backend's own
    field-type emission; and a reference to a type in neither list is not an
    edge at all — see {!sort_type_decls_by_dependency}. *)
let gen_type_decls ~emit_record ~emit_variant ~tie_break buf ~records ~variants
    =
  let rs = List.map (fun (n, f) -> Record_decl (n, f)) records in
  let vs = List.map (fun (n, c) -> Variant_decl (n, c)) variants in
  let decls =
    match tie_break with Variants_first -> vs @ rs | Records_first -> rs @ vs
  in
  List.iter
    (function
      | Record_decl (n, fields) -> emit_record buf (n, fields)
      | Variant_decl (n, constrs) -> emit_variant buf (n, constrs))
    (sort_type_decls_by_dependency decls)

(** {!gen_type_decls} specialised to the C family (CUDA, OpenCL, Metal, and HIP
    through the CUDA generator): the record emitter is the shared
    [typedef struct] one and the variant emitter is {!gen_variant_def}, so a
    backend supplies only the two things that actually differ between them.

    This is also the ONLY route to the shared C-family record emitter. Exposing
    that emitter on its own would hand a caller a record loop with no sort in
    it, which is the shape backlog-203 fixed. *)
let gen_c_type_decls ~type_of_elttype ~constructor_prefix buf ~records ~variants
    =
  gen_type_decls
    ~emit_record:(gen_record_typedef ~type_of_elttype)
    ~emit_variant:(gen_variant_def ~type_of_elttype ~constructor_prefix)
    ~tie_break:Variants_first
    buf
    ~records
    ~variants

(** Emit a GLSL variant type. GLSL lacks enum/typedef/union, so tags are
    const-int declarations, the type is a bare struct with flat payload fields,
    and constructors have no qualifier prefix. *)
let gen_variant_def_glsl ~type_of_elttype buf (name, constrs) =
  let mangled = mangle_name name in
  (* Enum constants *)
  List.iteri
    (fun i (cname, _) ->
      Buffer.add_string buf (Printf.sprintf "const int %s = %d;\n" cname i))
    constrs ;
  Buffer.add_char buf '\n' ;
  (* GLSL forbids anonymous nested struct definitions inside a struct, so a
     multi-field (flattened tuple) payload is hoisted to a named struct type
     [<mangled>_<cname>_payload { T0 _0; T1 _1; ... }] declared before the
     variant struct; the member and all accesses keep the [<cname>_v._N] shape
     shared with the other backends. *)
  let payload_struct_name cname =
    Printf.sprintf "%s_%s_payload" mangled cname
  in
  List.iter
    (fun (cname, args) ->
      match args with
      | [] | [_] -> ()
      | _ ->
          Buffer.add_string
            buf
            (Printf.sprintf "struct %s {" (payload_struct_name cname)) ;
          List.iteri
            (fun i ty ->
              if i > 0 then Buffer.add_string buf " " ;
              Buffer.add_string
                buf
                (Printf.sprintf " %s _%d;" (type_of_elttype ty) i))
            args ;
          Buffer.add_string buf " };\n")
    constrs ;
  (* Struct with tag and union-like data *)
  Buffer.add_string buf (Printf.sprintf "struct %s {\n  int tag;\n" mangled) ;
  let has_payload = List.exists (fun (_, args) -> args <> []) constrs in
  if has_payload then begin
    (* GLSL doesn't have unions, so we use the largest payload type *)
    List.iter
      (fun (cname, args) ->
        match args with
        | [] -> ()
        | [ty] ->
            Buffer.add_string
              buf
              (Printf.sprintf "  %s %s_v;\n" (type_of_elttype ty) cname)
        | _ ->
            Buffer.add_string
              buf
              (Printf.sprintf "  %s %s_v;\n" (payload_struct_name cname) cname))
      constrs
  end ;
  Buffer.add_string buf "};\n\n" ;
  (* Constructor functions *)
  List.iteri
    (fun _i (cname, args) ->
      Buffer.add_string
        buf
        (Printf.sprintf "%s make_%s_%s(" mangled mangled cname) ;
      (match args with
      | [] -> ()
      | [ty] ->
          Buffer.add_string buf (type_of_elttype ty) ;
          Buffer.add_string buf " v"
      | _ ->
          List.iteri
            (fun j ty ->
              if j > 0 then Buffer.add_string buf ", " ;
              Buffer.add_string buf (type_of_elttype ty) ;
              Buffer.add_string buf (Printf.sprintf " v%d" j))
            args) ;
      Buffer.add_string buf ") {\n" ;
      Buffer.add_string buf (Printf.sprintf "  %s r;\n" mangled) ;
      Buffer.add_string buf (Printf.sprintf "  r.tag = %s;\n" cname) ;
      (match args with
      | [] -> ()
      | [_] -> Buffer.add_string buf (Printf.sprintf "  r.%s_v = v;\n" cname)
      | _ ->
          List.iteri
            (fun j _ ->
              Buffer.add_string
                buf
                (Printf.sprintf "  r.%s_v._%d = v%d;\n" cname j j))
            args) ;
      Buffer.add_string buf "  return r;\n}\n\n")
    constrs

let gen_c_logical_shift ~signed ~unsigned ~gen_expr buf a b =
  Buffer.add_string buf ("((" ^ signed ^ ")((" ^ unsigned ^ ")(") ;
  gen_expr buf a ;
  Buffer.add_string buf ") >> (" ;
  gen_expr buf b ;
  Buffer.add_string buf ")))"
