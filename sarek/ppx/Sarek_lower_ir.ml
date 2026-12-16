(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Sarek PPX - GPU kernel DSL for OCaml
 *
 * This module lowers the typed AST directly to Sarek_ir_ppx, bypassing
 * the legacy Kirc_Ast. This provides a cleaner IR for the V2 execution path.
 ******************************************************************************)

open Sarek_ast
open Sarek_types
open Sarek_typed_ast
module Ir = Sarek_ir_ppx

(** Mangle type names for C compatibility *)
let mangle_type_name name = String.map (function '.' -> '_' | c -> c) name

(** Convert Sarek_types.typ to Sarek_ir_ppx.elttype *)
let rec elttype_of_typ (ty : typ) : Ir.elttype =
  match repr ty with
  | TPrim TInt32 -> Ir.TInt32
  | TPrim TBool -> Ir.TBool
  | TPrim TUnit -> Ir.TUnit
  | TReg Int64 -> Ir.TInt64
  | TReg Int -> Ir.TInt32 (* int maps to int32 on GPU *)
  | TReg Float16 -> Ir.TFloat16
  | TReg Float32 -> Ir.TFloat32
  | TReg Float64 -> Ir.TFloat64
  | TReg Char ->
      (* WRONG-WIDTH #5. `char` used to lower to [Ir.TInt32] "represented as
         int32". It is not: [Spoc_core.Vector.char] is a Bigarray of OCaml
         chars — ONE byte per element — while the device declaration produced
         from [Ir.TInt32] is `int*`, four. A `char vector` kernel therefore
         compiled clean and strode the buffer at 4x the host's element size,
         with no diagnostic anywhere in the pipeline.

         There is no 1-byte element type in the IR to map it to, so the honest
         answer is to refuse rather than to guess a width. Nothing is lost by
         refusing: [Execute.check_launch_args] already rejects a [Vector.Char]
         argument against a [TInt32] parameter on physical width (see
         test_float16.test_argcheck_width_fallback_for_unmappable_kinds), on
         BOTH the device and the interpreter entry points — so a `char vector`
         kernel could never launch on any backend. All this arm changes is WHEN
         the user is told, and by a message that names the cause.

         Same shape and same remedy as the float16 rejections
         ([lower_param]'s scalar-parameter arm, Sarek_ir_layout, Soa). *)
      Ppxlib.Location.raise_errorf
        ~loc:Ppxlib.Location.none
        "`char` is not a supported Sarek element type: a host `char` is 1 byte \
         (Spoc_core.Vector.char) but the device IR has no 1-byte element type, \
         so it would be accessed through a 4-byte `int`. Use `int32` (and \
         convert on the host) instead."
  | TReg (Custom name) ->
      (* Same class as the [Char] arm above: a registered custom type is a
         user-declared aggregate whose size comes from its registered layout,
         so collapsing it to [Ir.TInt32] ("Custom types handled separately")
         claims a 4-byte scalar for something that is generally neither 4 bytes
         nor a scalar. Record and variant types reach lowering as
         [TRecord]/[TVariant] with their fields, which are handled above; a
         bare [TReg (Custom _)] is a type name that was never registered as a
         Sarek type (it comes from [%sarek_intrinsic]'s fallback for unknown
         type names), and its layout is genuinely unknown here. *)
      Ppxlib.Location.raise_errorf
        ~loc:Ppxlib.Location.none
        "Type %S is not a registered Sarek type, so its device size is \
         unknown. Declare it with [@@@@sarek.type] (records and variants), or \
         use a built-in scalar type."
        name
  | TVec elem_ty -> Ir.TVec (elttype_of_typ elem_ty)
  | TArr (elem_ty, mem) ->
      let ir_mem =
        match mem with
        | Sarek_types.Global -> Ir.Global
        | Sarek_types.Shared -> Ir.Shared
        | Sarek_types.Local -> Ir.Local
      in
      Ir.TArray (elttype_of_typ elem_ty, ir_mem)
  | TRecord (name, fields) ->
      Ir.TRecord (name, List.map (fun (n, ty) -> (n, elttype_of_typ ty)) fields)
  | TVariant (name, constrs) ->
      Ir.TVariant
        ( name,
          List.map
            (fun (n, ty_opt) -> (n, constr_payload_elttypes ty_opt))
            constrs )
  (* NOTE: TTuple/TFun are NOT rejected here even though this is where the
     original bug report pointed. This function converts the type of *any*
     typed value reachable during lowering, including local/helper function
     bindings inside a kernel body (e.g. `let make_p x y z = ... in ...`,
     see test_visibility_private.ml, test_transpose.ml, bench_nbody.ml) -
     those legitimately have TFun type and must keep lowering (their
     "elttype" is a don't-care placeholder, never actually used as data).
     The real defect is kernel *parameters* of tuple/function type, which
     are rejected explicitly in lower_param below, at the point where a
     type is about to become a formal parameter. *)
  | TTuple _ -> Ir.TInt32
  | TFun _ -> Ir.TInt32
  | TVar _ ->
      Ppxlib.Location.raise_errorf
        ~loc:Ppxlib.Location.none
        "Kernel parameter type is a type variable — polymorphic kernels are \
         not supported. Annotate the parameter with a concrete type (e.g. \
         float32, int32)."

(** Flatten a variant constructor's payload type into its IR field list. A
    multi-argument constructor ([MkPair of float32 * float32]) carries a tuple
    payload type; it is FLATTENED to one IR field per component
    ([TFloat32; TFloat32]) so it lines up field-for-field with the multi-binder
    pattern ([PConstr ("MkPair", ["x"; "y"])]) and the flat [_0/_1] tagged-union
    payload every source generator already emits. A single, non-tuple payload
    stays one field. Only scalar-primitive tuple components flatten; any other
    tuple keeps the (placeholder) single-field mapping. *)
and constr_payload_elttypes (ty_opt : typ option) : Ir.elttype list =
  match ty_opt with
  | None -> []
  | Some ty -> (
      match repr ty with
      | TTuple tys when List.for_all is_scalar_prim_typ tys ->
          List.map elttype_of_typ tys
      | _ -> [elttype_of_typ ty])

(** Scalar-primitive predicate on a source [typ], matching the component set
    accepted for flattened tuple payloads (mirrors [prim_component_elttype]). *)
and is_scalar_prim_typ (t : typ) : bool =
  match repr t with
  | TPrim TInt32 | TPrim TBool | TReg Int64 | TReg Float32 | TReg Float64 ->
      true
  | _ -> false

(* L13: tuple-typed vector elements. A tuple used as a vector element type is
   lowered to a synthesized packed record with positional fields [_0], [_1],
   ..., reusing the record/aggregate codegen path unchanged (the layout is
   computed by Sarek_ir_layout, byte-for-byte identically on host and device).
   Only scalar-primitive components are supported in this tier; nested tuples,
   records, vectors or functions as components are rejected. *)
let elttype_prim_tag (e : Ir.elttype) : string option =
  match e with
  | Ir.TInt32 -> Some "int32"
  | Ir.TInt64 -> Some "int64"
  | Ir.TFloat32 -> Some "float32"
  | Ir.TFloat64 -> Some "float64"
  | Ir.TBool -> Some "bool"
  | _ -> None

(** Scalar-primitive check on the SOURCE type of a tuple component. This must
    match on [Sarek_types.typ] directly, NOT via [elttype_of_typ]: that
    conversion maps [TTuple]/[TFun] to a placeholder [Ir.TInt32] (see its NOTE),
    so routing the primitivity check through it would silently accept nested
    tuples or function components as int32 fields and synthesize a wrong layout.
    Returns the component's IR type iff it is a supported scalar. *)
let prim_component_elttype (t : typ) : Ir.elttype option =
  match repr t with
  | TPrim TInt32 -> Some Ir.TInt32
  | TPrim TBool -> Some Ir.TBool
  | TReg Int64 -> Some Ir.TInt64
  | TReg Float32 -> Some Ir.TFloat32
  | TReg Float64 -> Some Ir.TFloat64
  | _ -> None

let tuple_field_name i = Printf.sprintf "_%d" i

(** Mangled nominal name of the record synthesized for a tuple shape, e.g.
    [_tup_float32_int32] for [float32 * int32]. Kept in sync with the host-side
    [Sarek_tuple_vec] builder so both agree on the element identity. *)
let tuple_record_name (comps : Ir.elttype list) : string =
  "_tup"
  ^ String.concat
      ""
      (List.map
         (fun e ->
           match elttype_prim_tag e with Some t -> "_" ^ t | None -> "_x")
         comps)

(** The single located error raised for any tuple whose components are not all
    scalar primitives — shared by the vector-element path, the kernel-local slot
    path ({!slot_elttype_of_typ}), the match-scrutinee guard in {!lower_stmt},
    and (backlog-194) the tuple-literal arm of {!lower_expr} itself. [loc]
    should be the offending source expression when known ([Ppxlib.Location.none]
    otherwise).

    The message no longer enumerates POSITIONS. It used to, and the enumeration
    was already wrong the moment backlog-194 added the {!lower_expr} arm: that
    arm is the generic [TETuple] fall-through, so it also fires for a tuple used
    as a constructor payload, a call argument or a record field value —
    positions the list did not name, leaving the user reading a set of cases
    that excluded theirs. A position-independent sentence is the one this file
    can keep true. *)
let raise_tuple_component_error ~loc : 'a =
  Ppxlib.Location.raise_errorf
    ~loc
    "Tuple values support only scalar components \
     (float32/float64/int32/int64/bool); nested tuples, records, vectors or \
     functions as tuple components are not supported, in ANY position — as a \
     vector element, a kernel-local binding, a match scrutinee, a constructor \
     payload, a call argument or a bare tuple literal."

(** Raise the aggregate-equality refusal (backlog-194) with the SAME body the
    typer's [Aggregate_equality_operand] renders — {!Sarek_error} owns that text
    and both sites call it, so the two cannot word it differently — plus one
    sentence saying this site is the one that fired.

    That sentence is not decoration. Without it the two gates are
    indistinguishable in stderr, and the negative cases that exist to pin the
    TYPER gate would keep passing with the typer gate deleted, because this
    backstop catches the same kernels and prints the same words. A gate that
    another gate can satisfy on its behalf is not pinned. [make test_negative]
    therefore asserts BOTH polarities: the typer cases require the shared text
    AND the absence of this sentence, and [test_poly_aggregate_eq] requires it.

    The sentence states WHERE the refusal happened, not WHY. An earlier revision
    said the operand type "only became known after monomorphisation", which this
    arm's condition does not establish — it tests the operand types and nothing
    else. The polymorphic-helper route is the known way to get here and is named
    as an example, not as the diagnosis.

    [%s] is used deliberately for the shared body: it is data, not a format
    string. *)
let raise_aggregate_equality_error ~loc ~what ~ty : 'a =
  Ppxlib.Location.raise_errorf
    ~loc
    "%s %s Refused at lowering, after the typer's operator check: that check \
     runs at inference time and did not see this operand type — a polymorphic \
     module-level helper, whose parameters are still unresolved when its body \
     is inferred, is the route that reaches here."
    what
    (Sarek_error.aggregate_equality_body ty)

(** Synthesized record fields (positional [_0.._n]) for a tuple's component
    types. Raises if any component is not a scalar primitive. *)
let tuple_record_fields (tys : typ list) : string * (string * Ir.elttype) list =
  let comps =
    List.map
      (fun t ->
        match prim_component_elttype t with
        | Some e -> e
        | None -> raise_tuple_component_error ~loc:Ppxlib.Location.none)
      tys
  in
  let name = tuple_record_name comps in
  (name, List.mapi (fun i e -> (tuple_field_name i, e)) comps)

let tuple_tmp_counter = ref 0

(** Is [t] a tuple whose components are all scalar primitives (the shape we
    synthesize a record for)? *)
let is_primitive_tuple (t : typ) : bool =
  match repr t with
  | TTuple tys -> List.for_all (fun t -> prim_component_elttype t <> None) tys
  | _ -> false

(** IR type for a value that occupies a *data slot* — a vector element, or a
    kernel-local binding ([let]/[match]-bound). A primitive-component tuple
    becomes its synthesized positional record ([_tup_*], fields [_0.._n]) so the
    struct backends (CUDA/OpenCL/GLSL/Metal) emit the right compound type
    instead of the [elttype_of_typ] placeholder [int] (see that function's
    NOTE); every other type uses the ordinary mapping. A non-primitive tuple
    raises the located tuple-component error via {!tuple_record_fields},
    mirroring vector-of-tuple scope. This is the sole difference from
    {!elttype_of_typ}: the placeholder there stays intact for genuinely non-data
    flows (function-typed helper bindings), while data uses route here. *)
let slot_elttype_of_typ (t : typ) : Ir.elttype =
  match repr t with
  | TTuple tys ->
      let name, fields = tuple_record_fields tys in
      Ir.TRecord (name, fields)
  | _ -> elttype_of_typ t

(** Convert Sarek_types.memspace to Sarek_ir_ppx.memspace *)
let memspace_of_memspace (mem : Sarek_types.memspace) : Ir.memspace =
  match mem with
  | Sarek_types.Global -> Ir.Global
  | Sarek_types.Shared -> Ir.Shared
  | Sarek_types.Local -> Ir.Local

(* REMOVED: [c_type_of_typ] / [record_constructor_strings] /
   [variant_constructor_strings].

   These emitted C struct/union/builder source strings for registered record
   and variant types, which [lower_kernel] returned and [Sarek_quote] passed
   to [Sarek.Kirc_types.register_constructor_string]. That function appends to
   [Kirc_types.constructors], a list that NOTHING in the tree ever reads: the
   C-family backends build variant/record definitions themselves from
   [kern_types]/[kern_variants] via [Sarek_ir_codegen.gen_variant_def], and
   have done so since the Sarek_ir cutover. The strings were write-only.

   They are removed rather than repaired because they could not be repaired.
   [c_type_of_typ] ended in the wildcard [| _ -> "int"] — the
   silently-succeeding shape of the wrong-width family, which declared 2-byte
   float16 members as 4-byte `int`. Replacing that wildcard with the explicit
   rejection the class demands immediately broke a real kernel
   (sarek/tests/e2e/test_static_tag_erasure.ml), because this path is handed
   types it has no C name for and depended on the placeholder to keep going.
   A generator that only works while it is silently wrong, and whose output no
   one reads, is dead weight with a live hazard attached. *)

(* Debug counters for IR lowering *)
let ir_lower_expr_count = ref 0

let ir_lower_stmt_count = ref 0

(* ── module constants referenced from a helper body (backlog-160) ─────────
   A module constant is lexically visible inside a helper, but lowering puts it
   in the KERNEL body while helpers are emitted out-of-line — so the helper names
   an identifier its translation unit never declares. Emitted CUDA, verbatim:

     __device__ float apply(float x) { return (x * scale); }
     __global__ void k(...) { float scale = 2.0f; ... }

   SEVEN paths break that way (CUDA-C, OpenCL, Metal, GLSL, WGSL, PTX and the
   Interpreter); only Native works, because it emits an OCaml [let] the helper
   closes over. A CPU-passes / device-fails divergence.

   THE FIX IS TO PREFIX, NOT TO HOIST. Emitting the constants as top-level
   [const] / [__constant] / [constant] / [__device__ const] declarations was the
   first plan and it is unsound: a module-constant initializer is an arbitrary
   kernel expression — the pipeline explicitly anticipates thread-dependent ones
   (Sarek_convergence analyses thread/block and barrier usage) — and every one of
   those storage classes requires a compile-time-constant initializer. Hoisting
   [let (base : int32) = thread_idx_x] would break a kernel that compiles today.
   Prefixing the [SLet] into the helper body handles both shapes, needs no IR
   field and no backend change, and fixes all seven paths in one place.

   ACCEPTED COST, stated because it is a real semantic change: the initializer is
   evaluated once PER HELPER CALL instead of once per kernel. For a constant that
   is what it says it is, that is redundant work and nothing else. For an
   initializer containing a BARRIER it would change convergence, so that case is
   refused rather than duplicated. *)

(* FREE names of an IR statement: every [EVar]/[LVar] name that is not bound by
   an enclosing binder. [bound] carries the binders in scope at each point.

   The first version took no [bound] and collected every name, including
   locally-bound ones, on the reasoning that over-approximating only costs a dead
   declaration. It does not. The C-family backends emit [SLet] FLAT — [T name =
   e;] followed by the body at the same indent, no braces — so a helper-local
   [let c = ...] that merely SHARES a module constant's name made the constant
   look referenced, got its [SLet] prefixed, and produced two [float c] in one
   block: a redeclaration error on a helper that compiled fine before. Caught by
   review on #362.

   Binders covered: [SLet], [SLetMut], [SFor]. NOT match-pattern binders — those
   stay uncovered, so a pattern-bound name still reads as free. That is the safe
   direction (it can only over-approximate, never emit an undeclared identifier),
   and it is why the fold below refuses a residual collision rather than assuming
   this set is complete. *)
let rec expr_names (e : Ir.expr) (bound : string list)
    (acc : (string, unit) Hashtbl.t) : unit =
  let add n = if not (List.mem n bound) then Hashtbl.replace acc n () in
  let go a = expr_names a bound acc in
  match e with
  | Ir.EVar v -> add v.Ir.var_name
  | Ir.EConst _ -> ()
  | Ir.EBinop (_, a, b) ->
      go a ;
      go b
  | Ir.EUnop (_, a) -> go a
  | Ir.EArrayRead (n, i) ->
      add n ;
      go i
  | Ir.EArrayReadExpr (b, i) ->
      go b ;
      go i
  | Ir.ERecordField (b, _) -> go b
  | Ir.EIntrinsic (_, _, args) -> List.iter go args
  | Ir.ECast (_, a) -> go a
  | Ir.ETuple es -> List.iter go es
  | Ir.EApp (f, args) ->
      go f ;
      List.iter go args
  | Ir.ERecord (_, fs) -> List.iter (fun (_, a) -> go a) fs
  | Ir.EVariant (_, _, args) -> List.iter go args
  | Ir.EArrayLen n -> add n
  | Ir.EArrayCreate (_, sz, _) -> go sz
  | Ir.EIf (c, t, e2) ->
      go c ;
      go t ;
      go e2
  | Ir.EMatch (sc, cases) ->
      go sc ;
      List.iter (fun (_, a) -> go a) cases

and lvalue_names (lv : Ir.lvalue) (bound : string list)
    (acc : (string, unit) Hashtbl.t) : unit =
  let add n = if not (List.mem n bound) then Hashtbl.replace acc n () in
  match lv with
  | Ir.LVar v -> add v.Ir.var_name
  | Ir.LArrayElem (n, i) ->
      add n ;
      expr_names i bound acc
  | Ir.LArrayElemExpr (b, i) ->
      expr_names b bound acc ;
      expr_names i bound acc
  | Ir.LRecordField (b, _) -> lvalue_names b bound acc

and stmt_names (st : Ir.stmt) (bound : string list)
    (acc : (string, unit) Hashtbl.t) : unit =
  let goe e = expr_names e bound acc in
  let gos s = stmt_names s bound acc in
  match st with
  | Ir.SAssign (lv, e) ->
      lvalue_names lv bound acc ;
      goe e
  | Ir.SSeq sts -> List.iter gos sts
  | Ir.SIf (c, t, e) ->
      goe c ;
      gos t ;
      Option.iter gos e
  | Ir.SWhile (c, b) ->
      goe c ;
      gos b
  | Ir.SFor (v, lo, hi, _, b) ->
      (* The bounds are evaluated outside the binding, the body inside it. *)
      goe lo ;
      goe hi ;
      stmt_names b (v.Ir.var_name :: bound) acc
  | Ir.SMatch (sc, cases) ->
      goe sc ;
      List.iter (fun (_, s) -> gos s) cases
  | Ir.SReturn e -> goe e
  | Ir.SExpr e -> goe e
  | Ir.SLet (v, e, b) | Ir.SLetMut (v, e, b) ->
      (* Same asymmetry: [let c = c *. 2.] genuinely references the outer [c], so
         the initializer is walked with the OLD scope. *)
      goe e ;
      stmt_names b (v.Ir.var_name :: bound) acc
  | Ir.SPragma (_, b) -> gos b
  | Ir.SBlock b -> gos b
  | Ir.SBarrier | Ir.SWarpBarrier | Ir.SMemFence | Ir.SEmpty -> ()
  | Ir.SNative _ -> ()

(* Every name BOUND anywhere in a statement, at any depth. Used to detect the
   residual case the free-name fix cannot make safe: a helper that both
   references a module constant and rebinds that same name ([let c = c *. 2.]).
   The reference is real, so the constant must be prefixed; the rebinding then
   emits a second declaration of the same identifier in the same flat block.
   There is no correct code to emit, so the fold refuses. *)
let rec stmt_binders (st : Ir.stmt) (acc : (string, unit) Hashtbl.t) : unit =
  match st with
  | Ir.SLet (v, _, b) | Ir.SLetMut (v, _, b) | Ir.SFor (v, _, _, _, b) ->
      Hashtbl.replace acc v.Ir.var_name () ;
      stmt_binders b acc
  | Ir.SSeq sts -> List.iter (fun s -> stmt_binders s acc) sts
  | Ir.SIf (_, t, e) ->
      stmt_binders t acc ;
      Option.iter (fun s -> stmt_binders s acc) e
  | Ir.SWhile (_, b) -> stmt_binders b acc
  | Ir.SMatch (_, cases) -> List.iter (fun (_, s) -> stmt_binders s acc) cases
  | Ir.SPragma (_, b) | Ir.SBlock b -> stmt_binders b acc
  | Ir.SAssign _ | Ir.SReturn _ | Ir.SExpr _ | Ir.SBarrier | Ir.SWarpBarrier
  | Ir.SMemFence | Ir.SEmpty | Ir.SNative _ ->
      ()

(* Does this initializer contain a synchronising operation? Prefixing would
   duplicate it per call site, which changes convergence, so that case is REFUSED
   rather than duplicated.

   The first version of this function returned [false] unconditionally, reasoning
   that only the statement forms carry a barrier and an [Ir.expr] cannot. The
   first half is true — no [Ir.expr] constructor holds an [Ir.stmt] — and the
   conclusion was still wrong: barriers reach the IR as INTRINSICS
   (Sarek_core_primitives registers [block_barrier], [memory_fence_block] and
   [memory_fence_device] — those three and no more), and [EIntrinsic] is an
   expression. A guard that cannot fire is the defect class this repository
   keeps closing, so it is named here rather than quietly left.

   [warp_barrier] is in the list below WITHOUT being declared anywhere on the
   front end: it has no Sarek_core_primitives entry and no [%sarek_intrinsic]
   in Sarek_stdlib.Gpu, so [Sarek_env.with_stdlib] never binds it and no Sarek
   source can name it. That arm therefore cannot fire on PPX-lowered input
   today; it fires only on hand-built IR, which is what
   test_lower_ir_refusal_triggers.ml exercises when it asserts each name
   individually. That asymmetry is DELIBERATE and the list is left as-is: a
   name listed before it is declared is inert, whereas a name declared before
   it is listed is an unrefused duplication bug, so over-listing is the safe
   direction. (An earlier version of this comment claimed [warp_barrier]
   "joined them in backlog-70"; that was false and had misled a documentation
   sweep into telling README's readers there were four callable names.)

   Matched by NAME because that is what the IR carries at this point: lowering
   does not turn these into [SBarrier], it leaves them as intrinsic calls (there
   is no barrier-specific arm in this file). If a name is added to the primitive
   table without being added here, this guard silently stops covering it — which
   is why the list is stated in one place and the refusal message names the
   intrinsic it found. *)
let synchronising_intrinsics =
  ["block_barrier"; "warp_barrier"; "memory_fence_block"; "memory_fence_device"]

(* Is this IR intrinsic name a synchronising operation? The block-level list
   above, every core primitive that needs warp convergence (votes, ballot), and
   the warp shuffles, whose IR names carry the value type
   ([warp_shuffle_down_f32]) and so are not the primitive names
   [is_warp_convergence_point] knows. *)
let is_synchronising_intrinsic name =
  List.mem name synchronising_intrinsics
  || Sarek_core_primitives.is_warp_convergence_point name
  || Sarek_warp.is_shuffle_name name

(* The first synchronising operation an expression reaches, as
   [(operation, helpers)]: [helpers] is the call chain through which it is
   reached, outermost first, empty when the expression contains it directly.

   [helper_body] resolves a called helper to its lowered body; a call it cannot
   resolve is not followed. [visited] holds the helpers already walked, so a
   recursive helper is walked once (#647: a constant's initialiser can reach a
   barrier through a helper it calls, and copying that initialiser into another
   helper's prefix put the barrier under that helper's call sites' control). *)
let rec expr_sync ~helper_body ~visited (e : Ir.expr) :
    (string * string list) option =
  let first = List.find_map (expr_sync ~helper_body ~visited) in
  match e with
  | Ir.EIntrinsic (_, name, args) ->
      if is_synchronising_intrinsic name then Some (name, []) else first args
  | Ir.EConst _ | Ir.EVar _ | Ir.EArrayLen _ -> None
  | Ir.EBinop (_, a, b) | Ir.EArrayReadExpr (a, b) -> first [a; b]
  | Ir.EUnop (_, a) | Ir.ECast (_, a) | Ir.ERecordField (a, _) -> first [a]
  | Ir.EArrayRead (_, i) -> first [i]
  | Ir.EArrayCreate (_, sz, _) -> first [sz]
  | Ir.ETuple es -> first es
  | Ir.EApp (f, args) -> (
      match first (f :: args) with
      | Some _ as found -> found
      | None -> (
          match f with
          | Ir.EVar v -> helper_sync ~helper_body ~visited v.Ir.var_name
          | _ -> None))
  | Ir.ERecord (_, fs) -> first (List.map snd fs)
  | Ir.EVariant (_, _, args) -> first args
  | Ir.EIf (c, t, e2) -> first [c; t; e2]
  | Ir.EMatch (sc, cases) -> first (sc :: List.map snd cases)

and helper_sync ~helper_body ~visited name =
  if Hashtbl.mem visited name then None
  else begin
    Hashtbl.replace visited name () ;
    match helper_body name with
    | None -> None
    | Some body ->
        Option.map
          (fun (op, via) -> (op, name :: via))
          (stmt_sync ~helper_body ~visited body)
  end

and stmt_sync ~helper_body ~visited (st : Ir.stmt) :
    (string * string list) option =
  let goe = expr_sync ~helper_body ~visited in
  let gos = stmt_sync ~helper_body ~visited in
  let either a b = match a () with Some _ as found -> found | None -> b () in
  match st with
  | Ir.SBarrier -> Some ("block_barrier", [])
  | Ir.SWarpBarrier -> Some ("warp_barrier", [])
  | Ir.SMemFence -> Some ("memory_fence", [])
  | Ir.SAssign (lv, e) ->
      either (fun () -> lvalue_sync goe lv) (fun () -> goe e)
  | Ir.SSeq sts -> List.find_map gos sts
  | Ir.SIf (c, t, e) ->
      either
        (fun () -> goe c)
        (fun () -> List.find_map gos (t :: Option.to_list e))
  | Ir.SWhile (c, b) -> either (fun () -> goe c) (fun () -> gos b)
  | Ir.SFor (_, lo, hi, _, b) ->
      either (fun () -> List.find_map goe [lo; hi]) (fun () -> gos b)
  | Ir.SMatch (sc, cases) ->
      either
        (fun () -> goe sc)
        (fun () -> List.find_map gos (List.map snd cases))
  | Ir.SReturn e | Ir.SExpr e -> goe e
  | Ir.SLet (_, e, b) | Ir.SLetMut (_, e, b) ->
      either (fun () -> goe e) (fun () -> gos b)
  | Ir.SPragma (_, b) | Ir.SBlock b -> gos b
  (* Opaque: the native code is not visible to this walk. *)
  | Ir.SEmpty | Ir.SNative _ -> None

and lvalue_sync goe = function
  | Ir.LVar _ -> None
  | Ir.LArrayElem (_, i) -> goe i
  | Ir.LArrayElemExpr (a, i) -> List.find_map goe [a; i]
  | Ir.LRecordField (lv, _) -> lvalue_sync goe lv

(* The synchronising operation an expression contains directly, without
   following helper calls: the same walker, with no helper resolved. *)
let expr_barrier (e : Ir.expr) : string option =
  Option.map
    fst
    (expr_sync ~helper_body:(fun _ -> None) ~visited:(Hashtbl.create 1) e)

(** Lowering state *)
type state = {
  fun_map : (string, tparam list * texpr) Hashtbl.t;
  lowering_stack : (string, unit) Hashtbl.t;
  lowered_funs : (string, Ir.helper_func) Hashtbl.t;
      (** Lowered helper functions: name -> helper_func *)
  mutable lowered_funs_order : string list;
      (** Order in which functions were lowered (for dependency ordering) *)
  types : (string, (string * Ir.elttype) list) Hashtbl.t;
      (** Collected record types: type_name -> [(field_name, field_type); ...]
      *)
  variants : (string, (string * Ir.elttype list) list) Hashtbl.t;
      (** Collected variant types: type_name ->
          [(constructor_name, payload_types); ...] *)
  mod_consts : (string, Ir.var * Ir.expr) Hashtbl.t;
      (** Module-level constants, by name, with their LOWERED initializer
          (backlog-160). A helper body that names one must carry its own [SLet]:
          the kernel-body copy is in a different scope, and helpers are emitted
          out-of-line. See [prefix_referenced_consts]. *)
  mutable mod_consts_order : string list;
      (** Declaration order, reversed. Prefixing must be deterministic AND must
          respect dependency order — a later constant may reference an earlier
          one — so the prefix is emitted in declaration order, not hashtable
          order. *)
}

let create_state fun_map =
  {
    fun_map;
    lowering_stack = Hashtbl.create 8;
    lowered_funs = Hashtbl.create 8;
    lowered_funs_order = [];
    types = Hashtbl.create 8;
    variants = Hashtbl.create 8;
    mod_consts = Hashtbl.create 8;
    mod_consts_order = [];
  }

(* There is ONE id allocator PER ID SPACE, and the distinction is load-bearing.
   TERM-variable ids come from the typer's [Sarek_typed_ast.fresh_var_id]; TYPE
   variable ids come from [Sarek_types.fresh_tvar_id]. They are separate
   [Atomic]s, both starting at 0, so they are NOT interchangeable and a value
   from one is meaningless in the other's space.

   This note previously said only "There is ONE id allocator: fresh_var_id",
   which read as though that counter served everything — and while it said so,
   Sarek_typer really did build one tvar from it (backlog-183). Since
   [float_literal_ids] and [numeric_required_ids] are keyed on tvar ids and read
   inside [unify], that leak could reject a legal program. Enforced now by
   scripts/check-tvar-id-allocator.sh rather than by this paragraph. A
   third one used to appear to live here ([fresh_id] over a [next_var_id] field)
   and was deleted with its field — it had no caller, and a commit message that
   called it live was wrong. The tail-recursion transform draws from the typer
   directly, so a transform id cannot collide with a typer id by construction.
   The only other id convention is the NEGATIVE range for tuple temporaries
   below, disjoint from the typer's by sign. *)

(** Register the synthesized [_tup_*] record for a primitive-component tuple in
    the codegen types table, so a kernel-local slot typed by that record (see
    {!make_var}/{!slot_elttype_of_typ}) has its [struct] definition emitted.
    Idempotent; a no-op for non-tuple or non-primitive-tuple types (the latter
    is rejected at the slot-typing site by {!tuple_record_fields}). The
    realistic data sources for a local tuple (a tuple literal, an [if]/[match]
    whose branches are tuple literals, a tuple-typed vector element) already
    register it elsewhere; this call makes the binding site self-sufficient
    regardless. *)
let register_tuple_type (state : state) (ty : typ) : unit =
  match repr ty with
  | TTuple tys when List.for_all (fun t -> prim_component_elttype t <> None) tys
    ->
      let name, fields = tuple_record_fields tys in
      if not (Hashtbl.mem state.types name) then
        Hashtbl.add state.types name fields
  | _ -> ()

(** Register every record type reachable from [ty] in the codegen types table,
    so the struct-emitting backends write out its [struct] definition.

    Hoisted out of {!lower_kernel}, which applied it to PARAMETER types only.
    That was the whole reason a shared array of a record failed to COMPILE on
    OpenCL and Vulkan (backlog-206): in

    {[
      let%shared (s : tri) = 4l in
      if tid = 0l then s.(tid).a <- 7.0
    ]}

    [tri] appears nowhere but the shared declaration — no parameter carries it,
    and there is no record literal to route through [TERecord]'s registration —
    so nothing put it in [state.types] and the emitted kernel said
    [__local Test_tri s[4];] with no [Test_tri] anywhere above it. Measured:
    OpenCL "error: unknown type name 'Test_shared_record_slots_tri'", Vulkan a
    glslang syntax error at the declaration. The SAME kernel with a whole-slot
    store ([s.(tid) <- {a = ...}]) compiled and ran, because the literal
    registered the type — which is what made this look like a shared-memory gap
    rather than the type-collection gap it is.

    VARIANTS are deliberately NOT handled here, and the reason is narrower than
    it first looks. The common shape — a kernel that puts constructor
    applications into the array — is covered, because [TEConstr] registers the
    type into [state.variants]. What is NOT covered, stated rather than left to
    be discovered: copying a variant in from elsewhere, e.g.

    {[
      let%shared (s : color) = 4l in
      s.(tid) <- v.(tid)
    ]}

    over a variant-element vector parameter, contains no [TEConstr], and the
    [TVec] arm below bottoms out at [| _ -> ()] for [TVariant] — so on the
    struct-emitting backends that is the same undeclared-type-name failure this
    function fixes for records, still open for variants.

    Now MEASURED rather than reasoned, and the measurement moves the seam. The
    shared array is not what makes that shape fail. A kernel whose ONLY variant
    occurrence is a [color vector] PARAMETER, with no shared array anywhere and
    no [TEConstr] —

    {[
      fun (v : color vector) (out : float32 vector) ->
        match v.(tid) with Red -> out.(tid) <- 0.0 | Value x -> out.(tid) <- x
    ]}

    — already fails today, identically: [kern_types = []], OpenCL ×2 "unknown
    type name 'M_color'" on the PARAMETER declaration, Vulkan ×2 a glslang
    syntax error. So the gap is variant registration in general, not a
    shared-memory seam; the shared-array shape above is one instance of it, and
    it is one this function's records fix does not reach.

    It is still NOT fixed here, but not for the reason first written. "Adding a
    [TVariant] arm would change what gets emitted for ordinary variant
    parameters, unmeasured" is wrong where it matters: for a parameter-only
    variant there is nothing working to regress — that kernel does not compile.
    The real obstacle is that this function writes [state.types], the RECORD
    table, and a variant belongs in [state.variants]; a [TVariant] arm here
    would declare a variant as a record struct. And registration alone is not
    even sufficient: with the type unregistered the emitter also drops the
    match-arm payload binder and emits [out[tid] = x;] with no [x] declared
    (measured on the same kernel — the binder comes from [kern_variants], which
    [TEConstr] fills and this traversal does not touch). Fixing variants means
    routing to [state.variants], which is a change with its own evidence to
    gather, not a one-line arm here.

    The interpreter and PTX halves of backlog-206 DO handle [TVariant], so the
    treatment is deliberately uneven and this is where it is uneven. *)
let rec register_types_from_typ (state : state) (ty : typ) : unit =
  match repr ty with
  | TRecord (name, fields) ->
      if not (Hashtbl.mem state.types name) then begin
        let field_types =
          List.map (fun (n, t) -> (n, elttype_of_typ t)) fields
        in
        Hashtbl.add state.types name field_types
      end ;
      List.iter (fun (_, t) -> register_types_from_typ state t) fields
  | TVec elem_ty -> register_types_from_typ state elem_ty
  | TArr (elem_ty, _) -> register_types_from_typ state elem_ty
  | TTuple tys ->
      (* L13: register the synthesized record for a tuple aggregate so the
         codegen types table knows its field layout, mirroring records.
         Primitivity is checked on the SOURCE types (prim_component_elttype),
         never via elttype_of_typ, whose TTuple/TFun placeholder would let a
         nested tuple register as an int32 field. *)
      register_tuple_type state ty ;
      List.iter (register_types_from_typ state) tys
  | _ -> ()

(** Convert Sarek_ast.binop to Sarek_ir_ppx.binop *)
let ir_binop (op : binop) (_ty : typ) : Ir.binop =
  match op with
  | Add -> Ir.Add
  | Sub -> Ir.Sub
  | Mul -> Ir.Mul
  | Div -> Ir.Div
  | Mod -> Ir.Mod
  | Eq -> Ir.Eq
  | Ne -> Ir.Ne
  | Lt -> Ir.Lt
  | Le -> Ir.Le
  | Gt -> Ir.Gt
  | Ge -> Ir.Ge
  | And -> Ir.And
  | Or -> Ir.Or
  | Lsl -> Ir.Shl
  | Lsr ->
      (* Never reached: TEBinop (Lsr, _, _) is intercepted in lower_expr,
         which picks Lshr32 or Lshr64 from the operand type (see lower_lsr).
         Kept so this match stays a total map of Sarek_ast.binop. *)
      Ir.Lshr32
  | Asr -> Ir.Shr (* arithmetic shift; Ir.Shr is arithmetic on every backend *)
  | Land -> Ir.BitAnd
  | Lor -> Ir.BitOr
  | Lxor -> Ir.BitXor

(** Convert Sarek_ast.unop to Sarek_ir_ppx.unop *)
let ir_unop (op : unop) : Ir.unop =
  match op with Neg -> Ir.Neg | Not -> Ir.Not | Lnot -> Ir.BitNot

(** Convert memspace *)
let lower_memspace = function
  | Local -> Ir.Local
  | Shared -> Ir.Shared
  | Global -> Ir.Global

(** Create a var from typed var info. Uses {!slot_elttype_of_typ} (not the bare
    {!elttype_of_typ}) so a kernel-local binding of primitive-tuple type is
    typed by its synthesized [_tup_*] record rather than the placeholder [int] —
    the struct backends then declare and read the slot as the right compound
    type. Function-typed references still fall through to the placeholder. *)
let make_var name id ty mutable_ : Ir.var =
  {
    var_name = name;
    var_id = id;
    var_type = slot_elttype_of_typ ty;
    var_mutable = mutable_;
  }

(** Lower a declaration *)
let lower_decl ~mutable_ id name ty : Ir.decl =
  let v = make_var name id ty mutable_ in
  Ir.DLocal (v, None)

(** Transform a statement to ensure it returns a value. This adds SReturn to
    leaf statements without re-traversing the original AST. *)
let rec make_returning stmt =
  match stmt with
  | Ir.SReturn _ -> stmt (* Already returns *)
  | Ir.SExpr e -> Ir.SReturn e (* Expression -> return it *)
  | Ir.SIf (c, t, Some e) ->
      Ir.SIf (c, make_returning t, Some (make_returning e))
  | Ir.SIf (c, t, None) ->
      Ir.SIf (c, make_returning t, Some (Ir.SReturn (Ir.EConst Ir.CUnit)))
  | Ir.SMatch (e, cases) ->
      Ir.SMatch (e, List.map (fun (p, b) -> (p, make_returning b)) cases)
  | Ir.SSeq stmts -> (
      match List.rev stmts with
      | [] -> Ir.SReturn (Ir.EConst Ir.CUnit)
      | last :: rest -> Ir.SSeq (List.rev (make_returning last :: rest)))
  | Ir.SLet (v, e, body) -> Ir.SLet (v, e, make_returning body)
  | Ir.SLetMut (v, e, body) -> Ir.SLetMut (v, e, make_returning body)
  | Ir.SPragma (opts, body) -> Ir.SPragma (opts, make_returning body)
  | Ir.SFor _ | Ir.SWhile _ | Ir.SAssign _ | Ir.SBarrier | Ir.SWarpBarrier
  | Ir.SMemFence | Ir.SEmpty | Ir.SNative _ ->
      (* These are side-effect statements; return unit after *)
      Ir.SSeq [stmt; Ir.SReturn (Ir.EConst Ir.CUnit)]
  | Ir.SBlock body -> Ir.SBlock (make_returning body)

(** Lower [a lsr b] (logical, zero-filling shift right) to the logical-shift
    operator of the operand width: [Lshr64] for [int64], [Lshr32] otherwise.
    [Ir.Shr] is the arithmetic shift ([asr]) on every backend, so [lsr] has its
    own operators, which each backend emits as its native unsigned shift. Each
    operand is evaluated once, so any expression is accepted. Shift amounts
    outside [0 .. width-1] are unspecified, as in OCaml's
    [Int32.shift_right_logical]. *)
let lower_lsr (a_ir : Ir.expr) (b_ir : Ir.expr) (ty : Ir.elttype) : Ir.expr =
  let op = match ty with Ir.TInt64 -> Ir.Lshr64 | _ -> Ir.Lshr32 in
  Ir.EBinop (op, a_ir, b_ir)

(** Convert a typed expression to IR expression *)
let rec lower_expr (state : state) (te : texpr) : Ir.expr =
  incr ir_lower_expr_count ;
  (* Log progress every 10000 calls *)
  if !ir_lower_expr_count mod 10000 = 0 then
    Sarek_debug.log_to_file
      (Printf.sprintf "    [IR] lower_expr progress: %d" !ir_lower_expr_count) ;
  match te.te with
  | TEUnit -> Ir.EConst Ir.CUnit
  | TEBool b -> Ir.EConst (Ir.CBool b)
  | TEInt i -> Ir.EConst (Ir.CInt32 (Int32.of_int i))
  | TEInt32 i -> Ir.EConst (Ir.CInt32 i)
  | TEInt64 i -> Ir.EConst (Ir.CInt64 i)
  | TEFloat f -> (
      (* L17b: a bare float literal is lowered by its resolved type — float64 if
         context unified it to Float64, float32 otherwise (the default). *)
      match repr te.ty with
      | TReg Float64 -> Ir.EConst (Ir.CFloat64 f)
      | _ -> Ir.EConst (Ir.CFloat32 f))
  | TEDouble f -> Ir.EConst (Ir.CFloat64 f)
  | TEVar (name, id) -> (
      match repr te.ty with
      | TFun _ ->
          (* Function reference - just use the name *)
          let v = make_var name id te.ty false in
          Ir.EVar v
      | _ ->
          let v = make_var name id te.ty false in
          Ir.EVar v)
  | TEVecGet (vec, idx) -> (
      match vec.te with
      | TEVar (name, _) -> Ir.EArrayRead (name, lower_expr state idx)
      | _ -> Ir.EArrayReadExpr (lower_expr state vec, lower_expr state idx))
  | TEArrGet (arr, idx) -> (
      match arr.te with
      | TEVar (name, _) -> Ir.EArrayRead (name, lower_expr state idx)
      | _ -> Ir.EArrayReadExpr (lower_expr state arr, lower_expr state idx))
  | TEFieldGet (r, field, _) -> Ir.ERecordField (lower_expr state r, field)
  | TEBinop (Lsr, a, b) ->
      lower_lsr (lower_expr state a) (lower_expr state b) (elttype_of_typ te.ty)
  | TEBinop (And, a, b) ->
      (* Short-circuit && (audit finding H3): a strict Ir.And evaluates both
         operands eagerly on the PTX and Interpreter backends while the
         C-family backends emit C's short-circuiting &&, so the classic
         [i < n && a.(i) > 0.] bounds guard read out of bounds on PTX and
         raised on the Interpreter. Lowering to EIf gives every backend
         short-circuit semantics (the PTX EIf emitter already refuses to
         evaluate memory-reading/effectful branches speculatively). *)
      Ir.EIf (lower_expr state a, lower_expr state b, Ir.EConst (Ir.CBool false))
  | TEBinop (Or, a, b) ->
      (* Short-circuit || - see the && case above. *)
      Ir.EIf (lower_expr state a, Ir.EConst (Ir.CBool true), lower_expr state b)
  | TEBinop (((Eq | Ne) as op), a, b)
    when is_uncomparable_operand_typ a.ty || is_uncomparable_operand_typ b.ty ->
      (* backlog-194, post-monomorphisation backstop. The typer refuses an
         operand of [=]/[<>] at [infer_binop] — the same set, via the shared
         {!Sarek_types.is_uncomparable_operand_typ}, so the two gates cannot come to
         refuse different things — but it can only see the operand types it has
         AT THAT POINT. In the body of a polymorphic module-level helper
         (declared with the [sarek.module] attribute:
         [same (a : 'a) (b : 'a) : bool = a = b]) both are an unresolved tvar,
         and monomorphisation instantiates the body later without re-running
         [infer_binop]. Measured before this arm existed:
         calling that helper on two records compiled clean and emitted

           int same__Ranon_record_Ranon_record(anon_record a, anon_record b) {
             return (a == b);
           }

         which clang -x cl rejects ("invalid operands to binary expression").
         Here every type is resolved, so this arm is what makes the refusal
         total. It fires only for a shape the typer could not see; the ordinary
         shapes are refused earlier and never reach it. *)
      raise_aggregate_equality_error
        ~loc:(Sarek_ast.loc_to_ppxlib te.te_loc)
        ~what:(Sarek_error.binop_display_name op)
        ~ty:(if is_uncomparable_operand_typ a.ty then repr a.ty else repr b.ty)
  | TEBinop (op, a, b) ->
      Ir.EBinop (ir_binop op te.ty, lower_expr state a, lower_expr state b)
  | TEUnop (op, a) -> Ir.EUnop (ir_unop op, lower_expr state a)
  | TEApp (fn, args) -> (
      let args_ir = List.map (lower_expr state) args in
      match fn.te with
      | TEVar (name, _) when Hashtbl.mem state.fun_map name ->
          (* Module-level function call *)
          if Hashtbl.mem state.lowered_funs name then
            (* Already lowered - use cached *)
            Ir.EApp (Ir.EVar (make_var name 0 fn.ty false), args_ir)
          else if Hashtbl.mem state.lowering_stack name then
            (* Recursive call - emit by name *)
            Ir.EApp (Ir.EVar (make_var name 0 fn.ty false), args_ir)
          else
            (* First time - lower the function *)
            let params, body = Hashtbl.find state.fun_map name in
            let ret_ty = repr body.ty in
            (* Wrong-width class, 3rd instance: a module-level helper whose
               RETURN type is a primitive-component tuple ([let mk x y = (x, y)])
               must be typed through the data mapper, not the bare
               [elttype_of_typ] placeholder that collapses [TTuple]/[TFun] to
               [Ir.TInt32]. The body already lowers a primitive tuple literal to
               the synthesized [_tup_*] record (see the [TETuple] case), so a
               placeholder return type declared the helper int-returning while
               its body returned a compound — a silent miscompile. Routing
               through [slot_elttype_of_typ] lowers the return to that same
               [_tup_*] record end-to-end (backends already support an aggregate
               helper return; see the record-arg/ret helper path). Register the
               synthesized record so its [struct] definition is emitted even if
               no other site did. A non-primitive tuple return raises the located
               tuple-component error rather than miscompiling. *)
            register_tuple_type state ret_ty ;
            let name_of_helper = name in
            (* Captured HERE, where [body] is still the helper's texpr: inside the
               prefixing fold below, [body] is the accumulator statement and
               shadows it. *)
            let helper_loc = Sarek_ast.loc_to_ppxlib body.te_loc in
            Hashtbl.add state.lowering_stack name () ;
            let fun_body_ir = lower_stmt state body in
            Hashtbl.remove state.lowering_stack name ;
            (* Use make_returning to add return statements without re-traversing *)
            let fun_body_ir = make_returning fun_body_ir in
            (* backlog-160: give the helper its own copy of every module constant
               it references. Without this the emitted device function names an
               identifier declared only in the kernel body — see the header above
               [expr_names] for the emitted CUDA and for why hoisting to a
               top-level [const] is unsound.

               TRANSITIVE, and that is not decoration: a constant's initializer
               may reference an earlier constant, so a fixpoint is taken over the
               referenced set before prefixing. Prefixed in DECLARATION order, so
               a dependency is declared before its user. Only the constants
               actually referenced are prefixed — prefixing all of them would
               evaluate initializers the helper does not need and, worse, would
               drag an unreferenced barrier into the refusal path. *)
            (* The helper's PARAMETER names. They are binders exactly as much as
               [SLet]/[SLetMut]/[SFor] are, and the [expr_names] header above
               documents the redeclaration bug for those — the fix landed for
               locals (review on #362) and stopped one binder class short.

               Read off [params] here rather than [hf_params], which is not built
               until further down; both come from the same list, so there is no
               second source of truth. *)
            let param_names =
              List.map (fun (p : tparam) -> p.tparam_name) params
            in
            let referenced =
              let acc = Hashtbl.create 8 in
              (* Seeded with the parameter names, NOT [] — a parameter that
                 merely shares a module constant's name made the constant look
                 referenced, so its [SLet] got prefixed into a body that already
                 binds that identifier as a parameter. Two declarations of one
                 name in one flat scope.

                 MEASURED, per backend — this comment previously stated the
                 opposite and was left uncorrected when the test header was
                 fixed in 84fde09b: OpenCL and Vulkan give a LOUD compile error
                 ("redefinition of 'scale'"), while the Interpreter and Native
                 are CORRECT and do NOT silently ignore the argument. The silent
                 case is PTX, which allocates registers rather than emitting a
                 flat C scope of named locals, so the duplicate [SLet] never
                 collides textually and simply overwrites the parameter's
                 register. See the test header for the table and for how the
                 CUDA/PTX row was obtained (through ZLUDA, not native NVIDIA).

                 The refusal message below advises "pass the constant in as a
                 parameter", which was precisely the unchecked case — the
                 guidance walked the user into the defect. *)
              stmt_names fun_body_ir param_names acc ;
              let rec close () =
                let added = ref false in
                Hashtbl.iter
                  (fun name _ ->
                    match Hashtbl.find_opt state.mod_consts name with
                    | None -> ()
                    | Some (_, init) ->
                        let sub = Hashtbl.create 4 in
                        expr_names init [] sub ;
                        Hashtbl.iter
                          (fun n () ->
                            if
                              Hashtbl.mem state.mod_consts n
                              && not (Hashtbl.mem acc n)
                            then begin
                              Hashtbl.replace acc n () ;
                              added := true
                            end)
                          sub)
                  (Hashtbl.copy acc) ;
                if !added then close ()
              in
              close () ;
              acc
            in
            (* Names the helper binds anywhere, at any depth. A constant that is
               both referenced AND rebound cannot be prefixed: the backends emit
               [SLet] flat, so the prefix and the rebinding are two declarations
               of one identifier in one block. Refused below rather than emitted.
               Caught by review on #362. *)
            let body_binders =
              let acc = Hashtbl.create 8 in
              stmt_binders fun_body_ir acc ;
              acc
            in
            (* Parameters too, and this is not redundant with seeding
               [referenced] above. That seeding only covers a constant named
               DIRECTLY by the body. The transitive closure below also pulls in
               constants named by the INITIALIZER of a referenced constant, and
               those enter [referenced] regardless of what the parameters
               shadow — so a constant reachable only through another constant's
               initializer could still collide with a parameter. Present here,
               that case takes the refusal path instead of emitting the
               collision.

               Kept as a SEPARATE table from [body_binders] rather than merged
               into one, because the refusal message has to say which kind of
               binder collided and what to do about it, and those differ. For a
               body-local the advice is "rename the local, or pass the constant
               in as a parameter"; for a parameter that same advice is circular —
               the parameter IS the thing it would tell you to add. An earlier
               revision merged the two and emitted the body-local wording for
               both, so the parameter case was told to fix the collision by
               creating it. *)
            let param_binders =
              let acc = Hashtbl.create 8 in
              List.iter (fun n -> Hashtbl.replace acc n ()) param_names ;
              acc
            in
            (* Unreachable from source since #640: the typer renames a helper
               parameter or local that would hide a module constant apart (the
               binder becomes [name_k]; an inline module constant named like a
               kernel parameter is itself renamed), so a typed tree from
               [Sarek_typer] never has a binder named like a referenced
               constant. Both refusals below stay as a guard for a
               typed tree built otherwise; the body-local predicate is pinned
               by test_lower_ir_refusal_triggers, the parameter arm by
               nothing. *)
            (* [mod_consts_order] is in reverse declaration order, and each
               step wraps the body built so far, so the last-declared constant
               is wrapped first and the first-declared ends outermost: every
               [SLet] scopes over the constants declared after it, whose
               initializers may read it. Until #647 the list was in
               declaration order (the constants were registered last-first)
               and this fold took its [List.rev]; the two reversals cancelled. *)
            let fun_body_ir =
              List.fold_left
                (fun body name ->
                  if not (Hashtbl.mem referenced name) then body
                  else if Hashtbl.mem param_binders name then
                    (* The colliding binder is a PARAMETER. Note the helper does
                       not necessarily name the constant itself: the seeding
                       above removes a directly-named one from [referenced], so
                       the way a parameter-named constant still gets here is
                       through the initializer of some OTHER constant the helper
                       does reference. Hence "directly or through" rather than a
                       flat "references", which would be a claim wider than what
                       was measured. *)
                    Ppxlib.Location.raise_errorf
                      ~loc:helper_loc
                      "Helper %S has a parameter named %S, and module constant \
                       %S is needed inside the helper (either named there \
                       directly or reached through the initializer of another \
                       constant the helper uses). To be visible, the constant \
                       has to be declared inside the helper body, and the \
                       generated device code declares locals in one flat scope \
                       alongside the parameters — so that would put two \
                       declarations of %S in the same block. Rename the \
                       PARAMETER %S, or rename the module constant. Note that \
                       passing the constant in as a parameter is NOT a fix \
                       here: a parameter of that name is what collides."
                      name_of_helper
                      name
                      name
                      name
                      name
                  else if Hashtbl.mem body_binders name then
                    Ppxlib.Location.raise_errorf
                      ~loc:helper_loc
                      "Helper %S both references module constant %S and binds \
                       a local of the same name. The constant has to be \
                       declared inside the helper to be visible there, and the \
                       generated device code declares locals in one flat \
                       scope, so that would emit two declarations of %S in the \
                       same block. Rename the local, or pass the constant in \
                       as a parameter of %S."
                      name_of_helper
                      name
                      name
                      name_of_helper
                  else
                    match Hashtbl.find_opt state.mod_consts name with
                    | None -> body
                    | Some (v, init) -> (
                        (* Followed through the helpers the initializer calls
                           (#647): [let sync x = block_barrier (); x in
                           let c1 = sync 11l in ...] carries no intrinsic in
                           [c1]'s own initializer, and the barrier still ran
                           once per call of every helper reading [c1], under
                           that call's control. *)
                        let helper_body n =
                          Option.map
                            (fun (hf : Ir.helper_func) -> hf.Ir.hf_body)
                            (Hashtbl.find_opt state.lowered_funs n)
                        in
                        match
                          expr_sync
                            ~helper_body
                            ~visited:(Hashtbl.create 4)
                            init
                        with
                        | Some (intr, via) ->
                            (* Duplicating a barrier per call site changes
                               convergence, so this is refused rather than
                               silently changed. Names both the constant and the
                               intrinsic: "a barrier somewhere" is not actionable.

                               LOCATED at the helper's body, not
                               [Location.none]. The first version passed
                               [Location.none] while the commit message and the
                               PR body both claimed "a located error" — the claim
                               was wider than the code, and a refusal the user
                               cannot place in their source is barely better than
                               a silent one. This file already threads real
                               locations for comparable refusals (the [lsr] error
                               and the shared-memory rejections), so there was no
                               reason to drop it here. Caught by review on #362. *)
                            Ppxlib.Location.raise_errorf
                              ~loc:helper_loc
                              "Module constant %S is referenced by helper %S \
                               and its initializer calls %S%s, a synchronising \
                               operation. Making it visible to the helper \
                               means evaluating the initializer once per call, \
                               which would execute %S once per call site and \
                               change convergence. Move the value into a \
                               parameter of %S, or compute it in the kernel \
                               body and pass it in."
                              name
                              name_of_helper
                              intr
                              (match via with
                              | [] -> ""
                              | _ ->
                                  " (through helper " ^ String.concat " -> " via
                                  ^ ")")
                              intr
                              name_of_helper
                        | None -> Ir.SLet (v, init, body)))
                fun_body_ir
                state.mod_consts_order
            in
            (* Convert tparam list to var list *)
            (* backlog-158: the parameter's identity is the TYPER's id, not its
               position. This was [List.mapi] handing each parameter its index
               while [p.tparam_id] — the id every use site inside the body
               carries — was destructured and discarded. The interpreter's
               [lookup_var] resolves by id before name, so a reference resolved to
               whichever parameter occupied that slot, and the name fallback was
               silently load-bearing: it only rescued the cases where the id
               lookup missed entirely.

               Wrong exactly for 1 <= c <= n-1, where c is the global typer
               counter when these parameters are allocated and n their count
               (c = 0 makes positional and typer ids coincide by accident; c >= n
               makes every lookup miss and fall back safely). A module constant
               declared ahead of the helper puts c at 1, which is why the probe
               needs one and why it must be the first kernel in a fresh file — the
               counter is global and persists.

               Measured, not reasoned: `combine a b c d = a +. b +. c` with
               arguments 1 2 3 4 returned 9 on the Interpreter and 6 on OpenCL,
               Vulkan and Native. Safe to change because every other consumer of
               [hf_params] keys by NAME (PTX, GLSL, WGSL, inline_vec) and no
               golden pins these ids. *)
            let hf_params =
              List.map
                (fun (p : tparam) ->
                  make_var p.tparam_name p.tparam_id p.tparam_type false)
                params
            in
            let helper_func : Ir.helper_func =
              {
                hf_name = name;
                hf_params;
                hf_ret_type = slot_elttype_of_typ ret_ty;
                hf_body = fun_body_ir;
              }
            in
            Hashtbl.add state.lowered_funs name helper_func ;
            state.lowered_funs_order <- name :: state.lowered_funs_order ;
            Ir.EApp (Ir.EVar (make_var name 0 fn.ty false), args_ir)
      | _ -> Ir.EApp (lower_expr state fn, args_ir))
  | TERecord (name, fields) ->
      (* Register the record type if not already registered *)
      if not (Hashtbl.mem state.types name) then begin
        let field_types =
          List.map (fun (n, e) -> (n, elttype_of_typ e.ty)) fields
        in
        Hashtbl.add state.types name field_types
      end ;
      Ir.ERecord (name, List.map (fun (n, e) -> (n, lower_expr state e)) fields)
  | TEConstr (ty_name, constr, arg) ->
      (* Register the variant type if not already registered.
         Get constructors from the expression's type (which has full variant info) *)
      if not (Hashtbl.mem state.variants ty_name) then begin
        match repr te.ty with
        | TVariant (_, constrs) ->
            let constr_types =
              List.map
                (fun (cname, ty_opt) -> (cname, constr_payload_elttypes ty_opt))
                constrs
            in
            Hashtbl.add state.variants ty_name constr_types
        | _ -> ()
      end ;
      (* Flatten a multi-argument constructor's tuple payload into one IR
         argument per component, matching the flattened field registration
         above and the multi-binder pattern side. A literal tuple whose
         components are all scalar primitives is the shape the typer produces
         for [MkPair (a, b)]; everything else stays a single argument. *)
      let args =
        match arg with
        | None -> []
        | Some {te = TETuple comps; ty = tup_ty; _}
          when match repr tup_ty with
               | TTuple tys -> List.for_all is_scalar_prim_typ tys
               | _ -> false ->
            List.map (lower_expr state) comps
        | Some e -> [lower_expr state e]
      in
      Ir.EVariant (ty_name, constr, args)
  | TETuple exprs -> (
      (* L13: a tuple literal whose components are scalar primitives is lowered
         to the same synthesized record ([_0], [_1], ...) used for tuple vector
         elements. This carries the nominal type name so struct-based backends
         (OpenCL/GLSL/CUDA/Metal) emit a typed compound literal rather than a
         bare, type-less brace initializer, and it matches what a tuple vector
         slot stores.

         backlog-194: a NON-primitive tuple used to fall through to the generic
         [Ir.ETuple], and every C-family emitter renders that node as a bare,
         type-less brace list — measured on this tree, `(a, (b, c)) = (a, (b,
         c))` inside an `if` emitted

           if (({src[tid], (_tup_float32_float32){...}} == {src[tid], ...}))

         which clang -x cl rejects with "expected ';' after expression". Every
         OTHER consumer of a non-primitive tuple already raises the located
         tuple-component error (the vector-element path, the kernel-local slot
         path via {!slot_elttype_of_typ}/{!make_var}, and the match-scrutinee
         guard in {!lower_stmt}); this arm was the one hole, so the invariant
         "no non-primitive tuple reaches the IR" was not total. It is now:
         raising here makes [Ir.ETuple] unproducible by this lowering. The node
         itself stays in the IR type — the PTX and C emitters keep their arms,
         and IR built directly (snapshots, unit tests) can still carry it. *)
      match repr te.ty with
      | TTuple tys
        when List.for_all (fun t -> prim_component_elttype t <> None) tys ->
          let comps =
            List.map
              (fun t ->
                match prim_component_elttype t with
                | Some e -> e
                | None -> assert false (* guarded above *))
              tys
          in
          let name = tuple_record_name comps in
          if not (Hashtbl.mem state.types name) then
            Hashtbl.add
              state.types
              name
              (List.mapi (fun i e -> (tuple_field_name i, e)) comps) ;
          Ir.ERecord
            ( name,
              List.mapi
                (fun i e -> (tuple_field_name i, lower_expr state e))
                exprs )
      | _ ->
          raise_tuple_component_error ~loc:(Sarek_ast.loc_to_ppxlib te.te_loc))
  | TEGlobalRef (name, ty) ->
      let v = make_var name 0 ty false in
      Ir.EVar v
  | TEIntrinsicConst ref -> (
      match ref with
      | Sarek_env.IntrinsicRef (path, name) -> Ir.EIntrinsic (path, name, [])
      | Sarek_env.CorePrimitiveRef name -> Ir.EIntrinsic ([], name, []))
  (* The two f16 width conversions are the only primitives that lower to a
     typed IR cast instead of an intrinsic call. Going through [ECast] (rather
     than an [EIntrinsic] carrying a device format string) is what lets each
     backend emit its own documented narrowing -- CUDA/HIP __float2half, and on
     the interpreter a narrowing through Sarek_float16 -- and it is also what
     makes [Sarek_ir_analysis.kernel_uses_float16] see the conversion, since its
     leaf inspects [ECast] target types. See the "conv_f16" primitives in
     Sarek_core_primitives.ml. *)
  | TEIntrinsicFun (Sarek_env.CorePrimitiveRef "float16_of_float32", _, [arg])
    ->
      Ir.ECast (Ir.TFloat16, lower_expr state arg)
  | TEIntrinsicFun (Sarek_env.CorePrimitiveRef "float32_of_float16", _, [arg])
    ->
      Ir.ECast (Ir.TFloat32, lower_expr state arg)
  (* The warp shuffles are overloaded in the front end and TYPED in the IR: the
     value type is appended to the name (Sarek_warp.ir_name), so no backend has
     to infer the type of an operand expression to pick a spelling. Types are
     final here; an unresolved or unsupported one is a compile-time error. *)
  | TEIntrinsicFun (Sarek_env.CorePrimitiveRef name, _, args)
    when Sarek_core_primitives.is_warp_shuffle name ->
      let value_type =
        match repr te.ty with
        | TPrim TInt32 -> Sarek_warp.I32
        | TReg Float32 -> Sarek_warp.F32
        | TReg Float64 -> Sarek_warp.F64
        | other ->
            Location.raise_errorf
              ~loc:(Sarek_ast.loc_to_ppxlib te.te_loc)
              "%s shuffles int32, float32 or float64 values; got %s"
              name
              (Format.asprintf "%a" Sarek_types.pp_typ other)
      in
      let op = Option.get (Sarek_warp.op_of_user_name name) in
      Ir.EIntrinsic
        ([], Sarek_warp.ir_name op value_type, List.map (lower_expr state) args)
  | TEIntrinsicFun (ref, _conv, args) -> (
      match ref with
      | Sarek_env.IntrinsicRef (path, name) ->
          Ir.EIntrinsic (path, name, List.map (lower_expr state) args)
      | Sarek_env.CorePrimitiveRef name ->
          Ir.EIntrinsic ([], name, List.map (lower_expr state) args))
  (* If-then-else as expression (returns a value) *)
  | TEIf (cond, then_, Some else_) ->
      Ir.EIf
        (lower_expr state cond, lower_expr state then_, lower_expr state else_)
  | TEIf (cond, then_, None) ->
      (* No else branch - only valid for unit-returning expressions *)
      Ir.EIf (lower_expr state cond, lower_expr state then_, Ir.EConst Ir.CUnit)
  (* Match as expression *)
  | TEMatch (e, _)
    when (match repr e.ty with TTuple _ -> true | _ -> false)
         && not (is_primitive_tuple e.ty) ->
      (* Same non-primitive tuple-scrutinee guard as the statement path (see
         {!lower_stmt}); reachable when a non-primitive tuple match is used in
         value position. *)
      raise_tuple_component_error ~loc:(Sarek_ast.loc_to_ppxlib e.te_loc)
  | TEMatch (e, cases) ->
      let ir_cases =
        List.map
          (fun (pat, body) -> (lower_pattern pat, lower_expr state body))
          cases
      in
      Ir.EMatch (lower_expr state e, ir_cases)
  (* These expression forms require statement context - should be caught by typer *)
  | TEVecSet _ | TEArrSet _ | TEFieldSet _ | TEAssign _ | TELet _ | TELetRec _
  | TELetMut _ | TEFor _ | TEWhile _ | TESeq _ | TEReturn _ | TECreateArray _
  | TENative _ | TEPragma _ | TELetShared _ | TESuperstep _ | TEOpen _ ->
      failwith
        "Internal error: lower_expr called with statement-only expression. \
         This should have been caught by the type checker."

(** Convert a typed expression to IR statement *)
and lower_stmt (state : state) (te : texpr) : Ir.stmt =
  incr ir_lower_stmt_count ;
  match te.te with
  | TEUnit -> Ir.SEmpty
  | TESeq [] -> Ir.SEmpty
  | TESeq [e] -> lower_stmt state e
  | TESeq es -> Ir.SSeq (List.map (lower_stmt state) es)
  | TEVecSet (vec, idx, value) -> (
      match vec.te with
      | TEVar (name, _id) ->
          Ir.SAssign
            (Ir.LArrayElem (name, lower_expr state idx), lower_expr state value)
      | _ ->
          (* Complex base expression - use LArrayElemExpr *)
          Ir.SAssign
            ( Ir.LArrayElemExpr (lower_expr state vec, lower_expr state idx),
              lower_expr state value ))
  | TEArrSet (arr, idx, value) -> (
      match arr.te with
      | TEVar (name, _id) ->
          Ir.SAssign
            (Ir.LArrayElem (name, lower_expr state idx), lower_expr state value)
      | _ ->
          (* Complex base expression - use LArrayElemExpr *)
          Ir.SAssign
            ( Ir.LArrayElemExpr (lower_expr state arr, lower_expr state idx),
              lower_expr state value ))
  | TEFieldSet (r, field, _, value) ->
      let lv = lower_lvalue state r field in
      Ir.SAssign (lv, lower_expr state value)
  | TEAssign (name, id, value) ->
      let v = make_var name id value.ty true in
      Ir.SAssign (Ir.LVar v, lower_expr state value)
  | TELet (name, id, value, body) -> (
      match value.te with
      (* Special case: create_array - need proper array declaration *)
      | TECreateArray (size, elem_ty, mem) ->
          let size_ir = lower_expr state size in
          (* Same REASON as [TELetShared] below — the element type may appear
             NOWHERE else in the kernel, and an unregistered record element
             emits a declaration naming a struct that was never defined — but
             NOT the same position in its arm, and the difference is worth
             stating. [TELetShared] registers AFTER its tuple/function refusals;
             this site has no refusals, so a [create_array n Local] with a
             primitive-component TUPLE element type now also registers the
             synthesized [_tup_*] record, where the declaration itself still
             collapses to [TInt32] through [elttype_of_typ]. The emitted kernel
             gains an unreferenced struct typedef it did not have before. That
             is inert output, not a behaviour change a program can observe, and
             it is recorded here rather than special-cased. *)
          register_types_from_typ state elem_ty ;
          let v = make_var name id (TArr (elem_ty, mem)) false in
          let body_ir = lower_stmt state body in
          Ir.SLet
            ( v,
              Ir.EArrayCreate
                (elttype_of_typ elem_ty, size_ir, memspace_of_memspace mem),
              body_ir )
      (* Normal let binding *)
      | _ ->
          register_tuple_type state value.ty ;
          let v = make_var name id value.ty false in
          Ir.SLet (v, lower_expr state value, lower_stmt state body))
  | TELetMut (name, id, value, body) ->
      register_tuple_type state value.ty ;
      let v = make_var name id value.ty true in
      Ir.SLetMut (v, lower_expr state value, lower_stmt state body)
  | TELetRec (name, _id, params, fn_body, cont) ->
      (* Register function in fun_map for later inlining when called *)
      Hashtbl.add state.fun_map name (params, fn_body) ;
      lower_stmt state cont
  | TEIf (cond, then_, else_opt) ->
      Ir.SIf
        ( lower_expr state cond,
          lower_stmt state then_,
          Option.map (lower_stmt state) else_opt )
  | TEFor (var, id, lo, hi, dir, body) ->
      let v = make_var var id (TPrim TInt32) false in
      let ir_dir = match dir with Upto -> Ir.Upto | Downto -> Ir.Downto in
      Ir.SFor
        ( v,
          lower_expr state lo,
          lower_expr state hi,
          ir_dir,
          lower_stmt state body )
  | TEWhile (cond, body) ->
      Ir.SWhile (lower_expr state cond, lower_stmt state body)
  | TEMatch (e, [({tpat = TPTuple pats; _}, body)])
    when is_primitive_tuple e.ty
         && List.for_all
              (fun p ->
                match p.tpat with TPVar _ | TPAny -> true | _ -> false)
              pats ->
      (* L13: a single-arm tuple-pattern match is not a variant dispatch; the
         C-like backends (OpenCL/GLSL/CUDA/Metal) would otherwise emit a bogus
         [switch (x.tag)]. Rewrite it to a record destructure: bind the
         scrutinee once, then bind each component to its [_i] field. This works
         uniformly on every backend (field access is already supported). *)
      register_tuple_type state e.ty ;
      let rec_elt = slot_elttype_of_typ e.ty in
      incr tuple_tmp_counter ;
      let tmp_name = Printf.sprintf "__sarek_tup_%d" !tuple_tmp_counter in
      let tmp_var : Ir.var =
        {
          var_name = tmp_name;
          var_id = - !tuple_tmp_counter;
          var_type = rec_elt;
          var_mutable = false;
        }
      in
      let body_ir = lower_stmt state body in
      let bound =
        List.fold_right
          (fun (i, p) acc ->
            match p.tpat with
            | TPVar (name, id) ->
                let field =
                  Ir.ERecordField (Ir.EVar tmp_var, tuple_field_name i)
                in
                Ir.SLet (make_var name id p.tpat_ty false, field, acc)
            | _ -> acc)
          (List.mapi (fun i p -> (i, p)) pats)
          body_ir
      in
      Ir.SLet (tmp_var, lower_expr state e, bound)
  | TEMatch (e, _)
    when (match repr e.ty with TTuple _ -> true | _ -> false)
         && not (is_primitive_tuple e.ty) ->
      (* A tuple-typed match scrutinee that did NOT take the primitive
         single-arm destructure path above is a NON-PRIMITIVE tuple (nested
         tuple / record / vector / function component), reachable with a
         non-variable scrutinee that never passes through [slot_elttype_of_typ]
         (e.g. [let ((a, b), c) = ((x, y), z) in ...], which the parser desugars
         to this match, or the equivalent [match] spelling). Without this guard
         it would lower to [Ir.ETuple] + an [SMatch] and die as a confusing
         backend C error ([switch ((...).tag)]). Raise the same located
         tuple-component error the slot path raises. Only tuple scrutinees reach
         here; variant matches have a [TVariant] scrutinee and fall through. *)
      raise_tuple_component_error ~loc:(Sarek_ast.loc_to_ppxlib e.te_loc)
  | TEMatch (e, cases) ->
      let ir_cases =
        List.map
          (fun (pat, body) -> (lower_pattern pat, lower_stmt state body))
          cases
      in
      Ir.SMatch (lower_expr state e, ir_cases)
  | TEReturn e -> Ir.SReturn (lower_expr state e)
  | TEPragma (opts, body) ->
      Sarek_launch_bounds.reject_misplaced
        ~loc:(Sarek_ast.loc_to_ppxlib te.te_loc)
        opts ;
      Ir.SPragma (opts, lower_stmt state body)
  | TELetShared (name, id, elem_ty, size_opt, body) ->
      (* Shared memory declaration: __shared__ type name[size]; or __local type name[size]; *)
      let size_ir =
        match size_opt with
        | Some size -> lower_expr state size
        | None ->
            (* Refused by the typer (#450); a size-less shared array has no
               constant extent. *)
            invalid_arg "Sarek_lower_ir: let%shared without a size"
      in
      let v = make_var name id (TArr (elem_ty, Sarek_types.Shared)) false in
      (* Sibling of the helper-return wrong-width fix, REJECTED (round 2). A
         [let%shared] whose ELEMENT type is a tuple/function was originally typed
         by the bare [elttype_of_typ] placeholder, which collapses [TTuple]/[TFun]
         to [Ir.TInt32] — a silent scalar-collapse miscompile. Routing it through
         [slot_elttype_of_typ] to the synthesized [_tup_*] record (as data slots
         do) was attempted, but a compound in shared memory is NOT supported by
         the whole backend fleet: the PTX backend raises "unsupported construct:
         btype of custom type" and Native raises "Cannot create default value for
         this type" (proven on hardware: OpenCL/Vulkan/Interpreter passed,
         CUDA/PTX-under-ZLUDA and Native failed; the rejection is locked by
         sarek/tests/negative/test_shared_tuple.ml). Shipping a route that
         miscompiles on shared-capable
         devices is worse than a clean rejection, so a tuple/function shared
         element is a located compile error, mirroring [lower_param]'s
         parameter-boundary rejection. (Aggregate shared arrays are a follow-up
         needing per-backend struct-in-__shared__ support first.) *)
      (match repr elem_ty with
      | TTuple _ ->
          Ppxlib.Location.raise_errorf
            ~loc:(Sarek_ast.loc_to_ppxlib te.te_loc)
            "Tuple-typed shared-memory arrays are not supported; declare \
             separate scalar [let%%shared] arrays for each component (a \
             compound in shared memory is not supported across the CUDA/PTX \
             and Native backends)."
      | TFun _ ->
          Ppxlib.Location.raise_errorf
            ~loc:(Sarek_ast.loc_to_ppxlib te.te_loc)
            "Function-typed shared-memory arrays are not supported."
      | _ -> ()) ;
      (* backlog-206. A record element type reaches the struct-emitting backends
         ONLY if it is in [state.types]; the shared declaration is the one place
         a type can appear with nothing else to register it. See
         {!register_types_from_typ}. *)
      register_types_from_typ state elem_ty ;
      let elem_ir = elttype_of_typ elem_ty in
      (* Use EArrayCreate with Shared memspace - codegen will emit proper declaration *)
      Ir.SLet
        (v, Ir.EArrayCreate (elem_ir, size_ir, Ir.Shared), lower_stmt state body)
  | TESuperstep (_name, _divergent, step_body, cont) ->
      (* Wrap step_body in SBlock to create C scope for variable isolation *)
      Ir.SSeq
        [
          Ir.SBlock (lower_stmt state step_body);
          Ir.SBarrier;
          lower_stmt state cont;
        ]
  | TEOpen (_path, body) -> lower_stmt state body
  | TECreateArray (_size, _elem_ty, _mem) ->
      (* Standalone array creation - just emit unit *)
      Ir.SExpr (Ir.EConst Ir.CUnit)
  | TENative {gpu; ocaml} -> Ir.SNative {gpu; ocaml}
  (* Pure expressions as statements *)
  | TEBool _ | TEInt _ | TEInt32 _ | TEInt64 _ | TEFloat _ | TEDouble _
  | TEVar _ | TEVecGet _ | TEArrGet _ | TEFieldGet _ | TEBinop _ | TEUnop _
  | TEApp _ | TERecord _ | TEConstr _ | TETuple _ | TEGlobalRef _
  | TEIntrinsicConst _ | TEIntrinsicFun _ ->
      Ir.SExpr (lower_expr state te)

and lower_lvalue (state : state) (r : texpr) (field : string) : Ir.lvalue =
  match r.te with
  | TEVar (name, id) ->
      let v = make_var name id r.ty false in
      Ir.LRecordField (Ir.LVar v, field)
  | TEFieldGet (base, inner_field, _) ->
      Ir.LRecordField (lower_lvalue state base inner_field, field)
  | TEVecGet (vec, idx) -> (
      match vec.te with
      | TEVar (name, _) ->
          Ir.LRecordField (Ir.LArrayElem (name, lower_expr state idx), field)
      | _ ->
          Ir.LRecordField
            ( Ir.LArrayElemExpr (lower_expr state vec, lower_expr state idx),
              field ))
  | TEArrGet (arr, idx) -> (
      match arr.te with
      | TEVar (name, _) ->
          Ir.LRecordField (Ir.LArrayElem (name, lower_expr state idx), field)
      | _ ->
          Ir.LRecordField
            ( Ir.LArrayElemExpr (lower_expr state arr, lower_expr state idx),
              field ))
  | _ ->
      failwith
        "Internal error: lower_lvalue called with non-lvalue expression. This \
         should have been caught by the type checker."

and lower_pattern (pat : tpattern) : Ir.pattern =
  match pat.tpat with
  | TPAny -> Ir.PWild
  | TPVar (name, _) -> Ir.PConstr ("", [name])
  | TPConstr (_ty_name, constr, arg_pat) ->
      let vars =
        match arg_pat with None -> [] | Some p -> extract_pattern_vars p
      in
      Ir.PConstr (constr, vars)
  | TPTuple pats ->
      Ir.PConstr ("tuple", List.concat_map extract_pattern_vars pats)

and extract_pattern_vars (pat : tpattern) : string list =
  match pat.tpat with
  | TPAny -> ["_"]
  | TPVar (name, _) -> [name]
  | TPConstr (_, _, Some p) -> extract_pattern_vars p
  | TPConstr (_, _, None) -> []
  | TPTuple pats -> List.concat_map extract_pattern_vars pats

(** Convert a kernel parameter to IR declaration *)
let lower_param (p : tparam) : Ir.decl =
  (match repr p.tparam_type with
  | TReg Float16 ->
      (* #57 slice 1: the delivered surface is `float16 vector`, NOT a scalar
         f16 parameter — and nothing else in the pipeline stops one.

         It type-checks, and Sarek_ir_cuda maps it to a by-value `__half`
         formal. But [Execute.vector_arg] has no float16 constructor, so the
         only way to supply an argument is [Float32 f], which becomes
         [ArgFloat32] and pushes a 4-byte C float whose address the device then
         reads as a 2-byte __half. Executed on gfx1100 with
         `fun (out : float16 vector) (s : float16) -> out.(tid) <- s` and
         `Float32 3.14159`: HIP produced 0.000476837158 with no error raised,
         while the interpreter produced the correct 3.140625 — the two oracles
         silently disagreed, which is the exact property test_hip_f16 exists to
         guarantee.

         Same class as the f16 rejections already in place for record fields
         (Sarek_ir_layout), SoA fields (Soa.ml) and whole kernels (the five
         backend gates); scalar params were the hole. *)
      Ppxlib.Location.raise_errorf
        ~loc:Ppxlib.Location.none
        "Kernel parameter %S has type float16: f16 is a storage-only element \
         type and cannot be a scalar kernel parameter. Pass a float32 scalar \
         and narrow inside the kernel with float16_of_float32, or use a \
         `float16 vector`."
        p.tparam_name
  | TTuple _ ->
      Ppxlib.Location.raise_errorf
        ~loc:Ppxlib.Location.none
        "Tuple-typed kernel parameters are not supported; pass components as \
         separate parameters."
  | TFun _ ->
      Ppxlib.Location.raise_errorf
        ~loc:Ppxlib.Location.none
        "Function-typed kernel parameters are not supported."
  | TArr (t, _) -> (
      (* An array of tuples or functions would silently collapse to TInt32 in
         elttype_of_typ (wrong stride, garbage layout) — reject at the
         formal-parameter boundary. (L13: local-array-of-tuple aggregate
         support is a follow-up; only global vector elements are lowered.) *)
      match repr t with
      | TTuple _ ->
          Ppxlib.Location.raise_errorf
            ~loc:Ppxlib.Location.none
            "Arrays of tuples are not supported as kernel parameters; declare \
             a record type with [@@@@sarek.type] instead, or use a vector."
      | TFun _ ->
          Ppxlib.Location.raise_errorf
            ~loc:Ppxlib.Location.none
            "Arrays of functions are not supported as kernel parameters."
      | _ -> ())
  | TVec t -> (
      match repr t with
      | TFun _ ->
          Ppxlib.Location.raise_errorf
            ~loc:Ppxlib.Location.none
            "Vectors of functions are not supported as kernel parameters."
      | TTuple tys ->
          (* L13: a vector of tuples is lowered to a vector of the synthesized
             packed record; validate the components eagerly for a clear error. *)
          ignore (tuple_record_fields tys)
      | _ -> ())
  | _ -> ()) ;
  let elt =
    match repr p.tparam_type with
    | TVec t -> Ir.TVec (slot_elttype_of_typ t)
    | _ -> elttype_of_typ p.tparam_type
  in
  let v =
    {
      Ir.var_name = p.tparam_name;
      var_id = p.tparam_id;
      var_type = elt;
      var_mutable = false;
    }
  in
  if p.tparam_is_vec then
    let elem_ty =
      match repr p.tparam_type with TVec t -> slot_elttype_of_typ t | _ -> elt
    in
    Ir.DParam (v, Some {arr_elttype = elem_ty; arr_memspace = Ir.Global})
  else Ir.DParam (v, None)

(** Lower a complete kernel *)
let lower_kernel (kernel : tkernel) : Ir.kernel =
  (* Reset and log counters *)
  ir_lower_expr_count := 0 ;
  ir_lower_stmt_count := 0 ;
  let kern_name = Option.value kernel.tkern_name ~default:"anon" in
  Sarek_debug.log_to_file
    (Printf.sprintf "  [IR] lower_kernel start: %s" kern_name) ;
  (* Build fun_map from module items (local + registry) *)
  let fun_map = Hashtbl.create 8 in
  let all_mod_items = kernel.tkern_module_items in
  List.iter
    (function
      | TMFun (name, _, params, body) ->
          Hashtbl.replace fun_map name (params, body)
      | _ -> ())
    all_mod_items ;
  let state = create_state fun_map in

  (* Register record types from parameter types (especially vector element
     types). The traversal itself is top-level ({!register_types_from_typ}) so
     that the kernel-array declaration sites can reach it too — see the note
     there on the shared-array-of-record compile failure that came of it being
     applied to parameters only. *)
  List.iter
    (fun (p : tparam) -> register_types_from_typ state p.tparam_type)
    kernel.tkern_params ;

  (* Lower module-level constants, in SOURCE order (#647): an explicit
     [fold_left], so the order does not rest on how a [List] map evaluates.
     Each constant scopes
     over the constants after it and over the kernel body: an [SLet] with an
     empty body followed by the rest of a sequence is out of scope there by the
     IR's semantics (the PTX emitter refused every later use, #632). The [SLet]
     chain is built from this list below, once the body is lowered. *)
  let module_consts =
    List.fold_left
      (fun acc item ->
        match item with
        | TMConst (name, id, ty, expr) ->
            let v = make_var name id ty false in
            let init = lower_expr state expr in
            (* backlog-160: record it so a helper body that names this constant
               can carry its own SLet. Populated HERE, while the kernel-body copy
               is built, which is before the body is lowered — and helpers are
               lowered lazily FROM the body, so by the time any helper needs a
               constant, every constant is registered.

               The residual ordering case: a helper can also be lowered while a
               CONSTANT's own initializer is lowered (a constant may call a
               module function). At that moment only the constants declared
               before it are in the table, so such a helper gets only the
               earlier ones. That is the correct scope — OCaml's own scoping
               gives the initializer access to earlier bindings only — and it
               holds only because the initializers are lowered in source order:
               a [List.fold_right] here lowered them last-first, so such a
               helper saw only the LATER constants and read an earlier one
               undeclared (#647). A helper referencing a LATER constant is not
               expressible. *)
            Hashtbl.replace state.mod_consts name (v, init) ;
            state.mod_consts_order <- name :: state.mod_consts_order ;
            (v, init) :: acc
        | TMFun _ -> acc)
      []
      all_mod_items
    |> List.rev
  in

  (* Lower body *)
  let max_threads, kernel_body = Sarek_launch_bounds.peel kernel.tkern_body in
  let body_ir = lower_stmt state kernel_body in
  Sarek_debug.log_to_file
    (Printf.sprintf
       "  [IR] lower_kernel done: %s (expr=%d, stmt=%d)"
       kern_name
       !ir_lower_expr_count
       !ir_lower_stmt_count) ;
  let full_body =
    List.fold_right
      (fun (v, init) body -> Ir.SLet (v, init, body))
      module_consts
      body_ir
  in

  (* Collect types from state *)
  let types_list =
    Hashtbl.fold (fun name fields acc -> (name, fields) :: acc) state.types []
  in
  (* Collect variant types from state *)
  let variants_list =
    Hashtbl.fold
      (fun name constrs acc -> (name, constrs) :: acc)
      state.variants
      []
  in
  (* Collect helper functions from state, in dependency order *)
  let funcs_list =
    List.rev state.lowered_funs_order
    |> List.filter_map (fun name -> Hashtbl.find_opt state.lowered_funs name)
  in
  {
    Ir.kern_name = Option.value kernel.tkern_name ~default:"sarek_kern";
    (* "kernel" is reserved in OpenCL *)
    kern_params = List.map lower_param kernel.tkern_params;
    kern_locals = [];
    kern_body = full_body;
    kern_types = types_list;
    kern_variants = variants_list;
    kern_funcs = funcs_list;
    kern_native_fn = None;
    (* Native fn is added during quoting *)
    kern_launch_bounds = Option.map (fun n -> {Ir.max_threads = n}) max_threads;
  }

(** Get the return value declaration for a kernel *)
let lower_return_value (kernel : tkernel) : Ir.decl option =
  match repr kernel.tkern_return_type with
  | TPrim TUnit -> None
  | ty ->
      let v = make_var "result" 0 ty true in
      Some (Ir.DLocal (v, None))
