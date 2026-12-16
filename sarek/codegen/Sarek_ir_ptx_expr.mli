(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** PTX expression emitter.

    Translates Sarek IR expressions to PTX instruction sequences. All emitters
    return the PTX register holding the result and mutate [buf] and [alloc] as
    side effects. *)

open Sarek_ir_types
open Sarek_ir_ptx_types

(** [emit_expr buf alloc env expr] emits PTX instructions for [expr] into [buf]
    and returns the register name holding the result.

    Raises {!Sarek_ir_ptx_types.Ptx_codegen_error} for IR constructs not yet
    covered by the PTX backend (variants, records, recursive device functions,
    etc.). Non-recursive helper-function calls (EApp) are inlined at the call
    site. *)
val emit_expr : Buffer.t -> reg_alloc -> env -> expr -> string

(** [emit_value buf alloc env expr] is the aggregate-aware emitter: scalar
    expressions delegate to {!emit_expr} (wrapped in [Scalar]); record
    construction ([ERecord]) evaluates each field into an SROA register set, and
    field projection ([ERecordField]) on a local record is pure register
    selection ([Agg] values, no memory traffic — FR-020). *)
val emit_value : Buffer.t -> reg_alloc -> env -> expr -> binding

(** [emit_match_arms buf alloc env scrut arms ~emit_arm] emits a full match on
    the scrutinee binding [scrut]: variant scrutinees get a tag-compare branch
    chain (per-arm [setp.eq] + bra, last/catch-all arm unconditional — never
    selp, FR-022); tuple/record/scalar scrutinees support exactly one
    destructuring arm. [emit_arm] emits one arm body (expression or statement)
    with the arm's pattern variables bound arm-scoped. Raises
    {!Sarek_ir_ptx_types.Ptx_codegen_error} on a non-exhaustive variant match
    (no catch-all arm and at least one constructor uncovered). *)
val emit_match_arms :
  Buffer.t ->
  reg_alloc ->
  env ->
  binding ->
  (pattern * 'a) list ->
  emit_arm:('a -> unit) ->
  unit

(** The variables a match pattern binds, in order. *)
val pattern_names : pattern -> string list

(** [has_assigned_leaf alloc e] holds when the value of [e] can share a register
    with a name the kernel assigns ([alloc.assigned_vars]): a variable, through
    a cast, the leaves of a record, tuple or variant constructor, an intrinsic's
    arguments, or the base of a field projection. A binding of such a value is
    copied (an [SLet] initializer, #574; an [SMatch] scrutinee, #605). *)
val has_assigned_leaf : reg_alloc -> expr -> bool

(** [emit_binop buf alloc env op e1 e2] emits a binary operation. Type is
    inferred from the register-name prefix of the first operand. *)
val emit_binop : Buffer.t -> reg_alloc -> env -> binop -> expr -> expr -> string

(** [forget_name alloc name] drops what the emitter knows about the variable
    [name] (literal, range, stability, [a + c] form, and the [a + c] forms that
    name it): to call when [name] is rebound or assigned. *)
val forget_name : reg_alloc -> string -> unit

(** [range_of alloc e] is inclusive bounds of the int32 value of [e] when it is
    bounded by construction (literals, thread indices, masks, and bounded
    arithmetic whose exact result fits int32), [None] otherwise. *)
val range_of : reg_alloc -> expr -> (int * int) option

(** [split_offset alloc idx] is [(rest, off)] with [idx = rest + off]: the
    literals that the [+]/[-] spine of [idx] adds (a product of literals counts
    as one), variables bound to a literal, and the literal of a variable defined
    as [a + c], taken out. [rest] is [None] when nothing else remains. *)
val split_offset : reg_alloc -> expr -> expr option * int

(** [emit_split_index buf alloc env idx] emits the variable part of the array
    index [idx] and returns its register ([None] when the index is a constant)
    with the constant part in elements: the literals added by the [+]/[-] spine
    of [idx], and variables bound to a literal, are not emitted but folded into
    the access's immediate offset (see {!Sarek_ir_ptx_mem.emit_elt_ref}). When
    [max_len] is known, a negative offset that could overflow the partial index
    for an in-bounds element is not folded. *)
val emit_split_index :
  ?max_len:int -> Buffer.t -> reg_alloc -> env -> expr -> string option * int

(** [emit_operand buf alloc env what e] is {!emit_expr} for an operand of [what]
    (an operator, condition, bound or intrinsic): it raises
    {!Sarek_ir_ptx_types.Ptx_codegen_error} when the value is a float16
    register, since f16 is a storage type with no arithmetic. *)
val emit_operand : Buffer.t -> reg_alloc -> env -> string -> expr -> string

(** [emit_cast buf alloc r_src dst_ty] emits a PTX [cvt.*] instruction if needed
    and returns the destination register. Returns [r_src] unchanged when no
    conversion is needed. *)
val emit_cast : Buffer.t -> reg_alloc -> string -> elttype -> string

(** [emit_intrinsic buf alloc env path name args] emits the PTX sequence for the
    named Sarek intrinsic. [path] disambiguates module-qualified names ("of_int"
    resolves to f32 or f64 by its Float32/Float64 path). Raises
    {!Sarek_ir_ptx_types.Ptx_codegen_error} for unknown intrinsic names. *)
val emit_intrinsic :
  Buffer.t -> reg_alloc -> env -> string list -> string -> expr list -> string

(** {1 Intrinsic dispatch registry}

    Each intrinsic is one entry in a per-category handler registry: the names it
    answers to paired with the closure that lowers them. {!emit_intrinsic}
    dispatches by looking a name up there, so {!intrinsic_registry} is what the
    backend actually lowers; the tables below are pinned to it entry for entry
    by a value-level test. A name absent from the registry raises
    {!Sarek_ir_ptx_types.Ptx_codegen_error}; a name claimed by two handlers is
    an internal error. Exposed so the ptxas sweep gate can assemble one kernel
    per intrinsic name and so a new intrinsic is covered automatically. *)

(** The per-category handler registries, in dispatch order. *)
type intrinsic_category =
  | Index
  | Transcendental
  | Float_ops
  | Bitcast
  | Convert
  | Atomic
  | Warp

(** Every intrinsic name the PTX backend lowers, with the registry that owns it,
    in dispatch order. Derived from the handler values themselves: an entry here
    is a handler that exists, and every handler has its entries here. The name
    tables below are checked against it — over these values, not over source
    text — by sarek/tests/unit/test_ptx_intrinsic_sweep.ml. *)
val intrinsic_registry : (string * intrinsic_category) list

val index_intrinsic_names : string list

val transcendental_intrinsic_names : string list

val float_ops_intrinsic_names : string list

val bitcast_intrinsic_names : string list

val convert_intrinsic_names : string list

val atomic_intrinsic_names : string list

(** [lane_id], [warp_size] and the twelve typed shuffles of {!Sarek_warp}. *)
val warp_intrinsic_names : string list

(** All of the above concatenated, in dispatch order — i.e. the names of
    {!intrinsic_registry}. *)
val intrinsic_names : string list
