(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** PTX codegen shared types: register allocator, environment, error helpers,
    and buffer emit primitives.

    All downstream PTX codegen modules open this module. *)

open Sarek_ir_types

(** {1 Error handling} *)

exception Ptx_codegen_error of string

(** [fail msg] raises {!Ptx_codegen_error} with [msg]. *)
val fail : string -> 'a

(** [unsupported what] raises {!Ptx_codegen_error} for an unsupported IR
    construct named [what]. *)
val unsupported : string -> 'a

(** [unsupported_coopmat_elttype what] raises {!Ptx_codegen_error} for an 8-bit
    type reaching a register-type question at the site named [what]. The 8-bit
    types are storage types: an element is loaded into, and stored from, a
    32-bit register, so no register class of their own exists. *)
val unsupported_coopmat_elttype : string -> 'a

(** {1 Value bindings} *)

(** SROA-decomposed aggregate value: a record is one binding per field (in
    declaration order, nested records as nested [ARecord]); a variant is a u32
    tag register plus one payload slot list per constructor, ALL constructors in
    declaration order (a constructor's tag value = its position in [ctors]).
    Slots of constructors other than the one a value was built with are
    freshly-allocated, never-written registers: undefined contents, never read
    dynamically, present so every value of a variant type has a uniform full
    shape for leaf-wise copy/mov merging. *)
type agg_value =
  | ARecord of (string * binding) list
  | AVariant of {
      vname : string;
      tag_reg : string;
      ctors : (string * binding list) list;
    }

(** A variable's PTX value: a single scalar register name, or an aggregate
    register set. *)
and binding = Scalar of string | Agg of agg_value

(** {1 Register allocator} *)

(** Non-global state space of an array known to the emitter. Arrays absent from
    [arr_memspaces] are global (vector parameters). *)
type arr_space = SpaceShared | SpaceLocal

(** One scalar leaf of a Structure-of-Arrays (SoA) custom-vector parameter: the
    record field it comes from, its scalar type, and the u64 register holding
    its own device base pointer (each leaf lives in its own contiguous device
    buffer). *)
type soa_leaf = {sl_field : string; sl_type : elttype; sl_base : string}

(** A declared cooperative-matrix fragment: the registers each lane holds for it
    (PTX fixes the group: 8 [.b32] registers for an f16 operand, 8 [.f32] for an
    f32 accumulator at m16n16k16). *)
type coop_frag = {cf_frag : Sarek_coopmat_types.fragment; cf_regs : string list}

(** Counter-based register allocator. Each PTX type has an independent counter
    so that register names stay readable (e.g. [%r0], [%f0], [%rd0]). *)
type reg_alloc = {
  mutable u32 : int;
  mutable u64 : int;
  mutable f32 : int;
  mutable f16 : int;
  mutable frag_b32 : int;
      (** Counter of the [.b32] registers ([%fr<n>]) holding the f16x2 pairs of
          a cooperative-matrix operand fragment: ptxas types [wmma] operands
          strictly and refuses [.u32] registers there. *)
  mutable f64 : int;
  mutable pred : int;
  mutable label : int;
  arr_elt_types : (string, elttype) Hashtbl.t;
  arr_memspaces : (string, arr_space) Hashtbl.t;
  declared_arrays : (string, unit) Hashtbl.t;
      (** Every array name declared as [.shared] or [.local] in this kernel,
          never restored when a binding's scope ends: PTX symbols are
          function-scoped, so two sibling declarations with the same name would
          emit two definitions. *)
  const_vars : (string, int) Hashtbl.t;
      (** Variables bound to an int32 literal by an immutable [let], by name.
          Lets an array index [v + e] fold the literal into the access's
          immediate offset; reset while a helper body is inlined. *)
  range_vars : (string, int * int) Hashtbl.t;
      (** Inclusive bounds of an immutable int32 [let] whose value is bounded by
          construction (thread indices, masks, small arithmetic of those): lets
          a division by a power of two be one shift. *)
  stable_vars : (string, unit) Hashtbl.t;
      (** Scalars with a register of their own that nothing writes: scalar
          parameters and immutable [let]s of a computed value (an operation, an
          intrinsic or a load: never a bare variable, whose register a [let]
          shares). *)
  assigned_vars : (string, unit) Hashtbl.t;
      (** Names assigned anywhere in the kernel body or in an inlined helper
          body, or declared as a [DLocal] or [DShared]. No address fact is
          recorded for them: a write after a folded use reaches that use through
          the loop back-edge, where the later [forget_name] cannot help. *)
  affine_vars : (string, var * int) Hashtbl.t;
      (** [let v = a + c], [a] a stable variable and [c] a literal: [v] is [a]
          plus [c], so an index [v + e] is [a + e] plus the literal [c]. *)
  read_only : (string, unit) Hashtbl.t;
      (** Global vector parameters the kernel never writes (see
          {!Sarek_ir_ptx_readonly}); their loads are [ld.global.nc]. Names
          shadowed by an inlined helper's parameters are removed for the
          duration of the inline. *)
  arr_soa : (string, soa_leaf list) Hashtbl.t;
      (** Custom-vector parameters lowered as Structure-of-Arrays: name -> its
          scalar leaves in record declaration order. A name present here is SoA;
          absent means AoS. Empty for every kernel compiled without SoA. *)
  shared_decls : Buffer.t;
      (** [.shared] declarations discovered while emitting the body; spliced
          into the kernel prologue by [generate]. *)
  local_decls : Buffer.t;
      (** [.local] declarations discovered while emitting the body (SLet-bound
          per-thread local arrays); spliced into the kernel prologue by
          [generate]. *)
  funcs : (string, helper_func) Hashtbl.t;
      (** Kernel helper functions ([kern_funcs]), inlined at EApp sites. *)
  variant_decls : (string, (string * elttype list) list) Hashtbl.t;
      (** Variant type declarations ([kern_variants]): type name -> constructors
          in declaration order, needed by EVariant construction (which only
          carries the type name). *)
  mutable inline_stack : string list;
      (** Helper names currently being inlined — recursion guard. *)
  inline_budget : (string, int) Hashtbl.t;
      (** Remaining recursive-inline depth per helper, seeded from the helper's
          [pragma ["sarek.inline N"]] at first entry; consulted (and
          decremented) only on recursive re-entry. Helpers without the pragma
          have no entry and recursive re-entry stays an error. *)
  mutable inline_ret : (binding option * string) list;
      (** Per-inline (result binding, end label) for SReturn lowering. *)
  coop_frags : (string, coop_frag) Hashtbl.t;
      (** Cooperative-matrix fragments declared so far, by name. Empty for every
          kernel without an [SCoopmat] statement. *)
  mutable coop_proven : coopmat_op list;
      (** The cooperative-matrix loads and stores proven aligned at code
          generation ({!Sarek_ir_coopmat_align}), by physical identity. Set by
          [generate]. *)
  mutable coop_warps : int option;
      (** Warps per block when the launch block is known: the size of the
          staging buffer. [None]: a misaligned access traps. *)
  coop_slow : Buffer.t;
      (** Out-of-line slow paths (staging through shared memory), appended after
          the kernel's final [ret]. *)
  mutable coop_tiles : bool;  (** the staging buffer is declared *)
  mutable coop_buffers : string list;
      (** Arrays a cooperative-matrix load or store reads or writes: a [.shared]
          one is declared 32-byte aligned (what [wmma] requires). Set by
          [generate]. *)
  mutable coop_layouts : (string * Sarek_coopmat_types.layout) list;
      (** The one layout each operand fragment is loaded in, by name, over the
          whole kernel. Set by [generate]; empty without cooperative matrices.
      *)
  mutable array_lens : (string, int) Hashtbl.t;
      (** Known positive lengths of statically sized shared/local arrays and
          helper parameters bound to those arrays. Global vector parameters have
          no compile-time length. *)
}

(** [arr_max_len_of alloc name] is the known compile-time maximum length of
    [name], or [None] when the array length is not statically known. *)
val arr_max_len_of : reg_alloc -> string -> int option

(** [make_alloc ()] returns a fresh zeroed allocator. *)
val make_alloc : unit -> reg_alloc

(** [arr_space_of alloc name] is the registered non-global state space of array
    [name], or [None] for global arrays (vector parameters). *)
val arr_space_of : reg_alloc -> string -> arr_space option

(** [is_soa alloc name] is true when vector parameter [name] was lowered as
    Structure-of-Arrays (N per-leaf base pointers) rather than packed AoS. *)
val is_soa : reg_alloc -> string -> bool

(** [soa_leaves alloc name] are the SoA leaves of [name] in record declaration
    order. Raises [Not_found] if [name] is not SoA (guard with [is_soa]). *)
val soa_leaves : reg_alloc -> string -> soa_leaf list

(** [soa_leaf_of_field alloc name field] is the leaf of SoA vector [name] whose
    record field is [field], or [None]. *)
val soa_leaf_of_field : reg_alloc -> string -> string -> soa_leaf option

(** Allocate a fresh [.u32] register and return its PTX name ([%rN]). *)
val new_u32 : reg_alloc -> string

(** Allocate a fresh [.u64] register and return its PTX name ([%rdN]). *)
val new_u64 : reg_alloc -> string

(** Allocate a fresh [.f32] register and return its PTX name ([%fN]). *)
val new_f32 : reg_alloc -> string

(** Allocate a fresh [.f64] register and return its PTX name ([%fdN]). *)
val new_f64 : reg_alloc -> string

(** Allocate a fresh [.b16] register holding a binary16 value and return its PTX
    name ([%hN]). *)
val new_f16 : reg_alloc -> string

(** Allocate a fresh [.b32] register ([%frN]) for a cooperative-matrix operand
    fragment (an f16x2 pair). *)
val new_frag_b32 : reg_alloc -> string

(** Allocate a fresh [.pred] register and return its PTX name ([%pN]). *)
val new_pred : reg_alloc -> string

(** Allocate a fresh branch label and return its name ([LN]). *)
val new_label : reg_alloc -> string

(** {1 Type mapping} *)

(** [ptx_reg_type_of t] returns the PTX register-type string for [t] (e.g.
    [".u32"], [".f64"]). Raises {!Ptx_codegen_error} for [TRecord] and
    [TVariant]. *)
val ptx_reg_type_of : elttype -> string

(** [new_reg_for_type alloc t] allocates a register appropriate for type [t] and
    returns its PTX name. *)
val new_reg_for_type : reg_alloc -> elttype -> string

(** [binding_of_elttype alloc t] allocates a fresh binding with the register
    shape of type [t] (no instructions emitted; the registers are declared but
    unwritten). Used to pre-allocate aggregate results (inlined helper returns)
    and absent-constructor payload slots. *)
val binding_of_elttype : reg_alloc -> elttype -> binding

(** {1 Environment: variable name -> PTX binding} *)

(** Maps Sarek IR variable names to their PTX bindings. *)
type env = (string, binding) Hashtbl.t

(** [make_env ()] returns an empty environment. *)
val make_env : unit -> env

(** [env_bind env name reg] binds [name] to the scalar register [reg],
    overwriting any previous binding. *)
val env_bind : env -> string -> string -> unit

(** [env_bind_binding env name b] binds [name] to [b] (scalar or aggregate),
    overwriting any previous binding. *)
val env_bind_binding : env -> string -> binding -> unit

(** [env_lookup env name] returns the PTX register for the scalar [name]. Raises
    {!Ptx_codegen_error} if [name] is unbound, or if it is bound to an aggregate
    (internal error: scalar lookup on aggregate binding). *)
val env_lookup : env -> string -> string

(** [env_lookup_binding env name] returns the binding for [name]. Raises
    {!Ptx_codegen_error} if [name] is unbound. *)
val env_lookup_binding : env -> string -> binding

(** [length_param_name arr] is the name of the implicit length parameter paired
    with vector/array parameter [arr] ("sarek_<arr>_length") — the single
    definition shared by the param emitter and the [EArrayLen] lookup, matching
    the convention of Execute.expand_to_run_source_args and the C-family code
    generators. *)
val length_param_name : string -> string

(** {1 Emit helpers} *)

(** [emit buf fmt ...] appends a 4-space-indented line to [buf]. *)
val emit : Buffer.t -> ('a, Buffer.t, unit) format -> 'a

(** [emit_label buf lbl] appends [lbl:] followed by a newline to [buf]. *)
val emit_label : Buffer.t -> string -> unit

(** {1 Register-class helpers} *)

(** Register class recovered from a PTX register name prefix ([%fdN] = f64,
    [%fN] = f32, [%hN] = f16, [%rdN] = u64, [%rN] = u32). *)
type reg_class = RU32 | RU64 | RF16 | RF32 | RF64

(** [reg_class r] is the class of register [r], from its name prefix. The single
    decoder of the prefixes. Raises {!Ptx_codegen_error} on a name that is not a
    value register ([%p] predicates included) rather than defaulting to [RU32].
*)
val reg_class : string -> reg_class

(** Class predicates over {!reg_class}; each raises like it. *)
val is_f64_reg : string -> bool

val is_f32_reg : string -> bool

val is_f16_reg : string -> bool

val is_u64_reg : string -> bool

(** [reject_f16_operand what r] raises {!Ptx_codegen_error} when [r] is an f16
    register: f16 has no arithmetic, so an f16 value reaching an operator or
    intrinsic would otherwise fall into an integer default branch. *)
val reject_f16_operand : string -> string -> unit

(** [emit_f16_widen buf alloc r_h] emits [cvt.f32.f16] (exact) into a fresh f32
    register and returns it. *)
val emit_f16_widen : Buffer.t -> reg_alloc -> string -> string

(** [emit_f16_narrow buf alloc r_f] emits [cvt.rn.f16.f32] into a fresh f16
    register and returns it. *)
val emit_f16_narrow : Buffer.t -> reg_alloc -> string -> string

(** [check_index_reg what r] raises [unsupported] unless [r] is a 32-bit integer
    register. Every element-address computation in this backend assumes a u32
    index ([shl.b32] / [cvt.u64.u32]); a [%rd] or float index silently produced
    invalid PTX that failed only at ptxas/module-load time. Rejects rather than
    narrowing, because narrowing a u64 index would silently truncate. [what]
    names the site (e.g. ["array index"], or the atomic's name). *)
val check_index_reg : string -> string -> unit

(** [mov_op_of_class c] is the typed PTX mov opcode for class [c]. *)
val mov_op_of_class : reg_class -> string

(** [new_reg_like alloc r] allocates a fresh register of [r]'s class. *)
val new_reg_like : reg_alloc -> string -> string

(** [mov_scalar buf ~dst ~src] emits a typed mov of [src] into [dst], typed by
    [dst]'s register class. *)
val mov_scalar : Buffer.t -> dst:string -> src:string -> unit

(** [copy_reg buf alloc r] allocates a fresh register of [r]'s class and emits a
    mov from [r] into it — for bindings that must not alias the source register
    (mutable lets, inlined helper parameters). *)
val copy_reg : Buffer.t -> reg_alloc -> string -> string

(** [copy_binding buf alloc b] copies every scalar leaf of [b] into fresh
    registers (leaf-wise {!copy_reg}), preserving the aggregate shape. *)
val copy_binding : Buffer.t -> reg_alloc -> binding -> binding

(** [mov_binding buf ~src ~dst] emits leaf-wise typed movs of [src]'s registers
    into [dst]'s registers. Shapes must be compatible (records matched by field
    name, variant payload slots by constructor tag); raises {!Ptx_codegen_error}
    on shape mismatch. *)
val mov_binding : Buffer.t -> src:binding -> dst:binding -> unit

(** {1 Shared-memory declaration helpers} *)

(** Byte alignment of a [.shared] array of the given element type. *)
val ptx_align_of_elttype : elttype -> int

(** [shared_align alloc name elt] is the declared alignment of the [.shared]
    array [name]: [ptx_align_of_elttype elt], or 32 when a cooperative-matrix
    load or store accesses it. *)
val shared_align : reg_alloc -> string -> elttype -> int

(** PTX untyped-bits type ([b32]/[b64]) for a [.shared] array declaration. *)
val ptx_btype_of_elttype : elttype -> string

(** {1 Statement-emitter hook}

    Installed by Sarek_ir_ptx_stmt at load time so the expression emitter can
    emit helper-function bodies (statements) when inlining EApp without a
    circular module dependency. *)
val stmt_emitter :
  (Buffer.t -> reg_alloc -> env -> Sarek_ir_types.stmt -> unit) ref
