(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** PTX array load/store helpers.

    Emits typed [ld.global]/[st.global], [ld.shared]/[st.shared] or
    [ld.local]/[st.local] instruction sequences into a {!Buffer.t}. Global and
    local paths use 64-bit pointer arithmetic; shared paths use 32-bit. The
    element type is either supplied explicitly or inferred from the allocator's
    element-type table. *)

open Sarek_ir_types
open Sarek_ir_ptx_types

(** [elt_shift t] returns the log2 byte stride for element type [t] (2 for
    4-byte types, 3 for 8-byte types). Raises {!Ptx_codegen_error} for
    unsupported element types. *)
val elt_shift : elttype -> int

(** PTX state-space word of an array's accesses: ["shared"], ["local"] or
    ["global"] for [None]. *)
val space_qualifier : arr_space option -> string

(** [emit_elt_addr buf alloc r_base r_idx elt_type ~space] emits the element
    byte-address arithmetic and returns the address register: 32-bit for
    [Some SpaceShared], 64-bit otherwise. [r_idx] must be an int32 register. *)
val emit_elt_addr :
  Buffer.t ->
  reg_alloc ->
  string ->
  string ->
  elttype ->
  space:arr_space option ->
  string

(** [emit_elt_ref buf alloc r_base ~idx ~off elt_type ~space] is the memory
    operand ([[reg]] or [[reg+imm]]) of the element [idx + off]: [~idx] is the
    register of the variable part of the index ([None] when the index is the
    constant [off]), [~off] its constant part in elements, folded into the
    instruction's immediate. With [~off:0] it is the address {!emit_elt_addr}
    computes. A shared address is modular 32-bit arithmetic, exact. A global or
    local one is [base + sext idx * size] plus the immediate, equal to the
    address of the 32-bit index [idx + off] when that index is in bounds (as
    every access must be) and [idx + off] does not wrap around int32 ([idx] is
    the register partial sum). Always true for [off > 0]; for [off < 0] it fails
    only if [idx < min_int + |off|], which needs an array of more than
    [max_int - |off|] elements (at least 2^31 - 2^26, as [|off| <= 2^26]). *)
val emit_elt_ref :
  Buffer.t ->
  reg_alloc ->
  string ->
  idx:string option ->
  off:int ->
  elttype ->
  space:arr_space option ->
  string

(** {!emit_array_read} of the element [idx + off] ({!emit_elt_ref}). *)
val emit_array_read_at :
  ?nc:bool ->
  Buffer.t ->
  reg_alloc ->
  string ->
  idx:string option ->
  off:int ->
  elttype ->
  space:arr_space option ->
  string

(** {!emit_array_write} of the element [idx + off] ({!emit_elt_ref}). *)
val emit_array_write_at :
  Buffer.t ->
  reg_alloc ->
  string ->
  idx:string option ->
  off:int ->
  string ->
  elttype ->
  space:arr_space option ->
  unit

(** [emit_array_read buf alloc r_base r_idx elt_type ~space] emits a
    pointer-arithmetic sequence followed by a typed load and returns the
    destination register name. [Some SpaceShared] uses 32-bit pointer arithmetic
    and [ld.shared.*]; [Some SpaceLocal] uses 64-bit and [ld.local.*]; [None]
    (global) uses 64-bit and [ld.global.*]. A 64-bit address is one
    [mul.wide.s32] and an [add.u64] ([sign_extend idx * size + base]).
    [~nc:true] (default [false]) turns a global load into [ld.global.nc], the
    read-only data path: the caller sets it only for a vector parameter the
    kernel never writes ({!Sarek_ir_ptx_readonly}); it is ignored for shared and
    local arrays.

    Ownership: [buf] is mutated; [alloc] counters are incremented. *)
val emit_array_read :
  ?nc:bool ->
  Buffer.t ->
  reg_alloc ->
  string ->
  string ->
  elttype ->
  space:arr_space option ->
  string

(** [emit_array_write buf alloc r_base r_idx r_val elt_type ~space] emits a
    pointer-arithmetic sequence followed by a typed store. [Some SpaceShared]
    uses 32-bit pointer arithmetic and [st.shared.*]; [Some SpaceLocal] uses
    64-bit and [st.local.*]; [None] (global) uses 64-bit and [st.global.*].

    Ownership: [buf] is mutated; [alloc] counters are incremented. *)
val emit_array_write :
  Buffer.t ->
  reg_alloc ->
  string ->
  string ->
  string ->
  elttype ->
  space:arr_space option ->
  unit

(** [infer_elt_type alloc arr_name] returns the element type registered for
    [arr_name] in [alloc.arr_elt_types], or raises {!Ptx_codegen_error} if none
    is recorded. *)
val infer_elt_type : reg_alloc -> string -> elttype

(** {1 Aggregate (record/variant) vector elements}

    Element addressing uses general byte-stride multiplication ([mul.wide.u32] +
    [add.u64] — FR-010); fields are typed [ld.global] / [st.global] at immediate
    offsets from the element base (FR-011). All offsets/strides come from
    {!Sarek_ir_layout} (FR-001). *)

(** [elt_is_aggregate alloc arr_name] is true when [arr_name]'s registered
    element type is a record or variant. *)
val elt_is_aggregate : reg_alloc -> string -> bool

(** [elt_stride t] is the byte stride of a vector element of type [t], from the
    validated {!Sarek_ir_layout} layout. Raises {!Ptx_codegen_error} on layout
    rejection. *)
val elt_stride : elttype -> int

(** [agg_field_path t path] folds field path [path] (outermost first) over
    aggregate element type [t]: returns the byte offset from the element base
    and the projected field's type. Raises {!Ptx_codegen_error} on unknown
    fields, variant projection, or layout rejection. *)
val agg_field_path : elttype -> string list -> int * elttype

(** [emit_agg_elem_addr buf alloc r_base r_idx ~stride ~space ~arr_name] emits
    [mul.wide.u32 r_idx, stride] + [add.u64 r_base] and returns the u64 element
    base address register. Raises {!Ptx_codegen_error} for shared- or
    local-memory aggregate arrays (unsupported). *)
val emit_agg_elem_addr :
  Buffer.t ->
  reg_alloc ->
  string ->
  string ->
  stride:int ->
  space:arr_space option ->
  arr_name:string ->
  string

(** [emit_field_load buf alloc r_addr ~offset ty] emits one typed [ld.global] of
    the scalar field at [offset] from [r_addr]; returns the loaded register. *)
val emit_field_load :
  Buffer.t -> reg_alloc -> string -> offset:int -> elttype -> string

(** [emit_field_store buf r_addr ~offset ty r_val] emits one typed [st.global]
    of [r_val] at [offset] from [r_addr]. *)
val emit_field_store :
  Buffer.t -> string -> offset:int -> elttype -> string -> unit

(** [emit_agg_elem_load buf alloc r_addr ~offset t] materializes the SROA
    binding of a whole aggregate element: one typed [ld.global] per scalar leaf,
    in layout order (FR-012). Variant elements load the tag and every
    constructor's payload slots (FR-013 — never past the element size). *)
val emit_agg_elem_load :
  Buffer.t -> reg_alloc -> string -> offset:int -> elttype -> binding

(** [emit_agg_elem_store buf alloc r_addr ~offset t b] emits one typed
    [st.global] per scalar leaf of [b]. Callers must materialize [b] fully
    before calling so all loads precede the first store (EC-1). Variant elements
    store the tag then only the active constructor's slots via a tag branch
    chain. *)
val emit_agg_elem_store :
  Buffer.t -> reg_alloc -> string -> offset:int -> elttype -> binding -> unit

(** {1 Structure-of-Arrays (SoA) custom-vector element access}

    Each function addresses a SoA custom-vector parameter (a name present in
    [alloc.arr_soa]) as N per-leaf coalesced scalar accesses at each leaf's own
    base pointer and the shared index register [r_idx]. v1 supports flat records
    only, so field paths are a single field name. *)

(** Whole-element read [v.(i)]: one scalar [ld.global] per leaf, in record
    declaration order, assembled into the same [ARecord] binding the AoS path
    produces. *)
val emit_soa_elem_load : Buffer.t -> reg_alloc -> string -> string -> binding

(** Single-field read [v.(i).field]: one scalar [ld.global] at that leaf. The
    path must be a single field name. *)
val emit_soa_field_load :
  Buffer.t -> reg_alloc -> string -> string -> string list -> binding

(** Whole-element write [v.(i) <- e]: one scalar [st.global] per leaf. The value
    binding must be fully materialized first (EC-1). *)
val emit_soa_elem_store :
  Buffer.t -> reg_alloc -> string -> string -> binding -> unit

(** Single-field write [v.(i).field <- e]: one scalar [st.global] at that leaf.
*)
val emit_soa_field_store :
  Buffer.t -> reg_alloc -> string -> string -> string list -> binding -> unit
