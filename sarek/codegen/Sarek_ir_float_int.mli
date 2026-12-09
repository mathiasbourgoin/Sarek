(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** Saturating float to integer conversion in generated source (issue 531).

    One semantics on every backend ({!Sarek_float_conv}): [+inf] and values
    above the range give the maximum, [-inf] and values below give the minimum,
    NaN gives 0, in range truncates toward zero. PTX ([cvt.rzi]) and OpenCL C
    ([convert_int_sat_rtz]) do this natively; CUDA C, HIP (which compiles the
    CUDA C text), Metal, GLSL and WGSL get a small device function, emitted once
    per generation and only when the kernel converts.

    {b The opt-out.} A kernel whose budget holds
    {!Sarek_policy.Raw_float_to_int_cast} keeps the backend's own cast
    ([(int)(x)], [int(x)], [i32(x)]), which is undefined for out-of-range inputs
    and NaN; its source then carries a comment saying so. The Interpreter and
    Native never take the opt-out.

    {b What is converted.} The float to int32 intrinsics ([Gpu.int_of_float],
    [Gpu.int_of_float64], [Float32.to_int], [Float64.to_int],
    [Float64.to_int32]) and, on the C-family emitters whose operand typing
    ({!Sarek_ir_c_arith}) knows the source type, [ECast (TInt32 | TInt64, e)]
    with [e] an f16, f32 or f64. An [ECast] whose operand type cannot be
    determined keeps the plain cast (it may be an integer, and an integer
    narrowing wraps). *)

open Sarek_ir_types

type source = F32 | F64

type target = I32 | I64

type conversion = {source : source; target : target}

(** The conversion an intrinsic denotes ([None] for any other intrinsic). *)
val of_intrinsic : string list -> string -> conversion option

(** The conversion of an [ECast] to [ty] from a source of type [src] ([TFloat16]
    and [TFloat32] give [F32]; [TFloat16] is widened first). [None] when [ty] is
    not an int32/int64 or [src] is not a float. *)
val of_cast : target:elttype -> source:elttype -> conversion option

type dialect = Cuda | Metal | Glsl | Wgsl

(** Per-generation state: the kernel's mode and the conversions used. *)
type t

(** The state for generating [k]: saturating unless the kernel's budget holds
    {!Sarek_policy.Raw_float_to_int_cast}. *)
val of_kernel : kernel -> t

(** The default (saturating) state, with nothing used. *)
val saturating : unit -> t

(** The raw state (the opt-out), with nothing used. *)
val raw : unit -> t

val is_saturating : t -> bool

(** The name of the device function of [c] (CUDA C, Metal, GLSL, WGSL). *)
val helper_name : conversion -> string

(** Record that [c] is used, and return its helper name. *)
val use : t -> conversion -> string

(** [declarations dialect t]: the device functions of the conversions used so
    far, in a fixed order, ready to be placed before their first use; [""] when
    none is used. *)
val declarations : dialect -> t -> string

(** The comment a raw-mode kernel's source carries, [""] in saturating mode. *)
val raw_comment : t -> string

(** The saturating conversion [ECast (ty, e)] denotes in a C-family emitter, if
    any: [t] is saturating and [e] has a float type in [arith]. *)
val of_typed_cast :
  t -> Sarek_ir_c_arith.env -> elttype -> expr -> conversion option

(** [emit_intrinsic t ~callee ~gen_expr ~invalid_arg_count buf path name args]:
    when [path.name] is a float to integer intrinsic and [t] is saturating,
    print [callee c(arg)] ([callee] chooses the spelling and records the use,
    see {!use}) and return [true]; otherwise print nothing and return [false]
    (the raw cast is the backend's usual lowering). A wrong argument count is
    reported through [invalid_arg_count]. *)
val emit_intrinsic :
  t ->
  callee:(conversion -> string) ->
  gen_expr:(Buffer.t -> 'e -> unit) ->
  invalid_arg_count:(string -> int -> int -> unit) ->
  Buffer.t ->
  string list ->
  string ->
  'e list ->
  bool

(** [emit_cast ~callee ~gen_expr buf conversion e]: print
    [callee conversion(e)]. The caller has decided that the cast is a saturating
    one. *)
val emit_cast :
  callee:(conversion -> string) ->
  gen_expr:(Buffer.t -> 'e -> unit) ->
  Buffer.t ->
  conversion ->
  'e ->
  unit
