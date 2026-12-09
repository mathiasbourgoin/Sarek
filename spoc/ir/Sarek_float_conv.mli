(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** The float to integer conversion of Sarek (issue 531): it {b saturates}.

    [+inf] and every value above the range give the target's maximum, [-inf] and
    every value below give its minimum, NaN gives 0, and a value in range is
    truncated toward zero. This is what PTX [cvt.rzi.s32.f32], SPIR-V's
    saturating [OpConvertFToS] and OpenCL's [convert_int_sat_rtz] do, and what
    every code generator emits unless the kernel holds
    {!Sarek_policy.Raw_float_to_int_cast}. The Interpreter and Native always use
    these functions: they are the reference, and the grant only lets a device
    keep its own (possibly undefined) cast.

    The argument is an OCaml [float], which holds an f16, f32 or f64 value
    exactly: one function serves all three sources.

    OCaml's [Int32.of_float] and [Stdlib.int_of_float] are unspecified on NaN,
    infinities and out-of-range values, and host-dependent, which is what these
    replace. *)

(** Saturating conversion to int32. *)
val int32_of_float : float -> int32

(** Saturating conversion to int64. *)
val int64_of_float : float -> int64

(** The Sarek [int] (a 32-bit integer on every device) as an OCaml [int]:
    [Int32.to_int (int32_of_float x)]. *)
val int_of_float : float -> int
