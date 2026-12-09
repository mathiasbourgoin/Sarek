(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* The saturating float -> integer conversion every backend agrees on
   (Sarek_float_conv.mli). *)

let two_pow_31 = 2147483648.0

let two_pow_63 = 9223372036854775808.0

(* Out of range or NaN: not the hot path, kept apart so that [int32_of_float]
   stays small enough to be inlined across modules. *)
let int32_of_float_slow (x : float) : int32 =
  if Float.is_nan x then 0l
  else if x >= two_pow_31 then Int32.max_int
  else Int32.min_int

(* One range test (false for NaN, whose comparisons all fail), then the plain
   conversion, which is exact there: everything in (-2^31 - 1, 2^31) truncates
   into range. *)
let[@inline] int32_of_float (x : float) : int32 =
  if x > -2147483649.0 && x < two_pow_31 then Int32.of_float x
  else int32_of_float_slow x

let int64_of_float (x : float) : int64 =
  if Float.is_nan x then 0L
  else if x >= two_pow_63 then Int64.max_int
  else if x <= -.two_pow_63 then Int64.min_int
  else Int64.of_float x

let[@inline] int_of_float (x : float) : int = Int32.to_int (int32_of_float x)
