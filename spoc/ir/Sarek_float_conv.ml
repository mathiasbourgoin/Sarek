(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* The saturating float -> integer conversion every backend agrees on
   (Sarek_float_conv.mli). *)

let two_pow_31 = 2147483648.0

let two_pow_63 = 9223372036854775808.0

let int32_of_float (x : float) : int32 =
  if Float.is_nan x then 0l
  else if x >= two_pow_31 then Int32.max_int
  else if x <= -.two_pow_31 then Int32.min_int
  else Int32.of_float x

let int64_of_float (x : float) : int64 =
  if Float.is_nan x then 0L
  else if x >= two_pow_63 then Int64.max_int
  else if x <= -.two_pow_63 then Int64.min_int
  else Int64.of_float x

let int_of_float (x : float) : int = Int32.to_int (int32_of_float x)
