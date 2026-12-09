(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* Negative test (#450): `let%shared (t : ty) = ()` has no compile-time size
   (it used to lower to block_dim_x: invalid OpenCL C, a silent 256 in WGSL)
   and is a compile error. *)

let _bad_kernel =
  [%kernel
    fun (output : int32 vector) ->
      let%shared (tile : int32) = () in
      tile.(0) <- 1l ;
      output.(0) <- tile.(0)]
