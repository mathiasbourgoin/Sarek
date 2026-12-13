(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* #640, R6: a helper passed as an argument (a helper-valued parameter) is
   refused. *)

let () =
  let _k =
    [%kernel
      let b (x : int32) : int32 =
        block_barrier () ;
        x
      in
      let ap (k : int32 -> int32) (z : int32) : int32 = k z in
      fun (v : int32 vector) -> v.(0) <- ap b 0l]
  in
  print_endline "This should not print - test should have failed to compile"
