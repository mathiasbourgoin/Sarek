(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* #640, R6: matching on a function value is refused; here the match-bound
   [k] is the barrier helper [b], called in diverged flow. *)

let () =
  let _k =
    [%kernel
      let b (x : int32) : int32 =
        block_barrier () ;
        x
      in
      fun (v : int32 vector) ->
        match b with k -> if thread_idx_x > 3l then v.(0) <- k 0l]
  in
  print_endline "This should not print - test should have failed to compile"
