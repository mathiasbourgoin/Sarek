(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* #640, R7: [w c] writes [m] under a test on its argument [c], which depends
   on the thread. *)

let () =
  let _k =
    [%kernel
      fun (v : int32 vector) ->
        let c = thread_idx_x in
        let m = mut 0l in
        let w (y : int32) : unit = if y > 0l then m := 1l in
        w c ;
        if m > 0l then block_barrier () ;
        v.(thread_idx_x) <- m]
  in
  print_endline "This should not print - test should have failed to compile"
