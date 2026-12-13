(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* #640, R6: the thread-dependent selection calls [w1], which writes [m], for
   some threads only: [m] is thread-dependent after the call. *)

let () =
  let _k =
    [%kernel
      fun (v : int32 vector) ->
        let m = mut 0l in
        let w1 (x : int32) : unit = m := 1l in
        let w2 (x : int32) : unit = () in
        (if thread_idx_x > 3l then w1 else w2) 0l ;
        if m > 0l then block_barrier () ;
        v.(thread_idx_x) <- m]
  in
  print_endline "This should not print - test should have failed to compile"
