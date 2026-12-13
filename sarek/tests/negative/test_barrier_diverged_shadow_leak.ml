(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* #640, R1: the inner [let t = 0l] ends with its sequence element, so the
   condition reads the outer, thread-dependent [t]. *)

let () =
  let _k =
    [%kernel
      fun (v : int32 vector) ->
        let t = thread_idx_x in
        (let t = 0l in
         v.(t) <- t) ;
        if t > 0l then block_barrier () ;
        v.(thread_idx_x) <- t]
  in
  print_endline "This should not print - test should have failed to compile"
