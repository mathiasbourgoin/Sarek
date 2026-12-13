(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* #640, R6: the same thread-dependent selection of the barrier helper,
   through a [let]. *)

let () =
  let _k =
    [%kernel
      let b (x : int32) : int32 =
        block_barrier () ;
        x
      in
      let n (x : int32) : int32 = x in
      fun (v : int32 vector) ->
        let f = if thread_idx_x > 3l then b else n in
        v.(0) <- f 0l]
  in
  print_endline "This should not print - test should have failed to compile"
