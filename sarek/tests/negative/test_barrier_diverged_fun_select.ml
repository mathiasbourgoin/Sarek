(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* #640, R6: [(if c then b else n) 0l] calls the barrier helper [b] for the
   threads where [c] holds only. *)

let () =
  let _k =
    [%kernel
      let b (x : int32) : int32 =
        block_barrier () ;
        x
      in
      let n (x : int32) : int32 = x in
      fun (v : int32 vector) -> v.(0) <- (if thread_idx_x > 3l then b else n) 0l]
  in
  print_endline "This should not print - test should have failed to compile"
