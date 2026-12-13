(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* #640, R6: a module-level helper that returns a helper is refused. *)

let () =
  let _k =
    [%kernel
      let b (x : int32) : int32 =
        block_barrier () ;
        x
      in
      let n (x : int32) : int32 = x + 1000l in
      let sel (x : int32) = if x > 3l then b else n in
      fun (v : int32 vector) -> v.(thread_idx_x) <- (sel thread_idx_x) 0l]
  in
  print_endline "This should not print - test should have failed to compile"
