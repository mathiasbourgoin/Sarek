(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* #640, R5: a kernel-local helper is recursive, so the [f] in the body of the
   second [f] is the second [f] itself, which returns [thread_idx_x]: the
   barrier is under a thread-dependent condition. *)

let () =
  let _k =
    [%kernel
      fun (v : int32 vector) ->
        let f (k : int32) : int32 = 0l in
        let f (x : int32) : int32 =
          if x > 0l then if f (x - 1l) > 17l then block_barrier () ;
          thread_idx_x
        in
        v.(thread_idx_x) <- f 3l]
  in
  print_endline "This should not print - test should have failed to compile"
