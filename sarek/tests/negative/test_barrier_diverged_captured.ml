(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* #640, R7: [h] reads the captured thread-dependent [c], so [m := h 0l]
   makes [m] thread-dependent. *)

let () =
  let _k =
    [%kernel
      fun (v : int32 vector) ->
        let c = thread_idx_x in
        let m = mut 0l in
        let h (x : int32) : int32 = c + x in
        m := h 0l ;
        if m > 0l then block_barrier () ;
        v.(thread_idx_x) <- m]
  in
  print_endline "This should not print - test should have failed to compile"
