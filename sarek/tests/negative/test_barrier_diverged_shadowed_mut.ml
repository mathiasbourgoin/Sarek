(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* #640, R4: [w] writes the OUTER mutable [m] with its thread-dependent
   argument; the call sits where an inner mutable [m] shadows the outer one, so
   the outer [m] is thread-dependent after it. *)

let () =
  let _k =
    [%kernel
      fun (v : int32 vector) ->
        let m = mut 0l in
        let w (x : int32) : unit = m := x in
        let k = mut 0l in
        (let m = mut 0l in
         w thread_idx_x ;
         k := m) ;
        if m > 0l then block_barrier () ;
        v.(thread_idx_x) <- k]
  in
  print_endline "This should not print - test should have failed to compile"
