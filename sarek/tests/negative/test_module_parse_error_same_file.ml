(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* Negative test (issue #391): a Sarek parse refusal inside a [@sarek.module]
   helper, with the kernel that uses it in the SAME file, must be reported as a
   located PPX error.

   The literal pattern below is refused by Sarek_parse (a `match` lowers to a
   test on a variant tag); any refused construct behaves the same way. Before
   the fix the current-file scan swallowed that refusal: it printed a "scanning
   ... failed" warning, skipped the file's registrations, and the build then
   failed on the consequence, "Unbound variable: pick", instead of the cause.

   Expected error: "Sarek parse error: matching on a literal is not supported
   in a kernel", located at the literal. *)

let[@sarek.module] pick (x : int32) : int32 = match x with 0l -> 1l | _ -> 3l

let k =
  [%kernel
    fun (src : int32 vector) (dst : int32 vector) (n : int32) ->
      let tid = thread_idx_x + (block_dim_x * block_idx_x) in
      if tid < n then dst.(tid) <- pick src.(tid)]
