(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* Negative test (issue #391): a [@sarek.module] helper written as a
   pattern-matching function, with the kernel that uses it in the SAME file,
   must be reported as a located PPX error.

   Unlike the literal pattern in test_module_parse_error_same_file, this refusal
   is a Location.raise_errorf in the current-file scan, not a Parse_error_exn.
   Before the fix the scan's catch-all swallowed it: it printed a "scanning ...
   failed" warning, skipped the file's registrations, and the build then failed
   on the consequence, "Unbound variable: pick", instead of the cause.

   Expected error: "Pattern-matching functions are not supported for
   [@sarek.module]", located at the function. *)

let[@sarek.module] pick = function 0l -> 1l | _ -> 3l

let k =
  [%kernel
    fun (src : int32 vector) (dst : int32 vector) (n : int32) ->
      let tid = thread_idx_x + (block_dim_x * block_idx_x) in
      if tid < n then dst.(tid) <- pick src.(tid)]
