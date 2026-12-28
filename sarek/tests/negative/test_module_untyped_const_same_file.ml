(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* Negative test (issue #391): a [@sarek.module] constant without a type
   annotation, with the kernel that uses it in the SAME file, must be reported
   as a located PPX error.

   Like test_module_cases_same_file, this refusal is a Location.raise_errorf in
   the current-file scan, not a Parse_error_exn. Before the fix the scan's
   catch-all swallowed it and the build failed on the consequence, "Unbound
   variable: three", instead of the cause.

   Expected error: "[@sarek.module] constants require a type annotation",
   located at the constant's name. *)

let[@sarek.module] three = 3l

let k =
  [%kernel
    fun (dst : int32 vector) (n : int32) ->
      let tid = thread_idx_x + (block_dim_x * block_idx_x) in
      if tid < n then dst.(tid) <- three]
