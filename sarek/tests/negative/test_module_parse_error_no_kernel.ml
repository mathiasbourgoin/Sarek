(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* Negative test (issue #391): a Sarek parse refusal inside a [@sarek.module]
   helper in a file with no [%kernel] must be reported as a located PPX error.

   Such a file only goes through the [@sarek.module] impl pass
   (process_structure_for_module_items), which had no Parse_error_exn handler.
   Before the fix the exception escaped the PPX driver as an unlocated

     Fatal error: exception Sarek_parse_helpers.Parse_error_exn(...)

   Expected error: "Sarek parse error: matching on a literal is not supported
   in a kernel", located at the literal. *)

let[@sarek.module] pick (x : int32) : int32 = match x with 0l -> 1l | _ -> 3l
