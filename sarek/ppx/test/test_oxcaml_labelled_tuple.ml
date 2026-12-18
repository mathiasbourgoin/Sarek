(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** OxCaml labelled tuple types must be refused, not projected to positional
    tuples with their labels silently dropped. *)

open Ppxlib
open Alcotest

let loc = Location.none

let int32 =
  Ast_builder.Default.ptyp_constr ~loc {txt = Longident.Lident "int32"; loc} []

let tuple desc =
  {ptyp_desc = desc; ptyp_loc = loc; ptyp_loc_stack = []; ptyp_attributes = []}

let labelled_tuple = tuple (Ptyp_tuple [(Some "a", int32); (Some "b", int32)])

let unlabelled_tuple = tuple (Ptyp_tuple [(None, int32); (None, int32)])

let test_labelled_tuple_is_refused () =
  match Sarek_parse_helpers.parse_type labelled_tuple with
  | _ -> fail "a labelled tuple type was accepted"
  | exception Sarek_parse_helpers.Parse_error_exn (msg, _) ->
      check
        string
        "refusal message"
        Sarek_parse_helpers.labelled_tuple_type_msg
        msg

let test_unlabelled_tuple_is_accepted () =
  match Sarek_parse_helpers.parse_type unlabelled_tuple with
  | Sarek_ast.TETuple [_; _] -> ()
  | _ -> fail "an unlabelled tuple type was not parsed as a tuple"

let () =
  Alcotest.run
    "Sarek_oxcaml_labelled_tuple"
    [
      ( "labelled tuples",
        [
          test_case
            "refused with a diagnostic"
            `Quick
            test_labelled_tuple_is_refused;
          test_case
            "unlabelled tuples still accepted"
            `Quick
            test_unlabelled_tuple_is_accepted;
        ] );
    ]
