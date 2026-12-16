(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * A module constant whose initialiser synchronises, read by a helper (#647).
 *
 * A helper that reads a module constant gets its own copy of the constant's
 * initialiser, evaluated once per call. If that initialiser reaches a barrier
 * or a warp collective, the copy puts it under the control of every call site
 * of the helper, possibly divergent (CUDA: [int c1 = sync(11);] inside [h],
 * called only under [if (i == 0)]; Interpreter: BSP deadlock). Lowering
 * refused such an initialiser only when it named the intrinsic directly; it
 * now follows the helpers the initialiser calls, and also refuses the warp
 * collectives. An initialiser that calls only pure helpers stays accepted.
 *
 * Each kernel goes through the PPX passes in process (parse, type, convergence
 * check, the passes before lowering, lowering) and the refusal is matched on
 * its message, which must name the constant.
 ******************************************************************************)

let () = Sarek_stdlib.force_init ()

module Ir = Sarek_ir_ppx

let typed src =
  let payload = Ppxlib.Parse.expression (Lexing.from_string src) in
  let ast = Sarek_parse.parse_payload payload in
  match Sarek_typer.infer_kernel Sarek_env.(empty |> with_stdlib) ast with
  | Ok tk -> tk
  | Error errors ->
      Alcotest.failf
        "kernel does not type: %s\n%s"
        (String.concat "; " (List.map Sarek_error.error_to_string errors))
        src

(** The passes of the PPX from the convergence check to lowering. *)
let lower src =
  let tk = typed src in
  (match Sarek_convergence.check_kernel ~max_depth:None tk with
  | Ok () | Error [] -> ()
  | Error (e :: _) ->
      Alcotest.failf
        "refused by the convergence check: %s\n%s"
        (Sarek_error.error_to_string e)
        src) ;
  tk |> Sarek_mono.monomorphize |> Sarek_defunc.defunctionalize
  |> Sarek_tailrec.transform_kernel |> Sarek_tag_erasure.erase_tags
  |> Sarek_lower_ir.lower_kernel

let contains hay needle =
  let nh = String.length hay and nn = String.length needle in
  let rec go i = i + nn <= nh && (String.sub hay i nn = needle || go (i + 1)) in
  go 0

let refused ~const ~op src () =
  match lower src with
  | _ -> Alcotest.failf "accepted, expected a refusal naming %S\n%s" const src
  | exception Ppxlib.Location.Error err ->
      let msg = Ppxlib.Location.Error.message err in
      let quoted s = Printf.sprintf "%S" s in
      if not (contains msg ("Module constant " ^ quoted const)) then
        Alcotest.failf "the refusal does not name %S: %s" const msg ;
      if not (contains msg op) then
        Alcotest.failf "the refusal does not name %S: %s" op msg

let accepted src () =
  match lower src with
  | (_ : Ir.kernel) -> ()
  | exception Ppxlib.Location.Error err ->
      Alcotest.failf "refused: %s\n%s" (Ppxlib.Location.Error.message err) src

(* The barrier is in [sync], which [c1]'s initialiser calls; [h] reads [c1]
   and is called only by thread 0. *)
let barrier_through_helper =
  {|let sync (x : int32) : int32 = block_barrier () ; x in
let (c1 : int32) = sync 11l in
let h (x : int32) : int32 = x + c1 in
fun (out : int32 vector) ->
  let i = global_idx_x in
  if i = 0l then out.(i) <- h 1l|}

(* The shape of the issue: [h] is lowered from [c2]'s initialiser. *)
let barrier_chained =
  {|let sync (x : int32) : int32 = block_barrier () ; x in
let (c1 : int32) = sync 11l in
let h (x : int32) : int32 = x + c1 in
let (c2 : int32) = h 3l in
fun (out : int32 vector) ->
  let i = global_idx_x in
  if i = 0l then out.(i) <- h c2|}

(* A warp collective directly in the initialiser. *)
let shuffle_initialiser =
  {|let (c1 : int32) = warp_shuffle 7l 0l in
let h (x : int32) : int32 = x + c1 in
fun (out : int32 vector) ->
  let i = global_idx_x in
  if i = 0l then out.(i) <- h 1l|}

(* The barrier two helpers deep. *)
let barrier_two_deep =
  {|let sync (x : int32) : int32 = block_barrier () ; x in
let twice (x : int32) : int32 = sync x + sync x in
let (c1 : int32) = twice 11l in
let h (x : int32) : int32 = x + c1 in
fun (out : int32 vector) ->
  let i = global_idx_x in
  if i = 0l then out.(i) <- h 1l|}

(* Pure helpers in the initialisers: accepted, unchanged. *)
let pure_chain =
  {|let sq (x : int32) : int32 = x * x in
let (c1 : int32) = sq 3l in
let h (x : int32) : int32 = x + c1 in
let (c2 : int32) = h 3l in
let g (x : int32) : int32 = sq x + c2 + c1 in
fun (out : int32 vector) ->
  let i = global_idx_x in
  if i = 0l then out.(i) <- g c2|}

let () =
  Alcotest.run
    "module_const_sync"
    [
      ( "refused",
        [
          Alcotest.test_case
            "barrier through a helper"
            `Quick
            (refused
               ~const:"c1"
               ~op:"through helper sync"
               barrier_through_helper);
          Alcotest.test_case
            "barrier, chained constants"
            `Quick
            (refused ~const:"c1" ~op:"through helper sync" barrier_chained);
          Alcotest.test_case
            "warp shuffle in the initialiser"
            `Quick
            (refused ~const:"c1" ~op:"warp_shuffle" shuffle_initialiser);
          Alcotest.test_case
            "barrier two helpers deep"
            `Quick
            (refused
               ~const:"c1"
               ~op:"through helper twice -> sync"
               barrier_two_deep);
        ] );
      ( "accepted",
        [Alcotest.test_case "pure helper chain" `Quick (accepted pure_chain)] );
    ]
