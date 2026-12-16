(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Module constants lowered in source order (#647).
 *
 * A helper can be lowered while a module constant's initialiser is lowered
 * (the initialiser calls it). The helper body then carries an [SLet] for each
 * module constant it reads, taken from the constants registered so far. The
 * initialisers were lowered last-first, so at that moment only the LATER
 * constants were registered: in
 *
 *   let c1 = 11l in let h x = x + c1 in let c2 = h 3l in ...
 *
 * [h] was emitted reading [c1] with no declaration (a device compile error on
 * the C-like backends, "unbound variable: c1" on PTX). The initialisers are
 * now lowered in source order, so such a helper sees the earlier constants.
 *
 * Checked without a device: the leading [SLet] chain of the kernel body and of
 * each helper (declaration order), PTX generation (the PTX emitter follows the
 * IR's scoping and refuses an unbound name), and a run on the Interpreter.
 *
 * Run with: dune exec sarek/tests/codegen_golden/test_module_const_order.exe
 ******************************************************************************)

[@@@warning "-33"]

open Sarek
module Std = Sarek_stdlib.Std
module Ir = Sarek_ir_types
module Interp = Sarek.Sarek_ir_interp

(* The kernel from the issue: [c2]'s initialiser calls [h], which reads [c1].
   out.(i) = h 3 = 3 + 11 = 14. *)
let issue_kernel =
  [%kernel
    let open Std in
    let (c1 : int32) = 11l in
    let h (x : int32) : int32 = x + c1 in
    let (c2 : int32) = h 3l in
    fun (out : int32 vector) ->
      let i = global_idx_x in
      out.(i) <- c2]

(* Several constants in a row, each reading the one before, and a helper
   called from a later initialiser that reads the last of the chain (so it
   needs all three, in declaration order) and the first directly.
   c1 = 2, c2 = 5, c3 = 50, g c2 = 5 + 50 + 2 = 57, c4 = 57, c5 = 57 + 1;
   out.(i) = c5 + c3 = 108. *)
let chain_kernel =
  [%kernel
    let open Std in
    let (c1 : int32) = 2l in
    let (c2 : int32) = c1 + 3l in
    let (c3 : int32) = c2 * 10l in
    let g (x : int32) : int32 = x + c3 + c1 in
    let (c4 : int32) = g c2 in
    let (c5 : int32) = c4 + 1l in
    fun (out : int32 vector) ->
      let i = global_idx_x in
      out.(i) <- c5 + c3]

let failures = ref 0

let expect label cond =
  Printf.printf "  %-66s %s\n%!" label (if cond then "OK" else "FAIL") ;
  if not cond then incr failures

let ir_of (_, kirc) =
  match kirc.Kirc_types.body_ir with
  | Some ir -> ir
  | None -> failwith "kernel has no IR"

(** The first [n] names bound by the leading [SLet] chain of a statement,
    outermost first. Only the first [n]: in the kernel body the chain goes on
    with the body's own [let]s. *)
let rec let_chain n = function
  | Ir.SLet (v, _, rest) when n > 0 -> v.Ir.var_name :: let_chain (n - 1) rest
  | _ -> []

let check_chain label stmt expected =
  let got = let_chain (List.length expected) stmt in
  if got <> expected then
    Printf.printf
      "    expected [%s]\n    got      [%s]\n%!"
      (String.concat "; " expected)
      (String.concat "; " got) ;
  expect label (got = expected)

let check_helper label kernel name expected =
  match
    List.find_opt
      (fun (hf : Ir.helper_func) -> hf.Ir.hf_name = name)
      (ir_of kernel).Ir.kern_funcs
  with
  | None -> expect (label ^ ": helper is emitted") false
  | Some hf -> check_chain label hf.Ir.hf_body expected

let check_ptx label kernel =
  match Sarek_codegen.Sarek_ir_ptx.generate (ir_of kernel) with
  | exception e ->
      Printf.printf "    %s\n%!" (Printexc.to_string e) ;
      expect (label ^ ": PTX is generated") false
  | _ -> expect (label ^ ": PTX is generated") true

let check_run label kernel expected =
  let out = Array.make 4 (Interp.VInt32 (-1l)) in
  match
    Interp.run_kernel
      (ir_of kernel)
      ~block:(4, 1, 1)
      ~grid:(1, 1, 1)
      [("out", Interp.ArgArray out)]
  with
  | exception e ->
      Printf.printf "    %s\n%!" (Printexc.to_string e) ;
      expect (label ^ ": runs on the Interpreter") false
  | () ->
      expect
        (Printf.sprintf "%s: out.(i) = %ld on the Interpreter" label expected)
        (out = Array.make 4 (Interp.VInt32 expected))

let () =
  print_endline "=== module constants lowered in source order (#647) ===" ;
  check_chain
    "issue kernel: body declares c1 then c2"
    (ir_of issue_kernel).Ir.kern_body
    ["c1"; "c2"] ;
  check_helper
    "issue kernel: h declares c1 before reading it"
    issue_kernel
    "h"
    ["c1"] ;
  check_ptx "issue kernel" issue_kernel ;
  check_run "issue kernel" issue_kernel 14l ;
  check_chain
    "chain kernel: body declares c1..c5 in source order"
    (ir_of chain_kernel).Ir.kern_body
    ["c1"; "c2"; "c3"; "c4"; "c5"] ;
  check_helper
    "chain kernel: g declares c1, c2, c3 in source order"
    chain_kernel
    "g"
    ["c1"; "c2"; "c3"] ;
  check_ptx "chain kernel" chain_kernel ;
  check_run "chain kernel" chain_kernel 108l ;
  if !failures > 0 then (
    Printf.printf "test_module_const_order: %d FAIL\n" !failures ;
    exit 1)
  else print_endline "test_module_const_order: PASS"
