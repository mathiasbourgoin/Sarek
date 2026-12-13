(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Module constants on the direct PTX emitter (#632).
 *
 * Lowering declared a module constant as [SSeq [SLet (v, init, SEmpty); rest]],
 * in the kernel body and in every helper body that reads it. By the IR's
 * semantics (pinned by test_ptx_scope) that [SLet] scopes over its empty body
 * only; the C-like backends declare it in one flat scope, so [rest] saw it
 * there, but the PTX emitter follows the IR and refused every later use with
 * "PTX codegen: unbound variable". Lowering now emits [SLet (v, init, rest)].
 * These kernels are the shapes of the e2e
 * tests that failed on the simulated H100: a constant read by the kernel body,
 * by a helper, through another constant's initializer, and a parameter named
 * like a constant (renamed apart by the typer).
 *
 * Run with: dune exec sarek/tests/codegen_golden/test_ptx_module_const.exe
 ******************************************************************************)

[@@@warning "-33"]

open Sarek
module Std = Sarek_stdlib.Std

(* test_hf_param_identity: the kernel body reads the constant. *)
let body_const =
  [%kernel
    let open Std in
    let (bias : float32) = 0.0 in
    fun (out : float32 vector) (src : float32 vector) ->
      let t = global_thread_id in
      if t < 1l then out.(0l) <- src.(0l) +. bias]

(* test_helper_param_const_collision, prefixing: a helper reads the constant. *)
let helper_const =
  [%kernel
    let open Std in
    let (offset : float32) = 7.0 in
    let shifted (x : float32) : float32 = x +. offset in
    fun (out : float32 vector) (src : float32 vector) (n : int32) ->
      let t = thread_idx_x + (block_idx_x * block_dim_x) in
      if t < n then out.(t) <- shifted src.(t)]

(* test_helper_param_const_collision, transitive: the helper reaches [scale]
   through [base]'s initializer while its parameter is named [scale]. *)
let transitive_const =
  [%kernel
    let open Std in
    let (scale : float32) = 100.0 in
    let (base : float32) = scale +. 1.0 in
    let shifted (scale : float32) : float32 = base +. scale in
    fun (out : float32 vector) (src : float32 vector) (n : int32) ->
      let t = thread_idx_x + (block_idx_x * block_dim_x) in
      if t < n then out.(t) <- shifted src.(t)]

(* test_name_resolution_run, param_const: a kernel parameter [n] named like a
   module constant [n] that a helper reads. *)
let param_const =
  [%kernel
    let open Std in
    let (n : int32) = 5l in
    let h (x : int32) : int32 = n + x in
    fun (out : int32 vector) (n : int32) ->
      let i = global_idx_x in
      out.(i) <- (n * 1000l) + h 0l]

let contains hay needle =
  let nh = String.length hay and nn = String.length needle in
  let rec go i = i + nn <= nh && (String.sub hay i nn = needle || go (i + 1)) in
  nn > 0 && go 0

let failures = ref 0

let expect label cond =
  Printf.printf "  %-62s %s\n%!" label (if cond then "OK" else "FAIL") ;
  if not cond then incr failures

let ptx_of label (_, kirc) =
  match kirc.Kirc_types.body_ir with
  | None -> failwith (label ^ ": kernel has no IR")
  | Some ir -> (
      match Sarek_codegen.Sarek_ir_ptx.generate ir with
      | ptx -> Ok ptx
      | exception e -> Error (Printexc.to_string e))

let generates label kernel =
  let result = ptx_of label kernel in
  (match result with
  | Error msg -> Printf.printf "  %s: %s\n%!" label msg
  | Ok _ -> ()) ;
  expect (label ^ ": PTX is generated") (Result.is_ok result) ;
  result

(* The register a [.param] is loaded into, read from the emitted text. *)
let param_register ptx param =
  let marker = ", [param_" ^ param ^ "];" in
  let lines = String.split_on_char '\n' ptx in
  List.find_map
    (fun line ->
      if contains line marker then
        match String.index_opt line '%' with
        | None -> None
        | Some start ->
            let stop = String.index_from line start ',' in
            Some (String.sub line start (stop - start))
      else None)
    lines

let () =
  print_endline "=== module constants on the PTX emitter ===" ;
  ignore (generates "body constant" body_const) ;
  ignore (generates "helper constant" helper_const) ;
  ignore (generates "constant through another initializer" transitive_const) ;
  (match generates "parameter named like a constant" param_const with
  | Error _ -> ()
  | Ok ptx -> (
      (* The body's [n * 1000l] multiplies the parameter's register, not the
         constant 5 the helper reads. *)
      match param_register ptx "n" with
      | None -> expect "parameter n is loaded" false
      | Some reg ->
          expect
            "the body multiplies the parameter n, not the constant"
            (contains ptx (", " ^ reg ^ ", ")) ;
          expect "the helper reads the constant 5" (contains ptx ", 5;"))) ;
  if !failures > 0 then (
    Printf.printf "test_ptx_module_const: %d FAIL\n" !failures ;
    exit 1)
  else print_endline "test_ptx_module_const: PASS"
