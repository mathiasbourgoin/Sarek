(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Shadowing and nested helpers compute what the source means (#640).
 *
 * Each kernel names two binders with one name; the value it writes tells which
 * binder every pass read. The typer resolves the names and renames a binder
 * that hides another apart, so lowering, the tail-recursion pass and the
 * native generator all read the same binder:
 *
 *   seq_let     a [let] inside a sequence element ends with it      i+1 + 7
 *   innermost   the innermost of a variable and a helper [g] wins   3 * i
 *   nested      a helper [f] nested in [g] is not the module [f]    10i + i+1
 *   duplicate   [h] calls the first of two module helpers [f]       i+1 + 5i
 *   tail_dup    the second [f] calls the first, not itself          102
 *   param_const a parameter [n = 7] named like a module constant    7005
 *               [n = 5] that a helper reads: each use reads its own
 *               binder (the native generator binds inline module items
 *               inside the parameters, where an item keeping the
 *               parameter's name hid it)
 *
 * Run with: dune exec sarek/tests/e2e/test_name_resolution_run.exe
 ******************************************************************************)

[@@@warning "-32"]

module Std = Sarek_stdlib.Std
module Device = Spoc_core.Device
module Vector = Spoc_core.Vector
module Transfer = Spoc_core.Transfer
module Execute = Sarek.Execute

let () = Test_helpers.Benchmarks.init ()

let seq_let =
  [%kernel
    let open Std in
    fun (out : int32 vector) ->
      let i = global_idx_x in
      let t = 7l in
      (let t = i + 1l in
       out.(i) <- t) ;
      out.(i) <- out.(i) + t]

let innermost =
  [%kernel
    let open Std in
    let add1 (x : int32) : int32 = x + 1l in
    fun (out : int32 vector) ->
      let i = global_idx_x in
      let g = add1 in
      let g (x : int32) : int32 = x * 3l in
      out.(i) <- g i]

let nested =
  [%kernel
    let open Std in
    let f (x : int32) : int32 = x + 1l in
    let g (y : int32) : int32 =
      let f (x : int32) : int32 = x * 10l in
      f y
    in
    fun (out : int32 vector) ->
      let i = global_idx_x in
      out.(i) <- g i + f i]

let duplicate =
  [%kernel
    let open Std in
    let f (x : int32) : int32 = x + 1l in
    let h (x : int32) : int32 = f x in
    let f (x : int32) : int32 = x * 5l in
    fun (out : int32 vector) ->
      let i = global_idx_x in
      out.(i) <- h i + f i]

let tail_dup =
  [%kernel
    let open Std in
    let f (k : int32) : int32 = k + 100l in
    let f (x : int32) : int32 = if x > 0l then f (x - 1l) else 0l in
    fun (out : int32 vector) ->
      let i = global_idx_x in
      out.(i) <- f 3l]

let param_const =
  [%kernel
    let open Std in
    let (n : int32) = 5l in
    let h (x : int32) : int32 = n + x in
    fun (out : int32 vector) (n : int32) ->
      let i = global_idx_x in
      out.(i) <- (n * 1000l) + h 0l]

let param = 7

let cases =
  [
    ("seq_let", seq_let, fun i -> i + 1 + 7);
    ("innermost", innermost, fun i -> 3 * i);
    ("nested", nested, fun i -> (10 * i) + i + 1);
    ("duplicate", duplicate, fun i -> i + 1 + (5 * i));
    ("tail_dup", tail_dup, fun _ -> 102);
  ]

let param_cases = [("param_const", param_const, fun _ -> (1000 * param) + 5)]

let n = 256

let ir_of (_, kirc) =
  match kirc.Sarek.Kirc_types.body_ir with
  | Some ir -> ir
  | None -> failwith "kernel has no IR"

let run_case ?(extra = []) dev (label, kernel, expected) =
  let out = Vector.create Vector.int32 n in
  for i = 0 to n - 1 do
    Vector.set out i 0l
  done ;
  match
    Execute.run_vectors
      ~device:dev
      ~ir:(ir_of kernel)
      ~args:(Execute.Vec out :: extra)
      ~block:(Execute.dims1d 64)
      ~grid:(Execute.dims1d (n / 64))
      ()
  with
  | exception e ->
      Printf.printf "  [%s] FAIL: raised %s\n%!" label (Printexc.to_string e) ;
      false
  | () ->
      Transfer.flush dev ;
      let bad =
        List.find_opt
          (fun i -> Vector.get out i <> Int32.of_int (expected i))
          (List.init n Fun.id)
      in
      (match bad with
      | None -> Printf.printf "  [%s] PASS\n%!" label
      | Some i ->
          Printf.printf
            "  [%s] FAIL at %d: got %ld expected %d\n%!"
            label
            i
            (Vector.get out i)
            (expected i)) ;
      bad = None

let () =
  print_endline "=== name resolution (#640) ===" ;
  let devs =
    Device.init
      ~frameworks:["CUDA"; "OpenCL"; "Vulkan"; "Metal"; "Native"; "Interpreter"]
      ()
  in
  if Array.length devs = 0 then begin
    print_endline "No device found - nothing asserted" ;
    exit 1
  end ;
  let ok = ref true in
  Array.iter
    (fun (dev : Device.t) ->
      Printf.printf
        "--- device: %s (%s) ---\n%!"
        dev.Device.name
        dev.Device.framework ;
      List.iter (fun c -> if not (run_case dev c) then ok := false) cases ;
      List.iter
        (fun c ->
          if not (run_case ~extra:[Execute.Int32 (Int32.of_int param)] dev c)
          then ok := false)
        param_cases)
    devs ;
  if !ok then print_endline "test_name_resolution_run: PASS"
  else begin
    print_endline "test_name_resolution_run: FAIL" ;
    exit 1
  end
