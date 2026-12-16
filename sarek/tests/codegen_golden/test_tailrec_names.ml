(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Tail-recursion names do not capture user names (#645).
 *
 * The tail-recursion pass turns a self-recursive helper into a loop and binds
 * names of its own around the body: a temporary per argument of a self-call,
 * a loop variable per parameter, the continue flag, the result and a
 * profiling condition. They were spelled [_tmp_<i>], [__<param>], [_continue],
 * [_result] and [spoc_prof_cond], names a user may write too; a user variable
 * of that name read in the loop then read the pass's binding. In the kernel of the issue, [g _tmp_0] read the first
 * argument [c] (thread_idx_x) instead of the module constant 1, so the barrier
 * in [g] ran under a thread-dependent condition (accepted by the analysis,
 * which reads the source, then a BSP deadlock on the Interpreter). The pass
 * now uses the reserved [sarek_] prefix, which the typer refuses for user
 * binders.
 *
 * Checked without a device: the result on the Interpreter, PTX and source
 * generation, and the names the pass binds in a kernel without collision.
 *
 * Run with: dune exec sarek/tests/codegen_golden/test_tailrec_names.exe
 ******************************************************************************)

[@@@warning "-33"]

open Sarek
module Std = Sarek_stdlib.Std
module Ir = Sarek_ir_types
module Interp = Sarek.Sarek_ir_interp

(* The kernel of the issue: [g _tmp_0] is [g 1l], the barrier is reached by
   every thread. f c 2 0 = 0 + g 1 + g 1 = 2. *)
let issue_kernel =
  [%kernel
    let open Std in
    let (_tmp_0 : int32) = 1l in
    let g (x : int32) : int32 =
      if x > 3l then block_barrier () ;
      x
    in
    let rec f (c : int32) (a : int32) (b : int32) : int32 =
      if a > 0l then f c (a - 1l) (b + g _tmp_0) else b
    in
    fun (out : int32 vector) ->
      let i = global_idx_x in
      out.(i) <- f thread_idx_x 2l 0l]

(* The value-only variant: f 1 3 7000 = 7000 + 3 * 5 = 7015 (7003 when
   [_tmp_0] reads the first argument). *)
let value_kernel =
  [%kernel
    let open Std in
    let (_tmp_0 : int32) = 5l in
    let rec f (c : int32) (a : int32) (b : int32) : int32 =
      if a > 0l then f c (a - 1l) (b + _tmp_0) else b
    in
    fun (out : int32 vector) ->
      let i = global_idx_x in
      out.(i) <- f 1l 3l 7000l]

(* The loop variable of parameter [a]: f 3 7000 = 7015. *)
let loop_var_kernel =
  [%kernel
    let open Std in
    let (__a : int32) = 5l in
    let rec f (a : int32) (b : int32) : int32 =
      if a > 0l then f (a - 1l) (b + __a) else b
    in
    fun (out : int32 vector) ->
      let i = global_idx_x in
      out.(i) <- f 3l 7000l]

(* The result variable: f 3 7000 = 7015. *)
let result_kernel =
  [%kernel
    let open Std in
    let (_result : int32) = 5l in
    let rec f (a : int32) (b : int32) : int32 =
      if a > 0l then f (a - 1l) (b + _result) else b
    in
    fun (out : int32 vector) ->
      let i = global_idx_x in
      out.(i) <- f 3l 7000l]

(* The continue flag: [_continue] is 0, f 3 7000 = 7015. *)
let continue_kernel =
  [%kernel
    let open Std in
    let (_continue : int32) = 0l in
    let rec f (a : int32) (b : int32) : int32 =
      if a > 0l then f (a - 1l) (b + 5l + _continue) else b
    in
    fun (out : int32 vector) ->
      let i = global_idx_x in
      out.(i) <- f 3l 7000l]

(* The profiling condition, bound innermost: f 3 7000 = 7015. *)
let prof_cond_kernel =
  [%kernel
    let open Std in
    let (spoc_prof_cond : int32) = 5l in
    let rec f (a : int32) (b : int32) : int32 =
      if a > 0l then f (a - 1l) (b + spoc_prof_cond) else b
    in
    fun (out : int32 vector) ->
      let i = global_idx_x in
      out.(i) <- f 3l 7000l]

(* No collision: gcd, with two arguments swapped through the temporaries.
   gcd 21 6 = 3. *)
let gcd_kernel =
  [%kernel
    let open Std in
    let rec gcd (a : int32) (b : int32) : int32 =
      if b = 0l then a else gcd b (a mod b)
    in
    fun (out : int32 vector) ->
      let i = global_idx_x in
      out.(i) <- gcd 21l 6l]

let failures = ref 0

let expect label cond =
  Printf.printf "  %-66s %s\n%!" label (if cond then "OK" else "FAIL") ;
  if not cond then incr failures

let ir_of (_, kirc) =
  match kirc.Kirc_types.body_ir with
  | Some ir -> ir
  | None -> failwith "kernel has no IR"

let check_ptx label kernel =
  match Sarek_codegen.Sarek_ir_ptx.generate (ir_of kernel) with
  | exception e ->
      Printf.printf "    %s\n%!" (Printexc.to_string e) ;
      expect (label ^ ": PTX is generated") false
  | _ -> expect (label ^ ": PTX is generated") true

let check_run label kernel expected =
  let out = Array.make 8 (Interp.VInt32 (-1l)) in
  match
    Interp.run_kernel
      (ir_of kernel)
      ~block:(8, 1, 1)
      ~grid:(1, 1, 1)
      [("out", Interp.ArgArray out)]
  with
  | exception e ->
      Printf.printf "    %s\n%!" (Printexc.to_string e) ;
      expect (label ^ ": runs on the Interpreter") false
  | () ->
      let ok = out = Array.make 8 (Interp.VInt32 expected) in
      if not ok then
        Printf.printf
          "    got [%s]\n%!"
          (String.concat
             "; "
             (Array.to_list
                (Array.map
                   (function
                     | Interp.VInt32 v -> Int32.to_string v | _ -> "non-int32")
                   out))) ;
      expect
        (Printf.sprintf "%s: out.(i) = %ld on the Interpreter" label expected)
        ok

(** The names bound by [SLet] and [SLetMut] in a statement, in order. *)
let rec bound_names (s : Ir.stmt) : string list =
  match s with
  | Ir.SLet (v, _, rest) | Ir.SLetMut (v, _, rest) ->
      v.Ir.var_name :: bound_names rest
  | Ir.SSeq ss -> List.concat_map bound_names ss
  | Ir.SWhile (_, body) -> bound_names body
  | Ir.SIf (_, t, e) -> bound_names t @ Option.fold ~none:[] ~some:bound_names e
  | _ -> []

let check_names label kernel helper expected =
  match
    List.find_opt
      (fun (hf : Ir.helper_func) -> hf.Ir.hf_name = helper)
      (ir_of kernel).Ir.kern_funcs
  with
  | None -> expect (label ^ ": helper is emitted") false
  | Some hf ->
      let got = bound_names hf.Ir.hf_body in
      if got <> expected then
        Printf.printf
          "    expected [%s]\n    got      [%s]\n%!"
          (String.concat "; " expected)
          (String.concat "; " got) ;
      expect label (got = expected)

(** Every C-like and shader source of [kernel] is generated and contains
    [present] (the CUDA, OpenCL and Metal emitters keep the name; GLSL and WGSL
    may escape it, so only generation is checked there). *)
let check_sources label kernel present =
  let ir = ir_of kernel in
  let contains text sub =
    let n = String.length sub and m = String.length text in
    let rec go i = i + n <= m && (String.sub text i n = sub || go (i + 1)) in
    go 0
  in
  List.iter
    (fun (backend, gen, keeps_name) ->
      match gen ir with
      | exception e ->
          Printf.printf "    %s\n%!" (Printexc.to_string e) ;
          expect
            (Printf.sprintf "%s: %s source is generated" label backend)
            false
      | src ->
          expect
            (Printf.sprintf "%s: %s source is generated" label backend)
            ((not keeps_name) || contains src present))
    [
      ("CUDA", Sarek_codegen.Sarek_ir_cuda.generate, true);
      ("OpenCL", Sarek_codegen.Sarek_ir_opencl.generate, true);
      ("Metal", Sarek_codegen.Sarek_ir_metal.generate, true);
      ("GLSL", (fun k -> Sarek_codegen.Sarek_ir_glsl.generate k), false);
      ("WGSL", (fun k -> Sarek_codegen.Sarek_ir_wgsl.generate k), false);
    ]

let () =
  print_endline "=== tail-recursion names (#645) ===" ;
  check_ptx "issue kernel" issue_kernel ;
  check_run "issue kernel" issue_kernel 2l ;
  check_ptx "value kernel" value_kernel ;
  check_run "value kernel (_tmp_0)" value_kernel 7015l ;
  check_run "loop variable (__a)" loop_var_kernel 7015l ;
  check_run "result (_result)" result_kernel 7015l ;
  check_run "continue flag (_continue)" continue_kernel 7015l ;
  check_run "profiling condition (spoc_prof_cond)" prof_cond_kernel 7015l ;
  check_ptx "gcd" gcd_kernel ;
  check_sources "gcd" gcd_kernel "sarek_tailrec_tmp_0" ;
  check_run "gcd" gcd_kernel 3l ;
  check_names
    "gcd: the names the pass binds"
    gcd_kernel
    "gcd"
    [
      "sarek_tailrec_prof_cond";
      "sarek_tailrec_result";
      "sarek_tailrec_continue";
      "sarek_tailrec_var_a";
      "sarek_tailrec_var_b";
      "sarek_tailrec_tmp_0";
      "sarek_tailrec_tmp_1";
    ] ;
  if !failures > 0 then (
    Printf.printf "test_tailrec_names: %d FAIL\n" !failures ;
    exit 1)
  else print_endline "test_tailrec_names: PASS"
