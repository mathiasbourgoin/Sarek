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
 * The same kernels are checked as horizontal fusion members: the execute layer
 * refused every read of such a constant as a free variable.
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

let failures = ref 0

let expect label cond =
  Printf.printf "  %-66s %s\n%!" label (if cond then "OK" else "FAIL") ;
  if not cond then incr failures

let ir_of (_, kirc) =
  match kirc.Kirc_types.body_ir with
  | Some ir -> ir
  | None -> failwith "kernel has no IR"

(** {1 The stored value, read back from the PTX text}

    A small dataflow evaluation of the emitted (straight-line) PTX: every
    register is traced back through [mov]s to an immediate, a kernel parameter,
    a global load, or an operation over those. Operands of [add] and [mul] are
    sorted, so the shape does not depend on operand order. Comparing the value
    of the store against the expected expression says WHICH binder each use
    read, which a textual [contains] cannot: the kernel body declares the
    constant too, and a helper reading the parameter instead of the constant
    would still mention the parameter's register. *)

type value =
  | Imm of string
  | Param of string
  | Global
  | Special of string
  | Op of string * value list
  | Undefined of string

let rec pp_value = function
  | Imm s -> s
  | Param p -> "param:" ^ p
  | Global -> "global"
  | Special s -> s
  | Undefined r -> "undefined:" ^ r
  | Op (o, args) -> o ^ "(" ^ String.concat ", " (List.map pp_value args) ^ ")"

let commutative opcode =
  List.exists (fun prefix -> String.starts_with ~prefix opcode) ["add."; "mul."]

let op opcode args =
  Op (opcode, if commutative opcode then List.sort compare args else args)

let tokens line =
  String.map (function ',' | ';' -> ' ' | c -> c) line
  |> String.split_on_char ' '
  |> List.filter (fun t -> t <> "")

let instructions ptx =
  String.split_on_char '\n' ptx
  |> List.map tokens
  |> List.filter (function
    | first :: _ ->
        first.[0] <> '.'
        && first.[0] <> '@'
        && first.[0] <> '{'
        && first.[0] <> '}'
        && not (String.ends_with ~suffix:":" first)
    | [] -> false)

let stored_value ptx =
  let insns = instructions ptx in
  let defs = Hashtbl.create 32 in
  List.iter
    (function
      | opcode :: dst :: srcs when dst.[0] = '%' ->
          Hashtbl.replace defs dst (opcode, srcs)
      | _ -> ())
    insns ;
  let rec eval reg =
    match Hashtbl.find_opt defs reg with
    | None -> if String.contains reg '.' then Special reg else Undefined reg
    | Some (opcode, [src]) when String.starts_with ~prefix:"ld.param" opcode ->
        Param (String.sub src 7 (String.length src - 8))
    | Some (opcode, _) when String.starts_with ~prefix:"ld.global" opcode ->
        Global
    | Some (opcode, [src]) when String.starts_with ~prefix:"mov." opcode ->
        operand src
    | Some (opcode, srcs) -> op opcode (List.map operand srcs)
  and operand src = if src.[0] = '%' then eval src else Imm src in
  let stores =
    List.filter
      (function
        | opcode :: _ -> String.starts_with ~prefix:"st.global" opcode
        | [] -> false)
      insns
  in
  match List.rev stores with
  | (_ :: _ :: value :: _) :: _ -> Some (eval value)
  | _ -> None

let check_ptx label kernel expected =
  match Sarek_codegen.Sarek_ir_ptx.generate (ir_of kernel) with
  | exception e ->
      Printf.printf "  %s: %s\n%!" label (Printexc.to_string e) ;
      expect (label ^ ": PTX is generated") false
  | ptx -> (
      expect (label ^ ": PTX is generated") true ;
      match stored_value ptx with
      | None -> expect (label ^ ": a store is found") false
      | Some got ->
          if got <> expected then
            Printf.printf
              "    expected %s\n    got      %s\n%!"
              (pp_value expected)
              (pp_value got) ;
          expect
            (label ^ ": the stored value reads the right binders")
            (got = expected))

(** {1 Horizontal fusion}

    The execute layer refuses a kernel with a free variable as a fusion member
    (Kernel_access.check_stmt). With the constant scoped over an empty body
    only, every read of it was free there, so a kernel reading a module constant
    was never fusable. *)

module Interp = Sarek.Sarek_ir_interp
module Ex = Sarek_execute

let check_verdict label kernel =
  let verdict = Ex.Kernel_access.horizontal_verdict (ir_of kernel) in
  (match verdict with
  | Error why -> Printf.printf "  %s: refused: %s\n%!" label why
  | Ok _ -> ()) ;
  expect (label ^ ": horizontal fusion member") (Result.is_ok verdict)

(* [helper_const] (block 4, grid 1, n = 4) fused with [param_const] (block 4,
   grid 1, n = 7), run on the Interpreter. This checks the values of a fused
   pair; it is not what failed before the fix: [Fusion_horizontal.fuse] does
   not ask for the verdict (Launch_window does) and the Interpreter accepted
   the old scoping, so this part passes with the old lowering too. The verdict
   checks above are the ones that fail there. *)
let check_fused_run () =
  match
    Ex.Fusion_horizontal.fuse
      ~name:"fused_consts"
      [ir_of helper_const; ir_of param_const]
  with
  | exception e ->
      Printf.printf "  fuse: %s\n%!" (Printexc.to_string e) ;
      expect "fused kernel: built" false
  | fused -> (
      let f32 x = Interp.VFloat32 x
      and i32 x = Interp.VInt32 (Int32.of_int x) in
      let out0 = Array.make 4 (f32 (-1.0)) in
      let src0 = Array.init 4 (fun i -> f32 (float_of_int (10 * i))) in
      let out1 = Array.make 4 (i32 (-1)) in
      let scalar x = Interp.ArgScalar (i32 x) in
      let args =
        [
          ("m0_out", Interp.ArgArray out0);
          ("m0_src", Interp.ArgArray src0);
          ("m0_n", scalar 4);
          ("m1_out", Interp.ArgArray out1);
          ("m1_n", scalar 7);
          ("hf0_off", scalar 0);
          ("hf0_gdx", scalar 1);
          ("hf1_off", scalar 1);
          ("hf1_gdx", scalar 1);
        ]
      in
      match Interp.run_kernel fused ~block:(4, 1, 1) ~grid:(2, 1, 1) args with
      | exception e ->
          Printf.printf "  fused run: %s\n%!" (Printexc.to_string e) ;
          expect "fused kernel: runs on the Interpreter" false
      | () ->
          expect
            "fused member 0: out.(i) = src.(i) +. 7.0 (constant offset)"
            (out0 = Array.init 4 (fun i -> f32 (float_of_int (10 * i) +. 7.0))) ;
          expect
            "fused member 1: out.(i) = 1000 * n + 5 (parameter n = 7)"
            (out1 = Array.make 4 (i32 7005)))

let () =
  print_endline "=== module constants on the PTX emitter ===" ;
  (* out.(0) <- src.(0) +. bias, with bias = 0.0 *)
  check_ptx "body constant" body_const (op "add.f32" [Global; Imm "0F00000000"]) ;
  (* shifted src.(t) = src.(t) +. offset, with offset = 7.0 *)
  check_ptx
    "helper constant"
    helper_const
    (op "add.f32" [Global; Imm "0F40E00000"]) ;
  (* shifted src.(t) = base +. scale, base = 100.0 +. 1.0, scale the
     helper's parameter (the loaded element), not the constant 100.0 *)
  check_ptx
    "constant through another initializer"
    transitive_const
    (op "add.f32" [op "add.f32" [Imm "0F42C80000"; Imm "0F3F800000"]; Global]) ;
  (* n * 1000 + h 0 = n * 1000 + (5 + 0): the body reads the parameter n,
     the helper the constant n = 5 *)
  check_ptx
    "parameter named like a constant"
    param_const
    (op
       "add.u32"
       [
         op "mul.lo.u32" [Param "n"; Imm "1000"]; op "add.u32" [Imm "5"; Imm "0"];
       ]) ;
  print_endline "=== kernels reading a module constant: horizontal fusion ===" ;
  check_verdict "body constant" body_const ;
  check_verdict "helper constant" helper_const ;
  check_verdict "constant through another initializer" transitive_const ;
  check_verdict "parameter named like a constant" param_const ;
  check_fused_run () ;
  if !failures > 0 then (
    Printf.printf "test_ptx_module_const: %d FAIL\n" !failures ;
    exit 1)
  else print_endline "test_ptx_module_const: PASS"
