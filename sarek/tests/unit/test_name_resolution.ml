(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * One meaning per name (#640).
 *
 * The typer resolves every name; the convergence analysis, the tail-recursion
 * pass and lowering must read each name as the typer did. These kernels are
 * the issue's cases that are ACCEPTED once names are resolved correctly: the
 * check is that the generated code uses the binder the source means (the outer
 * [t], the innermost [g], the module-level [f]), which on the code before #640
 * it did not. The cases that must be REFUSED are compile-failure tests in
 * sarek/tests/negative, listed in its dune file under #640.
 ******************************************************************************)

let () = Sarek_stdlib.force_init ()

open Sarek_typed_ast
module Ir = Sarek_ir_ppx

(** {1 Pipeline} *)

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

(** The convergence verdict: [None] when accepted, else the first error. *)
let verdict tk =
  match Sarek_convergence.check_kernel ~max_depth:None tk with
  | Ok () -> None
  | Error (e :: _) -> Some (Sarek_error.error_to_string e)
  | Error [] -> None

let accepted src =
  let tk = typed src in
  match verdict tk with
  | None -> tk
  | Some e -> Alcotest.failf "refused: %s\n%s" e src

(** The passes of the PPX after the convergence check, as in Sarek_ppx. *)
let lower tk =
  tk |> Sarek_mono.monomorphize |> Sarek_defunc.defunctionalize
  |> Sarek_tailrec.transform_kernel |> Sarek_tag_erasure.erase_tags
  |> Sarek_lower_ir.lower_kernel

(** {1 Lowered code} *)

let rec expr_children (e : Ir.expr) : Ir.expr list =
  match e with
  | Ir.EConst _ | Ir.EVar _ | Ir.EArrayLen _ -> []
  | Ir.EBinop (_, a, b) | Ir.EArrayReadExpr (a, b) -> [a; b]
  | Ir.EUnop (_, a) | Ir.ECast (_, a) | Ir.ERecordField (a, _) -> [a]
  | Ir.EArrayRead (_, i) -> [i]
  | Ir.EArrayCreate (_, size, _) -> [size]
  | Ir.EIntrinsic (_, _, args) | Ir.ETuple args | Ir.EVariant (_, _, args) ->
      args
  | Ir.EApp (f, args) -> f :: args
  | Ir.ERecord (_, fields) -> List.map snd fields
  | Ir.EIf (c, t, e) -> [c; t; e]
  | Ir.EMatch (s, cases) -> s :: List.map snd cases

and lvalue_exprs (l : Ir.lvalue) : Ir.expr list =
  match l with
  | Ir.LVar _ -> []
  | Ir.LArrayElem (_, i) -> [i]
  | Ir.LArrayElemExpr (a, i) -> [a; i]
  | Ir.LRecordField (l, _) -> lvalue_exprs l

(** The expressions and the statements directly under [s]. *)
let stmt_children (s : Ir.stmt) : Ir.expr list * Ir.stmt list =
  match s with
  | Ir.SAssign (l, e) -> (e :: lvalue_exprs l, [])
  | Ir.SSeq ss -> ([], ss)
  | Ir.SIf (c, t, e) -> ([c], t :: Option.to_list e)
  | Ir.SWhile (c, b) -> ([c], [b])
  | Ir.SFor (_, lo, hi, _, b) -> ([lo; hi], [b])
  | Ir.SMatch (e, cases) -> ([e], List.map snd cases)
  | Ir.SReturn e | Ir.SExpr e -> ([e], [])
  | Ir.SLet (_, e, b) | Ir.SLetMut (_, e, b) -> ([e], [b])
  | Ir.SPragma (_, b) | Ir.SBlock b -> ([], [b])
  | Ir.SBarrier | Ir.SWarpBarrier | Ir.SMemFence | Ir.SEmpty | Ir.SNative _ ->
      ([], [])

let rec expr_exists p e = p e || List.exists (expr_exists p) (expr_children e)

let rec stmt_exists ~expr ~stmt s =
  stmt s
  ||
  let es, ss = stmt_children s in
  List.exists (expr_exists expr) es || List.exists (stmt_exists ~expr ~stmt) ss

let is_barrier_expr = function
  | Ir.EIntrinsic (_, "block_barrier", _) -> true
  | _ -> false

let has_barrier =
  stmt_exists ~expr:is_barrier_expr ~stmt:(function
    | Ir.SBarrier -> true
    | _ -> false)

(** The helpers [s] calls. *)
let callees s =
  let found = ref [] in
  let note = function
    | Ir.EApp (Ir.EVar v, _) ->
        found := v.Ir.var_name :: !found ;
        false
    | _ -> false
  in
  ignore (stmt_exists ~expr:note ~stmt:(fun _ -> false) s) ;
  List.sort_uniq compare !found

let helper (k : Ir.kernel) name =
  match List.find_opt (fun h -> h.Ir.hf_name = name) k.Ir.kern_funcs with
  | Some h -> h
  | None ->
      Alcotest.failf
        "no helper %s among [%s]"
        name
        (String.concat "; " (List.map (fun h -> h.Ir.hf_name) k.Ir.kern_funcs))

(** The helpers a call to [name] reaches, transitively, [name] included. *)
let reached k name =
  let rec go seen = function
    | [] -> seen
    | n :: rest when List.mem n seen -> go seen rest
    | n :: rest -> go (n :: seen) (callees (helper k n).Ir.hf_body @ rest)
  in
  go [] [name]

(** The helpers called inside the branches of an [if] of [s]. *)
let rec called_under_if (s : Ir.stmt) : string list =
  match s with
  | Ir.SIf (_, t, e) -> callees t @ Option.fold ~none:[] ~some:callees e
  | _ ->
      let _, ss = stmt_children s in
      List.concat_map called_under_if ss

(** No helper called under an [if] of the kernel body reaches a barrier. *)
let no_barrier_under_if k =
  let under = called_under_if k.Ir.kern_body in
  if under = [] then Alcotest.fail "no helper is called under an if" ;
  List.iter
    (fun name ->
      List.iter
        (fun h ->
          if has_barrier (helper k h).Ir.hf_body then
            Alcotest.failf
              "%s, called under a thread-varying if, reaches %s, which has a \
               barrier"
              name
              h)
        (reached k name))
    under

(** {1 Typed tree} *)

let rec find_let name (e : texpr) : int option =
  match e.te with
  | TELet (n, id, _, _) when n = name -> Some id
  | _ -> List.find_map (find_let name) (Sarek_convergence.sub_exprs e)

let rec var_ids (e : texpr) =
  (match e.te with TEVar (_, id) -> [id] | _ -> [])
  @ List.concat_map var_ids (Sarek_convergence.sub_exprs e)

(** {1 R1: a [let] in a sequence element does not reach the code after it} *)

let leak_src =
  {|fun (v : int32 vector) ->
  let t = 0l in
  (let t = thread_idx_x in ()) ;
  if t > 0l then block_barrier () ;
  v.(thread_idx_x) <- t|}

(* The same leak through an [if] branch. *)
let branch_leak_src =
  {|fun (v : int32 vector) ->
  let t = 0l in
  if thread_idx_x > 5l then (let t = thread_idx_x in v.(0) <- t) ;
  if t > 0l then block_barrier () ;
  v.(thread_idx_x) <- t|}

(* The mirror case: the outer [t] varies, the inner one is uniform; refused
   (sarek/tests/negative/test_barrier_diverged_shadow_leak.ml), and refused
   because the condition reads the outer [t]. *)
let mirror_src =
  {|fun (v : int32 vector) ->
  let t = thread_idx_x in
  (let t = 0l in v.(t) <- t) ;
  if t > 0l then block_barrier () ;
  v.(thread_idx_x) <- t|}

(** The condition of the first [if] of the body after [skip] reads the first
    [let t] of the body, in the typed tree and in the lowered code. The lowered
    identity is the one the backends' renaming (Sarek_ir_names) resolves a
    reference by, so this is the binder the emitted condition names. *)
let condition_reads_outer_t ?(skip = 0) tk =
  let outer =
    match find_let "t" tk.tkern_body with
    | Some id -> id
    | None -> Alcotest.fail "no outer let t"
  in
  let rec ifs (e : texpr) =
    (match e.te with TEIf (c, _, _) -> [c] | _ -> [])
    @ List.concat_map ifs (Sarek_convergence.sub_exprs e)
  in
  let cond =
    match List.nth_opt (ifs tk.tkern_body) skip with
    | Some c -> c
    | None -> Alcotest.fail "no if"
  in
  Alcotest.(check (list int))
    "the typed condition reads the outer t"
    [outer]
    (var_ids cond) ;
  let k = lower tk in
  let rec lowered_ifs s =
    (match s with Ir.SIf (c, _, _) -> [c] | _ -> [])
    @ List.concat_map lowered_ifs (snd (stmt_children s))
  in
  match List.nth_opt (lowered_ifs k.Ir.kern_body) skip with
  | None -> Alcotest.fail "no lowered if"
  | Some c ->
      let ids = ref [] in
      ignore
        (expr_exists
           (function
             | Ir.EVar v ->
                 ids := v.Ir.var_id :: !ids ;
                 false
             | _ -> false)
           c) ;
      Alcotest.(check (list int))
        "the lowered condition reads the outer t"
        [outer]
        !ids

let test_seq_let_does_not_leak () = condition_reads_outer_t (accepted leak_src)

let test_branch_let_does_not_leak () =
  condition_reads_outer_t ~skip:1 (accepted branch_leak_src)

let test_mirror_reads_outer () =
  let tk = typed mirror_src in
  (match verdict tk with
  | Some e when String.starts_with ~prefix:"Barrier called in diverged" e -> ()
  | Some e -> Alcotest.failf "refused for another reason: %s" e
  | None -> Alcotest.fail "the barrier is under the thread-dependent t") ;
  condition_reads_outer_t tk

let test_seq_helper_does_not_leak () =
  no_barrier_under_if
    (lower
       (accepted
          {|let b (x : int32) : int32 = x in
fun (v : int32 vector) ->
  let g (x : int32) : int32 = x in
  (let g (x : int32) : int32 = block_barrier () ; x in ()) ;
  if thread_idx_x > 3l then v.(0) <- g 0l|}))

(** {1 R2: variables and helpers share one scope} *)

let test_innermost_helper_wins () =
  no_barrier_under_if
    (lower
       (accepted
          {|let b (x : int32) : int32 = block_barrier () ; x in
fun (v : int32 vector) ->
  let g = b in
  let g (x : int32) : int32 = x in
  if thread_idx_x > 3l then v.(0) <- g 0l|}))

let test_innermost_variable_wins () =
  match
    verdict
      (typed
         {|let b (x : int32) : int32 = block_barrier () ; x in
fun (v : int32 vector) ->
  let g (x : int32) : int32 = x in
  let g = b in
  if thread_idx_x > 3l then v.(0) <- g 0l|})
  with
  | Some e when String.starts_with ~prefix:"Barrier called in diverged" e -> ()
  | Some e -> Alcotest.failf "refused for another reason: %s" e
  | None ->
      Alcotest.fail "the barrier helper, innermost, is called in diverged flow"

(** {1 R3: helpers are unique in the generated code} *)

let test_nested_helper_keeps_its_name () =
  no_barrier_under_if
    (lower
       (accepted
          {|let f (x : int32) : int32 = x + 1l in
let g (y : int32) : int32 =
  let f (x : int32) : int32 = block_barrier () ; x in
  f y
in
fun (v : int32 vector) ->
  v.(0) <- g 0l ;
  if thread_idx_x > 3l then v.(1) <- f 0l|}))

let test_uncalled_inner_helper () =
  let k =
    lower
      (accepted
         {|let f (x : int32) : int32 = x + 1l in
let g (y : int32) : int32 =
  let f (x : int32) : int32 = x + y in
  y
in
fun (v : int32 vector) ->
  v.(0) <- g 1l ;
  v.(thread_idx_x) <- f 0l|})
  in
  let reads_y =
    stmt_exists
      ~expr:(function Ir.EVar v -> v.Ir.var_name = "y" | _ -> false)
      ~stmt:(fun _ -> false)
      (helper k "f").Ir.hf_body
  in
  Alcotest.(check bool)
    "the called f is the module-level one (no y)"
    false
    reads_y

let test_duplicate_module_helpers () =
  no_barrier_under_if
    (lower
       (accepted
          {|let f (x : int32) : int32 = x + 1l in
let h (x : int32) : int32 = f x in
let f (x : int32) : int32 = block_barrier () ; x in
fun (v : int32 vector) ->
  if thread_idx_x > 3l then v.(0) <- h 0l ;
  v.(1) <- f 0l|}))

(* A kernel parameter named like an inline module constant: the native
   generator binds inline items inside the parameters, so the constant must
   not keep the parameter's name. This test checks name resolution only: the
   parameter keeps its name and no module item is named [n]. That the kernel
   is accepted is not a convergence claim: the analysis treats module
   constants as uniform, so a thread-dependent constant guarding a barrier is
   accepted as well (tracked in #644). *)
let test_param_named_like_module_item_resolution () =
  let tk =
    accepted
      {|let (n : int32) = thread_idx_x in
let h (x : int32) : int32 = n + x in
fun (v : int32 vector) (n : int32) ->
  v.(thread_idx_x) <- h 0l ;
  if n > 3l then block_barrier () ;
  v.(thread_idx_x) <- n|}
  in
  let item_names =
    List.map
      (function TMConst (name, _, _, _) | TMFun (name, _, _, _) -> name)
      tk.tkern_module_items
  in
  Alcotest.(check bool)
    "no module item is named n"
    false
    (List.mem "n" item_names) ;
  Alcotest.(check (list string))
    "the parameter keeps its name"
    ["v"; "n"]
    (List.map (fun p -> p.tparam_name) tk.tkern_params)

(** {1 R5: the tail-recursion pass reads [f] as the typer does} *)

(* The second [f] is not recursive: its [f] is the first one. Refused before
   #640 (the analysis and the tail-recursion pass read the call as a
   self-call); one barrier per call, reached by every thread. *)
let test_tail_call_to_earlier_duplicate () =
  let k =
    lower
      (accepted
         {|let f (k : int32) : int32 = k in
let f (x : int32) : int32 =
  block_barrier () ;
  if x > thread_idx_x then f (x - 1l) else 0l
in
fun (v : int32 vector) -> v.(thread_idx_x) <- f 40l|})
  in
  let called = callees k.Ir.kern_body in
  match called with
  | [second] ->
      let body = (helper k second).Ir.hf_body in
      Alcotest.(check bool)
        "no loop: the call is not a self-call"
        false
        (stmt_exists
           ~expr:(fun _ -> false)
           ~stmt:(function Ir.SWhile _ | Ir.SFor _ -> true | _ -> false)
           body) ;
      Alcotest.(check (list string))
        "the second f calls the first"
        ["f"]
        (List.filter (( <> ) second) (callees body))
  | _ -> Alcotest.failf "kernel calls [%s]" (String.concat "; " called)

(** {1 R6: function values} *)

let test_uniform_selection_accepted () =
  ignore
    (lower
       (accepted
          {|let b (x : int32) : int32 = block_barrier () ; x in
let n (x : int32) : int32 = x in
fun (v : int32 vector) (op : int32) ->
  let f = if op > 3l then b else n in
  v.(thread_idx_x) <- f 0l|}))

let test_local_helper_argument_refused () =
  let payload =
    Ppxlib.Parse.expression
      (Lexing.from_string
         {|let b (x : int32) : int32 = block_barrier () ; x in
fun (v : int32 vector) ->
  let ap (k : int32 -> int32) (z : int32) : int32 = k z in
  v.(0) <- ap b 0l|})
  in
  match
    Sarek_typer.infer_kernel
      Sarek_env.(empty |> with_stdlib)
      (Sarek_parse.parse_payload payload)
  with
  | Error [Sarek_error.Invalid_kernel (msg, _)] ->
      Alcotest.(check bool)
        "names the argument"
        true
        (String.starts_with ~prefix:"This argument is a function" msg)
  | Error es ->
      Alcotest.failf
        "other errors: %s"
        (String.concat "; " (List.map Sarek_error.error_to_string es))
  | Ok _ -> Alcotest.fail "a helper passed as an argument was accepted"

(** {1 Well-formed kernels with shadowing and nested helpers} *)

let test_shadowing_kernels_accepted () =
  List.iter
    (fun src -> ignore (lower (accepted src)))
    [
      {|fun (v : int32 vector) ->
  let x = thread_idx_x in
  let x = x + 1l in
  block_barrier () ;
  let x = x * 2l in
  v.(thread_idx_x) <- x|};
      {|let sq (x : int32) : int32 = x * x in
fun (v : int32 vector) ->
  let sq (x : int32) : int32 = sq x + 1l in
  let r = sq block_idx_x in
  if r > 3l then block_barrier () ;
  v.(thread_idx_x) <- r|};
      {|fun (v : int32 vector) ->
  for i = 0l to 3l do
    let i = i + 1l in
    v.(thread_idx_x) <- i
  done ;
  for i = 0l to 1l do
    block_barrier () ;
    v.(i) <- i
  done|};
    ]

(** {1 Cost}

    The analysis now keeps call arguments and helper bodies in the reads of a
    mutable and checks the defunctionalized kernel. Mutables assigned in a ring
    inside a recursive helper, each one's variance depending on the previous
    one's, stay as cheap as before (0.06 s at 12 mutables). From 16 mutables the
    analysis was already exponential before this change (41 s at 16, over a
    minute at 20); that is the memo of the analysis, not the reads, and is not
    addressed here. *)

let ring n arg =
  let lets = List.init n (fun i -> Printf.sprintf "let m%d = mut 0l in" i) in
  let assigns =
    List.init n (fun i ->
        Printf.sprintf "(if m%d > 0l then m%d := x) ;" i ((i + 1) mod n))
  in
  String.concat
    "\n"
    (["fun (v : int32 vector) ->"; "  let r (x : int32) : int32 = ("]
    @ lets @ assigns
    @ [
        "    if x > 0l then r (x - 1l) else m0) in";
        Printf.sprintf "  if (r %s) > 3l then block_barrier () ;" arg;
        "  v.(thread_idx_x) <- 0l";
      ])

let test_ring_cost () =
  let t0 = Sys.time () in
  List.iter
    (fun n ->
      (match verdict (typed (ring n "block_idx_x")) with
      | None -> ()
      | Some e -> Alcotest.failf "uniform ring of %d refused: %s" n e) ;
      match verdict (typed (ring n "thread_idx_x")) with
      | Some _ -> ()
      | None -> Alcotest.failf "varying ring of %d accepted" n)
    [5; 6; 7; 8; 12] ;
  let dt = Sys.time () -. t0 in
  if dt > 5.0 then Alcotest.failf "rings of 5 to 12 mutables: %.2fs" dt

let () =
  Alcotest.run
    "name_resolution"
    [
      ( "R1 scope of let",
        [
          Alcotest.test_case
            "a let in a sequence element"
            `Quick
            test_seq_let_does_not_leak;
          Alcotest.test_case
            "a let in an if branch"
            `Quick
            test_branch_let_does_not_leak;
          Alcotest.test_case
            "the mirror case reads the outer t"
            `Quick
            test_mirror_reads_outer;
          Alcotest.test_case
            "a helper in a sequence element"
            `Quick
            test_seq_helper_does_not_leak;
        ] );
      ( "R2 one scope",
        [
          Alcotest.test_case
            "innermost helper wins"
            `Quick
            test_innermost_helper_wins;
          Alcotest.test_case
            "innermost variable wins"
            `Quick
            test_innermost_variable_wins;
        ] );
      ( "R3 unique helpers",
        [
          Alcotest.test_case
            "parameter named like a module constant: names only"
            `Quick
            test_param_named_like_module_item_resolution;
          Alcotest.test_case
            "nested helper of a module-level name"
            `Quick
            test_nested_helper_keeps_its_name;
          Alcotest.test_case
            "uncalled inner helper"
            `Quick
            test_uncalled_inner_helper;
          Alcotest.test_case
            "duplicate module helpers"
            `Quick
            test_duplicate_module_helpers;
        ] );
      ( "R5 tail recursion",
        [
          Alcotest.test_case
            "tail call to an earlier duplicate"
            `Quick
            test_tail_call_to_earlier_duplicate;
        ] );
      ( "R6 function values",
        [
          Alcotest.test_case
            "uniform selection"
            `Quick
            test_uniform_selection_accepted;
          Alcotest.test_case
            "local helper argument"
            `Quick
            test_local_helper_argument_refused;
        ] );
      ( "regression",
        [
          Alcotest.test_case
            "shadowing kernels"
            `Quick
            test_shadowing_kernels_accepted;
        ] );
      ("cost", [Alcotest.test_case "rings of mutables" `Quick test_ring_cost]);
    ]
