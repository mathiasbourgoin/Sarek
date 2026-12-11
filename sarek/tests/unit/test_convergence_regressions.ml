(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Convergence analysis: source-level regressions (cost, function selection,
 * closures, uncalled helpers) and invariance under renaming of binders.
 ******************************************************************************)

let () = Sarek_stdlib.force_init ()

open Sarek_typed_ast

(** {2 Kernels from source} *)

type verdict = Accept | Refuse | Budget

let verdict_of_result = function
  | Ok () -> Accept
  | Error errors ->
      if
        List.exists
          (function Sarek_error.Invalid_kernel _ -> true | _ -> false)
          errors
      then Budget
      else Refuse

let check_source src =
  let payload = Ppxlib.Parse.expression (Lexing.from_string src) in
  let ast = Sarek_parse.parse_payload payload in
  match Sarek_typer.infer_kernel Sarek_env.(empty |> with_stdlib) ast with
  | Error _ -> Alcotest.failf "kernel does not type:\n%s" src
  | Ok tk -> verdict_of_result (Sarek_convergence.check_kernel tk)

let show = function
  | Accept -> "accepted"
  | Refuse -> "refused"
  | Budget -> "refused (budget)"

let expect msg expected src =
  let got = check_source src in
  if got <> expected then
    Alcotest.failf "%s: expected %s, got %s" msg (show expected) (show got)

(** [f ()] in at most [limit] seconds of CPU time. *)
let timed msg limit f =
  let t0 = Sys.time () in
  f () ;
  let dt = Sys.time () -. t0 in
  if dt > limit then Alcotest.failf "%s: %.2fs (limit %.0fs)" msg dt limit

(** {2 Mutables assigned in a ring inside a recursive helper}

    Each mutable's variance depends on the previous one's. The provisional
    answers read by a cached scan were kept in a list that doubled at every
    nesting level, and the memo was searched linearly: 36 s at 7 mutables. *)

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

let test_ring_uniform () =
  timed "uniform rings, 5 to 20 mutables" 5.0 (fun () ->
      List.iter
        (fun n ->
          expect
            (Printf.sprintf "ring of %d, uniform argument" n)
            Accept
            (ring n "block_idx_x"))
        [5; 6; 7; 8; 12; 16; 20])

let test_ring_varying () =
  timed "varying rings, 5 to 20 mutables" 10.0 (fun () ->
      List.iter
        (fun n ->
          let got = check_source (ring n "thread_idx_x") in
          if got = Accept then
            Alcotest.failf "ring of %d, varying argument: accepted" n)
        [5; 6; 7; 8; 12; 16; 20])

(** {2 Function selection}

    [let f = if op = 0l then addf else mulf] with a uniform [op] calls one
    helper for every thread: it is a helper, not an unknown function. *)

let sel cond leaf body =
  String.concat
    "\n"
    [
      "let addf (a : int32) (b : int32) : int32 = a + b in";
      "let mulf (a : int32) (b : int32) : int32 = a * b in";
      "let syncf (a : int32) (b : int32) : int32 = block_barrier () ; a in";
      "fun (v : int32 vector) (op : int32) ->";
      Printf.sprintf "  let f = if %s then %s else mulf in" cond leaf;
      "  " ^ body;
    ]

let test_uniform_selection () =
  expect
    "uniform selection, varying argument, then a barrier"
    Accept
    (sel
       "op = 0l"
       "addf"
       "v.(thread_idx_x) <- f v.(thread_idx_x) 2l ;\n\
       \  block_barrier () ;\n\
       \  v.(thread_idx_x) <- f v.(thread_idx_x) 3l") ;
  expect
    "uniform selection, result guards a barrier"
    Accept
    (sel
       "op = 0l"
       "addf"
       "if (f op 1l) > 3l then block_barrier () ;\n  v.(thread_idx_x) <- 0l") ;
  expect
    "uniform selection, result on a varying argument guards a barrier"
    Refuse
    (sel
       "op = 0l"
       "addf"
       "if (f thread_idx_x 1l) > 3l then block_barrier () ;\n\
       \  v.(thread_idx_x) <- 0l") ;
  expect
    "uniform selection of a synchronising helper, called in divergence"
    Refuse
    (sel
       "op = 0l"
       "syncf"
       "if thread_idx_x > 3l then v.(thread_idx_x) <- f op 1l ;\n\
       \  v.(thread_idx_x) <- 0l") ;
  expect
    "varying selection of a synchronising helper"
    Refuse
    (sel "thread_idx_x > 3l" "syncf" "v.(thread_idx_x) <- f op 1l")

(** {2 A closure over a parameter passed to the helper itself}

    Each unfolding builds [g] over the previous [g]; past a fixed nesting of one
    definition site the binding is widened, so the analysis closes. *)

let closure stmts =
  Printf.sprintf
    {|fun (v : int32 vector) ->
  let h (k : int32 -> int32) (x : int32) : int32 =
    (let g (y : int32) : int32 = k (y + 1l) in
     if x > 0l then h g (x - 1l) else k x) in
  let u (y : int32) : int32 = y in
%s
  block_barrier () ;
  v.(thread_idx_x) <- 0l|}
    (String.concat "\n" (List.init stmts (fun _ -> "  v.(1) <- h u 4l ;")))

let test_closure_recursion () =
  timed "closure recursion" 5.0 (fun () ->
      expect "closure recursion" Accept (closure 1) ;
      expect "closure recursion, 800 calls" Accept (closure 800))

(** {2 An uncalled helper has no effect on the enclosing analysis} *)

let uncalled body =
  Printf.sprintf
    {|let g (k : int32 -> int32) (y : int32) : int32 = (let y2 = mut (k y) in block_dim_x) in
fun (v : int32 vector) ->
  let xx = mut 4l in
  let f2 (k2 : int32 -> int32) (y3 : int32) : int32 =
    (let k4 = if y3 > 12l then k2 else k2 in
     %s) in
  if xx > 5l then block_barrier () ;
  v.(thread_idx_x) <- 0l|}
    body

let test_uncalled_helper () =
  expect "uncalled helper with a selection" Accept (uncalled "g k4 1l") ;
  expect
    "uncalled helper assigning the mutable"
    Accept
    (uncalled "xx := thread_idx_x ; g k4 1l") ;
  (* the twin: the same helper, called *)
  expect
    "called helper assigning the mutable"
    Refuse
    (Printf.sprintf
       {|fun (v : int32 vector) ->
  let xx = mut 4l in
  let f2 (y3 : int32) : int32 = (xx := thread_idx_x ; y3) in
  v.(0) <- f2 1l ;
  if xx > 5l then block_barrier () ;
  v.(thread_idx_x) <- 0l|})

(** {2 Invariance under renaming of binders}

    A deterministic generator of typed kernels whose binders share a pool of
    five names (parameters, lets, mutables and helpers collide often). Each
    kernel is checked as written and with every binder renamed apart to an
    ordinary name ([x_N]); the verdicts must agree. *)

let loc =
  Sarek_ast.
    {
      loc_file = "gen.ml";
      loc_line = 1;
      loc_col = 0;
      loc_end_line = 1;
      loc_end_col = 1;
      loc_bol = 0;
      loc_end_bol = 0;
    }

let mk te ty = {te; ty; te_loc = loc}

let ti = Sarek_types.(TPrim TInt32)

let tb = Sarek_types.(TPrim TBool)

let tu = Sarek_types.(TPrim TUnit)

let tf = Sarek_types.TFun ([ti], ti)

let pool = [|"f"; "g"; "h"; "m"; "x"|]

let gen_kernel rs =
  let pick () = pool.(Random.State.int rs (Array.length pool)) in
  let int n = mk (TEInt n) ti in
  let tid = mk (TEVar ("thread_idx_x", 0)) ti in
  let href n = mk (TEVar (n, 2)) tf in
  let call n args = mk (TEApp (href n, args)) ti in
  let gt a b = mk (TEBinop (Sarek_ast.Gt, a, b)) tb in
  let sync () =
    if Random.State.bool rs then
      mk
        (TEIntrinsicFun
           ( Sarek_env.CorePrimitiveRef "block_barrier",
             Some Sarek_core_primitives.ConvergencePoint,
             [] ))
        tu
    else
      mk
        (TEIntrinsicFun
           ( Sarek_env.CorePrimitiveRef "warp_shuffle_xor",
             Some Sarek_core_primitives.WarpConvergence,
             [int 1; int 1] ))
        ti
  in
  let tparam name =
    {
      tparam_name = name;
      tparam_type = ti;
      tparam_index = 0;
      tparam_is_vec = false;
      tparam_id = 4;
    }
  in
  let params () =
    List.init (1 + Random.State.int rs 2) (fun _ -> tparam (pick ()))
  in
  let rec iexpr d =
    match Random.State.int rs (if d <= 0 then 4 else 8) with
    | 0 -> int (Random.State.int rs 3)
    | 1 -> tid
    | 2 | 3 -> mk (TEVar (pick (), 9)) ti
    | 4 | 5 -> call (pick ()) (args (d - 1))
    | 6 -> mk (TEBinop (Sarek_ast.Add, iexpr (d - 1), iexpr (d - 1))) ti
    | _ ->
        mk (TEIf (gt (iexpr (d - 1)) (int 0), iexpr (d - 1), Some (int 0))) ti
  and args d =
    List.init
      (1 + Random.State.int rs 2)
      (fun _ -> if Random.State.int rs 3 = 0 then href (pick ()) else iexpr d)
  in
  let rec stmt d =
    match Random.State.int rs (if d <= 0 then 4 else 14) with
    | 0 | 1 -> sync ()
    | 2 -> mk (TEAssign (pick (), 5, iexpr d)) tu
    | 3 -> call (pick ()) (args d)
    | 4 ->
        mk
          (TEIf
             ( gt (iexpr (d - 1)) (int 0),
               stmt (d - 1),
               if Random.State.bool rs then Some (stmt (d - 1)) else None ))
          tu
    | 5 | 6 -> mk (TESeq [stmt (d - 1); stmt (d - 1)]) tu
    | 7 | 8 ->
        let body =
          if Random.State.bool rs then stmt (d - 1) else iexpr (d - 1)
        in
        mk (TELetRec (pick (), 2, params (), body, stmt (d - 1))) tu
    | 9 ->
        let v =
          if Random.State.bool rs then href (pick ()) else iexpr (d - 1)
        in
        mk (TELet (pick (), 6, v, stmt (d - 1))) tu
    | 10 ->
        let v =
          mk
            (TEIf
               ( gt (iexpr (d - 1)) (int 0),
                 href (pick ()),
                 Some (href (pick ())) ))
            tf
        in
        mk (TELet (pick (), 6, v, stmt (d - 1))) tu
    | 11 -> mk (TELetMut (pick (), 5, iexpr (d - 1), stmt (d - 1))) tu
    | 12 -> mk (TEWhile (gt (iexpr (d - 1)) (int 0), stmt (d - 1))) tu
    | _ -> mk (TEReturn (int 0)) tu
  in
  let items =
    List.init (Random.State.int rs 3) (fun _ ->
        let body = if Random.State.bool rs then stmt 2 else iexpr 2 in
        TMFun (pick (), Random.State.bool rs, params (), body))
  in
  {
    tkern_name = None;
    tkern_type_decls = [];
    tkern_module_items = items;
    tkern_external_item_count = 0;
    tkern_params = [];
    tkern_body = stmt (2 + Random.State.int rs 4);
    tkern_return_type = tu;
    tkern_loc = loc;
  }

let test_renaming_invariance () =
  let rs = Random.State.make [|639|] in
  let mismatches = ref [] in
  for i = 1 to 3000 do
    let k = gen_kernel rs in
    let renamed = Sarek_helper_ids.rename_kernel ~sep:"_" k in
    let before = verdict_of_result (Sarek_convergence.check_kernel k) in
    let after = verdict_of_result (Sarek_convergence.check_kernel renamed) in
    if before <> after then mismatches := i :: !mismatches
  done ;
  if !mismatches <> [] then
    Alcotest.failf
      "verdict changed under renaming for kernels %s"
      (String.concat ", " (List.rev_map string_of_int !mismatches))

let () =
  Alcotest.run
    "Sarek_convergence regressions"
    [
      ( "cost",
        [
          Alcotest.test_case "ring of mutables, uniform" `Quick test_ring_uniform;
          Alcotest.test_case
            "ring of mutables, varying"
            `Quick
            test_ring_varying;
          Alcotest.test_case "closure recursion" `Quick test_closure_recursion;
        ] );
      ( "precision",
        [
          Alcotest.test_case "uniform selection" `Quick test_uniform_selection;
          Alcotest.test_case "uncalled helper" `Quick test_uncalled_helper;
        ] );
      ( "renaming",
        [
          Alcotest.test_case
            "verdict invariant under renaming"
            `Quick
            test_renaming_invariance;
        ] );
    ]
