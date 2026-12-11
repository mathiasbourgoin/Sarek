(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Convergence analysis: source-level regressions (cost, function selection,
 * closures, uncalled helpers) and invariance under renaming of binders.
 ******************************************************************************)

let () = Sarek_stdlib.force_init ()

(** {2 Kernels from source} *)

type verdict =
  | Accept
  | Refuse
  | Invalid  (** refused as a whole: budget, duplicate module function *)

let verdict_of_result = function
  | Ok () -> Accept
  | Error errors ->
      if
        List.exists
          (function Sarek_error.Invalid_kernel _ -> true | _ -> false)
          errors
      then Invalid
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
  | Invalid -> "refused as a whole"

(* the failed cases of the running test: every case is checked, and the test
   fails at the end with all of them *)
let failed = ref []

let expect msg expected src =
  let got = check_source src in
  if got <> expected then
    failed :=
      Printf.sprintf "%s: expected %s, got %s" msg (show expected) (show got)
      :: !failed

(** Run [test], which calls {!expect}; fail with every failed case. *)
let cases test () =
  failed := [] ;
  test () ;
  if !failed <> [] then
    Alcotest.failf "%s" (String.concat "\n" (List.rev !failed))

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

(** {2 An uncalled helper's body is still checked}

    Unique names hold inside the analysis only: the code generator resolves a
    local helper by its source name and may call an inner [f] that the analysis
    sees as never named in place of an outer one (#640). *)

let g_def =
  "let g (k : int32) : int32 = (if k > 17l then block_barrier ()) ; k in"

let test_unnamed_helper_checked () =
  expect
    "inner f in a local helper, never named"
    Refuse
    (Printf.sprintf
       {|fun (v : int32 vector) ->
  %s
  let f (x : int32) : int32 = x in
  let h (x : int32) : int32 = (let f (y : int32) : int32 = g thread_idx_x in x) in
  v.(0) <- h 1l ;
  v.(thread_idx_x) <- f 2l|}
       g_def) ;
  expect
    "inner f in a module function, never named"
    Refuse
    (Printf.sprintf
       {|%s
let f (x : int32) : int32 = x in
let h (x : int32) : int32 = (let f (y : int32) : int32 = g thread_idx_x in x) in
fun (v : int32 vector) ->
  v.(0) <- h 1l ;
  v.(thread_idx_x) <- f 2l|}
       g_def) ;
  expect
    "inner f in the kernel body, never named"
    Refuse
    (Printf.sprintf
       {|%s
let f (x : int32) : int32 = x in
fun (v : int32 vector) ->
  v.(0) <- (let f (y : int32) : int32 = g thread_idx_x in 1l) ;
  v.(thread_idx_x) <- f 2l|}
       g_def) ;
  expect
    "inner f in a sequence, never named"
    Refuse
    (Printf.sprintf
       {|fun (v : int32 vector) ->
  %s
  let f (x : int32) : int32 = x in
  (let f (y : int32) : int32 = g thread_idx_x in ()) ;
  v.(thread_idx_x) <- f 2l|}
       g_def) ;
  expect
    "uncalled helper with a barrier under a thread test"
    Refuse
    {|fun (v : int32 vector) ->
  let u (x : int32) = if thread_idx_x > 0l then block_barrier () in
  v.(thread_idx_x) <- 0l|}

(** {2 Module functions defined twice (F1)}

    The typer reads [f] inside the second [f] as the first one; tail-recursion
    elimination reads it as a self-call and emits a loop that runs a different
    number of barriers per thread. Such kernels are refused. *)

let dup_tail =
  {|let f (k : int32) : int32 = k in
let f (x : int32) : int32 =
  block_barrier () ;
  if x > thread_idx_x then f (x - 1l) else 0l
in
fun (v : int32 vector) ->
  v.(thread_idx_x) <- f 40l|}

let dup_non_tail =
  {|let f (k : int32) : int32 = 0l in
let f (x : int32) : int32 =
  (if x > 0l then (if (f (x - 1l)) > 17l then block_barrier ())) ;
  thread_idx_x
in
fun (v : int32 vector) ->
  v.(thread_idx_x) <- f 2l|}

let dup_earlier first second =
  Printf.sprintf
    {|let sy (x : int32) : int32 = %s in
let sy2 (x : int32) : int32 = sy x in
let sy (x : int32) : int32 = %s in
fun (v : int32 vector) ->
  if thread_idx_x > 3l then v.(1) <- sy2 2l ;
  v.(thread_idx_x) <- 0l|}
    first
    second

let test_duplicate_module_functions () =
  expect "self-call in the shadowing definition (tail)" Invalid dup_tail ;
  expect "self-call in the shadowing definition (not tail)" Invalid dup_non_tail ;
  expect
    "an earlier function calls a name redefined later (barrier first)"
    Invalid
    (dup_earlier "block_barrier () ; x" "x") ;
  expect
    "an earlier function calls a name redefined later (barrier second)"
    Invalid
    (dup_earlier "x" "block_barrier () ; x") ;
  expect
    "the kernel-local version is analysed (the inner f is the outer one)"
    Refuse
    {|fun (v : int32 vector) ->
  let f (k : int32) : int32 = k in
  let f (x : int32) : int32 =
    block_barrier () ;
    if x > thread_idx_x then f (x - 1l) else 0l
  in
  v.(thread_idx_x) <- f 40l|} ;
  (* Every pass calls the LAST definition from the kernel body and from a module
     function placed after both: the typer resolves the name there, and the IR
     lowering keeps one function per name, the last ([Hashtbl.replace]). *)
  let sync_positions first second =
    Printf.sprintf
      {|let sy (x : int32) : int32 = %s in
let sy (x : int32) : int32 = %s in
let after (x : int32) : int32 = sy x in
fun (v : int32 vector) ->
  if thread_idx_x > 3l then v.(1) <- after 2l ;
  if thread_idx_x > 4l then v.(2) <- sy 2l ;
  v.(thread_idx_x) <- 0l|}
      first
      second
  in
  expect
    "barrier in the first definition, called after both in divergence"
    Accept
    (sync_positions "block_barrier () ; x" "x") ;
  expect
    "barrier in the last definition, called after both in divergence"
    Refuse
    (sync_positions "x" "block_barrier () ; x") ;
  expect
    "a module function after both definitions calls the name"
    Accept
    {|let f (x : int32) : int32 = x + 1l in
let f (x : int32) : int32 = x + 2l in
let g (x : int32) : int32 = f x in
fun (v : int32 vector) ->
  v.(thread_idx_x) <- g thread_idx_x ;
  block_barrier ()|} ;
  expect
    "two module functions of one name, called only from the kernel body"
    Accept
    {|let f (x : int32) : int32 = x + 1l in
let f (x : int32) : int32 = x + 2l in
fun (v : int32 vector) ->
  v.(thread_idx_x) <- f thread_idx_x ;
  block_barrier ()|}

(** {2 Opaque callees (F2)}

    A widened closure or a computed function value is one of the kernel's
    helpers. Called in converged flow with a varying argument, it is refused
    only if some helper can synchronise; its result and writes are
    thread-dependent only if a helper reads the thread or a varying variable. *)

let closure_kernel ?(u = "y") tail =
  Printf.sprintf
    {|fun (v : int32 vector) ->
  let m = mut 0l in
  let h (k : int32 -> int32) (x : int32) : int32 =
    (let g (y : int32) : int32 = k (y + 1l) in
     if x > 0l then h g (x - 1l) else k x) in
  let u (y : int32) : int32 = %s in
  %s|}
    u
    tail

let test_opaque_callees () =
  expect
    "widened closure, varying argument, then a barrier"
    Accept
    (closure_kernel
       "v.(thread_idx_x) <- h u thread_idx_x ;\n  block_barrier ()") ;
  expect
    "widened closure, uniform argument, result guards a barrier"
    Accept
    (closure_kernel "if (h u 4l) > 3l then block_barrier ()") ;
  expect
    "widened closure, memory argument"
    Accept
    (closure_kernel
       "v.(thread_idx_x) <- h u (v.(thread_idx_x)) ;\n  block_barrier ()") ;
  expect
    "widened closure writing a mutable with a uniform value"
    Accept
    (closure_kernel
       ~u:"(m := y ; y)"
       "v.(0) <- h u 4l ;\n  if m > 3l then block_barrier ()") ;
  expect
    "widened closure writing a mutable with a varying value"
    Refuse
    (closure_kernel
       ~u:"(m := y ; y)"
       "v.(0) <- h u thread_idx_x ;\n  if m > 3l then block_barrier ()") ;
  expect
    "widened closure over a synchronising helper, called in divergence"
    Refuse
    {|fun (v : int32 vector) ->
  let b (z : int32) = block_barrier () in
  let h (k : int32 -> unit) (x : int32) : unit =
    (let g (z : int32) = k 0l in if x > 0l then h g (x - 1l) else k 0l) in
  if thread_idx_x > 3l then h b 4l ;
  v.(thread_idx_x) <- 0l|} ;
  expect
    "selection under a let"
    Accept
    {|fun (v : int32 vector) ->
  let g (y : int32) : int32 = y + 1l in
  let f = (let z = 1l in if block_idx_x > 0l then g else g) in
  v.(thread_idx_x) <- f thread_idx_x ;
  block_barrier () ;
  v.(thread_idx_x) <- 0l|}

(** {2 Invariance under renaming of binders}

    A deterministic generator of kernel SOURCES whose binders share small pools
    of names; the same kernel is also printed with every binder renamed apart
    ([x_N]). Both are typed and checked; the verdicts must agree. Helper names
    and variable names come from disjoint pools: the typer looks a variable up
    before a local helper of the same name (#640), so a variable shadowing a
    helper changes the typed tree itself; those shapes are excluded here on
    purpose. *)

let helper_pool = [|"f"; "g"; "h"|]

let var_pool = [|"k"; "x"; "y"|]

type ty = Int | Mut | F1 | F2

let gen_source rs ~unique =
  let counter = ref 0 in
  let pick a = a.(Random.State.int rs (Array.length a)) in
  (* a binder: its pooled name (the key of the environment, the same in both
     printings) and the name printed *)
  let fresh pool =
    let n = pick pool in
    if unique then (
      incr counter ;
      (n, Printf.sprintf "%s_%d" n !counter))
    else (n, n)
  in
  let int n = Random.State.int rs n in
  let lookup env t =
    (* only the visible binder of each pooled name, the most recent one *)
    let visible =
      List.fold_left
        (fun acc (k, b) -> if List.mem_assoc k acc then acc else (k, b) :: acc)
        []
        env
      |> List.rev
    in
    match List.filter (fun (_, (t', _)) -> t' = t) visible with
    | [] -> None
    | l -> Some (snd (snd (List.nth l (int (List.length l)))))
  in
  let rec iexpr env d =
    match int (if d <= 0 then 4 else 8) with
    | 0 -> Printf.sprintf "%dl" (int 20)
    | 1 -> "thread_idx_x"
    | 2 -> "block_idx_x"
    | 3 -> Option.value ~default:"block_dim_x" (lookup env Int)
    | 4 -> Option.value ~default:"0l" (lookup env Mut)
    | 5 -> (
        match (lookup env F2, lookup env F1) with
        | Some f2, Some g ->
            Printf.sprintf "(%s %s %s)" f2 g (iexpr env (d - 1))
        | _, Some f1 -> Printf.sprintf "(%s %s)" f1 (iexpr env (d - 1))
        | _ -> "1l")
    | 6 -> Printf.sprintf "(%s + %s)" (iexpr env (d - 1)) (iexpr env (d - 1))
    | _ ->
        Printf.sprintf
          "(if %s then %s else %s)"
          (cond env (d - 1))
          (iexpr env (d - 1))
          (iexpr env (d - 1))
  and cond env d = Printf.sprintf "%s > %dl" (iexpr env d) (int 20)
  and stmt env d =
    match int (if d <= 0 then 3 else 5) with
    | 0 -> "block_barrier ()"
    | 1 -> (
        match lookup env Mut with
        | Some m -> Printf.sprintf "%s := %s" m (iexpr env (d - 1))
        | None -> "v.(0) <- 1l")
    | 2 -> Printf.sprintf "v.(0) <- %s" (iexpr env (d - 1))
    | 3 -> Printf.sprintf "(if %s then block_barrier ())" (cond env (d - 1))
    | _ ->
        Printf.sprintf
          "(if %s then (%s))"
          (cond env (d - 1))
          (block env (d - 1) None)
  and block env d tail =
    let buf = Buffer.create 64 in
    let env = ref env in
    for _ = 1 to 1 + int 3 do
      let bind kind (key, name) = env := (key, (kind, name)) :: !env in
      match if d > 0 then int 7 else 0 with
      | 0 | 1 -> Buffer.add_string buf (stmt !env d ^ " ;\n")
      | 2 ->
          let v = iexpr !env (d - 1) in
          let n = fresh var_pool in
          Buffer.add_string buf (Printf.sprintf "let %s = %s in\n" (snd n) v) ;
          bind Int n
      | 3 ->
          let v = iexpr !env (d - 1) in
          let n = fresh var_pool in
          Buffer.add_string
            buf
            (Printf.sprintf "let %s = mut %s in\n" (snd n) v) ;
          bind Mut n
      | 4 -> (
          match (lookup !env F1, lookup !env F1) with
          | Some a, Some b ->
              let c = cond !env (d - 1) in
              let n = fresh helper_pool in
              Buffer.add_string
                buf
                (Printf.sprintf
                   "let %s = if %s then %s else %s in\n"
                   (snd n)
                   c
                   a
                   b) ;
              bind F1 n
          | _ -> ())
      | 5 ->
          let n = fresh helper_pool in
          let p = fresh var_pool in
          let benv = (fst p, (Int, snd p)) :: (fst n, (F1, snd n)) :: !env in
          let body = block benv (d - 1) (Some (fun e -> iexpr e (d - 1))) in
          Buffer.add_string
            buf
            (Printf.sprintf
               "let %s (%s : int32) : int32 = (%s) in\n"
               (snd n)
               (snd p)
               body) ;
          bind F1 n
      | _ ->
          let n = fresh helper_pool in
          let p = fresh var_pool in
          let q = fresh var_pool in
          (* two parameters never share a pooled name *)
          let p = if fst p = fst q then (fst p ^ "p", snd p ^ "p") else p in
          let benv =
            (fst q, (Int, snd q))
            :: (fst p, (F1, snd p))
            :: (fst n, (F2, snd n))
            :: !env
          in
          let body = block benv (d - 1) (Some (fun e -> iexpr e (d - 1))) in
          Buffer.add_string
            buf
            (Printf.sprintf
               "let %s (%s : int32 -> int32) (%s : int32) : int32 = (%s) in\n"
               (snd n)
               (snd p)
               (snd q)
               body) ;
          bind F2 n
    done ;
    Buffer.add_string buf (match tail with Some t -> t !env | None -> "()") ;
    Buffer.contents buf
  in
  "fun (v : int32 vector) ->\n" ^ block [] 3 None ^ " ;\nv.(thread_idx_x) <- 0l"

let verdict_opt src =
  try
    let payload = Ppxlib.Parse.expression (Lexing.from_string src) in
    let ast = Sarek_parse.parse_payload payload in
    match Sarek_typer.infer_kernel Sarek_env.(empty |> with_stdlib) ast with
    | Error _ -> None
    | Ok tk -> Some (verdict_of_result (Sarek_convergence.check_kernel tk))
  with _ -> None

let test_renaming_invariance () =
  let mismatches = ref [] and compared = ref 0 in
  for seed = 1 to 1500 do
    (* the same random choices, printed with pooled then with unique names *)
    let pooled = gen_source (Random.State.make [|seed|]) ~unique:false in
    let renamed = gen_source (Random.State.make [|seed|]) ~unique:true in
    match (verdict_opt pooled, verdict_opt renamed) with
    | Some a, Some b ->
        incr compared ;
        if a <> b then mismatches := seed :: !mismatches
    | _ -> ()
  done ;
  if !compared < 500 then
    Alcotest.failf "only %d generated kernels typed" !compared ;
  if !mismatches <> [] then
    Alcotest.failf
      "verdict changed under renaming for seeds %s"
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
          Alcotest.test_case
            "uniform selection"
            `Quick
            (cases test_uniform_selection);
          Alcotest.test_case
            "uncalled helper"
            `Quick
            (cases test_uncalled_helper);
          Alcotest.test_case
            "unnamed helper checked"
            `Quick
            (cases test_unnamed_helper_checked);
          Alcotest.test_case "opaque callees" `Quick (cases test_opaque_callees);
        ] );
      ( "soundness",
        [
          Alcotest.test_case
            "duplicate module functions"
            `Quick
            (cases test_duplicate_module_functions);
        ] );
      ( "renaming",
        [
          Alcotest.test_case
            "verdict invariant under renaming"
            `Quick
            test_renaming_invariance;
        ] );
    ]
