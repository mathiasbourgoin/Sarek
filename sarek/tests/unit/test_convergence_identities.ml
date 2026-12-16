(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Convergence analysis: which helper a call means (#582, #636).
 *
 * Every kernel is typed from source and checked by Sarek_convergence, as the
 * PPX does. Since PR #643 the typer gives every binder that hides another one a
 * fresh name and refuses a helper used as a value (an argument, a result, a
 * matched value), so the name of a helper in the typed tree IS its definition.
 * These tests pin that the analysis reads every call accordingly:
 *
 * - the source shapes of #582 and #636 are refused by the typer, and the
 *   remaining shapes (a scalar parameter, an alias or a local helper named
 *   like another helper) get the verdict of the helper they denote;
 * - a helper nobody calls is still checked;
 * - helpers defined twice resolve as the typer resolves them;
 * - the recursion guards are keyed on the activation (helper, varying
 *   arguments, and for the scan of writes the control the call is reached
 *   under): a recursive call whose arguments vary differently is followed;
 * - a call whose re-check would involve more than 8 distinct helpers refuses
 *   the kernel instead of being accepted unchecked;
 * - SAREK_CONVERGENCE_MAX_DEPTH, when set, refuses a kernel whose helper
 *   unfolding goes deeper.
 *
 * Each refused kernel has an accepted twin that differs only in a uniform
 * argument or a renamed binder, so a refusal is not an accident of the shape.
 ******************************************************************************)

let () = Sarek_stdlib.force_init ()

(** {1 Kernels from source} *)

type verdict =
  | Accept
  | Refuse  (** refused by the convergence analysis *)
  | Too_deep  (** refused: re-check nested deeper than the limit *)
  | Over_limit of int
      (** refused: unfolding past this SAREK_CONVERGENCE_MAX_DEPTH, the message
          naming the variable and the limit *)
  | Untyped of string  (** refused by the typer, with this message prefix *)

let show = function
  | Accept -> "accepted"
  | Refuse -> "refused"
  | Too_deep -> "refused (re-check too deep)"
  | Over_limit n -> Printf.sprintf "refused (unfolding limit %d)" n
  | Untyped m -> "refused by the typer: " ^ m

let contains msg needle =
  let nh = String.length msg and nn = String.length needle in
  let rec go i = i + nn <= nh && (String.sub msg i nn = needle || go (i + 1)) in
  go 0

(** The kernel [src], typed and checked with the unfolding limit [max_depth]
    (none by default, whatever the environment says). *)
let check_source ?max_depth src =
  let payload = Ppxlib.Parse.expression (Lexing.from_string src) in
  let ast = Sarek_parse.parse_payload payload in
  match Sarek_typer.infer_kernel Sarek_env.(empty |> with_stdlib) ast with
  | Error errors ->
      Untyped (String.concat "; " (List.map Sarek_error.error_to_string errors))
  | Ok tk -> (
      match Sarek_convergence.check_kernel ~max_depth tk with
      | Ok () -> Accept
      | Error errors -> (
          let names_limit n e =
            contains
              (Sarek_error.error_to_string e)
              (Printf.sprintf
                 "the limit set by %s=%d,"
                 Sarek_convergence.unfold_limit_variable
                 n)
          in
          match max_depth with
          | Some n when List.exists (names_limit n) errors -> Over_limit n
          | _ ->
              if
                List.exists
                  (fun e ->
                    contains
                      (Sarek_error.error_to_string e)
                      "inside the re-checks of")
                  errors
              then Too_deep
              else Refuse))

let matches expected got =
  match (expected, got) with
  | Untyped needle, Untyped msg -> contains msg needle
  | _ -> expected = got

(* every case of a test is checked; the test fails with all mismatches *)
let failed = ref []

let expect ?max_depth msg expected src =
  let got = check_source ?max_depth src in
  if not (matches expected got) then
    failed :=
      Printf.sprintf "%s: expected %s, got %s" msg (show expected) (show got)
      :: !failed

let cases test () =
  failed := [] ;
  test () ;
  if !failed <> [] then
    Alcotest.failf "%s" (String.concat "\n" (List.rev !failed))

(** [f ()] in at most [limit] seconds of CPU time. *)
let timed msg limit f () =
  let t0 = Sys.time () in
  f () ;
  let dt = Sys.time () -. t0 in
  if dt > limit then Alcotest.failf "%s: %.2fs (limit %.0fs)" msg dt limit

(** A kernel with a mutable [m], [tail], then a barrier guarded by [m]. *)
let with_m tail =
  "fun (v : int32 vector) ->\n  let m = mut 0l in\n" ^ tail
  ^ "\n  if m > 0l then block_barrier () ;\n  v.(thread_idx_x) <- 0l"

(** {1 #582: a parameter named like a helper} *)

let test_582 () =
  (* The issue's kernel: [f]'s parameter [f] is a helper passed as an
     argument. A helper is not a value since PR #643. *)
  expect
    "#582 as reported: a helper as an argument"
    (Untyped "This argument is a function")
    (with_m
       "  let f (f : int32 -> int32) : unit = m := f 0l in\n\
       \  let h (x : int32) : int32 = thread_idx_x in\n\
       \  f h ;") ;
  (* What is left expressible: a scalar parameter named like a helper. *)
  expect
    "scalar parameter named like another helper, varying argument"
    Refuse
    (with_m
       "  let g (x : int32) : int32 = 0l in\n\
       \  let f (g : int32) : unit = m := g in\n\
       \  f thread_idx_x ;") ;
  expect
    "scalar parameter named like a thread-reading helper, uniform argument"
    Accept
    (with_m
       "  let g (x : int32) : int32 = thread_idx_x in\n\
       \  let f (g : int32) : unit = m := g in\n\
       \  f 0l ;") ;
  expect
    "scalar parameter named like its own helper, varying argument"
    Refuse
    (with_m "  let f (f : int32) : unit = m := f in\n  f thread_idx_x ;") ;
  expect
    "scalar parameter named like its own helper, uniform argument"
    Accept
    (with_m "  let f (f : int32) : unit = m := f in\n  f 0l ;")

(** {1 #636: which helpers synchronise} *)

let test_636 () =
  expect
    "#636 as reported: a barrier behind a helper argument"
    (Untyped "This argument is a function")
    {|fun (v : int32 vector) ->
  let g (n : int32) : unit = if n > 16l then block_barrier () in
  let f (g2 : int32 -> unit) (x : int32) : unit = if x > 16l then g2 0l in
  f g thread_idx_x ;
  v.(thread_idx_x) <- 0l|} ;
  expect
    "a synchronising helper selected per thread"
    Refuse
    {|fun (v : int32 vector) ->
  let g (n : int32) : int32 = block_barrier () ; n in
  let u (n : int32) : int32 = n in
  let k = if thread_idx_x > 16l then g else u in
  v.(thread_idx_x) <- k 0l|} ;
  expect
    "an alias of a synchronising helper, called in divergence"
    Refuse
    {|fun (v : int32 vector) ->
  let s (n : int32) : int32 = block_barrier () ; n in
  let u (n : int32) : int32 = n in
  (let a = s in if thread_idx_x > 3l then v.(0) <- a 1l) ;
  v.(thread_idx_x) <- 0l|} ;
  (* #636's false positive: a name of a synchronising helper rebound to
     something that does not synchronise *)
  expect
    "an alias named like a synchronising helper, bound to a uniform one"
    Accept
    {|fun (v : int32 vector) ->
  let s (n : int32) : int32 = block_barrier () ; n in
  let u (n : int32) : int32 = n in
  v.(1) <- s 0l ;
  (let s = u in if thread_idx_x > 3l then v.(0) <- s 1l) ;
  v.(thread_idx_x) <- 0l|} ;
  expect
    "a scalar parameter named like a synchronising helper"
    Accept
    {|let s (n : int32) : int32 = block_barrier () ; n in
fun (v : int32 vector) ->
  let f (s : int32) : int32 = s + 1l in
  if thread_idx_x > 3l then v.(0) <- f 1l ;
  v.(thread_idx_x) <- s 0l|} ;
  expect
    "a local helper shadowing a synchronising module helper"
    Accept
    {|let s (n : int32) : int32 = block_barrier () ; n in
fun (v : int32 vector) ->
  v.(1) <- s 0l ;
  let s (n : int32) : int32 = n + 1l in
  if thread_idx_x > 3l then v.(0) <- s 1l ;
  v.(thread_idx_x) <- 0l|} ;
  expect
    "a synchronising local helper shadowing a uniform module helper"
    Refuse
    {|let s (n : int32) : int32 = n in
fun (v : int32 vector) ->
  let s (n : int32) : int32 = block_barrier () ; n in
  if thread_idx_x > 3l then v.(0) <- s 1l ;
  v.(thread_idx_x) <- 0l|}

(** {1 Function values (hole 1 of #639)}

    A helper used as a value other than a direct call or a let-bound alias is
    refused before the analysis runs: by the typer (argument, result, matched
    value), or by defunctionalization (tuple, mutable), which the PPX runs after
    this check. *)

let defunc_refuses src =
  let payload = Ppxlib.Parse.expression (Lexing.from_string src) in
  let ast = Sarek_parse.parse_payload payload in
  match Sarek_typer.infer_kernel Sarek_env.(empty |> with_stdlib) ast with
  | Error _ -> false
  | Ok tk -> (
      match tk |> Sarek_mono.monomorphize |> Sarek_defunc.defunctionalize with
      | _ -> false
      | exception Sarek_error.Sarek_error (Function_value_escapes _) -> true)

let test_function_values () =
  expect
    "matching on a helper"
    (Untyped "The matched value is a function")
    (with_m
       "  let h (x : int32) : int32 = thread_idx_x in\n\
       \  let f = h in\n\
       \  (match f with k -> m := k 0l) ;") ;
  let refused_later msg src =
    if not (defunc_refuses src) then
      failed := (msg ^ ": not refused by defunctionalization") :: !failed
  in
  refused_later
    "helpers in a tuple"
    {|fun (v : int32 vector) ->
  let h (x : int32) : int32 = thread_idx_x in
  let u (x : int32) : int32 = x in
  let p = (h, u) in
  let (a, b) = p in
  if (a 0l) > 0l then block_barrier () ;
  v.(thread_idx_x) <- 0l|} ;
  refused_later
    "a helper in a mutable"
    {|fun (v : int32 vector) ->
  let h (x : int32) : int32 = thread_idx_x in
  let u (x : int32) : int32 = x in
  let f = mut u in
  f := h ;
  if (f 0l) > 0l then block_barrier () ;
  v.(thread_idx_x) <- 0l|}

(** {1 A helper nobody calls is still checked (hole 2 of #639)} *)

let g_def =
  "let g (k : int32) : int32 = (if k > 17l then block_barrier ()) ; k in"

let test_uncalled_checked () =
  expect
    "uncalled helper with a barrier under a thread test"
    Refuse
    {|fun (v : int32 vector) ->
  let u (x : int32) = if thread_idx_x > 0l then block_barrier () in
  v.(thread_idx_x) <- 0l|} ;
  expect
    "uncalled helper with a barrier under its parameter"
    Accept
    {|fun (v : int32 vector) ->
  let u (x : int32) = if x > 0l then block_barrier () in
  v.(thread_idx_x) <- 0l|} ;
  expect
    "inner f in a local helper, never called"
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
    "inner f in a module function, never called"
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
    "inner f in the kernel body, never called"
    Refuse
    (Printf.sprintf
       {|%s
let f (x : int32) : int32 = x in
fun (v : int32 vector) ->
  v.(0) <- (let f (y : int32) : int32 = g thread_idx_x in 1l) ;
  v.(thread_idx_x) <- f 2l|}
       g_def) ;
  expect
    "inner f in a sequence, never called"
    Refuse
    (Printf.sprintf
       {|fun (v : int32 vector) ->
  %s
  let f (x : int32) : int32 = x in
  (let f (y : int32) : int32 = g thread_idx_x in ()) ;
  v.(thread_idx_x) <- f 2l|}
       g_def) ;
  expect
    "inner f in a sequence, never called, uniform argument"
    Accept
    (Printf.sprintf
       {|fun (v : int32 vector) ->
  %s
  let f (x : int32) : int32 = x in
  (let f (y : int32) : int32 = g block_idx_x in ()) ;
  v.(thread_idx_x) <- f 2l|}
       g_def)

(** {1 Helpers defined twice (hole 3 of #639)}

    A module [let] is not recursive: inside the second [f], [f] is the first
    one, for the typer, the tail-recursion pass and lowering alike (PR #643, R5;
    test_name_resolution pins the lowered calls). A kernel-local [let] helper is
    recursive. The verdicts follow the helper each name denotes. *)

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

let test_duplicates () =
  (* without a barrier: no false refusal *)
  expect
    "two module functions of one name, no barrier"
    Accept
    {|let f (x : int32) : int32 = x + 1l in
let f (x : int32) : int32 = f x + thread_idx_x in
fun (v : int32 vector) ->
  if thread_idx_x > 3l then v.(thread_idx_x) <- f thread_idx_x|} ;
  expect
    "a module function after both definitions calls the name"
    Accept
    {|let f (x : int32) : int32 = x + 1l in
let f (x : int32) : int32 = x + 2l in
let g (x : int32) : int32 = f x in
fun (v : int32 vector) ->
  v.(thread_idx_x) <- g thread_idx_x ;
  block_barrier ()|} ;
  (* the second [f] calls the first one, which does not recurse *)
  expect
    "the second definition calls the first under a thread test"
    Accept
    {|let f (k : int32) : int32 = k in
let f (x : int32) : int32 =
  block_barrier () ;
  if x > thread_idx_x then f (x - 1l) else 0l
in
fun (v : int32 vector) ->
  v.(thread_idx_x) <- f 40l|} ;
  (* a local helper is recursive: the inner [f] is itself *)
  expect
    "the kernel-local second definition recurses under a thread test"
    Refuse
    {|fun (v : int32 vector) ->
  let f (k : int32) : int32 = k in
  let f (x : int32) : int32 =
    block_barrier () ;
    if x > thread_idx_x then f (x - 1l) else 0l
  in
  v.(thread_idx_x) <- f 40l|} ;
  expect
    "an earlier function calls the first of two (barrier first)"
    Refuse
    (dup_earlier "block_barrier () ; x" "x") ;
  expect
    "an earlier function calls the first of two (barrier second)"
    Accept
    (dup_earlier "x" "block_barrier () ; x") ;
  expect
    "called after both in divergence (barrier in the first)"
    Accept
    (sync_positions "block_barrier () ; x" "x") ;
  expect
    "called after both in divergence (barrier in the last)"
    Refuse
    (sync_positions "x" "block_barrier () ; x")

(** {1 Recursion guards keyed on the activation (hole 4 of #639)} *)

let recursive_write cond =
  with_m
    (Printf.sprintf
       "  let f (x : int32) (k : int32) : unit =\n\
       \    m := k ;\n\
       \    if k < 1l then (if %s > 3l then f x (k + 1l)) in\n\
       \  f thread_idx_x 0l ;"
       cond)

let test_activation_guard () =
  (* a same-named inner helper is another helper: unfolding the outer [f] does
     not cut the call of the inner one *)
  expect
    "inner f writes m, outer f called with a varying argument"
    Refuse
    (with_m
       "  let f (x : int32) : int32 = (let f (y : int32) : int32 = (m := y ; \
        y) in f x) in\n\
       \  v.(0) <- f thread_idx_x ;") ;
  expect
    "inner f writes m, outer f called with a uniform argument"
    Accept
    (with_m
       "  let f (x : int32) : int32 = (let f (y : int32) : int32 = (m := y ; \
        y) in f x) in\n\
       \  v.(0) <- f 0l ;") ;
  expect
    "inner f has a barrier under its parameter, outer f varying"
    Refuse
    {|fun (v : int32 vector) ->
  let f (x : int32) : unit = (let f (y : int32) : unit = if y > 3l then block_barrier () in f x) in
  f thread_idx_x ;
  v.(thread_idx_x) <- 0l|} ;
  expect
    "inner f has a barrier under its parameter, outer f uniform"
    Accept
    {|fun (v : int32 vector) ->
  let f (x : int32) : unit = (let f (y : int32) : unit = if y > 3l then block_barrier () in f x) in
  f block_idx_x ;
  v.(thread_idx_x) <- 0l|} ;
  (* an alias inside a helper named like a later helper *)
  expect
    "alias k of a writing helper inside f, f called through helper k"
    Refuse
    (with_m
       "  let w (x : int32) : int32 = (m := x ; x) in\n\
       \  let f (x : int32) : int32 = (let k = w in k x) in\n\
       \  let k (y : int32) : int32 = f y in\n\
       \  v.(0) <- k thread_idx_x ;") ;
  expect
    "alias k of a writing helper inside f, uniform argument"
    Accept
    (with_m
       "  let w (x : int32) : int32 = (m := x ; x) in\n\
       \  let f (x : int32) : int32 = (let k = w in k x) in\n\
       \  let k (y : int32) : int32 = f y in\n\
       \  v.(0) <- k block_idx_x ;") ;
  (* A recursive call whose arguments vary differently from the activation in
     progress: [f thread_idx_x 0l] calls [f 0l a], where [b] varies. Keyed on
     the name alone, the guard cut that call. *)
  expect
    "recursion with permuted arguments: write"
    Refuse
    (with_m
       "  let f (a : int32) (b : int32) : unit =\n\
       \    m := b ;\n\
       \    if block_idx_x > 0l then f b a in\n\
       \  f thread_idx_x 0l ;") ;
  expect
    "recursion with permuted arguments: write, uniform twin"
    Accept
    (with_m
       "  let f (a : int32) (b : int32) : unit =\n\
       \    m := b ;\n\
       \    if block_idx_x > 0l then f b a in\n\
       \  f block_idx_x 0l ;") ;
  (* The same helper and the same varying arguments, but the recursive call is
     under thread-varying control: its write [m := a] happens in divergence
     (threads above 3 end with [m = 2], the others with [m = 0]). *)
  expect
    "recursion under varying control: write"
    Refuse
    (with_m
       "  let f (a : int32) : unit =\n\
       \    m := a ;\n\
       \    if a < 2l then (if thread_idx_x > 3l then f (a + 1l)) in\n\
       \  f 0l ;") ;
  expect
    "recursion under uniform control: write, twin"
    Accept
    (with_m
       "  let f (a : int32) : unit =\n\
       \    m := a ;\n\
       \    if a < 2l then (if block_idx_x > 3l then f (a + 1l)) in\n\
       \  f 0l ;") ;
  expect
    "recursion with permuted arguments: barrier"
    Refuse
    {|fun (v : int32 vector) ->
  let f (a : int32) (b : int32) : unit =
    (if b > 3l then block_barrier ()) ;
    if block_idx_x > 0l then f 0l a in
  f thread_idx_x 0l ;
  v.(thread_idx_x) <- 0l|} ;
  expect
    "recursion with permuted arguments: barrier, uniform twin"
    Accept
    {|fun (v : int32 vector) ->
  let f (a : int32) (b : int32) : unit =
    (if b > 3l then block_barrier ()) ;
    if block_idx_x > 0l then f 0l a in
  f block_idx_x 0l ;
  v.(thread_idx_x) <- 0l|} ;
  (* A result is varying when an argument is, before the helper is unfolded:
     with uniform arguments, the refusal comes from unfolding the recursion
     down to the result that reads the thread index. *)
  expect
    "recursive result reading the thread index, uniform arguments"
    Refuse
    {|fun (v : int32 vector) ->
  let f (a : int32) (b : int32) : int32 =
    if a > 0l then f (a - 1l) b else thread_idx_x + b in
  if (f 2l 0l) > 3l then block_barrier () ;
  v.(thread_idx_x) <- 0l|} ;
  expect
    "recursive result reading the block index, uniform arguments, twin"
    Accept
    {|fun (v : int32 vector) ->
  let f (a : int32) (b : int32) : int32 =
    if a > 0l then f (a - 1l) b else block_idx_x + b in
  if (f 2l 0l) > 3l then block_barrier () ;
  v.(thread_idx_x) <- 0l|} ;
  (* H-3: a scan of [f]'s writes in progress under converged control (the
     entry call) does not cover the same call under thread-varying control
     (the recursive call): only threads with [x > 3] set [m] to 1. *)
  expect
    "recursive write reached under varying control, same arguments"
    Refuse
    (recursive_write "x") ;
  expect
    "recursive write reached under uniform control, twin"
    Accept
    (recursive_write "block_idx_x")

(** {1 No depth past which a call is accepted unchecked}

    [h0 x] calls [h1 x] ... calls [h{n-1} x], which has a barrier under [leaf]
    ([x] by default). The re-check of a call stopped at 8 nested helpers and
    accepted the call; past 8 it now refuses the kernel. *)

let chain ?(leaf = "x") n arg =
  let helper i =
    if i = n - 1 then
      Printf.sprintf
        "  let h%d (x : int32) : unit = if %s > 3l then block_barrier () in"
        i
        leaf
    else Printf.sprintf "  let h%d (x : int32) : unit = h%d x in" i (i + 1)
  in
  "fun (v : int32 vector) ->\n"
  ^ String.concat "\n" (List.rev (List.init n helper))
  ^ Printf.sprintf "\n  h0 %s ;\n  v.(thread_idx_x) <- 0l" arg

let test_depth () =
  List.iter
    (fun n ->
      expect
        (Printf.sprintf "chain of %d helpers, varying argument" n)
        (if n <= 8 then Refuse else Too_deep)
        (chain n "thread_idx_x") ;
      expect
        (Printf.sprintf "chain of %d helpers, uniform argument" n)
        Accept
        (chain n "block_idx_x"))
    [2; 8; 9; 12; 40] ;
  (* the limit is conservative: past it a kernel whose barrier is uniform is
     refused too *)
  expect
    "chain of 8 helpers, varying argument, uniform barrier"
    Accept
    (chain ~leaf:"block_idx_x" 8 "thread_idx_x") ;
  expect
    "chain of 9 helpers, varying argument, uniform barrier"
    Too_deep
    (chain ~leaf:"block_idx_x" 9 "thread_idx_x") ;
  (* the depth refusal stops the strict analysis: it hides [b]'s barrier under
     its parameter, which only the re-check of H-1 would report (a known
     limitation, pinned here) *)
  let src =
    "fun (v : int32 vector) ->\n\
    \  let b (y : int32) : unit = if y > 3l then block_barrier () in\n"
    ^ String.concat
        "\n"
        (List.tl (String.split_on_char '\n' (chain 9 "thread_idx_x")))
    |> fun s ->
    Str.global_replace
      (Str.regexp_string "h0 thread_idx_x ;")
      "h0 thread_idx_x ;\n  b thread_idx_x ;"
      s
  in
  let payload = Ppxlib.Parse.expression (Lexing.from_string src) in
  let ast = Sarek_parse.parse_payload payload in
  match Sarek_typer.infer_kernel Sarek_env.(empty |> with_stdlib) ast with
  | Error _ -> failed := "depth and barrier: untyped" :: !failed
  | Ok tk -> (
      match Sarek_convergence.check_kernel ~max_depth:None tk with
      | Error errors
        when List.exists
               (fun e ->
                 contains
                   (Sarek_error.error_to_string e)
                   "inside the re-checks of")
               errors
             && not
                  (List.exists
                     (function
                       | Sarek_error.Barrier_in_diverged_flow _ -> true
                       | _ -> false)
                     errors) ->
          ()
      | _ ->
          failed :=
            "depth and barrier: expected the depth refusal alone" :: !failed)

(** [f a0 .. a{n-1}] calls itself once per adjacent pair of its arguments,
    swapped; the call passes [first] to the even arguments. The barrier or the
    write reads the last argument, uniform at the first call and varying after a
    swap: a guard keyed on the helper name alone cut that call. (A call result
    is varying as soon as an argument is, so a result has no such case.) *)
let permuting kind n first =
  let params =
    String.concat " " (List.init n (fun i -> Printf.sprintf "(a%d : int32)" i))
  in
  let swapped k =
    String.concat
      " "
      (List.init n (fun i ->
           Printf.sprintf
             "a%d"
             (if i = k then k + 1 else if i = k + 1 then k else i)))
  in
  let calls prefix =
    String.concat
      " ;\n"
      (List.init (n - 1) (fun k ->
           Printf.sprintf "      %sf %s" prefix (swapped k)))
  in
  let args =
    String.concat
      " "
      (List.init n (fun i -> if i mod 2 = 0 then first else "0l"))
  in
  match kind with
  | `Barrier ->
      Printf.sprintf
        {|fun (v : int32 vector) ->
  let f %s : unit =
    (if a%d > 3l then block_barrier ()) ;
    if block_idx_x > 0l then (
%s) in
  f %s ;
  v.(thread_idx_x) <- 0l|}
        params
        (n - 1)
        (calls "")
        args
  | `Write ->
      with_m
        (Printf.sprintf
           "  let f %s : unit =\n\
           \    m := a%d ;\n\
           \    if block_idx_x > 0l then (\n\
            %s) in\n\
           \  f %s ;"
           params
           (n - 1)
           (calls "")
           args)

let test_permuting () =
  List.iter
    (fun (kind, name) ->
      List.iter
        (fun n ->
          expect
            (Printf.sprintf "%s, %d permuted arguments, varying" name n)
            Refuse
            (permuting kind n "thread_idx_x") ;
          expect
            (Printf.sprintf "%s, %d permuted arguments, uniform" name n)
            Accept
            (permuting kind n "block_idx_x"))
        [2; 4])
    [(`Barrier, "barrier"); (`Write, "write")]

(** [f a0 .. a{n-1}] has a barrier under a uniform condition and calls itself
    once with its arguments rotated: each re-entry varies another argument, [n]
    activations of one helper. *)
let rotating n first =
  let params =
    String.concat " " (List.init n (fun i -> Printf.sprintf "(a%d : int32)" i))
  in
  let rotated =
    String.concat
      " "
      (List.init n (fun i -> Printf.sprintf "a%d" ((i + n - 1) mod n)))
  in
  let args =
    String.concat " " (List.init n (fun i -> if i = 0 then first else "0l"))
  in
  Printf.sprintf
    {|fun (v : int32 vector) ->
  let f %s : unit =
    (if block_idx_x > 3l then block_barrier ()) ;
    if block_idx_x > 0l then f %s in
  f %s ;
  v.(thread_idx_x) <- 0l|}
    params
    rotated
    args

(** [h0 x] calls [h1 x] ... calls [h{n-1} x], whose body is [leaf]: a call of
    the module function [g], which has a barrier under its parameter, or of [k],
    which has none. *)
let chain_to leaf n arg =
  let helper i =
    if i = n - 1 then
      Printf.sprintf "  let h%d (x : int32) : unit = %s in" i leaf
    else Printf.sprintf "  let h%d (x : int32) : unit = h%d x in" i (i + 1)
  in
  "let g (x : int32) : unit = if x > 3l then block_barrier () in\n\
   let k (x : int32) : int32 = x + 1l in\n\
   fun (v : int32 vector) ->\n"
  ^ String.concat "\n" (List.rev (List.init n helper))
  ^ Printf.sprintf
      "\n  h0 %s ;\n  block_barrier () ;\n  v.(thread_idx_x) <- 0l"
      arg

let test_distinct_helpers () =
  (* re-entries of one helper do not count against the limit *)
  List.iter
    (fun n ->
      expect
        (Printf.sprintf "%d rotated arguments, uniform barrier" n)
        Accept
        (rotating n "thread_idx_x"))
    [9; 10] ;
  (* only helpers that reach a synchronisation point are re-checked *)
  expect
    "chain of 20 helpers reaching no barrier, varying argument"
    Accept
    (chain_to "v.(0) <- k x" 20 "thread_idx_x") ;
  expect
    "chain of 4 helpers reaching a module function's barrier, varying"
    Refuse
    (chain_to "g x" 4 "thread_idx_x") ;
  expect
    "chain of 4 helpers reaching a module function's barrier, uniform"
    Accept
    (chain_to "g x" 4 "block_idx_x") ;
  expect
    "chain of 20 helpers reaching a module function's barrier, varying"
    Too_deep
    (chain_to "g x" 20 "thread_idx_x")

(** {1 Unfolding limit (SAREK_CONVERGENCE_MAX_DEPTH)}

    [f c a0 .. a{n-1}] calls itself once per rotation of [a0 .. a{n-1}]; the
    first call passes one varying argument. Each order in which the rotations
    reach the parameters is a separate path of activations: factorial in [n],
    about 6 s at [n = 10] without a limit. [`Write] writes a mutable read before
    a barrier (the write scan), [`Barrier] has a uniform barrier (the re-check);
    both kernels are valid. *)
let all_rotations kind n =
  let params =
    String.concat " " (List.init n (fun i -> Printf.sprintf "(a%d : int32)" i))
  in
  let rotation k =
    String.concat
      " "
      (List.init n (fun i -> Printf.sprintf "a%d" ((i + n - k) mod n)))
  in
  let calls =
    String.concat
      " ;\n      "
      (List.init (n - 1) (fun k -> "f (c - 1l) " ^ rotation (k + 1)))
  in
  let args =
    String.concat
      " "
      (List.init n (fun i -> if i = 0 then "thread_idx_x" else "0l"))
  in
  match kind with
  | `Write ->
      with_m
        (Printf.sprintf
           "  let f (c : int32) %s : unit =\n\
           \    m := c ;\n\
           \    if c > 0l then (\n\
           \      %s) in\n\
           \  f 5l %s ;"
           params
           calls
           args)
  | `Barrier ->
      Printf.sprintf
        "fun (v : int32 vector) ->\n\
        \  let f (c : int32) %s : unit =\n\
        \    (if block_idx_x > 3l then block_barrier ()) ;\n\
        \    if c > 0l then (\n\
        \      %s) in\n\
        \  f 5l %s ;\n\
        \  v.(thread_idx_x) <- 0l"
        params
        calls
        args

let test_unfold_limit () =
  (* a small limit refuses the factorial cases at once, naming the variable
     and the limit *)
  List.iter
    (fun (kind, name) ->
      expect
        ~max_depth:4
        (Printf.sprintf "%s, 10 rotated arguments, limit 4" name)
        (Over_limit 4)
        (all_rotations kind 10))
    [(`Write, "write"); (`Barrier, "barrier")] ;
  (* the result unfolding: [h0 x] returns [h1 x] ... returns [x] *)
  let results n =
    let helper i =
      if i = n - 1 then Printf.sprintf "  let h%d (x : int32) : int32 = x in" i
      else Printf.sprintf "  let h%d (x : int32) : int32 = h%d x in" i (i + 1)
    in
    "fun (v : int32 vector) ->\n"
    ^ String.concat "\n" (List.rev (List.init n helper))
    ^ "\n\
      \  if (h0 block_idx_x) > 3l then block_barrier () ;\n\
      \  v.(thread_idx_x) <- 0l"
  in
  expect
    ~max_depth:4
    "result through 6 nested helpers, limit 4"
    (Over_limit 4)
    (results 6) ;
  expect
    ~max_depth:6
    "result through 6 nested helpers, limit 6"
    Accept
    (results 6) ;
  expect "result through 6 nested helpers, no limit" Accept (results 6) ;
  (* both limits on a chain of 9 synchronising helpers: below 8 the variable's
     refusal comes first; at 8 the cap of 8 distinct helpers is checked first
     and its message, which does not name the variable, is the one given *)
  expect
    ~max_depth:6
    "chain of 9 helpers, limit 6"
    (Over_limit 6)
    (chain 9 "thread_idx_x") ;
  expect
    ~max_depth:8
    "chain of 9 helpers, limit 8"
    Too_deep
    (chain 9 "thread_idx_x") ;
  (* without a limit, or within it, the verdicts are unchanged *)
  List.iter
    (fun (kind, name) ->
      expect
        (Printf.sprintf "%s, 4 rotated arguments, no limit" name)
        Accept
        (all_rotations kind 4) ;
      expect
        ~max_depth:6
        (Printf.sprintf "%s, 4 rotated arguments, limit 6" name)
        Accept
        (all_rotations kind 4))
    [(`Write, "write"); (`Barrier, "barrier")] ;
  expect
    ~max_depth:6
    "chain of 4 helpers reaching a module function's barrier, limit 6"
    Refuse
    (chain_to "g x" 4 "thread_idx_x") ;
  expect
    "recursive write reached under varying control, no limit"
    Refuse
    (recursive_write "x") ;
  (* the variable: a positive integer, spaces ignored; anything else is no
     limit *)
  List.iter
    (fun (value, expected) ->
      if Sarek_convergence.unfold_limit_of_string value <> expected then
        failed :=
          Printf.sprintf
            "%s=%s: unexpected limit"
            Sarek_convergence.unfold_limit_variable
            (Option.value ~default:"(unset)" value)
          :: !failed)
    [
      (None, None);
      (Some "6", Some 6);
      (Some " 12 ", Some 12);
      (Some "0", None);
      (Some "-3", None);
      (Some "", None);
      (Some "deep", None);
    ]

(** Re-entry through an inner helper under thread-varying control: the writes of
    the re-entered [f] happen in divergence. *)
let reentry cond =
  with_m
    (Printf.sprintf
       "  let f (a : int32) : unit =\n\
       \    (let g (y : int32) : unit = f y in\n\
       \     m := a ;\n\
       \     if a < 2l then (if %s > 3l then g (a + 1l))) in\n\
       \  f 0l ;"
       cond)

(** {1 Module constants (#644)}

    A module constant is varying when its initialiser is: a thread intrinsic,
    another varying constant, or a helper call that returns a thread-dependent
    value. Each refused kernel has a twin whose constant reads [block_idx_x]. *)

let module_const ~prelude ~body index =
  Printf.sprintf
    "%s\nfun (v : int32 vector) ->\n%s\n  v.(thread_idx_x) <- 0l"
    (Printf.sprintf prelude index)
    body

let test_module_constants () =
  let pair msg ~prelude ~body =
    expect
      (msg ^ ", thread index")
      Refuse
      (module_const ~prelude ~body "thread_idx_x") ;
    expect
      (msg ^ ", block index")
      Accept
      (module_const ~prelude ~body "block_idx_x")
  in
  pair
    "constant read in a guard"
    ~prelude:"let (n : int32) = %s in"
    ~body:"  (if n > 3l then block_barrier ()) ;" ;
  pair
    "constant read by a local helper whose barrier depends on it"
    ~prelude:"let (n : int32) = %s in"
    ~body:
      "  let h (x : int32) : unit = if n > 3l then block_barrier () in\n\
      \  h 0l ;" ;
  pair
    "constant read by a module function whose barrier depends on it"
    ~prelude:
      "let (n : int32) = %s in\n\
       let g (x : int32) : unit = if n > x then block_barrier () in"
    ~body:"  g 3l ;" ;
  pair
    "constant derived from another varying constant"
    ~prelude:"let (n : int32) = %s in\nlet (k : int32) = n + 1l in"
    ~body:"  (if k > 3l then block_barrier ()) ;" ;
  pair
    "constant from a helper call with uniform arguments"
    ~prelude:"let f (x : int32) : int32 = x + %s in\nlet (n : int32) = f 0l in"
    ~body:"  (if n > 3l then block_barrier ()) ;" ;
  (* each item sees only the constants defined before it: a local [n] of a
     function defined before the varying constant [n] is its own *)
  List.iter
    (fun (form, local_n) ->
      expect
        ("function defined before a varying constant, local n by " ^ form)
        Accept
        (Printf.sprintf
           "let g (x : int32) : unit = %s in\n\
            let (n : int32) = thread_idx_x in\n\
            fun (v : int32 vector) ->\n\
           \  g 3l ;\n\
           \  v.(n) <- 0l"
           local_n))
    [
      ("let", "let n = 4l in if n > x then block_barrier ()");
      ("let mut", "let n = mut 4l in if n > x then block_barrier ()");
      ("for", "for n = 0l to 3l do (if n > x then block_barrier ()) done");
    ] ;
  (* a kernel parameter named like a varying constant is uniform: the typer
     renames it apart from an inline constant, not from an external
     ([@sarek.module]) one, which this kernel gets as the first module item *)
  (let typed src =
     let payload = Ppxlib.Parse.expression (Lexing.from_string src) in
     match
       Sarek_typer.infer_kernel
         Sarek_env.(empty |> with_stdlib)
         (Sarek_parse.parse_payload payload)
     with
     | Ok tk -> tk
     | Error _ -> Alcotest.failf "untyped: %s" src
   in
   let const =
     typed
       "let (nconst : int32) = thread_idx_x in\n\
        fun (v : int32 vector) -> v.(thread_idx_x) <- nconst"
   in
   let kernel =
     typed
       "fun (v : int32 vector) (nconst : int32) ->\n\
       \  (if nconst > 3l then block_barrier ()) ;\n\
       \  v.(thread_idx_x) <- nconst"
   in
   let with_external =
     {
       kernel with
       Sarek_typed_ast.tkern_module_items = const.tkern_module_items;
       tkern_external_item_count = 1;
     }
   in
   match Sarek_convergence.check_kernel ~max_depth:None with_external with
   | Ok () -> ()
   | Error _ ->
       failed :=
         "kernel parameter named like an external varying constant: refused"
         :: !failed) ;
  (* the constants are analysed only when the kernel synchronises: with an
     unfolding limit of 1, a constant computed through two helpers reaches the
     limit, which names the variable; without a barrier nothing is analysed *)
  let through_helpers body =
    "let f2 (x : int32) : int32 = x in\n\
     let f1 (x : int32) : int32 = f2 x in\n\
     let (n : int32) = f1 4l in\n\
     fun (v : int32 vector) ->\n" ^ body ^ "\n  v.(thread_idx_x) <- n"
  in
  expect
    ~max_depth:1
    "constant through two helpers, barrier, limit 1"
    (Over_limit 1)
    (through_helpers "  (if n > 3l then block_barrier ()) ;") ;
  expect
    ~max_depth:1
    "constant through two helpers, no barrier, limit 1"
    Accept
    (through_helpers "  v.(0) <- 1l ;") ;
  expect
    "constant through two helpers, barrier, no limit"
    Accept
    (through_helpers "  (if n > 3l then block_barrier ()) ;") ;
  (* a uniform constant stays uniform *)
  expect
    "literal constant in a guard"
    Accept
    (module_const
       ~prelude:"let (n : int32) = 4l in%s"
       ~body:"  (if n > 3l then block_barrier ()) ;"
       "") ;
  expect
    "constant from a literal, read by a helper"
    Accept
    (module_const
       ~prelude:"let (n : int32) = 4l in%s"
       ~body:
         "  let h (x : int32) : unit = if n > x then block_barrier () in\n\
         \  h 3l ;"
       "")

let test_reentry () =
  expect
    "re-entry through an inner helper, varying control"
    Refuse
    (reentry "thread_idx_x") ;
  expect
    "re-entry through an inner helper, uniform control"
    Accept
    (reentry "block_idx_x")

(** {1 Function selection}

    [let f = if op = 0l then addf else mulf] with a uniform [op] calls one
    helper for every thread (defunctionalized before the check, PR #643). *)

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

(** {1 Invariance under renaming of binders}

    Generated kernel sources whose binders share small pools of names, printed
    once with the pooled names and once with every binder renamed apart ([x_N]);
    the verdicts must agree. Helper and variable names come from disjoint pools.
    A pair where both kernels are refused by the typer for a helper passed as an
    argument is skipped; a typing refusal on one side only is a mismatch, and an
    exception or another typing refusal fails the test with its seed. *)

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

(** The refusal the generator is expected to produce: a helper passed as an
    argument. *)
let intended_refusal = "This argument is a function"

let test_renaming_invariance () =
  let mismatches = ref [] and compared = ref 0 in
  let verdict seed variant src =
    match check_source src with
    | Untyped msg when not (contains msg intended_refusal) ->
        Alcotest.failf
          "seed %d, %s kernel: unexpected typing refusal %s"
          seed
          variant
          msg
    | verdict -> verdict
    | exception e ->
        Alcotest.failf
          "seed %d, %s kernel: unexpected exception %s"
          seed
          variant
          (Printexc.to_string e)
  in
  for seed = 1 to 1500 do
    (* the same random choices, printed with pooled then with unique names *)
    let pooled =
      verdict
        seed
        "pooled"
        (gen_source (Random.State.make [|seed|]) ~unique:false)
    in
    let renamed =
      verdict
        seed
        "renamed"
        (gen_source (Random.State.make [|seed|]) ~unique:true)
    in
    match (pooled, renamed) with
    | Untyped _, Untyped _ -> ()
    | _ ->
        (* every other pair is compared, a typing refusal on one side
           included *)
        incr compared ;
        if pooled <> renamed then
          mismatches :=
            Printf.sprintf "%d (%s / %s)" seed (show pooled) (show renamed)
            :: !mismatches
  done ;
  if !compared < 300 then
    Alcotest.failf "only %d generated kernels typed" !compared ;
  if !mismatches <> [] then
    Alcotest.failf
      "verdict changed under renaming for seeds %s"
      (String.concat ", " (List.rev !mismatches))

let () =
  Alcotest.run
    "Sarek_convergence helper identities"
    [
      ( "issues",
        [
          Alcotest.test_case "#582" `Quick (cases test_582);
          Alcotest.test_case "#636" `Quick (cases test_636);
        ] );
      ( "holes of #639",
        [
          Alcotest.test_case
            "function values"
            `Quick
            (cases test_function_values);
          Alcotest.test_case
            "uncalled helpers are checked"
            `Quick
            (cases test_uncalled_checked);
          Alcotest.test_case
            "helpers defined twice"
            `Quick
            (cases test_duplicates);
          Alcotest.test_case
            "guards keyed on the activation"
            `Quick
            (cases test_activation_guard);
        ] );
      ( "depth",
        [
          Alcotest.test_case
            "re-checks past the depth limit refuse"
            `Quick
            (timed "chains" 5.0 (cases test_depth));
          Alcotest.test_case
            "distinct helpers and synchronising helpers"
            `Quick
            (timed "distinct helpers" 5.0 (cases test_distinct_helpers));
          Alcotest.test_case
            "unfolding limit"
            `Quick
            (timed "unfolding limit" 1.0 (cases test_unfold_limit));
          Alcotest.test_case
            "permuted arguments"
            `Quick
            (timed "permuted arguments" 5.0 (cases test_permuting));
        ] );
      ( "regressions",
        [
          Alcotest.test_case "re-entry" `Quick (cases test_reentry);
          Alcotest.test_case
            "module constants (#644)"
            `Quick
            (cases test_module_constants);
          Alcotest.test_case
            "uniform selection"
            `Quick
            (cases test_uniform_selection);
          Alcotest.test_case
            "verdict invariant under renaming"
            `Quick
            test_renaming_invariance;
        ] );
    ]
