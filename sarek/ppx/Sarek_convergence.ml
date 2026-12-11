(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Sarek PPX - GPU kernel DSL for OCaml
 *
 * Convergence analysis for barrier safety.
 *
 * GPU barriers require ALL threads in a workgroup to reach the barrier.
 * If threads diverge (take different branches) and only some reach the
 * barrier, the GPU deadlocks.
 *
 * This pass tracks execution mode (Converged vs Diverged) and rejects
 * barrier calls when mode is Diverged.
 *
 * Example of rejected code:
 *   if thread_idx_x > 16 then
 *     block_barrier ()   (* Error: only threads 17-31 reach this! *)
 *
 * The rules are specified in specs/convergence-semantics.md. Supersteps
 * (section 2): a superstep reached in diverged flow is an error with or
 * without [@divergent], which is inert; the body and the continuation are
 * checked in the outer mode. Let-bound variance is tracked through
 * [varying_vars]; the strict pass also follows helper parameters, helper
 * results and mutables assigned in divergence (section 3); array variance is not
 * tracked yet.
 *
 * Helper identities (#582, #636): the tree is first renamed so that every
 * binder has a unique name (Sarek_helper_ids). The analysis works on these
 * names only: helpers are resolved, guarded and memoised on their definition
 * identity and on what their arguments denote, and variance sets hold unique
 * names, so the verdict does not depend on how binders are named. The typer and
 * the code generators still resolve names their own way (not changed here).
 ******************************************************************************)

open Sarek_typed_ast
open Sarek_env
module StringSet = Set.Make (String)
module Ids = Sarek_helper_ids

(** Execution mode for convergence analysis *)
type exec_mode =
  | Converged  (** All threads in workgroup execute this code *)
  | Diverged  (** Threads may have taken different branches *)

(** The synchronisation point a helper function contains: what a call to it
    reaches. *)
type sync_kind =
  | Barrier_sync  (** a block barrier or a superstep *)
  | Warp_sync of string  (** a warp collective, by name *)

(** A helper function in scope: what a call to it can be analysed against. *)
type helper_def = {
  hd_uid : int;
      (** The identity of this definition in this scope. Guards, memos and
          lookups are keyed on it, never on a name: the same definition
          re-walked in another unfolding of its enclosing helper can capture
          another environment, and is then another identity. *)
  hd_self : string;  (** the (unique, see {!Sarek_helper_ids}) defined name *)
  hd_params : string list;
  hd_body : texpr;
  hd_defs : (string * helper_def) list;
      (** The helpers in scope at its definition (itself excluded): a call
          resolves names lexically, as the generated code does, not in the
          caller's scope. *)
  hd_opaque : StringSet.t;
      (** The names in scope at its definition bound to a function value that
          resolves to no single helper. *)
  hd_captured : StringSet.t;
      (** Thread-varying variables a nested helper captures from its definition
          site; empty for a module-level function. *)
}

(** What a function-valued name or argument denotes (strict analysis). *)
type binding =
  | Bound of helper_def  (** exactly this helper *)
  | Opaque
      (** a function value that resolves to no single helper: a call to it is
          analysed as the most conservative case *)
  | Unbound
      (** not a function the analysis tracks: a scalar, a free (external) name,
          or a parameter of a helper checked at its definition *)

(** How variance is computed. The [legacy] analysis is the first, cheap pass.
    The [strict] analysis is applied to every synchronisation point (warp
    collectives, whose missed divergence is a silent wrong answer, and barriers,
    whose missed divergence is a deadlock or undefined behaviour): it also
    follows the value of an [if]/[match], a helper result that reads the thread,
    and a mutable assigned under thread-varying control flow
    (specs/convergence-semantics.md section 3). *)
type variance = {
  strict : bool;
  defs : (string * helper_def) list;  (** helpers in scope, innermost first *)
  opaque : StringSet.t;
      (** names bound to a function value that resolves to no single helper *)
}

let legacy_variance = {strict = false; defs = []; opaque = StringSet.empty}

(** Memo of [assigned_varying], per mutable name: the scan of an inner [let mut]
    body is repeated by every enclosing [let mut], which is exponential in their
    nesting. An entry is valid for one body (physical equality), one variance
    environment and one set of visible helpers. An entry computed during a
    helper fixpoint read provisional answers: [ae_epoch] is the {!epoch} it was
    computed in ([-1] outside a fixpoint), and it is valid only while no answer
    has changed since. Cleared at each kernel check. *)
type assigned_entry = {
  ae_body : texpr;
  ae_env : StringSet.t;
  ae_vi : variance;
  ae_result : bool;
  ae_epoch : int;
  ae_reads : StringSet.t;
      (** the provisional answers it read, re-read by every reuse *)
}

(** Bumped whenever a provisional helper answer changes (see {!v_query}). *)
let epoch = ref 0

let assigned_memo : (string, assigned_entry list) Hashtbl.t = Hashtbl.create 64

(** Equivalence of two helper scopes. Every [helper_def] is interned (see
    {!intern_def}), so two scopes are the same exactly when they bind the same
    names to the same identities, in the same order. *)
let same_defs a b =
  a == b
  || List.equal (fun (n1, d1) (n2, d2) -> n1 = n2 && d1.hd_uid = d2.hd_uid) a b

(** Entries are filed per mutable and environment, so a lookup scans only the
    entries that can match. *)
let memo_key name env = String.concat "," (name :: StringSet.elements env)

let find_assigned vi env name body =
  List.find_opt
    (fun e ->
      e.ae_body == body
      && StringSet.equal e.ae_env env
      && same_defs e.ae_vi.defs vi.defs
      && StringSet.equal e.ae_vi.opaque vi.opaque
      && e.ae_vi.strict = vi.strict
      && (e.ae_epoch < 0 || e.ae_epoch = !epoch))
    (Option.value
       ~default:[]
       (Hashtbl.find_opt assigned_memo (memo_key name env)))

(** Interned definitions (see {!intern_def}). *)
let def_table : (string, helper_def list) Hashtbl.t = Hashtbl.create 64

let last_uid = ref 0

(** The (unique) names occurring in a helper body, per defined name. *)
let body_names : (string, StringSet.t) Hashtbl.t = Hashtbl.create 64

module StringMap = Map.Make (String)

(** Memo of {!site_counts}, per identity. *)
let site_counts_memo : (int, int StringMap.t) Hashtbl.t = Hashtbl.create 64

(** The helper body built for a selected function value, per [let] name and
    variance (see {!choice_def}). *)
let choice_bodies : (string * bool, texpr option) Hashtbl.t = Hashtbl.create 16

(** {2 Unfolding: memo, recursion guard, fuel}

    A helper call is unfolded once per KEY: the callee's identity and the
    abstraction of its arguments (which ones vary, which helper each
    function-valued one denotes). Every input of the unfolding is in the key, so
    two occurrences of a key are the same equation.

    Variance answers (a helper result, a write to a mutable through a call) are
    the least fixpoint of these equations, computed by {!v_query}: a key read
    while it is being computed (recursion, through a parameter or not) gives its
    current provisional answer, and every key that read an answer is computed
    again when that answer changes. Only the answers of a completed fixpoint are
    final.

    Synchronisation answers ({!call_reaches_sync}) and re-checks
    ({!check_helper_call}) are only used to refuse: a key met again on the stack
    reads "nothing" there, and the occurrence below it reports what the
    recursive one would (same body, same bindings), so every result is cached.

    Unfoldings are counted. When [fuel] runs out, or the nesting exceeds
    [max_depth], the answer is the conservative one (thread-dependent,
    synchronising, refused), never "no effect". *)

let default_fuel = 20_000

(** Unfoldings nested deeper than this are answered conservatively too. *)
let max_depth = 1_000

let fuel = ref default_fuel

(** Set when the budget ran out anywhere in the analysis (fuel or nesting): the
    kernel is then refused as a whole (see {!budget_errors}). *)
let budget_exhausted = ref false

(** What the helper bodies of the kernel being checked can do, for a call whose
    callee is unknown (an opaque function value, see {!target}): it can only be
    one of these helpers. Computed by {!set_helper_facts} on the renamed tree;
    the defaults are the conservative answers. *)
type helper_facts = {
  may_sync : bool;  (** some helper body contains a synchronisation point *)
  reads_thread : bool;  (** some helper body reads a thread-varying intrinsic *)
  reads : StringSet.t;  (** the names read in helper bodies *)
  assigns : StringSet.t;  (** the mutables assigned in helper bodies *)
  all_names : bool;  (** [reads] and [assigns] are unknown: any name *)
}

let conservative_facts =
  {
    may_sync = true;
    reads_thread = true;
    reads = StringSet.empty;
    assigns = StringSet.empty;
    all_names = true;
  }

let facts = ref conservative_facts

(** Variance fixpoint state: answers (final or provisional), the keys of the
    fixpoint in progress with how to compute them, who read each provisional
    answer, the key being computed and the keys to compute again. *)
let v_value : (string, bool) Hashtbl.t = Hashtbl.create 64

let v_final : (string, unit) Hashtbl.t = Hashtbl.create 64

let v_thunk : (string, unit -> bool) Hashtbl.t = Hashtbl.create 64

let v_readers : (string, string list) Hashtbl.t = Hashtbl.create 64

let v_current : string option ref = ref None

let v_worklist : string Queue.t = Queue.create ()

let v_depth = ref 0

(** The provisional answers read since the last mark (see {!assigned_varying}).
*)
let v_reads : StringSet.t ref = ref StringSet.empty

let v_solving = ref false

(** Set when fuel ran out: every later variance answer is "thread-dependent". *)
let v_exhausted = ref false

let reach_memo : (string, sync_kind option) Hashtbl.t = Hashtbl.create 64

let check_memo : (string, Sarek_error.error list) Hashtbl.t = Hashtbl.create 64

(** Reset every per-kernel table and the fuel. *)
let reset_run () =
  Hashtbl.reset assigned_memo ;
  Hashtbl.reset def_table ;
  Hashtbl.reset body_names ;
  Hashtbl.reset site_counts_memo ;
  Hashtbl.reset choice_bodies ;
  Hashtbl.reset v_value ;
  Hashtbl.reset v_final ;
  Hashtbl.reset v_thunk ;
  Hashtbl.reset v_readers ;
  Queue.clear v_worklist ;
  v_current := None ;
  v_reads := StringSet.empty ;
  v_depth := 0 ;
  v_solving := false ;
  v_exhausted := false ;
  budget_exhausted := false ;
  facts := conservative_facts ;
  Hashtbl.reset reach_memo ;
  Hashtbl.reset check_memo ;
  fuel := default_fuel

(** The key being computed reads the provisional answer of [key]: it is computed
    again if that answer changes. *)
let v_note_read key =
  if not (Hashtbl.mem v_final key) then begin
    v_reads := StringSet.add key !v_reads ;
    Option.iter
      (fun r ->
        let readers =
          Option.value ~default:[] (Hashtbl.find_opt v_readers key)
        in
        if not (List.mem r readers) then
          Hashtbl.replace v_readers key (r :: readers))
      !v_current
  end

let out_of_fuel () = !fuel <= 0 || !v_depth >= max_depth

(** Compute [key] again with its stored thunk; on a change, schedule its
    readers. *)
let v_eval key =
  match Hashtbl.find_opt v_thunk key with
  | None -> ()
  | Some _ when Hashtbl.find v_value key -> () (* final once true *)
  | Some _ when out_of_fuel () ->
      v_exhausted := true ;
      budget_exhausted := true ;
      incr epoch
  | Some thunk ->
      decr fuel ;
      incr v_depth ;
      let reader = !v_current in
      v_current := Some key ;
      let result = thunk () in
      v_current := reader ;
      decr v_depth ;
      if result && not (Hashtbl.find v_value key) then begin
        Hashtbl.replace v_value key true ;
        incr epoch ;
        List.iter
          (fun r -> Queue.add r v_worklist)
          (Option.value ~default:[] (Hashtbl.find_opt v_readers key))
      end

(** The variance answer for [key], computed by [thunk] (see the section header).
    The outermost query runs the fixpoint to completion and makes its answers
    final; an inner query may return a provisional answer, and its reader is
    then computed again if that answer changes. *)
let v_query key (thunk : unit -> bool) : bool =
  if !v_exhausted then true
  else if Hashtbl.mem v_final key then Hashtbl.find v_value key
  else begin
    let root = not !v_solving in
    v_solving := true ;
    v_note_read key ;
    if not (Hashtbl.mem v_thunk key) then begin
      Hashtbl.replace v_value key false ;
      Hashtbl.replace v_thunk key thunk ;
      v_eval key
    end ;
    if root then begin
      while (not (Queue.is_empty v_worklist)) && not !v_exhausted do
        v_eval (Queue.pop v_worklist)
      done ;
      Queue.clear v_worklist ;
      Hashtbl.iter
        (fun k _ ->
          if !v_exhausted then Hashtbl.remove v_value k
          else Hashtbl.replace v_final k ())
        v_thunk ;
      Hashtbl.reset v_thunk ;
      Hashtbl.reset v_readers ;
      v_solving := false
    end ;
    !v_exhausted || Hashtbl.find v_value key
  end

(** A refusal-only unfolding (see the section header): [on_hit] on recursion,
    [on_fuel] when out of fuel, every computed result cached. *)
let unfold memo ~stack ~key ~on_hit ~on_fuel compute =
  if List.mem key stack then on_hit
  else
    match Hashtbl.find_opt memo key with
    | Some result -> result
    | None when !fuel <= 0 || List.compare_length_with stack max_depth >= 0 ->
        budget_exhausted := true ;
        on_fuel
    | None ->
        decr fuel ;
        let result = compute (key :: stack) in
        Hashtbl.replace memo key result ;
        result

let binding_key = function
  | Bound d -> string_of_int d.hd_uid
  | Opaque -> "?"
  | Unbound -> "_"

let call_key (def : helper_def) flags bindings =
  String.concat
    ","
    (string_of_int def.hd_uid
    :: String.concat "" (List.map (fun b -> if b then "1" else "0") flags)
    :: List.map binding_key bindings)

(** Analysis context *)
type ctx = {
  mode : exec_mode;
  varying_vars : StringSet.t;
      (** Variables known to carry thread-varying values at this point *)
  sync_helpers : (string * sync_kind) list;
      (** Helper functions in scope that contain a synchronisation point,
          transitively (specs/convergence-semantics.md, rule H-2): a call to one
          in diverged flow is an error at the call site. *)
  variance : variance;
  call_stack : string list;
      (** Keys of the helper calls whose body is being re-checked (strict
          analysis) *)
}

(** Initial context - start converged *)
let init_ctx =
  {
    mode = Converged;
    varying_vars = StringSet.empty;
    sync_helpers = [];
    variance = legacy_variance;
    call_stack = [];
  }

(** Enter diverged mode, preserving known-varying variable set *)
let diverge ctx = {ctx with mode = Diverged}

(** Check if an intrinsic ref is thread-varying using core primitives *)
let is_thread_varying_intrinsic (ref : intrinsic_ref) : bool =
  match ref with
  | IntrinsicRef (_, base_name) ->
      Sarek_core_primitives.is_thread_varying base_name
  | CorePrimitiveRef name -> Sarek_core_primitives.is_thread_varying name

(** Check if an intrinsic ref is a barrier/convergence point *)
let is_barrier_ref (ref : intrinsic_ref) : bool =
  match ref with
  | IntrinsicRef (_, base_name) ->
      Sarek_core_primitives.is_convergence_point base_name
  | CorePrimitiveRef name -> Sarek_core_primitives.is_convergence_point name

(** True if texpr e contains a TEReturn reachable on some execution path *)
let rec has_reachable_return (e : texpr) : bool =
  match e.te with
  | TEReturn _ -> true
  | TEIf (_, t, else_opt) -> (
      has_reachable_return t
      || match else_opt with Some e -> has_reachable_return e | None -> false)
  | TESeq es -> List.exists has_reachable_return es
  | TELet (_, _, v, b) | TELetMut (_, _, v, b) ->
      has_reachable_return v || has_reachable_return b
  | TEWhile (_, b) -> has_reachable_return b
  | TEFor (_, _, _, _, _, b) -> has_reachable_return b
  | TEMatch (_, cases) ->
      List.exists (fun (_, e) -> has_reachable_return e) cases
  | TESuperstep (_, _, body, cont) ->
      has_reachable_return body || has_reachable_return cont
  | TEOpen (_, body) -> has_reachable_return body
  | TELetRec (_, _, _, fn_body, cont) ->
      has_reachable_return fn_body || has_reachable_return cont
  | _ -> false

(** The direct sub-expressions of [te], in evaluation order. *)
let sub_exprs (te : texpr) : texpr list =
  match te.te with
  | TEUnit | TEBool _ | TEInt _ | TEInt32 _ | TEInt64 _ | TEFloat _ | TEDouble _
  | TEVar _ | TEGlobalRef _ | TENative _ | TEIntrinsicConst _ ->
      []
  | TEVecGet (a, b) | TEArrGet (a, b) | TEBinop (_, a, b) | TEWhile (a, b) ->
      [a; b]
  | TEVecSet (a, b, c) | TEArrSet (a, b, c) -> [a; b; c]
  | TEFieldGet (e, _, _)
  | TEUnop (_, e)
  | TEAssign (_, _, e)
  | TEReturn e
  | TEPragma (_, e)
  | TEOpen (_, e)
  | TECreateArray (e, _, _) ->
      [e]
  | TEFieldSet (e, _, _, x) -> [e; x]
  | TEApp (f, args) -> f :: args
  | TELet (_, _, v, b) | TELetMut (_, _, v, b) -> [v; b]
  | TELetRec (_, _, _, fn_body, cont) -> [fn_body; cont]
  | TEIf (c, t, e) -> c :: t :: Option.to_list e
  | TEFor (_, _, lo, hi, _, b) -> [lo; hi; b]
  | TESeq es | TETuple es -> es
  | TEMatch (s, cases) -> s :: List.map snd cases
  | TERecord (_, fields) -> List.map snd fields
  | TEConstr (_, _, arg) -> Option.to_list arg
  | TELetShared (_, _, _, size, body) -> Option.to_list size @ [body]
  | TESuperstep (_, _, body, cont) -> [body; cont]
  | TEIntrinsicFun (_, _, args) -> args

(** Every variable (source) name occurring in [e]. *)
let rec vars_of acc (e : texpr) : StringSet.t =
  let acc = match e.te with TEVar (n, _) -> StringSet.add n acc | _ -> acc in
  List.fold_left vars_of acc (sub_exprs e)

(** {2 Definition identities}

    A registration equal to an earlier one (same body node, parameters, captured
    environment and scope) is the same definition and gets the same identity, so
    re-walking a body does not defeat the memos below. *)

let names_in (d : helper_def) =
  match Hashtbl.find_opt body_names d.hd_self with
  | Some names -> names
  | None ->
      let rec go acc (e : texpr) =
        let acc =
          match e.te with
          | TEVar (n, _) | TEGlobalRef (n, _) -> StringSet.add n acc
          | _ -> acc
        in
        List.fold_left go acc (sub_exprs e)
      in
      let names = go StringSet.empty d.hd_body in
      Hashtbl.replace body_names d.hd_self names ;
      names

(** How many definitions of the site [site] (a defined name) the helper [d]
    nests through the helpers its body can name, [d] included. *)
let rec site_counts (d : helper_def) : int StringMap.t =
  match Hashtbl.find_opt site_counts_memo d.hd_uid with
  | Some m -> m
  | None ->
      let names = names_in d in
      let inner =
        List.fold_left
          (fun acc (n, e) ->
            if StringSet.mem n names && e.hd_uid <> d.hd_uid then
              StringMap.union (fun _ a b -> Some (max a b)) acc (site_counts e)
            else acc)
          StringMap.empty
          d.hd_defs
      in
      let m =
        StringMap.update
          d.hd_self
          (fun c -> Some (1 + Option.value ~default:0 c))
          inner
      in
      Hashtbl.replace site_counts_memo d.hd_uid m ;
      m

let site_depth site d =
  Option.value ~default:0 (StringMap.find_opt site (site_counts d))

(** A definition site may nest itself at most this many times through the
    helpers it names; a deeper binding is widened to an opaque function. *)
let max_site_nesting = 2

let intern_def (d : helper_def) : helper_def =
  (* The defined name is unique per definition node, so it determines the body
     and parameters (they are compared anyway). Of the definition's
     environment, only what the body can name matters, and the key does not
     depend on the order of the scope. A helper that passes a closure over its
     own parameter to itself ([h k x = let g y = k y in h g x]) builds [g] over
     [g] over ... at every unfolding: past [max_site_nesting] nested
     definitions of the same site, the binding is widened to an opaque function
     (thread-dependent result, may synchronise, may write), so the number of
     identities is finite. *)
  let names = names_in d in
  let d =
    let deep, kept =
      List.partition
        (fun (n, e) ->
          StringSet.mem n names && site_depth d.hd_self e >= max_site_nesting)
        d.hd_defs
    in
    if deep = [] then d
    else
      {
        d with
        hd_defs = kept;
        hd_opaque =
          List.fold_left (fun s (n, _) -> StringSet.add n s) d.hd_opaque deep;
      }
  in
  let visible =
    (* the first binding of each name the body can see, in name order *)
    List.fold_left
      (fun acc (n, e) ->
        if StringSet.mem n names && not (List.mem_assoc n acc) then
          (n, e) :: acc
        else acc)
      []
      d.hd_defs
    |> List.sort (fun (a, _) (b, _) -> compare a b)
  in
  let key =
    String.concat
      "|"
      [
        d.hd_self;
        String.concat
          ","
          (StringSet.elements (StringSet.inter names d.hd_captured));
        String.concat
          ","
          (StringSet.elements (StringSet.inter names d.hd_opaque));
        String.concat
          ","
          (List.map (fun (n, e) -> n ^ ":" ^ string_of_int e.hd_uid) visible);
      ]
  in
  let known = Option.value ~default:[] (Hashtbl.find_opt def_table key) in
  match
    List.find_opt
      (fun e -> e.hd_body == d.hd_body && e.hd_params = d.hd_params)
      known
  with
  | Some e -> e
  | None ->
      incr last_uid ;
      let d = {d with hd_uid = !last_uid} in
      Hashtbl.replace def_table key (d :: known) ;
      d

(** The variables whose membership in the environment {!assigned_varying_scan}
    can test for the mutable [name] over [body]. The scan asks whether an
    expression varies in exactly these places: the value assigned to [name] (and
    to a mutable bound inside [body], through the recursive analysis of that
    one), the conditions of [if] and [while], the bounds of [for], the scrutinee
    of [match], the value of [let] and [let mut] (also read by
    [has_varying_return_with] on every statement of a sequence). The values
    assigned to a mutable bound outside [body], and every other operand (for
    instance what is stored into an array), are never asked about, so a name
    that occurs only there does not matter. *)
let relevant_reads name (body : texpr) : StringSet.t =
  let rec bound acc (e : texpr) =
    let acc =
      match e.te with TELetMut (n, _, _, _) -> StringSet.add n acc | _ -> acc
    in
    List.fold_left bound acc (sub_exprs e)
  in
  let inner = bound StringSet.empty body in
  let rec go acc (e : texpr) =
    let acc =
      match e.te with
      | TEAssign (n, _, v) when n = name || StringSet.mem n inner ->
          vars_of acc v
      | TEIf (c, _, _) | TEWhile (c, _) | TEMatch (c, _) -> vars_of acc c
      | TEFor (_, _, lo, hi, _, _) -> vars_of (vars_of acc lo) hi
      | TELet (_, _, v, _) | TELetMut (_, _, v, _) -> vars_of acc v
      | _ -> acc
    in
    List.fold_left go acc (sub_exprs e)
  in
  go StringSet.empty body

let helper_name (f : texpr) : string option =
  match f.te with
  | TEVar (name, _) | TEGlobalRef (name, _) -> Some name
  | _ -> None

let is_fun_type ty =
  match Sarek_types.repr ty with Sarek_types.TFun _ -> true | _ -> false

(** A free (never bound) name that is itself a synchronisation intrinsic. *)
let is_sync_name n =
  Sarek_core_primitives.is_convergence_point n
  || Sarek_core_primitives.is_warp_convergence_point n

(** The helpers in scope inside the body of [def]: those of its definition site
    plus itself. *)
let body_defs (def : helper_def) =
  (def.hd_self, def) :: List.remove_assoc def.hd_self def.hd_defs

(** The environment a helper body is evaluated in at a call: what it captured,
    minus its own parameters, plus the parameters whose argument is varying. *)
let helper_call_env (def : helper_def) (varying_args : bool list) : StringSet.t
    =
  let base =
    List.fold_left
      (fun s p -> StringSet.remove p s)
      def.hd_captured
      def.hd_params
  in
  let rec bind env params flags =
    match (params, flags) with
    | p :: ps, true :: fs -> bind (StringSet.add p env) ps fs
    | _ :: ps, false :: fs -> bind env ps fs
    | _ -> env
  in
  bind base def.hd_params varying_args

(** [defs] without [name], physically [l] itself when [name] is absent (so
    [same_defs]'s [==] short-circuits an unchanged scope). *)
let remove_def name (l : (string * helper_def) list) :
    (string * helper_def) list =
  if List.mem_assoc name l then List.remove_assoc name l else l

(** What the function-valued name or argument [a] denotes (strict analysis). A
    name that resolves to no helper is [Unbound], as before: a parameter of a
    helper checked at its definition (every call to that helper is analysed
    again with the parameter bound to its argument), an alias of one, a scalar,
    or a free name. A computed function value (a function-typed argument that is
    not a name) and a free synchronisation intrinsic passed as a value are
    [Opaque]. *)
let arg_binding vi (a : texpr) : binding =
  match helper_name a with
  | Some n -> (
      match List.assoc_opt n vi.defs with
      | Some d -> Bound d
      | None ->
          if
            StringSet.mem n vi.opaque
            || ((not (Ids.is_bound n)) && is_sync_name n)
          then Opaque
          else Unbound)
  | None -> if is_fun_type a.ty then Opaque else Unbound

(** What a call target denotes (strict analysis). *)
type target =
  | Helper of helper_def
  | Unknown  (** resolves to no single helper: the conservative case *)
  | Unresolved
      (** a free name (external function, constructor), or a parameter of a
          helper checked at its definition or an alias of one: as before, no
          effect (every call of that helper is checked with it bound) *)

let resolve vi (f : texpr) : target =
  if not vi.strict then Unresolved
  else
    match helper_name f with
    | Some n -> (
        match List.assoc_opt n vi.defs with
        | Some d -> Helper d
        | None ->
            if
              StringSet.mem n vi.opaque
              || ((not (Ids.is_bound n)) && is_sync_name n)
            then Unknown
            else Unresolved)
    | None -> Unknown

(** The helper scope a call to [def] is unfolded against: the definition's own
    scope, with every parameter bound to what its ARGUMENT denotes. With unique
    names a parameter never shadows another helper; it resolves only through
    this binding. *)
let call_scope (def : helper_def) (bindings : binding list) :
    (string * helper_def) list * StringSet.t =
  let base_defs =
    List.fold_left (fun ds p -> remove_def p ds) (body_defs def) def.hd_params
  in
  let base_opaque =
    List.fold_left (fun s p -> StringSet.remove p s) def.hd_opaque def.hd_params
  in
  let rec bind (ds, op) params bindings =
    match (params, bindings) with
    | p :: ps, Bound d :: bs -> bind ((p, d) :: ds, op) ps bs
    | p :: ps, Opaque :: bs -> bind (ds, StringSet.add p op) ps bs
    | _ :: ps, Unbound :: bs -> bind (ds, op) ps bs
    | _ -> (ds, op)
  in
  bind (base_defs, base_opaque) def.hd_params bindings

(** Register a nested helper. *)
let add_def vi env name (params : tparam list) body =
  let def =
    intern_def
      {
        hd_uid = 0;
        hd_self = name;
        hd_params = List.map (fun p -> p.tparam_name) params;
        hd_body = body;
        hd_defs = remove_def name vi.defs;
        hd_opaque = vi.opaque;
        hd_captured = env;
      }
  in
  {vi with defs = (name, def) :: remove_def name vi.defs}

(** Does the name [n] occur in [e]? *)
let rec mentions n (e : texpr) =
  match e.te with
  | TEVar (m, _) -> m = n
  | _ -> List.exists (mentions n) (sub_exprs e)

(** The helper a selection denotes when every leaf names the same helper
    ([if c then g else g]): then it is no selection at all. *)
let single_candidate vi (value : texpr) : helper_def option =
  let rec leaves (e : texpr) =
    match e.te with
    | TEVar _ -> Some [e]
    | TEIf (_, t, Some el) -> (
        match (leaves t, leaves el) with
        | Some a, Some b -> Some (a @ b)
        | _ -> None)
    | TEMatch (_, cases) ->
        List.fold_left
          (fun acc (_, b) ->
            match (acc, leaves b) with
            | Some a, Some l -> Some (a @ l)
            | _ -> None)
          (Some [])
          cases
    | TELet (_, _, _, b) -> leaves b
    | TESeq es when es <> [] -> leaves (List.nth es (List.length es - 1))
    | _ -> None
  in
  match leaves value with
  | Some (first :: rest) -> (
      match arg_binding vi first with
      | Bound d
        when List.for_all
               (fun l ->
                 match arg_binding vi l with
                 | Bound d' -> d'.hd_uid = d.hd_uid
                 | _ -> false)
               rest ->
          Some d
      | _ -> None)
  | _ -> None

(** The body of the helper that a selected function value denotes:
    [let f = if c then a else b] is [let rec f p = if c' then a p else b p],
    where [c'] is a uniform placeholder, or [thread_idx_x] when the value is
    thread-varying (the callee then differs per thread). [None] when a leaf is
    not a name. Built once per [let] name and variance, so its definition is
    interned. *)
let choice_body name ~varies (value : texpr) : (tparam list * texpr) option =
  match Sarek_types.repr value.ty with
  | Sarek_types.TFun (arg_tys, ret_ty) ->
      let params =
        List.mapi
          (fun i ty ->
            {
              tparam_name = Printf.sprintf "%s#a%d" name i;
              tparam_type = ty;
              tparam_index = i;
              tparam_is_vec = false;
              tparam_id = 0;
            })
          arg_tys
      in
      let args =
        List.map
          (fun p ->
            {
              te = TEVar (p.tparam_name, 0);
              ty = p.tparam_type;
              te_loc = value.te_loc;
            })
          params
      in
      let cond =
        {
          te = TEVar ((if varies then "thread_idx_x" else "block_idx_x"), 0);
          ty = Sarek_types.(TPrim TBool);
          te_loc = value.te_loc;
        }
      in
      let rec build (e : texpr) : texpr option =
        let mk te = Some {te; ty = ret_ty; te_loc = e.te_loc} in
        match e.te with
        | TEVar _ when is_fun_type e.ty -> mk (TEApp (e, args))
        | TEIf (_, t, Some el) -> (
            match (build t, build el) with
            | Some t, Some el -> mk (TEIf (cond, t, Some el))
            | _ -> None)
        | TELet (n, id, v, b) ->
            Option.bind (build b) (fun b -> mk (TELet (n, id, v, b)))
        | TESeq es when es <> [] -> (
            let rev = List.rev es in
            match build (List.hd rev) with
            | Some last -> mk (TESeq (List.rev (last :: List.tl rev)))
            | None -> None)
        | TEMatch (_, cases) ->
            let built = List.map (fun (p, b) -> (p, build b)) cases in
            if List.exists (fun (_, b) -> b = None) built then None
            else
              mk
                (TEMatch (cond, List.map (fun (p, b) -> (p, Option.get b)) built))
        | _ -> None
      in
      let key = (name, varies) in
      let body =
        match Hashtbl.find_opt choice_bodies key with
        | Some b -> b
        | None ->
            let b = build value in
            Hashtbl.replace choice_bodies key b ;
            b
      in
      Option.map (fun b -> (params, b)) body
  | _ -> None

(** [let g = e] (strict analysis): [g] denotes what [e] denotes — another name
    for a helper, a selection among function names (see {!choice_body}), or an
    opaque function value. [varies]: is [e] thread-varying; [env]: the varying
    variables at the [let]. *)
let alias_def vi env ~varies name (value : texpr) =
  if not vi.strict then vi
  else
    match arg_binding vi value with
    | Bound def -> {vi with defs = (name, def) :: remove_def name vi.defs}
    | Opaque -> (
        match single_candidate vi value with
        | Some def -> {vi with defs = (name, def) :: remove_def name vi.defs}
        | None -> (
            match
              if Option.is_none (helper_name value) then
                choice_body name ~varies value
              else None
            with
            | Some (params, body) -> add_def vi env name params body
            | None -> {vi with opaque = StringSet.add name vi.opaque}))
    | Unbound -> vi

(** Can an unknown callee (one of the kernel's helpers) return or write a
    thread-dependent value, its arguments being uniform? Only if a helper reads
    the thread or a variable that is thread-varying here. *)
let unknown_reads_varying env =
  let f = !facts in
  f.reads_thread || f.all_names || not (StringSet.disjoint f.reads env)

(** Can an unknown callee assign the mutable [name]? *)
let unknown_assigns name =
  let f = !facts in
  f.all_names || StringSet.mem name f.assigns

(** Check if an expression's value varies per-thread.

    Thread-varying (different per thread):
    - thread_idx_x, thread_idx_y, thread_idx_z
    - global_thread_id
    - Expressions derived from above
    - Array accesses with thread-varying index

    Uniform (same for all threads in workgroup):
    - Constants and literals
    - block_idx_x/y/z (same for whole block)
    - block_dim_x/y/z, grid_dim_x/y/z
    - Expressions derived only from uniform values

    With [vi.strict] the value of control flow, helper results and mutables
    assigned in divergence are followed too (see {!variance}). *)
let rec varying (vi : variance) (env : StringSet.t) (te : texpr) : bool =
  let v = varying vi env in
  match te.te with
  (* Literals are uniform *)
  | TEUnit | TEBool _ | TEInt _ | TEInt32 _ | TEInt64 _ | TEFloat _ | TEDouble _
    ->
      false
  (* Variable: check static intrinsics table AND locally-inferred varying set *)
  | TEVar (name, _) ->
      Sarek_core_primitives.is_thread_varying name || StringSet.mem name env
  (* Intrinsic constants - check if thread-varying *)
  | TEIntrinsicConst ref -> is_thread_varying_intrinsic ref
  (* Binary ops: varying if either operand varies *)
  | TEBinop (_, e1, e2) -> v e1 || v e2
  (* Unary ops: varying if operand varies *)
  | TEUnop (_, e) -> v e
  (* Array/vector access: varying if index varies *)
  | TEVecGet (_, idx) | TEArrGet (_, idx) -> v idx
  (* Field access: varying if record varies *)
  | TEFieldGet (e, _, _) -> v e
  (* Application: varying if any argument varies; strictly, also if the helper's
     own result reads the thread *)
  | TEApp (f, args) ->
      List.exists v args || (vi.strict && helper_result_varying vi env f args)
  (* Intrinsic function: varying if any argument varies *)
  | TEIntrinsicFun (ref, _, args) ->
      (vi.strict && is_thread_varying_intrinsic ref) || List.exists v args
  (* Tuple: varying if any element varies *)
  | TETuple es -> List.exists v es
  (* Let binding: propagate variance of bound value into the body *)
  | TELet (name, _, value, body) ->
      let vv = v value in
      let env' = if vv then StringSet.add name env else env in
      (* Strict: the value of a [let] is that of its body, the bound value
         reaches it only through the name. *)
      ((not vi.strict) && vv)
      || varying (alias_def vi env ~varies:vv name value) env' body
  | TELetMut (name, _, value, body) ->
      let vv = v value in
      let env' =
        if vv || (vi.strict && assigned_varying vi env name body) then
          StringSet.add name env
        else env
      in
      ((not vi.strict) && vv) || varying vi env' body
  | TESeq es -> List.exists v es
  (* BSP constructs: check body/continuation *)
  | TELetShared (_, _, _, size_opt, body) ->
      (match size_opt with Some size -> v size | None -> false) || v body
  | TESuperstep (_, _, step_body, cont) -> v step_body || v cont
  | TEOpen (_, body) -> v body
  (* The value of control flow, only under the strict analysis *)
  | TEIf (cond, t, e) ->
      vi.strict
      && (v cond || v t || match e with Some e -> v e | None -> false)
  | TEMatch (scrut, cases) ->
      vi.strict && (v scrut || List.exists (fun (_, e) -> v e) cases)
  | TERecord (_, fields) -> vi.strict && List.exists (fun (_, e) -> v e) fields
  | TEConstr (_, _, arg) -> (
      vi.strict && match arg with Some e -> v e | None -> false)
  | TEPragma (_, e) -> vi.strict && v e
  | TELetRec (name, _, params, fn_body, cont) ->
      vi.strict
      &&
      let vi' = add_def vi env name params fn_body in
      varying vi' env cont
  (* Default: assume uniform (minimize false positives) *)
  | TEFor _ | TEWhile _ | TEReturn _ | TECreateArray _ | TEGlobalRef _
  | TENative _ | TEVecSet _ | TEArrSet _ | TEFieldSet _ | TEAssign _ ->
      false

(** Strict analysis: does a call return a thread-dependent value, given which
    arguments vary? A known helper's body is unfolded once per key (see
    {!unfold}), with each parameter bound to what its argument denotes; an
    unknown function value is thread-dependent. *)
and helper_result_varying vi env (f : texpr) (args : texpr list) : bool =
  match resolve vi f with
  | Unresolved -> false
  | Unknown -> unknown_reads_varying env
  | Helper def ->
      let flags = List.map (varying vi env) args in
      let bindings = List.map (arg_binding vi) args in
      v_query
        ("r" ^ call_key def flags bindings)
        (fun () ->
          let defs, opaque = call_scope def bindings in
          varying {vi with defs; opaque} (helper_call_env def flags) def.hd_body)

(** Strict analysis: is the mutable [name] assigned, anywhere in [body], a
    thread-varying value or under thread-varying control flow? Then its value
    after the assignment differs per thread. *)
and assigned_varying vi env name (body : texpr) : bool =
  (* The answer depends on [env] only through the names the scan can test, so
     restrict it to them before it keys the memo. Without that, the [env] of an
     inner mutable differs by which enclosing mutables are being analysed, and
     each mutable was analysed once per subset of them (#558). *)
  let env = StringSet.inter env (relevant_reads name body) in
  match find_assigned vi env name body with
  | Some e ->
      StringSet.iter v_note_read e.ae_reads ;
      e.ae_result
  | None ->
      let entry_epoch = if !v_solving then !epoch else -1 in
      let saved = !v_reads in
      v_reads := StringSet.empty ;
      let result =
        if !fuel <= 0 then begin
          budget_exhausted := true ;
          true
        end
        else begin
          decr fuel ;
          assigned_varying_scan vi env name body
        end
      in
      let reads = !v_reads in
      v_reads := StringSet.union reads saved ;
      Hashtbl.replace
        assigned_memo
        (memo_key name env)
        ({
           ae_body = body;
           ae_env = env;
           ae_vi = vi;
           ae_result = result;
           ae_epoch = entry_epoch;
           ae_reads = reads;
         }
        :: Option.value
             ~default:[]
             (Hashtbl.find_opt assigned_memo (memo_key name env))) ;
      result

and assigned_varying_scan vi env name (body : texpr) : bool =
  (* [vi] is a parameter of [scan], not only a closure over the outer one: a
      helper registered on a TELetRec inside the body (issue #565) must be
      visible to the recursive walk of the continuation. *)
  let rec scan mode vi env (e : texpr) : bool =
    match e.te with
    | TEAssign (n, _, value) ->
        (n = name && (mode = Diverged || varying vi env value))
        || scan mode vi env value
    | TEIf (cond, t, el) -> (
        let inner = if varying vi env cond then Diverged else mode in
        scan mode vi env cond || scan inner vi env t
        || match el with Some e -> scan inner vi env e | None -> false)
    | TEWhile (cond, b) ->
        let inner = if varying vi env cond then Diverged else mode in
        scan mode vi env cond || scan inner vi env b
    | TEFor (_, _, lo, hi, _, b) ->
        let inner =
          if varying vi env lo || varying vi env hi then Diverged else mode
        in
        scan mode vi env lo || scan mode vi env hi || scan inner vi env b
    | TEMatch (s, cases) ->
        let inner = if varying vi env s then Diverged else mode in
        scan mode vi env s
        || List.exists (fun (_, e) -> scan inner vi env e) cases
    | TESeq es ->
        let rec go mode = function
          | [] -> false
          | e :: rest ->
              scan mode vi env e
              || go
                   (if has_varying_return_with vi env e then Diverged else mode)
                   rest
        in
        go mode es
    | TELet (n, _, value, b) ->
        let varies = varying vi env value in
        scan mode vi env value
        || scan
             mode
             (* [let g = h]: g is another name for h; the continuation's
                 assignments resolve through it. Without the alias, m := g 0
                 would be read as uniform. *)
             (alias_def vi env ~varies n value)
             (if varies then StringSet.add n env else env)
             b
    | TELetRec (n, _, params, fn_body, cont) ->
        (* Register the helper so calls to it in [cont] resolve; see #565. Its
            body runs only where it is called: the [TEApp] arm unfolds it at
            each call, with the call's control and bindings, so an assignment
            to a CAPTURED mutable is seen there. An uncalled helper has no
            effect (a helper value can only be called, never stored). *)
        let vi' = add_def vi env n params fn_body in
        scan mode vi' env cont
    | TELetMut (n, _, value, b) ->
        scan mode vi env value
        || n <> name
           && scan
                mode
                vi
                (if varying vi env value || assigned_varying vi env n b then
                   StringSet.add n env
                 else env)
                b
    | TEApp (f, args) ->
        (* A helper call may write the mutable through a parameter
            ([let k g = m := g 0 in k f]): unfold the body once per key with
            the parameters bound to what the arguments denote, as
            [helper_result_varying] does. An unknown function value may write
            it. *)
        let unfold_call mode def flags bindings =
          let mode_tag = if mode = Diverged then "d" else "c" in
          v_query
            (String.concat
               "|"
               ["a"; name; mode_tag; call_key def flags bindings])
            (fun () ->
              let defs, opaque = call_scope def bindings in
              scan
                mode
                {vi with defs; opaque}
                (helper_call_env def flags)
                def.hd_body)
        in
        let via_helper =
          match resolve vi f with
          | Unresolved -> (
              (* A helper passed to an external function may be called by it,
                 with any arguments, under any control. *)
              match helper_name f with
              | Some n when not (Ids.is_bound n) ->
                  List.exists
                    (fun a ->
                      match arg_binding vi a with
                      | Bound def ->
                          unfold_call
                            Diverged
                            def
                            (List.map (fun _ -> true) def.hd_params)
                            []
                      | Opaque -> unknown_assigns name
                      | Unbound -> false)
                    args
              | _ -> false)
          | Unknown ->
              unknown_assigns name
              && (mode = Diverged
                 || List.exists (varying vi env) args
                 || unknown_reads_varying env)
          | Helper def ->
              unfold_call
                mode
                def
                (List.map (varying vi env) args)
                (List.map (arg_binding vi) args)
        in
        via_helper || List.exists (scan mode vi env) (sub_exprs e)
    | _ -> List.exists (scan mode vi env) (sub_exprs e)
  in
  scan Converged vi env body

(** True if [e] contains a return reachable under a thread-varying condition
    (some threads exit early). *)
and has_varying_return_with vi (env : StringSet.t) (e : texpr) : bool =
  match e.te with
  | TEIf (cond, t, else_opt) -> (
      if varying vi env cond then
        has_reachable_return t
        ||
        match else_opt with
        | Some e -> has_reachable_return e
        | None -> false
      else
        has_varying_return_with vi env t
        ||
        match else_opt with
        | Some e -> has_varying_return_with vi env e
        | None -> false)
  | TESeq es -> List.exists (has_varying_return_with vi env) es
  | TELet (name, _, v, b) | TELetMut (name, _, v, b) ->
      let varies = varying vi env v in
      let env' = if varies then StringSet.add name env else env in
      let vi' =
        match e.te with TELet _ -> alias_def vi env ~varies name v | _ -> vi
      in
      has_varying_return_with vi env v || has_varying_return_with vi' env' b
  | TEMatch (scrut, cases) ->
      if varying vi env scrut then
        List.exists (fun (_, e) -> has_reachable_return e) cases
      else List.exists (fun (_, e) -> has_varying_return_with vi env e) cases
  | TEWhile (cond, b) ->
      has_varying_return_with vi env cond || has_varying_return_with vi env b
  | TEFor (_, _, lo, hi, _, b) ->
      has_varying_return_with vi env lo
      || has_varying_return_with vi env hi
      || has_varying_return_with vi env b
  | _ -> false

let is_thread_varying_env = varying legacy_variance

(** True if e contains a TEReturn that is reachable under a thread-varying
    condition. Such a return causes SOME threads (those that take the varying
    branch) to exit early, while other threads continue, creating an implicit
    divergence point at every subsequent barrier in the enclosing sequence. *)
let has_varying_return = has_varying_return_with legacy_variance

(** Backward-compatible wrapper using an empty environment *)
let is_thread_varying = is_thread_varying_env StringSet.empty

(** Check if an intrinsic reference is a barrier *)
let is_barrier_intrinsic (ref : intrinsic_ref) : bool = is_barrier_ref ref

(** Check if an intrinsic ref requires warp convergence *)
let is_warp_convergence_ref (ref : intrinsic_ref) : bool =
  match ref with
  | IntrinsicRef (_, base_name) ->
      Sarek_core_primitives.is_warp_convergence_point base_name
  | CorePrimitiveRef name ->
      Sarek_core_primitives.is_warp_convergence_point name

(** The first synchronisation point [te] contains: a barrier, a superstep, a
    warp collective, or a call to a helper of [helpers] (which contains one). *)
let rec first_sync ~(helpers : (string * sync_kind) list) (te : texpr) :
    sync_kind option =
  match te.te with
  | TESuperstep _ -> Some Barrier_sync
  | TEIntrinsicFun (_, Some Sarek_core_primitives.ConvergencePoint, _) ->
      Some Barrier_sync
  | TEIntrinsicFun (ref, Some Sarek_core_primitives.WarpConvergence, _) ->
      Some (Warp_sync (Sarek_env.intrinsic_ref_display_name ref))
  | TEApp ({te = TEVar (name, _) | TEGlobalRef (name, _); _}, _)
    when List.mem_assoc name helpers ->
      List.assoc_opt name helpers
  | _ -> List.find_map (first_sync ~helpers) (sub_exprs te)

(** Strict analysis: the first synchronisation point a call to [def] reaches,
    with each parameter bound to what its argument denotes (rule H-2 through
    helper-valued arguments, #636). Unfolded once per key (see {!unfold}); a
    call to an unknown function value reaches a barrier; fuel exhaustion answers
    "a barrier". Like {!first_sync}, a nested helper's body counts whether or
    not it is called. *)
let rec call_reaches_sync ?(stack = []) ~helpers vi (def : helper_def) bindings
    : sync_kind option =
  unfold
    reach_memo
    ~stack
    ~key:("s" ^ call_key def [] bindings)
    ~on_hit:None
    ~on_fuel:(Some Barrier_sync)
    (fun stack ->
      let defs, opaque = call_scope def bindings in
      body_sync ~stack ~helpers {vi with defs; opaque} def.hd_body)

and body_sync ~stack ~helpers vi (te : texpr) : sync_kind option =
  let walk = body_sync ~stack ~helpers in
  let first = List.find_map (walk vi) in
  match te.te with
  | TESuperstep _ -> Some Barrier_sync
  | TEIntrinsicFun (_, Some Sarek_core_primitives.ConvergencePoint, _) ->
      Some Barrier_sync
  | TEIntrinsicFun (ref, Some Sarek_core_primitives.WarpConvergence, _) ->
      Some (Warp_sync (Sarek_env.intrinsic_ref_display_name ref))
  | TEApp (f, args) -> (
      let at_call =
        match resolve vi f with
        | Helper d ->
            call_reaches_sync
              ~stack
              ~helpers
              vi
              d
              (List.map (arg_binding vi) args)
        | Unknown -> if !facts.may_sync then Some Barrier_sync else None
        | Unresolved ->
            Option.bind (helper_name f) (fun n -> List.assoc_opt n helpers)
      in
      match at_call with Some _ -> at_call | None -> first (f :: args))
  | TELetRec (n, _, params, fn_body, cont) ->
      let vi' = add_def vi StringSet.empty n params fn_body in
      first_some (walk vi' fn_body) (fun () -> walk vi' cont)
  | TELet (n, _, value, b) ->
      first_some (walk vi value) (fun () ->
          walk (alias_def vi StringSet.empty ~varies:false n value) b)
  | _ -> first (sub_exprs te)

and first_some a b = match a with Some _ -> a | None -> b ()

(** The error a call reaching [kind] gives in diverged flow. *)
let sync_error (kind : sync_kind) loc : Sarek_error.error =
  match kind with
  | Barrier_sync -> Sarek_error.Barrier_in_diverged_flow loc
  | Warp_sync name -> Sarek_error.Warp_collective_in_diverged_flow (name, loc)

let is_sync_error : Sarek_error.error -> bool = function
  | Sarek_error.Warp_collective_in_diverged_flow _
  | Sarek_error.Barrier_in_diverged_flow _ ->
      true
  | _ -> false

(** Collect errors from convergence analysis (on a renamed tree, see
    {!check_expr}). *)
let rec check ctx (te : texpr) : Sarek_error.error list =
  match te.te with
  (* Intrinsic function calls - check convergence requirement from AST *)
  | TEIntrinsicFun (ref, convergence, args) ->
      let arg_errors = List.concat_map (check ctx) args in
      if ctx.mode = Diverged then
        match convergence with
        | Some Sarek_core_primitives.ConvergencePoint ->
            Sarek_error.Barrier_in_diverged_flow te.te_loc :: arg_errors
        | Some Sarek_core_primitives.WarpConvergence ->
            let name = Sarek_env.intrinsic_ref_display_name ref in
            Sarek_error.Warp_collective_in_diverged_flow (name, te.te_loc)
            :: arg_errors
        | Some Sarek_core_primitives.NoEffect | None -> arg_errors
      else arg_errors
  (* If expression - diverge if condition is thread-varying *)
  | TEIf (cond, then_e, else_opt) ->
      let cond_errors = check ctx cond in
      let inner_ctx =
        if varying ctx.variance ctx.varying_vars cond then diverge ctx else ctx
      in
      let then_errors = check inner_ctx then_e in
      let else_errors =
        match else_opt with None -> [] | Some else_e -> check inner_ctx else_e
      in
      cond_errors @ then_errors @ else_errors
  (* While loop - diverge if condition is thread-varying *)
  | TEWhile (cond, body) ->
      let cond_varying = varying ctx.variance ctx.varying_vars cond in
      (* A thread-varying condition is re-evaluated at every iteration by the
         threads still looping only, so a synchronisation point inside it runs in
         diverged flow (strict analysis only). *)
      let cond_ctx =
        if ctx.variance.strict && cond_varying then diverge ctx else ctx
      in
      let cond_errors = check cond_ctx cond in
      let inner_ctx = if cond_varying then diverge ctx else ctx in
      let body_errors = check inner_ctx body in
      cond_errors @ body_errors
  (* For loop - check if bounds are thread-varying *)
  | TEFor (_, _, lo, hi, _, body) ->
      let lo_errors = check ctx lo in
      let hi_errors = check ctx hi in
      let inner_ctx =
        if
          varying ctx.variance ctx.varying_vars lo
          || varying ctx.variance ctx.varying_vars hi
        then diverge ctx
        else ctx
      in
      let body_errors = check inner_ctx body in
      lo_errors @ hi_errors @ body_errors
  (* Match - diverge if scrutinee is thread-varying *)
  | TEMatch (scrut, cases) ->
      let scrut_errors = check ctx scrut in
      let inner_ctx =
        if varying ctx.variance ctx.varying_vars scrut then diverge ctx else ctx
      in
      let case_errors =
        List.concat_map (fun (_, e) -> check inner_ctx e) cases
      in
      scrut_errors @ case_errors
  (* Recursively check subexpressions - these don't change mode *)
  | TEUnit | TEBool _ | TEInt _ | TEInt32 _ | TEInt64 _ | TEFloat _ | TEDouble _
  | TEVar _ | TEGlobalRef _ | TENative _ | TEIntrinsicConst _ ->
      []
  | TEVecGet (v, i) -> check ctx v @ check ctx i
  | TEVecSet (v, i, x) -> check ctx v @ check ctx i @ check ctx x
  | TEArrGet (a, i) -> check ctx a @ check ctx i
  | TEArrSet (a, i, x) -> check ctx a @ check ctx i @ check ctx x
  | TEFieldGet (e, _, _) -> check ctx e
  | TEFieldSet (e, _, _, x) -> check ctx e @ check ctx x
  | TEBinop ((Sarek_ast.And | Sarek_ast.Or), a, b)
    when ctx.variance.strict && varying ctx.variance ctx.varying_vars a ->
      (* The right operand is evaluated only by some threads (short-circuit). *)
      check ctx a @ check (diverge ctx) b
  | TEBinop (_, a, b) -> check ctx a @ check ctx b
  | TEUnop (_, e) -> check ctx e
  | TEApp (f, args) ->
      (* H-2: a call reached in diverged flow to a helper that contains a
         synchronisation point (transitively) is rejected at the call. *)
      call_errors ctx te f args
      @ check_helper_call ctx te f args
      @ check ctx f
      @ List.concat_map (check ctx) args
  | TEAssign (_, _, e) -> check ctx e
  | TELet (name, _, value, body) ->
      let value_errors =
        check ctx value
        @ if mentions name body then selection_errors ctx value else []
      in
      let varies = varying ctx.variance ctx.varying_vars value in
      let ctx' =
        if varies then
          {ctx with varying_vars = StringSet.add name ctx.varying_vars}
        else ctx
      in
      let ctx' =
        {
          ctx' with
          variance = alias_def ctx.variance ctx.varying_vars ~varies name value;
        }
      in
      (* [let g = helper]: the alias is as synchronising as the helper. *)
      let ctx' =
        match
          Option.bind (helper_name value) (fun h ->
              List.assoc_opt h ctx'.sync_helpers)
        with
        | Some kind ->
            {ctx' with sync_helpers = (name, kind) :: ctx'.sync_helpers}
        | None -> ctx'
      in
      value_errors @ check ctx' body
  | TELetMut (name, _, value, body) ->
      let value_errors = check ctx value in
      let is_varying =
        varying ctx.variance ctx.varying_vars value
        || ctx.variance.strict
           && assigned_varying ctx.variance ctx.varying_vars name body
      in
      let ctx' =
        if is_varying then
          {ctx with varying_vars = StringSet.add name ctx.varying_vars}
        else ctx
      in
      value_errors @ check ctx' body
  | TESeq es ->
      (* F-04 fix: track whether a preceding statement can produce a varying
         early return. If so, some threads have exited; subsequent barriers are
         reached only by threads that fell through, making them divergence
         points. *)
      let rec check_seq ctx = function
        | [] -> []
        | e :: rest ->
            let errors = check ctx e in
            let ctx' =
              if has_varying_return_with ctx.variance ctx.varying_vars e then
                diverge ctx
              else ctx
            in
            errors @ check_seq ctx' rest
      in
      check_seq ctx es
  | TERecord (_, fields) -> List.concat_map (fun (_, e) -> check ctx e) fields
  | TEConstr (_, _, arg) -> (
      match arg with None -> [] | Some e -> check ctx e)
  | TETuple es -> List.concat_map (check ctx) es
  | TEReturn e -> check ctx e
  | TECreateArray (size, _, _) -> check ctx size
  | TEPragma (_, body) -> check ctx body
  (* BSP constructs *)
  | TELetShared (_, _, _, size_opt, body) ->
      let size_errors =
        match size_opt with None -> [] | Some size -> check ctx size
      in
      size_errors @ check ctx body
  | TESuperstep (_, _divergent, step_body, cont) ->
      (* specs/convergence-semantics.md §2. The body runs, then an implicit
         block barrier, then the continuation.
         SS-1: a superstep reached in Diverged mode is an error, with or
         without [@divergent] (SS-4: the attribute is inert; skipping this
         check was unsound, C-7).
         SS-2/SS-3: body and continuation are checked in the outer mode.
         Structured control flow inside the body reconverges at its own end,
         before the implicit barrier, so a varying [if] with no
         synchronisation point in its branches is accepted.
         SS-5: the known-varying variable set is kept. *)
      let entry_errors =
        if ctx.mode = Diverged then
          [Sarek_error.Barrier_in_diverged_flow te.te_loc]
        else []
      in
      entry_errors @ check ctx step_body @ check ctx cont
  | TEOpen (_, body) -> check ctx body
  | TELetRec (name, _, params, fn_body, cont) ->
      let ctx' =
        match first_sync ~helpers:ctx.sync_helpers fn_body with
        | Some kind ->
            {ctx with sync_helpers = (name, kind) :: ctx.sync_helpers}
        | None ->
            (* a later helper of the same name shadows an earlier one *)
            {ctx with sync_helpers = List.remove_assoc name ctx.sync_helpers}
      in
      let variance =
        add_def ctx.variance ctx.varying_vars name params fn_body
      in
      (* The body is checked at its definition with its parameters unbound
         (uniform, no helper): every call is checked again with them bound.
         Strictly, the helper sees itself, so a recursive call resolves. Names
         are unique, so a helper the continuation never names is never called:
         its body runs nowhere and is not checked (main checked it, and could
         refuse a kernel for a barrier that never runs). *)
      let body_errors =
        if ctx.variance.strict && not (mentions name cont) then []
        else check {ctx with variance} fn_body
      in
      body_errors @ check {ctx' with variance} cont

(** H-2 at a call [call] reached in diverged flow. The legacy analysis looks the
    callee up by name. The strict analysis resolves it to its definition and
    follows the parameters to the helpers their arguments denote (#636); a
    callee that resolves to no single helper is refused. *)
and call_errors ctx (call : texpr) (f : texpr) (args : texpr list) :
    Sarek_error.error list =
  if ctx.mode <> Diverged then []
  else
    let by_name =
      match helper_name f with
      | Some name -> (
          match List.assoc_opt name ctx.sync_helpers with
          | Some kind -> [sync_error kind call.te_loc]
          | None -> [])
      | None -> []
    in
    match (by_name, ctx.variance.strict) with
    | _ :: _, _ | [], false -> by_name
    | [], true -> (
        let vi = ctx.variance in
        match resolve vi f with
        | Helper def -> (
            match
              call_reaches_sync
                ~helpers:ctx.sync_helpers
                vi
                def
                (List.map (arg_binding vi) args)
            with
            | Some kind -> [sync_error kind call.te_loc]
            | None -> [])
        | Unknown ->
            if !facts.may_sync then
              [Sarek_error.Barrier_in_diverged_flow call.te_loc]
            else []
        | Unresolved -> [])

(** Strict analysis: [let f = if c then h1 else h2] with a thread-varying value
    selects the callee per thread, so a call of [f] is a divergent call. Refused
    when a helper the value may denote synchronises (or is unknown). *)
and selection_errors ctx (value : texpr) : Sarek_error.error list =
  let vi = ctx.variance in
  if
    not
      (vi.strict && is_fun_type value.ty
      && Option.is_none (helper_name value)
      && varying vi ctx.varying_vars value
      && Option.is_none (single_candidate vi value))
  then []
  else
    let rec candidate_sync (e : texpr) =
      match helper_name e with
      | Some name when is_fun_type e.ty -> (
          match List.assoc_opt name ctx.sync_helpers with
          | Some kind -> Some kind
          | None -> (
              match resolve vi e with
              | Helper d -> call_reaches_sync ~helpers:ctx.sync_helpers vi d []
              | Unknown -> if !facts.may_sync then Some Barrier_sync else None
              | Unresolved -> None))
      | _ -> List.find_map candidate_sync (sub_exprs e)
    in
    match candidate_sync value with
    | Some kind -> [sync_error kind value.te_loc]
    | None -> []

(** Strict analysis: a call to a helper whose body is checked with the
    parameters that the call makes thread-varying, and the function-valued ones
    bound to the helpers their arguments denote (#582). The definition itself is
    checked with uniform, unbound parameters, so a shuffle under [if param > k]
    or a barrier under a condition read through a helper argument is only seen
    here. Only synchronisation errors are reported. A call is re-checked once
    per key (see {!unfold}); there is no depth limit, and fuel exhaustion
    refuses the call. *)
and check_helper_call ctx (call : texpr) (f : texpr) (args : texpr list) :
    Sarek_error.error list =
  if not (ctx.variance.strict && ctx.mode = Converged) then []
  else
    let vi = ctx.variance in
    match resolve vi f with
    | Unresolved -> []
    | (Unknown | Helper _) as target -> (
        let flags = List.map (varying vi ctx.varying_vars) args in
        let bindings = List.map (arg_binding vi) args in
        let helper_arg =
          List.exists
            (function Bound _ | Opaque -> true | Unbound -> false)
            bindings
        in
        if not (List.mem true flags || helper_arg) then []
        else
          match target with
          | Unresolved -> []
          | Unknown ->
              (* an unknown callee is one of the kernel's helpers: it can
                 synchronise under a condition on its arguments only if one
                 of them synchronises *)
              if !facts.may_sync then
                [Sarek_error.Barrier_in_diverged_flow call.te_loc]
              else []
          | Helper def ->
              unfold
                check_memo
                ~stack:ctx.call_stack
                ~key:(call_key def flags bindings)
                ~on_hit:[]
                ~on_fuel:[Sarek_error.Barrier_in_diverged_flow call.te_loc]
                (fun call_stack ->
                  let defs, opaque = call_scope def bindings in
                  let ctx_body =
                    {
                      ctx with
                      varying_vars = helper_call_env def flags;
                      variance = {vi with defs; opaque};
                      call_stack;
                    }
                  in
                  (* Without duplicates: cached results are shared by every
                     caller, a list with repeats would grow with the number
                     of paths to a call. *)
                  List.sort_uniq
                    compare
                    (List.filter is_sync_error (check ctx_body def.hd_body))))

(** Compute {!facts} from the helper bodies of a renamed tree: the module
    functions [items] and every [let rec] in them and in [body]. *)
let set_helper_facts (items : texpr list) (body : texpr) =
  let acc =
    ref
      {
        conservative_facts with
        may_sync = false;
        reads_thread = false;
        all_names = false;
      }
  in
  let rec scan_helper (e : texpr) =
    let a = !acc in
    (match e.te with
    | TEVar (n, _) ->
        acc :=
          {
            a with
            reads = StringSet.add n a.reads;
            reads_thread =
              a.reads_thread || Sarek_core_primitives.is_thread_varying n;
          }
    | TEIntrinsicConst r ->
        if is_thread_varying_intrinsic r then
          acc := {a with reads_thread = true}
    | TEIntrinsicFun (r, conv, _) ->
        acc :=
          {
            a with
            reads_thread = a.reads_thread || is_thread_varying_intrinsic r;
            may_sync =
              (a.may_sync
              ||
              match conv with
              | Some
                  ( Sarek_core_primitives.ConvergencePoint
                  | Sarek_core_primitives.WarpConvergence ) ->
                  true
              | _ -> false);
          }
    | TESuperstep _ -> acc := {a with may_sync = true}
    | TEAssign (n, _, _) -> acc := {a with assigns = StringSet.add n a.assigns}
    | _ -> ()) ;
    List.iter scan_helper (sub_exprs e)
  in
  let rec find_helpers (e : texpr) =
    (match e.te with
    | TELetRec (_, _, _, fn_body, _) -> scan_helper fn_body
    | TEVar (n, _) when (not (Ids.is_bound n)) && is_sync_name n ->
        (* a synchronisation intrinsic used as a function value *)
        acc := {!acc with may_sync = true}
    | _ -> ()) ;
    List.iter find_helpers (sub_exprs e)
  in
  List.iter scan_helper items ;
  List.iter find_helpers items ;
  find_helpers body ;
  facts := !acc

(** Collect errors from convergence analysis. The tree is renamed first (see
    {!Sarek_helper_ids}); names in [ctx] that the tree does not bind keep
    resolving. *)
let check_expr ctx (te : texpr) : Sarek_error.error list =
  reset_run () ;
  let te = Ids.rename_expr te in
  set_helper_facts [] te ;
  check ctx te

(** Check a module item *)
let check_module_item ctx (item : tmodule_item) : Sarek_error.error list =
  match item with
  | TMConst (_, _, _, e) -> check ctx e
  | TMFun (_, _, _, e) -> check ctx e

(** Run [check] over the module items and the body of [kernel] with [ctx]. *)
let check_kernel_with ctx (kernel : tkernel) : Sarek_error.error list =
  let item_errors =
    List.concat_map (check_module_item ctx) kernel.tkern_module_items
  in
  item_errors @ check ctx kernel.tkern_body

(** The synchronisation errors only the strict analysis sees in [legacy]'s blind
    spots: [strict] errors that [legacy] did not already report. *)
let add_strict_sync_errors ~legacy ~strict =
  let extra =
    List.fold_left
      (fun acc e ->
        if is_sync_error e && not (List.mem e legacy || List.mem e acc) then
          e :: acc
        else acc)
      []
      strict
  in
  legacy @ List.rev extra

(** Does [te] contain a synchronisation point (barrier, superstep or warp
    collective)? The strict analysis is skipped for a kernel without one (it
    only reports synchronisation errors). *)
let rec has_sync_point (te : texpr) : bool =
  match te.te with
  | TESuperstep _
  | TEIntrinsicFun
      ( _,
        Some
          ( Sarek_core_primitives.ConvergencePoint
          | Sarek_core_primitives.WarpConvergence ),
        _ ) ->
      true
  | _ -> List.exists has_sync_point (sub_exprs te)

(** The refusal of a kernel whose analysis ran out of budget. *)
let budget_errors loc =
  if !budget_exhausted then
    [
      Sarek_error.Invalid_kernel
        ( Printf.sprintf
            "convergence analysis budget exhausted (%d helper unfoldings or \
             mutable scans, nesting %d): the kernel cannot be proved \
             convergent"
            default_fuel
            max_depth,
          loc );
    ]
  else []

(** Check an expression as a whole kernel body: the legacy analysis, then the
    strict analysis for synchronisation points, both on the same renamed tree.
*)
let check_toplevel_expr (te : texpr) : Sarek_error.error list =
  reset_run () ;
  let te = Ids.rename_expr te in
  set_helper_facts [] te ;
  let errors =
    add_strict_sync_errors
      ~legacy:(check init_ctx te)
      ~strict:
        (check
           {init_ctx with variance = {legacy_variance with strict = true}}
           te)
  in
  errors @ budget_errors te.te_loc

(** A module function [g] that names a module function [f] defined more than
    once, where [g] is itself a definition of [f] or [f] is defined again after
    [g]: the typer resolves the name to the definition before [g], but
    tail-recursion elimination may read it as a self-call of [g] and the code
    generators may resolve it to the later definition. The analysis cannot tell
    which body runs, so the kernel is refused. A name resolved after the last
    definition (or a self-call of a [let rec]) is not ambiguous. [kernel] is
    renamed. *)
let duplicate_helper_errors (kernel : tkernel) : Sarek_error.error list =
  let funs =
    List.filter_map
      (function TMFun (n, _, _, body) -> Some (n, body) | TMConst _ -> None)
      kernel.tkern_module_items
  in
  let source = Ids.source_name in
  let rec ambiguous_at own later (e : texpr) =
    match e.te with
    | TEVar (n, _)
      when n <> own && List.mem_assoc n funs
           && List.exists (fun (m, _) -> m <> n && source m = source n) funs
           && (source n = source own
              || List.exists (fun m -> source m = source n) later) ->
        Some n
    | _ -> List.find_map (ambiguous_at own later) (sub_exprs e)
  in
  let rec go acc = function
    | [] -> List.rev acc
    | (own, body) :: rest -> (
        match ambiguous_at own (List.map fst rest) body with
        | Some n ->
            let err =
              Sarek_error.Invalid_kernel
                ( Printf.sprintf
                    "module function '%s' is defined more than once and is \
                     called from module function '%s', which is a definition \
                     of it or precedes another one: the convergence analysis \
                     cannot tell which definition the call runs (rename one of \
                     them)"
                    (source n)
                    (source own),
                  body.te_loc )
            in
            go (err :: acc) rest
        | None -> go acc rest)
  in
  go [] funs

(** Check a kernel for convergence safety *)
let check_kernel (kernel : tkernel) : (unit, Sarek_error.error list) result =
  reset_run () ;
  let kernel = Ids.rename_kernel kernel in
  set_helper_facts
    (List.map
       (function TMFun (_, _, _, b) | TMConst (_, _, _, b) -> b)
       kernel.tkern_module_items)
    kernel.tkern_body ;
  (* Module functions that contain a synchronisation point, in definition order
     so a later one sees an earlier one. *)
  let sync_helpers =
    List.fold_left
      (fun helpers (item : tmodule_item) ->
        match item with
        | TMFun (name, _, _, body) -> (
            match first_sync ~helpers body with
            | Some kind -> (name, kind) :: helpers
            | None -> helpers)
        | TMConst _ -> helpers)
      []
      kernel.tkern_module_items
  in
  (* Module functions as strict-analysis helpers; they capture nothing. *)
  let defs =
    List.fold_left
      (fun scope (item : tmodule_item) ->
        match item with
        | TMFun (name, _, params, body) ->
            let def =
              intern_def
                {
                  hd_uid = 0;
                  hd_self = name;
                  hd_params = List.map (fun p -> p.tparam_name) params;
                  hd_body = body;
                  hd_defs = scope;
                  hd_opaque = StringSet.empty;
                  hd_captured = StringSet.empty;
                }
            in
            (name, def) :: List.remove_assoc name scope
        | TMConst _ -> scope)
      []
      kernel.tkern_module_items
  in
  let ctx = {init_ctx with sync_helpers} in
  let strict_ctx =
    {ctx with variance = {legacy_variance with strict = true; defs}}
  in
  let all_errors =
    add_strict_sync_errors
      ~legacy:(check_kernel_with ctx kernel)
      ~strict:
        (if
           has_sync_point kernel.tkern_body
           || List.exists
                (function
                  | TMFun (_, _, _, b) | TMConst (_, _, _, b) ->
                      has_sync_point b)
                kernel.tkern_module_items
         then check_kernel_with strict_ctx kernel
         else [])
  in
  let all_errors =
    duplicate_helper_errors kernel @ all_errors @ budget_errors kernel.tkern_loc
  in
  if all_errors = [] then Ok () else Error all_errors

(** Check if a kernel uses any barriers (explicit or implicit). Used for
    compile-time optimization of native kernel execution. *)
let rec expr_uses_barriers (te : texpr) : bool =
  match te.te with
  (* Superstep has implicit barrier *)
  | TESuperstep _ -> true
  (* Intrinsic function - check if it's a convergence point *)
  | TEIntrinsicFun (_, Some Sarek_core_primitives.ConvergencePoint, _) -> true
  (* A warp collective is simulated on the CPU by exchanging through the block's
     shared memory between two barriers (Sarek_cpu_runtime.Warp), so a
     kernel that calls one is a barrier kernel: it needs the full thread state
     and the BSP runner, not the simple loops. *)
  | TEIntrinsicFun (_, Some Sarek_core_primitives.WarpConvergence, _) -> true
  | TEIntrinsicFun (_, _, args) -> List.exists expr_uses_barriers args
  (* Recursively check subexpressions *)
  | TEIf (cond, then_e, else_opt) ->
      expr_uses_barriers cond || expr_uses_barriers then_e
      || Option.is_some
           (Option.bind else_opt (fun e ->
                if expr_uses_barriers e then Some () else None))
  | TEWhile (cond, body) -> expr_uses_barriers cond || expr_uses_barriers body
  | TEFor (_, _, lo, hi, _, body) ->
      expr_uses_barriers lo || expr_uses_barriers hi || expr_uses_barriers body
  | TEMatch (scrut, cases) ->
      expr_uses_barriers scrut
      || List.exists (fun (_, e) -> expr_uses_barriers e) cases
  | TELet (_, _, v, b) | TELetMut (_, _, v, b) ->
      expr_uses_barriers v || expr_uses_barriers b
  | TESeq es -> List.exists expr_uses_barriers es
  | TEBinop (_, a, b) -> expr_uses_barriers a || expr_uses_barriers b
  | TEUnop (_, e) -> expr_uses_barriers e
  | TEApp (f, args) ->
      expr_uses_barriers f || List.exists expr_uses_barriers args
  | TEVecGet (v, i) -> expr_uses_barriers v || expr_uses_barriers i
  | TEVecSet (v, i, x) ->
      expr_uses_barriers v || expr_uses_barriers i || expr_uses_barriers x
  | TEArrGet (a, i) -> expr_uses_barriers a || expr_uses_barriers i
  | TEArrSet (a, i, x) ->
      expr_uses_barriers a || expr_uses_barriers i || expr_uses_barriers x
  | TEFieldGet (e, _, _) -> expr_uses_barriers e
  | TEFieldSet (e, _, _, x) -> expr_uses_barriers e || expr_uses_barriers x
  | TERecord (_, fields) ->
      List.exists (fun (_, e) -> expr_uses_barriers e) fields
  | TETuple es -> List.exists expr_uses_barriers es
  | TEReturn e -> expr_uses_barriers e
  | TEPragma (_, body) -> expr_uses_barriers body
  | TEAssign (_, _, e) -> expr_uses_barriers e
  | TECreateArray (size, _, _) -> expr_uses_barriers size
  | TEConstr (_, _, arg) ->
      Option.is_some
        (Option.bind arg (fun e ->
             if expr_uses_barriers e then Some () else None))
  | TELetShared (_, _, _, size_opt, body) ->
      (match size_opt with None -> false | Some s -> expr_uses_barriers s)
      || expr_uses_barriers body
  | TEOpen (_, body) -> expr_uses_barriers body
  | TELetRec (_, _, _, fn_body, cont) ->
      expr_uses_barriers fn_body || expr_uses_barriers cont
  (* Terminal cases - no barriers *)
  | TEUnit | TEBool _ | TEInt _ | TEInt32 _ | TEInt64 _ | TEFloat _ | TEDouble _
  | TEVar _ | TEGlobalRef _ | TENative _ | TEIntrinsicConst _ ->
      false

(** Check if a kernel uses barriers *)
let kernel_uses_barriers (kernel : tkernel) : bool =
  (* Check module items *)
  let item_uses =
    List.exists
      (fun (item : tmodule_item) ->
        match item with
        | TMConst (_, _, _, e) -> expr_uses_barriers e
        | TMFun (_, _, _, e) -> expr_uses_barriers e)
      kernel.tkern_module_items
  in
  item_uses || expr_uses_barriers kernel.tkern_body

(** {1 Kernel Dimensionality Analysis}

    Detect which thread/block dimensions a kernel uses to enable optimized
    native CPU execution. Simple kernels that only use global_idx_x can be run
    with a simple parallel for loop without the thread_state overhead. *)

(** Dimension usage record *)
type dim_usage = {
  uses_x : bool;
  uses_y : bool;
  uses_z : bool;
  uses_block_dim : bool;  (** Uses block_dim_x/y/z *)
  uses_grid_dim : bool;  (** Uses grid_dim_x/y/z *)
  uses_thread_idx : bool;  (** Uses thread_idx_x/y/z directly *)
  uses_block_idx : bool;  (** Uses block_idx_x/y/z directly *)
  uses_shared_mem : bool;  (** Uses shared memory *)
}

let empty_dim_usage =
  {
    uses_x = false;
    uses_y = false;
    uses_z = false;
    uses_block_dim = false;
    uses_grid_dim = false;
    uses_thread_idx = false;
    uses_block_idx = false;
    uses_shared_mem = false;
  }

let merge_dim_usage a b =
  {
    uses_x = a.uses_x || b.uses_x;
    uses_y = a.uses_y || b.uses_y;
    uses_z = a.uses_z || b.uses_z;
    uses_block_dim = a.uses_block_dim || b.uses_block_dim;
    uses_grid_dim = a.uses_grid_dim || b.uses_grid_dim;
    uses_thread_idx = a.uses_thread_idx || b.uses_thread_idx;
    uses_block_idx = a.uses_block_idx || b.uses_block_idx;
    uses_shared_mem = a.uses_shared_mem || b.uses_shared_mem;
  }

(** Check if an intrinsic name affects dimension usage *)
let dim_usage_of_name name =
  match name with
  | "global_idx" | "global_idx_x" | "global_size" | "global_size_x"
  | "global_thread_id" ->
      {empty_dim_usage with uses_x = true}
  | "global_idx_y" | "global_size_y" ->
      {empty_dim_usage with uses_x = true; uses_y = true}
  | "global_idx_z" | "global_size_z" ->
      {empty_dim_usage with uses_x = true; uses_y = true; uses_z = true}
  | "thread_idx_x" ->
      {empty_dim_usage with uses_x = true; uses_thread_idx = true}
  | "thread_idx_y" ->
      {empty_dim_usage with uses_y = true; uses_thread_idx = true}
  | "thread_idx_z" ->
      {empty_dim_usage with uses_z = true; uses_thread_idx = true}
  | "block_idx_x" -> {empty_dim_usage with uses_x = true; uses_block_idx = true}
  | "block_idx_y" -> {empty_dim_usage with uses_y = true; uses_block_idx = true}
  | "block_idx_z" -> {empty_dim_usage with uses_z = true; uses_block_idx = true}
  (* lane_id and warp_size are read from the full thread state (the simulated
     warp width and the linear thread id), never from the simple loops. *)
  | "lane_id" | "warp_size" ->
      {
        empty_dim_usage with
        uses_x = true;
        uses_y = true;
        uses_z = true;
        uses_thread_idx = true;
        uses_block_dim = true;
      }
  | "block_dim_x" -> {empty_dim_usage with uses_x = true; uses_block_dim = true}
  | "block_dim_y" -> {empty_dim_usage with uses_y = true; uses_block_dim = true}
  | "block_dim_z" -> {empty_dim_usage with uses_z = true; uses_block_dim = true}
  | "grid_dim_x" -> {empty_dim_usage with uses_x = true; uses_grid_dim = true}
  | "grid_dim_y" -> {empty_dim_usage with uses_y = true; uses_grid_dim = true}
  | "grid_dim_z" -> {empty_dim_usage with uses_z = true; uses_grid_dim = true}
  | _ -> empty_dim_usage

(** Get dimension usage from an intrinsic reference *)
let dim_usage_of_intrinsic_ref (ref : intrinsic_ref) =
  match ref with
  | IntrinsicRef (_, name) -> dim_usage_of_name name
  | CorePrimitiveRef name -> dim_usage_of_name name

(** Analyze expression for dimension usage *)
let rec expr_dim_usage (te : texpr) : dim_usage =
  match te.te with
  (* Variable - might be a thread index *)
  | TEVar (name, _) -> dim_usage_of_name name
  (* Intrinsic constant - check for thread/block/grid *)
  | TEIntrinsicConst ref -> dim_usage_of_intrinsic_ref ref
  (* Intrinsic function - check name and args *)
  | TEIntrinsicFun (ref, _, args) ->
      let ref_usage = dim_usage_of_intrinsic_ref ref in
      let args_usage =
        List.fold_left
          merge_dim_usage
          empty_dim_usage
          (List.map expr_dim_usage args)
      in
      merge_dim_usage ref_usage args_usage
  (* Shared memory allocation *)
  | TELetShared (_, _, _, size_opt, body) ->
      let size_usage =
        match size_opt with
        | None -> empty_dim_usage
        | Some e -> expr_dim_usage e
      in
      let body_usage = expr_dim_usage body in
      merge_dim_usage {size_usage with uses_shared_mem = true} body_usage
  (* Recursive cases *)
  | TEBinop (_, a, b) -> merge_dim_usage (expr_dim_usage a) (expr_dim_usage b)
  | TEUnop (_, e) -> expr_dim_usage e
  | TEIf (c, t, e_opt) -> (
      let usage = merge_dim_usage (expr_dim_usage c) (expr_dim_usage t) in
      match e_opt with
      | None -> usage
      | Some e -> merge_dim_usage usage (expr_dim_usage e))
  | TEWhile (c, b) -> merge_dim_usage (expr_dim_usage c) (expr_dim_usage b)
  | TEFor (_, _, lo, hi, _, body) ->
      merge_dim_usage
        (expr_dim_usage lo)
        (merge_dim_usage (expr_dim_usage hi) (expr_dim_usage body))
  | TELet (_, _, v, b) | TELetMut (_, _, v, b) ->
      merge_dim_usage (expr_dim_usage v) (expr_dim_usage b)
  | TESeq es ->
      List.fold_left
        merge_dim_usage
        empty_dim_usage
        (List.map expr_dim_usage es)
  | TEApp (f, args) ->
      List.fold_left
        merge_dim_usage
        (expr_dim_usage f)
        (List.map expr_dim_usage args)
  | TEVecGet (v, i) | TEArrGet (v, i) ->
      merge_dim_usage (expr_dim_usage v) (expr_dim_usage i)
  | TEVecSet (v, i, x) | TEArrSet (v, i, x) ->
      merge_dim_usage
        (expr_dim_usage v)
        (merge_dim_usage (expr_dim_usage i) (expr_dim_usage x))
  | TEFieldGet (e, _, _) -> expr_dim_usage e
  | TEFieldSet (e, _, _, x) ->
      merge_dim_usage (expr_dim_usage e) (expr_dim_usage x)
  | TEAssign (_, _, e) -> expr_dim_usage e
  | TERecord (_, fields) ->
      List.fold_left
        merge_dim_usage
        empty_dim_usage
        (List.map (fun (_, e) -> expr_dim_usage e) fields)
  | TETuple es ->
      List.fold_left
        merge_dim_usage
        empty_dim_usage
        (List.map expr_dim_usage es)
  | TEMatch (s, cases) ->
      List.fold_left
        merge_dim_usage
        (expr_dim_usage s)
        (List.map (fun (_, e) -> expr_dim_usage e) cases)
  | TEConstr (_, _, arg) -> (
      match arg with None -> empty_dim_usage | Some e -> expr_dim_usage e)
  | TEReturn e -> expr_dim_usage e
  | TECreateArray (size, _, _) -> expr_dim_usage size
  | TEPragma (_, body) -> expr_dim_usage body
  | TESuperstep (_, _, step, cont) ->
      merge_dim_usage (expr_dim_usage step) (expr_dim_usage cont)
  | TEOpen (_, body) -> expr_dim_usage body
  | TELetRec (_, _, _, fn_body, cont) ->
      merge_dim_usage (expr_dim_usage fn_body) (expr_dim_usage cont)
  (* Terminal cases - no dimension usage *)
  | TEUnit | TEBool _ | TEInt _ | TEInt32 _ | TEInt64 _ | TEFloat _ | TEDouble _
  | TEGlobalRef _ | TENative _ ->
      empty_dim_usage

(** Kernel execution strategy based on dimension analysis *)
type exec_strategy =
  | Simple1D  (** Only uses global_idx_x - can use simple parallel for *)
  | Simple2D  (** Only uses global_idx_x/y - can use nested loops *)
  | Simple3D  (** Uses all three dimensions with simple loops *)
  | FullState
      (** Uses block/thread indices or shared memory - needs full state *)

(** Determine the optimal execution strategy for a kernel *)
let kernel_exec_strategy (kernel : tkernel) : exec_strategy =
  (* First check if kernel uses barriers - if so, need full state for barrier function *)
  if kernel_uses_barriers kernel then FullState
  else begin
    (* Analyze module items *)
    let items_usage =
      List.fold_left
        merge_dim_usage
        empty_dim_usage
        (List.map
           (fun (item : tmodule_item) ->
             match item with
             | TMConst (_, _, _, e) -> expr_dim_usage e
             | TMFun (_, _, _, e) -> expr_dim_usage e)
           kernel.tkern_module_items)
    in
    (* Analyze kernel body *)
    let body_usage = expr_dim_usage kernel.tkern_body in
    let usage = merge_dim_usage items_usage body_usage in

    (* If uses block/thread indices directly, or shared memory, need full state *)
    if
      usage.uses_thread_idx || usage.uses_block_idx || usage.uses_block_dim
      || usage.uses_grid_dim || usage.uses_shared_mem
    then FullState
      (* Otherwise, can use simplified loops based on dimensions used *)
    else if usage.uses_z then Simple3D
    else if usage.uses_y then Simple2D
    else if usage.uses_x then Simple1D
    else
      (* No dimensions used at all - still need to run at least once per global thread *)
      Simple1D
  end
