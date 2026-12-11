(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Unique binder names for the convergence analysis (issues #582, #636).
 *
 * The convergence analysis resolves helpers by name. A parameter, a [let] or
 * a pattern variable can re-bind the name of a helper, and two scopes can
 * define helpers of the same name, so a name does not identify a helper. This
 * pre-pass renames every binder of a typed tree apart, so that every bound
 * name denotes exactly one binder.
 *
 * Scheme: a bound name [x] becomes [x#N], with [N] from a counter. [#] cannot
 * occur in an OCaml identifier, so a renamed name never equals a source name or
 * a free name (an intrinsic, a constructor, an external function), which is
 * left unchanged. The analysis then works on these names only, so its verdict
 * does not depend on the source names of binders.
 ******************************************************************************)

open Sarek_typed_ast
module SMap = Map.Make (String)

let counter = ref 0

(** The source name of a (possibly renamed) name. *)
let source_name n =
  match String.index_opt n '#' with Some i -> String.sub n 0 i | None -> n

(** Was [n] produced by this pre-pass (a bound name)? *)
let is_bound n = String.contains n '#'

(** The separator of renamed names: ["#"], except inside a call with [?sep] (a
    test renames with ["_"] to obtain ordinary source names). *)
let separator = ref "#"

let fresh n =
  incr counter ;
  Printf.sprintf "%s%s%d" (source_name n) !separator !counter

let with_separator sep f =
  let saved = !separator in
  separator := sep ;
  Fun.protect ~finally:(fun () -> separator := saved) f

let bind env n =
  let n' = fresh n in
  (n', SMap.add n n' env)

let lookup env n = Option.value ~default:n (SMap.find_opt n env)

(** Helper parameters. *)
let bind_params env (params : tparam list) : tparam list * string SMap.t =
  let env, params =
    List.fold_left_map
      (fun env p ->
        let n', env = bind env p.tparam_name in
        (env, {p with tparam_name = n'}))
      env
      params
  in
  (params, env)

let rec pattern env (p : tpattern) : string SMap.t * tpattern =
  match p.tpat with
  | TPAny | TPConstr (_, _, None) -> (env, p)
  | TPVar (n, id) ->
      let n', env = bind env n in
      (env, {p with tpat = TPVar (n', id)})
  | TPConstr (ty, c, Some arg) ->
      let env, arg = pattern env arg in
      (env, {p with tpat = TPConstr (ty, c, Some arg)})
  | TPTuple ps ->
      let env, ps = List.fold_left_map pattern env ps in
      (env, {p with tpat = TPTuple ps})

(** [e] with every binder renamed apart (see the header). *)
let rec expr env (e : texpr) : texpr =
  let r = expr env in
  let te =
    match e.te with
    | ( TEUnit | TEBool _ | TEInt _ | TEInt32 _ | TEInt64 _ | TEFloat _
      | TEDouble _ | TENative _ | TEIntrinsicConst _ ) as d ->
        d
    | TEVar (n, id) -> TEVar (lookup env n, id)
    | TEGlobalRef (n, ty) -> TEGlobalRef (lookup env n, ty)
    | TEAssign (n, id, v) -> TEAssign (lookup env n, id, r v)
    | TEVecGet (a, b) -> TEVecGet (r a, r b)
    | TEVecSet (a, b, c) -> TEVecSet (r a, r b, r c)
    | TEArrGet (a, b) -> TEArrGet (r a, r b)
    | TEArrSet (a, b, c) -> TEArrSet (r a, r b, r c)
    | TEFieldGet (a, f, i) -> TEFieldGet (r a, f, i)
    | TEFieldSet (a, f, i, x) -> TEFieldSet (r a, f, i, r x)
    | TEBinop (op, a, b) -> TEBinop (op, r a, r b)
    | TEUnop (op, a) -> TEUnop (op, r a)
    | TEApp (f, args) -> TEApp (r f, List.map r args)
    | TELet (n, id, v, b) ->
        let n', env' = bind env n in
        TELet (n', id, r v, expr env' b)
    | TELetMut (n, id, v, b) ->
        let n', env' = bind env n in
        TELetMut (n', id, r v, expr env' b)
    | TELetRec (n, id, params, fn_body, cont) ->
        let n', env_rec = bind env n in
        let params', env_body = bind_params env_rec params in
        TELetRec (n', id, params', expr env_body fn_body, expr env_rec cont)
    | TEIf (c, t, el) -> TEIf (r c, r t, Option.map r el)
    | TEFor (v, id, lo, hi, dir, b) ->
        let v', env' = bind env v in
        TEFor (v', id, r lo, r hi, dir, expr env' b)
    | TEWhile (c, b) -> TEWhile (r c, r b)
    | TESeq es -> TESeq (List.map r es)
    | TEMatch (s, cases) ->
        TEMatch
          ( r s,
            List.map
              (fun (p, b) ->
                let env', p' = pattern env p in
                (p', expr env' b))
              cases )
    | TERecord (ty, fields) ->
        TERecord (ty, List.map (fun (f, x) -> (f, r x)) fields)
    | TEConstr (ty, c, arg) -> TEConstr (ty, c, Option.map r arg)
    | TETuple es -> TETuple (List.map r es)
    | TEReturn x -> TEReturn (r x)
    | TECreateArray (size, ty, ms) -> TECreateArray (r size, ty, ms)
    | TEPragma (opts, b) -> TEPragma (opts, r b)
    | TEIntrinsicFun (ref, conv, args) ->
        TEIntrinsicFun (ref, conv, List.map r args)
    | TELetShared (n, id, ty, size, body) ->
        let n', env' = bind env n in
        TELetShared (n', id, ty, Option.map r size, expr env' body)
    | TESuperstep (label, divergent, body, cont) ->
        TESuperstep (label, divergent, r body, r cont)
    | TEOpen (path, body) -> TEOpen (path, r body)
  in
  {e with te}

(** A whole expression, every free name kept. *)
let rename_expr ?(sep = "#") (e : texpr) : texpr =
  with_separator sep (fun () -> expr SMap.empty e)

(** A kernel: the module items in order (an item sees the earlier ones), then
    the parameters and the body. *)
let rename_kernel ?(sep = "#") (k : tkernel) : tkernel =
  with_separator sep @@ fun () ->
  let env, items =
    List.fold_left_map
      (fun env (item : tmodule_item) ->
        match item with
        | TMConst (n, id, ty, e) ->
            let e = expr env e in
            let n', env = bind env n in
            (env, TMConst (n', id, ty, e))
        | TMFun (n, is_rec, params, body) ->
            let n', env_item = bind env n in
            let params', env_body =
              bind_params (if is_rec then env_item else env) params
            in
            (env_item, TMFun (n', is_rec, params', expr env_body body)))
      SMap.empty
      k.tkern_module_items
  in
  let env =
    List.fold_left
      (fun env (p : tparam) -> snd (bind env p.tparam_name))
      env
      k.tkern_params
  in
  {k with tkern_module_items = items; tkern_body = expr env k.tkern_body}
