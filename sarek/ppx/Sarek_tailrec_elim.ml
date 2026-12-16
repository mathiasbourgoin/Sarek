(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Sarek PPX - Tail Recursion Elimination
 *
 * This module transforms tail-recursive functions into while loops suitable
 * for GPU execution. It uses a continue-flag approach with mutable loop variables.
 ******************************************************************************)

open Sarek_typed_ast
open Sarek_types

(** {1 Tail Recursion Elimination} *)

(** Fresh variable id for the loop scaffolding — drawn from THE typer's
    allocator, not a second one.

    There used to be a private [Atomic.make 0] here, and starting at 0 put the
    scaffolding in the same range as the [tparam_id]s it was scaffolding. On
    [vsum acc v k n] the [_result] temporary took id 3 and so did the parameter
    [n]; the interpreter's [lookup_var] resolves by id before name, so the
    temporary answered every reference to [n], the loop bound became 0, and a
    fold over four 1.0s returned 0 while Vulkan and Native returned 4 —
    silently, on the cross-backend oracle. With one body-local [let] added the
    same kernel either returned 0 or did not terminate, depending on how many
    kernels the process had already compiled, because the counter was global and
    persisted across them.

    Two intermediate fixes were tried and both were worse than this one. Seeding
    a private counter above the PARAMETER ids relocated the collision onto the
    first body-local (max(param_id)+1 is exactly its id, since the typer types a
    body straight after its parameters). Seeding above the typer's whole counter
    worked but coupled two files through a counter read, and left a second
    allocator alive to drift.

    Drawing from the typer removes the class rather than the instance: there is
    one monotonic source of variable ids, so a transform id cannot equal a typer
    id by construction and nothing has to be kept in sync. The only other id
    convention in the pipeline is the NEGATIVE range used for tuple temporaries
    (Sarek_lower_ir.ml), which is disjoint by construction and untouched.

    Nothing pins these ids: codegen emits [var_name] and never [var_id], no
    golden or snapshot depends on them, and test_tailrec_elim asserts only
    relative ordering. Verified before making the change, not after. *)
let fresh_transform_id () = Sarek_typed_ast.fresh_var_id ()

(** {2 Names of the loop scaffolding (#645)}

    Codegen emits [var_name], so the names the pass binds around the user's body
    must not be names the user can write: they were [_tmp_<i>], [__<param>],
    [_continue], [_result] and [spoc_prof_cond], and a user variable of that
    name read in the loop then read the pass's binding (in #645 a barrier helper
    called on a module constant [_tmp_0] got the thread-dependent first argument
    instead). They all start with {!Sarek_reserved.generated_prefix}, which the
    typer refuses for user binders. The sub-prefixes [var_] and [tmp_] keep a
    loop variable, a temporary and the fixed names apart. *)

let scaffold_prefix = Sarek_reserved.generated_prefix ^ "tailrec_"

(** The loop variable of parameter [name]. *)
let loop_var_name name = scaffold_prefix ^ "var_" ^ name

(** The temporary holding the [i]-th argument of a self-call. *)
let temp_name i = scaffold_prefix ^ "tmp_" ^ string_of_int i

let continue_name = scaffold_prefix ^ "continue"

let result_name = scaffold_prefix ^ "result"

let prof_cond_name = scaffold_prefix ^ "prof_cond"

(** Transform a tail-recursive function into a loop.

    Uses a simple continue-flag approach suitable for GPU code:
    - continue flag ({!continue_name}): bool mutable, starts true
    - result ({!result_name}): mutable of result type, stores the return value
    - Loop while the continue flag is set
    - Base case: result := value; continue flag := false
    - Recursive call: update loop vars (continue stays true) *)
let eliminate_tail_recursion (fname : string) (params : tparam list)
    (body : texpr) (loc : Sarek_ast.loc) : texpr =
  (* Create loop variable IDs for each parameter, named by [loop_var_name] to
     avoid a C redeclaration and any user name. Vector ([TVec]) parameters are EXCLUDED: on GPU backends a
     vector/buffer cannot be reassigned (GLSL/WGSL cannot even take one as a
     function argument), so it stays a plain parameter reference — never a
     mutable loop variable — and a recursive call must pass it unchanged (see
     the self-call transform below, which rejects a different vector). *)
  let loop_vars =
    List.filter_map
      (fun p ->
        if p.tparam_is_vec then None
        else
          Some (p.tparam_name, p.tparam_id, fresh_transform_id (), p.tparam_type))
      params
  in

  (* Create result and continue variables *)
  let result_id = fresh_transform_id () in
  let continue_id = fresh_transform_id () in
  let result_ty = body.ty in

  (* Helper: substitute original param references with loop var references in an expression *)
  let rec substitute_params expr =
    match expr.te with
    | TEVar (name, id) -> (
        (* Check if this is a reference to one of our function parameters *)
        match
          List.find_opt
            (fun (n, orig_id, _, _) -> n = name && orig_id = id)
            loop_vars
        with
        | Some (n, _, loop_id, _) ->
            (* Replace with reference to loop variable *)
            {expr with te = TEVar (loop_var_name n, loop_id)}
        | None -> expr)
    | TELet (n, id, v, b) ->
        {expr with te = TELet (n, id, substitute_params v, substitute_params b)}
    | TELetMut (n, id, v, b) ->
        {
          expr with
          te = TELetMut (n, id, substitute_params v, substitute_params b);
        }
    | TEIf (c, t, e) ->
        {
          expr with
          te =
            TEIf
              ( substitute_params c,
                substitute_params t,
                Option.map substitute_params e );
        }
    | TESeq es -> {expr with te = TESeq (List.map substitute_params es)}
    | TEApp (fn, args) ->
        {
          expr with
          te = TEApp (substitute_params fn, List.map substitute_params args);
        }
    | TEBinop (op, a, b) ->
        {expr with te = TEBinop (op, substitute_params a, substitute_params b)}
    | TEUnop (op, e) -> {expr with te = TEUnop (op, substitute_params e)}
    | TEWhile (c, b) ->
        {expr with te = TEWhile (substitute_params c, substitute_params b)}
    | TEFor (v, id, lo, hi, dir, b) ->
        {
          expr with
          te =
            TEFor
              ( v,
                id,
                substitute_params lo,
                substitute_params hi,
                dir,
                substitute_params b );
        }
    | TEVecGet (v, i) ->
        {expr with te = TEVecGet (substitute_params v, substitute_params i)}
    | TEVecSet (v, i, x) ->
        {
          expr with
          te =
            TEVecSet
              (substitute_params v, substitute_params i, substitute_params x);
        }
    | TEArrGet (v, i) ->
        {expr with te = TEArrGet (substitute_params v, substitute_params i)}
    | TEArrSet (v, i, x) ->
        {
          expr with
          te =
            TEArrSet
              (substitute_params v, substitute_params i, substitute_params x);
        }
    | TEMatch (s, cases) ->
        {
          expr with
          te =
            TEMatch
              ( substitute_params s,
                List.map (fun (p, b) -> (p, substitute_params b)) cases );
        }
    | TEReturn e -> {expr with te = TEReturn (substitute_params e)}
    | TEAssign (n, id, v) ->
        {expr with te = TEAssign (n, id, substitute_params v)}
    | TETuple es -> {expr with te = TETuple (List.map substitute_params es)}
    | TERecord (n, fs) ->
        {
          expr with
          te = TERecord (n, List.map (fun (f, e) -> (f, substitute_params e)) fs);
        }
    | TEConstr (t, c, arg) ->
        {expr with te = TEConstr (t, c, Option.map substitute_params arg)}
    | TEFieldGet (r, t, f) ->
        {expr with te = TEFieldGet (substitute_params r, t, f)}
    | TEFieldSet (r, t, f, v) ->
        {
          expr with
          te = TEFieldSet (substitute_params r, t, f, substitute_params v);
        }
    | TEOpen (m, b) -> {expr with te = TEOpen (m, substitute_params b)}
    | TEPragma (p, b) -> {expr with te = TEPragma (p, substitute_params b)}
    | TECreateArray (sz, ty, mem) ->
        {expr with te = TECreateArray (substitute_params sz, ty, mem)}
    | TEIntrinsicFun (r, c, args) ->
        {expr with te = TEIntrinsicFun (r, c, List.map substitute_params args)}
    | TELetShared (n, id, sz, ty, b) ->
        {expr with te = TELetShared (n, id, sz, ty, substitute_params b)}
    | TESuperstep (s, n, step, cont) ->
        {
          expr with
          te = TESuperstep (s, n, substitute_params step, substitute_params cont);
        }
    | TELetRec (n, id, ps, fb, c) ->
        {
          expr with
          te = TELetRec (n, id, ps, substitute_params fb, substitute_params c);
        }
    | _ -> expr
  in

  (* Helper: create assignment to loop variable *)
  let mk_loop_assign name id value =
    {te = TEAssign (loop_var_name name, id, value); ty = t_unit; te_loc = loc}
  in

  (* Helper: create assignment to continue flag := false (to break from loop) *)
  let mk_break () =
    {
      te =
        TEAssign
          ( continue_name,
            continue_id,
            {te = TEBool false; ty = t_bool; te_loc = loc} );
      ty = t_unit;
      te_loc = loc;
    }
  in

  (* Helper: create assignment to the result *)
  let mk_result_assign value =
    {te = TEAssign (result_name, result_id, value); ty = t_unit; te_loc = loc}
  in

  (* Transform the body: replace recursive calls with assignments *)
  let rec transform expr =
    match expr.te with
    | TEApp (fn, args) when Sarek_tailrec_analysis.is_self_call fname fn ->
        (* Replace recursive call with assignment to loop variables.
           the continue flag stays true, so loop continues.

           IMPORTANT: We must evaluate all arguments BEFORE assigning them,
           otherwise `gcd b (a mod b)` would become:
             __a := __b;
             __b := __a mod __b;  // Wrong! Uses new __a, not old
           Instead we generate:
             let tmp_0 = __b in
             let tmp_1 = __a mod __b in
             __a := tmp_0;
             __b := tmp_1;
           (temporaries and loop variables named by [temp_name] and
           [loop_var_name]).
        *)
        (* Pair each parameter with its argument. A vector parameter must be
           passed back unchanged (it has no loop variable to update); passing a
           DIFFERENT vector is meaningless on GLSL/WGSL — where the call is
           inlined and the buffer name substituted — so reject it with a located
           error. Only non-vector parameters become loop-variable updates. *)
        let pairs =
          if List.length params <> List.length args then
            Sarek_error.raise_error
              (Sarek_error.Invalid_kernel
                 ( Printf.sprintf
                     "recursive call to '%s' has %d arguments but the function \
                      takes %d parameters"
                     fname
                     (List.length args)
                     (List.length params),
                   expr.te_loc ))
          else List.combine params args
        in
        let scalar_pairs =
          List.filter
            (fun (p, arg) ->
              if p.tparam_is_vec then begin
                (match arg.te with
                | TEVar (n, id) when n = p.tparam_name && id = p.tparam_id -> ()
                | _ ->
                    Sarek_error.raise_error
                      (Sarek_error.Invalid_kernel
                         ( Printf.sprintf
                             "recursive call to '%s' must pass its own vector \
                              parameter '%s' unchanged; passing a different \
                              vector is not supported (a vector/buffer cannot \
                              be reassigned on GPU backends)"
                             fname
                             p.tparam_name,
                           arg.te_loc ))) ;
                false
              end
              else true)
            pairs
        in
        (* Create temporary variables for each non-vector argument *)
        let temps =
          List.mapi
            (fun i (_p, arg) ->
              let tmp_id = fresh_transform_id () in
              let tmp_name = temp_name i in
              (tmp_name, tmp_id, arg))
            scalar_pairs
        in
        (* Create assignments from temps to loop vars *)
        let assigns =
          List.map2
            (fun (p, _arg) (tmp_name, tmp_id, arg) ->
              let _, _, loop_id, _ =
                List.find
                  (fun (n, oid, _, _) -> n = p.tparam_name && oid = p.tparam_id)
                  loop_vars
              in
              let tmp_ref =
                {te = TEVar (tmp_name, tmp_id); ty = arg.ty; te_loc = loc}
              in
              mk_loop_assign p.tparam_name loop_id tmp_ref)
            scalar_pairs
            temps
        in
        (* Wrap assigns in let bindings for temps *)
        let body = {te = TESeq assigns; ty = t_unit; te_loc = expr.te_loc} in
        List.fold_right
          (fun (tmp_name, tmp_id, arg) acc ->
            {te = TELet (tmp_name, tmp_id, arg, acc); ty = t_unit; te_loc = loc})
          temps
          body
    | TEIf (cond, then_, else_opt) ->
        (* Only transform branches - condition is NOT in tail position *)
        {
          expr with
          te =
            TEIf
              ( cond,
                (* Keep condition as-is *)
                transform then_,
                Option.map transform else_opt );
        }
    | TELet (name, id, value, body_expr) ->
        (* Only transform body - value binding is NOT in tail position *)
        {expr with te = TELet (name, id, value, transform body_expr)}
    | TELetMut (name, id, value, body_expr) ->
        {expr with te = TELetMut (name, id, value, transform body_expr)}
    | TESeq exprs -> (
        (* Only the last expression is in tail position *)
        match List.rev exprs with
        | [] -> expr
        | last :: rest ->
            let transformed_last = transform last in
            {expr with te = TESeq (List.rev (transformed_last :: rest))})
    | TEMatch (scrut, cases) ->
        (* Only transform branch bodies - scrutinee is NOT in tail position *)
        {
          expr with
          te =
            TEMatch
              ( scrut,
                (* Keep scrutinee as-is *)
                List.map
                  (fun (pat, body_expr) -> (pat, transform body_expr))
                  cases );
        }
    | TEReturn e ->
        (* Return becomes: result := e; continue flag := false *)
        {
          te = TESeq [mk_result_assign (transform e); mk_break ()];
          ty = t_unit;
          te_loc = loc;
        }
    | _ ->
        (* For non-tail expressions that return a value, wrap as result assignment *)
        if Sarek_tailrec_analysis.count_recursive_calls fname expr = 0 then
          (* Base case: result := expr; continue flag := false *)
          {
            te = TESeq [mk_result_assign expr; mk_break ()];
            ty = t_unit;
            te_loc = loc;
          }
        else expr (* Keep as-is, will be handled by recursion *)
  in

  (* Build the loop structure *)

  (* 1. Initialize loop variables from parameters, named by [loop_var_name] *)
  let init_loop_vars =
    List.map
      (fun (name, orig_id, loop_id, ty) ->
        let param_ref = {te = TEVar (name, orig_id); ty; te_loc = loc} in
        (loop_var_name name, loop_id, param_ref, ty))
      loop_vars
  in

  (* 2. Initialize the continue flag to true *)
  let init_continue =
    ( continue_name,
      continue_id,
      {te = TEBool true; ty = t_bool; te_loc = loc},
      t_bool )
  in

  (* 3. Initialize the result to a default value of the appropriate type.
     This value will be overwritten before use, but we need a valid initializer. *)
  let init_result =
    let rec default_for_type ty =
      match ty with
      | TPrim TInt32 ->
          (* int/int32 use TEInt with t_int32 type *)
          {te = TEInt 0; ty = result_ty; te_loc = loc}
      | TReg Int -> {te = TEInt 0; ty = result_ty; te_loc = loc}
      | TReg Int64 -> {te = TEInt64 0L; ty = result_ty; te_loc = loc}
      | TReg Float32 -> {te = TEFloat 0.0; ty = result_ty; te_loc = loc}
      | TReg Float64 -> {te = TEDouble 0.0; ty = result_ty; te_loc = loc}
      (* Float16 used to fall through to the [TEInt 0] wildcard below, giving a
         tail-recursive f16 helper an INT-shaped initializer carrying an f16
         type. Latent rather than observed — the value is overwritten before
         use, which is why nothing caught it — but the wildcard's justification
         ("it's just a placeholder") is exactly the silently-succeeding-wildcard
         shape #94 exists to refuse, so the arm is spelled out. TEFloat, not
         TEDouble: f16 narrows from binary32 on every backend that has it. *)
      | TReg Float16 -> {te = TEFloat 0.0; ty = result_ty; te_loc = loc}
      | TReg Char -> {te = TEInt 0; ty = result_ty; te_loc = loc}
      | TReg (Custom _) -> {te = TEInt 0; ty = result_ty; te_loc = loc}
      | TPrim TBool -> {te = TEBool false; ty = result_ty; te_loc = loc}
      | TPrim TUnit -> {te = TEUnit; ty = result_ty; te_loc = loc}
      | TVar {contents = Link t} -> default_for_type t
      | _ ->
          (* For other types, use TEInt 0 as a fallback - it's just a placeholder *)
          {te = TEInt 0; ty = result_ty; te_loc = loc}
    in
    let init_val = default_for_type result_ty in
    (result_name, result_id, init_val, result_ty)
  in

  (* 4. Transform body - first substitute param refs, then transform recursive calls *)
  let transformed_body = substitute_params (transform body) in

  (* 5. While loop: while continue flag do transformed_body done *)
  let loop_cond =
    {te = TEVar (continue_name, continue_id); ty = t_bool; te_loc = loc}
  in

  let while_loop =
    {te = TEWhile (loop_cond, transformed_body); ty = t_unit; te_loc = loc}
  in

  (* 6. Return the result *)
  let return_result =
    {te = TEVar (result_name, result_id); ty = result_ty; te_loc = loc}
  in

  (* 7. Wrap everything in let bindings *)
  let wrap_lets body_expr bindings =
    List.fold_right
      (fun (name, id, init, _ty) acc ->
        {te = TELetMut (name, id, init, acc); ty = acc.ty; te_loc = loc})
      bindings
      body_expr
  in

  (* The profiling condition of the old Kirc while-loop generation *)
  let spoc_prof_cond_id = fresh_transform_id () in
  let init_spoc_prof_cond =
    ( prof_cond_name,
      spoc_prof_cond_id,
      {te = TEBool true; ty = t_bool; te_loc = loc},
      t_bool )
  in

  let final_body =
    {te = TESeq [while_loop; return_result]; ty = result_ty; te_loc = loc}
  in
  (* Order: loop vars first, then continue, then result, then the profiling condition (innermost) *)
  wrap_lets
    final_body
    (init_spoc_prof_cond :: init_result :: init_continue :: init_loop_vars)
