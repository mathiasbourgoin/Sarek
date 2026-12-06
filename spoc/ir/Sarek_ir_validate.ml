(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

open Sarek_ir_types

type error =
  | Assigned_loop_variable of {name : string; id : int; context : string}

let rec assigned_var = function
  | LVar v -> Some v
  | LRecordField (root, _) -> assigned_var root
  | LArrayElem _ | LArrayElemExpr _ -> None

let validate_stmt ?(context = "statement") stmt =
  let resolves_to v (id, name, _) =
    name = v.var_name && (v.var_id = 0 || id = 0 || id = v.var_id)
  in
  let rec check bindings = function
    | SAssign (lv, _) -> (
        match assigned_var lv with
        | Some v -> (
            match List.find_opt (resolves_to v) bindings with
            | Some (_, _, true) ->
                Some
                  (Assigned_loop_variable
                     {name = v.var_name; id = v.var_id; context})
            | Some (_, _, false) -> None
            | None
              when List.exists
                     (fun (_, name, is_loop) -> name = v.var_name && is_loop)
                     bindings ->
                (* A reference with an unmatched ID would otherwise fall back
                   to the source name in some emitters, which can resolve to an
                   active loop counter. Refuse that ambiguous write as well. *)
                Some
                  (Assigned_loop_variable
                     {name = v.var_name; id = v.var_id; context})
            | None -> None)
        | None -> None)
    | SSeq stmts -> first_error (List.map (check bindings) stmts)
    | SIf (_, then_stmt, else_stmt) ->
        first_error
          (check bindings then_stmt
          :: Option.to_list (Option.map (check bindings) else_stmt))
    | SWhile (_, body) | SPragma (_, body) | SBlock body -> check bindings body
    | SFor (v, _, _, _, body) ->
        check ((v.var_id, v.var_name, true) :: bindings) body
    | SMatch (_, cases) ->
        first_error
          (List.map
             (fun (pattern, body) ->
               let bindings =
                 match pattern with
                 | PConstr (_, names) ->
                     List.fold_right
                       (fun name bindings -> (0, name, false) :: bindings)
                       names
                       bindings
                 | PWild -> bindings
               in
               check bindings body)
             cases)
    | SLet (v, _, body) | SLetMut (v, _, body) ->
        check ((v.var_id, v.var_name, false) :: bindings) body
    | SReturn _ | SExpr _ | SBarrier | SWarpBarrier | SMemFence | SCoopmat _
    | SEmpty | SNative _ ->
        None
  and first_error = function
    | [] -> None
    | Some error :: _ -> Some error
    | None :: rest -> first_error rest
  in
  match check [] stmt with None -> Ok () | Some error -> Error error

let validate_kernel kernel =
  match validate_stmt ~context:"kernel body" kernel.kern_body with
  | Error _ as error -> error
  | Ok () ->
      let rec check_helpers = function
        | [] -> Ok ()
        | helper :: rest -> (
            match
              validate_stmt
                ~context:(Printf.sprintf "helper '%s'" helper.hf_name)
                helper.hf_body
            with
            | Error _ as error -> error
            | Ok () -> check_helpers rest)
      in
      check_helpers kernel.kern_funcs

let error_message ~kernel_name = function
  | Assigned_loop_variable {name; id; context} ->
      Printf.sprintf
        "kernel '%s' (%s): assignment to immutable loop variable '%s' (id %d)"
        kernel_name
        context
        name
        id
