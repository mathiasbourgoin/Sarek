
open Sarek_ir_types

type error =
  | Assigned_loop_variable of { name : string; id : int }

let error_message = function
  | Assigned_loop_variable {name; _} ->
      Printf.sprintf
        "cannot assign to immutable loop variable '%s'"
        name

let rec assigned_var = function
  | LVar v -> Some v
  | LRecordField (root, _) -> assigned_var root
  | LArrayElem _ | LArrayElemExpr _ -> None

let validate_stmt stmt =
  (* Some hand-built IR uses the default ID for several different variables,
     so retain the name alongside the primary ID. *)
  let shadows_binding binding active =
    List.filter (fun active_binding -> active_binding <> binding) active
  in
  let shadows_name name active =
    List.filter (fun (_, active_name) -> active_name <> name) active
  in
  let rec check active = function
    | SAssign (lv, _) -> (
        match assigned_var lv with
        | Some v when List.mem (v.var_id, v.var_name) active ->
            Some (Assigned_loop_variable {name = v.var_name; id = v.var_id})
        | _ -> None)
    | SSeq stmts ->
        first_error (List.map (check active) stmts)
    | SIf (_, then_stmt, else_stmt) ->
        first_error
          (check active then_stmt
           :: Option.to_list (Option.map (check active) else_stmt))
    | SWhile (_, body)
    | SPragma (_, body)
    | SBlock body ->
        check active body
    | SFor (v, _, _, _, body) ->
        let binding = (v.var_id, v.var_name) in
        check (binding :: shadows_binding binding active) body
    | SMatch (_, cases) ->
        first_error
          (List.map
             (fun (pattern, body) ->
               let active =
                 match pattern with
                 | PConstr (_, names) ->
                     List.fold_right shadows_name names active
                 | PWild -> active
               in
               check active body)
             cases)
    | SLet (v, _, body)
    | SLetMut (v, _, body) ->
        check (shadows_binding (v.var_id, v.var_name) active) body
    | SReturn _
    | SExpr _
    | SBarrier
    | SWarpBarrier
    | SMemFence
    | SCoopmat _
    | SEmpty
    | SNative _ ->
        None
  and first_error = function
    | [] -> None
    | Some error :: _ -> Some error
    | None :: rest -> first_error rest
  in
  match check [] stmt with
  | None -> Ok ()
  | Some error -> Error error

let validate_kernel kernel =
  match validate_stmt kernel.kern_body with
  | Error _ as error -> error
  | Ok () ->
      let rec check_helpers = function
        | [] -> Ok ()
        | helper :: rest -> (
            match validate_stmt helper.hf_body with
            | Error _ as error -> error
            | Ok () -> check_helpers rest)
      in
      check_helpers kernel.kern_funcs

let validate_kernel_exn kernel =
  match validate_kernel kernel with
  | Ok () -> ()
  | Error error -> invalid_arg (error_message error)
