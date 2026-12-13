(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Sarek PPX - GPU kernel DSL for OCaml
 *
 * This module defines the immutable typing environment for name resolution
 * and type checking. Replaces the global mutable hashtables from the old
 * implementation.
 *
 * Supports let-polymorphism via type schemes for local function bindings.
 ******************************************************************************)

open Sarek_types
open Sarek_scheme
module StringMap = Map.Make (String)

(** Information about a variable *)
type var_info = {
  vi_type : typ;
  vi_mutable : bool;
  vi_is_param : bool;  (** Kernel parameter? *)
  vi_index : int;  (** For parameter ordering *)
  vi_is_vec : bool;  (** Is this a vector parameter? *)
}

(** Reference to an intrinsic function or constant.

    - IntrinsicRef: Reference to a stdlib module intrinsic. The module path
      allows the PPX to generate correct references for compile-time type
      checking. For example:
    - IntrinsicRef (["Sarek_stdlib"; "Float32"], "sin") ->
      Sarek_stdlib.Float32.sin
    - IntrinsicRef (["Sarek_stdlib"; "Int32"], "add_int32") ->
      Sarek_stdlib.Int32.add_int32

    - CorePrimitiveRef: Reference to a core GPU primitive defined in
      Sarek_core_primitives. These have compile-time semantic properties
      (variance, convergence, purity) that cannot be overridden by user code.
      Device implementations are still resolved via Sarek_registry at JIT time.

    This enables extensibility: user libraries can define their own intrinsics
    via %sarek_intrinsic and the PPX will reference them correctly. *)
type intrinsic_ref =
  | IntrinsicRef of string list * string  (** module_path, function_name *)
  | CorePrimitiveRef of string  (** Core primitive name *)

(** Get the qualified name of an intrinsic ref for debugging/printing *)
let intrinsic_ref_name = function
  | IntrinsicRef (path, name) -> String.concat "." (path @ [name])
  | CorePrimitiveRef name -> "@core:" ^ name

(** Get user-friendly display name for error messages (no core prefix) *)
let intrinsic_ref_display_name = function
  | IntrinsicRef (path, name) -> String.concat "." (path @ [name])
  | CorePrimitiveRef name -> name

(** Information about an intrinsic function. Device code is resolved at JIT time
    via Sarek_registry. *)
type intrinsic_fun_info = {
  intr_type : typ;
  intr_ref : intrinsic_ref;  (** Reference to stdlib module function *)
  intr_convergence : Sarek_core_primitives.convergence option;
      (** Convergence requirement. None means NoEffect. User libraries can
          specify ConvergencePoint or WarpConvergence. *)
}

(** Information about an intrinsic constant. Device code is resolved at JIT time
    via Sarek_registry. *)
type intrinsic_const_info = {
  const_type : typ;
  const_ref : intrinsic_ref;  (** Reference to intrinsic constant *)
}

(** Information about a custom type *)
type type_info =
  | TIRecord of {
      ti_name : string;
      ti_fields : (string * typ * bool) list;  (** name, type, mutable *)
    }
  | TIVariant of {
      ti_name : string;
      ti_constrs : (string * typ option) list;
          (** constructor name, optional arg type *)
    }

(** The typing environment - immutable *)
type t = {
  vars : var_info StringMap.t;
  types : type_info StringMap.t;
  intrinsic_funs : intrinsic_fun_info StringMap.t;
  intrinsic_consts : intrinsic_const_info StringMap.t;
  constructors : (string * typ option) StringMap.t;
      (** constr -> (type_name, arg_type) *)
  fields : (string * int * typ * bool) StringMap.t;
      (** field -> (type_name, index, type, mutable) *)
  current_level : int;  (** For let-polymorphism *)
  local_funs : (string * scheme) StringMap.t;
      (** Local function definitions with polymorphic schemes *)
  emitted : string StringMap.t;
      (** Source name -> the name the typed tree gives the binder in scope, for
          a binder renamed apart because its name was already bound (#640). A
          name absent here is emitted unchanged. *)
}

(** Empty environment *)
let empty =
  {
    vars = StringMap.empty;
    types = StringMap.empty;
    intrinsic_funs = StringMap.empty;
    intrinsic_consts = StringMap.empty;
    constructors = StringMap.empty;
    fields = StringMap.empty;
    current_level = 0;
    local_funs = StringMap.empty;
    emitted = StringMap.empty;
  }

(** Environment operations - all return new environments *)

(** Record the name [name]'s new binder is emitted under ([None]: [name]
    itself). *)
let set_emitted name emitted env =
  match emitted with
  | Some e when e <> name -> StringMap.add name e env.emitted
  | _ -> StringMap.remove name env.emitted

(** Variables and local functions share one scope (#640): a binder hides
    whichever earlier binder of the same name, variable or function, so the
    innermost one wins whatever the order of definition. [emitted] is the name
    the typed tree binds it under (see {!emitted_name}). *)
let add_var ?emitted name info env =
  {
    env with
    vars = StringMap.add name info env.vars;
    local_funs = StringMap.remove name env.local_funs;
    emitted = set_emitted name emitted env;
  }

let add_type name info env =
  match info with
  | TIRecord {ti_fields; ti_name; _} ->
      let env = {env with types = StringMap.add name info env.types} in
      (* Also add field mappings *)
      let _, fields =
        List.fold_left
          (fun (idx, fields) (fname, ftyp, fmut) ->
            (idx + 1, StringMap.add fname (ti_name, idx, ftyp, fmut) fields))
          (0, env.fields)
          ti_fields
      in
      {env with fields}
  | TIVariant {ti_constrs; ti_name; _} ->
      let env = {env with types = StringMap.add name info env.types} in
      (* Also add constructor mappings *)
      let constrs =
        List.fold_left
          (fun constrs (cname, carg) ->
            StringMap.add cname (ti_name, carg) constrs)
          env.constructors
          ti_constrs
      in
      {env with constructors = constrs}

let add_intrinsic_fun name info env =
  {env with intrinsic_funs = StringMap.add name info env.intrinsic_funs}

let add_intrinsic_const name info env =
  {env with intrinsic_consts = StringMap.add name info env.intrinsic_consts}

(** A kernel-local or [[@sarek.module]] function. If [name] is also a refused
    intrinsic ({!Sarek_unlowered.table}), the user's function shadows it: name
    resolution consults intrinsics before local functions, so without this a
    helper called [warp_size] would resolve to the refused intrinsic and be
    refused, or worse, silently call it. Only refused names are shadowed here;
    other names keep their existing resolution order. *)
let add_local_fun ?emitted name scheme env =
  let is_refused_name = Sarek_unlowered.is_refused_name name in
  let env =
    if is_refused_name then
      {
        env with
        intrinsic_funs = StringMap.remove name env.intrinsic_funs;
        intrinsic_consts = StringMap.remove name env.intrinsic_consts;
      }
    else env
  in
  {
    env with
    local_funs = StringMap.add name (name, scheme) env.local_funs;
    vars = StringMap.remove name env.vars;
    emitted = set_emitted name emitted env;
  }

(** The name the typed tree gives the variable or local function [name] in
    scope. *)
let emitted_name name env =
  Option.value ~default:name (StringMap.find_opt name env.emitted)

(** Is [name] the emitted name of a variable or local function in scope? *)
let binds_emitted name env =
  let unrenamed m =
    StringMap.mem name m && not (StringMap.mem name env.emitted)
  in
  unrenamed env.vars || unrenamed env.local_funs
  || StringMap.exists (fun _ e -> e = name) env.emitted

let find_var name env = StringMap.find_opt name env.vars

let find_type name env = StringMap.find_opt name env.types

let find_intrinsic_fun name env = StringMap.find_opt name env.intrinsic_funs

let find_intrinsic_const name env = StringMap.find_opt name env.intrinsic_consts

let find_constructor name env = StringMap.find_opt name env.constructors

let find_field name env = StringMap.find_opt name env.fields

let find_local_fun name env = StringMap.find_opt name env.local_funs

(** Scope management *)
let enter_level env = {env with current_level = env.current_level + 1}

let exit_level env = {env with current_level = max 0 (env.current_level - 1)}

(** Get the short module name from a module path. E.g.,
    ["Sarek_stdlib"; "Float32"] -> "Float32" *)
let short_module_name = function [] -> "" | path -> List.hd (List.rev path)

(** Open a module: bring its bindings into scope under short names. E.g.,
    open_module ["Float32"] brings Float32.sin -> sin

    Also handles legacy aliases:
    - Std -> Gpu (backward compatibility) *)
let open_module (path : string list) env =
  (* Handle legacy module aliases for backward compatibility *)
  let module_name =
    match short_module_name path with
    | "Std" -> "Gpu" (* Std was the old name for GPU intrinsics *)
    | "Math" -> "Float32" (* Math.Float32 -> just Float32 *)
    | name -> name
  in
  if module_name = "" then env
  else
    (* Find all intrinsics in this module and add under short names.
       IMPORTANT: Preserve convergence from existing core primitive entries
       when they exist - stdlib intrinsics provide device implementations
       but core primitives define the convergence requirements. *)
    let prefix = module_name ^ "." in
    let env =
      StringMap.fold
        (fun name info env ->
          if
            String.length name > String.length prefix
            && String.sub name 0 (String.length prefix) = prefix
          then
            let short_name =
              String.sub
                name
                (String.length prefix)
                (String.length name - String.length prefix)
            in
            (* Check if there's an existing core primitive entry.
               Core primitives define the canonical type and convergence.
               Stdlib intrinsics just provide device implementations.

               IMPORTANT: Only preserve type from CorePrimitiveRef. When
               shadowing another IntrinsicRef (e.g., Float64 shadowing
               Float32), the new module's type takes precedence; a convergence
               class already recorded under the name is kept in both cases. *)
            let info =
              match StringMap.find_opt short_name env.intrinsic_funs with
              | Some existing -> (
                  match existing.intr_ref with
                  | CorePrimitiveRef _ ->
                      (* Core primitive: preserve type and convergence,
                         only update reference to use stdlib implementation. *)
                      {
                        intr_type = existing.intr_type;
                        intr_ref = info.intr_ref;
                        intr_convergence =
                          (if existing.intr_convergence <> None then
                             existing.intr_convergence
                           else info.intr_convergence);
                      }
                  | IntrinsicRef _ ->
                      (* Another stdlib intrinsic: the new module's type and
                         reference win, but a convergence requirement already
                         recorded under this name is kept. [with_stdlib]
                         auto-opens Gpu, so an explicit [let open Std in]
                         lands here for every Gpu name, and the registry entry
                         carries no convergence: replacing the old info
                         outright dropped [block_barrier]'s requirement and
                         disabled the divergence check (#447). *)
                      {
                        info with
                        intr_convergence =
                          (if info.intr_convergence <> None then
                             info.intr_convergence
                           else existing.intr_convergence);
                      })
              | None -> info
            in
            add_intrinsic_fun short_name info env
          else env)
        env.intrinsic_funs
        env
    in
    StringMap.fold
      (fun name info env ->
        if
          String.length name > String.length prefix
          && String.sub name 0 (String.length prefix) = prefix
        then
          let short_name =
            String.sub
              name
              (String.length prefix)
              (String.length name - String.length prefix)
          in
          add_intrinsic_const short_name info env
        else env)
      env.intrinsic_consts
      env

(** Create standard library environment from core primitives and the PPX
    registry.

    Step 1: Add all core primitives from Sarek_core_primitives. These have
    compile-time semantic properties (variance, convergence, purity) that the
    PPX uses for analysis. Core primitives use CorePrimitiveRef.

    Step 2: Add library intrinsics from Sarek_ppx_registry. These may shadow
    core primitives if they have the same name (which provides device
    implementations). Library intrinsics use IntrinsicRef.

    Intrinsics are registered under module-qualified names (e.g., "Float32.sin")
    to avoid ambiguity between Float32.sqrt and Float64.sqrt. Use `open_module`
    to bring a module's bindings into scope under short names.

    IMPORTANT: The caller must ensure stdlib modules are initialized before
    calling this function (e.g., via Sarek_stdlib.force_init()). This is done in
    Sarek_ppx.ml to avoid circular dependencies. *)
let with_stdlib env =
  (* Step 1: Add all core primitives first.
     These provide semantic properties (variance, convergence, purity)
     that the PPX needs for compile-time analysis. *)
  let env =
    List.fold_left
      (fun env (prim : Sarek_core_primitives.primitive) ->
        let ref = CorePrimitiveRef prim.name in
        match prim.typ with
        | TFun _ ->
            let convergence =
              if prim.convergence = Sarek_core_primitives.NoEffect then None
              else Some prim.convergence
            in
            let info =
              {
                intr_type = prim.typ;
                intr_ref = ref;
                intr_convergence = convergence;
              }
            in
            add_intrinsic_fun prim.name info env
        | _ ->
            let info = {const_type = prim.typ; const_ref = ref} in
            add_intrinsic_const prim.name info env)
      env
      Sarek_core_primitives.primitives
  in

  (* Step 1b: the warp primitives resolve in their qualified spellings too
     ([Gpu.warp_shuffle], [Std.lane_id]). They are core primitives with typing
     rules the [%sarek_intrinsic] registry cannot express (the shuffles are
     overloaded on the value type), so they are not declared in Sarek_stdlib.Gpu
     and are aliased here. *)
  let env =
    List.fold_left
      (fun env name ->
        match Sarek_core_primitives.find name with
        | None -> env
        | Some prim ->
            let qualified_names = ["Gpu." ^ name; "Std." ^ name] in
            List.fold_left
              (fun env qualified ->
                match prim.typ with
                | TFun _ ->
                    add_intrinsic_fun
                      qualified
                      {
                        intr_type = prim.typ;
                        intr_ref = CorePrimitiveRef name;
                        intr_convergence =
                          (if prim.convergence = Sarek_core_primitives.NoEffect
                           then None
                           else Some prim.convergence);
                      }
                      env
                | _ ->
                    add_intrinsic_const
                      qualified
                      {const_type = prim.typ; const_ref = CorePrimitiveRef name}
                      env)
              env
              qualified_names)
      env
      Sarek_core_primitives.qualified_aliases
  in

  (* Step 2: Import all intrinsics from the PPX registry.
     These provide device implementations and may shadow core primitives. *)
  let intrinsics = Sarek_ppx_registry.all_intrinsics () in

  (* Add each intrinsic to the environment under module-qualified name.
     E.g., "Float32.sin" not just "sin". This avoids Float32/Float64 conflicts.
     Intrinsics with function types (TFun) go into intrinsic_funs.
     Intrinsics with non-function types (constants like thread_idx_x) go into
     intrinsic_consts. *)
  let env =
    List.fold_left
      (fun env (info : Sarek_ppx_registry.intrinsic_info) ->
        let ref = IntrinsicRef (info.ii_module, info.ii_name) in
        (* Use module-qualified name: e.g., "Float32.sin" *)
        let module_name = short_module_name info.ii_module in
        let qualified_name =
          if module_name = "" then info.ii_name
          else module_name ^ "." ^ info.ii_name
        in
        match info.ii_type with
        | TFun _ ->
            (* It's a function - register under qualified name *)
            let fun_info =
              {
                intr_type = info.ii_type;
                intr_ref = ref;
                (* The registry carries no convergence class; the core
                   primitive of the same name does. Without it the qualified
                   spelling [Gpu.block_barrier ()] escapes the divergence check
                   and the native barrier detection (#447). *)
                intr_convergence =
                  (match Sarek_core_primitives.find info.ii_name with
                  | Some p when p.convergence <> Sarek_core_primitives.NoEffect
                    ->
                      Some p.convergence
                  | _ -> None);
              }
            in
            add_intrinsic_fun qualified_name fun_info env
        | _ ->
            (* It's a constant - register under qualified name *)
            let const_info = {const_type = info.ii_type; const_ref = ref} in
            add_intrinsic_const qualified_name const_info env)
      env
      intrinsics
  in
  (* Auto-open core modules - their intrinsics are fundamental
     and should be available without explicit qualification *)
  let env = open_module ["Gpu"] env in
  (* Also auto-open Float32 for backward compatibility - math functions like
     sqrt, sin, etc. were available at top level in the old system *)
  open_module ["Float32"] env

(** Lookup that checks all namespaces for an identifier *)
type lookup_result =
  | LVar of var_info
  | LIntrinsicConst of intrinsic_const_info
  | LIntrinsicFun of intrinsic_fun_info
  | LConstructor of string * typ option  (** type_name, arg_type *)
  | LLocalFun of string * scheme  (** name and type scheme (for polymorphism) *)
  | LNotFound

let lookup name env =
  match find_var name env with
  | Some info -> LVar info
  | None -> (
      match find_intrinsic_const name env with
      | Some info -> LIntrinsicConst info
      | None -> (
          match find_intrinsic_fun name env with
          | Some info -> LIntrinsicFun info
          | None -> (
              match find_constructor name env with
              | Some (type_name, arg_type) -> LConstructor (type_name, arg_type)
              | None -> (
                  match find_local_fun name env with
                  | Some (_name, scheme) -> LLocalFun (name, scheme)
                  | None -> LNotFound))))

(** For a qualified name [M.f], the qualified names the environment binds under
    the same prefix [M.], sorted (used to suggest a fix for a typo or a module
    whose intrinsics are only partly linked). [[]] for an unqualified name. *)
let known_names_in_module_of name env =
  match String.rindex_opt name '.' with
  | None -> []
  | Some i ->
      let prefix = String.sub name 0 (i + 1) in
      let plen = String.length prefix in
      let has_prefix k =
        String.length k > plen && String.equal (String.sub k 0 plen) prefix
      in
      let collect m acc =
        StringMap.fold
          (fun k _ acc -> if has_prefix k then k :: acc else acc)
          m
          acc
      in
      [] |> collect env.intrinsic_funs
      |> collect env.intrinsic_consts
      |> collect env.local_funs
      |> List.sort_uniq String.compare

(** Debug: print environment contents *)
let pp_env fmt env =
  Format.fprintf fmt "Variables:@." ;
  StringMap.iter
    (fun name info ->
      Format.fprintf
        fmt
        "  %s : %a (param=%b, idx=%d)@."
        name
        pp_typ
        info.vi_type
        info.vi_is_param
        info.vi_index)
    env.vars ;
  Format.fprintf fmt "Intrinsic constants:@." ;
  StringMap.iter
    (fun name info ->
      Format.fprintf
        fmt
        "  %s : %a (ref=%s)@."
        name
        pp_typ
        info.const_type
        (intrinsic_ref_name info.const_ref))
    env.intrinsic_consts ;
  Format.fprintf fmt "Intrinsic functions:@." ;
  StringMap.iter
    (fun name info ->
      Format.fprintf
        fmt
        "  %s : %a (ref=%s)@."
        name
        pp_typ
        info.intr_type
        (intrinsic_ref_name info.intr_ref))
    env.intrinsic_funs
