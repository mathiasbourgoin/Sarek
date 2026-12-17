(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

open Ppxlib

type core_type_view =
  | CtConstr of Longident.t loc * core_type list
  | CtPoly of core_type
  | CtVar of string
  | CtArrow of arg_label * core_type * core_type
  | CtTuple of core_type list
  | CtLabelledTuple
  | CtOther

let core_type_view (d : core_type_desc) =
  match d with
  | Ptyp_constr (lid, args) -> CtConstr (lid, args)
  | Ptyp_poly (_, ct) -> CtPoly ct
  | Ptyp_var (name, _) -> CtVar name
  | Ptyp_arrow (label, t1, t2, _, _) -> CtArrow (label, t1, t2)
  | Ptyp_tuple ts ->
      if List.exists (fun (lbl, _) -> lbl <> None) ts then CtLabelledTuple
      else CtTuple (List.map snd ts)
  | _ -> CtOther

type pattern_view =
  | PatAny
  | PatVar of string
  | PatConstraint of pattern * core_type option
  | PatAlias of pattern
  | PatConstruct of Longident.t loc * (string loc list * pattern) option
  | PatTuple of (string option * pattern) list * bool
  | PatOther

let pattern_view (d : pattern_desc) =
  match d with
  | Ppat_any -> PatAny
  | Ppat_var {txt; _} -> PatVar txt
  | Ppat_constraint (p, ct, _) -> PatConstraint (p, ct)
  | Ppat_alias (p, _) -> PatAlias p
  | Ppat_construct (lid, payload) ->
      PatConstruct
        ( lid,
          Option.map
            (fun (binders, pat) -> (List.map fst binders, pat))
            payload )
  | Ppat_tuple (ps, closed) ->
      PatTuple (ps, closed = Asttypes.Open)
  | _ -> PatOther

let let_parts (d : expression_desc) =
  match d with
  | Pexp_let (mut, rec_flag, vbs, body) -> Some (mut, rec_flag, vbs, body)
  | _ -> None

let constraint_parts (d : expression_desc) =
  match d with
  | Pexp_constraint (e, ty, _) -> Some (e, ty)
  | _ -> None

let tuple_parts (d : expression_desc) =
  match d with
  | Pexp_tuple es -> Some es
  | _ -> None

let function_constraint (ct : function_constraint) = ct.ret_type_constraint

let param_newtype_loc (d : function_param_desc) =
  match d with
  | Pparam_newtype (s, _) -> Some s.loc
  | _ -> None

let constructor_args_view (args : constructor_arguments) =
  match args with
  | Pcstr_tuple args -> `Tuple (List.map (fun a -> a.pca_type) args)
  | Pcstr_record labels -> `Record labels

let type_kind_view = function
  | Ptype_abstract -> `Abstract
  | Ptype_record _ -> `Record
  | Ptype_variant _ -> `Variant
  | Ptype_open -> `Open
  | Ptype_record_unboxed_product _ -> `Other

let constructor_tuple ts =
  Pcstr_tuple
    (List.map
       (fun t ->
         {
           pca_modalities = [];
           pca_type = t;
           pca_loc = t.ptyp_loc;
         })
       ts)

let include_structure ~loc ~mod_ =
  {
    pstr_desc =
      Pstr_include
        {
          pincl_kind = Structure;
          pincl_mod = mod_;
          pincl_loc = loc;
          pincl_attributes = [];
        };
    pstr_loc = loc;
  }
