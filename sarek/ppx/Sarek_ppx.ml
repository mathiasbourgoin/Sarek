(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(******************************************************************************
 * Sarek PPX - GPU kernel DSL for OCaml
 *
 * This is the PPX entry point. It registers the [%kernel ...] extension
 * and orchestrates parsing, type checking, lowering, and code generation.
 *
 * Type and intrinsic information comes from:
 * 1. Sarek_env.with_stdlib - hardcoded core types and intrinsics
 * 2. [@@sarek.type] attributes - user-defined record/variant types
 * 3. Runtime Sarek_registry - populated by %sarek_intrinsic at load time
 ******************************************************************************)

open Ppxlib

(* Force stdlib module initialization to populate the PPX registry.
   This must happen before any kernel expansion uses Sarek_env.with_stdlib(). *)
let () = Sarek_stdlib.force_init ()

(* Force Float64 module initialization to populate the PPX registry.
   Float64 is in a separate library (sarek.float64) for devices that support it.
   The PPX knows about Float64 intrinsics, but runtime code only links if needed. *)
let () = ignore Sarek_float64.Float64.sin

(* Registry of types declared in the current compilation unit via [@@sarek.type] *)
let registered_types : Sarek_ast.type_decl list ref = ref []

(* Registry of module items declared in the current compilation unit *)
let registered_mods : Sarek_ast.module_item list ref = ref []

let tdecl_key = function
  | Sarek_ast.Type_record {tdecl_name; tdecl_module; _}
  | Sarek_ast.Type_variant {tdecl_name; tdecl_module; _} -> (
      match tdecl_module with
      | Some m -> m ^ "." ^ tdecl_name
      | None -> tdecl_name)

let dedup_tdecls decls =
  let module S = Set.Make (String) in
  let _, revs =
    List.fold_left
      (fun (seen, acc) d ->
        let key = tdecl_key d in
        if S.mem key seen then (seen, acc) else (S.add key seen, d :: acc))
      (S.empty, [])
      decls
  in
  List.rev revs

let dedup_mods mods =
  let module S = Set.Make (String) in
  let _, revs =
    List.fold_left
      (fun (seen, acc) m ->
        let key =
          match m with
          | Sarek_ast.MConst (n, _, _) | Sarek_ast.MFun (n, _, _, _) -> n
        in
        if S.mem key seen then (seen, acc) else (S.add key seen, m :: acc))
      (S.empty, [])
      mods
  in
  List.rev revs

let rec flatten_longident = function
  | Lident s -> [s]
  | Ldot (li, s) -> flatten_longident li @ [s]
  | Lapply _ -> []

let custom_descriptor_expr_of_lid ~loc lid =
  match List.rev (flatten_longident lid) with
  | name :: modules ->
      let modules = List.rev modules in
      let ident =
        match modules with
        | [] -> Lident (name ^ "_custom")
        | first :: rest ->
            List.fold_left
              (fun acc m -> Ldot (acc, m))
              (Lident first)
              (rest @ [name ^ "_custom"])
      in
      Ast_builder.Default.pexp_ident ~loc {txt = ident; loc}
  | [] -> Ast_builder.Default.evar ~loc "unknown_custom"

(** Interpreter value-model converters, shared by the record and variant helper
    generators ([generate_interp_helpers]).

    [value_to_ocaml]: extract the OCaml scalar / nested-custom value of type
    [ct] from a runtime [value] expression (used by record [from_values] field
    converters and variant [from_value] payload reconstruction).

    [value_from_ocaml]: wrap an OCaml scalar / nested-custom value of type [ct]
    into the corresponding runtime [value] (used by record [to_values]/
    [get_field] and variant [to_value]).

    A nested custom type (record OR variant) is delegated to its registered
    helper via [lookup_typed <ct>_custom.type_id]; the [value_to_ocaml] nested
    arm accepts BOTH [VRecord] and [VVariant] — a variant-typed field is no
    longer rejected with "expected record" (the L14-S2 PR #251 break). [what]
    names the field/argument for error messages. *)
let value_to_ocaml ~loc ~(what : string) (ct : core_type)
    (value_expr : expression) : expression =
  let estr s = Ast_builder.Default.estring ~loc s in
  match ct.ptyp_desc with
  | Ptyp_constr ({txt = Lident ("float32" | "float"); _}, _) ->
      [%expr
        match [%e value_expr] with
        | Sarek.Sarek_value.VFloat32 f -> f
        | Sarek.Sarek_value.VFloat64 f -> f
        | _ -> failwith [%e estr (what ^ " expected float32, got wrong type")]]
  | Ptyp_constr ({txt = Lident "float64"; _}, _) ->
      [%expr
        match [%e value_expr] with
        | Sarek.Sarek_value.VFloat64 f -> f
        | Sarek.Sarek_value.VFloat32 f -> f
        | _ -> failwith [%e estr (what ^ " expected float64, got wrong type")]]
  | Ptyp_constr ({txt = Lident "int32"; _}, _) ->
      [%expr
        match [%e value_expr] with
        | Sarek.Sarek_value.VInt32 n -> n
        | _ -> failwith [%e estr (what ^ " expected int32, got wrong type")]]
  | Ptyp_constr ({txt = Lident "int"; _}, _) ->
      (* Bare [int] fields are 4-byte on the host ABI and carried through the
         VInt32 value model; convert the int32 payload back to a native int. *)
      [%expr
        match [%e value_expr] with
        | Sarek.Sarek_value.VInt32 n -> Int32.to_int n
        | _ -> failwith [%e estr (what ^ " expected int, got wrong type")]]
  | Ptyp_constr ({txt = Lident "int64"; _}, _) ->
      [%expr
        match [%e value_expr] with
        | Sarek.Sarek_value.VInt64 n -> n
        | _ -> failwith [%e estr (what ^ " expected int64, got wrong type")]]
  | Ptyp_constr ({txt = Lident "bool"; _}, _) ->
      [%expr
        match [%e value_expr] with
        | Sarek.Sarek_value.VBool b -> b
        | _ -> failwith [%e estr (what ^ " expected bool")]]
  | Ptyp_constr ({txt; _}, _) ->
      let custom_type = String.concat "." (flatten_longident txt) in
      let custom_expr = custom_descriptor_expr_of_lid ~loc txt in
      [%expr
        match [%e value_expr] with
        | (Sarek.Sarek_value.VRecord _ | Sarek.Sarek_value.VVariant _) as nested
          -> (
            match
              Sarek.Sarek_type_helpers.lookup_typed
                [%e custom_expr].Spoc_core.Vector.type_id
            with
            | Some (module H) -> H.from_value nested
            | None ->
                failwith [%e estr ("No helper for nested type " ^ custom_type)])
        | _ -> failwith [%e estr (what ^ " expected record or variant")]]
  | _ -> [%expr failwith [%e estr ("Unsupported field type: " ^ what)]]

let value_from_ocaml ~loc ~(what : string) (ct : core_type)
    (ocaml_expr : expression) : expression =
  let estr s = Ast_builder.Default.estring ~loc s in
  match ct.ptyp_desc with
  | Ptyp_constr ({txt = Lident ("float32" | "float"); _}, _) ->
      [%expr Sarek.Sarek_value.VFloat32 [%e ocaml_expr]]
  | Ptyp_constr ({txt = Lident "float64"; _}, _) ->
      [%expr Sarek.Sarek_value.VFloat64 [%e ocaml_expr]]
  | Ptyp_constr ({txt = Lident "int32"; _}, _) ->
      [%expr Sarek.Sarek_value.VInt32 [%e ocaml_expr]]
  | Ptyp_constr ({txt = Lident "int"; _}, _) ->
      (* Bare [int] field: wrap the native int as VInt32 (host ABI is 4-byte). *)
      [%expr Sarek.Sarek_value.VInt32 (Int32.of_int [%e ocaml_expr])]
  | Ptyp_constr ({txt = Lident "int64"; _}, _) ->
      [%expr Sarek.Sarek_value.VInt64 [%e ocaml_expr]]
  | Ptyp_constr ({txt = Lident "bool"; _}, _) ->
      [%expr Sarek.Sarek_value.VBool [%e ocaml_expr]]
  | Ptyp_constr ({txt; _}, _) ->
      let custom_type = String.concat "." (flatten_longident txt) in
      let custom_expr = custom_descriptor_expr_of_lid ~loc txt in
      [%expr
        match
          Sarek.Sarek_type_helpers.lookup_typed
            [%e custom_expr].Spoc_core.Vector.type_id
        with
        | Some (module H) -> H.to_value [%e ocaml_expr]
        | None -> failwith [%e estr ("No helper for type " ^ custom_type)]]
  | _ -> [%expr failwith [%e estr ("Unsupported field type: " ^ what)]]

let rec core_type_to_sarek_type_expr ~loc (ct : core_type) =
  match Sarek_ppx_compat.core_type_view ct.ptyp_desc with
  | CtConstr ({txt; _}, args) ->
      let name = String.concat "." (flatten_longident txt) in
      let args = List.map (core_type_to_sarek_type_expr ~loc) args in
      Sarek_ast.TEConstr (name, args)
  | CtVar v -> Sarek_ast.TEVar v
  | CtArrow (_, a, b) ->
      Sarek_ast.TEArrow
        ( core_type_to_sarek_type_expr ~loc a,
          core_type_to_sarek_type_expr ~loc b )
  | CtTuple l ->
      Sarek_ast.TETuple (List.map (core_type_to_sarek_type_expr ~loc) l)
  | CtLabelledTuple ->
      Location.raise_errorf
        ~loc
        "Labelled tuple types are not supported in [@@@@sarek.type]"
  | _ ->
      Location.raise_errorf
        ~loc
        "Unsupported type expression in [@@@@sarek.type]"

let module_name_of_loc loc =
  let file = loc.loc_start.pos_fname in
  let base = Filename.(remove_extension (basename file)) in
  String.capitalize_ascii base

(* Registry of known type sizes, populated during PPX processing.
   This allows nested types to look up sizes of previously processed types. *)
let type_size_registry : (string, int) Hashtbl.t = Hashtbl.create 16

(* Registry of known type alignments, populated alongside type_size_registry so
   nested aggregate fields can be placed on their natural boundary (L8). *)
let type_align_registry : (string, int) Hashtbl.t = Hashtbl.create 16

(* Round [off] up to the next multiple of [a] (C-ABI padding rule). [a] is a
   positive power of two (4 or 8) here; [a <= 1] is the identity. *)
let align_up off a = if a <= 1 then off else (off + a - 1) / a * a

(* Get size of a type, checking registry for custom types.

   Unknown or non-simple field types are a HARD ERROR, not a silent 4-byte
   default: these sizes feed the aligned host ABI (L8), and a wrong
   size/alignment silently desynchronizes host bytes from the device layout
   (audit finding M6). *)
let get_type_size_from_core_type (ct : core_type) : int =
  match ct.ptyp_desc with
  | Ptyp_constr ({txt = Lident "int32"; _}, _) -> 4
  | Ptyp_constr ({txt = Lident "int64"; _}, _) -> 8
  | Ptyp_constr ({txt = Lident "float32"; _}, _) -> 4
  | Ptyp_constr ({txt = Lident "float"; _}, _) -> 4 (* GPU float32 *)
  | Ptyp_constr ({txt = Lident "float64"; _}, _) -> 8
  | Ptyp_constr ({txt = Lident "int"; _}, _) -> 4
  | Ptyp_constr ({txt = Lident "bool"; _}, _) -> 4
  | Ptyp_constr ({txt = Lident "unit"; _}, _) -> 4
  | Ptyp_constr ({txt = Lident type_name; _}, _) -> (
      (* Check if it's a known custom type *)
      try Hashtbl.find type_size_registry type_name
      with Not_found ->
        Location.raise_errorf
          ~loc:ct.ptyp_loc
          "sarek: unknown size for field type '%s' - if '%s' is a record or a \
           variant, declare it with [@@@@sarek.type]; if it is an alias, use \
           the aliased type directly (an alias cannot carry [@@@@sarek.type]). \
           A silent default would corrupt the host/device layout."
          type_name
          type_name)
  | _ ->
      Location.raise_errorf
        ~loc:ct.ptyp_loc
        "sarek: unsupported field type in a GPU record/variant - only scalar \
         types and record/variant types declared with [@@@@sarek.type] are \
         supported here"

(* Natural alignment of a field type, mirroring Sarek_ir_layout.elttype_align:
   4 for 32-bit scalars, 8 for int64/float64, and the registered alignment for a
   nested custom aggregate. *)
let get_type_align_from_core_type (ct : core_type) : int =
  match ct.ptyp_desc with
  | Ptyp_constr ({txt = Lident "int32"; _}, _) -> 4
  | Ptyp_constr ({txt = Lident "int64"; _}, _) -> 8
  | Ptyp_constr ({txt = Lident "float32"; _}, _) -> 4
  | Ptyp_constr ({txt = Lident "float"; _}, _) -> 4 (* GPU float32 *)
  | Ptyp_constr ({txt = Lident "float64"; _}, _) -> 8
  | Ptyp_constr ({txt = Lident "int"; _}, _) -> 4
  | Ptyp_constr ({txt = Lident "bool"; _}, _) -> 4
  | Ptyp_constr ({txt = Lident "unit"; _}, _) -> 4
  | Ptyp_constr ({txt = Lident type_name; _}, _) -> (
      try Hashtbl.find type_align_registry type_name
      with Not_found ->
        Location.raise_errorf
          ~loc:ct.ptyp_loc
          "sarek: unknown alignment for field type '%s' - if '%s' is a record \
           or a variant, declare it with [@@@@sarek.type]; if it is an alias, \
           use the aliased type directly (an alias cannot carry \
           [@@@@sarek.type]). A silent default would corrupt the host/device \
           layout."
          type_name
          type_name)
  | _ ->
      Location.raise_errorf
        ~loc:ct.ptyp_loc
        "sarek: unsupported field type in a GPU record/variant - only scalar \
         types and record/variant types declared with [@@@@sarek.type] are \
         supported here"

(* Aligned immediate-field offset table for a record: each field placed at the
   next offset satisfying its natural alignment. Returns (name, offset, type)
   in declaration order together with the end offset (before trailing pad) and
   the struct's maximum member alignment. Single source of the aligned record
   rule for the host PPX (mirrors Sarek_ir_layout.flatten_fields). *)
let aligned_record_offsets (labels : label_declaration list) =
  let fields, running, maxalign =
    List.fold_left
      (fun (acc, running, maxalign) ld ->
        let a = get_type_align_from_core_type ld.pld_type in
        let off = align_up running a in
        ( (ld.pld_name.txt, off, ld.pld_type) :: acc,
          off + get_type_size_from_core_type ld.pld_type,
          max maxalign a ))
      ([], 0, 1)
      labels
  in
  (List.rev fields, running, maxalign)

(* Aligned total size of a record type: end offset padded to the struct's max
   member alignment. *)
let calc_type_size_early (labels : label_declaration list) : int =
  let _, running, maxalign = aligned_record_offsets labels in
  align_up running maxalign

(* Alignment of one variant constructor's payload (max over its args). *)
let variant_payload_align (cd : constructor_declaration) : int =
  match Sarek_ppx_compat.constructor_args_view cd.pcd_args with
  | `Tuple [] -> 1
  | `Tuple cts ->
      List.fold_left
        (fun m ct -> max m (get_type_align_from_core_type ct))
        1
        cts
  | `Record _ -> 1

(* Aligned (padded) payload size of one variant constructor — its C union member
   size: args laid out from 0 on their natural boundaries, padded to the
   payload's own alignment. *)
let variant_payload_byte_size (cd : constructor_declaration) : int =
  match Sarek_ppx_compat.constructor_args_view cd.pcd_args with
  | `Tuple [] -> 0
  | `Tuple cts ->
      let running, maxalign =
        List.fold_left
          (fun (off, ma) ct ->
            let a = get_type_align_from_core_type ct in
            (align_up off a + get_type_size_from_core_type ct, max ma a))
          (0, 1)
          cts
      in
      align_up running maxalign
  | `Record _ -> 0 (* TODO: support inline records *)

(* Payload region offset for a variant: max(4, max payload-member alignment)
   over all constructors (mirrors Sarek_ir_layout variant_layout). *)
let variant_payload_offset (constrs : constructor_declaration list) : int =
  List.fold_left (fun m cd -> max m (variant_payload_align cd)) 4 constrs

(* Aligned total size of a variant: round_up(payload_offset + max payload,
   payload_align). *)
let calc_variant_size (constrs : constructor_declaration list) : int =
  let payload_off = variant_payload_offset constrs in
  let max_payload =
    List.fold_left max 0 (List.map variant_payload_byte_size constrs)
  in
  align_up (payload_off + max_payload) payload_off

(* Compute type size and register it in the registry for nested type lookup. *)
let register_type_size (td : type_declaration) =
  let type_name = td.ptype_name.txt in
  let align =
    match td.ptype_kind with
    | Ptype_record labels ->
        let _, _, maxalign = aligned_record_offsets labels in
        maxalign
    | Ptype_variant constrs -> variant_payload_offset constrs
    | _ -> 4
  in
  Hashtbl.replace type_align_registry type_name align ;
  let size =
    match td.ptype_kind with
    | Ptype_record labels -> calc_type_size_early labels
    | Ptype_variant constrs -> calc_variant_size constrs
    | _ -> 4
  in
  Hashtbl.replace type_size_registry type_name size

let register_sarek_type_decl ~loc (td : type_declaration) =
  (* Register type size first so nested types can look it up *)
  register_type_size td ;
  let tdecl =
    match td.ptype_kind with
    | Ptype_record labels ->
        let fields =
          List.map
            (fun ld ->
              ( ld.pld_name.txt,
                ld.pld_mutable = Mutable,
                core_type_to_sarek_type_expr ~loc ld.pld_type ))
            labels
        in
        Sarek_ast.Type_record
          {
            tdecl_name = td.ptype_name.txt;
            tdecl_module = Some (module_name_of_loc loc);
            tdecl_fields = fields;
            tdecl_loc = Sarek_ast.loc_of_ppxlib loc;
          }
    | Ptype_variant constrs ->
        let cons =
          List.map
            (fun cd ->
              match Sarek_ppx_compat.constructor_args_view cd.pcd_args with
              | `Tuple [] -> (cd.pcd_name.txt, None)
              | `Tuple [ct] ->
                  (cd.pcd_name.txt, Some (core_type_to_sarek_type_expr ~loc ct))
              | `Tuple cts ->
                  let args = List.map (core_type_to_sarek_type_expr ~loc) cts in
                  (cd.pcd_name.txt, Some (Sarek_ast.TETuple args))
              | `Record _ ->
                  Location.raise_errorf
                    ~loc
                    "Inline records not supported in [@@@@sarek.type]")
            constrs
        in
        Sarek_ast.Type_variant
          {
            tdecl_name = td.ptype_name.txt;
            tdecl_module = Some (module_name_of_loc loc);
            tdecl_constructors = cons;
            tdecl_loc = Sarek_ast.loc_of_ppxlib loc;
          }
    | _ ->
        Location.raise_errorf
          ~loc
          "Only record or variant types can be used with [@@@@sarek.type]"
  in
  registered_types := tdecl :: !registered_types ;
  ()

let register_sarek_module_item ~loc:_ item =
  (if Sarek_debug.enabled then
     match item with
     | Sarek_ast.MFun (name, _, _, _) ->
         Format.eprintf "Sarek PPX: register module fun %s@." name
     | Sarek_ast.MConst (name, _, _) ->
         Format.eprintf "Sarek PPX: register module const %s@." name) ;
  registered_mods := item :: !registered_mods

(** Turn a [Sarek_parse.Parse_error_exn] into a located PPX diagnostic. This is
    the one conversion: the [%kernel] handler and the [@sarek.module] impl pass
    call it, and the scan of the file being compiled re-raises the exception to
    the former, so a refusal reaches the user with its own message and location
    (issue #391). *)
let raise_parse_error msg loc =
  Location.raise_errorf ~loc "Sarek parse error: %s" msg

(** Scan a single .ml file for [@@sarek.type] and [@sarek.module] declarations
    and register them as a side effect (see [register_sarek_type_decl],
    [register_sarek_module_item]).

    This is a best-effort scan of a file that may be *different* from the one
    currently being compiled (e.g. a co-located file scanned implicitly by
    [expand_kernel], or an explicit [%sarek_include] target) - a failure here
    (unreadable file, parse error, or a downstream registration error triggered
    by malformed [@sarek.*] content in the scanned file) must not silently
    vanish, but it also must not abort compilation of the file that triggered
    the scan. The whole scan (read + parse + per-declaration registration) is
    wrapped in one handler on purpose: every exception it can raise originates
    from processing the *scanned* file's content, so a malformed registration
    deep inside a well-parsed file is exactly as much "this file's problem" as a
    read or parse failure - narrowing the try to only the read/parse steps would
    just move the same silent swallow one level down instead of fixing it.

    On failure, prints a diagnostic naming the scanned file and the exception to
    stderr via [Printf.eprintf] and returns [Some diagnostic] (the returned
    value lets callers/tests inspect the exact message; the printed side effect
    is what makes the failure visible during a real build). Returns [None] on
    success.

    Mechanism choice: an [@ocaml.ppwarning] attribute (surfaced as OCaml warning
    22) was tried first and rejected - this project's dune default ("dev")
    profile promotes warning 22 to a hard error (dune's default warning flags
    treat warnings 5 through 28 as fatal), so attaching it here would turn "a
    sibling file failed to scan" into a build failure for the *current* file,
    which is exactly the "compilation must still succeed" property this fix is
    required to preserve. A ppxlib driver-level diagnostic reduces to the same
    ppwarning-attribute mechanism under the hood (see [Ppxlib.Driver]'s own
    lint-error-to-attribute conversion) and has the same fatality problem. Plain
    stderr output has no interaction with the warning/error machinery, so it is
    the only one of the three ranked options that is testable while satisfying
    "the build succeeds".

    One exception to "never raises": with [~reraise_parse_errors:true] a
    [Sarek_parse.Parse_error_exn], or an already-located [Location.Error] (the
    refusals of a malformed [@sarek.module] binding: no variable name, a
    pattern-matching function, a constant without a type annotation; or of a
    [@@sarek.type] declaration [register_sarek_type_decl] rejects), is re-raised
    instead of reported. That is for scanning the file being compiled, where the
    [@sarek.module] declaration the user just wrote is refused and swallowing it
    only moves the failure to an unrelated "Unbound variable" at the use site
    (issue #391). The callers scanning another file keep the default and never
    raise. *)
let scan_file_for_sarek_types ?(reraise_parse_errors = false) path :
    string option =
  try
    let ic = open_in path in
    (* close_in must run whether or not Parse.implementation raises: this
       function's whole purpose is to handle malformed files gracefully, so the
       parse-failure path is expected and must not leak the descriptor. *)
    let st =
      Fun.protect
        ~finally:(fun () -> close_in_noerr ic)
        (fun () ->
          let lexbuf = Lexing.from_channel ic in
          lexbuf.lex_curr_p <-
            {lexbuf.lex_curr_p with pos_fname = path; pos_bol = 0; pos_lnum = 1} ;
          Parse.implementation lexbuf)
    in
    List.iter
      (fun item ->
        match item.pstr_desc with
        | Pstr_type (_rf, decls) ->
            List.iter
              (fun d ->
                let has_attr name a = String.equal a.attr_name.txt name in
                if
                  List.exists (has_attr "sarek.type") d.ptype_attributes
                  || List.exists
                       (has_attr "sarek.type_private")
                       d.ptype_attributes
                then register_sarek_type_decl ~loc:d.ptype_loc d)
              decls
        | Pstr_value (rec_flag, vbs) ->
            let is_rec = rec_flag = Recursive in
            List.iter
              (fun vb ->
                let has_attr name a = String.equal a.attr_name.txt name in
                if
                  List.exists (has_attr "sarek.module") vb.pvb_attributes
                  || List.exists
                       (has_attr "sarek.module_private")
                       vb.pvb_attributes
                then (
                  if Sarek_debug.enabled then
                    Format.eprintf
                      "Sarek PPX: sarek.module binding %s@."
                      (Option.value
                         (Sarek_parse.extract_name_from_pattern vb.pvb_pat)
                         ~default:"<anon>") ;
                  let name =
                    match Sarek_parse.extract_name_from_pattern vb.pvb_pat with
                    | Some n -> n
                    | None ->
                        Location.raise_errorf
                          ~loc:vb.pvb_pat.ppat_loc
                          "Expected variable name"
                  in
                  let ty = Sarek_parse.extract_type_from_pattern vb.pvb_pat in
                  let item =
                    match Sarek_parse.collect_fun_params vb.pvb_expr with
                    | params, Some (Fun_body body_expr) when params <> [] ->
                        let params =
                          List.map
                            (fun p ->
                              Sarek_parse.extract_param_from_pattern
                                (Sarek_parse.pattern_of_param p))
                            params
                        in
                        let body = Sarek_parse.parse_expression body_expr in
                        Sarek_ast.MFun (name, is_rec, params, body)
                    | _, Some (Fun_cases _) ->
                        Location.raise_errorf
                          ~loc:vb.pvb_expr.pexp_loc
                          "Pattern-matching functions are not supported for \
                           [@sarek.module]"
                    | _ ->
                        let value = Sarek_parse.parse_expression vb.pvb_expr in
                        let ty =
                          match ty with
                          | Some t -> t
                          | None ->
                              Location.raise_errorf
                                ~loc:vb.pvb_pat.ppat_loc
                                "[@sarek.module] constants require a type \
                                 annotation"
                        in
                        Sarek_ast.MConst (name, ty, value)
                  in
                  register_sarek_module_item ~loc:vb.pvb_loc item ;
                  let module_name =
                    String.capitalize_ascii
                      (Filename.chop_extension (Filename.basename path))
                  in
                  let item_name =
                    match item with
                    | Sarek_ast.MFun (n, _, _, _) -> n
                    | Sarek_ast.MConst (n, _, _) -> n
                  in
                  Sarek_ppx_registry.register_module_item
                    (Sarek_ppx_registry.make_module_item_info
                       ~name:item_name
                       ~module_name
                       ~item)))
              vbs
        | _ -> ())
      st ;
    None
  with
  | (Sarek_parse.Parse_error_exn _ | Location.Error _) as e
    when reraise_parse_errors ->
      raise e
  | e ->
      let msg =
        Printf.sprintf
          "Sarek PPX: scanning %s for [@sarek.*] declarations failed (%s); \
           skipping this file's Sarek registrations."
          path
          (Printexc.to_string e)
      in
      Printf.eprintf "%s\n%!" msg ;
      Some msg

(** Scan a directory for .ml files with Sarek declarations, or scan a single
    file. Not currently invoked (dead code, pre-existing - flagged, not removed:
    out of scope for this change); return values are discarded here since there
    is no caller to surface a diagnostic to. *)
let scan_dir_for_sarek_types ?single_file directory =
  match single_file with
  | Some path -> ignore (scan_file_for_sarek_types path : string option)
  | None ->
      Array.iter
        (fun fname ->
          if Filename.check_suffix fname ".ml" then
            let path = Filename.concat directory fname in
            ignore (scan_file_for_sarek_types path : string option))
        (try Sys.readdir directory with Sys_error _ -> [||])

(* Attribute used to mark Sarek-visible type declarations *)
let sarek_type_attr =
  Attribute.declare
    "sarek.type"
    Attribute.Context.type_declaration
    Ast_pattern.(pstr nil)
    ()

let sarek_type_private_attr =
  Attribute.declare
    "sarek.type_private"
    Attribute.Context.type_declaration
    Ast_pattern.(pstr nil)
    ()

(** Generate field accessor functions for a record type. Example: for type point
    with fields x and y, generates: let sarek_get_point_x (p : point) : float32
    = p.x let sarek_get_point_y (p : point) : float32 = p.y *)
let generate_field_accessors ~loc (td : type_declaration) : structure_item list
    =
  match td.ptype_kind with
  | Ptype_record labels ->
      let type_name = td.ptype_name.txt in
      let type_lid = {txt = Lident type_name; loc} in
      let type_ct = Ast_builder.Default.ptyp_constr ~loc type_lid [] in
      List.map
        (fun (ld : label_declaration) ->
          let field_name = ld.pld_name.txt in
          let field_type = ld.pld_type in
          let fn_name = Printf.sprintf "sarek_get_%s_%s" type_name field_name in
          let param_pat =
            Ast_builder.Default.ppat_constraint
              ~loc
              (Ast_builder.Default.pvar ~loc "p")
              type_ct
          in
          let field_access =
            Ast_builder.Default.pexp_field
              ~loc
              (Ast_builder.Default.evar ~loc "p")
              {txt = Lident field_name; loc}
          in
          let body =
            Ast_builder.Default.pexp_constraint ~loc field_access field_type
          in
          let fn_expr =
            Ast_builder.Default.pexp_fun ~loc Nolabel None param_pat body
          in
          let fn_pat = Ast_builder.Default.pvar ~loc fn_name in
          [%stri let [%p fn_pat] = [%e fn_expr]])
        labels
  | _ -> []

(** Extract type name from a core_type for registry registration *)
let type_name_of_core_type (ct : core_type) : string =
  match ct.ptyp_desc with
  | Ptyp_constr ({txt = Lident name; _}, _) -> name
  | Ptyp_constr ({txt = Ldot (_, name); _}, _) -> name
  | _ -> "unknown"

(** Calculate the size in bytes of a sarek type based on its fields. Uses 4
    bytes for int32/float32, 8 bytes for int64/float64. *)
let calc_type_size (labels : label_declaration list) : int =
  calc_type_size_early labels

(** Get the accessor function for a field type (legacy SPOC path removed) *)
let get_accessor_for_type ~loc (_ct : core_type) : expression =
  let _ = loc in
  [%expr failwith "SPOC custom accessor removed"]

(** Get the setter function for a field type (legacy SPOC path removed) *)
let set_accessor_for_type ~loc (_ct : core_type) : expression =
  let _ = loc in
  [%expr failwith "SPOC custom accessor removed"]

(** Get the field count (number of primitive fields, counting nested as 1 for
    now) *)
let field_element_count (ct : core_type) : int =
  match ct.ptyp_desc with
  | Ptyp_constr ({txt = Lident "float32"; _}, _) -> 1
  | Ptyp_constr ({txt = Lident "float"; _}, _) -> 1
  | Ptyp_constr ({txt = Lident "int32"; _}, _) -> 1
  | Ptyp_constr ({txt = Lident "int"; _}, _) -> 1
  | _ -> 1

(** Get field size in bytes for V2 custom types *)
let field_byte_size (ct : core_type) : int = get_type_size_from_core_type ct

(* IR element type of a record field, for [custom_type.ir_fields].

   This mapping is the SoA wrong-data hazard, so it is deliberately narrow: it
   answers [Some] for exactly the six field types [gen_field_read] /
   [gen_field_write] can marshal, and [None] for everything else. Anything
   [None] makes the WHOLE record's [ir_fields] [None] (see
   [ir_fields_of_labels]), because a partial field list would describe a
   different type than the one [get]/[set] actually read.

   The widths must agree with BOTH neighbours or SoA transposes the wrong bytes:

     field type | get_type_size_from_core_type | accessor          | elttype  | scalar_size
     -----------+-----------------------------+-------------------+----------+------------
     int32      | 4                           | read_int32        | TInt32   | 4
     int        | 4                           | read_int (int32!) | TInt32   | 4
     int64      | 8                           | read_int64        | TInt64   | 8
     float32    | 4                           | read_float32      | TFloat32 | 4
     float      | 4  (* GPU float32 *)        | read_float32      | TFloat32 | 4
     float64    | 8                           | read_float64      | TFloat64 | 8

   Two arms are traps and are the reason this table is written out. OCaml
   [float] is 8 bytes in OCaml but this framework marshals it as a 32-bit GPU
   float (Sarek_ppx.get_type_size_from_core_type = 4, accessor = read_float32),
   so it maps to [TFloat32]; mapping it to [TFloat64] on the strength of the
   OCaml type would double every stride below it. [int] likewise marshals
   through [read_int], which is [Int32.to_int (read_int32 ...)] — 4 bytes, not
   an OCaml 63-bit int — so it maps to [TInt32].

   [bool] and [unit] are NOT here on purpose. [get_type_size_from_core_type]
   gives them 4 bytes, but [gen_field_read] has no arm for either: they fall to
   its nested-custom-type branch and emit [bool_custom.get], which does not
   compile. They are unusable as record fields today, so claiming a layout for
   them would be describing a type that cannot exist. If they are ever given
   accessors, add them here as TBool/TUnit (scalar_size 4) at the same time.

   test_ir_fields.ml pins every row of this table against the bytes [set]
   actually writes, so a wrong arm is a red test rather than silent bad data. *)
let ir_elttype_of_core_type ~loc (ct : core_type) : expression option =
  let ident name =
    Some
      (Ast_builder.Default.pexp_construct
         ~loc
         {txt = Ldot (Lident "Sarek_ir_types", name); loc}
         None)
  in
  match ct.ptyp_desc with
  | Ptyp_constr ({txt = Lident "int32"; _}, _) -> ident "TInt32"
  | Ptyp_constr ({txt = Lident "int"; _}, _) -> ident "TInt32"
  | Ptyp_constr ({txt = Lident "int64"; _}, _) -> ident "TInt64"
  | Ptyp_constr ({txt = Lident "float32"; _}, _) -> ident "TFloat32"
  | Ptyp_constr ({txt = Lident "float"; _}, _) -> ident "TFloat32"
  | Ptyp_constr ({txt = Lident "float64"; _}, _) -> ident "TFloat64"
  | _ -> None

(* [Some fields] when every field maps, [None] otherwise — all-or-nothing, see
   above. Field order is declaration order, which is what
   Sarek_ir_layout.record_layout consumes. *)
let ir_fields_of_labels ~loc (labels : label_declaration list) : expression =
  let mapped =
    List.map
      (fun ld ->
        Option.map
          (fun ty ->
            Ast_builder.Default.pexp_tuple
              ~loc
              [Ast_builder.Default.estring ~loc ld.pld_name.txt; ty])
          (ir_elttype_of_core_type ~loc ld.pld_type))
      labels
  in
  if List.exists Option.is_none mapped then [%expr None]
  else
    let items = List.filter_map Fun.id mapped in
    [%expr Some [%e Ast_builder.Default.elist ~loc items]]

(** Generate a <name>_custom value for Vector.Custom. For a record type like
    float4 with float32 fields, generates get/set functions using
    Spoc.Tools.float32get/set *)
let[@warning "-32"] generate_custom_value ~loc:_ (_td : type_declaration) :
    structure_item list =
  []

(** Helper to generate a V2 field read expression based on field type.
    Dispatches to the correct Custom_helpers function. For nested custom types,
    generates a call using the nested type's _custom accessor. *)
let gen_field_read ~loc (ftype : core_type) (byte_off_expr : expression) :
    expression =
  match ftype.ptyp_desc with
  | Ptyp_constr ({txt = Lident "float32"; _}, _) ->
      [%expr
        Spoc_core.Vector.Custom_helpers.read_float32
          raw_ptr
          (base_off + [%e byte_off_expr])]
  | Ptyp_constr ({txt = Lident "float"; _}, _) ->
      (* OCaml float is 8 bytes (float64) in GPU land - but for compatibility,
         check if this is meant to be float32 or float64 based on context.
         For now treat bare 'float' as float32 for GPU compatibility. *)
      [%expr
        Spoc_core.Vector.Custom_helpers.read_float32
          raw_ptr
          (base_off + [%e byte_off_expr])]
  | Ptyp_constr ({txt = Lident "int32"; _}, _) ->
      [%expr
        Spoc_core.Vector.Custom_helpers.read_int32
          raw_ptr
          (base_off + [%e byte_off_expr])]
  | Ptyp_constr ({txt = Lident "int64"; _}, _) ->
      [%expr
        Spoc_core.Vector.Custom_helpers.read_int64
          raw_ptr
          (base_off + [%e byte_off_expr])]
  | Ptyp_constr ({txt = Lident "float64"; _}, _) ->
      [%expr
        Spoc_core.Vector.Custom_helpers.read_float64
          raw_ptr
          (base_off + [%e byte_off_expr])]
  | Ptyp_constr ({txt = Lident "int"; _}, _) ->
      [%expr
        Spoc_core.Vector.Custom_helpers.read_int
          raw_ptr
          (base_off + [%e byte_off_expr])]
  | Ptyp_constr ({txt; _}, _) ->
      (* Nested custom type - call its _custom.get directly with adjusted pointer *)
      let custom_get =
        Ast_builder.Default.pexp_field
          ~loc
          (custom_descriptor_expr_of_lid ~loc txt)
          {txt = Lident "get"; loc}
      in
      (* Adjust pointer to field offset, then read at index 0 *)
      [%expr
        let field_ptr =
          let byte_ptr = Ctypes.from_voidp Ctypes.uint8_t raw_ptr in
          Ctypes.to_voidp Ctypes.(byte_ptr +@ (base_off + [%e byte_off_expr]))
        in
        [%e custom_get] field_ptr 0]
  | _ ->
      (* Fallback to float32 for unknown types *)
      [%expr
        Spoc_core.Vector.Custom_helpers.read_float32
          raw_ptr
          (base_off + [%e byte_off_expr])]

(** Helper to generate a V2 field write expression based on field type. *)
let gen_field_write ~loc (ftype : core_type) (byte_off_expr : expression)
    (value_expr : expression) : expression =
  match ftype.ptyp_desc with
  | Ptyp_constr ({txt = Lident "float32"; _}, _) ->
      [%expr
        Spoc_core.Vector.Custom_helpers.write_float32
          raw_ptr
          (base_off + [%e byte_off_expr])
          [%e value_expr]]
  | Ptyp_constr ({txt = Lident "float"; _}, _) ->
      [%expr
        Spoc_core.Vector.Custom_helpers.write_float32
          raw_ptr
          (base_off + [%e byte_off_expr])
          [%e value_expr]]
  | Ptyp_constr ({txt = Lident "int32"; _}, _) ->
      [%expr
        Spoc_core.Vector.Custom_helpers.write_int32
          raw_ptr
          (base_off + [%e byte_off_expr])
          [%e value_expr]]
  | Ptyp_constr ({txt = Lident "int64"; _}, _) ->
      [%expr
        Spoc_core.Vector.Custom_helpers.write_int64
          raw_ptr
          (base_off + [%e byte_off_expr])
          [%e value_expr]]
  | Ptyp_constr ({txt = Lident "float64"; _}, _) ->
      [%expr
        Spoc_core.Vector.Custom_helpers.write_float64
          raw_ptr
          (base_off + [%e byte_off_expr])
          [%e value_expr]]
  | Ptyp_constr ({txt = Lident "int"; _}, _) ->
      [%expr
        Spoc_core.Vector.Custom_helpers.write_int
          raw_ptr
          (base_off + [%e byte_off_expr])
          [%e value_expr]]
  | Ptyp_constr ({txt; _}, _) ->
      (* Nested custom type - call its _custom.set directly with adjusted pointer *)
      let custom_set =
        Ast_builder.Default.pexp_field
          ~loc
          (custom_descriptor_expr_of_lid ~loc txt)
          {txt = Lident "set"; loc}
      in
      [%expr
        let field_ptr =
          let byte_ptr = Ctypes.from_voidp Ctypes.uint8_t raw_ptr in
          Ctypes.to_voidp Ctypes.(byte_ptr +@ (base_off + [%e byte_off_expr]))
        in
        [%e custom_set] field_ptr 0 [%e value_expr]]
  | _ ->
      [%expr
        Spoc_core.Vector.Custom_helpers.write_float32
          raw_ptr
          (base_off + [%e byte_off_expr])
          [%e value_expr]]

(** Generate a <name>_custom value for Spoc_core.Vector.custom_type. For a
    record type (e.g., point with float32 fields), generates get/set functions
    using Ctypes pointer arithmetic. Supports nested custom types via their
    _custom accessor. *)
let generate_custom_value ~loc (td : type_declaration) : structure_item list =
  match td.ptype_kind with
  | Ptype_record labels ->
      let type_name = td.ptype_name.txt in
      let custom_name = type_name ^ "_custom" in
      let custom_pat = Ast_builder.Default.pvar ~loc custom_name in
      let size = calc_type_size labels in
      let size_expr = Ast_builder.Default.eint ~loc size in
      let name_expr = Ast_builder.Default.estring ~loc type_name in
      let type_annot =
        Ast_builder.Default.ptyp_constr
          ~loc
          {txt = Ldot (Ldot (Lident "Spoc_core", "Vector"), "custom_type"); loc}
          [
            Ast_builder.Default.ptyp_constr ~loc {txt = Lident type_name; loc} [];
          ]
      in

      (* Calculate aligned byte offsets for each field (L8: C-ABI padding). *)
      let field_infos = aligned_record_offsets labels |> fun (fs, _, _) -> fs in

      (* Generate V2 custom type - use a helper function to avoid value restriction issues *)
      let _ = type_annot in
      (* suppress unused warning *)

      (* Generate a function that creates the custom_type when called.
         This avoids the value restriction since it's a function definition. *)
      let make_fn_name = type_name ^ "_make_custom" in
      let make_fn_pat = Ast_builder.Default.pvar ~loc make_fn_name in
      let type_id_name = type_name ^ "_type_id" in
      let type_id_pat = Ast_builder.Default.pvar ~loc type_id_name in
      let type_id_expr = Ast_builder.Default.evar ~loc type_id_name in
      let vector_type_id_name = type_name ^ "_vector_type_id" in
      let vector_type_id_pat =
        Ast_builder.Default.pvar ~loc vector_type_id_name
      in
      let vector_type_id_expr =
        Ast_builder.Default.evar ~loc vector_type_id_name
      in
      let make_fn_call =
        Ast_builder.Default.eapply
          ~loc
          (Ast_builder.Default.evar ~loc make_fn_name)
          [[%expr ()]]
      in

      (* Generate get function that reads each field and constructs record *)
      let get_field_exprs =
        List.map
          (fun (name, byte_off, ftype) ->
            let byte_off_expr = Ast_builder.Default.eint ~loc byte_off in
            let field_expr = gen_field_read ~loc ftype byte_off_expr in
            ({txt = Lident name; loc}, field_expr))
          field_infos
      in
      let get_record =
        Ast_builder.Default.pexp_record ~loc get_field_exprs None
      in
      let get_fn =
        [%expr
          fun raw_ptr idx ->
            let base_off = idx * [%e size_expr] in
            [%e get_record]]
      in

      (* Generate set function that writes each field *)
      let set_stmts =
        List.map
          (fun (name, byte_off, ftype) ->
            let byte_off_expr = Ast_builder.Default.eint ~loc byte_off in
            let field_access =
              Ast_builder.Default.pexp_field
                ~loc
                [%expr v]
                {txt = Lident name; loc}
            in
            gen_field_write ~loc ftype byte_off_expr field_access)
          field_infos
      in
      let set_body =
        match set_stmts with
        | [] -> [%expr ()]
        | [stmt] -> stmt
        | stmt :: rest ->
            List.fold_left
              (fun acc s ->
                [%expr
                  [%e acc] ;
                  [%e s]])
              stmt
              rest
      in
      let set_fn =
        [%expr
          fun raw_ptr idx v ->
            let base_off = idx * [%e size_expr] in
            [%e set_body]]
      in

      [
        [%stri let [%p type_id_pat] = Sarek_ir_types.Type_id.create ()];
        [%stri let [%p vector_type_id_pat] = Sarek_ir_types.Type_id.create ()];
        (* Generate: let point_make_custom = fun () -> { ... } *)
        [%stri
          let [%p make_fn_pat] =
           fun () ->
            ({
               Spoc_core.Vector.elem_size = [%e size_expr];
               type_id = [%e type_id_expr];
               vector_type_id = [%e vector_type_id_expr];
               name = [%e name_expr];
               get = [%e get_fn];
               set = [%e set_fn];
               (* Same [labels] the offsets, [size_expr] and [get]/[set] above
                  are derived from — one source, per the [ir_fields] trust
                  contract in Spoc_core_base.mli. *)
               ir_fields = [%e ir_fields_of_labels ~loc labels];
             }
              : [%t type_annot])];
        (* Generate: let point_custom = point_make_custom () *)
        [%stri let [%p custom_pat] = [%e make_fn_call]];
      ]
  | Ptype_variant constrs ->
      (* Generate V2 custom type for variants (with or without payloads).
         Layout: [tag:4 bytes (int32)][payload:max_payload_bytes]
         For simple enums (no args), elem_size=4.
         For variants with payloads, elem_size=4+max_payload_bytes. *)
      let type_name = td.ptype_name.txt in
      let custom_name = type_name ^ "_custom" in
      let custom_pat = Ast_builder.Default.pvar ~loc custom_name in
      let name_expr = Ast_builder.Default.estring ~loc type_name in
      let type_annot =
        Ast_builder.Default.ptyp_constr
          ~loc
          {txt = Ldot (Ldot (Lident "Spoc_core", "Vector"), "custom_type"); loc}
          [
            Ast_builder.Default.ptyp_constr ~loc {txt = Lident type_name; loc} [];
          ]
      in

      (* L8 aligned variant layout: payload region starts at
         max(4, max payload-member alignment), computed once and threaded
         through every get/set/fallback site (was a duplicated literal 4). *)
      let payload_off_val = variant_payload_offset constrs in
      let total_size = calc_variant_size constrs in
      let size_expr = Ast_builder.Default.eint ~loc total_size in
      (* Aligned absolute offset of a single-arg payload. *)
      let single_payload_off ct =
        align_up payload_off_val (get_type_align_from_core_type ct)
      in
      (* Aligned absolute offsets of each positional arg of a multi-arg payload. *)
      let arg_offsets cts =
        let offs, _ =
          List.fold_left
            (fun (acc, off) ct ->
              let o = align_up off (get_type_align_from_core_type ct) in
              (acc @ [o], o + get_type_size_from_core_type ct))
            ([], payload_off_val)
            cts
        in
        offs
      in

      (* Build match cases for get: int32 tag -> constructor with payload *)
      let get_cases =
        List.mapi
          (fun i cd ->
            let tag_pat = Ast_builder.Default.pint ~loc i in
            let ctor_expr =
              match Sarek_ppx_compat.constructor_args_view cd.pcd_args with
              | `Tuple [] ->
                  Ast_builder.Default.pexp_construct
                    ~loc
                    {txt = Lident cd.pcd_name.txt; loc}
                    None
              | `Tuple [ct] ->
                  (* Read payload at the aligned payload offset. *)
                  let payload_off =
                    Ast_builder.Default.eint ~loc (single_payload_off ct)
                  in
                  let payload_expr = gen_field_read ~loc ct payload_off in
                  Ast_builder.Default.pexp_construct
                    ~loc
                    {txt = Lident cd.pcd_name.txt; loc}
                    (Some payload_expr)
              | `Tuple cts ->
                  (* Multiple args: read each at its aligned offset. *)
                  let args =
                    List.map2
                      (fun ct off ->
                        gen_field_read
                          ~loc
                          ct
                          (Ast_builder.Default.eint ~loc off))
                      cts
                      (arg_offsets cts)
                  in
                  Ast_builder.Default.pexp_construct
                    ~loc
                    {txt = Lident cd.pcd_name.txt; loc}
                    (Some (Ast_builder.Default.pexp_tuple ~loc args))
              | `Record _ ->
                  Ast_builder.Default.pexp_construct
                    ~loc
                    {txt = Lident cd.pcd_name.txt; loc}
                    None
            in
            {pc_lhs = tag_pat; pc_guard = None; pc_rhs = ctor_expr})
          constrs
      in
      (* Add a fallback case *)
      let fallback_ctor = List.hd constrs in
      let fallback_expr =
        match Sarek_ppx_compat.constructor_args_view fallback_ctor.pcd_args with
        | `Tuple [] ->
            Ast_builder.Default.pexp_construct
              ~loc
              {txt = Lident fallback_ctor.pcd_name.txt; loc}
              None
        | `Tuple [ct] ->
            let payload_off =
              Ast_builder.Default.eint ~loc (single_payload_off ct)
            in
            let payload_expr = gen_field_read ~loc ct payload_off in
            Ast_builder.Default.pexp_construct
              ~loc
              {txt = Lident fallback_ctor.pcd_name.txt; loc}
              (Some payload_expr)
        | `Tuple cts ->
            (* For fallback case with multiple arguments, generate default values *)
            let args =
              List.map
                (fun ct ->
                  (* Generate default value based on type *)
                  match ct.ptyp_desc with
                  | Ptyp_constr ({txt = Lident "float32"; _}, _) -> [%expr 0.0]
                  | Ptyp_constr ({txt = Lident "float"; _}, _) -> [%expr 0.0]
                  | Ptyp_constr ({txt = Lident "float64"; _}, _) -> [%expr 0.0]
                  | Ptyp_constr ({txt = Lident "int32"; _}, _) -> [%expr 0l]
                  | Ptyp_constr ({txt = Lident "int64"; _}, _) -> [%expr 0L]
                  | Ptyp_constr ({txt = Lident "int"; _}, _) -> [%expr 0l]
                  | Ptyp_constr ({txt = Lident "bool"; _}, _) -> [%expr false]
                  | Ptyp_constr ({txt = Lident "unit"; _}, _) -> [%expr ()]
                  | Ptyp_constr ({txt = Lident "char"; _}, _) -> [%expr '\000']
                  | _ ->
                      (* For custom types, we'd need their default constructor - 
                         this is a rare fallback case so using unit is acceptable *)
                      [%expr ()])
                cts
            in
            Ast_builder.Default.pexp_construct
              ~loc
              {txt = Lident fallback_ctor.pcd_name.txt; loc}
              (Some (Ast_builder.Default.pexp_tuple ~loc args))
        | _ ->
            Ast_builder.Default.pexp_construct
              ~loc
              {txt = Lident fallback_ctor.pcd_name.txt; loc}
              None
      in
      let fallback_case =
        {
          pc_lhs = Ast_builder.Default.ppat_any ~loc;
          pc_guard = None;
          pc_rhs = fallback_expr;
        }
      in
      let total_size_expr = Ast_builder.Default.eint ~loc total_size in
      let get_match =
        Ast_builder.Default.pexp_match
          ~loc
          [%expr
            Int32.to_int
              (Spoc_core.Vector.Custom_helpers.read_int32 raw_ptr base_off)]
          (get_cases @ [fallback_case])
      in
      let get_body =
        [%expr
          let base_off = idx * [%e total_size_expr] in
          [%e get_match]]
      in
      let get_fn = [%expr fun raw_ptr idx -> [%e get_body]] in

      (* Build match cases for set: constructor -> write tag + payload *)
      let set_cases =
        List.mapi
          (fun i cd ->
            let tag_expr = Ast_builder.Default.eint ~loc i in
            match Sarek_ppx_compat.constructor_args_view cd.pcd_args with
            | `Tuple [] ->
                let ctor_pat =
                  Ast_builder.Default.ppat_construct
                    ~loc
                    {txt = Lident cd.pcd_name.txt; loc}
                    None
                in
                {
                  pc_lhs = ctor_pat;
                  pc_guard = None;
                  pc_rhs =
                    [%expr
                      Spoc_core.Vector.Custom_helpers.write_int32
                        raw_ptr
                        base_off
                        (Int32.of_int [%e tag_expr])];
                }
            | `Tuple [ct] ->
                let payload_pat = Ast_builder.Default.pvar ~loc "payload" in
                let ctor_pat =
                  Ast_builder.Default.ppat_construct
                    ~loc
                    {txt = Lident cd.pcd_name.txt; loc}
                    (Some payload_pat)
                in
                let payload_off =
                  Ast_builder.Default.eint ~loc (single_payload_off ct)
                in
                let write_payload =
                  gen_field_write ~loc ct payload_off [%expr payload]
                in
                {
                  pc_lhs = ctor_pat;
                  pc_guard = None;
                  pc_rhs =
                    [%expr
                      Spoc_core.Vector.Custom_helpers.write_int32
                        raw_ptr
                        base_off
                        (Int32.of_int [%e tag_expr]) ;
                      [%e write_payload]];
                }
            | `Tuple cts ->
                (* Multiple args: match tuple, write each *)
                let arg_pats =
                  List.mapi
                    (fun j _ ->
                      Ast_builder.Default.pvar ~loc (Printf.sprintf "arg%d" j))
                    cts
                in
                let ctor_pat =
                  Ast_builder.Default.ppat_construct
                    ~loc
                    {txt = Lident cd.pcd_name.txt; loc}
                    (Some (Ast_builder.Default.ppat_tuple ~loc arg_pats))
                in
                let write_stmts =
                  List.map2
                    (fun (j, ct) off ->
                      let off_expr = Ast_builder.Default.eint ~loc off in
                      let arg_var =
                        Ast_builder.Default.evar ~loc (Printf.sprintf "arg%d" j)
                      in
                      gen_field_write ~loc ct off_expr arg_var)
                    (List.mapi (fun j ct -> (j, ct)) cts)
                    (arg_offsets cts)
                in
                let body =
                  List.fold_left
                    (fun acc s ->
                      [%expr
                        [%e acc] ;
                        [%e s]])
                    [%expr
                      Spoc_core.Vector.Custom_helpers.write_int32
                        raw_ptr
                        base_off
                        (Int32.of_int [%e tag_expr])]
                    write_stmts
                in
                {pc_lhs = ctor_pat; pc_guard = None; pc_rhs = body}
            | `Record _ ->
                let ctor_pat =
                  Ast_builder.Default.ppat_construct
                    ~loc
                    {txt = Lident cd.pcd_name.txt; loc}
                    None
                in
                {
                  pc_lhs = ctor_pat;
                  pc_guard = None;
                  pc_rhs =
                    [%expr
                      Spoc_core.Vector.Custom_helpers.write_int32
                        raw_ptr
                        base_off
                        (Int32.of_int [%e tag_expr])];
                })
          constrs
      in
      let set_match = Ast_builder.Default.pexp_match ~loc [%expr v] set_cases in
      let set_body =
        [%expr
          let base_off = idx * [%e total_size_expr] in
          [%e set_match]]
      in
      let set_fn = [%expr fun raw_ptr idx v -> [%e set_body]] in

      let make_fn_name = type_name ^ "_make_custom" in
      let make_fn_pat = Ast_builder.Default.pvar ~loc make_fn_name in
      let type_id_name = type_name ^ "_type_id" in
      let type_id_pat = Ast_builder.Default.pvar ~loc type_id_name in
      let type_id_expr = Ast_builder.Default.evar ~loc type_id_name in
      let vector_type_id_name = type_name ^ "_vector_type_id" in
      let vector_type_id_pat =
        Ast_builder.Default.pvar ~loc vector_type_id_name
      in
      let vector_type_id_expr =
        Ast_builder.Default.evar ~loc vector_type_id_name
      in
      let make_fn_call =
        Ast_builder.Default.eapply
          ~loc
          (Ast_builder.Default.evar ~loc make_fn_name)
          [[%expr ()]]
      in
      let _ = type_annot in

      [
        [%stri let [%p type_id_pat] = Sarek_ir_types.Type_id.create ()];
        [%stri let [%p vector_type_id_pat] = Sarek_ir_types.Type_id.create ()];
        [%stri
          let [%p make_fn_pat] =
           fun () ->
            ({
               Spoc_core.Vector.elem_size = [%e size_expr];
               type_id = [%e type_id_expr];
               vector_type_id = [%e vector_type_id_expr];
               name = [%e name_expr];
               get = [%e get_fn];
               set = [%e set_fn];
               (* Variant deriver: a variant is a tagged union, not a flat
                  scalar record, so it has no SoA field list.
                  Sarek_ir_layout.flatten_field rejects it below top level
                  anyway. *)
               ir_fields = None;
             }
              : [%t type_annot])];
        [%stri let [%p custom_pat] = [%e make_fn_call]];
      ]
  | _ -> []

(** Generate interpreter helper module for type-safe value conversion. Provides
    typed constructors for custom type handling. *)
let generate_interp_helpers ~loc (td : type_declaration) : structure_item list =
  let type_name = td.ptype_name.txt in
  let module_name = module_name_of_loc loc in
  let full_name = module_name ^ "." ^ type_name in
  let full_name_expr = Ast_builder.Default.estring ~loc full_name in

  match td.ptype_kind with
  | Ptype_record labels ->
      (* Generate from_values function: value array -> t *)
      let from_values_cases =
        List.mapi
          (fun i (ld : label_declaration) ->
            let field_name = ld.pld_name.txt in
            let field_type = ld.pld_type in
            let array_access =
              [%expr arr.([%e Ast_builder.Default.eint ~loc i])]
            in
            let converter =
              value_to_ocaml
                ~loc
                ~what:("Field '" ^ field_name ^ "'")
                field_type
                array_access
            in
            (Ast_builder.Default.Located.lident ~loc field_name, converter))
          labels
      in
      let record_expr =
        Ast_builder.Default.pexp_record ~loc from_values_cases None
      in
      let from_values_fn = [%expr fun arr -> [%e record_expr]] in

      (* Generate to_values function: t -> value array *)
      let to_values_body =
        let field_conversions =
          List.map
            (fun (ld : label_declaration) ->
              let field_name = ld.pld_name.txt in
              let field_lid =
                Ast_builder.Default.Located.lident ~loc field_name
              in
              let field_access =
                Ast_builder.Default.pexp_field ~loc [%expr record] field_lid
              in
              value_from_ocaml
                ~loc
                ~what:("field " ^ field_name)
                ld.pld_type
                field_access)
            labels
        in
        let array_expr = Ast_builder.Default.elist ~loc field_conversions in
        [%expr Array.of_list [%e array_expr]]
      in
      let to_values_fn = [%expr fun record -> [%e to_values_body]] in

      (* Generate get_field function: t -> string -> value *)
      let get_field_cases =
        List.map
          (fun (ld : label_declaration) ->
            let field_name = ld.pld_name.txt in
            let field_lid =
              Ast_builder.Default.Located.lident ~loc field_name
            in
            let field_access =
              Ast_builder.Default.pexp_field ~loc [%expr record] field_lid
            in
            let converter =
              value_from_ocaml
                ~loc
                ~what:("field " ^ field_name)
                ld.pld_type
                field_access
            in
            Ast_builder.Default.case
              ~lhs:
                (Ast_builder.Default.ppat_constant
                   ~loc
                   (Pconst_string (field_name, loc, None)))
              ~guard:None
              ~rhs:converter)
          labels
      in
      let get_field_default =
        Ast_builder.Default.case
          ~lhs:[%pat? _]
          ~guard:None
          ~rhs:
            [%expr
              failwith
                ("Unknown field in " ^ [%e full_name_expr] ^ ": " ^ field_name)]
      in
      let get_field_match =
        Ast_builder.Default.pexp_match
          ~loc
          [%expr field_name]
          (get_field_cases @ [get_field_default])
      in
      let get_field_fn =
        [%expr fun record field_name -> [%e get_field_match]]
      in

      (* Generate module and registration *)
      let helper_module_name = type_name ^ "_interp_helpers" in
      let type_lid = Ast_builder.Default.Located.lident ~loc type_name in
      let helper_module_lid =
        Ast_builder.Default.Located.lident ~loc helper_module_name
      in
      [
        Ast_builder.Default.pstr_module
          ~loc
          (Ast_builder.Default.module_binding
             ~loc
             ~name:
               (Ast_builder.Default.Located.mk ~loc (Some helper_module_name))
             ~expr:
               (Ast_builder.Default.pmod_structure
                  ~loc
                  [
                    [%stri
                      type t =
                        [%t Ast_builder.Default.ptyp_constr ~loc type_lid []]];
                    [%stri
                      let type_id =
                        [%e
                          Ast_builder.Default.evar ~loc (type_name ^ "_custom")]
                          .Spoc_core.Vector.type_id];
                    [%stri let from_values = [%e from_values_fn]];
                    [%stri let to_values = [%e to_values_fn]];
                    [%stri let get_field = [%e get_field_fn]];
                    (* Same [labels] list that produced [to_values] and
                       [get_field] just above, so a name's position here is its
                       index in the [VRecord]'s value array by construction
                       rather than by convention. That is what lets the
                       interpreter WRITE a field (backlog-172); [get_field] only
                       reads, and the [to_values]/[from_value] round trip
                       copies. *)
                    [%stri
                      let field_names =
                        [%e
                          Ast_builder.Default.elist
                            ~loc
                            (List.map
                               (fun (ld : label_declaration) ->
                                 Ast_builder.Default.estring
                                   ~loc
                                   ld.pld_name.txt)
                               labels)]];
                    [%stri
                      let to_value record =
                        Sarek.Sarek_value.VRecord
                          ([%e full_name_expr], to_values record)];
                    [%stri
                      let from_value = function
                        | Sarek.Sarek_value.VRecord (_, fields) ->
                            from_values fields
                        | _ ->
                            failwith
                              [%e
                                Ast_builder.Default.estring
                                  ~loc
                                  ("Expected " ^ type_name ^ " VRecord")]];
                  ]));
        [%stri
          let () =
            let module H =
              [%m
              Ast_builder.Default.pmod_ident ~loc helper_module_lid]
            in
            Sarek.Sarek_type_helpers.register
              [%e full_name_expr]
              (Sarek.Sarek_type_helpers.AnyHelpers (module H))];
      ]
  | Ptype_variant constrs ->
      (* Interpreter value-model helper for a variant type: convert the native
         OCaml constructor to/from a [VVariant]. The interpreter tags a variant
         by [Hashtbl.hash ctor mod 256] — [Sarek_ir_interp_value]'s
         [variant_tag_of_ctor], which Sarek_ir_interp_eval's EVariant, EMatch
         and SMatch all call — NOT by the declaration index the byte path uses;
         the tag is emitted as a runtime [Hashtbl.hash "C" mod 256] expression
         so it matches that convention byte-for-byte regardless of compile vs
         runtime.

         THIS IS THE ONE COPY OF THE ENCODING OUTSIDE THE INTERPRETER. It is a
         duplication, not an impossibility: the generated code already reaches
         [Sarek.Sarek_value] through a forwarding alias, so the same route could
         expose [variant_tag_of_ctor] and make this a call. Left duplicated
         because that widens [sarek]'s public surface for one expression, which
         is a change with its own argument to make. Until then: if
         [variant_tag_of_ctor] changes, change this line with it.

         This makes a variant field of a [@@sarek.type] record round-trip on the
         Interpreter/Native value path (the record helper delegates the field to
         this helper's [from_value]/[to_value]) and lets a standalone variant
         vector element decode to a [VVariant]. It does NOT give the variant a
         nested byte layout (that stays a Sarek_ir_layout Nested_variant
         rejection — Rocq-coupled, out of scope), so device backends are
         unaffected. *)
      let cvar i = "x" ^ string_of_int i in
      let tag_of cname =
        [%expr Hashtbl.hash [%e Ast_builder.Default.estring ~loc cname] mod 256]
      in
      let payload_cts (cd : constructor_declaration) : core_type list =
        match Sarek_ppx_compat.constructor_args_view cd.pcd_args with
        | `Tuple cts -> cts
        | `Record _ ->
            Location.raise_errorf
              ~loc
              "sarek: inline records in [@@@@sarek.type] variant constructors \
               are not supported"
      in
      (* to_value: C (a, b, ..) -> VVariant (full_name, tag, [Va; Vb; ..]) *)
      let to_value_cases =
        List.map
          (fun (cd : constructor_declaration) ->
            let cname = cd.pcd_name.txt in
            let cts = payload_cts cd in
            let arg_pat, arg_values =
              match cts with
              | [] -> (None, [])
              | [ct] ->
                  ( Some (Ast_builder.Default.pvar ~loc (cvar 0)),
                    [
                      value_from_ocaml
                        ~loc
                        ~what:cname
                        ct
                        (Ast_builder.Default.evar ~loc (cvar 0));
                    ] )
              | cts ->
                  let pats =
                    List.mapi
                      (fun i _ -> Ast_builder.Default.pvar ~loc (cvar i))
                      cts
                  in
                  let vals =
                    List.mapi
                      (fun i ct ->
                        value_from_ocaml
                          ~loc
                          ~what:cname
                          ct
                          (Ast_builder.Default.evar ~loc (cvar i)))
                      cts
                  in
                  (Some (Ast_builder.Default.ppat_tuple ~loc pats), vals)
            in
            let lhs =
              Ast_builder.Default.ppat_construct
                ~loc
                (Ast_builder.Default.Located.lident ~loc cname)
                arg_pat
            in
            let rhs =
              [%expr
                Sarek.Sarek_value.VVariant
                  ( [%e full_name_expr],
                    [%e tag_of cname],
                    [%e Ast_builder.Default.elist ~loc arg_values] )]
            in
            Ast_builder.Default.case ~lhs ~guard:None ~rhs)
          constrs
      in
      let to_value_fn =
        [%expr
          fun v ->
            [%e Ast_builder.Default.pexp_match ~loc [%expr v] to_value_cases]]
      in
      (* from_value: VVariant (_, tag, args) -> the constructor whose hashed name
         equals [tag]; payload rebuilt positionally from [args]. Falls back to
         the first constructor on an unknown tag (mirrors the byte-path get
         fallback). *)
      let build_ctor (cd : constructor_declaration) : expression =
        let cname = cd.pcd_name.txt in
        let cts = payload_cts cd in
        let nth i =
          value_to_ocaml
            ~loc
            ~what:(cname ^ " arg " ^ string_of_int i)
            (List.nth cts i)
            [%expr List.nth args [%e Ast_builder.Default.eint ~loc i]]
        in
        let arg =
          match cts with
          | [] -> None
          | [_] -> Some (nth 0)
          | cts ->
              Some
                (Ast_builder.Default.pexp_tuple
                   ~loc
                   (List.mapi (fun i _ -> nth i) cts))
        in
        Ast_builder.Default.pexp_construct
          ~loc
          (Ast_builder.Default.Located.lident ~loc cname)
          arg
      in
      let from_value_chain =
        let fallback =
          match constrs with
          | first :: _ -> build_ctor first
          | [] -> [%expr failwith "empty variant"]
        in
        List.fold_right
          (fun (cd : constructor_declaration) acc ->
            [%expr
              if tag = [%e tag_of cd.pcd_name.txt] then [%e build_ctor cd]
              else [%e acc]])
          constrs
          fallback
      in
      let from_value_fn =
        [%expr
          fun v ->
            match v with
            | Sarek.Sarek_value.VVariant (_, tag, args) ->
                ignore args ;
                [%e from_value_chain]
            | _ ->
                failwith
                  [%e
                    Ast_builder.Default.estring
                      ~loc
                      ("Expected " ^ type_name ^ " VVariant")]]
      in
      let helper_module_name = type_name ^ "_interp_helpers" in
      let type_lid = Ast_builder.Default.Located.lident ~loc type_name in
      let helper_module_lid =
        Ast_builder.Default.Located.lident ~loc helper_module_name
      in
      [
        Ast_builder.Default.pstr_module
          ~loc
          (Ast_builder.Default.module_binding
             ~loc
             ~name:
               (Ast_builder.Default.Located.mk ~loc (Some helper_module_name))
             ~expr:
               (Ast_builder.Default.pmod_structure
                  ~loc
                  [
                    [%stri
                      type t =
                        [%t Ast_builder.Default.ptyp_constr ~loc type_lid []]];
                    [%stri
                      let type_id =
                        [%e
                          Ast_builder.Default.evar ~loc (type_name ^ "_custom")]
                          .Spoc_core.Vector.type_id];
                    [%stri let to_value = [%e to_value_fn]];
                    [%stri let from_value = [%e from_value_fn]];
                    (* A variant is not a named-field aggregate; the HELPERS
                       [from_values]/[to_values]/[get_field] members exist only
                       to satisfy the signature and are defined in terms of the
                       single-value converters. *)
                    [%stri let to_values v = [|to_value v|]];
                    [%stri let from_values arr = from_value arr.(0)];
                    [%stri
                      let get_field _ _ =
                        failwith
                          [%e
                            Ast_builder.Default.estring
                              ~loc
                              (type_name ^ " is a variant: no named fields")]];
                    (* Empty, consistent with [get_field] above: a variant has
                       no named fields, so every [field_index] lookup returns
                       [None] and a field store on it is refused by name rather
                       than writing some arbitrary slot. *)
                    [%stri let field_names = []];
                  ]));
        [%stri
          let () =
            let module H =
              [%m
              Ast_builder.Default.pmod_ident ~loc helper_module_lid]
            in
            Sarek.Sarek_type_helpers.register
              [%e full_name_expr]
              (Sarek.Sarek_type_helpers.AnyHelpers (module H))];
      ]
  | _ ->
      (* Abstract / open / extensible types have no value-model helper. *)
      []

(** Generate runtime registration code for a type. The PPX emits calls to
    Sarek_registry at module initialization time so type info is available to
    codegen (record fields, variants, sizes). *)
let generate_type_registration ~loc (td : type_declaration) :
    structure_item list =
  let type_name = td.ptype_name.txt in
  (* Get module name from file path for fully qualified name *)
  let module_name = module_name_of_loc loc in
  let full_name = module_name ^ "." ^ type_name in
  let full_name_expr = Ast_builder.Default.estring ~loc full_name in

  match td.ptype_kind with
  | Ptype_record labels ->
      (* Build field info list *)
      let field_exprs =
        List.map
          (fun (ld : label_declaration) ->
            let fname = Ast_builder.Default.estring ~loc ld.pld_name.txt in
            let ftype =
              Ast_builder.Default.estring
                ~loc
                (type_name_of_core_type ld.pld_type)
            in
            let fmut =
              Ast_builder.Default.ebool ~loc (ld.pld_mutable = Mutable)
            in
            [%expr
              {
                Sarek_registry.field_name = [%e fname];
                field_type = [%e ftype];
                field_mutable = [%e fmut];
              }])
          labels
      in
      let fields_list = Ast_builder.Default.elist ~loc field_exprs in
      let size = calc_type_size labels in
      let size_expr = Ast_builder.Default.eint ~loc size in
      [
        [%stri
          let () =
            Sarek_registry.register_record
              [%e full_name_expr]
              ~fields:[%e fields_list]
              ~size:[%e size_expr]];
      ]
  | Ptype_variant constrs ->
      (* Build constructor info list *)
      let ctor_exprs =
        List.map
          (fun (cd : constructor_declaration) ->
            let cname = Ast_builder.Default.estring ~loc cd.pcd_name.txt in
            let carg =
              match Sarek_ppx_compat.constructor_args_view cd.pcd_args with
              | `Tuple [] -> [%expr None]
              | `Tuple [t] ->
                  let tname =
                    Ast_builder.Default.estring ~loc (type_name_of_core_type t)
                  in
                  [%expr Some [%e tname]]
              | `Tuple _ -> [%expr Some "tuple"] (* Simplified for now *)
              | `Record _ -> [%expr Some "record"]
              (* Inline record *)
            in
            [%expr
              {Sarek_registry.ctor_name = [%e cname]; ctor_arg_type = [%e carg]}])
          constrs
      in
      let ctors_list = Ast_builder.Default.elist ~loc ctor_exprs in
      [
        [%stri
          let () =
            Sarek_registry.register_variant
              [%e full_name_expr]
              ~constructors:[%e ctors_list]];
      ]
  | _ -> []

(* Context-free rule to capture [@@sarek.type] before kernel expansion *)
let sarek_type_rule =
  Context_free.Rule.attr_str_type_decl
    sarek_type_attr
    (fun ~ctxt _rec_flag decls payloads ->
      let loc = Expansion_context.Deriver.derived_item_loc ctxt in
      let generated =
        List.concat_map
          (fun (td, payload) ->
            match payload with
            | Some () ->
                register_sarek_type_decl ~loc:td.ptype_loc td ;
                (* Generate field accessor functions for compile-time validation *)
                let accessors = generate_field_accessors ~loc td in
                (* Generate <name>_custom value for SPOC Vector.Custom *)
                let custom_val = generate_custom_value ~loc td in
                (* Generate <name>_custom value for Spoc_core.Vector.custom_type *)
                let custom_ir_val = generate_custom_value ~loc td in
                (* Generate runtime registration code for cross-module composability.
                   This follows the ppx_deriving pattern: the PPX generates OCaml code
                   that registers the type at module initialization time. When another
                   module depends on this library, the registration runs before any
                   kernels are JIT-compiled, making the type info available. *)
                let registration = generate_type_registration ~loc td in
                (* Generate interpreter helpers for type-safe value conversion. *)
                let interp_helpers = generate_interp_helpers ~loc td in
                accessors @ custom_val @ custom_ir_val @ registration
                @ interp_helpers
            | None -> [])
          (List.combine decls payloads)
      in
      generated)

let sarek_type_private_rule =
  Context_free.Rule.attr_str_type_decl
    sarek_type_private_attr
    (fun ~ctxt:_ _rec_flag decls payloads ->
      List.iter2
        (fun td payload ->
          match payload with
          | Some () -> register_sarek_type_decl ~loc:td.ptype_loc td
          | None -> ())
        decls
        payloads ;
      [])

(* NOTE: %sarek_intrinsic and %sarek_extend are handled by sarek_ppx_intrinsic.
   This allows breaking the circular dependency between sarek_ppx and sarek_stdlib.
   sarek_stdlib uses sarek_ppx_intrinsic, and sarek_ppx links sarek_stdlib. *)

(** The main kernel expansion function *)
let expand_kernel ~ctxt payload : expression =
  let loc = Expansion_context.Extension.extension_point_loc ctxt in
  Sarek_debug.log_to_file
    (Printf.sprintf "=== expand_kernel: %s ===" loc.loc_start.pos_fname) ;
  Sarek_debug.log "expand_kernel: %s" loc.loc_start.pos_fname ;

  try
    (* Scan the current file for [@sarek.module] and [@@sarek.type] declarations.
       This is needed because the impl pass (process_structure_for_module_items)
       runs AFTER extensions are expanded, so we need to scan now. *)
    let current_file = loc.loc_start.pos_fname in
    (* A scan failure is reported via eprintf as a side effect, so its return
       value is not needed here. A refusal of a declaration in the current file
       (Parse_error_exn, or an already-located Location.Error) is the
       exception: it is re-raised to the handler below, which reports it at its
       own location, instead of surfacing later as an unrelated unbound variable
       (issue #391). *)
    if Sys.file_exists current_file then
      ignore
        (scan_file_for_sarek_types ~reraise_parse_errors:true current_file
          : string option) ;
    (* Types and module items registered in the current compilation unit.
       Registration conses, so the refs hold items in REVERSE declaration
       order; restore file order here - module items are typed sequentially
       (Sarek_typer.add_module_items), so a helper calling an earlier helper
       needs its callee to appear first. *)
    let pre_types = dedup_tdecls (List.rev !registered_types) in
    let local_mods = dedup_mods (List.rev !registered_mods) in
    (* Also include module items from the registry (populated by linked libraries) *)
    let registry_mods =
      List.map
        (fun (info : Sarek_ppx_registry.module_item_info) -> info.mi_item)
        (Sarek_ppx_registry.all_module_items ())
    in
    let pre_mods = dedup_mods (local_mods @ registry_mods) in
    Sarek_debug.log
      "pre_mods count=%d (local=%d, registry=%d)"
      (List.length pre_mods)
      (List.length local_mods)
      (List.length registry_mods) ;
    if Sarek_debug.enabled then begin
      Sarek_debug.log "  local_mods:" ;
      List.iter
        (fun m ->
          match m with
          | Sarek_ast.MFun (name, _, _, _) -> Sarek_debug.log "    fun %s" name
          | Sarek_ast.MConst (name, _, _) -> Sarek_debug.log "    const %s" name)
        local_mods ;
      Sarek_debug.log "  registry_mods:" ;
      List.iter
        (fun m ->
          match m with
          | Sarek_ast.MFun (name, _, _, _) -> Sarek_debug.log "    fun %s" name
          | Sarek_ast.MConst (name, _, _) -> Sarek_debug.log "    const %s" name)
        registry_mods
    end ;
    (* 1. Parse the PPX payload to Sarek AST *)
    Sarek_debug.log_enter "parse_payload" ;
    let ast = Sarek_parse.parse_payload payload in
    Sarek_debug.log_exit "parse_payload" ;
    let ast =
      {
        ast with
        Sarek_ast.kern_types = pre_types @ ast.kern_types;
        (* Merge module items from registry and local scope into the kernel. *)
        kern_module_items = pre_mods @ ast.kern_module_items;
        (* External items are prepended first, then inline items from payload.
           Track how many are external so native code gen can skip them. *)
        kern_external_item_count = List.length pre_mods;
      }
    in
    if Sarek_debug.enabled then begin
      Sarek_debug.log
        "  merged module_items count=%d"
        (List.length ast.kern_module_items) ;
      List.iter
        (fun m ->
          match m with
          | Sarek_ast.MFun (name, _, _, _) -> Sarek_debug.log "    fun %s" name
          | Sarek_ast.MConst (name, _, _) -> Sarek_debug.log "    const %s" name)
        ast.kern_module_items
    end ;

    (* 2. Set up the typing environment with stdlib *)
    let env = Sarek_env.(empty |> with_stdlib) in

    (* 3. Type inference *)
    Sarek_debug.log_to_file "  step 3: type inference start" ;
    Sarek_debug.log_enter "infer_kernel" ;
    match Sarek_typer.infer_kernel env ast with
    | Error errors ->
        (* Report the first error with location - this raises an exception *)
        Sarek_error.report_errors errors ;
        (* Unreachable: report_errors raises Location.Error *)
        failwith "Unreachable: report_errors should have raised an exception"
    | Ok tkernel -> (
        Sarek_debug.log_to_file "  step 3: type inference done" ;
        Sarek_debug.log_exit "infer_kernel" ;
        (* 4. Convergence analysis - check barrier safety *)
        Sarek_debug.log_to_file "  step 4: convergence check start" ;
        match Sarek_convergence.check_kernel tkernel with
        | Error (err :: _) ->
            (* Raise as Sarek_error to be caught by the handler below *)
            raise (Sarek_error.Sarek_error err)
        | Error [] | Ok () ->
            Sarek_debug.log_to_file "  step 4: convergence check done" ;
            (* 5. Monomorphization pass - specialize polymorphic functions *)
            Sarek_debug.log_to_file "  step 5: monomorphization start" ;
            Sarek_debug.log_enter "monomorphize" ;
            let tkernel = Sarek_mono.monomorphize tkernel in
            Sarek_debug.log_to_file "  step 5: monomorphization done" ;
            Sarek_debug.log_exit "monomorphize" ;

            (* 5b. Defunctionalization pass (Tier 0) - eliminate first-class
               function values bound to `let` variables by distributing
               applications into if/match selectors, so lowering only ever
               sees directly-named callees. See Sarek_defunc.ml. *)
            Sarek_debug.log_to_file "  step 5b: defunctionalization start" ;
            Sarek_debug.log_enter "defunctionalize" ;
            let tkernel = Sarek_defunc.defunctionalize tkernel in
            Sarek_debug.log_to_file "  step 5b: defunctionalization done" ;
            Sarek_debug.log_exit "defunctionalize" ;

            (* 6. Tail recursion elimination pass (for GPU code) *)
            (* Keep original kernel for native OCaml which handles recursion *)
            let native_kernel = tkernel in
            Sarek_debug.log_to_file "  step 6: tailrec transform start" ;
            Sarek_debug.log_enter "transform_kernel" ;
            let tkernel = Sarek_tailrec.transform_kernel tkernel in
            Sarek_debug.log_to_file "  step 6: tailrec transform done" ;
            Sarek_debug.log_exit "transform_kernel" ;

            (* 6b. Static tag erasure (L14, scoped tier) - device path only.
               Erase statically-known variant tags from kernel-local slots
               before lowering; [native_kernel] captured above keeps the tag
               and stays the OCaml reference. See Sarek_tag_erasure.ml. *)
            Sarek_debug.log_to_file "  step 6b: tag erasure start" ;
            Sarek_debug.log_enter "erase_tags" ;
            let tkernel = Sarek_tag_erasure.erase_tags tkernel in
            Sarek_debug.log_to_file "  step 6b: tag erasure done" ;
            Sarek_debug.log_exit "erase_tags" ;

            (* 7. Lower to Sarek_ir *)
            let kern_name = Option.value ~default:"anon" tkernel.tkern_name in
            Sarek_debug.log_to_file
              (Printf.sprintf "[%s] step 7: IR lowering start" kern_name) ;
            Sarek_debug.log_enter "lower_kernel" ;
            let t0 = Unix.gettimeofday () in
            let kernel =
              try Sarek_lower_ir.lower_kernel tkernel
              with e ->
                Sarek_debug.log_to_file
                  (Printf.sprintf
                     "[%s] step 7: IR lowering failed: %s"
                     kern_name
                     (Printexc.to_string e)) ;
                Sarek_debug.log_exit "lower_kernel (failed)" ;
                Location.raise_errorf
                  ~loc
                  "Kernel lowering failed: %s"
                  (Printexc.to_string e)
            in
            let t1 = Unix.gettimeofday () in
            Sarek_debug.log_to_file
              (Printf.sprintf
                 "[%s] step 7: IR lowering done (%.3fs)"
                 kern_name
                 (t1 -. t0)) ;
            Sarek_debug.log_exit "lower_kernel" ;

            (* 8. Quote the IR back to OCaml *)
            Sarek_debug.log_to_file
              (Printf.sprintf "[%s] step 8: quote start" kern_name) ;
            let t0 = Unix.gettimeofday () in
            let result =
              Sarek_quote.quote_kernel
                ~loc
                ~native_kernel
                ~ir_opt:kernel
                tkernel
            in
            (* 8b. Matrix-product advice (an OCaml alert per GEMM nest that
               matrix units could compute; specs/matrix-pattern-advice.md). *)
            let name =
              match tkernel.tkern_name with
              | Some n -> Some n
              | None ->
                  Code_path.enclosing_value
                    (Expansion_context.Extension.code_path ctxt)
            in
            let result =
              Sarek_matrix_alert.wrap
                ~kernel_loc:loc
                ~payload
                ?name
                kernel
                result
            in
            let t1 = Unix.gettimeofday () in
            Sarek_debug.log_to_file
              (Printf.sprintf
                 "[%s] step 8: quote done (%.3fs)"
                 kern_name
                 (t1 -. t0)) ;
            result)
  with
  | Sarek_parse.Parse_error_exn (msg, ploc) -> raise_parse_error msg ploc
  | Sarek_error.Sarek_error e ->
      let eloc = Sarek_ast.loc_to_ppxlib (Sarek_error.error_loc e) in
      Location.raise_errorf ~loc:eloc "%a" Sarek_error.pp_error e
  | Location.Error err as e
    when (Location.Error.get_location err).loc_start.pos_cnum >= 0
         && Location.Error.get_location err <> Location.none ->
      (* An already-located diagnostic (this is how [Sarek_error.report_errors]
         surfaces typer errors). The catch-all below used to swallow it and
         re-report it as "Sarek internal error: <text>" pinned to the WHOLE
         [%kernel] payload, discarding the sub-expression location the typer had
         computed. Re-raise it untouched so the caret lands on the offending
         operator.

         GUARDED on the location being real: several lowering-time raisers
         (lower_param's parameter-shape gate, for one) use
         [~loc:Location.none] because the node they reject carries no location.
         Re-raising those untouched would point the caret at line 1 — worse than
         the kernel's own location. Those fall through to the catch-all below,
         which is exactly what they got before. *)
      raise e
  | e ->
      Location.raise_errorf
        ~loc
        "Sarek internal error: %s"
        (Printexc.to_string e)

(** The [%kernel ...] extension for expressions *)
let kernel_extension =
  Extension.V3.declare
    "kernel"
    Extension.Context.expression
    Ast_pattern.(single_expr_payload __)
    expand_kernel

(* ==========================================================================
   Single-source real64 kernels ([%kernel.real64 ...], palier B)

   Authors write ONE kernel body over an abstract [real64 vector] element type
   using +. -. *. /. and sqrt. The extension expands the SAME surface AST TWICE
   - once as a native IEEE-754 float64 kernel, once as a df64 double-float
   kernel - and returns the pair [(native, fallback)]. Both variants are then
   the ordinary [%kernel] outputs Sarek_real64.select / kernel_ir already know
   how to consume: no IR or codegen change, everything downstream is reused.

   The df64 substitution maps arithmetic operators and sqrt to the df64 helper
   calls, G-suffix literals to df64 records, the element type to Sarek_df64.df64,
   and REJECTS constructs df64 lacks (transcendentals) with a clear error. The
   native substitution maps sqrt to Float64.sqrt and rejects the same
   unsupported set (real64 promises neither path more than the intersection).
   ========================================================================== *)
module Real64_lowering = struct
  (* real64's op set is the INTERSECTION of the native-f64 and df64 substrates.
     df64 has no transcendentals, so reject them at expansion rather than
     lowering only one variant of the pair. *)
  let unsupported_ops =
    [
      "sin";
      "cos";
      "tan";
      "asin";
      "acos";
      "atan";
      "atan2";
      "sinh";
      "cosh";
      "tanh";
      "exp";
      "expm1";
      "log";
      "log2";
      "log10";
      "log1p";
      "pow";
      "**";
      "cbrt";
      "hypot";
      "fabs";
      "floor";
      "ceil";
      "round";
      "trunc";
    ]

  let arith_fn = function
    | "+." -> Some "df64_add"
    | "-." -> Some "df64_sub"
    | "*." -> Some "df64_mul"
    | "/." -> Some "df64_div"
    | _ -> None

  (* real64 element type -> concrete substrate element type in every core-type
     position (kernel param annotations, let-bound annotations, ...). *)
  let subst_type (replacement : Longident.t) =
    object
      inherit Ast_traverse.map as super

      method! core_type ct =
        let ct = super#core_type ct in
        match ct.ptyp_desc with
        | Ptyp_constr ({txt = Lident "real64"; loc}, args) ->
            {ct with ptyp_desc = Ptyp_constr ({txt = replacement; loc}, args)}
        | _ -> ct
    end

  let ident ~loc name =
    Ast_builder.Default.pexp_ident ~loc {txt = Lident name; loc}

  (* TWO sigils in the format string below, one on screen, and that is correct:
     kernel.real64 is declared in Extension.Context.expression, so the user
     writes [%kernel.real64 ...] with a single '%'. The first backlog-193 sweep
     doubled it to four on the flat rule "a doubled sigil in a Format string is a
     bug", which turned a true message into one naming a structure-item
     extension that does not exist. *)
  let reject_unsupported ~loc op =
    Location.raise_errorf
      ~loc
      "[%%kernel.real64]: operation '%s' is not part of the real64 contract. \
       real64 exposes only +. -. *. /. and sqrt (the intersection of the \
       native-f64 and df64 fallback substrates; the df64 fallback has no \
       transcendentals)."
      op

  (* df64 fallback body: operators and sqrt become df64 helper calls, G-suffix
     literals become df64 records, transcendentals are rejected. *)
  let df64_expr =
    object (self)
      inherit Ast_traverse.map as super

      method! expression e =
        let loc = e.pexp_loc in
        match e.pexp_desc with
        | Pexp_apply
            ( {pexp_desc = Pexp_ident {txt = Lident op; _}; _},
              [(Nolabel, a); (Nolabel, b)] )
          when arith_fn op <> None ->
            let fn = Option.get (arith_fn op) in
            Ast_builder.Default.eapply
              ~loc
              (ident ~loc fn)
              [self#expression a; self#expression b]
        | Pexp_apply
            ( {pexp_desc = Pexp_ident {txt = Lident "sqrt"; _}; _},
              [(Nolabel, x)] ) ->
            Ast_builder.Default.eapply
              ~loc
              (ident ~loc "df64_sqrt")
              [self#expression x]
        | Pexp_apply
            ({pexp_desc = Pexp_ident {txt = Lident op; loc = oloc}; _}, _)
          when List.mem op unsupported_ops ->
            reject_unsupported ~loc:oloc op
        | Pexp_constant (Pconst_float (s, (Some 'g' | Some 'G'))) ->
            (* Faithful two-float32 split of the binary64 literal into a df64
               record {hi; lo}: hi carries the leading ~24 bits, lo the next. *)
            let round_f32 x = Int32.float_of_bits (Int32.bits_of_float x) in
            let x = float_of_string s in
            let hi = round_f32 x in
            let lo = round_f32 (x -. hi) in
            let flit v =
              Ast_builder.Default.pexp_constant
                ~loc
                (Pconst_float (Printf.sprintf "%h" v, None))
            in
            Ast_builder.Default.pexp_record
              ~loc
              [
                ({txt = Lident "hi"; loc}, flit hi);
                ({txt = Lident "lo"; loc}, flit lo);
              ]
              None
        | _ -> super#expression e
    end

  (* Native f64 body: sqrt -> Float64.sqrt, transcendentals rejected. Operators
     and G-suffix literals lower unchanged (float64). *)
  let native_expr =
    object (self)
      inherit Ast_traverse.map as super

      method! expression e =
        let loc = e.pexp_loc in
        match e.pexp_desc with
        | Pexp_apply
            ( {pexp_desc = Pexp_ident {txt = Lident "sqrt"; _}; _},
              [(Nolabel, x)] ) ->
            Ast_builder.Default.eapply
              ~loc
              (Ast_builder.Default.pexp_ident
                 ~loc
                 {txt = Ldot (Lident "Float64", "sqrt"); loc})
              [self#expression x]
        | Pexp_apply
            ({pexp_desc = Pexp_ident {txt = Lident op; loc = oloc}; _}, _)
          when List.mem op unsupported_ops ->
            reject_unsupported ~loc:oloc op
        | _ -> super#expression e
    end

  (* Inject a [let open M in] around the innermost function body so the
     substrate's ops (df64_* helpers, float64 operators) resolve exactly as in
     a hand-written body. *)
  let open_in_body modname (e : expression) : expression =
    let mk_open (body : expression) : expression =
      let loc = body.pexp_loc in
      let md : module_expr =
        {
          pmod_desc = Pmod_ident {txt = Longident.Lident modname; loc};
          pmod_loc = loc;
          pmod_attributes = [];
        }
      in
      let od : open_declaration =
        {
          popen_expr = md;
          popen_override = Fresh;
          popen_loc = loc;
          popen_attributes = [];
        }
      in
      {body with pexp_desc = Pexp_open (od, body)}
    in
    let rec wrap (fn : expression) : expression =
      match fn.pexp_desc with
      | Pexp_function (params, constr, Pfunction_body body) ->
          let body' =
            match body.pexp_desc with
            (* nested [fun a -> fun b -> ...]: descend to the real body *)
            | Pexp_function _ -> wrap body
            | _ -> mk_open body
          in
          {
            fn with
            pexp_desc = Pexp_function (params, constr, Pfunction_body body');
          }
      (* not a function: expand_kernel will report "Kernel must be a function" *)
      | _ -> fn
    in
    wrap e

  let build_variant ~(expr_map : Ast_traverse.map) ~replacement ~open_mod
      (payload : expression) =
    let e = expr_map#expression payload in
    let e = (subst_type replacement)#expression e in
    open_in_body open_mod e
end

(** [%kernel.real64 ...] - single-source dual lowering (palier B). See the
    [Real64_lowering] module comment above. Returns the [(native, fallback)]
    kernel pair; consume it with {!Sarek_real64.kernel_ir}. *)
let expand_kernel_real64 ~ctxt (payload : expression) : expression =
  let loc = payload.pexp_loc in
  let native =
    Real64_lowering.build_variant
      ~expr_map:Real64_lowering.native_expr
      ~replacement:(Lident "float64")
      ~open_mod:"Sarek_float64"
      payload
  in
  let fallback =
    Real64_lowering.build_variant
      ~expr_map:Real64_lowering.df64_expr
      ~replacement:(Ldot (Lident "Sarek_df64", "df64"))
      ~open_mod:"Sarek_df64"
      payload
  in
  let native_k = expand_kernel ~ctxt native in
  let fallback_k = expand_kernel ~ctxt fallback in
  [%expr [%e native_k], [%e fallback_k]]

(** The [%kernel.real64 ...] extension for expressions (palier B). *)
let kernel_real64_extension =
  Extension.V3.declare
    "kernel.real64"
    Extension.Context.expression
    Ast_pattern.(single_expr_payload __)
    expand_kernel_real64

(** Register sarek.module bindings on any structure we process, so libraries can
    publish module items for use in kernels.

    This generates registration code that runs at module initialization time,
    registering the items in Sarek_ppx_registry. This allows cross-module
    references: a library can define [@sarek.module] items and link with the PPX
    so they become available to kernels in other compilation units. *)
let process_structure_for_module_items (str : structure) : structure =
  let process_vb ~is_rec vb =
    try
      let has_attr name a = String.equal a.attr_name.txt name in
      let is_private =
        List.exists (has_attr "sarek.module_private") vb.pvb_attributes
      in
      if List.exists (has_attr "sarek.module") vb.pvb_attributes || is_private
      then (
        let loc = vb.pvb_loc in
        let name =
          match Sarek_parse.extract_name_from_pattern vb.pvb_pat with
          | Some n -> n
          | None ->
              Location.raise_errorf
                ~loc:vb.pvb_pat.ppat_loc
                "Expected variable name"
        in
        let ty = Sarek_parse.extract_type_from_pattern vb.pvb_pat in
        let item =
          match Sarek_parse.collect_fun_params vb.pvb_expr with
          | params, Some (Fun_body body_expr) when params <> [] ->
              let params =
                List.map
                  (fun p ->
                    Sarek_parse.extract_param_from_pattern
                      (Sarek_parse.pattern_of_param p))
                  params
              in
              let body = Sarek_parse.parse_expression body_expr in
              Sarek_ast.MFun (name, is_rec, params, body)
          | _, Some (Fun_cases _) ->
              Location.raise_errorf
                ~loc:vb.pvb_expr.pexp_loc
                "Pattern-matching functions are not supported for \
                 [@sarek.module]"
          | _ ->
              let value = Sarek_parse.parse_expression vb.pvb_expr in
              let ty =
                match ty with
                | Some t -> t
                | None ->
                    Location.raise_errorf
                      ~loc:vb.pvb_pat.ppat_loc
                      "[@sarek.module] constants require a type annotation"
              in
              Sarek_ast.MConst (name, ty, value)
        in
        (* Register locally for this compilation unit *)
        register_sarek_module_item ~loc item ;
        (* For non-private items, generate registration code for cross-module use *)
        if is_private then None
        else
          let module_name = module_name_of_loc loc in
          let name_str = Ast_builder.Default.estring ~loc name in
          let module_name_str = Ast_builder.Default.estring ~loc module_name in
          let item_expr = Sarek_quote.quote_sarek_module_item ~loc item in
          Some
            [%stri
              let () =
                Sarek_ppx_registry.register_module_item
                  (Sarek_ppx_registry.make_module_item_info
                     ~name:[%e name_str]
                     ~module_name:[%e module_name_str]
                     ~item:[%e item_expr])])
      else None
    with Sarek_parse.Parse_error_exn (msg, ploc) -> raise_parse_error msg ploc
  in
  let extra_items =
    List.filter_map
      (fun item ->
        match item.pstr_desc with
        | Pstr_value (rf, vbs) ->
            let is_rec = rf = Recursive in
            let registrations = List.filter_map (process_vb ~is_rec) vbs in
            if registrations = [] then None else Some registrations
        | _ -> None)
      str
    |> List.flatten
  in
  str @ extra_items

(** [%%sarek_include "path/to/file.ml"] - Include types and module items from
    another file.

    This scans the specified file for [@@sarek.type] and [@sarek.module]
    declarations and registers them for use in kernels in the current file. The
    path is relative to the current file's directory.

    Declared in [Extension.Context.structure_item], so the bracketed spelling
    takes TWO percent signs; the single-% [%sarek_include "f.ml"] is a
    structure-level expression and is refused as an uninterpreted extension. The
    [let%sarek_include] form below is the same structure-item extension.

    Usage: [%%sarek_include "registered_defs.ml"], or
    [let%sarek_include _ = "registered_defs.ml"] as every call site in this tree
    writes it.

    let kernel =
    [%kernel fun ... -> let open Registered_defs in ... use types and functions
     from registered_defs.ml ... ] *)
let expand_sarek_include ~ctxt payload =
  let loc = Expansion_context.Extension.extension_point_loc ctxt in
  (* Extract path string from various payload forms *)
  let extract_path () =
    match payload with
    (* [%sarek_include "path"] *)
    | PStr
        [
          {
            pstr_desc =
              Pstr_eval
                ({pexp_desc = Pexp_constant (Pconst_string (path, _, _)); _}, _);
            _;
          };
        ] ->
        Some path
    (* let%sarek_include _ = "path" *)
    | PStr
        [
          {
            pstr_desc =
              Pstr_value
                ( _,
                  [
                    {
                      pvb_expr =
                        {
                          pexp_desc = Pexp_constant (Pconst_string (path, _, _));
                          _;
                        };
                      _;
                    };
                  ] );
            _;
          };
        ] ->
        Some path
    | _ -> None
  in
  match extract_path () with
  | Some path ->
      (* Resolve path relative to current file *)
      let current_file = loc.loc_start.pos_fname in
      let dir0 = Filename.dirname current_file in
      let dir =
        if Filename.is_relative dir0 then Filename.concat (Sys.getcwd ()) dir0
        else dir0
      in
      let rec find_repo_root d =
        let marker = Filename.concat d "dune-project" in
        if Sys.file_exists marker then Some d
        else
          let parent = Filename.dirname d in
          if String.equal d parent then None else find_repo_root parent
      in
      let rec find_build_root d =
        let parent = Filename.dirname d in
        if String.equal d parent then None
        else if String.equal (Filename.basename d) "_build" then Some parent
        else find_build_root parent
      in
      let resolve_relative base_dir p =
        if Filename.is_relative p then Filename.concat base_dir p else p
      in
      let full_path = resolve_relative dir path in
      (* When dune runs the PPX from _build/... the source path can be rewritten.
         Collect plausible candidates and pick the first that exists. *)
      let parts = String.split_on_char '/' full_path in
      let rec drop_build = function
        | "_build" :: _ctx :: rest -> Some (String.concat "/" rest)
        | _ :: tl -> drop_build tl
        | [] -> None
      in
      let build_root = find_build_root dir in
      let repo_root = find_repo_root dir in
      let candidates =
        List.filter_map
          (fun p -> p)
          [
            Some full_path;
            (* Strip _build/<ctx>/ prefix if present *)
            (match drop_build parts with
            | Some rel -> (
                match build_root with
                | Some root -> Some (Filename.concat root rel)
                | None -> Some (Filename.concat (Sys.getcwd ()) rel))
            | None -> None);
            (* Same drop_build, but anchored at repository root if found *)
            (match drop_build parts with
            | Some rel -> (
                match repo_root with
                | Some root -> Some (Filename.concat root rel)
                | None -> None)
            | None -> None);
            (* If still not found, try resolving relative to the repo root *)
            (match build_root with
            | Some root when Filename.is_relative path ->
                Some (Filename.concat root path)
            | _ -> None);
            (* Fallback to cwd *)
            (if Filename.is_relative path then
               Some (Filename.concat (Sys.getcwd ()) path)
             else None);
          ]
      in
      let full_path =
        match List.find_opt Sys.file_exists candidates with
        | Some p -> p
        | None -> full_path
      in
      if Sarek_debug.enabled then
        Sarek_debug.log
          "sarek_include: scanning %s (exists=%b)"
          full_path
          (Sys.file_exists full_path) ;
      (* Scan the file for types and module items. scan_file_for_sarek_types
         never raises (see its doc comment) - it reports failures via
         eprintf as a side effect instead, so this file's compilation
         succeeds even if the included file was
         unreadable/unparseable/mis-annotated. *)
      ignore (scan_file_for_sarek_types full_path : string option) ;
      (* Return empty structure item - the side effect is registration *)
      [%stri let () = ()]
  (* Four sigils in the format string below, two on screen. It is a Format
     string, so "%%" prints a single "%" -- and sarek_include is declared in
     Extension.Context.structure_item, so the single-% spelling
     [%sarek_include "f.ml"] is NOT this extension: it parses as a
     structure-level expression and comes back "Uninterpreted extension
     'sarek_include'" (measured both ways). The let%-form is the one single-%
     spelling that IS this extension (let%foo at structure level is a
     Pstr_extension), and it is what every call site in this tree writes, so both
     are named. *)
  | None ->
      Location.raise_errorf
        ~loc
        "[%%%%sarek_include] expects a string path, e.g. [%%%%sarek_include \
         \"file.ml\"] or let%%sarek_include _ = \"file.ml\""

let sarek_include_extension =
  Extension.V3.declare
    "sarek_include"
    Extension.Context.structure_item
    Ast_pattern.(pstr __)
    (fun ~ctxt payload -> expand_sarek_include ~ctxt (PStr payload))

(** Register the transformation *)
let () =
  let rules =
    [
      sarek_type_rule;
      sarek_type_private_rule;
      Context_free.Rule.extension kernel_extension;
      Context_free.Rule.extension kernel_real64_extension;
      Context_free.Rule.extension sarek_include_extension;
      (* NOTE: %sarek_intrinsic and %sarek_extend are handled by sarek_ppx_intrinsic *)
    ]
  in
  Driver.register_transformation
    ~rules
    ~impl:process_structure_for_module_items
    "sarek_ppx"
