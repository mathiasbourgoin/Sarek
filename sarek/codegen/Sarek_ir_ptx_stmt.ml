(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** PTX statement emitter: emit_stmt and emit_assign.

    Translates Sarek IR statements to PTX instruction sequences. All emitters
    mutate [buf] and [alloc] as side effects. *)

open Sarek_ir_types
open Sarek_ir_ptx_types
open Sarek_ir_ptx_mem
open Sarek_ir_ptx_expr

(** Refuse a [.shared]/[.local] array whose element type is a record or a
    variant, BY NAME (backlog-206).

    The refusal itself is not new and is not being lifted here: PTX has no
    struct type, so an aggregate element would need byte-offset addressing in
    the state space, which {!Sarek_ir_ptx_mem.emit_agg_elem_addr} refuses on
    purpose ("aggregate elements are supported in global vectors only"). What
    was wrong is what the user saw. The declaration path reached
    [ptx_btype_of_elttype], whose refusal read "PTX codegen: unsupported
    construct: btype of custom type" — no array, no type, no mention of shared
    memory, and identical for the two unrelated call sites that reach it.
    Measured verbatim on two ZLUDA devices for [let%shared (s : tri) = 4l].
    Since the same program COMPILES AND RUNS on the Interpreter, Native, OpenCL
    and Vulkan after this branch's fixes, "PTX cannot do this one" is the single
    thing the message has to convey, and it did not.

    [what] is the state-space word used in the message ("shared" / "local") and
    must match the declaration being emitted; it is passed rather than derived
    so the two call sites below cannot both say "shared". *)
let refuse_aggregate_state_space_array ~what ~(name : string) (elt : elttype) :
    unit =
  match elt with
  | TRecord (tyname, _) | TVariant (tyname, _) ->
      unsupported
        (Printf.sprintf
           "%s-memory array '%s' has element type '%s', a record or variant. \
            PTX has no struct type and this backend addresses aggregates only \
            in global vectors, so an aggregate %s array cannot be declared. \
            Pass the data as a vector parameter, or declare one scalar %s \
            array per field."
           what
           name
           tyname
           what
           what)
  | TInt32 | TInt64 | TFloat16 | TFloat32 | TFloat64 | TUint8 | TInt8 | TBool
  | TUnit | TArray _ | TVec _ ->
      ()

(** What the emitter knows about [let v = e] that lets an array index fold: a
    literal ([const_vars]), a register nobody writes ([stable_vars]), and
    [a + c] with [a] such a register ([affine_vars]). Called after [e] is
    emitted.

    A name the kernel assigns anywhere ([alloc.assigned_vars]) gets no fact at
    all: a folded use emitted before the write would still read the folded
    register after the loop back-edge, so the later [forget_name] is too late.
*)
let record_let_facts alloc ~(mutable_ : bool) (v : var) (e : expr) : unit =
  let name = v.var_name in
  forget_name alloc name ;
  if (not mutable_) && not (Hashtbl.mem alloc.assigned_vars name) then begin
    (match range_of alloc e with
    | Some r -> Hashtbl.replace alloc.range_vars name r
    | None -> ()) ;
    (match e with
    | EConst (CInt32 n) ->
        Hashtbl.replace alloc.const_vars name (Int32.to_int n)
    | _ -> (
        match split_offset alloc e with
        | Some (EVar a), c
          when c <> 0 && Hashtbl.mem alloc.stable_vars a.var_name ->
            Hashtbl.replace alloc.affine_vars name (a, c)
        | _ -> ())) ;
    (* A [let] of a bare variable (or a no-op cast of one) shares that
       variable's register, so only a computed value has one of its own. *)
    match e with
    | EBinop _ | EUnop _ | EArrayRead _ | EArrayReadExpr _ ->
        Hashtbl.replace alloc.stable_vars name ()
    | EIntrinsic
        ( _,
          ( "thread_idx_x" | "thread_idx_y" | "thread_idx_z" | "block_idx_x"
          | "block_idx_y" | "block_idx_z" | "block_dim_x" | "block_dim_y"
          | "block_dim_z" | "grid_dim_x" | "grid_dim_y" | "grid_dim_z" ),
          [] ) ->
        (* special-register reads: always a register of their own; other
           intrinsics (a cast to int32, say) may return their operand's *)
        Hashtbl.replace alloc.stable_vars name ()
    | _ -> ()
  end

(** Bind [name] for the duration of [f], then put the previous entries back.

    The env binding and the array registration ([arr_elt_types],
    [arr_memspaces], and [array_lens]) are all scoped: an inner shared/local
    array can shadow an outer scalar of the same name. The address facts (#540)
    are forgotten on exit — a fact recorded for a name whose binding has ended
    must not outlive it, or a later use of a shadowed name folds through the
    dead binding. *)
let with_binding alloc env name b f =
  let prev = Hashtbl.find_opt env name in
  let prev_elt = Hashtbl.find_opt alloc.arr_elt_types name in
  let prev_space = Hashtbl.find_opt alloc.arr_memspaces name in
  let prev_len = Hashtbl.find_opt alloc.array_lens name in
  let restore table prev =
    match prev with
    | Some v -> Hashtbl.replace table name v
    | None -> Hashtbl.remove table name
  in
  Hashtbl.replace env name b ;
  Fun.protect f ~finally:(fun () ->
      restore env prev ;
      restore alloc.arr_elt_types prev_elt ;
      restore alloc.arr_memspaces prev_space ;
      restore alloc.array_lens prev_len ;
      forget_name alloc name)

(** {1 Statement emitter} *)

let rec emit_stmt buf alloc (env : env) (stmt : stmt) : unit =
  match stmt with
  | SEmpty -> ()
  | SSeq stmts -> List.iter (emit_stmt buf alloc env) stmts
  | SLet (v, EArrayCreate (elt, size_e, Shared), body) ->
      (* let%shared lowers to this shape (the PPX never emits DShared decls).
         Declare the array in .shared space and bind its base address. *)
      refuse_aggregate_state_space_array ~what:"shared" ~name:v.var_name elt ;
      let n =
        match size_e with
        | EConst (CInt32 n) when Int32.compare n 0l > 0 -> Int32.to_int n
        | EConst (CInt32 _) ->
            fail
              (Printf.sprintf
                 "PTX codegen: shared array '%s': size must be positive"
                 v.var_name)
        | _ ->
            unsupported
              (Printf.sprintf
                 "shared array '%s' with non-literal size"
                 v.var_name)
      in
      if Hashtbl.mem alloc.declared_arrays v.var_name then
        fail
          (Printf.sprintf
             "PTX codegen: duplicate shared array name '%s'"
             v.var_name) ;
      Hashtbl.replace alloc.declared_arrays v.var_name () ;
      Buffer.add_string
        alloc.shared_decls
        (Printf.sprintf
           "    .shared .align %d .%s %s[%d];\n"
           (shared_align alloc v.var_name elt)
           (ptx_btype_of_elttype elt)
           v.var_name
           n) ;
      let r = new_u32 alloc in
      forget_name alloc v.var_name ;
      with_binding alloc env v.var_name (Scalar r) (fun () ->
          emit buf "mov.u32 %s, %s;" r v.var_name ;
          Hashtbl.replace alloc.arr_memspaces v.var_name SpaceShared ;
          Hashtbl.replace alloc.arr_elt_types v.var_name elt ;
          Hashtbl.replace alloc.array_lens v.var_name n ;
          emit_stmt buf alloc env body)
  | SLet (v, EArrayCreate (elt, size_e, Local), body) ->
      (* create_array n Local: per-thread array in the .local state space
         (stack memory, backed by device memory with caching). Declared like a
         shared array but addressed with 64-bit pointers and ld/st.local.
         Small constant-indexed arrays would be faster fully promoted to
         registers; that optimization pass is future work — this is the
         baseline. *)
      refuse_aggregate_state_space_array ~what:"local" ~name:v.var_name elt ;
      let n =
        match size_e with
        | EConst (CInt32 n) when Int32.compare n 0l > 0 -> Int32.to_int n
        | EConst (CInt32 _) ->
            fail
              (Printf.sprintf
                 "PTX codegen: local array '%s': size must be positive"
                 v.var_name)
        | _ ->
            unsupported
              (Printf.sprintf
                 "local array '%s' with non-literal size"
                 v.var_name)
      in
      if Hashtbl.mem alloc.declared_arrays v.var_name then
        fail
          (Printf.sprintf
             "PTX codegen: duplicate local array name '%s'"
             v.var_name) ;
      Hashtbl.replace alloc.declared_arrays v.var_name () ;
      Buffer.add_string
        alloc.local_decls
        (Printf.sprintf
           "    .local .align %d .%s %s[%d];\n"
           (ptx_align_of_elttype elt)
           (ptx_btype_of_elttype elt)
           v.var_name
           n) ;
      let r = new_u64 alloc in
      forget_name alloc v.var_name ;
      with_binding alloc env v.var_name (Scalar r) (fun () ->
          emit buf "mov.u64 %s, %s;" r v.var_name ;
          Hashtbl.replace alloc.arr_memspaces v.var_name SpaceLocal ;
          Hashtbl.replace alloc.arr_elt_types v.var_name elt ;
          Hashtbl.replace alloc.array_lens v.var_name n ;
          emit_stmt buf alloc env body)
  | SLet (v, EArrayCreate (_, _, Global), _) ->
      unsupported
        (Printf.sprintf
           "Global array creation for '%s' (only Shared and Local are \
            supported; global arrays must be vector parameters)"
           v.var_name)
  | SLet (v, e, body) ->
      (* emit_value: scalar initializers behave exactly as before (Scalar of
         emit_expr's register); record/variant initializers bind their SROA
         register set. *)
      let b = emit_value buf alloc env e in
      (* A bare-variable initializer shares the source's register, in either
         direction: if [v] is assigned later, that write also moves the source;
         if the source is assigned, the source's write also moves [v]. Copy in
         both cases so the two names are independent. The source side scans
         through a no-op cast, into the leaves of a record, tuple or variant
         constructor ([let r = {ix = n}] copies [n]'s value out of [n]'s
         register), and through the base of a field projection ([let v = r.ix]
         copies when [r] is assigned, since [r]'s write also moves its field's
         register). The copy also runs for a non-bare initializer when [v] is
         assigned: a scalar computation already has a register of its own (the
         extra [mov] is dead), but an aggregate constructor binds leaves that
         can alias their operands' registers. Unassigned aliases of unassigned
         sources keep sharing, as before. *)
      let b =
        if
          Hashtbl.mem alloc.assigned_vars v.var_name
          || has_assigned_leaf alloc e
        then copy_binding buf alloc b
        else b
      in
      with_binding alloc env v.var_name b (fun () ->
          record_let_facts alloc ~mutable_:false v e ;
          emit_stmt buf alloc env body)
  | SLetMut (v, e, body) ->
      (* Mutable binding: copy into fresh registers (leaf-wise for
         aggregates). Binding the initializer registers directly would alias
         them — `let mutable acc = y` followed by `acc <- …` would silently
         clobber y. *)
      let b_init = emit_value buf alloc env e in
      with_binding
        alloc
        env
        v.var_name
        (copy_binding buf alloc b_init)
        (fun () ->
          record_let_facts alloc ~mutable_:true v e ;
          emit_stmt buf alloc env body)
  | SAssign (lv, e) -> emit_assign buf alloc env lv e
  | SIf (cond, then_s, else_opt) -> (
      let r_cond = emit_operand buf alloc env "if condition" cond in
      let p = new_pred alloc in
      emit buf "setp.ne.u32 %s, %s, 0;" p r_cond ;
      match else_opt with
      | None ->
          let l_skip = new_label alloc in
          emit buf "@!%s bra %s;" p l_skip ;
          emit_stmt buf alloc env then_s ;
          emit_label buf l_skip
      | Some else_s ->
          let l_else = new_label alloc in
          let l_merge = new_label alloc in
          emit buf "@!%s bra %s;" p l_else ;
          emit_stmt buf alloc env then_s ;
          emit buf "bra %s;" l_merge ;
          emit_label buf l_else ;
          emit_stmt buf alloc env else_s ;
          emit_label buf l_merge)
  | SFor (v, start_e, stop_e, dir, body) ->
      (* OCaml 'for i = a to b' is inclusive. A test-then-increment header lets
         the counter step from [b] to [b + 1]; with [Int32.max_int] that wraps
         to [min_int] and the signed guard never fires (#573). Emit the
         zero-trip check once, then run the body and exit as soon as the counter
         reaches or passes the bound, so it never steps past it. *)
      let r_start = emit_operand buf alloc env "for-loop lower bound" start_e in
      let r_stop_raw =
        emit_operand buf alloc env "for-loop upper bound" stop_e
      in
      (* The bound is evaluated once, like OCaml's [for]. The body can move
         every register it can reach — a name it assigns, or an alias of one:
         a [let] of a bare variable shares the source's register, and a no-op
         cast such as [(hi : int32)] keeps that register too. So the bound is
         always copied into a register of its own, which preserves its
         loop-entry value. *)
      let r_stop =
        let r = new_u32 alloc in
        emit buf "mov.u32 %s, %s;" r r_stop_raw ;
        r
      in
      let r_loop = new_u32 alloc in
      emit buf "mov.u32 %s, %s;" r_loop r_start ;
      with_binding alloc env v.var_name (Scalar r_loop) (fun () ->
          env_bind env v.var_name r_loop ;
          record_let_facts alloc ~mutable_:true v (EConst CUnit) ;
          let l_header = new_label alloc in
          let l_exit = new_label alloc in
          let p = new_pred alloc in
          (match dir with
          | Upto -> emit buf "setp.gt.s32 %s, %s, %s;" p r_loop r_stop
          | Downto -> emit buf "setp.lt.s32 %s, %s, %s;" p r_loop r_stop) ;
          emit buf "@%s bra %s;" p l_exit ;
          emit_label buf l_header ;
          emit_stmt buf alloc env body ;
          (* Reached or passed, not only equal: a hand-built body that assigns
             the counter can step over the bound ([i := i + 2] with a bound of
             4), and an equality test would then run until the counter wraps.
             [ge]/[le] still exit exactly at the bound, so [max_int]/[min_int]
             never wrap. *)
          (match dir with
          | Upto -> emit buf "setp.ge.s32 %s, %s, %s;" p r_loop r_stop
          | Downto -> emit buf "setp.le.s32 %s, %s, %s;" p r_loop r_stop) ;
          emit buf "@%s bra %s;" p l_exit ;
          (match dir with
          | Upto -> emit buf "add.u32 %s, %s, 1;" r_loop r_loop
          | Downto -> emit buf "sub.u32 %s, %s, 1;" r_loop r_loop) ;
          emit buf "bra %s;" l_header ;
          emit_label buf l_exit)
  | SWhile (cond, body) ->
      let l_header = new_label alloc in
      let l_exit = new_label alloc in
      emit_label buf l_header ;
      let r_cond = emit_operand buf alloc env "while condition" cond in
      let p = new_pred alloc in
      emit buf "setp.eq.u32 %s, %s, 0;" p r_cond ;
      emit buf "@%s bra %s;" p l_exit ;
      emit_stmt buf alloc env body ;
      emit buf "bra %s;" l_header ;
      emit_label buf l_exit
  | SBarrier -> emit buf "bar.sync 0;"
  | SWarpBarrier -> emit buf "bar.warp.sync 0xffffffff;"
  | SMemFence -> emit buf "membar.gl;"
  | SReturn e -> (
      match alloc.inline_ret with
      | (ret, l_end) :: _ ->
          (* Inside an inlined helper body: write the result binding (if the
             helper returns a value; leaf-wise movs for aggregates) and branch
             to the inline end label instead of returning from the kernel. *)
          (match ret with
          | None -> ignore (emit_expr buf alloc env e)
          | Some dst ->
              let src = emit_value buf alloc env e in
              mov_binding buf ~src ~dst) ;
          emit buf "bra %s;" l_end
      | [] ->
          ignore (emit_expr buf alloc env e) ;
          emit buf "ret;")
  | SExpr e -> ignore (emit_expr buf alloc env e)
  | SBlock inner -> emit_stmt buf alloc env inner
  | SPragma (_hints, body) ->
      (* PTX has no pragma equivalent; skip the hint and emit the body. *)
      emit_stmt buf alloc env body
  | SMatch (scrut_e, arms) ->
      (* Statement match: same tag branch chain as value-position EMatch
         (FR-022), arm bodies emitted as statements, no result. Payload
         bindings are arm-scoped. *)
      let scrut = emit_value buf alloc env scrut_e in
      (* The pattern variables are bound to the scrutinee's registers. An arm
         that assigns the scrutinee's source (or a pattern variable) would move
         the other name too, so the scrutinee is copied at the match when a
         pattern binds a variable and either side is assigned: OCaml binds the
         pattern variables to the value at the time of the match (#605, the
         [SLet] alias case is #574). Same scan as [SLet]: through a cast, the
         leaves of a constructor and the base of a projection. Otherwise the
         registers are shared, as before. *)
      let pattern_vars = List.concat_map (fun (p, _) -> pattern_names p) arms in
      let scrut =
        if
          pattern_vars <> []
          && (has_assigned_leaf alloc scrut_e
             || List.exists (Hashtbl.mem alloc.assigned_vars) pattern_vars)
        then copy_binding buf alloc scrut
        else scrut
      in
      emit_match_arms
        buf
        alloc
        env
        scrut
        arms
        ~emit_arm:(emit_stmt buf alloc env)
  | SNative {gpu; _} ->
      (* Pass-through: caller must supply valid PTX as the gpu closure. *)
      let code = gpu ~framework:"PTX" in
      Buffer.add_string buf code ;
      if String.length code > 0 && code.[String.length code - 1] <> '\n' then
        Buffer.add_char buf '\n'
  | SCoopmat op -> Sarek_ir_ptx_coopmat.emit_op buf alloc env op

and emit_assign buf alloc (env : env) (lv : lvalue) (e : expr) : unit =
  match lv with
  | LVar v -> (
      forget_name alloc v.var_name ;
      match env_lookup_binding env v.var_name with
      | Scalar r_dst ->
          let r_val = emit_expr buf alloc env e in
          mov_scalar buf ~dst:r_dst ~src:r_val
      | Agg _ as dst ->
          let src = emit_value buf alloc env e in
          mov_binding buf ~src ~dst)
  | LArrayElem (arr_name, idx_expr) when elt_is_aggregate alloc arr_name ->
      emit_agg_elem_assign buf alloc env arr_name idx_expr e
  | LArrayElemExpr (EVar v, idx_expr) when elt_is_aggregate alloc v.var_name ->
      emit_agg_elem_assign buf alloc env v.var_name idx_expr e
  | LArrayElem (arr_name, idx_expr) ->
      let r_base = env_lookup env arr_name in
      let r_val = emit_expr buf alloc env e in
      let idx, off =
        emit_split_index
          ?max_len:(arr_max_len_of alloc arr_name)
          buf
          alloc
          env
          idx_expr
      in
      emit_array_write_at
        buf
        alloc
        r_base
        ~idx
        ~off
        r_val
        (infer_elt_type alloc arr_name)
        ~space:(arr_space_of alloc arr_name)
  | LArrayElemExpr (base_expr, idx_expr) ->
      let r_base = emit_expr buf alloc env base_expr in
      let r_val = emit_expr buf alloc env e in
      let arr_name_opt =
        match base_expr with EVar v -> Some v.var_name | _ -> None
      in
      let max_len = Option.bind arr_name_opt (arr_max_len_of alloc) in
      let idx, off = emit_split_index ?max_len buf alloc env idx_expr in
      let elt_type =
        match arr_name_opt with
        | Some n -> infer_elt_type alloc n
        | None ->
            fail
              "LArrayElemExpr: cannot infer element type from non-variable \
               base expression"
      in
      let space =
        match arr_name_opt with Some n -> arr_space_of alloc n | None -> None
      in
      emit_array_write_at buf alloc r_base ~idx ~off r_val elt_type ~space
  | LRecordField (root, field) -> (
      match split_elem_field_lvalue alloc (LRecordField (root, field)) with
      | Some (arr_name, idx_expr, path) ->
          emit_elem_field_assign buf alloc env arr_name idx_expr path e
      | None -> (
          match resolve_local_field env root field with
          | Scalar r_dst ->
              let r_val = emit_expr buf alloc env e in
              mov_scalar buf ~dst:r_dst ~src:r_val
          | Agg _ as dst ->
              let src = emit_value buf alloc env e in
              mov_binding buf ~src ~dst))

(** Whole-aggregate element write ([v.(i) <- e] where the element type is a
    record/variant). The value binding is materialized FIRST so every load it
    needs (e.g. a whole-element read from an aliasing vector) precedes the first
    store (EC-1 / FR-012); addressing uses the layout byte stride (FR-010).
    Supports [SAssign (LArrayElem, ERecord …)] directly (FR-025). *)
and emit_agg_elem_assign buf alloc env arr_name idx_expr e : unit =
  if is_soa alloc arr_name then begin
    (* SoA: materialize the value first (EC-1), then one coalesced scalar store
       per leaf to its own base. *)
    let b_val = emit_value buf alloc env e in
    let r_idx = emit_expr buf alloc env idx_expr in
    emit_soa_elem_store buf alloc r_idx arr_name b_val
  end
  else begin
    let elt = infer_elt_type alloc arr_name in
    let b_val = emit_value buf alloc env e in
    let r_base = env_lookup env arr_name in
    let r_idx = emit_expr buf alloc env idx_expr in
    let r_addr =
      emit_agg_elem_addr
        buf
        alloc
        r_base
        r_idx
        ~stride:(elt_stride elt)
        ~space:(arr_space_of alloc arr_name)
        ~arr_name
    in
    emit_agg_elem_store buf alloc r_addr ~offset:0 elt b_val
  end

(** When an [LRecordField] chain roots at an element of an aggregate-element
    array ([v.(i).f <- …], possibly nested [v.(i).f.g <- …]), return the array
    name, index expression, and outermost-first field path. *)
and split_elem_field_lvalue alloc lv : (string * expr * string list) option =
  let rec root lv path =
    match lv with
    | LRecordField (inner, f) -> root inner (f :: path)
    | LArrayElem (n, idx) -> Some (n, idx, path)
    | LArrayElemExpr (EVar v, idx) -> Some (v.var_name, idx, path)
    | LArrayElemExpr _ | LVar _ -> None
  in
  match root lv [] with
  | Some (n, idx, path) when elt_is_aggregate alloc n -> Some (n, idx, path)
  | _ -> None

(** Single-field element write ([v.(i).field <- e]): one typed st at
    [base + idx*stride + field_offset] (FR-011). The value is evaluated before
    the address so its loads precede the store (EC-1). *)
and emit_elem_field_assign buf alloc env arr_name idx_expr path e : unit =
  if is_soa alloc arr_name then begin
    (* SoA: value first (EC-1), then one coalesced scalar store at the leaf. *)
    let b_val = emit_value buf alloc env e in
    let r_idx = emit_expr buf alloc env idx_expr in
    emit_soa_field_store buf alloc r_idx arr_name path b_val
  end
  else begin
    let elt = infer_elt_type alloc arr_name in
    let offset, fty = agg_field_path elt path in
    let b_val = emit_value buf alloc env e in
    let r_base = env_lookup env arr_name in
    let r_idx = emit_expr buf alloc env idx_expr in
    let r_addr =
      emit_agg_elem_addr
        buf
        alloc
        r_base
        r_idx
        ~stride:(elt_stride elt)
        ~space:(arr_space_of alloc arr_name)
        ~arr_name
    in
    emit_agg_elem_store buf alloc r_addr ~offset fty b_val
  end

(** Resolve the binding of [root.field] for a LOCAL record lvalue (root chain of
    LVar / nested LRecordField only). Assignments into fields of vector ELEMENTS
    (v.(i).field <- …) are a global-memory feature not yet supported at this
    stage. *)
and resolve_local_field (env : env) (root : lvalue) (field : string) : binding =
  let root_binding =
    match root with
    | LVar v -> env_lookup_binding env v.var_name
    | LRecordField (inner_root, inner_field) ->
        resolve_local_field env inner_root inner_field
    | LArrayElem _ | LArrayElemExpr _ ->
        (* Aggregate-element arrays are intercepted by
           [split_elem_field_lvalue] before reaching here: this is a field
           assignment into an element of a NON-record array (or an array
           denoted by a non-variable base expression). *)
        unsupported
          (Printf.sprintf
             "LRecordField assignment (v.(i).%s <- …) on an array whose \
              elements are not records (or whose base is not a plain \
              variable); use a vector of a registered record type, or compute \
              the value locally and store it whole"
             field)
  in
  match root_binding with
  | Agg (ARecord fields) -> (
      match List.assoc_opt field fields with
      | Some b -> b
      | None ->
          fail
            (Printf.sprintf
               "PTX codegen: record has no field '%s' (available: %s)"
               field
               (String.concat ", " (List.map fst fields))))
  | Agg (AVariant _) ->
      fail
        ("PTX codegen: field assignment '." ^ field
       ^ "' on a variant value; variants are immutable — rebuild the value \
          with its constructor instead")
  | Scalar _ ->
      fail
        ("PTX codegen: field assignment '." ^ field
       ^ "' on a non-record variable")

(* Install the statement emitter for EApp inlining (see stmt_emitter in
   Sarek_ir_ptx_types). *)
let () = Sarek_ir_ptx_types.stmt_emitter := emit_stmt
