(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(** Issue #573: the [SFor] lowering compared the loop counter with the bound in
    the header and then incremented unconditionally, so a runtime bound of
    [Int32.max_int] wrapped the counter to [min_int] and the signed guard never
    fired. The emitter now exits as soon as the counter reaches or passes the
    bound, so it never steps past it. The Interpreter had the same wrap bug and
    is fixed the same way, which lets it stay the value oracle at the boundary
    bounds. *)

open Sarek_ir_types
open Sarek_codegen
module Interp = Sarek.Sarek_ir_interp

let ir_of (_, kirc) =
  match kirc.Sarek.Kirc_types.body_ir with
  | Some ir -> ir
  | None -> failwith "kernel has no IR"

let ptx_of ir = Sarek_ir_ptx.generate ~sm_target:"sm_75" ~block:(1, 1, 1) ir

(* No body here reads global memory, so the runtime-trip unroller leaves every
   loop alone and the PTX exercises the emitter's own loop shape (the bounds
   are runtime parameters, so constant-trip unrolling does not apply either). *)
let count_up =
  [%kernel
    fun (o : int32 vector) (lo : int32) (hi : int32) ->
      let acc = mut 0l in
      for _i = lo to hi do
        acc := acc + 1l
      done ;
      o.(0l) <- acc]

let count_down =
  [%kernel
    fun (o : int32 vector) (hi : int32) (lo : int32) ->
      let acc = mut 0l in
      for _i = hi downto lo do
        acc := acc + 1l
      done ;
      o.(0l) <- acc]

(* The bound is a mutable variable the body writes; PTX must evaluate it once,
   into a temp the body cannot move, or the bound guard can be skipped.  *)
let count_mutable_stop =
  [%kernel
    fun (o : int32 vector) (n0 : int32) ->
      let n = mut n0 in
      let acc = mut 0l in
      for _i = 0l to n do
        n := n - 1l ;
        acc := acc + 1l
      done ;
      o.(0l) <- acc]

(* [hi] is an alias of the mutable [n] the body decrements. They share a
   register unless the [SLet] copies it, so the bound guard would compare the
   counter with the register the body is changing. *)
let count_alias_stop =
  [%kernel
    fun (o : int32 vector) (n0 : int32) ->
      let n = mut n0 in
      let hi = n in
      let acc = mut 0l in
      for _i = 0l to hi do
        n := _i - 1l ;
        acc := acc + 1l
      done ;
      o.(0l) <- acc]

(* Only the IR API can build this shape: the bound [(hi : int32)] is a no-op
   cast that keeps [hi]'s register, and [hi] is an alias of the mutable [n] the
   body decrements. The PPX never emits such a bound, but the emitter copies
   every bound, so the loop-entry value is preserved whatever the bound
   expression reads. *)
let mk_var name id ty =
  {var_name = name; var_id = id; var_type = ty; var_mutable = false}

let cast_alias_kernel =
  let o = mk_var "o" 0 (TVec TInt32) in
  let n0 = mk_var "n0" 1 TInt32 in
  let n = mk_var "n" 2 TInt32 in
  let hi = mk_var "hi" 3 TInt32 in
  let acc = mk_var "acc" 4 TInt32 in
  let i = mk_var "i" 5 TInt32 in
  let zero = EConst (CInt32 0l) and one = EConst (CInt32 1l) in
  {
    default_kernel with
    kern_name = "cast_alias_bound";
    kern_params =
      [
        DParam (o, Some {arr_elttype = TInt32; arr_memspace = Global});
        DParam (n0, None);
      ];
    kern_body =
      SLetMut
        ( n,
          EVar n0,
          SLet
            ( hi,
              EVar n,
              SLetMut
                ( acc,
                  zero,
                  SSeq
                    [
                      SFor
                        ( i,
                          zero,
                          ECast (TInt32, EVar hi),
                          Upto,
                          SSeq
                            [
                              SAssign (LVar n, EBinop (Sub, EVar i, one));
                              SAssign (LVar acc, EBinop (Add, EVar acc, one));
                            ] );
                      SAssign (LArrayElem ("o", zero), EVar acc);
                    ] ) ) );
  }

(* A hand-built body that assigns the loop counter ([i := i + 2]). The PPX
   cannot produce this because a [for] binder is immutable in source. Both the
   PTX generator and Interpreter must reject the invalid IR. *)
let overshoot_kernel =
  let o = mk_var "o" 0 (TVec TInt32) in
  let lim = mk_var "lim" 1 TInt32 in
  let acc = mk_var "acc" 2 TInt32 in
  let i = mk_var "i" 3 TInt32 in
  let zero = EConst (CInt32 0l)
  and one = EConst (CInt32 1l)
  and two = EConst (CInt32 2l) in
  {
    default_kernel with
    kern_name = "overshoot_bound";
    kern_params =
      [
        DParam (o, Some {arr_elttype = TInt32; arr_memspace = Global});
        DParam (lim, None);
      ];
    kern_body =
      SLetMut
        ( acc,
          zero,
          SSeq
            [
              SFor
                ( i,
                  zero,
                  EVar lim,
                  Upto,
                  SSeq
                    [
                      SAssign (LVar i, EBinop (Add, EVar i, two));
                      SAssign (LVar acc, EBinop (Add, EVar acc, one));
                    ] );
              SAssign (LArrayElem ("o", zero), EVar acc);
            ] );
  }

(* The arguments follow the kernel's parameter order (after [o]). *)
(* A regression makes the Interpreter wrap instead of exiting, i.e. hang until
   a 32-bit wrap. Fail the test with a message instead of stalling CI. *)
exception Loop_timeout

let with_timeout seconds f =
  let old =
    Sys.signal Sys.sigalrm (Sys.Signal_handle (fun _ -> raise Loop_timeout))
  in
  ignore (Unix.alarm seconds) ;
  Fun.protect
    ~finally:(fun () ->
      ignore (Unix.alarm 0) ;
      Sys.set_signal Sys.sigalrm old)
    f

let run_count ir params =
  let out = Array.make 1 (Interp.VInt32 0l) in
  (try
     with_timeout 5 (fun () ->
         Interp.run_kernel
           ir
           ~block:(1, 1, 1)
           ~grid:(1, 1, 1)
           (("o", Interp.ArgArray out)
           :: List.map
                (fun (n, v) ->
                  (n, Interp.ArgScalar (Interp.VInt32 (Int32.of_int v))))
                params))
   with Loop_timeout ->
     Alcotest.fail
       "the Interpreter did not terminate in 5 s (the loop counter wrapped \
        instead of stopping at the bound)") ;
  match out.(0) with
  | Interp.VInt32 n -> Int32.to_int n
  | _ -> Alcotest.fail "o[0] is not an int32"

let test_interp_up () =
  Alcotest.(check int)
    "a runtime [max_int - 1, max_int] loop runs its two iterations"
    2
    (run_count
       (ir_of count_up)
       [
         ("lo", Int32.to_int Int32.max_int - 1);
         ("hi", Int32.to_int Int32.max_int);
       ])

let test_interp_down () =
  Alcotest.(check int)
    "a runtime [min_int + 1, min_int] downto loop runs its two iterations"
    2
    (run_count
       (ir_of count_down)
       [
         ("hi", Int32.to_int Int32.min_int + 1);
         ("lo", Int32.to_int Int32.min_int);
       ])

(* ------------------------------------------------------------------------- *)
(* PTX text check: no PTX executes on a CPU-only host, so pin the loop shape. *)
(* ------------------------------------------------------------------------- *)

let strip_semi s =
  let s = String.trim s in
  if s <> "" && s.[String.length s - 1] = ';' then
    String.sub s 0 (String.length s - 1)
  else s

let split_args s =
  String.split_on_char ',' s |> List.map String.trim
  |> List.filter (fun x -> x <> "")

let fields line =
  match String.index_opt line ' ' with
  | None -> (line, [])
  | Some i ->
      ( String.sub line 0 i,
        split_args (String.sub line (i + 1) (String.length line - i - 1)) )

let is_incr_line line =
  match fields (strip_semi line) with
  | ("add.u32" | "sub.u32"), [dst; src; "1"] -> String.equal dst src
  | _ -> false

let loop_reg line =
  match fields (strip_semi line) with
  | ("add.u32" | "sub.u32"), dst :: _ -> dst
  | _ -> ""

let check_guard label op ptx =
  let lines = Array.of_list (String.split_on_char '\n' ptx) in
  let incr_i =
    let rec find i =
      if i >= Array.length lines then
        Alcotest.failf "%s: no counter increment in the PTX" label
      else if is_incr_line lines.(i) then i
      else find (i + 1)
    in
    find 0
  in
  let r = loop_reg lines.(incr_i) in
  Alcotest.(check bool) (label ^ ": found the counter register") true (r <> "") ;
  let guard_i =
    let rec find i =
      if i >= incr_i then
        Alcotest.failf
          "%s: the counter is incremented without a [%s] guard against the \
           bound (it can wrap past max_int/min_int or overshoot)"
          label
          op
      else
        match fields (strip_semi lines.(i)) with
        | o, _p :: a :: b :: _
          when String.equal o op && (String.equal a r || String.equal b r) ->
            i
        | _ -> find (i + 1)
    in
    find 0
  in
  let pred =
    match fields (strip_semi lines.(guard_i)) with
    | o, p :: _ when String.equal o op -> p
    | _ -> Alcotest.failf "%s: malformed guard" label
  in
  let target = "@" ^ pred ^ " bra" in
  let guarded =
    let rec find j =
      if j >= incr_i then false
      else
        let t = String.trim lines.(j) in
        String.length t >= String.length target
        && String.sub t 0 (String.length target) = target
        || find (j + 1)
    in
    find (guard_i + 1)
  in
  Alcotest.(check bool)
    (label ^ ": the guard branches out before the increment")
    true
    guarded

let test_ptx_up () = check_guard "upto" "setp.ge.s32" (ptx_of (ir_of count_up))

let test_ptx_down () =
  check_guard "downto" "setp.le.s32" (ptx_of (ir_of count_down))

let test_interp_mutable_stop () =
  Alcotest.(check int)
    "a mutable bound is evaluated once: 6 iterations for n0 = 5"
    6
    (run_count (ir_of count_mutable_stop) [("n0", 5)])

let test_interp_alias_stop () =
  Alcotest.(check int)
    "an alias of a mutable bound is evaluated once: 6 iterations for n0 = 5"
    6
    (run_count (ir_of count_alias_stop) [("n0", 5)])

let test_interp_cast_alias () =
  Alcotest.(check int)
    "a cast alias bound is evaluated once: 6 iterations for n0 = 5"
    6
    (run_count cast_alias_kernel [("n0", 5)])

(* Before the copy the bound guard compares the counter with [n]'s live
   register, which the body decrements; the loop can then skip the bound. *)
let find_self_op op ptx =
  let rec go = function
    | [] -> None
    | l :: rest -> (
        match fields (strip_semi l) with
        | o, [dst; src; "1"] when o = op && String.equal dst src -> Some dst
        | _ -> go rest)
  in
  go (String.split_on_char '\n' ptx)

(* [n := n - 1] computes into a fresh register then moves it back into [n]'s
   binding, so the decrement's source is [n]'s live register. This kernel has
   one [sub.u32] (the body update). *)
let sub_source ptx =
  let rec go = function
    | [] -> None
    | l :: rest -> (
        match fields (strip_semi l) with
        | "sub.u32", [_dst; src; _] -> Some src
        | _ -> go rest)
  in
  go (String.split_on_char '\n' ptx)

let guard_other ptx counter =
  let is_ge_or_le = function
    | "setp.ge.s32" | "setp.le.s32" -> true
    | _ -> false
  in
  let rec go = function
    | [] -> None
    | l :: rest -> (
        match fields (strip_semi l) with
        | o, _p :: a :: b :: _ when is_ge_or_le o && String.equal a counter ->
            Some b
        | o, _p :: a :: b :: _ when is_ge_or_le o && String.equal b counter ->
            Some a
        | _ -> go rest)
  in
  go (String.split_on_char '\n' ptx)

let has_mov ptx dst src =
  List.exists
    (fun l ->
      match fields (strip_semi l) with
      | "mov.u32", [d; s] -> String.equal d dst && String.equal s src
      | _ -> false)
    (String.split_on_char '\n' ptx)

let sub_result ptx =
  let rec go = function
    | [] -> None
    | l :: rest -> (
        match fields (strip_semi l) with
        | "sub.u32", [dst; _; _] -> Some dst
        | _ -> go rest)
  in
  go (String.split_on_char '\n' ptx)

let mov_dst_of ptx src =
  let rec go = function
    | [] -> None
    | l :: rest -> (
        match fields (strip_semi l) with
        | "mov.u32", [dst; s] when String.equal s src -> Some dst
        | _ -> go rest)
  in
  go (String.split_on_char '\n' ptx)

(* Lines numbered so instruction order is explicit. *)
let numbered ptx =
  String.split_on_char '\n' ptx |> List.mapi (fun i l -> (i, l))

(* Every instruction that writes [reg], excluding [ld.param] operand loads. *)
let reg_writes ptx reg =
  List.filter
    (fun (_, l) ->
      match fields (strip_semi l) with
      | op, dst :: _ when String.equal dst reg ->
          not (String.length op >= 8 && String.sub op 0 8 = "ld.param")
      | _ -> false)
    (numbered ptx)

(* The [mov.u32 counter, start] that initialises the loop, before its label. *)
let loop_init_index ptx counter =
  let rec go = function
    | [] -> Alcotest.fail "no loop counter initialisation"
    | (i, l) :: rest -> (
        match fields (strip_semi l) with
        | "mov.u32", [d; _] when String.equal d counter -> i
        | _ -> go rest)
  in
  go (numbered ptx)

(* The last instruction before [before_i] that writes [reg], excluding
   [ld.param] operand loads. *)
let reaching_def ptx reg ~before_i =
  List.fold_left
    (fun found (i, l) ->
      if i >= before_i then found
      else
        match fields (strip_semi l) with
        | op, dst :: _
          when String.equal dst reg
               && not (String.length op >= 8 && String.sub op 0 8 = "ld.param")
          ->
            Some (i, l)
        | _ -> found)
    None
    (numbered ptx)

(* Does the value in [reg] as of [before_i] derive from [n_reg] through a chain
   of [mov]s? This rejects a copy that runs before the register it reads holds
   the bound, e.g. [mov stop, hi; mov hi, n]: at the copy, [hi]'s reaching def
   is not a [mov] from the evaluated bound. *)
let rec holds_bound ptx n_reg reg ~before_i depth =
  if depth > 8 then false
  else if String.equal reg n_reg then true
  else
    match reaching_def ptx reg ~before_i with
    | Some (i, l) -> (
        match fields (strip_semi l) with
        | "mov.u32", [_; src] ->
            holds_bound ptx n_reg src ~before_i:i (depth + 1)
        | _ -> false)
    | None -> false

(* Shared by the alias and cast-alias witnesses: [n := _i - 1l] emits
   [sub.u32 tmp, _i, 1; mov.u32 n_reg, tmp]. The guard must read a bound
   register fixed at loop entry, copied from the evaluated bound before the body
   can move it. Assert that the bound register is distinct from [n_reg], is
   written exactly once, and that write is a [mov] before the loop starts; then
   trace the copy's source through the [mov] chain to [n_reg]. This accepts the
   multi-hop [n_reg -> hi_reg -> stop] that #577 introduces, and rejects a copy
   that reads a register whose reaching definition is not the bound. *)
let check_bound_copy label ptx =
  let counter =
    match find_self_op "add.u32" ptx with
    | Some r -> r
    | None -> Alcotest.fail "no loop counter increment"
  in
  let stop =
    match guard_other ptx counter with
    | Some r -> r
    | None -> Alcotest.fail "no bound guard on the loop counter"
  in
  let n_reg =
    match sub_result ptx with
    | None -> Alcotest.fail "no body mutation of the mutable alias source"
    | Some tmp -> (
        match mov_dst_of ptx tmp with
        | Some r -> r
        | None -> Alcotest.fail "the body mutation does not write a register")
  in
  Alcotest.(check bool)
    (label ^ ": the bound is a copy, not the mutable variable's register")
    false
    (String.equal stop n_reg) ;
  let writes = reg_writes ptx stop in
  Alcotest.(check int)
    (label ^ ": the bound register is defined exactly once")
    1
    (List.length writes) ;
  match writes with
  | [(def_i, l)] -> (
      match fields (strip_semi l) with
      | "mov.u32", [_dst; src] ->
          (* The copy must read the evaluated bound (here the mutable source's
             register), not some other register that merely happens to be
             defined once. *)
          Alcotest.(check bool)
            (label ^ ": the bound copy reads the evaluated-bound register")
            true
            (holds_bound ptx n_reg src ~before_i:def_i 0) ;
          let init_i = loop_init_index ptx counter in
          Alcotest.(check bool)
            (label ^ ": the bound is established before the loop starts")
            true
            (def_i < init_i)
      | _ -> Alcotest.failf "%s: the bound's only definition is not a mov" label
      )
  | _ -> ()

let test_ptx_alias_stop () =
  check_bound_copy "alias" (ptx_of (ir_of count_alias_stop))

let test_ptx_cast_alias () =
  check_bound_copy "cast alias" (ptx_of cast_alias_kernel)

let contains_sub s sub =
  let rec find i =
    i + String.length sub <= String.length s
    && (String.sub s i (String.length sub) = sub || find (i + 1))
  in
  find 0

let test_rejects_body_assigned_loop_counter () =
  (match Sarek_ir_ptx.generate overshoot_kernel with
  | _ ->
      Alcotest.fail "PTX generator accepted an assignment to the loop counter"
  | exception Sarek_codegen.Sarek_ir_ptx_types.Ptx_codegen_error message ->
      Alcotest.(check bool)
        "PTX error names the kernel and counter"
        true
        (contains_sub message "overshoot_bound"
        && contains_sub message "immutable loop variable 'i'")) ;
  let output = [|Interp.VInt32 0l|] in
  match
    Interp.run_kernel
      overshoot_kernel
      ~block:(1, 1, 1)
      ~grid:(1, 1, 1)
      [
        ("o", Interp.ArgArray output);
        ("lim", Interp.ArgScalar (Interp.VInt32 4l));
      ]
  with
  | () -> Alcotest.fail "Interpreter accepted an assignment to the loop counter"
  | exception
      Sarek.Interp_error.Interpreter_error
        (Sarek.Interp_error.Unsupported_operation {operation; reason}) ->
      Alcotest.(check string)
        "interpreter error category"
        "loop-counter assignment"
        operation ;
      Alcotest.(check bool)
        "interpreter error names the kernel and counter"
        true
        (contains_sub reason "overshoot_bound"
        && contains_sub reason "immutable loop variable 'i'")

(* Loops that read global memory are unrolled by [Sarek_ir_ptx_unroll]: a main
   loop of [u] copies, then a remainder. At a bound of [max_int] ([min_int]
   going down) the main loop used to advance the 32-bit counter to [bound + 1],
   which wraps, so the remainder never stopped. The rewritten IR is run in the
   Interpreter, whose [for] is itself fixed. *)
let unrolled_count_up =
  [%kernel
    fun (o : int32 vector) (a : int32 vector) (lo : int32) (hi : int32) ->
      let acc = mut 0l in
      for _i = lo to hi do
        acc := acc + a.(0l)
      done ;
      o.(0l) <- acc]

let unrolled_count_down =
  [%kernel
    fun (o : int32 vector) (a : int32 vector) (hi : int32) (lo : int32) ->
      let acc = mut 0l in
      for _i = hi downto lo do
        acc := acc + a.(0l)
      done ;
      o.(0l) <- acc]

let run_unrolled ir params =
  let out = Array.make 1 (Interp.VInt32 0l) in
  let a = Array.make 1 (Interp.VInt32 1l) in
  (try
     with_timeout 5 (fun () ->
         Interp.run_kernel
           ir
           ~block:(1, 1, 1)
           ~grid:(1, 1, 1)
           (("o", Interp.ArgArray out) :: ("a", Interp.ArgArray a)
           :: List.map
                (fun (n, v) ->
                  (n, Interp.ArgScalar (Interp.VInt32 (Int32.of_int v))))
                params))
   with Loop_timeout ->
     Alcotest.fail "the unrolled loop did not terminate in 5 s (counter wrap)") ;
  match out.(0) with
  | Interp.VInt32 n -> Int32.to_int n
  | _ -> Alcotest.fail "o[0] is not an int32"

(* Trip counts around every unroll boundary, ending exactly at the bound. *)
let trips = [0; 1; 2; 3; 4; 5; 7; 8; 9; 15; 16; 17; 31; 32; 33; 40]

let test_unrolled bound_of params_of make label () =
  let ir = ir_of make in
  let unrolled = Sarek_ir_ptx_unroll.rewrite ir in
  Alcotest.(check bool)
    (label ^ ": the loop is unrolled")
    true
    (unrolled.kern_body <> ir.kern_body) ;
  List.iter
    (fun n ->
      Alcotest.(check int)
        (Printf.sprintf "%s: %d iterations ending at the bound" label (n + 1))
        (n + 1)
        (run_unrolled unrolled (params_of (bound_of n))))
    trips

let test_unrolled_up =
  test_unrolled
    (fun n -> n)
    (fun n ->
      [
        ("lo", Int32.to_int Int32.max_int - n);
        ("hi", Int32.to_int Int32.max_int);
      ])
    unrolled_count_up
    "unrolled upto max_int"

let test_unrolled_down =
  test_unrolled
    (fun n -> n)
    (fun n ->
      [
        ("hi", Int32.to_int Int32.min_int + n);
        ("lo", Int32.to_int Int32.min_int);
      ])
    unrolled_count_down
    "unrolled downto min_int"

(* The overflow guard must not cost batching. The main loop's limit is
   [stop + (if stop = extreme then far else near)]: [near] is [-(u - 1)] (going
   down [u - 1]), so a loop of exactly [u] or [k * u] trips still runs its
   copies in the main loop; [far] is one more, used only at [max_int]
   ([min_int] going down), where the counter could wrap. [u] is the number of
   body copies in the main loop (its last statement is the counter advance). *)
let main_loop_shape (k : kernel) =
  let rec go lim = function
    | SLet
        ( v,
          EBinop
            ( _,
              _,
              EIf
                ( EBinop (Eq, EVar _, EConst (CInt32 extreme)),
                  EConst (CInt64 far),
                  EConst (CInt64 near) ) ),
          b )
      when String.length v.var_name >= 5 && String.sub v.var_name 0 5 = "__sar"
      ->
        go (Some (extreme, Int64.to_int far, Int64.to_int near)) b
    | SLet (_, _, b) | SLetMut (_, _, b) | SBlock b -> go lim b
    | SSeq stmts ->
        List.fold_left
          (fun acc st -> match acc with Some _ -> acc | None -> go lim st)
          None
          stmts
    | SWhile (_, SSeq body) ->
        Option.map (fun l -> (l, List.length body - 1)) lim
    | _ -> None
  in
  go None k.kern_body

let test_unrolled_main_limit () =
  let check label make ~extreme ~sign =
    let unrolled = Sarek_ir_ptx_unroll.rewrite (ir_of make) in
    match main_loop_shape unrolled with
    | Some ((cond_extreme, far, near), copies) ->
        Alcotest.(check bool) (label ^ ": several copies") true (copies >= 2) ;
        Alcotest.(check int32)
          (label ^ ": only the extreme bound is special-cased")
          extreme
          cond_extreme ;
        Alcotest.(check int)
          (label ^ ": the limit is stop -+ (u - 1) for any other bound")
          (sign * (copies - 1))
          near ;
        Alcotest.(check int)
          (label ^ ": the extreme bound leaves one more iteration")
          (sign * copies)
          far
    | None -> Alcotest.failf "%s: no unrolled main loop found" label
  in
  check "upto" unrolled_count_up ~extreme:Int32.max_int ~sign:(-1) ;
  check "downto" unrolled_count_down ~extreme:Int32.min_int ~sign:1

(* A bound one below the extreme: the counter ends at the extreme after exactly
   [u] or [2u] trips, the limit is the ordinary one, and the remainder must run
   zero trips. *)
let test_unrolled_next_to_extreme_up () =
  let ir = Sarek_ir_ptx_unroll.rewrite (ir_of unrolled_count_up) in
  let hi = Int32.to_int Int32.max_int - 1 in
  List.iter
    (fun n ->
      Alcotest.(check int)
        (Printf.sprintf "upto max_int - 1: %d trips" n)
        n
        (run_unrolled ir [("lo", hi - n + 1); ("hi", hi)]))
    (List.init 40 (fun i -> i + 1))

let test_unrolled_next_to_extreme_down () =
  let ir = Sarek_ir_ptx_unroll.rewrite (ir_of unrolled_count_down) in
  let lo = Int32.to_int Int32.min_int + 1 in
  List.iter
    (fun n ->
      Alcotest.(check int)
        (Printf.sprintf "downto min_int + 1: %d trips" n)
        n
        (run_unrolled ir [("hi", lo + n - 1); ("lo", lo)]))
    (List.init 40 (fun i -> i + 1))

let test_ptx_mutable_stop () =
  let ptx = ptx_of (ir_of count_mutable_stop) in
  let counter =
    match find_self_op "add.u32" ptx with
    | Some r -> r
    | None -> Alcotest.fail "no loop counter increment"
  in
  let mutable_reg =
    match sub_source ptx with
    | Some r -> r
    | None -> Alcotest.fail "no body mutation of the mutable bound"
  in
  let stop =
    match guard_other ptx counter with
    | Some r -> r
    | None -> Alcotest.fail "no bound guard on the loop counter"
  in
  Alcotest.(check bool)
    "the bound is a copy, not the mutable variable's register"
    false
    (String.equal stop mutable_reg) ;
  Alcotest.(check bool)
    "the bound is copied into the temp before the loop"
    true
    (has_mov ptx stop mutable_reg)

let () =
  Alcotest.run
    "ptx_for_max"
    [
      ( "runtime for bounded by max_int/min_int",
        [
          Alcotest.test_case "Interpreter: upto max_int" `Quick test_interp_up;
          Alcotest.test_case
            "Interpreter: downto min_int"
            `Quick
            test_interp_down;
          Alcotest.test_case
            "PTX: upto exits before incrementing past max_int"
            `Quick
            test_ptx_up;
          Alcotest.test_case
            "PTX: downto exits before decrementing past min_int"
            `Quick
            test_ptx_down;
          Alcotest.test_case
            "Interpreter: a mutable bound is evaluated once"
            `Quick
            test_interp_mutable_stop;
          Alcotest.test_case
            "Interpreter: an alias of a mutable bound is evaluated once"
            `Quick
            test_interp_alias_stop;
          Alcotest.test_case
            "Interpreter: a cast alias bound is evaluated once"
            `Quick
            test_interp_cast_alias;
          Alcotest.test_case
            "PTX: a mutable bound is copied out of the loop"
            `Quick
            test_ptx_mutable_stop;
          Alcotest.test_case
            "PTX: an alias of a mutable bound is copied out of the loop"
            `Quick
            test_ptx_alias_stop;
          Alcotest.test_case
            "PTX: a cast alias bound is copied out of the loop"
            `Quick
            test_ptx_cast_alias;
          Alcotest.test_case
            "unrolled runtime loop upto max_int terminates"
            `Quick
            test_unrolled_up;
          Alcotest.test_case
            "unrolled runtime loop downto min_int terminates"
            `Quick
            test_unrolled_down;
          Alcotest.test_case
            "unrolled loop keeps u-trip loops in the main loop"
            `Quick
            test_unrolled_main_limit;
          Alcotest.test_case
            "unrolled loop next to max_int runs u and 2u trips exactly"
            `Quick
            test_unrolled_next_to_extreme_up;
          Alcotest.test_case
            "unrolled loop next to min_int runs u and 2u trips exactly"
            `Quick
            test_unrolled_next_to_extreme_down;
          Alcotest.test_case
            "reject body assignment to the loop counter"
            `Quick
            test_rejects_body_assigned_loop_counter;
        ] );
    ]
