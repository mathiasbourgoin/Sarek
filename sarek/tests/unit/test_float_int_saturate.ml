(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* Issue 531: a float -> int32 conversion saturates on every backend
   (+inf / above range -> INT32_MAX, -inf / below -> INT32_MIN, NaN -> 0), and
   the named grant [Raw_float_to_int_cast] opts a kernel out of it.

   Interpreter and Native are executed. The source backends have no device
   here: their generated text is checked, in both modes. The store of
   Sarek_policy is process-wide and one-way, so every kernel of a case has its
   own name and only the "raw_*" kernels are ever granted. *)

open Sarek_ir_types
module Conv = Sarek_float_conv
module Interp = Sarek.Sarek_ir_interp
module Cuda = Sarek_codegen.Sarek_ir_cuda
module Opencl = Sarek_codegen.Sarek_ir_opencl
module Metal = Sarek_codegen.Sarek_ir_metal
module Glsl = Sarek_codegen.Sarek_ir_glsl
module Wgsl = Sarek_codegen.Sarek_ir_wgsl
module Ptx = Sarek_codegen.Sarek_ir_ptx

let () = Sarek_stdlib.force_init ()

let imax = Int32.max_int

let imin = Int32.min_int

(* (input, expected int32): the finite sweep plus the cases the issue names. *)
let cases =
  [
    (nan, 0l);
    (Float.neg nan, 0l);
    (infinity, imax);
    (neg_infinity, imin);
    (3e9, imax);
    (-3e9, imin);
    (2147483520.0, 2147483520l);
    (2147483648.0, imax);
    (-2147483648.0, imin);
    (2147483647.5, imax);
    (-2147483648.5, imin);
    (-2147483649.0, imin);
    (1e30, imax);
    (-1e30, imin);
    (0.0, 0l);
    (-0.0, 0l);
    (1.9, 1l);
    (-1.9, -1l);
    (123456.75, 123456l);
  ]

let check_i32 what expected got = Alcotest.(check int32) what expected got

(* ---- the conversion functions ------------------------------------------- *)

let test_conv () =
  List.iter
    (fun (x, want) ->
      check_i32
        (Printf.sprintf "int32_of_float %h" x)
        want
        (Conv.int32_of_float x) ;
      Alcotest.(check int)
        (Printf.sprintf "int_of_float %h" x)
        (Int32.to_int want)
        (Conv.int_of_float x))
    cases ;
  let i64 what want got = Alcotest.(check int64) what want got in
  i64 "nan" 0L (Conv.int64_of_float nan) ;
  i64 "+inf" Int64.max_int (Conv.int64_of_float infinity) ;
  i64 "-inf" Int64.min_int (Conv.int64_of_float neg_infinity) ;
  i64 "2^63" Int64.max_int (Conv.int64_of_float 9223372036854775808.0) ;
  i64 "-2^63" Int64.min_int (Conv.int64_of_float (-9223372036854775808.0)) ;
  i64 "3e9" 3_000_000_000L (Conv.int64_of_float 3e9) ;
  i64 "-1.5" (-1L) (Conv.int64_of_float (-1.5))

(* ---- Interpreter -------------------------------------------------------- *)

let make_env () =
  {
    Interp.vars = Hashtbl.create 4;
    vars_by_name = Hashtbl.create 4;
    arrays = Hashtbl.create 4;
    shared = Hashtbl.create 4;
    funcs = Hashtbl.create 4;
    policy = Sarek_policy.budget ~kernels:[];
    coopmats = Hashtbl.create 4;
  }

let state =
  {
    Interp.thread_idx = (0, 0, 0);
    block_idx = (0, 0, 0);
    block_dim = (1, 1, 1);
    grid_dim = (1, 1, 1);
  }

let interp_int32 e =
  match Interp.eval_expr state (make_env ()) e with
  | Interp.VInt32 n -> n
  | _ -> Alcotest.fail "expected an int32"

let test_interp () =
  List.iter
    (fun (x, want) ->
      let f32 = EConst (CFloat32 x) and f64 = EConst (CFloat64 x) in
      check_i32 "ECast f32" want (interp_int32 (ECast (TInt32, f32))) ;
      check_i32 "ECast f64" want (interp_int32 (ECast (TInt32, f64))) ;
      check_i32
        "int_of_float"
        want
        (interp_int32 (EIntrinsic (["Gpu"], "int_of_float", [f32]))) ;
      check_i32
        "int_of_float64"
        want
        (interp_int32 (EIntrinsic (["Gpu"], "int_of_float64", [f64]))) ;
      check_i32
        "Float64.to_int32"
        want
        (interp_int32 (EIntrinsic (["Float64"], "to_int32", [f64]))))
    cases ;
  match
    Interp.eval_expr
      state
      (make_env ())
      (ECast (TInt64, EConst (CFloat64 infinity)))
  with
  | Interp.VInt64 n -> Alcotest.(check int64) "ECast i64 +inf" Int64.max_int n
  | _ -> Alcotest.fail "expected an int64"

(* ---- Native: the OCaml functions the generated code calls ---------------- *)

let test_native () =
  List.iter
    (fun (x, want) ->
      check_i32 "Gpu.int_of_float" want (Sarek_stdlib.Gpu.int_of_float x) ;
      check_i32 "Gpu.int_of_float64" want (Sarek_stdlib.Gpu.int_of_float64 x) ;
      check_i32 "Float64.to_int32" want (Sarek_float64.Float64.to_int32 x) ;
      check_i32 "Int32.of_float" want (Sarek_stdlib.Int32.of_float x) ;
      Alcotest.(check int)
        "Float32.to_int"
        (Int32.to_int want)
        (Sarek_stdlib.Float32.to_int x) ;
      Alcotest.(check int)
        "Float64.to_int"
        (Int32.to_int want)
        (Sarek_float64.Float64.to_int x))
    cases ;
  Alcotest.(check int64)
    "Int64.of_float +inf"
    Int64.max_int
    (Sarek_stdlib.Int64.of_float infinity)

(* ---- Generated source --------------------------------------------------- *)

let var name ty =
  {var_name = name; var_id = 0; var_type = ty; var_mutable = false}

let zero = EConst (CInt32 0l)

(* [out[0] = convert (in[0])] with [in] an array of [elt]. [convert] builds the
   conversion from the read expression. *)
let kernel_of ~name ~elt convert =
  let a = var "a" (TVec elt) and c = var "c" (TVec TInt32) in
  {
    default_kernel with
    kern_name = name;
    kern_params =
      [
        DParam (a, Some {arr_elttype = elt; arr_memspace = Global});
        DParam (c, Some {arr_elttype = TInt32; arr_memspace = Global});
      ];
    kern_body =
      SAssign (LArrayElem ("c", zero), convert (EArrayRead ("a", zero)));
  }

let intrinsic_f32 name e = EIntrinsic (["Sarek_stdlib"; "Gpu"], name, [e])

let grant_raw name =
  match
    Sarek_policy.grant
      (Sarek_policy.Kernel name)
      (Sarek_policy.Deviation Sarek_policy.Raw_float_to_int_cast)
      ~reason:"test: the kernel wants the raw cast"
  with
  | Ok () -> ()
  | Error _ -> Alcotest.fail "grant refused"

let contains hay needle =
  let n = String.length needle and h = String.length hay in
  let rec go i = i + n <= h && (String.sub hay i n = needle || go (i + 1)) in
  go 0

let has what hay needle =
  if not (contains hay needle) then
    Alcotest.failf "%s: %S not found in:\n%s" what needle hay

let lacks what hay needle =
  if contains hay needle then
    Alcotest.failf "%s: unexpected %S in:\n%s" what needle hay

(* Each backend: kernel names, generator. *)
let sources_of ~elt convert ~tag =
  let sat = kernel_of ~name:("sat_" ^ tag) ~elt convert in
  let raw = kernel_of ~name:("raw_" ^ tag) ~elt convert in
  grant_raw raw.kern_name ;
  (sat, raw)

let gen_cuda k = Cuda.generate k

let gen_opencl k = Opencl.generate k

let gen_metal k = Metal.generate k

let gen_glsl k = Glsl.generate k

let gen_wgsl k = Wgsl.generate k

let test_cuda_hip () =
  let sat, raw =
    sources_of ~elt:TFloat32 (intrinsic_f32 "int_of_float") ~tag:"cuda_i"
  in
  let s = gen_cuda sat and r = gen_cuda raw in
  has "cuda sat helper" s "sarek_f32_to_i32(float x)" ;
  has "cuda sat NaN" s "x != x ? 0" ;
  has "cuda sat max" s "x >= 2147483648.0f ? 2147483647" ;
  has "cuda sat min" s "x < -2147483648.0f ? (-2147483647 - 1)" ;
  has "cuda sat call" s "= sarek_f32_to_i32(a[0])" ;
  lacks "cuda raw has no helper" r "sarek_f32_to_i32" ;
  has "cuda raw comment" r "Raw_float_to_int_cast" ;
  Alcotest.(check bool) "raw cast kept" true (contains r "(int)(a[0])") ;
  (* f64 intrinsic, ECast from f32, f64 and f16, and an int source *)
  let s64 =
    gen_cuda
      (kernel_of ~name:"sat_cuda_f64" ~elt:TFloat64 (fun e ->
           EIntrinsic (["Float64"], "to_int32", [e])))
  in
  has "cuda f64 helper" s64 "sarek_f64_to_i32(double x)" ;
  has "cuda f64 limit" s64 "x >= 2147483648.0 ?" ;
  List.iter
    (fun (elt, fn) ->
      let k =
        kernel_of ~name:("sat_cuda_cast_" ^ fn) ~elt (fun e ->
            ECast (TInt32, e))
      in
      has ("cuda ECast " ^ fn) (gen_cuda k) ("= sarek_" ^ fn ^ "_to_i32(a[0])"))
    [(TFloat32, "f32"); (TFloat64, "f64"); (TFloat16, "f32")] ;
  let i64 =
    gen_cuda
      (kernel_of ~name:"sat_cuda_i64" ~elt:TFloat64 (fun e ->
           ECast (TInt32, ECast (TInt64, e))))
  in
  has "cuda i64 helper" i64 "long long sarek_f64_to_i64(double x)" ;
  has "cuda i64 max" i64 "9223372036854775807LL" ;
  (* an integer narrowing is still a wrapping cast *)
  let narrowing =
    gen_cuda
      (kernel_of ~name:"sat_cuda_narrow" ~elt:TInt64 (fun e ->
           ECast (TInt32, e)))
  in
  lacks "int64 -> int32 stays a cast" narrowing "_to_i32" ;
  has "int64 -> int32 stays a cast (text)" narrowing "(int)a[0]"

let test_opencl () =
  let sat, raw =
    sources_of ~elt:TFloat32 (intrinsic_f32 "int_of_float") ~tag:"ocl_i"
  in
  has "opencl sat" (gen_opencl sat) "convert_int_sat_rtz(a[0])" ;
  let r = gen_opencl raw in
  lacks "opencl raw" r "convert_int_sat_rtz" ;
  has "opencl raw comment" r "Raw_float_to_int_cast" ;
  has
    "opencl ECast f64"
    (gen_opencl
       (kernel_of ~name:"sat_ocl_cast" ~elt:TFloat64 (fun e ->
            ECast (TInt32, e))))
    "convert_int_sat_rtz(a[0])" ;
  has
    "opencl ECast i64"
    (gen_opencl
       (kernel_of ~name:"sat_ocl_cast64" ~elt:TFloat64 (fun e ->
            ECast (TInt32, ECast (TInt64, e)))))
    "convert_long_sat_rtz(a[0])" ;
  lacks
    "opencl int narrowing"
    (gen_opencl
       (kernel_of ~name:"sat_ocl_narrow" ~elt:TInt64 (fun e ->
            ECast (TInt32, e))))
    "convert_int_sat_rtz"

let test_metal () =
  let sat, raw =
    sources_of ~elt:TFloat32 (intrinsic_f32 "int_of_float") ~tag:"mtl_i"
  in
  let s = gen_metal sat and r = gen_metal raw in
  has "metal helper" s "sarek_f32_to_i32(float x)" ;
  (* a bit test, so that fast-math cannot fold the NaN check away *)
  has "metal NaN by bits" s "as_type<uint>(x)" ;
  has "metal call" s "sarek_f32_to_i32(a[0])" ;
  lacks "metal raw" r "sarek_f32_to_i32" ;
  has "metal raw comment" r "Raw_float_to_int_cast" ;
  has
    "metal ECast f16"
    (gen_metal
       (kernel_of ~name:"sat_mtl_cast" ~elt:TFloat16 (fun e ->
            ECast (TInt32, e))))
    "sarek_f32_to_i32(a[0])"

let test_glsl () =
  let sat, raw =
    sources_of ~elt:TFloat32 (intrinsic_f32 "int_of_float") ~tag:"glsl_i"
  in
  let s = gen_glsl sat and r = gen_glsl raw in
  has "glsl helper" s "int sarek_f32_to_i32(float x)" ;
  has "glsl NaN by bits" s "floatBitsToUint(x)" ;
  has "glsl max" s "if (x >= 2147483648.0) return 2147483647;" ;
  has "glsl call" s "sarek_f32_to_i32(a[0])" ;
  lacks "glsl raw no helper" r "sarek_f32_to_i32" ;
  has "glsl raw cast" r "int(a[0])" ;
  has "glsl raw comment" r "Raw_float_to_int_cast" ;
  has
    "glsl f64"
    (gen_glsl
       (kernel_of ~name:"sat_glsl_f64" ~elt:TFloat64 (fun e ->
            EIntrinsic (["Float64"], "to_int32", [e]))))
    "int sarek_f64_to_i32(double x)"

let test_wgsl () =
  let sat, raw =
    sources_of ~elt:TFloat32 (intrinsic_f32 "int_of_float") ~tag:"wgsl_i"
  in
  let s = gen_wgsl sat and r = gen_wgsl raw in
  has "wgsl helper" s "fn sarek_f32_to_i32(x: f32) -> i32" ;
  has "wgsl NaN by bits" s "bitcast<u32>(x)" ;
  has "wgsl call" s "sarek_f32_to_i32(a[0i])" ;
  lacks "wgsl raw no helper" r "sarek_f32_to_i32" ;
  has "wgsl raw cast" r "i32(a[0i])" ;
  has "wgsl raw comment" r "Raw_float_to_int_cast"

(* PTX saturates natively and ignores the grant: pinned, so that a change of
   instruction is noticed. *)
let test_ptx () =
  let sat, raw =
    sources_of ~elt:TFloat32 (intrinsic_f32 "int_of_float") ~tag:"ptx_i"
  in
  let s = Ptx.generate sat and r = Ptx.generate raw in
  has "ptx saturating cvt" s "cvt.rzi.s32.f32" ;
  has "ptx saturating cvt, raw grant" r "cvt.rzi.s32.f32"

(* A grant of one kernel changes no other. *)
let test_grant_is_per_kernel () =
  let a =
    kernel_of ~name:"raw_scoped_a" ~elt:TFloat32 (intrinsic_f32 "int_of_float")
  in
  let b =
    kernel_of ~name:"sat_scoped_b" ~elt:TFloat32 (intrinsic_f32 "int_of_float")
  in
  grant_raw a.kern_name ;
  lacks "granted kernel" (gen_cuda a) "sarek_f32_to_i32" ;
  has "other kernel" (gen_cuda b) "sarek_f32_to_i32(a[0])"

(* Revocation by SAREK_OPT_DISABLE is covered in sarek/tests/policy_env. *)
let test_grant_name () =
  Alcotest.(check string)
    "stable name"
    "raw-float-to-int-cast"
    (Sarek_policy.grant_name
       (Sarek_policy.Deviation Sarek_policy.Raw_float_to_int_cast))

(* A kernel granted the raw cast keeps the plain C cast of an ECast. *)
let test_raw_ecast () =
  let k =
    kernel_of ~name:"raw_ecast" ~elt:TFloat32 (fun e -> ECast (TInt32, e))
  in
  grant_raw k.kern_name ;
  has "cuda raw ECast" (gen_cuda k) "(int)a[0]" ;
  has "opencl raw ECast" (gen_opencl k) "(int)a[0]" ;
  has "metal raw ECast" (gen_metal k) "(int)a[0]" ;
  lacks "cuda raw ECast helper" (gen_cuda k) "sarek_f32_to_i32" ;
  lacks "opencl raw ECast helper" (gen_opencl k) "convert_int_sat_rtz"

let () =
  let case name f = Alcotest.test_case name `Quick f in
  Alcotest.run
    "float_int_saturate"
    [
      ( "reference",
        [
          case "conversion functions" test_conv;
          case "interpreter" test_interp;
          case "native" test_native;
        ] );
      ( "generated source",
        [
          case "cuda / hip" test_cuda_hip;
          case "opencl" test_opencl;
          case "metal" test_metal;
          case "glsl" test_glsl;
          case "wgsl" test_wgsl;
          case "ptx" test_ptx;
          case "grant is per kernel" test_grant_is_per_kernel;
          case "grant name" test_grant_name;
          case "raw ECast" test_raw_ecast;
        ] );
    ]
