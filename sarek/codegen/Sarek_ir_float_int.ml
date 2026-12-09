(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* Saturating float -> integer conversion in generated source. The contract is
   in the interface. *)

open Sarek_ir_types

type source = F32 | F64

type target = I32 | I64

type conversion = {source : source; target : target}

type dialect = Cuda | Metal | Glsl | Wgsl

type t = {saturate : bool; mutable used : conversion list}

let of_intrinsic path name =
  let owner = match List.rev path with m :: _ -> Some m | [] -> None in
  let i32 source = Some {source; target = I32} in
  match (owner, name) with
  | (None | Some ("Gpu" | "Std")), "int_of_float" -> i32 F32
  | (None | Some ("Gpu" | "Std")), "int_of_float64" -> i32 F64
  | Some "Float32", "to_int" -> i32 F32
  | Some "Float64", ("to_int" | "to_int32") -> i32 F64
  | _ -> None

let of_cast ~target ~source =
  let target =
    match target with TInt32 -> Some I32 | TInt64 -> Some I64 | _ -> None
  in
  let source =
    match source with
    | TFloat16 | TFloat32 -> Some F32
    | TFloat64 -> Some F64
    | _ -> None
  in
  match (source, target) with
  | Some source, Some target -> Some {source; target}
  | _ -> None

let of_kernel (k : kernel) =
  let raw =
    Sarek_policy.Budget.permits
      (Sarek_policy.budget ~kernels:[k.kern_name])
      (Sarek_policy.Deviation Sarek_policy.Raw_float_to_int_cast)
  in
  {saturate = not raw; used = []}

let saturating () = {saturate = true; used = []}

let raw () = {saturate = false; used = []}

let is_saturating t = t.saturate

let source_tag = function F32 -> "f32" | F64 -> "f64"

let target_tag = function I32 -> "i32" | I64 -> "i64"

let helper_name c =
  Printf.sprintf "sarek_%s_to_%s" (source_tag c.source) (target_tag c.target)

let use t c =
  if not (List.mem c t.used) then t.used <- c :: t.used ;
  helper_name c

(* Every conversion, in the order [declarations] prints the used ones. *)
let all =
  [
    {source = F32; target = I32};
    {source = F64; target = I32};
    {source = F32; target = I64};
    {source = F64; target = I64};
  ]

(* The limits as source text. 2^31 and 2^63 are exact in binary32, so the
   comparisons are against the exact power, never against [(float)INT_MAX],
   which rounds up to it. A value in [-2^31, 2^31) truncates into range. *)
let upper = function I32 -> "2147483648.0" | I64 -> "9223372036854775808.0"

let c_max = function I32 -> "2147483647" | I64 -> "9223372036854775807LL"

let c_min = function
  | I32 -> "(-2147483647 - 1)"
  | I64 -> "(-9223372036854775807LL - 1LL)"

let c_decl ~prefix ~long_ty ~double_ty ~nan_test c =
  let int_ty = match c.target with I32 -> "int" | I64 -> long_ty in
  let float_ty, suffix =
    match c.source with F32 -> ("float", "f") | F64 -> (double_ty, "")
  in
  let limit = upper c.target ^ suffix in
  Printf.sprintf
    "%s%s %s(%s x) {\n\
    \  return %s ? 0 : (x >= %s ? %s : (x < -%s ? %s : (%s)x));\n\
     }\n"
    prefix
    int_ty
    (helper_name c)
    float_ty
    nan_test
    limit
    (c_max c.target)
    limit
    (c_min c.target)
    int_ty

let cuda_decl =
  c_decl
    ~prefix:"__device__ __forceinline__ "
    ~long_ty:"long long"
    ~double_ty:"double"
    ~nan_test:"x != x"

(* MSL's 64-bit integer is [long]. The NaN test reads the bits, so it survives a
   fast-math compilation, where [x != x] may be folded away. *)
let metal_decl c =
  match c.source with
  | F64 -> invalid_arg "Sarek_ir_float_int.declarations: MSL has no double"
  | F32 ->
      c_decl
        ~prefix:"inline "
        ~long_ty:"long"
        ~double_ty:"double"
        ~nan_test:"((as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u)"
        c

let glsl_decl c =
  let ty = match c.target with I32 -> "int" | I64 -> "int64_t" in
  let float_ty, nan_test =
    match c.source with
    | F32 -> ("float", "(floatBitsToUint(x) & 0x7fffffffu) > 0x7f800000u")
    | F64 -> ("double", "isnan(x)")
  in
  let max_ =
    match c.target with
    | I32 -> "2147483647"
    | I64 -> "int64_t(9223372036854775807L)"
  in
  let min_ =
    match c.target with
    | I32 -> "(-2147483647 - 1)"
    | I64 -> "(int64_t(-9223372036854775807L) - 1L)"
  in
  Printf.sprintf
    "%s %s(%s x) {\n\
    \  if (%s) return 0;\n\
    \  if (x >= %s) return %s;\n\
    \  if (x < -%s) return %s;\n\
    \  return %s(x);\n\
     }\n"
    ty
    (helper_name c)
    float_ty
    nan_test
    (upper c.target)
    max_
    (upper c.target)
    min_
    ty

let wgsl_decl c =
  match (c.source, c.target) with
  | F32, I32 ->
      "fn sarek_f32_to_i32(x: f32) -> i32 {\n\
      \  if ((bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u) { return 0; }\n\
      \  if (x >= 2147483648.0) { return 2147483647; }\n\
      \  if (x < -2147483648.0) { return -2147483647 - 1; }\n\
      \  return i32(x);\n\
       }\n"
  | _ ->
      invalid_arg
        "Sarek_ir_float_int.declarations: WGSL has no f64 or 64-bit integer"

let declarations dialect t =
  let decl =
    match dialect with
    | Cuda -> cuda_decl
    | Metal -> metal_decl
    | Glsl -> glsl_decl
    | Wgsl -> wgsl_decl
  in
  String.concat
    ""
    (List.filter_map
       (fun c -> if List.mem c t.used then Some (decl c) else None)
       all)

let raw_comment t =
  if t.saturate then ""
  else
    "/* Sarek: Sarek_policy.Raw_float_to_int_cast covers this kernel: its \
     float -> integer conversions are the backend's own cast, undefined for \
     NaN, infinities and out-of-range values (issue 531). */\n"

let of_typed_cast t arith ty e =
  match ty with
  | (TInt32 | TInt64) when t.saturate ->
      Option.bind (Sarek_ir_c_arith.float_type arith e) (fun source ->
          of_cast ~target:ty ~source)
  | _ -> None

let emit_cast ~callee ~gen_expr buf c e =
  Buffer.add_string buf (callee c) ;
  Buffer.add_char buf '(' ;
  gen_expr buf e ;
  Buffer.add_char buf ')'

let emit_intrinsic t ~callee ~gen_expr ~invalid_arg_count buf path name args =
  match of_intrinsic path name with
  | Some c when t.saturate -> (
      match args with
      | [e] ->
          emit_cast ~callee ~gen_expr buf c e ;
          true
      | _ ->
          invalid_arg_count name 1 (List.length args) ;
          true)
  | _ -> false
