(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* The HIP code-object cache key, the [/proc/self/maps] parser and the bypass
   rule (#481). Pure: no HIP device and no ROCm runtime. *)

module D = Sarek_hip.Hip_disk_cache
module Cache = Spoc_framework_registry.Framework_cache

let reference : D.target =
  {
    device =
      {
        name = "AMD Radeon RX 7900 XTX";
        arch = "gfx1100";
        major = 11;
        minor = 0;
        integrated = false;
      };
    toolchain =
      {
        runtime_version = 70253211;
        driver_version = 70253211;
        hiprtc_version = (7, 2);
        hiprtc_file = {size = 886_000; mtime = 1748822400.0};
        comgr_file = {size = 176_000_000; mtime = 1753920000.0};
        env = [("ROCM_PATH", None); ("HSA_OVERRIDE_GFX_VERSION", None)];
      };
  }

let options = ["-O3"; "-fhip-fp32-correctly-rounded-divide-sqrt"]

let source = "extern \"C\" __global__ void k(float *x) { x[0] = 1.0f; }"

let key ?(target = reference) ?(options = options) ?(name = "k")
    ?(source = source) () =
  D.key target ~options ~name ~source

let with_device f = {reference with device = f reference.device}

let with_toolchain f = {reference with toolchain = f reference.toolchain}

(* Each input changed alone must change the key. *)
let variants : (string * string) list Lazy.t =
  lazy
    [
      ( "device name",
        key ~target:(with_device (fun d -> {d with name = "X"})) () );
      ( "gcnArchName",
        key ~target:(with_device (fun d -> {d with arch = "gfx1101"})) () );
      ("major", key ~target:(with_device (fun d -> {d with major = 10})) ());
      ("minor", key ~target:(with_device (fun d -> {d with minor = 3})) ());
      ( "integrated",
        key ~target:(with_device (fun d -> {d with integrated = true})) () );
      ( "runtime version",
        key
          ~target:
            (with_toolchain (fun t -> {t with runtime_version = 60443483}))
          () );
      ( "driver version",
        key
          ~target:(with_toolchain (fun t -> {t with driver_version = 60443483}))
          () );
      ( "hiprtc version",
        key
          ~target:(with_toolchain (fun t -> {t with hiprtc_version = (7, 1)}))
          () );
      ( "libhiprtc size",
        key
          ~target:
            (with_toolchain (fun t ->
                 {t with hiprtc_file = {t.hiprtc_file with size = 886_001}}))
          () );
      ( "libhiprtc mtime",
        key
          ~target:
            (with_toolchain (fun t ->
                 {
                   t with
                   hiprtc_file = {t.hiprtc_file with mtime = 1748822401.0};
                 }))
          () );
      ( "libamd_comgr size",
        key
          ~target:
            (with_toolchain (fun t ->
                 {t with comgr_file = {t.comgr_file with size = 176_000_001}}))
          () );
      ( "libamd_comgr mtime",
        key
          ~target:
            (with_toolchain (fun t ->
                 {t with comgr_file = {t.comgr_file with mtime = 1753920000.5}}))
          () );
      ( "env var set",
        key
          ~target:
            (with_toolchain (fun t ->
                 {
                   t with
                   env =
                     [
                       ("ROCM_PATH", Some "/opt/rocm");
                       ("HSA_OVERRIDE_GFX_VERSION", None);
                     ];
                 }))
          () );
      ( "env var set to empty",
        key
          ~target:
            (with_toolchain (fun t ->
                 {
                   t with
                   env =
                     [
                       ("ROCM_PATH", Some ""); ("HSA_OVERRIDE_GFX_VERSION", None);
                     ];
                 }))
          () );
      ("options content", key ~options:["-O2"] ());
      ("options order", key ~options:(List.rev options) ());
      ("kernel name", key ~name:"k2" ());
      ("source", key ~source:(source ^ " ") ());
    ]

let test_each_input_changes_key () =
  let base = key () in
  List.iter
    (fun (label, k) ->
      Alcotest.(check bool)
        (label ^ " changes the key")
        false
        (String.equal base k))
    (Lazy.force variants) ;
  let all = base :: List.map snd (Lazy.force variants) in
  Alcotest.(check int)
    "all keys pairwise distinct"
    (List.length all)
    (List.length (List.sort_uniq String.compare all))

let test_deterministic_and_valid () =
  Alcotest.(check string) "same inputs, same key" (key ()) (key ()) ;
  List.iter
    (fun k -> Alcotest.(check bool) ("valid_key " ^ k) true (Cache.valid_key k))
    (key () :: List.map snd (Lazy.force variants))

let test_option_boundaries () =
  Alcotest.(check bool)
    "[\"-a -b\"] differs from [\"-a\"; \"-b\"]"
    false
    (String.equal (key ~options:["-a -b"] ()) (key ~options:["-a"; "-b"] ())) ;
  Alcotest.(check bool)
    "[\"-a\"; \"\"] differs from [\"-a\"]"
    false
    (String.equal (key ~options:["-a"; ""] ()) (key ~options:["-a"] ()))

(* AC-4: two devices that share a name (and capability) but not an ISA. *)
let test_same_name_other_arch () =
  let other =
    with_device (fun d -> {d with arch = "gfx1100:sramecc+:xnack-"})
  in
  Alcotest.(check bool)
    "same name, different gcnArchName"
    false
    (String.equal (key ()) (key ~target:other ()))

(* ---- /proc/self/maps ---- *)

let line path =
  Printf.sprintf
    "7f1c2a000000-7f1c2a0e0000 r-xp 00000000 103:02 1234567          %s"
    path

let real_hiprtc = "/opt/rocm/lib/libhiprtc.so.7.2.53211-3d9ef42"

let maps lines = String.concat "\n" lines

let find_hiprtc text = D.mapped_library ~prefix:D.hiprtc_prefix text

let opt = Alcotest.(option string)

let test_maps_real_filename () =
  Alcotest.check
    opt
    "versioned filename"
    (Some real_hiprtc)
    (find_hiprtc
       (maps
          [
            "55d0c0000000-55d0c0001000 r--p 00000000 103:02 42      /usr/bin/x";
            line real_hiprtc;
            line real_hiprtc;
            "7f1c2b000000-7f1c2b001000 rw-p 00000000 00:00 0 ";
            "7f1c2c000000-7f1c2c001000 rw-p 00000000 00:00 0";
            line "/opt/rocm/lib/libhiprtc-builtins.so.7.2.53211";
          ]))

let test_maps_comgr () =
  let comgr = "/opt/rocm/lib/libamd_comgr.so.3.0.0" in
  Alcotest.check
    opt
    "comgr"
    (Some comgr)
    (D.mapped_library
       ~prefix:D.comgr_prefix
       (maps [line real_hiprtc; line comgr]))

let test_maps_refusals () =
  Alcotest.check
    opt
    "absent"
    None
    (find_hiprtc (maps [line "/usr/lib/libc.so.6"])) ;
  Alcotest.check
    opt
    "builtins only"
    None
    (find_hiprtc (maps [line "/opt/rocm/lib/libhiprtc-builtins.so.7"])) ;
  Alcotest.check
    opt
    "deleted"
    None
    (find_hiprtc (maps [line (real_hiprtc ^ " (deleted)")])) ;
  Alcotest.check
    opt
    "live and deleted copies"
    None
    (find_hiprtc (maps [line real_hiprtc; line (real_hiprtc ^ " (deleted)")])) ;
  Alcotest.check
    opt
    "two distinct files"
    None
    (find_hiprtc
       (maps [line real_hiprtc; line "/opt/rocm-6.4/lib/libhiprtc.so.6.4.0"])) ;
  Alcotest.check opt "empty text" None (find_hiprtc "")

let test_maps_path_with_spaces () =
  let path = "/opt/my rocm/lib/libhiprtc.so.7" in
  Alcotest.check opt "spaces kept" (Some path) (find_hiprtc (maps [line path]))

(* ---- include rule ---- *)

let test_bypass () =
  let bypassed ?env options src = D.bypasses ?env ~options ~source:src () in
  List.iter
    (fun o ->
      Alcotest.(check bool) (o ^ " bypasses") true (bypassed [o] source))
    [
      "-I/opt/rocm/include";
      "-I";
      "-isystem/usr/include";
      "-iquote.";
      "-idirafter/x";
      "-include";
      "-imacros";
      "--include=x.h";
      "--rocm-path=/opt/rocm";
      "--hip-path=/opt/rocm";
      "--hip-device-lib-path=/x";
      "--rocm-device-lib-path=/x";
      "--sysroot=/x";
      "-B/x";
      "@opts.rsp";
      "-Xclang";
      "-fprofile-use=x.prof";
      "-mlink-builtin-bitcode=/x.bc";
      "-mlink-builtin-bitcode=lib";
      "--offload-arch=gfx1100";
      "-Wp,-I/dir";
      "-Wp,-include,/x.h";
      "-Wa,-x";
      "-fprofile-use";
      "-fprofile-instr-use=prof";
      "-fsanitize-ignorelist=ignore";
      "-fms-extensions";
      "-fms-compatibility";
      "-fmodule-map-file=m";
      "-fplugin=p";
      "-wfoo";
      "-g=x";
      "-O3/x";
      "-std=c++17/x";
    ] ;
  List.iter
    (fun (label, line) ->
      Alcotest.(check bool)
        (label ^ " bypasses")
        true
        (bypassed [] (line ^ "\n" ^ source)))
    [
      ("quoted", "#include \"local.h\"");
      ("absolute", "#include </abs/h.h>");
      ("indented", "#  include \"x.h\"");
      ("blank after #", "# include \"x.h\"");
      ("no blank", "#include\"x.h\"");
      ("tab", "#include\t\"x.h\"");
      ("leading blanks", "   #include \"x.h\"");
      ("macro operand", "#define H \"x.h\"\n#include H");
      ("include_next", "#include_next \"x.h\"");
      ("embed", "#embed \"data.bin\"");
      ("__has_include", "#if __has_include(\"x.h\")\n#endif");
      ("__has_embed", "#if __has_embed(\"x\")\n#endif");
      ("comment before #", "/**/#include \"x.h\"");
      ("comment after #", "#/* c */include \"x.h\"");
      ("splice after #", "#\\\ninclude \"x.h\"");
      ("splice in name", "#inc\\\nlude \"x.h\"");
      ("digraph", "%:include \"x.h\"");
      ("CR-only line end", "int a;\r#include \"x.h\"\r");
      ("embed system", "#embed <data.bin>");
      ("parent in <...>", "#include <../../x.h>");
      ("comment ending on the line", "/* a\n*/ #include \"x.h\"");
      ("splice with a blank", "#\\ \ninclude \"x.h\"");
      ("splice with CR", "#\\\rinclude \"x.h\"\r");
      ("trigraph #", "??=include \"x.h\"");
      ("trigraph splice", "#??/\ninclude \"x.h\"");
      ("split __has_include", "#if __has_\\\ninclude(\"x.h\")\n#endif");
      ("system include behind a comment", "#  /* c */ include <hip/hip_fp16.h>");
      ("word in a comment", "// #include \"x.h\" mentioned in a comment");
      ("splice LF CR", "#inc\\\n\rlude \"/abs/x.h\"");
      ( "pragma include_alias",
        "#pragma include_alias(<stddef.h>, </abs/x.h>)\n#include <stddef.h>" );
      ( "asm .incbin",
        "__device__ void f() { asm volatile(\".inc\\x62in \\\"/abs/x\\\"\"); }"
      );
      ( "asm plain .incbin",
        "__device__ void f() { __asm__(\".incbin \\\"/x\\\"\"); }" );
      ("non-empty asm", "__device__ void f() { asm(\"s_nop 0\"); }");
      ( "pasted asm",
        "#define CAT(a,b) a##b\n\
         void k() { CAT(__as,m__)(\".\\151ncbin \\\"/x\\\"\"); }" );
      ("pasted digraph", "#define CAT(a,b) a%:%:b\nint x;");
      ( "pasted __has_include",
        "#define CAT(a,b) a##b\n\
         #define H CAT(__has_inc,lude)\n\
         #if H(\"/x\")\n\
         #endif" );
    ] ;
  List.iter
    (fun (label, env) ->
      Alcotest.(check bool) (label ^ " bypasses") true (bypassed ~env [] source))
    [
      ( "HIPRTC_COMPILE_OPTIONS_APPEND with -I",
        [("HIPRTC_COMPILE_OPTIONS_APPEND", Some "-O3 -I/dir")] );
      ("CPATH", [("CPATH", Some "/dir")]);
      ("CPLUS_INCLUDE_PATH", [("CPLUS_INCLUDE_PATH", Some "/dir")]);
      ("COMPILER_PATH", [("COMPILER_PATH", Some "/dir")]);
      ("CLANG_CONFIG_PATH", [("CLANG_CONFIG_PATH", Some "/x.cfg")]);
      ( "HIPRTC_LINK_OPTIONS_APPEND with -L",
        [("HIPRTC_LINK_OPTIONS_APPEND", Some "-L/dir")] );
    ] ;
  List.iter
    (fun o ->
      Alcotest.(check bool) (o ^ " does not bypass") false (bypassed [o] source))
    [
      "-O3";
      "-DSAREK=1";
      "-DVERSION=1.2";
      "-UNDEBUG";
      "-ffast-math";
      "-ffp-contract=off";
      "-fhip-fp32-correctly-rounded-divide-sqrt";
      "-mcode-object-version=5";
      "-std=c++17";
      "-Wall";
      "-Wno-unused-variable";
      "-Werror=return-type";
      "-w";
      "-g";
      "-gline-tables-only";
      "-O";
      "-Ofast";
      "-fno-unroll-loops";
      "-munsafe-fp-atomics";
      "-mwavefrontsize64";
    ] ;
  List.iter
    (fun (label, env) ->
      Alcotest.(check bool)
        (label ^ " does not bypass")
        false
        (bypassed ~env [] source))
    [
      ( "HIPRTC_COMPILE_OPTIONS_APPEND with -O3",
        [("HIPRTC_COMPILE_OPTIONS_APPEND", Some " -O3  -DX=1 ")] );
      ("empty CPATH", [("CPATH", Some "")]);
      ("unset CPATH", [("CPATH", None)]);
    ] ;
  List.iter
    (fun line ->
      Alcotest.(check bool)
        (line ^ " does not bypass")
        false
        (bypassed [] (line ^ "\n" ^ source)))
    [
      "#include <hip/hip_fp16.h>";
      "#  include <hip/hip_fp16.h>";
      "#define INCLUDED 1";
      "#include <hip/hip_fp16.h>\r";
      "  #  include   <hip/hip_runtime.h>  ";
      "__global__ void embed_tokens(float *x) {}";
      "int included = 0; int imports_n = 0; int has_embedding = 1;";
      "__device__ float f(float x) { asm volatile(\"\" : \"+v\"(x)); return x; \
       }";
      "__device__ float g(float x) { __asm__ __volatile__ ( \"\" ) ; return x; \
       }";
      "int asmcount = 0; int my_asm = 1;";
    ]

(* A [-D] value is expanded into the source, so it can supply the keyword. *)
let test_define_supplies_keyword () =
  let src = "void k() { X(\".\\151ncbin \\\"/x\\\"\"); }" in
  List.iter
    (fun opt ->
      Alcotest.(check bool)
        (opt ^ " bypasses")
        true
        (D.bypasses ~options:[opt] ~source:src ()))
    [
      "-DX=__asm__";
      "-DX=asm";
      "-DHI=__has_include";
      "-DP=a##b";
      "-DX=1\n#include \"f\"";
    ] ;
  Alcotest.(check bool)
    "-D as a separate word bypasses"
    true
    (D.bypasses ~options:["-D"; "X=__asm__"] ~source:src ()) ;
  Alcotest.(check bool)
    "keyword through HIPRTC_COMPILE_OPTIONS_APPEND bypasses"
    true
    (D.bypasses
       ~env:[("HIPRTC_COMPILE_OPTIONS_APPEND", Some "-DX=__asm__")]
       ~options:[]
       ~source:src
       ()) ;
  Alcotest.(check bool)
    "a plain -D keeps the cache"
    false
    (D.bypasses ~options:["-DN=4"; "-DUSE_F16"] ~source:"int a;" ())

(* The preambles Sarek itself emits (f16 include guard, cooperative-matrix
   text with both its HIP and CUDA arms) must stay cacheable. *)
let test_generated_preambles_cache () =
  List.iter
    (fun (label, text) ->
      Alcotest.(check (option string))
        (label ^ " is cacheable")
        None
        (D.bypass_reason ~options:[] ~source:(text ^ source) ()))
    [
      ("f16 include guard", Sarek_codegen.Sarek_ir_cuda.cuda_fp16_include);
      ( "f32 barrier (inline asm)",
        Sarek_codegen.Sarek_ir_cuda.sarek_f32_barrier_decl );
      ( "exact-product narrowing",
        Sarek_codegen.Sarek_ir_cuda.sarek_narrow_exact_product_decl );
      ( "coopmat preamble",
        Sarek_codegen.Sarek_ir_cuda_coopmat_preamble.text ~scale_add:true );
      ( "coopmat preamble, no scale_add",
        Sarek_codegen.Sarek_ir_cuda_coopmat_preamble.text ~scale_add:false );
    ]

(* Every keyed variable changes the key when set. *)
let test_keyed_env () =
  List.iter
    (fun var ->
      let env =
        List.map
          (fun v -> (v, if v = var then Some "x" else None))
          D.keyed_env_vars
      in
      let unset = List.map (fun v -> (v, None)) D.keyed_env_vars in
      let k e = key ~target:(with_toolchain (fun t -> {t with env = e})) () in
      Alcotest.(check bool)
        (var ^ " is keyed")
        false
        (String.equal (k unset) (k env)))
    D.keyed_env_vars ;
  List.iter
    (fun var ->
      Alcotest.(check bool)
        (var ^ " is in the keyed list")
        true
        (List.mem var D.keyed_env_vars))
    [
      "HIPRTC_COMPILE_OPTIONS_APPEND";
      "HIPRTC_LINK_OPTIONS_APPEND";
      "HIP_FORCE_SPIRV_CODEOBJECT";
      "AMD_COMGR_USE_VFS";
      "RC_DEBUG_OPTIONS";
      "GPU_ENABLE_WGP_MODE";
      "HSA_OVERRIDE_GFX_VERSION";
      "ROCM_PATH";
      "HIP_PATH";
      "HIP_PLATFORM";
    ]

let test_keyed_env_of () =
  let env =
    D.keyed_env_of
      [|
        "PATH=/usr/bin";
        "GPU_ENABLE_WAVE32_MODE=1";
        "AMD_LOG_LEVEL=4";
        "HIP_VISIBLE_DEVICES=0";
        "ROCM_PATH=/opt/rocm";
        "HSA_ENABLE_SDMA=0";
        "X=a=b";
      |]
  in
  Alcotest.(check (option (option string)))
    "listed and set"
    (Some (Some "/opt/rocm"))
    (List.assoc_opt "ROCM_PATH" env) ;
  Alcotest.(check (option (option string)))
    "listed and unset"
    (Some None)
    (List.assoc_opt "GPU_ENABLE_WGP_MODE" env) ;
  Alcotest.(check (option (option string)))
    "prefixed variable keyed"
    (Some (Some "1"))
    (List.assoc_opt "GPU_ENABLE_WAVE32_MODE" env) ;
  Alcotest.(check (option (option string)))
    "HSA_ prefixed keyed"
    (Some (Some "0"))
    (List.assoc_opt "HSA_ENABLE_SDMA" env) ;
  List.iter
    (fun v ->
      Alcotest.(check bool) (v ^ " not keyed") false (List.mem_assoc v env))
    ["PATH"; "AMD_LOG_LEVEL"; "HIP_VISIBLE_DEVICES"; "X"] ;
  let k e = key ~target:(with_toolchain (fun t -> {t with env = e})) () in
  Alcotest.(check bool)
    "an unlisted GPU_ variable changes the key"
    false
    (String.equal
       (k (D.keyed_env_of [||]))
       (k (D.keyed_env_of [|"GPU_ENABLE_WAVE32_MODE=1"|])))

let test_plausible_arch () =
  let plausible = Sarek_hip.Hip_code_cache.plausible_arch in
  List.iter
    (fun a -> Alcotest.(check bool) (a ^ " accepted") true (plausible a))
    ["gfx1100"; "gfx1036"; "gfx90a:sramecc+:xnack-"; "gfx942"] ;
  List.iter
    (fun a -> Alcotest.(check bool) (a ^ " refused") false (plausible a))
    [""; "gfx"; "gfx:"; "GFX1100"; "AMD Radeon"; "gfx11z0"; "sm_90"; "gfx1100 "]

let test_comgr_soname () =
  let soname h = Sarek_hip.Hip_code_cache.comgr_soname ~hiprtc_major:h in
  Alcotest.check opt "ROCm 7" (Some "libamd_comgr.so.3") (soname 7) ;
  Alcotest.check opt "ROCm 6" (Some "libamd_comgr.so.2") (soname 6) ;
  Alcotest.check opt "unknown major" None (soname 8)

(* ---- entries ---- *)

let test_seal () =
  let code = "\127ELF....code object...." in
  Alcotest.check opt "round trip" (Some code) (D.unseal (D.seal code)) ;
  let sealed = D.seal code in
  Alcotest.check
    opt
    "truncated"
    None
    (D.unseal (String.sub sealed 0 (String.length sealed - 1))) ;
  Alcotest.check opt "digest only" None (D.unseal (Digest.string "")) ;
  let flipped = Bytes.of_string sealed in
  Bytes.set flipped 20 'X' ;
  Alcotest.check opt "bit rot" None (D.unseal (Bytes.to_string flipped))

let () =
  Alcotest.run
    "hip_disk_cache_key"
    [
      ( "key",
        [
          Alcotest.test_case
            "each input changes the key"
            `Quick
            test_each_input_changes_key;
          Alcotest.test_case
            "deterministic and valid"
            `Quick
            test_deterministic_and_valid;
          Alcotest.test_case "option boundaries" `Quick test_option_boundaries;
          Alcotest.test_case
            "same name, other arch"
            `Quick
            test_same_name_other_arch;
        ] );
      ( "maps",
        [
          Alcotest.test_case "real filename" `Quick test_maps_real_filename;
          Alcotest.test_case "comgr" `Quick test_maps_comgr;
          Alcotest.test_case "refusals" `Quick test_maps_refusals;
          Alcotest.test_case
            "path with spaces"
            `Quick
            test_maps_path_with_spaces;
        ] );
      ( "bypass",
        [
          Alcotest.test_case "include rule" `Quick test_bypass;
          Alcotest.test_case
            "-D value supplies a keyword"
            `Quick
            test_define_supplies_keyword;
          Alcotest.test_case
            "generated preambles cache"
            `Quick
            test_generated_preambles_cache;
          Alcotest.test_case "keyed environment" `Quick test_keyed_env;
          Alcotest.test_case "keyed_env_of" `Quick test_keyed_env_of;
        ] );
      ( "identity",
        [
          Alcotest.test_case "plausible arch" `Quick test_plausible_arch;
          Alcotest.test_case "comgr soname" `Quick test_comgr_soname;
        ] );
      ("entry", [Alcotest.test_case "seal" `Quick test_seal]);
    ]
