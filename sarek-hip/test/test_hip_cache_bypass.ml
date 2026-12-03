(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* The rule that keeps a compilation off the HIP code-object disk cache when
   it may read a file the key cannot see (Hip_cache_bypass). Pure: no GPU. *)

module B = Sarek_hip.Hip_cache_bypass

let source = "extern \"C\" __global__ void k(float *x) { x[0] = 1.0f; }"

let test_bypass () =
  let bypassed ?env options src = B.bypasses ?env ~options ~source:src () in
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
      ("system include behind a comment", "#  /* c */ include <cuda_fp16.h>");
      ("toolchain header", "#include <hip/hip_runtime.h>");
      ( "header with a paste macro",
        "#include <profile/InstrProfData.inc>\n\
         INSTR_PROF_SIMPLE_CONCAT(__as,m__)(\"\");" );
      ("pragma GCC dependency", "#pragma GCC dependency \"/x\"");
      ("_Pragma dependency", "_Pragma(\"GCC dependency \\\"/x\\\"\")");
      ("__DATE__", "const char *d = __DATE__;");
      ("__TIME__", "const char *d = __TIME__;");
      ("__TIMESTAMP__", "const char *d = __TIMESTAMP__;");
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
      "#include <cuda_fp16.h>";
      "#  include <mma.h>";
      "#define INCLUDED 1";
      "#include <cuda_fp16.h>\r";
      "  #  include   <cuda_fp16.h>  ";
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
        (B.bypasses ~options:[opt] ~source:src ()))
    [
      "-DX=__asm__";
      "-DX=asm";
      "-DHI=__has_include";
      "-DP=a##b";
      "-DX=1\n#include \"f\"";
      "-DX=1\r";
    ] ;
  Alcotest.(check bool)
    "keyword through RC_DEBUG_OPTIONS bypasses"
    true
    (B.bypasses
       ~env:[("RC_DEBUG_OPTIONS", Some "-DX=__asm__")]
       ~options:[]
       ~source:src
       ()) ;
  Alcotest.(check bool)
    "-D as a separate word bypasses"
    true
    (B.bypasses ~options:["-D"; "X=__asm__"] ~source:src ()) ;
  Alcotest.(check bool)
    "keyword through HIPRTC_COMPILE_OPTIONS_APPEND bypasses"
    true
    (B.bypasses
       ~env:[("HIPRTC_COMPILE_OPTIONS_APPEND", Some "-DX=__asm__")]
       ~options:[]
       ~source:src
       ()) ;
  Alcotest.(check bool)
    "a plain -D keeps the cache"
    false
    (B.bypasses ~options:["-DN=4"; "-DUSE_F16"] ~source:"int a;" ())

(* The preambles Sarek itself emits (f16 include guard, cooperative-matrix
   text with both its HIP and CUDA arms) must stay cacheable. *)
let test_generated_preambles_cache () =
  List.iter
    (fun (label, text) ->
      Alcotest.(check (option string))
        (label ^ " is cacheable")
        None
        (B.bypass_reason ~options:[] ~source:(text ^ source) ()))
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

let () =
  Alcotest.run
    "hip_cache_bypass"
    [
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
        ] );
    ]
