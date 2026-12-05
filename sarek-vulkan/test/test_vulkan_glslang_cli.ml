(******************************************************************************)
(* SPDX-License-Identifier: CECILL-B                                          *)
(* SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com> *)
(******************************************************************************)

(* The glslangValidator fallback of the Vulkan backend runs the tool without a
   shell: the entry point and the file names reach it as single arguments, so
   shell syntax in them is never executed. Needs glslangValidator in PATH (the
   tests skip without it); needs no GPU. *)

open Sarek_vulkan

let shader =
  "#version 450\n\
   layout(local_size_x = 1) in;\n\
   layout(std430, binding = 0) buffer B { int data[]; };\n\
   void main() { data[0] = 1; }\n"

let skip_without_glslang () =
  if not (Vulkan_api_base.glslang_available ()) then Alcotest.skip ()

let spirv_magic = "\x03\x02\x23\x07"

let test_compiles () =
  skip_without_glslang () ;
  let spirv =
    Vulkan_api_base.compile_glsl_to_spirv_cli ~entry_point:"main" shader
  in
  Alcotest.(check bool) "non-empty SPIR-V" true (String.length spirv > 20) ;
  Alcotest.(check string)
    "SPIR-V magic number"
    spirv_magic
    (String.sub spirv 0 4)

let test_entry_point_is_not_run_by_a_shell () =
  skip_without_glslang () ;
  let marker =
    Filename.concat
      (Filename.get_temp_dir_name ())
      (Printf.sprintf "sarek_glslang_marker_%d" (Unix.getpid ()))
  in
  (try Sys.remove marker with Sys_error _ -> ()) ;
  let entry_point = Printf.sprintf "main; touch %s #" marker in
  (* glslangValidator may accept or reject this name; either way no shell may
     run the command it contains. *)
  (try ignore (Vulkan_api_base.compile_glsl_to_spirv_cli ~entry_point shader)
   with Vulkan_error.Vulkan_error _ -> ()) ;
  let created = Sys.file_exists marker in
  (try Sys.remove marker with Sys_error _ -> ()) ;
  Alcotest.(check bool)
    "the shell command in the entry point did not run"
    false
    created

let test_failure_reports_tool_output () =
  skip_without_glslang () ;
  match
    Vulkan_api_base.compile_glsl_to_spirv_cli
      ~entry_point:"main"
      "#version 450\nthis is not glsl\n"
  with
  | _ -> Alcotest.fail "invalid GLSL compiled"
  | exception Vulkan_error.Vulkan_error e ->
      let msg = Vulkan_error.to_string e in
      let contains needle =
        match Str.search_forward (Str.regexp_string needle) msg 0 with
        | _ -> true
        | exception Not_found -> false
      in
      Alcotest.(check bool)
        "error names the tool"
        true
        (contains "glslangValidator failed:") ;
      Alcotest.(check bool)
        "error carries the tool's own diagnostic"
        true
        (contains "ERROR")

let () =
  Alcotest.run
    "vulkan glslangValidator fallback"
    [
      ( "cli",
        [
          Alcotest.test_case "compiles a shader" `Quick test_compiles;
          Alcotest.test_case
            "entry point is not run by a shell"
            `Quick
            test_entry_point_is_not_run_by_a_shell;
          Alcotest.test_case
            "failure reports the tool output"
            `Quick
            test_failure_reports_tool_output;
        ] );
    ]
