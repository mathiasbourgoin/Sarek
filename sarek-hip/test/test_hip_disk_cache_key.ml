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
  let path = "/home/u/my rocm/lib/libhiprtc.so.7" in
  Alcotest.check opt "spaces kept" (Some path) (find_hiprtc (maps [line path]))

(* ---- include rule ---- *)

let test_bypass () =
  let bypassed options src = D.bypasses ~options ~source:src in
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
      "--rocm-device-lib-path=/x";
    ] ;
  List.iter
    (fun src ->
      Alcotest.(check bool) "source include bypasses" true (bypassed [] src))
    ["#include \"local.h\"\n" ^ source; "#include </abs/h.h>\n" ^ source] ;
  List.iter
    (fun o ->
      Alcotest.(check bool) (o ^ " does not bypass") false (bypassed [o] source))
    ["-O3"; "-DSAREK=1"; "-ffast-math"; "-std=c++17"; "--offload-arch=gfx1100"] ;
  Alcotest.(check bool)
    "#include <hip/...> does not bypass"
    false
    (bypassed [] ("#include <hip/hip_fp16.h>\n" ^ source))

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
      ("bypass", [Alcotest.test_case "include rule" `Quick test_bypass]);
      ("entry", [Alcotest.test_case "seal" `Quick test_seal]);
    ]
