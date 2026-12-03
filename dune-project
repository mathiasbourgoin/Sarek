(lang dune 3.15)
(name spoc)
(version dev)
(cram enable)

(generate_opam_files true)

; No package below declares `dune` in its `depends`: dune injects
; `"dune" {>= "3.15"}` into every generated .opam from `(lang dune 3.15)`, and
; below `(lang dune 3.23)` an explicit entry makes the generated output depend
; on which dune version generated it (duplicated bounds). Do not bump the lang
; version to work around this. scripts/check-dune-opam-portability.sh enforces it.

; ctypes >= 0.24.0: the f16 host path depends on Ctypes_bigarray.unsafe_address,
; a ctypes INTERNAL its public API does not cover (the kind GADT has no Float16
; arm, so Ctypes.bigarray_start raises for it). The resulting pointer is
; unmanaged; Memory.with_bigarray_ptr keeps the bigarray reachable instead. See
; sarek/core/Memory.ml and the GC-root test in
; sarek/tests/unit/test_float16.ml. 0.24.0 is the version this was verified
; against.

(source (github mathiasbourgoin/Sarek))
(license Cecill-B)
(authors "Mathias Bourgoin")
(maintainers "mathias.bourgoin@gmail.com")

; SDK/Framework - minimal types and plugin interface, no runtime
(package
 (name spoc)
 (synopsis "GPGPU framework for OCaml - SDK types and plugin interface")
 (description
  "SPOC provides a unified interface for GPU computing in OCaml.
This package contains the SDK: framework types, device abstraction,
IR types, and plugin registration interface.
Install sarek for the full runtime and DSL.")
 (depends
  (ocaml (>= 5.4.0))
  (ctypes (>= 0.24.0))
  (alcotest :with-test)
  (astring :with-test)))

; Sarek: full runtime, DSL, PPX, stdlib, and CPU backends
(package
 (name sarek)
 (synopsis "GPU kernel DSL for OCaml with runtime and CPU backends")
 (description
  "Sarek is a DSL for writing GPU kernels in OCaml syntax.
Includes the full runtime (Device, Vector, Memory management),
PPX preprocessor, standard library (Float32, Int32, etc.),
and CPU backends (native, interpreter) for development and testing.
Install sarek-cuda, sarek-opencl, or sarek-vulkan for GPU execution.")
 (depends
  (ocaml (>= 5.4.0))
  (spoc (= :version))
  (ppxlib (>= 0.37.0))
  (ctypes (>= 0.24.0))
  (ctypes-foreign (>= 0.24.0))
  ; sarek.webgpu_runtime / sarek.transpile_web are public libraries, so they are
  ; part of @install — js_of_ocaml is a hard runtime dep, not a test-only one.
  (js_of_ocaml (>= 6.0.0))
  (js_of_ocaml-ppx (>= 6.0.0))
  (yojson :with-test)
  (alcotest :with-test)
  (astring :with-test)
  (fmt :with-test)
  (qcheck-core :with-test)))

; CUDA backend plugin
(package
 (name sarek-cuda)
 (synopsis "CUDA backend for Sarek GPU kernels")
 (description "Enables execution of Sarek kernels on NVIDIA GPUs via CUDA.")
 (depends
  (ocaml (>= 5.4.0))
  (sarek (= :version))
  (ctypes (>= 0.24.0))
  (ctypes-foreign (>= 0.24.0))
  (alcotest :with-test)
  (astring :with-test))
 (depopts
  conf-cuda))

; HIP (ROCm/AMD) backend plugin - native, bypasses ZLUDA/PTX
(package
 (name sarek-hip)
 (synopsis "ROCm/HIP backend for Sarek GPU kernels")
 (description "Enables native execution of Sarek kernels on AMD GPUs via ROCm/HIP (hiprtc JIT); RDNA3 rocWMMA tensor-core GEMM path.")
 (depends
  (ocaml (>= 5.4.0))
  (sarek (= :version))
  (ctypes (>= 0.24.0))
  (ctypes-foreign (>= 0.24.0))
  (alcotest :with-test)
  (astring :with-test)))

; OpenCL backend plugin
(package
 (name sarek-opencl)
 (synopsis "OpenCL backend for Sarek GPU kernels")
 (description "Enables execution of Sarek kernels on GPUs and CPUs via OpenCL.")
 (depends
  (ocaml (>= 5.4.0))
  (sarek (= :version))
  (ctypes (>= 0.24.0))
  (ctypes-foreign (>= 0.24.0))
  (alcotest :with-test))
 (depopts
  conf-opencl))

; Vulkan backend plugin
(package
 (name sarek-vulkan)
 (synopsis "Vulkan compute backend for Sarek GPU kernels")
 (description "Enables execution of Sarek kernels on GPUs via Vulkan compute shaders.")
 (depends
  (ocaml (>= 5.4.0))
  (sarek (= :version))
  (ctypes (>= 0.24.0))
  (ctypes-foreign (>= 0.24.0))
  (alcotest :with-test)
  (astring :with-test))
 (depopts
  conf-vulkan))

; Metal backend plugin
(package
 (name sarek-metal)
 (synopsis "Metal backend for Sarek GPU kernels")
 (description "Enables execution of Sarek kernels on Apple GPUs via Metal framework (macOS/iOS).")
 (depends
  (ocaml (>= 5.4.0))
  (sarek (= :version))
  (ctypes (>= 0.24.0))
  (ctypes-foreign (>= 0.24.0))
  (alcotest :with-test)))

; Operator tools that aggregate every backend. They live in their own package,
; not in sarek: each backend package depends on sarek, so a sarek executable
; that links the backends makes sarek depend on its own dependents (a dune
; package-files cycle, and an opam build of sarek that can never see them).
(package
 (name sarek-tools)
 (synopsis "Command-line tools for Sarek (sarek-device-info)")
 (description
  "sarek-device-info lists the devices of every Sarek backend installed
alongside it: Native and Interpreter always, and CUDA, HIP, OpenCL, Vulkan or
Metal when the corresponding sarek-* package is installed.")
 (depends
  (ocaml (>= 5.4.0))
  (sarek (= :version)))
 (depopts
  sarek-cuda
  sarek-hip
  sarek-opencl
  sarek-vulkan
  sarek-metal))
