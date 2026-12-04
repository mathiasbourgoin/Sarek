# Implementation notes and development status

This page collects the implementation-level notes that used to open the top-level
[README](../README.md): what was added during the 2024-2026 rework, the feature
details behind the backend table, and the repository layout. It describes the state of the
code; it is not a stability promise (see "Supported API and stability" in the README).

## What is Sarek?

**Sarek** is the user-facing DSL and compiler. Write kernels in OCaml with `[%kernel ...]`, and Sarek compiles them to an IR at build time; the GPU code is generated from that IR at run time, when a kernel is first launched on a device.

**SPOC** (SIMT Programming for OCaml) is Sarek's runtime layer: device abstraction, vectors and transfers, and the backend plugin interface. Its runtime modules keep the `Spoc_` prefix, so programs use `Spoc_core.Device` and `Spoc_core.Vector`. They ship in the `sarek` opam package (findlib `sarek.core`); each GPU backend is a `sarek-<backend>` package, and the `spoc` package holds the SDK libraries (`spoc.framework`, `spoc.ir`, `spoc.registry`, `spoc.backend-error`).

## Recent development

This codebase has undergone significant modernization (2024-2026):

- **OCaml 5.4 support** with effect handlers and domains
- **Code quality improvements** across all GPU backends
- **Structured error handling** replacing untyped exceptions
- **Plugin-based architecture** for extensible backend support
- **Test coverage** with unit and end-to-end tests
- **Documentation** for all major components
- **WGSL/WebGPU codegen** — a transpiler target emitting WGSL for browser-side execution
- **In-browser Playground** — live kernel transpiler at [mathiasbourgoin.github.io/Sarek/playground.html](https://mathiasbourgoin.github.io/Sarek/playground.html)
- **Interactive Learn course** — edit and run Sarek kernels on your GPU in the browser at [mathiasbourgoin.github.io/Sarek/learn/](https://mathiasbourgoin.github.io/Sarek/learn/)
- **PTX direct emitter** — `Sarek_ir_ptx` emits NVIDIA PTX directly from Sarek IR, bypassing NVRTC. It is the **default** device path of the CUDA backend (`Cuda_ptx_plugin`); the NVRTC/C path remains available as `Cuda_c_plugin`
- **HIP backend** (`sarek-hip`) — native ROCm/hiprtc backend for AMD GPUs, not going through ZLUDA. Measured against OpenCL and Vulkan on an RX 7900 XTX in [docs/benchmarks/hip-vs-opencl-vulkan-2026-07-24.md](benchmarks/hip-vs-opencl-vulkan-2026-07-24.md)
- **float16 element type** — `float16` vectors and kernel values, with compute-in-f32 semantics and explicit narrowing. Codegen exists on the CUDA-C / HIP path (both go through `Sarek_ir_cuda`) and on the PTX path, where `f16` is a storage type held in `.b16` registers with arithmetic in f32 (see [the PTX emitter notes](ptx-emitter.md)); the Interpreter also runs `f16`: it lists `Float16` in `Sarek_interp_capability.device_features` and rounds through IEEE binary16 in `Sarek_float16`. The remaining targets refuse it — but *not* all for the same kind of reason, and the difference matters:
  - **refused by measurement** — OpenCL (rusticl/radeonsi) and GLSL/Vulkan (RADV's ACO): the driver absorbs the f32→f16 narrowing into the arithmetic feeding it, so a measured fraction of binary16 inputs disagrees with the interpreter — 620/63488 on OpenCL, 2912/63488 on GLSL — and the available remedy does not work (no affordable barrier on the OpenCL path; `precise` does not prevent it on GLSL). Devices, counts and reproducers in [docs/fp-contraction-policy.md](fp-contraction-policy.md)
  - **not implemented yet** — Metal and WGSL: both arms raise `unsupported_construct` and say so ("not yet supported (#57 slice 2)"); these are deferrals, not measured refusals
  - Native does not list `Float16` among its device features at all; it carries f16 vectors as a storage type only

  See [docs/design/f16-dsl-element-type.md](design/f16-dsl-element-type.md) and the `TFloat16` arms of each generator
- **Structure-of-Arrays device layout** — a record-typed vector parameter can be lowered as SoA (one coalesced device array per scalar leaf) instead of packed AoS; CUDA/PTX only, via `Spoc_core.Soa_vector` + `Sarek.Soa_launch.run_soa`. Design and measurements in [docs/optimization/tier1b-emitter-soa-handoff.md](optimization/tier1b-emitter-soa-handoff.md)
- **In-tree kernel libraries**, all written in pure Sarek rather than per-backend:
  `Sarek_gemm` (shared-memory tiled SGEMM; every backend with a block-shared-memory
  model — i.e. all but the sequential Interpreter), `Sarek_worklist` (dynamic
  parallelism over an atomic work queue, serving the use cases CUDA CDP targets
  without any device-side launch mechanism), `Sarek_df64` / `Sarek_real64`
  (double-float software extended precision for devices with no usable `float64`)
- **Machine-checked formal models** — **94 theorems are checked to agree with the code that actually ships**, not merely with the Rocq model: 50 (the PTX layout theory) via its own extraction run directly against production, exhaustively over every record/variant shape up to a bound plus randomised beyond it; 44 (two type-safety modules) via QCheck differential testing against the real typer/unifier, sampled over 2000/1000 random cases — sampling, not exhaustive, so treat it as strong agreement evidence rather than a transported proof. `scripts/check-production-link.py` derives these numbers by mechanically verifying each production-link claim against its named test file's real content (a claim whose test regresses fails the gate) and reading theorem counts from the committed, drift-checked `formal/*/proof-ledger.json` files. Run `scripts/check-production-link.py` directly (no rebuild, no container, seconds not minutes) to reproduce them yourself; `scripts/check-formal-proofs.sh` runs the same check after a from-scratch `coqchk`-verified rebuild, which is the stronger guarantee but also destroys uncommitted work under `formal/` on its way out, so prefer the standalone script unless you specifically need the rebuild. No gate compares this sentence's digits against either script's output, so treat the numbers above as a snapshot, not a live figure. The three Rocq projects under `formal/` (`convergence-safety`, `type-safety`, `codegen-ptx`) additionally carry model-only proofs — machine-checked against the Rocq model itself, with no mechanical link to shipped code — listed separately in `docs/formal/rocq-value-ledger.md`, which explains what those do and do not cover
- **Executable codegen gates in CI** — the CI image ships CUDA 12.6 `ptxas`/`nvdisasm`/NVRTC, `glslangValidator`, `naga` and OpenCL-capable `clang`, and `ci/assert-toolchain.sh` fails the job if any of them is missing, so a self-skipping gate can no longer report success

## Core features

- **Type Safety**: GADTs and phantom types for compile-time guarantees
- **Zero-Copy**: Efficient memory sharing between host and device
- **Automatic Selection**: Runtime backend selection based on available hardware
- **Intrinsics**: Extensive library of GPU intrinsics (math, atomics, barriers). The PTX emitter lowers 83 intrinsic names natively, enumerated from its own dispatch registry (`Sarek_ir_ptx_expr.intrinsic_registry`)
- **Custom Types**: Support for records and variants in kernels, laid out with the aligned C-ABI rule shared by the host PPX, the C-family backends and the PTX emitter
- **Numeric widths**: `int32`, `int64`, `float32`, `float64`; `float16` on the CUDA-C, HIP and PTX paths and in the Interpreter (refused on OpenCL and Vulkan, not yet implemented on Metal and WGSL — see the float16 bullet above for which refusals are measured and which are unimplemented); `Sarek_df64` / `Sarek_real64` for software extended precision where a device has no usable `float64`
- **Capability refusals over silent fallback**: a kernel using a width or feature a target cannot honour is refused with a stated reason and provenance rather than quietly downgraded — see [docs/design/capability-model.md](design/capability-model.md)
- **Debug Logging**: Controlled via `SAREK_DEBUG` environment variable

## Repository layout

```
spoc/              Low-level SDK and plugin interface
├── framework/     Plugin registration and backend interface
├── ir/            Intermediate representation (IR)
└── registry/      Intrinsic function registry

sarek/             Runtime and PPX compiler
├── core/          Device abstraction and memory management (incl. Soa_vector)
├── core_base/     Vector representation and host storage
├── codegen/       All code generators: PTX, CUDA C, OpenCL C, GLSL, MSL, WGSL
├── execute/       Launch pipeline (Execute, Soa_launch)
├── framework/     Framework integration
├── interp/        IR interpreter
├── ppx/           Sarek PPX compiler
├── sarek/         Unified execution dispatcher
├── transpile/     Standalone / in-browser transpiler
├── plugins/       Native and Interpreter backends (+ inert WebGPU stub)
└── Sarek_*/       Kernel libraries: stdlib, gemm, worklist, df64, real64,
                   float64, geometry, tuple_vec

GPU Backends:
├── sarek-cuda/    NVIDIA CUDA backend (CUDA/PTX default, CUDA/C via NVRTC)
├── sarek-hip/     AMD ROCm/HIP backend
├── sarek-opencl/  OpenCL backend (multi-vendor)
├── sarek-vulkan/  Vulkan/GLSL backend
└── sarek-metal/   Apple Metal backend

Tools (opam package sarek-tools):
└── tools/         sarek-device-info: devices of every installed backend

Formal models (Rocq):
├── formal/convergence-safety/   Barrier-safety analysis
├── formal/type-safety/          Sarek PPX type system
└── formal/codegen-ptx/          PTX emission + aggregate byte layout
```
