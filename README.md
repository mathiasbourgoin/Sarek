# Sarek - GPU Computing for OCaml

**SIMT Abstraction for Runtime Extensible Kernels**

[![Build Status](https://github.com/mathiasbourgoin/Sarek/actions/workflows/ci.yml/badge.svg)](https://github.com/mathiasbourgoin/Sarek/actions)

Sarek lets you write GPU kernels in OCaml syntax with a PPX (`[%kernel ...]`) and run them on CUDA, HIP, OpenCL, Vulkan and Metal devices, or on the CPU, without changing the kernel. This page tells you how to install it, how to run a first kernel, which backends have been tested and how, which modules you can rely on, and which issues are known.

**This is a preview release of an API that is still moving.** Only the modules listed in [Supported API and stability](#supported-api-and-stability) are meant to be relied on, and a few correctness issues are open ([Known limitations](#known-limitations)).

## Installation

You need OCaml 5.4.0 or later and Dune 3.15 or later, on Linux or macOS.

```bash
opam install sarek                          # DSL, runtime, Native and Interpreter CPU backends
opam install sarek-opencl sarek-tools       # add the backends you need, and sarek-device-info
sarek-device-info                           # list the devices Sarek finds
```

| Package | Contains |
|---|---|
| `sarek` | the `[%kernel]` PPX, the runtime (`Spoc_core`: devices, vectors, transfers), the launch API (`Sarek.Execute`), the kernel standard library (`Sarek_stdlib`), the code generators, and the Native and Interpreter CPU backends |
| `spoc` | the SDK `sarek` builds on: the backend plugin interface, the kernel IR, the intrinsic registry. Installed with `sarek` |
| `sarek-cuda` | CUDA backends: `CUDA/PTX` (default) and `CUDA/C` (NVRTC) |
| `sarek-hip` | AMD GPUs through ROCm and hiprtc (Linux only) |
| `sarek-opencl` | OpenCL GPUs and CPUs |
| `sarek-vulkan` | Vulkan, GLSL compiled to SPIR-V |
| `sarek-metal` | Apple GPUs, Metal (macOS only) |
| `sarek-tools` | `sarek-device-info`, which lists the devices of the backends installed next to it |
| `sarek-web` | optional: `sarek-web.webgpu_runtime`, which runs WGSL kernels on the browser's WebGPU API from OCaml compiled with js_of_ocaml; the only package that needs js_of_ocaml |

**No GPU SDK is needed to build.** Each GPU backend opens its driver libraries (`libcuda`, `libamdhip64` and `libhiprtc`, `libOpenCL`, `libvulkan`, the Metal framework) with `dlopen` when the program starts. A backend whose library is missing, or that finds no device, does not register and its devices do not appear; it is not an error. What each backend needs on the machine that runs the program is in [GPU Driver Setup](https://mathiasbourgoin.github.io/Sarek/docs/gpu_setup.html).

Versions are release dates (`YYYYMMDD`); see [Supported API and stability](#supported-api-and-stability).

**From source:**

```bash
git clone https://github.com/mathiasbourgoin/Sarek.git
cd Sarek
opam install . --deps-only --working-dir   # dependencies, in the current switch
dune build                                 # every package; add a target such as `sarek-hip` to build one
dune exec -- sarek-device-info             # the tool, from the checkout
```

## Quick start

`saxpy.ml` computes `y <- alpha * x + y` on the first device Sarek finds. It registers only the Native CPU backend, so it runs on any machine; GPU backends register the same way (see [Getting Started](https://mathiasbourgoin.github.io/Sarek/docs/getting_started.html#using-sarek-in-a-dune-project)).

```ocaml
open Sarek
module Device = Spoc_core.Device
module Vector = Spoc_core.Vector
module Transfer = Spoc_core.Transfer

(* Define a kernel: y <- alpha * x + y *)
let saxpy =
  [%kernel
    fun (x : float32 vector) (y : float32 vector) (alpha : float32) (n : int32) ->
      let open Sarek_stdlib.Std in
      let i = global_thread_id in
      if i < n then y.(i) <- alpha *. x.(i) +. y.(i)]

let () =
  (* Register the CPU backend, then enumerate devices. *)
  Sarek_native.Native_plugin.init () ;
  let _devices = Device.init () in
  match Device.best () with
  | None -> prerr_endline "no device available"
  | Some dev ->
      (* Get the IR from the kernel *)
      let _, kirc = saxpy in
      let ir =
        match kirc.Sarek.Kirc_types.body_ir with
        | Some ir -> ir
        | None -> failwith "No IR"
      in

      (* Create vectors *)
      let n = 1024 in
      let x = Vector.create Vector.float32 n in
      let y = Vector.create Vector.float32 n in
      for i = 0 to n - 1 do
        Vector.set x i (float_of_int i) ;
        Vector.set y i 1.0
      done ;

      (* Execute the kernel *)
      let block = Execute.dims1d 256 in
      let grid = Execute.dims1d ((n + 255) / 256) in
      Execute.run_vectors
        ~device:dev
        ~ir
        ~args:[Vec x; Vec y; Float32 2.5; Int n]
        ~block
        ~grid
        () ;
      Transfer.flush dev ;
      Printf.printf "y[10] = %f\n" (Vector.get y 10)
```

The `dune` file next to it names the PPX, the libraries the program calls and one library per backend it registers:

```lisp
(executable
 (name saxpy)
 (libraries sarek sarek.core sarek.stdlib sarek.native)
 (preprocess
  (pps sarek.ppx))
 (flags
  (:standard -w -33)))
```

`dune exec ./saxpy.exe` prints `y[10] = 26.000000` (2.5 * 10 + 1). The `-w -33` flag silences warning 33 (unused open) that `[%kernel]` expansions trigger in Dune's dev profile. Add `sarek-opencl.plugin`, `sarek-hip.plugin` and so on to `libraries`, and call each backend's `init ()` before `Device.init ()`; the table is in [Getting Started](https://mathiasbourgoin.github.io/Sarek/docs/getting_started.html#using-sarek-in-a-dune-project). `Device.best ()` returns a GPU if there is one (the first CUDA device, else the first OpenCL GPU, else the first other GPU), else the first OpenCL device, else the first device enumerated; `Device.by_framework "HIP"` selects a backend. `SPOC_DISABLE_GPU=1` keeps every GPU backend from registering.

## Supported backends and platforms

| Backend | Target | In CI | Run by hand on |
|---|---|---|---|
| Native | CPU, OCaml 5 domains | executed | |
| Interpreter | CPU, sequential or parallel | executed | |
| OpenCL | GPUs and CPUs | executed on a CPU runtime (Intel oneAPI) | RX 7900 XTX (Mesa rusticl) |
| CUDA/PTX | NVIDIA, AMD through ZLUDA | generated PTX assembled with `ptxas`, not executed | GTX 1070; RX 7900 XTX through ZLUDA |
| CUDA/C | NVIDIA, through NVRTC | generated source compiled with NVRTC, not executed | not recorded |
| HIP | AMD, ROCm | backend built and its tests compiled; kernels not compiled or executed | RX 7900 XTX (ROCm 7.2.4), Ryzen 9 7950X integrated GPU |
| Vulkan | GPUs, GLSL to SPIR-V | generated GLSL validated with `glslangValidator`, not executed | RX 7900 XTX (RADV) |
| Metal | Apple GPUs | built on Linux, MSL generation unit-tested; MSL not compiled, not executed (no macOS runner) | Apple M4, macOS 15 |
| WGSL | code generation for a browser WebGPU host (not a device) | validated with `naga` | |

CI is one Linux cell (Ubuntu, OCaml 5.4.0, in a container) with no GPU and no macOS runner, so no GPU backend is executed in CI. The hardware column records the machines used for manual validation, not a support guarantee: other GPUs, drivers and ROCm versions are untested. Windows is not supported (the runtime has POSIX-only C code). Details per backend: [Backends](https://mathiasbourgoin.github.io/Sarek/docs/backends.html).

## Supported API and stability

The supported modules for this release are:

- the kernel language: `[%kernel ...]` and the rules in [Kernel language notes](https://mathiasbourgoin.github.io/Sarek/docs/kernel_language.html);
- `Sarek_stdlib` (the kernel intrinsics, `Sarek_stdlib.Std`);
- `Spoc_core.Device`, `Spoc_core.Vector` and `Spoc_core.Transfer`;
- the `Sarek.Execute` launch entry points used in the guides (`dims1d`, `dims2d`, `dims3d`, `grid_for`, `run_vectors`, `run_vectors_outcome`). The quick start also reads `kirc.Sarek.Kirc_types.body_ir` from the pair `[%kernel ...]` returns; that field is the only part of `Sarek.Kirc_types` the guides use, so treat it as supported for that use and no more. A launch function that takes the kernel directly is a likely future change;
- the backend `init ()` functions, the package and library names, `sarek-device-info`, and the [documented environment variables](https://mathiasbourgoin.github.io/Sarek/docs/environment.html).

Everything else is internal and may change at any release, even when it is installed and has no `.mli` file. A few documented modules are meant to be used but are the most likely to change: `Sarek.Execute.Window`, `Sarek_policy`, `Sarek_gemm`, `Sarek_matrix`, `Spoc_core.Advanced`, `Spoc_core.Soa_vector` with `Sarek.Soa_launch`, and the raw layer `Spoc_core.Kernel`, `Runtime` and `Memory`. Versions are release dates, `YYYYMMDD`, above the 2021 packages' `20210823`; the scheme promises no compatibility, and breaking changes to the supported modules are listed in [CHANGES.md](CHANGES.md), in an entry that names the module and what a caller must change. `spoc` installs modules named `Sarek_*` because it holds the kernel IR; the runtime modules named `Spoc_*` ship in `sarek`. The full list, the reason for the names and how the packages relate are in [Supported API and stability](https://mathiasbourgoin.github.io/Sarek/docs/supported_api.html).

## Known limitations

Open issues that can change what a program computes, or that a first user is likely to meet (as of 2026-12-04; each link is the source of truth):

- `let%shared` without a size generates invalid OpenCL and assumes 256 in WGSL ([#450](https://github.com/mathiasbourgoin/Sarek/issues/450)); bare `float` does not have one meaning in every compiler stage ([#129](https://github.com/mathiasbourgoin/Sarek/issues/129)).
- Float-to-`int32` conversion of infinity and NaN differs between backends ([#531](https://github.com/mathiasbourgoin/Sarek/issues/531)); `Int32.abs` and `Int64.abs` of the minimum value are undefined in CUDA C and HIP ([#580](https://github.com/mathiasbourgoin/Sarek/issues/580)).
- The barrier-divergence analysis can accept a kernel in a corner case ([#582](https://github.com/mathiasbourgoin/Sarek/issues/582)); on CUDA/PTX a `for` loop whose runtime bound is the largest `int32` never terminates ([#573](https://github.com/mathiasbourgoin/Sarek/issues/573)).
- Several Metal atomics fail to compile or are not lowered ([#562](https://github.com/mathiasbourgoin/Sarek/issues/562), [#563](https://github.com/mathiasbourgoin/Sarek/issues/563), [#571](https://github.com/mathiasbourgoin/Sarek/issues/571), [#579](https://github.com/mathiasbourgoin/Sarek/issues/579)).
- Vulkan on AMD drivers: importing host memory was followed by a kernel oops and is off by default and refused ([#503](https://github.com/mathiasbourgoin/Sarek/issues/503)); asynchronous launches produced GPU page faults in one test, cause unconfirmed, fallback `SPOC_VULKAN_BATCH=1` ([#504](https://github.com/mathiasbourgoin/Sarek/issues/504)).
- WebGPU is not in `Device.default_frameworks`: the native WebGPU backend is an inert stub that never registers, so `Device.init ()` and `Runtime.init_device ()` never return a WebGPU device ([#600](https://github.com/mathiasbourgoin/Sarek/issues/600)). The browser runtime of `sarek-web` does not use the device registry.
- The on-disk kernel cache (`$XDG_CACHE_HOME/spoc`) holds native code that OpenCL and HIP drivers load. Sarek uses it only if the directory is a real directory (not a symlink) owned by the current user and not writable by others, its parent is not writable by others (unless sticky), and each entry is a regular file owned by the user and not writable by others, checked again on the opened file; otherwise it warns once and compiles without the cache. `SAREK_DISK_CACHE=0` turns it off. The cache is never emptied ([#586](https://github.com/mathiasbourgoin/Sarek/issues/586)).

Details and workarounds: [Known limitations](https://mathiasbourgoin.github.io/Sarek/docs/known_limitations.html).

## Documentation

- [Site](https://mathiasbourgoin.github.io/Sarek/): user guides, API documentation, examples, the [Playground](https://mathiasbourgoin.github.io/Sarek/playground.html) (kernel transpiler in the browser), the [Learn course](https://mathiasbourgoin.github.io/Sarek/learn/) and [benchmark results](https://mathiasbourgoin.github.io/Sarek/benchmarks/)
- [Getting Started](https://mathiasbourgoin.github.io/Sarek/docs/getting_started.html), [Backends](https://mathiasbourgoin.github.io/Sarek/docs/backends.html), [GPU Driver Setup](https://mathiasbourgoin.github.io/Sarek/docs/gpu_setup.html), [Device and backend selection](https://mathiasbourgoin.github.io/Sarek/docs/device_selection.html), [Environment variables](https://mathiasbourgoin.github.io/Sarek/docs/environment.html), [FAQ](https://mathiasbourgoin.github.io/Sarek/docs/faq.html)
- Performance and memory: [launch window and fusion](https://mathiasbourgoin.github.io/Sarek/docs/performance.html), [memory and transfers](https://mathiasbourgoin.github.io/Sarek/docs/memory.html), [matrix units](https://mathiasbourgoin.github.io/Sarek/docs/matrix.html)
- Per-package notes: [sarek/core](sarek/core/README.md), [sarek/sarek](sarek/sarek/README.md), [sarek-cuda](sarek-cuda/), [sarek-hip](sarek-hip/README.md), [sarek-opencl](sarek-opencl/), [sarek-vulkan](sarek-vulkan/), [sarek-metal](sarek-metal/)
- Development notes in the repository (git checkout; not in the release archive): [implementation notes and repository layout](https://github.com/mathiasbourgoin/Sarek/blob/main/docs/implementation-notes.md), [the PTX emitter](https://github.com/mathiasbourgoin/Sarek/blob/main/docs/ptx-emitter.md), [capability model](https://github.com/mathiasbourgoin/Sarek/blob/main/docs/design/capability-model.md), [floating-point contraction policy](https://github.com/mathiasbourgoin/Sarek/blob/main/docs/fp-contraction-policy.md)
- [CHANGES.md](CHANGES.md) lists changes; [COVERAGE.md](https://github.com/mathiasbourgoin/Sarek/blob/main/COVERAGE.md) explains coverage measurement

## Development

Run the tests from a clone (`dune runtest`); `SPOC_DISABLE_GPU=1` stops every GPU backend from registering, and `SPOC_DISABLE_CUDA`, `SPOC_DISABLE_HIP`, `SPOC_DISABLE_OPENCL`, `SPOC_DISABLE_VULKAN` or `SPOC_DISABLE_METAL` stops one. Programs and the tests that go through `Device.init` then see only the remaining devices; the backend tests under `sarek-*/test` open their driver directly and still run when it is present. `make benchmarks` runs the benchmark suite on every available device; it needs a git checkout. Contributions, the documentation-snippet check and the conventions for referring to issues are in [CONTRIBUTING.md](https://github.com/mathiasbourgoin/Sarek/blob/main/CONTRIBUTING.md). Part of this codebase's recent rework was done with the assistance of AI agents; bug reports are welcome on [GitHub Issues](https://github.com/mathiasbourgoin/Sarek/issues).

## Project history

This work originates from Mathias Bourgoin's PhD thesis at UPMC-LIP6 laboratory (Paris) and was partially funded by the OpenGPU project. Development continued at Verimag laboratory (Grenoble, 2014-2015) and LIFO laboratory (Orléans, 2015-2018). Current maintainer: Mathias Bourgoin ([Nomadic Labs](https://www.nomadic-labs.com)).

## License

See [LICENSE.md](LICENSE.md) for license information.
