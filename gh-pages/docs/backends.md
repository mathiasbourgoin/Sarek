---
layout: page
title: Sarek Backends
---

# Supported Backends

You write a kernel once in OCaml; Sarek generates CUDA PTX, CUDA C, HIP C++, OpenCL C, GLSL
or Metal Shading Language from it, or runs it on the CPU. This page lists the backends, what
each needs, and what has been tested on real hardware. It is the reference for choosing which
`sarek-*` package to install.

A backend appears among the devices when its package is linked and registered with its `init ()`
call (see [Getting Started](getting_started.html#using-sarek-in-a-dune-project)) and its driver
is present. Driver requirements are in [GPU Driver Setup](gpu_setup.html).

| Backend | Framework name | Package | Target | Needs at run time |
|---|---|---|---|---|
| CUDA/PTX | `CUDA/PTX` | `sarek-cuda` | NVIDIA GPUs, and AMD GPUs through ZLUDA | NVIDIA driver, or ZLUDA's CUDA driver for AMD |
| CUDA/C | `CUDA/C` | `sarek-cuda` | NVIDIA GPUs, through NVRTC | NVIDIA driver and `libnvrtc` |
| HIP | `HIP` | `sarek-hip` | AMD GPUs, through ROCm and hiprtc | ROCm runtime and hiprtc |
| OpenCL | `OpenCL` | `sarek-opencl` | GPUs and CPUs of several vendors | OpenCL ICD loader and an implementation |
| Vulkan | `Vulkan` | `sarek-vulkan` | GPUs, GLSL compiled to SPIR-V | Vulkan loader and driver, `glslangValidator` or `libshaderc` |
| Metal | `Metal` | `sarek-metal` | Apple GPUs on macOS | the Metal framework |
| Native | `Native` | `sarek` | CPU, parallel (OCaml 5 domains) | nothing |
| Interpreter | `Interpreter` | `sarek` | CPU, sequential or parallel, for debugging | nothing |

`CUDA/PTX` is the default CUDA path; the CUDA family registers as two frameworks, and
`Device.filter_cuda ()` matches both. `Device.init ()` enumerates backends in this order: CUDA,
HIP, OpenCL, Vulkan, Metal, Native, Interpreter. Which device `Device.best ()` returns is
explained in [Device and backend selection](device_selection.html#which-device-is-the-default).

WGSL is a code-generation target, not a device; it is described at the end of this page.

## How each backend is tested

"Executed" means a Sarek kernel ran on a device and its result was compared with a reference.
The continuous integration (CI) runs one Linux cell (Ubuntu, OCaml 5.4.0, in a container) with
no GPU and no macOS runner.

| Backend | In CI | By hand, on hardware |
|---|---|---|
| Native, Interpreter | executed (unit and end-to-end tests) | |
| OpenCL | executed on an Intel oneAPI CPU runtime (the `make e2e-fast` tests); OpenCL C also checked with `clang` | RX 7900 XTX (Mesa rusticl) |
| CUDA/PTX | generated PTX assembled with `ptxas`, not executed | GTX 1070 (sm_61); RX 7900 XTX through ZLUDA |
| CUDA/C | generated source compiled with NVRTC, not executed | not recorded in the documentation |
| HIP | the OCaml backend is built and its tests are compiled; kernels are not compiled with hiprtc or executed | RX 7900 XTX (ROCm 7.2.4) and the Ryzen 9 7950X integrated GPU (gfx1036) |
| Vulkan | generated GLSL validated with `glslangValidator`, not executed | RX 7900 XTX (RADV) |
| Metal | built on Linux and MSL generation unit-tested (no device needed); MSL not compiled, not executed (no macOS runner) | Apple M4 (macOS 15) |
| WGSL | generated WGSL validated with `naga` | the in-browser [Learn course](../learn/) runs it on WebGPU |

The hardware column comes from the measurements and notes in the repository
([HIP report](https://github.com/mathiasbourgoin/Sarek/blob/main/docs/benchmarks/hip-vs-opencl-vulkan-2026-07-24.md),
[matrix units](matrix.html), [performance notes](performance.html)). It records what was run,
not a support guarantee: other GPUs, drivers and ROCm versions are untested. Open correctness
issues per backend are in [Known limitations](known_limitations.html).

## CUDA backends (`sarek-cuda`)

Targets NVIDIA GPUs. `CUDA/PTX` emits PTX directly from the Sarek IR and loads it with the CUDA
driver API; it does not need NVRTC, so it also works on stacks without it, such as ZLUDA.
`CUDA/C` generates CUDA C and compiles it with NVRTC; it is registered separately by
`Sarek_cuda.Cuda_c_plugin.init ()`.

- **Features**: shared memory, barriers, atomics, `float64`, records and variants. The PTX
  emitter's coverage and known gaps are in
  [docs/ptx-emitter.md](https://github.com/mathiasbourgoin/Sarek/blob/main/docs/ptx-emitter.md).
- **Setup**: [GPU Driver Setup](gpu_setup.html#cuda), including driver versions for recent
  architectures.

## HIP backend (`sarek-hip`)

Targets AMD GPUs through ROCm. It reuses the CUDA C generator (HIP C++ accepts the subset Sarek
emits), compiles the source at run time with hiprtc into a code object and launches it with
`hipModuleLaunchKernel`. ZLUDA is not involved.

- **Requirements and defaults**: the
  [sarek-hip README](https://github.com/mathiasbourgoin/Sarek/blob/main/sarek-hip/README.md).
  The ROCm runtime and hiprtc are opened at run time, so ROCm is not needed to build Sarek.
- **Measurements**: compared with OpenCL and Vulkan on an RX 7900 XTX in the
  [HIP report](https://github.com/mathiasbourgoin/Sarek/blob/main/docs/benchmarks/hip-vs-opencl-vulkan-2026-07-24.md).
- **Compiled kernels** are cached on disk; see [Environment variables](environment.html#compile-cache).
- A machine can list more than one HIP device: an integrated GPU appears next to a discrete one.

## OpenCL backend (`sarek-opencl`)

Targets GPUs and CPUs through an OpenCL ICD loader.

- **Features**: work-group barriers, local memory, math intrinsics.
- **CPU runtimes** count as OpenCL devices; the CI executes on one.
- **Setup**: an ICD loader (for example `ocl-icd-libopencl1` on Debian and Ubuntu) and an
  implementation for your device; see [GPU Driver Setup](gpu_setup.html#opencl).

## Vulkan backend (`sarek-vulkan`)

Generates GLSL compute shaders, compiles them to SPIR-V (with `glslangValidator` or the
`libshaderc` library) and runs them through Vulkan.

- **Features**: storage buffers and push constants; launches are batched (`SPOC_VULKAN_BATCH`).
- **Caveats**: host-memory import and asynchronous launches have open issues on AMD drivers; see
  [Known limitations](known_limitations.html#backends).
- Details: the
  [sarek-vulkan README](https://github.com/mathiasbourgoin/Sarek/blob/main/sarek-vulkan/README.md).

## Metal backend (`sarek-metal`)

Generates Metal Shading Language for Apple GPUs on macOS.

- **Features**: threadgroup memory, SIMD-group operations.
- **Limitations**: no `float64` on Apple GPUs (`Sarek_df64` offers software extended precision
  where a device has no usable `float64`); several atomics are not lowered, see
  [Known limitations](known_limitations.html#backends).
- **Tested** by hand on an Apple M4 only; there is no macOS runner in CI.

## Native CPU backend (`sarek.native`)

Runs kernels on the host CPU without GPU compilation, using OCaml 5 domains for parallelism. It
is the fallback when no GPU is present, and a way to debug kernel logic with ordinary tools. It
is part of the `sarek` package.

## Interpreter backend (`sarek.interpreter`)

Evaluates the Sarek IR step by step on the CPU. Use it to debug kernel logic and to check IR
transformations; it is slow by design.

## WebGPU / WGSL code-generation target

Sarek can emit **WGSL** (WebGPU Shading Language) compute shaders (`@compute @workgroup_size(...)`
entry points) to run in a browser through a JavaScript WebGPU host.

- **Not a device**: WGSL never appears in device enumeration. The transpiler that emits WGSL is
  `sarek.transpile`, in `sarek`; the browser runtime that dispatches it is
  `sarek-web.webgpu_runtime`, in the optional `sarek-web` package (built with js_of_ocaml).
- **Browser requirement**: a browser with WebGPU (Chrome/Chromium 113 or later).
- **Try it**: the [Playground](../playground.html) transpiles a Sarek kernel to WGSL, and the
  [Learn course](../learn/) runs kernels on your GPU through WebGPU.
