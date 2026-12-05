---
layout: page
title: GPU Driver Setup
---

# GPU Driver Setup

Sarek's GPU backends do not link against a GPU SDK. Each backend package opens its driver
libraries when the program starts (`dlopen` through `ctypes-foreign`), so no CUDA toolkit,
ROCm, OpenCL or Vulkan SDK is needed to *build* Sarek or a program that uses it. A backend
whose library is missing, or that finds no device, does not register and its devices do not
appear in the device list; it is not an error. This page lists what each backend needs on the
machine that *runs* the program.

| Backend (package) | Needed at run time | Notes |
|---|---|---|
| CUDA/PTX (`sarek-cuda`) | the NVIDIA driver (`libcuda.so.1`), or ZLUDA's `libcuda.so.1` for AMD GPUs | no NVRTC needed: Sarek emits PTX itself |
| CUDA/C (`sarek-cuda`) | the NVIDIA driver and NVRTC (`libnvrtc`, from the CUDA toolkit) | registered by `Sarek_cuda.Cuda_c_plugin.init ()` |
| HIP (`sarek-hip`) | the ROCm runtime (`libamdhip64.so`) and `libhiprtc.so` | see the [HIP backend README](https://github.com/mathiasbourgoin/Sarek/blob/main/sarek-hip/README.md) |
| OpenCL (`sarek-opencl`) | an OpenCL ICD loader (`libOpenCL.so.1`) and at least one OpenCL implementation | CPU runtimes count |
| Vulkan (`sarek-vulkan`) | the Vulkan loader (`libvulkan.so.1`) and a driver, plus `glslangValidator` or `libshaderc` to compile GLSL to SPIR-V | see the [Vulkan backend README](https://github.com/mathiasbourgoin/Sarek/blob/main/sarek-vulkan/README.md) |
| Metal (`sarek-metal`) | macOS (the Metal framework) | |
| Native, Interpreter (`sarek`) | nothing | CPU backends |

The library names come from the `dlopen` calls in each backend (`Cuda_bindings.ml`,
`Hip_bindings.ml`, `Hip_rtc.ml`, `Opencl_bindings.ml`, `Vulkan_bindings.ml`, `Shaderc.ml`,
`Metal_bindings.ml`). Check what a machine exposes with:

```bash
sarek-device-info     # from the opam package sarek-tools; in a source checkout: dune exec -- sarek-device-info
```

If a backend does not appear, see [Troubleshooting](faq.html#troubleshooting) and
[Device and backend selection](device_selection.html).

## CUDA

For NVIDIA GPUs, especially newer architectures:

- **CUDA toolkit**: 12.9 or later recommended
- **Driver**: CUDA 12.9 requires driver 575+; CUDA 13.1+ requires driver 580+
- **Blackwell GPUs** (RTX 5000 series, compute capability 12.0): minimum CUDA 12.9 with
  driver 575, recommended CUDA 13.1 with driver 580+

The "CUDA Version" shown by `nvidia-smi` is the highest CUDA runtime API version the driver
supports; it can differ from the installed toolkit version.

**`CUDA_ERROR_UNKNOWN(222)` when loading PTX on a new GPU.** This usually means mismatched
CUDA toolkit and driver versions on a newer architecture (for example CUDA 13.1 with driver
575: use CUDA 12.9, or update the driver to 580+). Check with `nvidia-smi` (driver) and
`nvcc --version` (toolkit), and see the [FAQ](faq.html#cuda-backend-questions).

On a compute capability 9.0+ device, CUDA/C (NVRTC) compiles for `compute_90` and lets the
driver JIT-compile for the actual hardware (`Cuda_nvrtc.ml` prefers `compute_90` for newer
architectures). The default CUDA/PTX path does not: it rewrites the PTX `.target` to the
device's own SM, for example `sm_120` on compute capability 12.0 (`Cuda_ptx_isa.with_sm_target`).

## AMD GPUs

Two paths:

- **`sarek-hip`**: the native ROCm path (hiprtc compiles to a gfx code object, launched with
  `hipModuleLaunchKernel`), no ZLUDA involved. It reuses the CUDA-C generator, because HIP
  C++ accepts the CUDA-C subset Sarek emits. Measured against OpenCL and Vulkan on an
  RX 7900 XTX in
  [docs/benchmarks/hip-vs-opencl-vulkan-2026-07-24.md](https://github.com/mathiasbourgoin/Sarek/blob/main/docs/benchmarks/hip-vs-opencl-vulkan-2026-07-24.md).
- **CUDA/PTX under ZLUDA**: see below. The PTX emitter's AMD device evidence comes from this
  path.

OpenCL (through Mesa rusticl or ROCm) and Vulkan (RADV) also drive AMD GPUs.

### CUDA/PTX via ZLUDA

The CUDA backend also runs on AMD GPUs through
[ZLUDA](https://github.com/vosen/ZLUDA), a CUDA implementation on top of ROCm. ZLUDA ships the
CUDA driver API but not NVRTC, so only the CUDA/PTX backend (the default) is available:
kernels that explicitly select the CUDA/C (NVRTC) backend will not run.

```bash
# Prerequisites: ROCm and a supported AMD GPU (tested with ROCm 7.2, RDNA3).
# Download a ZLUDA release and point the dynamic loader at it:
LD_LIBRARY_PATH=/path/to/zluda sarek-device-info
# -> AMD Radeon RX 7900 XTX [ZLUDA] (CUDA/PTX)
```

Tested on an RX 7900 XTX with ZLUDA v7-preview.3.

## OpenCL

If OpenCL does not detect your device, install the matching ICD (Installable Client Driver):

- **NVIDIA**: the NVIDIA driver with OpenCL support
- **AMD**: ROCm, or Mesa rusticl (`RUSTICL_ENABLE=radeonsi`)
- **Intel**: the Intel OpenCL runtime
