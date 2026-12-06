---
layout: page
title: Device & Backend Selection
---

# Device & Backend Selection

Sarek auto-detects every available backend at startup (CUDA, HIP, OpenCL, Vulkan, Metal, plus
the CPU **Native** and **Interpreter** backends) and exposes each physical device. This
page explains how to list those devices and how to pick — or exclude — a specific backend
or device.

## List available devices

```bash
sarek-device-info          # from the opam package sarek-tools
```

In a source checkout, run `dune exec -- sarek-device-info` instead.

This prints every detected device across all backends with its framework and
capabilities, e.g.:

```
[0] AMD Radeon RX 7900 XTX (radeonsi, navi31) (OpenCL)
[1] AMD Radeon RX 7900 XTX (RADV NAVI31) (Vulkan)
[2] CPU Native (Parallel, 32 cores) (Native)
[3] CPU Interpreter (Sequential) (Interpreter)
```

On a machine with ROCm, HIP devices are listed as well, with the framework `HIP`.

The bracketed index is the device id used by `-d <id>` below. Note that the *same*
physical GPU usually appears more than once — once per framework that can drive it (e.g.
OpenCL and Vulkan).

## Which device is the default?

`Device.init ()` enumerates the devices of every default backend, in this order: CUDA, HIP,
OpenCL, Vulkan, Metal, Native, Interpreter (`Device.default_frameworks`). Pass
`~frameworks:["OpenCL"; "Native"]` to the first call to choose another set.
`Runtime.init_device ()` and `Runtime.all_devices ()` use the same default; without a
`?framework` argument they find HIP, Vulkan and Metal devices too. A backend is found only if the
program has registered it (its `init ()` call): a program that registers and links the Native
backend gets a Native CPU device on a machine with no GPU and no OpenCL device. A program that
registers only the Interpreter gets the Interpreter device. `init_device ()` fails with "No GPU
device available" only when no registered backend exposes a device.

`Device.best ()`, and so `Runtime.init_device ()`, prefers a GPU (`Device.is_gpu`): the first CUDA
device; if there is none, the first OpenCL GPU; if there is none, the first other GPU in
enumeration order. Only when there is no GPU does it fall back to a CPU device: the first OpenCL
device (a CPU runtime counts), else the first device enumerated. A CPU-only OpenCL runtime
(pocl, for example) therefore no longer hides a HIP, Vulkan or Metal GPU
([#600](https://github.com/mathiasbourgoin/Sarek/issues/600)). With an OpenCL GPU and a HIP GPU
the OpenCL one wins; to get a particular backend, pick it yourself, for example
`Device.by_framework "HIP"`. WebGPU is not in the default list: its native backend is a stub
that never registers.

## Disable backends with environment variables

Set any of these to `1` to keep that backend from registering at all. This is the
simplest way to avoid a flaky or unsupported driver, or to force execution onto a
particular backend.

| Variable | Effect |
|---|---|
| `SPOC_DISABLE_CUDA=1` | Skip the CUDA backend |
| `SPOC_DISABLE_HIP=1` | Skip the HIP (ROCm) backend |
| `SPOC_DISABLE_OPENCL=1` | Skip the OpenCL backend |
| `SPOC_DISABLE_VULKAN=1` | Skip the Vulkan backend |
| `SPOC_DISABLE_METAL=1` | Skip the Metal backend |
| `SPOC_DISABLE_GPU=1` | Skip **all** GPU backends (CUDA, HIP, OpenCL, Vulkan, Metal) |

Examples:

```bash
# Run only on Vulkan (skip the OpenCL view of the same GPU)
SPOC_DISABLE_OPENCL=1 sarek-device-info

# Force CPU-only execution (no GPU backends register)
SPOC_DISABLE_GPU=1 dune exec -- my_program.exe
```

## Test-only strictness variable

`SAREK_REQUIRE_PTX=1` is read by one test, `sarek/tests/e2e/test_soa_emitter_equiv.ml`,
not by the library. Unset (the default everywhere, including CI), a host with no
CUDA/PTX device silently skips that test's SoA legs and the binary still exits 0 —
the normal, desired outcome on the vast majority of hosts. Set to exactly `1` on a
host that is expected to have a CUDA/PTX device (e.g. a ZLUDA-equipped machine), it
turns "no device reported framework `CUDA/PTX`" into a failure, so a regression that
silently drops the device is caught instead of reading as a pass. It is opt-in-by-hand:
no dune rule, Makefile target or CI job sets it today.

```bash
SAREK_REQUIRE_PTX=1 LD_LIBRARY_PATH=$HOME/opt/zluda \
  dune exec sarek/tests/e2e/test_soa_emitter_equiv.exe
```

## Select a device in the example / benchmark programs

The bundled e2e examples and benchmarks accept backend/device flags:

| Flag | Effect |
|---|---|
| `-d <id>` | Run on the device with this index (from `sarek-device-info`) |
| `--vulkan` | Use the first Vulkan device |
| `--native` | Use the CPU Native (parallel) backend |
| `--interpreter` | Use the CPU Interpreter backend |
| `--metal` | Use the first Metal device |
| `--benchmark` | Run across all available devices |

```bash
# Vector-add on the Vulkan device specifically
dune exec sarek/tests/e2e/test_vector_add.exe -- --vulkan

# …on device id 2
dune exec sarek/tests/e2e/test_vector_add.exe -- -d 2
```

> Tip: when several frameworks expose the same GPU, the default device (see
> [above](#which-device-is-the-default)) is the first OpenCL device if there is no CUDA device,
> even when that device is a CPU runtime and not the GPU the other frameworks expose. Use
> `--vulkan` or `-d <id>` to target a different framework for the same hardware.

## See also

- [Backends](backends.html) — what each backend supports.
- [HIP backend](https://github.com/mathiasbourgoin/Sarek/blob/main/sarek-hip/README.md) — ROCm requirements, and why one AMD machine can list several HIP devices.
- [Troubleshooting](faq.html#troubleshooting) — what to do when a backend faults or a
  device misbehaves.
