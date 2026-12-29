---
layout: page
title: Known Limitations
---

# Known Limitations

This page lists the open issues that can change what a program computes, or that a new user is
likely to meet, as of 2026-12-04. Each item cites its GitHub issue; check the issue for its
current state before relying on this page, and see the
[full list of open issues](https://github.com/mathiasbourgoin/Sarek/issues) for the rest. How
each backend is tested is in the [backend matrix](backends.html#how-each-backend-is-tested).

## Kernel language and numerics

- **Bare `float`** ([#129](https://github.com/mathiasbourgoin/Sarek/issues/129)). The issue
  reports that a bare `float` in kernel source does not have one meaning in every compiler
  stage (`float64` in the type checker, four bytes in runtime type registration), and that the
  memory space of an array type is ignored when types are unified.
- **Float to integer conversion, remaining gaps**
  ([#531](https://github.com/mathiasbourgoin/Sarek/issues/531)). The conversion saturates
  (NaN gives 0) on every backend unless a kernel holds `Raw_float_to_int_cast`. Not yet
  covered: `ECast` of a float on GLSL and WGSL (unspecified there), an `ECast` whose operand
  type the C-family emitters cannot determine (for instance an intrinsic result such as
  `(int)sqrtf(x)`, which stays a raw cast), the `Math.pow` int32 template (`(int)powf(...)`), and the
  generated Metal, GLSL and WGSL helpers have not been run on a device.
- **`Int32.abs` and `Int64.abs` on the minimum value**
  ([#580](https://github.com/mathiasbourgoin/Sarek/issues/580)). The Interpreter and Native
  wrap like OCaml. CUDA C and HIP print C `abs`/`llabs`, which is undefined for the minimum
  value; the Metal spelling has not been checked with a Metal compiler.
- **Barrier divergence check** ([#582](https://github.com/mathiasbourgoin/Sarek/issues/582)).
  The analysis that rejects a `block_barrier ()` under thread-dependent control flow can accept
  a kernel in which a helper's parameter has the same name as the helper itself. Do not treat
  acceptance as proof that every barrier is reached by all threads.
- **PTX `for` loop bounded by `max_int`**
  ([#573](https://github.com/mathiasbourgoin/Sarek/issues/573)). On CUDA/PTX, a `for i = lo to
  bound` loop whose bound equals the largest `int32` never terminates, because the counter wraps
  before the loop test. A loop with constant bounds is safe only if the compiler expands it
  fully, which it does only for at most 16 iterations of a small body that does not assign the
  loop variable (`Sarek_ir_ptx_unroll.ml`, `unroll_const`); any other loop that ends at the
  largest `int32` still hangs, as does a `downto` loop that ends at the smallest one.

## Backends

- **Metal atomics**
  ([#562](https://github.com/mathiasbourgoin/Sarek/issues/562),
  [#563](https://github.com/mathiasbourgoin/Sarek/issues/563),
  [#571](https://github.com/mathiasbourgoin/Sarek/issues/571),
  [#579](https://github.com/mathiasbourgoin/Sarek/issues/579)). `atomic_add` and
  `atomic_add_int32` always cast to `threadgroup`, so they fail to compile on a global buffer;
  `atomic_inc_global_int32`, `atomic_and_int32`, `atomic_or_int32`, `atomic_xor_int32`,
  `atomic_exch_int32` and `atomic_cas_int32` are not lowered; and the other atomic emitters
  use a fixed signed 32-bit type whatever the operand is. Kernels that use these atomics
  cannot be generated for, or fail to compile on, Metal. `atomic_add_global_int32` is not
  affected by #562.
- **Vulkan host-memory import** ([#503](https://github.com/mathiasbourgoin/Sarek/issues/503)).
  On one RX 7900 XTX workstation (RADV, Linux 7.1.2), importing host pages with
  `Transfer.register_host` was followed by a kernel oops in `amdgpu_hmm_invalidate_gfx`. The
  import is therefore off unless `SPOC_VULKAN_HOST_IMPORT=1` is set and is refused on AMD
  drivers even then, unless a second, deliberately named variable is set. `alloc_pinned` does
  not import and is not affected. See [Environment variables](environment.html).
- **Vulkan asynchronous launches** ([#504](https://github.com/mathiasbourgoin/Sarek/issues/504)).
  On the same machine, the `test_vulkan_async` test produced GPU page faults and ring resets.
  The cause is unconfirmed and the issue is open. Launch batching (`SPOC_VULKAN_BATCH`, default
  32) is on; `SPOC_VULKAN_BATCH=1` submits and waits at every launch and is the fallback if you
  suspect it.

## Device selection

- **WebGPU is not in the default backend list** ([#600](https://github.com/mathiasbourgoin/Sarek/issues/600)).
  The native WebGPU backend is an inert stub that never registers, so `Device.init ()` and
  `Runtime.init_device ()` never return a WebGPU device. The browser runtime of `sarek-web` does
  not use the device registry. `Runtime.init_device ()` still fails with "No GPU device
  available" when no backend exposes any device, CPU backends included.

## Disk cache

OpenCL, HIP and Vulkan keep compiled kernels under `$XDG_CACHE_HOME/spoc` (or `~/.cache/spoc`).
OpenCL and HIP entries are native code that the driver loads, so the directory is a trust
boundary. Sarek creates it with mode 0700 and validates entry keys. It uses the directory only if
it is a real directory (not a symlink) owned by the current user and not writable by group or
others, and its parent is owned by the current user or root and is not writable by group or others
(unless sticky). A symlinked parent is followed, and the directory it points to is checked. An
entry is read only if it is a regular file owned by the current user and not writable by group or
others, checked again on the opened file. A refused cache entry warns once, is compiled again, and
is rewritten on the next store. On shared machines, put `XDG_CACHE_HOME` under a path only you
control, including any symlinked parent folders, or set `SAREK_DISK_CACHE=0`. Eviction rechecks
entries before unlinking, but another process can still change a file between the recheck and
unlink; this race can cost at most one recompile. `SAREK_DISK_CACHE=0` reads and writes no cache
file. The cache is trimmed to a size budget when an entry is stored, not on a lookup, so a program
that only hits the cache removes nothing. The entry just stored is kept even if it alone is larger
than the budget. Delete the `spoc` directory to clear the cache. The key, its limits, the budget and
the variables are in [Environment variables](environment.html#compile-cache).
