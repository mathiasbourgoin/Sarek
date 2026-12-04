---
layout: page
title: Supported API and Stability
---

# Supported API and Stability

This release is a preview of an API that is still moving. This page lists the modules a
program can rely on, says that everything else may change without notice, and explains how
versions work and how the opam packages relate. It is for people writing programs against
Sarek and for contributors deciding whether a change needs a migration note.

## Which modules are the supported API?

The list below was taken from what the guides, the examples and the README call. Every
`ocaml` block of those pages is compiled by the `doc_snippets` check, so the modules listed
here are the ones the documentation keeps compiling.

**Supported** (a breaking change to these is announced in `CHANGES.md`):

| What | Where it comes from | What the guides use |
|---|---|---|
| The kernel language: `[%kernel ...]`, `let%shared`, `[@@sarek.type]` records and the kernel-language rules in [Kernel language notes](kernel_language.html) | `sarek.ppx` | all examples |
| `Sarek_stdlib` (`Sarek_stdlib.Std` and the typed modules it exposes: the kernel intrinsics such as `global_thread_id`, `block_barrier`) | `sarek.stdlib` | all examples |
| `Spoc_core.Device` | `sarek.core` | `init`, `all`, `best`, `by_framework`, `filter_cuda` |
| `Spoc_core.Vector` | `sarek.core` | `create`, `get`, `set`, element kinds such as `Vector.float32` |
| `Spoc_core.Transfer` | `sarek.core` | `flush`, `to_device`, host and device copies, streams |
| `Sarek.Execute` launch entry points | `sarek` | `dims1d`, `dims2d`, `dims3d`, `grid_for`, `run_vectors`, `run_vectors_outcome` |
| Backend registration: `Sarek_native.Native_plugin.init ()`, `Sarek_cuda.Cuda_plugin.init ()` and the equivalents listed in [Getting Started](getting_started.html#using-sarek-in-a-dune-project) | each backend package | all programs |
| The opam package names, the library names in the table of Getting Started, `sarek-device-info`, and the variables documented in [Environment variables](environment.html) | | |

One caveat: the quick start reads the kernel's IR from the pair `[%kernel ...]` returns
(`kirc.Sarek.Kirc_types.body_ir`) before calling `Execute.run_vectors`. That field is the only
part of `Sarek.Kirc_types` that guides use; treat it as supported for that use and no more. A
launch function that takes the kernel directly is a likely future change.

**Documented but still moving.** These have a page of their own and are meant to be used, but
their interfaces are younger and are the most likely to change in the next releases:
`Sarek.Execute.Window` (launch window and fusion), `Sarek_policy`, `Sarek_gemm` and
`Sarek_matrix`, `Spoc_core.Advanced`, `Spoc_core.Soa_vector` with `Sarek.Soa_launch`, and the
raw layer `Spoc_core.Kernel`, `Spoc_core.Runtime` and `Spoc_core.Memory`.

**Everything else is internal and may change at any release.** That includes the code
generators (`Sarek_ir_*`), the IR types (`spoc.ir`), the PPX internals (`sarek.frontend`,
`sarek.native_gen`, `sarek.ppx.lib`), the backend implementations behind each `init ()`, and
every module that is installed but not named above. Many of these modules have no `.mli`
file, so the compiler does not hide them; being installed does not make a module supported.
Adding interfaces for the supported modules is tracked in
[issue #597](https://github.com/mathiasbourgoin/Sarek/issues/597) and may continue after the
release.

## How are versions numbered?

A release is numbered by its date, `YYYYMMDD` (for example, a release made on 15 December 2026
is `20261215`). The number is above `20210823`, the last version of the packages published
under these names in 2021, so opam resolves to the new releases. The scheme makes no
compatibility promise: it tells you when a release was made, not what changed. Breaking changes
to the supported modules above are listed in [CHANGES.md](https://github.com/mathiasbourgoin/Sarek/blob/main/CHANGES.md),
which is grouped by month; the entry of the change names the supported module it breaks and what
a caller must do. Pin a version in your `opam` file if you need
reproducibility.

## Why does `spoc` install `Sarek_*` modules, and how do the packages relate?

The project began as SPOC, a runtime library, and became Sarek, a kernel language with
that runtime underneath. The package and module names kept both histories:

- `spoc` is the lowest layer: the backend plugin interface (`spoc.framework`), the kernel IR
  and its analyses (`spoc.ir`), the intrinsic registry and the backend error type. The IR
  modules are named `Sarek_*` (for example `Sarek_ir_types`, `Sarek_policy`) because they
  describe Sarek kernels, and `spoc.ir` is built with `(wrapped false)`, so they are
  installed as top-level modules.
- `sarek` depends on `spoc` at the same version. It adds the PPX, the runtime (the
  `Spoc_core` modules: device, vector, transfer), the launch API (`Sarek.Execute`), the kernel
  standard library, the code generators and the Native and Interpreter CPU backends. The
  `Spoc_` prefix of the runtime is historical; the runtime ships in `sarek` (library
  `sarek.core`), not in `spoc`.
- `sarek-cuda`, `sarek-hip`, `sarek-opencl`, `sarek-vulkan` and `sarek-metal` each add one GPU
  backend and depend on `sarek` at the same version.
- `sarek-tools` installs `sarek-device-info`, which lists the devices of whichever backend
  packages are installed next to it.
- `sarek-web` is optional and holds the browser WebGPU runtime, `sarek-web.webgpu_runtime`;
  it is the only package that depends on js_of_ocaml. The WGSL transpiler, `sarek.transpile`, is
  in `sarek`.

A program normally installs `sarek` plus the backend packages it wants; `spoc` comes with
`sarek`.

```
spoc  <-  sarek  <-  sarek-cuda | sarek-hip | sarek-opencl | sarek-vulkan | sarek-metal
```

Figure 1. Package dependencies: an arrow points from a package to the packages that depend on
it. Installing a backend pulls in `sarek` and `spoc`; programs do not install `spoc` on its
own. `sarek-tools` and `sarek-web` are optional packages.
