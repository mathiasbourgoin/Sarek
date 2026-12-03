---
layout: index
---

<div class="features-grid">
  <div class="feature-item">
    <h3>Sarek DSL</h3>
    <p>Write high-performance GPU kernels directly in OCaml syntax using a type-safe PPX. No need to learn CUDA C or OpenCL C for your logic.</p>
  </div>
  <div class="feature-item">
    <h3>Unified Runtime</h3>
    <p>Sarek's runtime layer (SPOC) manages memory transfers, device detection, and kernel execution across multiple hardware backends seamlessly.</p>
  </div>
  <div class="feature-item">
    <h3>Modern Architecture</h3>
    <p>Optimized for OCaml 5 with support for <strong>CUDA</strong>, <strong>HIP</strong>, <strong>OpenCL</strong>, <strong>Vulkan</strong>, <strong>Metal</strong>, and parallel CPU execution via Domains.</p>
  </div>
</div>

<hr style="margin: 50px 0; border: 0; border-top: 1px solid var(--border-color);">

## Recent Developments (2024-2026)

Sarek has been recently modernized to leverage the latest OCaml features and modern GPU APIs:

- **OCaml 5.4 Integration**: Full support for effects and domains, providing high-performance CPU parallel execution.
- **Cross-Platform GPU**: Newly added **Vulkan** and **Apple Metal** backends for modern desktop and mobile hardware.
- **Improved Reliability**: A new structured error handling system and comprehensive test coverage.
- **Modular Design**: Backend implementations are now dynamic plugins, allowing for lightweight and extensible builds.

## Quick Start

Sarek is a preview release of an API that is still moving: see [Supported API and stability](docs/supported_api.html). Install it with opam, plus the backend packages you need:

```bash
opam install sarek sarek-opencl sarek-tools   # DSL and CPU backends, OpenCL, sarek-device-info
```

No GPU SDK is needed to build: backends open their drivers when the program runs. To build from a clone instead, see [Getting Started](docs/getting_started.html#from-source).

Check out the [Getting Started](docs/getting_started.html) guide to write your first GPU kernel in minutes, browse the [Examples](examples/) to see common patterns, or try the [Playground](playground.html) to transpile kernels live in your browser.

New to GPU programming? The interactive [**Learn** course](learn/) teaches it from scratch — you edit a Sarek kernel and **run it on your own GPU** straight from the page (via WebGPU), with automatic checking. It builds up from vector addition through generating a Mandelbrot image and writing an image filter.

## How it works

Sarek allows you to express parallel logic as standard OCaml functions. These are compiled to native GPU code at runtime.

```ocaml
(* A simple vector addition kernel *)
let vector_add =
  [%kernel
    fun (a : float32 vector) (b : float32 vector) (c : float32 vector) (n : int32) ->
      let open Sarek_stdlib.Std in
      let i = global_thread_id in
      if i < n then c.(i) <- a.(i) + b.(i)]
```

<hr style="margin: 50px 0; border: 0; border-top: 1px solid var(--border-color);">

## Project Info

Sarek is the result of over a decade of academic research into high-level parallel programming abstractions. It is currently maintained by **Mathias Bourgoin**.

- [Launch Window & Fusion](docs/performance.html)
- [Memory & Transfers](docs/memory.html)
- [Matrix Units](docs/matrix.html)
- [Kernel Language Notes](docs/kernel_language.html)
- [Environment Variables](docs/environment.html)
- [Supported API & Stability](docs/supported_api.html)
- [Known Limitations](docs/known_limitations.html)
- [GPU Driver Setup](docs/gpu_setup.html)
- [Full Project History](docs/history.html)
- [Publications & Talks](docs/publications.html)
- [Frequently Asked Questions](docs/faq.html)