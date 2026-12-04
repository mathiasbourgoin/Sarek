# Packaging and Local Development Support

## Component Inventory

- Root `dune`: top-level Dune directory selection.
- Root opam files, generated from the `(package ...)` stanzas of `dune-project`: `spoc.opam`, `sarek.opam`, `sarek-cuda.opam`, `sarek-hip.opam`, `sarek-opencl.opam`, `sarek-vulkan.opam`, `sarek-metal.opam`, `sarek-tools.opam`.
- `Makefile`: local build/test/benchmark/release task wrapper.
- `Dockerfile`: interactive Jupyter/Binder image.
- `ci/Dockerfile`: CI image, also covered in [scripts-ci.md](scripts-ci.md).
- `README.md`: top-level architecture, install, verification, testing, and docs guidance.

## Per-File Purpose

- `dune`: includes package directories `spoc`, `sarek`, backend packages, `tools`, `test_verification`, and `benchmarks`.
- `spoc.opam`: SDK/plugin-interface package metadata and deps.
- `sarek.opam`: full DSL/runtime package metadata and deps; `available: os != "win32"` comes from `sarek.opam.template`.
- `sarek-cuda.opam`, `sarek-hip.opam`, `sarek-opencl.opam`, `sarek-vulkan.opam`, `sarek-metal.opam`: optional backend package metadata and deps; `sarek-hip.opam` and `sarek-metal.opam` take an `available:` line from `sarek-hip.opam.template` (Linux) and `sarek-metal.opam.template` (macOS).
- `sarek-web.opam`: the browser WebGPU runtime library `sarek-web.webgpu_runtime` (`sarek/core_js/webgpu/`); the only package that depends on `js_of_ocaml` and `js_of_ocaml-ppx` (#596).
- `sarek-tools.opam`: the `sarek-device-info` tool; depends on `sarek` and lists the five backend packages as depopts, so it is built after (and rebuilt with) whichever backends are installed.
- `Makefile`: wraps Dune builds, test tiers, coverage, release, benchmarks, preview, and generated-code commands.
- `Dockerfile`: builds an OCaml 5.4 JupyterLab image, installs opam dependencies, installs Sarek, configures OCaml Jupyter kernel, and starts JupyterLab.
- `README.md`: user-facing feature, build, benchmark, docs, troubleshooting, and project-history overview.

## Features and APIs

- Packages require OCaml 5.4.0+ and Dune 3.15+ in opam metadata (`depends` blocks: `spoc.opam:15-22`, `sarek.opam:17-32`, `sarek-cuda.opam:11-20`, `sarek-hip.opam:12-21`, `sarek-opencl.opam:12-20`, `sarek-vulkan.opam:12-21`, `sarek-metal.opam:12-20`, `sarek-tools.opam:14-19`).
- Backend packages depend on `sarek` and declare no depopts: each loads its vendor library with `dlopen` at run time, so nothing is linked at build time (#596).
- Docker image installs JupyterLab/Thebe, opam deps, builds and installs the project, then starts Jupyter (`Dockerfile:5-31`, `Dockerfile:74-76`).
- Make benchmark targets build/run standalone benchmark tooling and update `gh-pages/benchmarks/data/latest.json` (`Makefile:389-437`).

## Invariants

- Root opam files are generated from Dune project metadata and should not be hand-edited except through the generator.
- Top-level Dune directories must exist or be intentionally tolerated by Dune.
- `Makefile` targets should not unexpectedly append to generated opam metadata.
- Docker image defaults should be safe for the deployment mode they target.
- README commands should match actual Make targets and public executables.

## Potential Invariant Violations or Bugs

- **fixed 2026-07-02 (merged)** — `Makefile` target `opam` previously appended `echo 'available: [ os = "linux" ]' >> sarek.opam` and the same line to a nonexistent `sarek_ppx.opam` on every run (non-idempotent, and no longer accurate now that Metal targets macOS). Commit `e567635a` ("stop opam target from corrupting sarek.opam") reduced the target to `dune build @install` (confirmed: `opam:\n\tdune build @install`, no trailing `echo`/`>>` lines) and added `scripts/check-opam-clean.sh` (60 lines) as a regression guard asserting idempotence, absence of an `available:` line, and no `sarek_ppx.opam` references. This guard is wired into the test chain (commit `2b384bad`, "wire check-opam-clean into test chain").
- **fixed 2026-07-02 (merged)** — `make check` previously depended on undefined targets (`check: all install install_sarek samples test`, referencing a nonexistent `install_sarek`/`samples`/`Samples/` tree) and always failed with "No rule to make target." Commit `5df0890b` ("repair check target and remove phantom Samples targets") narrowed it to `check: all test` (confirmed at `Makefile:379`), and deleted the `test_samples_cuda` target, which referenced the same removed `Samples/` tree and could never succeed even with a CUDA toolchain present.
- Root `dune` lists `test_verification` (`dune:9`, corrected 2026-07-02 from the prior `:8-10` citation — the file is only 11 lines: `dirs` plus one directory name per line); this directory was not present in the initial support-scope directory listing. Marked uncertain because Dune may tolerate absent dirs differently by version/config, but it is suspicious. **Missing from prior inventory:** the same `dirs` stanza also lists `formal` as its last entry (`dune:11`), which was previously undocumented in this KB.
- `Dockerfile` starts Jupyter with empty token and password (`Dockerfile:76`). Safe for ephemeral local/Binder contexts only.
- `Dockerfile` uses unpinned `pip3 install jupyterlab thebe` (`Dockerfile:9`) and unpinned opam installs (`Dockerfile:22-26`), so interactive image rebuilds are not reproducible.
- **FIXED (verified 2026-07-02):** `sarek-metal.opam`'s Dune version constraint previously read as a redundant/odd `{>= "3.15" & >= "2.9"}`. It is now a clean single constraint, `"dune" {>= "3.15"}` (`sarek-metal.opam:14`), consistent with the other backend opam files.
- README says `make benchmarks-fast` verifies installation (`README.md:155-168`), but no `benchmarks-fast` target appeared in the reviewed `Makefile`.

## Performance and Maintainability Risks

- Large Makefile mixes modern Sarek tests, legacy sample targets, backend-specific tiers, benchmarks, docs preview, and release commands; target drift is likely.
- Docker image copies the whole repository before build (`Dockerfile:29`), reducing layer-cache efficiency for source changes.
- Unpinned external package installs in Docker and CI make rebuilds time-dependent.
- Generated opam files are edited by Make rather than by Dune project configuration, undermining reproducibility.

## Related Tests and Checks

- `make test`, `make test-all`, `make e2e-fast`, `make bench-deduplicate`, and CI build paths cover parts of packaging behavior.
- `ghcr-image.yml` builds and pushes the interactive Docker image (`:latest`) on a push to `main` that changes the Dockerfile or a root `.opam` file (a push to another branch never publishes it), or on a manual `workflow_dispatch`, which publishes from whichever branch is selected (`.github/workflows/ghcr-image.yml:3-42`).
- README verification path includes `dune exec -- sarek-device-info`, `dune runtest`, and benchmark commands (`README.md:155-172`).

## Missing Tests

- Check that every README command and Make target exists.
- ~~Check that `make opam` is idempotent or remove it.~~ **DONE 2026-07-02** — `scripts/check-opam-clean.sh` now asserts this and is wired into the test chain.
- Docker build smoke test with pinned dependencies or lockfiles.
- Opam lint across all generated opam files.
- Packaging test for optional backend absent/present combinations.

## Concrete Improvement Candidates

- ~~Move opam availability constraints into Dune project metadata and remove mutating `Makefile:21-24`.~~ **DONE 2026-07-02** — the mutating lines are removed; `opam:` is now just `dune build @install`.
- Add `make help` output generated from actual targets and test README command snippets. Still open.
- Make Jupyter token/password configurable and default to secure credentials outside Binder. Still open.
- Pin Docker Python/opam dependencies or record a lockfile/switch export for the interactive image. Still open.
- Normalize opam Dune constraints and add an opam lint target in CI. Still open (the `sarek-metal.opam` Dune-constraint fix noted elsewhere in this file was a narrower, already-resolved 2026-06-02 item).
- ~~Define `install_sarek` and `samples` (or remove them from `check`'s prerequisite list at `Makefile:370`) so `make check` does not fail immediately on missing targets.~~ **DONE 2026-07-02** — `check` is now `all test`; `install_sarek`/`samples`/`test_samples_cuda` are gone.
