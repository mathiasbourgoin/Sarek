---
name: roster-spec
type: spec
status: live
feature: Launch-time specialisation of matrix products inside Execute, with a mode switch, size classes, reporting and caching
brief: owner request 2026-10-11 (matrix pattern detection — PR 3 of 3: dynamic mode); owner policy relayed by the coordinator 2026-10-11
date: 2026-10-11
version: 1.0.0
---

# Spec — matrix-pattern-dynamic

Builds on specs/matrix-pattern-advice.md (recogniser) and
specs/matrix-pattern-rewrite.md (rewrite). Owner policy (2026-10-11, relayed):
safe optimisations on by default, risky ones opt-in — the exact int32 rewrite
applies by default inside `Execute`; float rewrites only under the explicit
`accept_automatic_float_rewrite` together with the accuracy opt-ins
(`accept_relaxed_accumulation` / `accept_operand_rounding`); a global switch
disables the rewrite entirely. Coordinator: plug in as a per-launch
specialisation hook on the launch window, not a parallel launch path.

## Where

`Execute.run_vectors` (and the new `Execute.run_vectors_outcome`, which also
returns the decision) asks `Matrix_specialise.choose` (library
`sarek.execute`) before launching. A `Specialised` answer launches the
rewritten kernel through the same path (`run_vectors_plain` → `run` → the
launch window, so the rewritten launch is deferred and fusable like any other)
with the region parameters appended; on the interpreter device it goes through
`run_interpreter_vectors` (the interpreter device's own `run` probes no
cooperative-matrix configuration). `Original` launches the kernel as given.
`Execute.run_vectors_plain` is the old behaviour, for tests and benchmarks
that need the original. `Sarek_matrix.run` keeps its PR 2 signature on top.

## Mode

The opt-ins below (`accept_automatic_float_rewrite`, `accept_relaxed_accumulation`,
`accept_operand_rounding`) are read from the budget of the kernel being decided
(`Sarek_policy.budget ~kernels:[kern_name]`, M2): a `Kernel`-scoped grant
rewrites that kernel only, and `Sarek_policy.restrict Matrix_rewrite` (or
`SAREK_OPT_DISABLE=matrix`) stops the rewrite.

The environment can only restrict (M3, specs/optimisation-policy.md 3.4):
`SAREK_OPT_DISABLE=matrix` is the former mode `Off` (no rewrite, also for
`Sarek_matrix.run`), `SAREK_OPT_DISABLE=automatic-float-rewrite` the former mode
`Exact` for `Execute.run_vectors` (the consent is revoked, so a float kernel is
declined with a reason that names the revocation; int32 is still rewritten, and
an explicit `Sarek_matrix.run` needs no consent). The mode type, `set_mode` and
`SAREK_MATRIX_REWRITE` no longer exist.

| restriction | int32 | float16 operands | float32 operands |
|---|---|---|---|
| none (default) | rewritten (bit-identical) | rewritten after `accept_automatic_float_rewrite` + `accept_relaxed_accumulation` | rewritten after `accept_automatic_float_rewrite` + `accept_operand_rounding` (+ relaxed); precision: the requested one, else float16 then bfloat16 if accepted (the bf16x3 split, not faster than the scalar kernel, only on request) |
| `automatic-float-rewrite` | rewritten | original (explicit: after the accuracy opt-ins) | original (explicit: after the accuracy opt-ins) |
| `matrix` | original | original | original |

Devices: by default HIP (gfx11, 32-wide waves) and Vulkan (RADV, 64-wide
subgroups) are rewritten, Vulkan the `int32` case only; CUDA/C (sm_72+, 32-wide
warps, `int32` only) on an explicit request only, like the interpreter, because
its evidence is compiler output and it has never been executed (H4: `Matrix_admission.rewrite_backends`, `lowering_refusal`). Metal
(32-wide SIMD-groups) is rewritten for the float16 operands only, on 8x8x8
fragments (H4b: `Matrix_admission.fragment_of`, specs/matrix-pattern-rewrite.md, "Fragment shape
and Metal"); its integer case is declined because MSL has no integer
`simdgroup_matrix`; the float opt-ins apply unchanged. The
templates take the subgroup width from the device's cooperative-matrix probe
(`subgroup_of`): a block is four waves of that width. The
interpreter is rewritten only on an explicit request (`Sarek_matrix.run`,
`run_vectors_outcome ~explicit:true`): by default it stays the independent
oracle that differential tests compare against, and the rewrite is slower
there (64³ int32: 82 → 680 ms sequential, measured by the PR 3 reviewer).
Every other device is declined before any analysis. A stream launch on the
interpreter is declined (its path has no streams). An exception in the
analysis yields `Original`: the analysis runs on the default launch path and
must never fail a launch that works without it. A launch-dimension-dependent
bound, initial value or epilogue is declined (it would change meaning under
the rewritten launch's dimensions). Only `Execute.run_vectors` specialises;
`Execute.run` and raw kernel launches run the kernel as given.

*(agent decision)* The request named `Faithful` (default) and `Optimise`;
the later owner policy makes the float opt-ins the switch for result-changing
rewrites and asks for a global off switch, so the modes are named for what they
allow. `Auto` changes no result unless the program called the opt-ins.

## Opt-ins and parsing (owner decision, 2026-10-11)

Accepting an accuracy deviation and letting `Execute` rewrite a program's OWN
float kernels are two decisions. `accept_relaxed_accumulation` and
`accept_operand_rounding` admit matrix-unit configurations for code that asks
for them (`Sarek_gemm.Coopmat`, the explicit `Sarek_matrix.run`); they do not
enable the automatic rewrite. The automatic float rewrite (`Execute.run_vectors`,
mode `Auto`) needs, in addition,
`Sarek_coopmat.accept_automatic_float_rewrite ~reason` (no env var, like the
accuracy opt-ins; one-way, first reason kept). Without it the outcome is
`Original` and its reason names the missing call. `Sarek_matrix.run` (explicit)
does not need it; int32 needs no opt-in. Granting one opt-in never enables more
than it names: the new opt-in alone does not admit f16 (the accuracy policy
still refuses).

`SAREK_OPT_DISABLE` is parsed by `Sarek_policy.Env.parse` (pure): a comma list,
any case, unknown items warn once and are ignored. No variable grants anything.

## Size classes

At each launch, from the region (`Sarek_matrix_mapping.region`):

- **Direct** (`Sarek_matrix_direct`): float16 operands (no rounding),
  A, B and C each row- or column-major (each fragment is loaded or stored in
  its operand's own layout), float32 output stored as is, accumulator starting from
  zero (from C it would update C in place through fragments; the interpreter
  evaluates a fragment operation once per invocation, so a later invocation
  would see an earlier store — measured: 4.9e6 γ_K on the interpreter, correct
  on gfx1100; such kernels are staged), region a whole number of 32×32 tiles, K a multiple of 16, no
  quotient predicate. One wave per 32×32 tile (2×2 fragments), 2 waves per
  block when the tile count is even, else 1; fragments loaded straight from
  global memory; batches on grid y.
- **Staged** (`Sarek_matrix_rewrite`): everything else the rewrite accepts.

The rewritten grid of either must fit `max_grid_dims`.

## Cache and report

Per IR (physical identity, ephemeron, as #424's launch memo): the static plan
and the rewritten kernels per (lowering, size class) — so a kernel's
rewritten IR is physically stable and hits the launch memo. A kernel whose IR
is rebuilt for every launch is analysed on every launch (as it misses the
launch memo too); rewritten kernels are built outside the lock. Restrictions, opt-ins and
device are checked per launch. A kernel that is not a matrix product costs one
memo lookup. `Cache_hooks.on_clear_all` clears it.
Every decision about a matrix product is an `Sarek_policy.Matrix_rewrite`
record (`Applied evidence` with the lowering and, for floats, the grants it was
admitted under, or `Refused why`) for `Sarek_policy.set_reporter`;
`SAREK_EXPLAIN=1` prints each distinct (kernel, device, outcome) once on
stderr. `Matrix_specialise.set_reporter` and `SAREK_MATRIX_REPORT` were
removed in M3.

The PPX advice (PR 1) now says what Execute does with the nest.

## Tests

`sarek/tests/e2e/test_matrix_dynamic.ml`, every device: the default
rewrites int32 on the interpreter, gfx11 and Vulkan (bit-identical to the plain
launch); float16
64×64×64 and 256×256×1024 take `Direct`, 40×24×20 and 100×37×129 take
`Staged`, all within γ_K; one rewritten IR for two launches; the reporter sees
the rewrite (explain record). `test_matrix_optin.exe` (one process per opt-in combination, HIP):
relaxed only leaves the automatic f16 launch original (reason names
`accept_automatic_float_rewrite`) while `Sarek_matrix.run` still rewrites; the
new opt-in only leaves both original; both rewrite.
`sarek/execute/test/test_matrix_specialise_policy.ml` (no device): the
`lowering_for`, and `choose` on a fake HIP device
(the `~explicit` wiring). `sarek-metal/test/test_metal_matrix_rewrite.ml` (no
device): `choose` on a Metal device record whose capabilities come from
`Metal_coopmat.support`: float16 admitted at 8x8x8 under the opt-ins, integer
declined with the reason, a failed probe and a 16-wide SIMD-group declined, the
aligned size class staying staged, and the generated MSL (digest).
`test_matrix_fragment.ml` runs the templates at fragment 8 and 16 on the
interpreter. PR 2's tests use `run_vectors_plain` for the original.

## Requirements

FR-001 `Matrix_specialise` (mode, choose, report, cache); FR-002
`Execute.run_vectors` / `run_vectors_outcome` / `run_vectors_plain`; FR-003
`Sarek_matrix_direct`; FR-004 advice text; FR-005 tests; FR-006 host
overhead and speed measured.

## Results (the RX 7900 XTX workstation, 2026-10-11)

RX 7900 XTX, ROCm 7.2.4, GPU shared. Logs: not published.

**Correctness.** `test_matrix_dynamic.exe` (98 checks on 9 devices): the
default `run_vectors` rewrites int32 on gfx1100 only, bit-identical to
`run_vectors_plain`; the interpreters on explicit request only; `Exact` the
same; `Off` never; every other device declines. Review regressions: a
`block_dim_x` reduction bound is declined; the direct variant with one wave
per block (32×96×32) and with three batches on grid y (64×64×48) is within
0.07–0.10 γ_K and writes nothing past C; f32 without `~precision` after
accepting f16 and bf16x3 rounding takes f16; a kernel that is not a matrix
product is not reported. `Exact` leaves float16 alone after the opt-in.
float16 64×64×64 and 256×256×1024 take `Direct` (0.011–0.051 γ_K), 40×24×20 and
100×37×129 `Staged`; accumulating into C takes `Staged` at any size. One
rewritten IR for repeated launches; the reporter sees the rewrite. PR 2's
`test_matrix_rewrite` (260) and `test_matrix_rewrite_float` (60) still pass
with the decision moved into `Execute`; full `dune runtest` and
`make test_negative` pass.

**Host overhead** (`bench_launch_window.exe`, decode-like chain of non-matrix
kernels, 3 runs each, median host µs per enqueued launch, gfx1100): main
4.6–5.2 (window off) / 4.8–6.2 (on); this branch 4.8–5.6 / 5.3–5.9 —
within the run-to-run spread.

**Speed** (`bench_matrix_rewrite.exe 3 10 10`, three sessions, range of session
medians, µs (TFLOP/s)):

| kernel | 256×1024×3072 | 256×3072×3072 | 1000³ |
|---|---|---|---|
| f16 naive (scalar) | 2004–2047 (0.79–0.80) | 5142–5264 (0.92–0.94) | 1516–1546 (1.29–1.32) |
| **f16 rewritten** (direct when aligned) | **83–89 (18.1–19.4)** | **115–122 (39.6–41.9)** | 354–358 (5.6–5.7, staged) |
| `Sarek_gemm.Coopmat` f16, hand-written | 95–99 (16.3–17.0) | 137–139 (34.8–35.2) | — |
| int32 naive → rewritten | 2223–2275 → 1040–1043 | 5293–5543 → 2682–2687 | 1666–1704 → 1117–1118 |
| f32 naive → rewritten f16 / bf16 / bf16x3 | 2199–2224 → 642 / 991 / 2622 | 5235–5408 → 663 / 1020 / 5337–5357 | 1605–1622 → 432 / 672–680 / 2697–2704 |

The direct variant matches or beats the hand-written SCoopmat GEMM. The
bf16x3 split is slower than in PR 2's measurements (NaN-preserving rounding
added in review) and, staged, no faster than the scalar kernel at these sizes:
it buys near-float32 accuracy, not speed.
