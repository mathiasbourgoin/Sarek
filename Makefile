# SPOC/Sarek Makefile
#
# Key targets:
#   make test              - Run unit tests
#   make test-e2e          - Run e2e verification tests (small datasets, CPU vs GPU comparison)
#   make e2e               - Run e2e performance benchmarks (large datasets, all devices)
#   make e2e-fast          - Run fast e2e tests (CI-friendly, small datasets)
#   make e2e-hip           - Run the sarek-hip suite (needs a HIP device; not run in CI)
#   make e2e-hip-bench     - Run the HIP bandwidth report (information only)
#   make e2e-gpu           - Run the Vulkan tests that have no CPU fallback (needs a Vulkan GPU)
#   make test-vulkan-gpu   - Run the Vulkan backend suite, failing on GPU faults in the kernel log
#   make e2e-metal         - Run the Metal device-buffers suite (needs a Mac; not run in CI)
#   make e2e-metal-bench   - Run the Metal bandwidth report (information only)
#   make benchmarks        - Run standalone benchmark suite (benchmarks/ directory, JSON output)
#   make bench-all         - Same as 'benchmarks'
#   make bench-update      - Run benchmarks and update result files
#   make bench-deduplicate - Check for duplicate benchmark results
#   make bench-preview     - Preview benchmarks locally (setup: cd gh-pages && bundle install --path vendor/bundle)
#

all:
	dune build

clean:
	dune clean

opam:
	dune build @install

# Refuse an explicit `dune` dependency in dune-project, and a committed .opam
# carrying more than one dune bound (backlog-213). Textual: no build, no second
# toolchain. This is the CROSS-VERSION rule.
check-dune-opam-portability:
	./scripts/check-dune-opam-portability.sh

# Guard against a "make opam" regression (see scripts/check-opam-clean.sh).
# Its verdict is about ONE dune -- whichever is on PATH -- and it now says which
# one.
#
# The prerequisite is primarily for ORDERING: check-opam-clean runs `make opam`,
# which rewrites the .opam files check-dune-opam-portability reads. As
# independent siblings of test-all they could run concurrently under `make -j`,
# and the static gate would then be reading files mid-write -- a result that
# looks like a finding and is not. Being a normal prerequisite rather than an
# order-only one, it also means a failing portability gate stops this target;
# that is wanted, and `|` would not change it anyway, since order-only
# prerequisites propagate failure too.
check-opam-clean: check-dune-opam-portability
	./scripts/check-opam-clean.sh

# All three are commands, not files. Without this, a stray directory or file of
# the same name makes `make` report the target up to date and the recipe never
# runs -- a green that means nothing happened. `opam` is included because
# check-opam-clean's whole method is running it twice: a file named `opam` would
# make both invocations no-ops, the two snapshots would compare equal, and the
# gate would print PASS having generated nothing.
.PHONY: opam check-opam-clean check-dune-opam-portability

install: opam
	dune install

uninstall:
	dune uninstall

# Core PPX/unit/comparison/e2e builds (GPU execution not required)
test:
	dune build @sarek/tests/runtest

# Build and run selected GPU e2e tests (requires a working OpenCL/CUDA device)
test_e2e_gpu:
	dune build \
		sarek/tests/e2e/test_nbody_ppx.exe \
		sarek/tests/e2e/test_ray_ppx.exe
	dune exec sarek/tests/e2e/test_nbody_ppx.exe -- -d 0
	dune exec sarek/tests/e2e/test_ray_ppx.exe -- -d 0

# Regression check for issue #427 (kernel results lost across host idle gaps on
# the Ryzen 7950X iGPU, HIP; fixed by uncached device allocation on integrated
# GPUs). One run of 300 launches per HIP device, single process, with 20 ms host
# pauses and the launch window off, the configuration of the before/after
# evidence (50 of 50 runs bad before the fix, 0 of 50 after). Any bad
# slice fails. Hand-run only, not in runtest or CI. Do not loop it, raise the run
# count or run it alongside other GPU work on the iGPU: heavy iGPU load
# hard-reset the RX 7900 XTX workstation on 2026-10-11. SAREK_HIP_IGPU_UNCACHED=0 switches the fix
# off to see the bug; one run at most, never in a loop.
stress-427:
	dune build sarek-hip/test/stress_hip_staged_launches.exe
	SPOC_STRESS_RUNS=1 SPOC_STRESS_GC_PRESSURE=sleep SAREK_OPT_DISABLE=window \
	  ./_build/default/sarek-hip/test/stress_hip_staged_launches.exe

.PHONY: stress-427

# Force rebuild/re-run of PPX tests even if previously built
test-force:
	dune clean || true
	dune build --force @sarek/tests/runtest

test_ppx:
	# Build unit/comparison tests and all Sarek PPX e2e binaries (execution may require GPU)
	SKIP_OCAMLFORMAT=1 dune build @sarek/tests/runtest

# Run interpreter tests (no GPU required)
test_interpreter:
	# @echo "=== Interpreter unit tests ==="
	# dune build sarek/tests/unit/test_interp.exe
	# @echo "Running interpreter unit tests..."
	# dune exec sarek/tests/unit/test_interp.exe
	@echo "=== Interpreter e2e tests ==="
	dune build sarek/tests/e2e/test_vector_add.exe
	@echo "Running vector_add on interpreter..."
	dune exec sarek/tests/e2e/test_vector_add.exe -- --interpreter -s 64 -b 16
	@echo "=== Interpreter tests passed ==="

# Negative tests - verify that expected compile errors are raised
# Uses --profile=negative to enable the negative test libraries
#
# Each check builds into its own mktemp -d file (not a fixed /tmp/negN.out
# path) so concurrent invocations (e.g. two CI jobs, or a local run racing a
# CI run) never clobber each other's output.
test_negative:
	@echo "=== Negative tests (expected compile errors) ==="
	@echo "Testing type mismatch detection..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_convention_kernel_fail2.cma > "$$out" 2>&1; if grep -q "Cannot unify types" "$$out"; then echo "  PASS: type mismatch"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing barrier in diverged control flow..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_barrier_diverged.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: barrier diverged"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing qualified Gpu.block_barrier in diverged control flow..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_barrier_qualified_gpu.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: qualified barrier diverged"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing barrier in diverged control flow under let open Std..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_barrier_open_std.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: barrier diverged under open Std"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing superstep in diverged control flow..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_superstep_diverged.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: superstep diverged"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing [@divergent] superstep in diverged control flow..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_superstep_divergent_diverged.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: [@divergent] superstep diverged"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing unbound function detection..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_unbound_function.cma > "$$out" 2>&1; if grep -q "Unbound" "$$out"; then echo "  PASS: unbound function"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing reserved keyword detection..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_reserved_keyword.cma > "$$out" 2>&1; if grep -q "reserved C/CUDA/OpenCL keyword" "$$out"; then echo "  PASS: reserved keyword"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing inline node exhaustion..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_inline_node_exhaustion.cma > "$$out" 2>&1; if grep -q "Inlining produced .* nodes (limit: 10000)" "$$out"; then echo "  PASS: inline node exhaustion"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing convention kernel field-not-found detection..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_convention_kernel_fail.cma > "$$out" 2>&1; if grep -q "Unbound record field.*Geometry_lib\.z" "$$out"; then echo "  PASS: convention kernel field not found"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing warp collective in diverged control flow (convergence check)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_warp_diverged.cma > "$$out" 2>&1; if grep -q "Warp collective 'warp_shuffle' called in diverged control flow" "$$out"; then echo "  PASS: warp diverged"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing warp collective in a loop with a thread-varying bound..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_warp_diverged_while.cma > "$$out" 2>&1; if grep -q "Warp collective 'warp_shuffle_xor' called in diverged control flow" "$$out"; then echo "  PASS: warp diverged while"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing warp collective in a helper called from diverged flow..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_warp_diverged_helper.cma > "$$out" 2>&1; if grep -q "Warp collective 'warp_shuffle_xor' called in diverged control flow" "$$out"; then echo "  PASS: warp diverged helper"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing warp collective under a thread-varying helper parameter..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_warp_diverged_param.cma > "$$out" 2>&1; if grep -q "Warp collective 'warp_shuffle_xor' called in diverged control flow" "$$out"; then echo "  PASS: warp diverged param"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing warp collective under a thread-dependent helper result..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_warp_diverged_result.cma > "$$out" 2>&1; if grep -q "Warp collective 'warp_shuffle_xor' called in diverged control flow" "$$out"; then echo "  PASS: warp diverged result"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing warp collective under a mutable assigned in diverged flow..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_warp_diverged_mut.cma > "$$out" 2>&1; if grep -q "Warp collective 'warp_shuffle_xor' called in diverged control flow" "$$out"; then echo "  PASS: warp diverged mut"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing warp collective under the value of a thread-varying if..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_warp_diverged_if_value.cma > "$$out" 2>&1; if grep -q "Warp collective 'warp_shuffle_xor' called in diverged control flow" "$$out"; then echo "  PASS: warp diverged if_value"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing warp collective under the right operand of &&..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_warp_diverged_shortcircuit.cma > "$$out" 2>&1; if grep -q "Warp collective 'warp_shuffle_xor' called in diverged control flow" "$$out"; then echo "  PASS: warp diverged shortcircuit"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing warp collective under a helper alias..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_warp_diverged_alias.cma > "$$out" 2>&1; if grep -q "Warp collective 'warp_shuffle_xor' called in diverged control flow" "$$out"; then echo "  PASS: warp diverged alias"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing a shuffling helper called through an alias..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_warp_diverged_alias_call.cma > "$$out" 2>&1; if grep -q "Warp collective 'warp_shuffle_xor' called in diverged control flow" "$$out"; then echo "  PASS: a shuffling helper called through an alias"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing a shuffle in a varying while condition..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_warp_diverged_while_cond.cma > "$$out" 2>&1; if grep -q "Warp collective 'warp_shuffle_xor' called in diverged control flow" "$$out"; then echo "  PASS: a shuffle in a varying while condition"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing barrier in a helper called from diverged flow (rule H-2)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_barrier_helper_diverged.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: barrier helper diverged"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing barrier steered by a varying helper parameter..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_barrier_diverged_param.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: barrier diverged by helper parameter"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing barrier hidden by a redefined module helper..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_barrier_diverged_dup_helper.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: barrier hidden by a redefined module helper"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing a let does not leak out of its sequence element (#640)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_barrier_diverged_shadow_leak.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: a let does not leak out of its sequence element (#640)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing an outer mutable written through a helper under a shadowing mutable (#640)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_barrier_diverged_shadowed_mut.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: an outer mutable written through a helper under a shadowing mutable (#640)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing a recursive helper that shares an earlier helper's name (#640)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_barrier_diverged_recursive_dup.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: a recursive helper that shares an earlier helper's name (#640)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing a thread-dependent selection of a barrier helper (#640)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_barrier_diverged_fun_select.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: a thread-dependent selection of a barrier helper (#640)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing a thread-dependent selection of a barrier helper through a let (#640)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_barrier_diverged_fun_select_let.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: a thread-dependent selection of a barrier helper through a let (#640)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing a mutable written by a thread-dependently selected helper (#640)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_barrier_diverged_select_write.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: a mutable written by a thread-dependently selected helper (#640)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing a helper reading a captured thread-dependent let (#640)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_barrier_diverged_captured.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: a helper reading a captured thread-dependent let (#640)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing a mutable written by a helper under its thread-dependent argument (#640)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_barrier_diverged_varying_arg_write.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: a mutable written by a helper under its thread-dependent argument (#640)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing matching on a function value refused (#640)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_fun_match.cma > "$$out" 2>&1; if grep -q "The matched value is a function" "$$out"; then echo "  PASS: matching on a function value refused (#640)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing a helper passed as an argument refused (#640)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_fun_arg.cma > "$$out" 2>&1; if grep -q "This argument is a function" "$$out"; then echo "  PASS: a helper passed as an argument refused (#640)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing a local helper returning a helper refused (#640)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_fun_result.cma > "$$out" 2>&1; if grep -q "The result of this helper is a function" "$$out"; then echo "  PASS: a local helper returning a helper refused (#640)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing a bound helper result refused (#640)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_fun_result_let.cma > "$$out" 2>&1; if grep -q "The result of this helper is a function" "$$out"; then echo "  PASS: a bound helper result refused (#640)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing a module helper returning a helper refused (#640)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_fun_result_module.cma > "$$out" 2>&1; if grep -q "The result of this helper is a function" "$$out"; then echo "  PASS: a module helper returning a helper refused (#640)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing barrier steered by a varying helper result..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_barrier_diverged_result.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: barrier diverged by helper result"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing barrier steered by a varying mutable..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_barrier_diverged_mut.cma > "$$out" 2>&1; if grep -q "Barrier called in diverged control flow" "$$out"; then echo "  PASS: barrier diverged by mutable"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing warp shuffle with a missing lane operand..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_warp_arity.cma > "$$out" 2>&1; if grep -q "Wrong number of arguments: expected 2, got 1" "$$out"; then echo "  PASS: warp arity"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing warp shuffle with a float32 lane operand..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_warp_lane_type.cma > "$$out" 2>&1; if grep -q "Cannot unify types" "$$out"; then echo "  PASS: warp lane type"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing warp shuffle of a bool value..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_warp_value_type.cma > "$$out" 2>&1; if grep -q "shuffles int32, float32 or float64 values" "$$out"; then echo "  PASS: warp value type"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing return_unit is refused (no early return)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_return_unit_refused.cma > "$$out" 2>&1; if grep -q "'return_unit' (early return) is not supported" "$$out"; then echo "  PASS: return_unit refused"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing module-qualified Gpu.warp_ballot is refused..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_warp_qualified_refused.cma > "$$out" 2>&1; if grep -q "'warp_ballot' is not lowered by any backend yet" "$$out"; then echo "  PASS: qualified warp intrinsic refused"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing warp intrinsic under let open Std is refused..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_warp_open_std_refused.cma > "$$out" 2>&1; if grep -q "'warp_ballot' is not lowered by any backend yet" "$$out"; then echo "  PASS: warp intrinsic under open Std refused"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing launch bounds: non-integer is refused..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_max_threads_malformed.cma > "$$out" 2>&1; if grep -q "sarek.max_threads expects an integer between 1 and 1024" "$$out"; then echo "  PASS: launch bounds non-integer"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing launch bounds: bound above 1024 is refused..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_max_threads_too_large.cma > "$$out" 2>&1; if grep -q "sarek.max_threads expects an integer between 1 and 1024" "$$out"; then echo "  PASS: launch bounds bound above 1024"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing launch bounds: misplaced is refused..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_max_threads_misplaced.cma > "$$out" 2>&1; if grep -q "sarek.max_threads must wrap the whole kernel body" "$$out"; then echo "  PASS: launch bounds misplaced"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing launch bounds: declared twice is refused..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_max_threads_twice.cma > "$$out" 2>&1; if grep -q "sarek.max_threads declared twice on one kernel" "$$out"; then echo "  PASS: launch bounds declared twice"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing launch bounds: near-miss spelling is refused..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_max_threads_nearmiss.cma > "$$out" 2>&1; if grep -q "sarek.max_threads expects exactly one integer argument" "$$out"; then echo "  PASS: launch bounds near miss"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing create_array Global rejection..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_create_array_global.cma > "$$out" 2>&1; if grep -q "create_array with the Global memory space" "$$out"; then echo "  PASS: create_array Global"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing create_array runtime size rejection..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_create_array_runtime_size.cma > "$$out" 2>&1; if grep -q "create_array size must be a positive compile-time constant" "$$out"; then echo "  PASS: create_array runtime size"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing create_array shared runtime size rejection..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_create_array_shared_runtime_size.cma > "$$out" 2>&1; if grep -q "create_array size must be a positive compile-time constant" "$$out"; then echo "  PASS: create_array shared runtime size"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing let%shared runtime size rejection..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_let_shared_runtime_size.cma > "$$out" 2>&1; if grep -q "let%shared size must be a positive compile-time constant" "$$out"; then echo "  PASS: let%shared runtime size"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing let%shared without a size rejection..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_let_shared_no_size.cma > "$$out" 2>&1; if grep -q "let%shared without a size" "$$out"; then echo "  PASS: let%shared no size"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing tuple-typed kernel parameter rejection..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_tuple_param.cma > "$$out" 2>&1; if grep -q "Tuple-typed kernel parameters are not supported" "$$out"; then echo "  PASS: tuple param rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing function-typed kernel parameter rejection..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_fun_param.cma > "$$out" 2>&1; if grep -q "Function-typed kernel parameters are not supported" "$$out"; then echo "  PASS: function param rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing non-primitive local tuple rejection..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_tuple_local_nonprim.cma > "$$out" 2>&1; if grep -q "Tuple values support only scalar components" "$$out"; then echo "  PASS: non-primitive local tuple rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing non-primitive tuple destructure rejection (non-variable scrutinee)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_tuple_destructure_nonprim.cma > "$$out" 2>&1; if grep -q "Tuple values support only scalar components" "$$out"; then echo "  PASS: non-primitive tuple destructure rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing non-primitive tuple in expression position (backlog-194 lowering arm)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_tuple_expr_nonprim.cma > "$$out" 2>&1; if grep -q "Tuple values support only scalar components" "$$out"; then echo "  PASS: non-primitive tuple expression rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing non-primitive tuple equality (backlog-194)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_tuple_eq_nonprim.cma > "$$out" 2>&1; if grep -q "'=' cannot compare two values of type" "$$out" && ! grep -q "Refused at lowering" "$$out"; then echo "  PASS: non-primitive tuple equality rejected (by the typer gate)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing primitive tuple equality (backlog-194)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_tuple_eq_prim.cma > "$$out" 2>&1; if grep -q "'=' cannot compare two values of type" "$$out" && ! grep -q "Refused at lowering" "$$out"; then echo "  PASS: primitive tuple equality rejected (by the typer gate)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing record equality (backlog-194)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_record_eq.cma > "$$out" 2>&1; if grep -q "'=' cannot compare two values of type" "$$out" && ! grep -q "Refused at lowering" "$$out"; then echo "  PASS: record equality rejected (by the typer gate)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing aggregate equality through a polymorphic helper (backlog-194 backstop)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_poly_aggregate_eq.cma > "$$out" 2>&1; if grep -q "'=' cannot compare two values of type" "$$out" && grep -q "Refused at lowering" "$$out"; then echo "  PASS: aggregate equality via polymorphic helper rejected (by the lowering backstop)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing variant inequality (backlog-194: third member of the set, and the only <> case)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_variant_neq.cma > "$$out" 2>&1; if grep -q "'<>' cannot compare two values of type" "$$out" && ! grep -q "Refused at lowering" "$$out"; then echo "  PASS: variant inequality rejected (by the typer gate)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing function-value equality (backlog-194: found by the cross-runtime pass)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_fun_eq.cma > "$$out" 2>&1; if grep -q "'=' cannot compare two function values" "$$out" && ! grep -q "Refused at lowering" "$$out"; then echo "  PASS: function-value equality rejected (by the typer gate)"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing escaping function-value rejection (L12 defunctionalization)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_fun_escape.cma > "$$out" 2>&1; if grep -q "Function value escapes" "$$out"; then echo "  PASS: escaping function value rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing matrix-product advice (sarek_matrix alert as an error, located at the loop)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_matrix_advice.cma > "$$out" 2>&1; if grep -q "Error (alert sarek_matrix)" "$$out" && grep -q "contains a matrix product (GEMM)" "$$out" && grep -q "line 22, characters 8-14" "$$out" && grep -q "f16\*f16+f32->f32" "$$out"; then echo "  PASS: matrix-product advice"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing f16 arithmetic rejection (storage-only type)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_f16_arith.cma > "$$out" 2>&1; if grep -q "float16 is a storage-only type and has no arithmetic" "$$out"; then echo "  PASS: f16 arithmetic rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing f16 equality rejection (Eq/Ne skipped every check pre-fix)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_f16_equality.cma > "$$out" 2>&1; if grep -q "float16 is a storage-only type and has no arithmetic" "$$out"; then echo "  PASS: f16 equality rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing f16 ordered-comparison rejection..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_f16_compare.cma > "$$out" 2>&1; if grep -q "float16 is a storage-only type and has no arithmetic" "$$out"; then echo "  PASS: f16 comparison rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing scalar f16 kernel-parameter rejection..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_f16_scalar_param.cma > "$$out" 2>&1; if grep -q "cannot be a scalar kernel parameter" "$$out"; then echo "  PASS: scalar f16 param rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing f16 through a polymorphic helper (generalization route)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_f16_poly_helper.cma > "$$out" 2>&1; if grep -q "a polymorphic helper instantiated at float16" "$$out"; then echo "  PASS: f16 via polymorphic helper rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing \`when\` guard rejection on a match case (backlog-191)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_when_guard.cma > "$$out" 2>&1; if grep -q 'guards on match cases are not supported in kernels' "$$out"; then echo "  PASS: when guard rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing located parse error from a [@sarek.module] helper, kernel in the same file (issue #391)..."
	@out=$$(mktemp); pat='Error: Sarek parse error: matching on a literal is not supported in a kernel'; loc='File "sarek/tests/negative/test_module_parse_error_same_file.ml", line 19, characters 59-61:'; dune build --profile=negative sarek/tests/negative/neg_test_module_parse_error_same_file.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out" && grep -qF "$$loc" "$$out" && ! grep -qF 'Unbound variable' "$$out"; then echo "  PASS: module-helper parse error located (same file)"; else echo "  FAIL: expected [$$loc] and [$$pat] and no unbound variable; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing located parse error from a [@sarek.module] helper in a file with no kernel (issue #391)..."
	@out=$$(mktemp); pat='Error: Sarek parse error: matching on a literal is not supported in a kernel'; loc='File "sarek/tests/negative/test_module_parse_error_no_kernel.ml", line 18, characters 59-61:'; dune build --profile=negative sarek/tests/negative/neg_test_module_parse_error_no_kernel.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out" && grep -qF "$$loc" "$$out" && ! grep -qF 'Fatal error' "$$out"; then echo "  PASS: module-helper parse error located (no kernel)"; else echo "  FAIL: expected [$$loc] and [$$pat] and no fatal error; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing located error from a pattern-matching [@sarek.module] helper, kernel in the same file (issue #391)..."
	@out=$$(mktemp); pat='Error: Pattern-matching functions are not supported for [@sarek.module]'; loc='File "sarek/tests/negative/test_module_cases_same_file.ml", line 19, characters 26-53:'; dune build --profile=negative sarek/tests/negative/neg_test_module_cases_same_file.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out" && grep -qF "$$loc" "$$out" && ! grep -qF 'Unbound variable' "$$out"; then echo "  PASS: pattern-matching module helper located (same file)"; else echo "  FAIL: expected [$$loc] and [$$pat] and no unbound variable; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing located error from an untyped [@sarek.module] constant, kernel in the same file (issue #391)..."
	@out=$$(mktemp); pat='Error: [@sarek.module] constants require a type annotation'; loc='File "sarek/tests/negative/test_module_untyped_const_same_file.ml", line 18, characters 19-24:'; dune build --profile=negative sarek/tests/negative/neg_test_module_untyped_const_same_file.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out" && grep -qF "$$loc" "$$out" && ! grep -qF 'Unbound variable' "$$out"; then echo "  PASS: untyped module constant located (same file)"; else echo "  FAIL: expected [$$loc] and [$$pat] and no unbound variable; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing inline-type field-store rejection and its rendered advice (backlog-172)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_inline_type_field_store.cma > "$$out" 2>&1; if grep -q 'cannot assign to field "b" of a record type declared inside the kernel' "$$out" && grep -qF 'register it with [@@sarek.type]' "$$out"; then echo "  PASS: inline-type field store rejected, with the attribute rendered"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing reserved-prefix rejection (kernel param sarek_smod)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_reserved_prefix_param.cma > "$$out" 2>&1; if grep -q "identifiers beginning with 'sarek_' are reserved" "$$out"; then echo "  PASS: reserved-prefix param rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing reserved-prefix rejection (local let sarek_x)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_reserved_prefix_local.cma > "$$out" 2>&1; if grep -q "identifiers beginning with 'sarek_' are reserved" "$$out"; then echo "  PASS: reserved-prefix local rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing reserved-prefix rejection (helper sarek_foo)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_reserved_prefix_helper.cma > "$$out" 2>&1; if grep -q "identifiers beginning with 'sarek_' are reserved" "$$out"; then echo "  PASS: reserved-prefix helper rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing reserved-prefix rejection (record field sarek_len)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_reserved_prefix_field.cma > "$$out" 2>&1; if grep -q "identifiers beginning with 'sarek_' are reserved" "$$out"; then echo "  PASS: reserved-prefix field rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing reserved-prefix rejection (for-loop variable sarek_i)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_reserved_prefix_for.cma > "$$out" 2>&1; if grep -q "identifiers beginning with 'sarek_' are reserved" "$$out"; then echo "  PASS: reserved-prefix for-loop variable rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing [%%sarek.type] extension rejection (attribute is the supported spelling)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_sarek_type_extension.cma > "$$out" 2>&1; if grep -q "Uninterpreted extension 'sarek.type'" "$$out"; then echo "  PASS: [%%sarek.type] extension rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing unregistered record field-type rejection (aligned ABI safety)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_unregistered_field.cma > "$$out" 2>&1; if grep -qE "unknown (size|alignment) for field type" "$$out"; then echo "  PASS: unregistered field type rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing unregistered-field ADVICE names a real construct (backlog-193)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_ktype_advice.cma > "$$out" 2>&1; if grep -q "declare it with \[@@sarek.type\]" "$$out" && grep -q "an alias cannot carry \[@@sarek.type\]" "$$out"; then echo "  PASS: advice names [@@sarek.type] (not the nonexistent [%%ktype], and not the collapsed [@sarek.type])"; else echo "  FAIL: expected the [@@sarek.type] advice with both @ signs; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing sarek_include payload ADVICE renders both percent signs (backlog-193)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_sarek_include_advice.cma > "$$out" 2>&1; if grep -q "\[%%sarek_include\] expects a string path" "$$out" && grep -q "e.g. \[%%sarek_include" "$$out"; then echo "  PASS: advice names [%%sarek_include] with both % signs (not the collapsed [%sarek_include], which is not this extension)"; else echo "  FAIL: expected the [%%sarek_include] advice with both % signs; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing tuple-typed shared-memory array rejection..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_shared_tuple.cma > "$$out" 2>&1; if grep -q "Tuple-typed shared-memory arrays are not supported" "$$out"; then echo "  PASS: tuple shared array rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing recursive-call vector-swap rejection (tail-recursion + vector)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_tailrec_vec_swap.cma > "$$out" 2>&1; if grep -q "must pass its own vector parameter" "$$out"; then echo "  PASS: recursive vector-swap rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing char element-type rejection (1-byte host vs 4-byte device stride)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_char_vector.cma > "$$out" 2>&1; if grep -q "is not a supported Sarek element type" "$$out"; then echo "  PASS: char element type rejected"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing polymorphic-helper instantiation diagnostic (names the callee)..."
	@out=$$(mktemp); dune build --profile=negative sarek/tests/negative/neg_test_poly_helper_f64.cma > "$$out" 2>&1; if grep -q "'norm' cannot be used at this call site" "$$out"; then echo "  PASS: polymorphic helper instantiation named the callee"; else cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing record update rejected (backlog-192)..."
	@out=$$(mktemp); pat='functional record update'; dune build --profile=negative sarek/tests/negative/neg_test_record_update.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: record update rejected"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing labelled call argument rejected (backlog-192)..."
	@out=$$(mktemp); pat='labelled or optional argument'; dune build --profile=negative sarek/tests/negative/neg_test_labelled_arg.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: labelled call argument rejected"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing kernel return annotation rejected (backlog-192)..."
	@out=$$(mktemp); pat='return-type annotation on a kernel'; dune build --profile=negative sarek/tests/negative/neg_test_kernel_return_type.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: kernel return annotation rejected"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing tuple-let annotation rejected (backlog-192)..."
	@out=$$(mktemp); pat='type annotation on a tuple-pattern'; dune build --profile=negative sarek/tests/negative/neg_test_tuple_let_annotation.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: tuple-let annotation rejected"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing unannotated module constant rejected (backlog-192)..."
	@out=$$(mktemp); pat='needs a type annotation'; site='let bump = 2l'; dune build --profile=negative sarek/tests/negative/neg_test_module_const_no_type.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out" && grep -qF "$$site" "$$out"; then echo "  PASS: unannotated module constant rejected"; else echo "  FAIL: expected [$$pat] AT [$$site]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing dropped kernel-module item rejected (backlog-192)..."
	@out=$$(mktemp); pat='exception declaration is not supported in a kernel module'; site='exception Nope'; dune build --profile=negative sarek/tests/negative/neg_test_module_item_dropped.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out" && grep -qF "$$site" "$$out"; then echo "  PASS: dropped kernel-module item rejected"; else echo "  FAIL: expected [$$pat] AT [$$site]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing non-structure payload module rejected (backlog-192)..."
	@out=$$(mktemp); pat='only a literal structure is supported here'; site='let module M = Sarek_stdlib in'; dune build --profile=negative sarek/tests/negative/neg_test_module_not_structure.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out" && grep -qF "$$site" "$$out"; then echo "  PASS: non-structure payload module rejected"; else echo "  FAIL: expected [$$pat] AT [$$site]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing parameterised payload type rejected (backlog-192)..."
	@out=$$(mktemp); pat='parameterised type'; dune build --profile=negative sarek/tests/negative/neg_test_payload_type_params.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: parameterised payload type rejected"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing payload type alias rejected (backlog-192)..."
	@out=$$(mktemp); pat='a type alias'; site='type idx = int32'; dune build --profile=negative sarek/tests/negative/neg_test_payload_type_alias.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out" && grep -qF "$$site" "$$out"; then echo "  PASS: payload type alias rejected"; else echo "  FAIL: expected [$$pat] AT [$$site]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing GADT constructor rejected (backlog-192)..."
	@out=$$(mktemp); pat='GADT-style constructor declaration'; site='Circle : int32 -> shape'; dune build --profile=negative sarek/tests/negative/neg_test_payload_gadt.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out" && grep -qF "$$site" "$$out"; then echo "  PASS: GADT constructor rejected"; else echo "  FAIL: expected [$$pat] AT [$$site]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing wildcard type annotation rejected (backlog-192)..."
	@out=$$(mktemp); pat='wildcard type annotation'; dune build --profile=negative sarek/tests/negative/neg_test_wildcard_type.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: wildcard type annotation rejected"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing labelled arrow type rejected (backlog-192)..."
	@out=$$(mktemp); pat='labelled or optional argument in a function type'; dune build --profile=negative sarek/tests/negative/neg_test_labelled_arrow_type.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: labelled arrow type rejected"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing functor type path rejected (backlog-192)..."
	@out=$$(mktemp); pat='functor application in a type path'; dune build --profile=negative sarek/tests/negative/neg_test_functor_type_path.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: functor type path rejected"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing alias binder rejected (backlog-192)..."
	@out=$$(mktemp); pat='as` alias in a kernel binder'; dune build --profile=negative sarek/tests/negative/neg_test_alias_binder.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: alias binder rejected"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing let-binding coercion rejected (backlog-192)..."
	@out=$$(mktemp); pat='coercion on a `let` binding'; dune build --profile=negative sarek/tests/negative/neg_test_binding_coercion.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: let-binding coercion rejected"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing return coercion rejected (backlog-192)..."
	@out=$$(mktemp); pat='coercion in a function'; dune build --profile=negative sarek/tests/negative/neg_test_return_coercion.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: return coercion rejected"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing existential constructor pattern rejected (backlog-192)..."
	@out=$$(mktemp); pat='existential type binder'; dune build --profile=negative sarek/tests/negative/neg_test_existential_pattern.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: existential constructor pattern rejected"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing superstep attribute rejected (backlog-192)..."
	@out=$$(mktemp); pat='on a superstep binding is not interpreted'; dune build --profile=negative sarek/tests/negative/neg_test_superstep_attribute.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: superstep attribute rejected"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing local let annotation is read (backlog-192)..."
	@out=$$(mktemp); pat='Cannot unify types: int32 and float32'; site='let x : float32 = src.(tid) in'; dune build --profile=negative sarek/tests/negative/neg_test_local_annotation_read.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out" && grep -qF "$$site" "$$out"; then echo "  PASS: local let annotation is read"; else echo "  FAIL: expected [$$pat] AT [$$site]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing helper return annotation is read (backlog-192)..."
	@out=$$(mktemp); pat='Cannot unify types: float32 and int32'; site='let widen (x : int32) : float32 = x in'; dune build --profile=negative sarek/tests/negative/neg_test_helper_return_read.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out" && grep -qF "$$site" "$$out"; then echo "  PASS: helper return annotation is read"; else echo "  FAIL: expected [$$pat] AT [$$site]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing nested-fun return annotation is read (backlog-192)..."
	@out=$$(mktemp); pat='Cannot unify types: float32 and int32'; site='let widen (x : int32) = fun (y : int32) : float32 -> x + y in'; dune build --profile=negative sarek/tests/negative/neg_test_nested_fun_return_read.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out" && grep -qF "$$site" "$$out"; then echo "  PASS: nested-fun return annotation is read"; else echo "  FAIL: expected [$$pat] AT [$$site]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing payload helper return annotation is read (backlog-192)..."
	@out=$$(mktemp); pat='Cannot unify types: int32 and float32'; site='let widen (x : int32) : float32 = x in'; dune build --profile=negative sarek/tests/negative/neg_test_module_helper_return_read.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out" && grep -qF "$$site" "$$out"; then echo "  PASS: payload helper return annotation is read"; else echo "  FAIL: expected [$$pat] AT [$$site]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing expression table names the construct (backlog-192)..."
	@out=$$(mktemp); pat='try ... with` is not supported in kernels'; dune build --profile=negative sarek/tests/negative/neg_test_expr_table_try.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: expression table names the construct"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing pattern table names the construct (backlog-192)..."
	@out=$$(mktemp); pat='or-pattern'; site='Circle r | Square r'; dune build --profile=negative sarek/tests/negative/neg_test_pattern_table_or.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out" && grep -qF "$$site" "$$out"; then echo "  PASS: pattern table names the construct"; else echo "  FAIL: expected [$$pat] AT [$$site]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing whole-binding function annotation rejected (backlog-192)..."
	@out=$$(mktemp); pat='whole-binding type annotation on a function'; dune build --profile=negative sarek/tests/negative/neg_test_whole_binding_annotation.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: whole-binding function annotation rejected"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing result annotation arity rejected (backlog-192)..."
	@out=$$(mktemp); pat='fewer arrows than the function has parameters'; dune build --profile=negative sarek/tests/negative/neg_test_return_annotation_arity.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: result annotation arity rejected"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing double annotation rejected (backlog-192)..."
	@out=$$(mktemp); pat='annotated twice'; dune build --profile=negative sarek/tests/negative/neg_test_double_annotation.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: double annotation rejected"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing two result annotations rejected (backlog-192)..."
	@out=$$(mktemp); pat='two result annotations'; dune build --profile=negative sarek/tests/negative/neg_test_two_result_annotations.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out"; then echo "  PASS: two result annotations rejected"; else echo "  FAIL: expected [$$pat]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing type nonrec rejected (backlog-192)..."
	@out=$$(mktemp); pat='`type nonrec` is not supported'; site='type nonrec box'; dune build --profile=negative sarek/tests/negative/neg_test_payload_type_nonrec.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out" && grep -qF "$$site" "$$out"; then echo "  PASS: type nonrec rejected"; else echo "  FAIL: expected [$$pat] AT [$$site]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "Testing intrinsic from a library not linked into the PPX..."
	@out=$$(mktemp); pat='Unknown kernel function or constant Bits.float_of_bits'; fix='(pps sarek.ppx <library>)'; dune build --profile=negative sarek/tests/negative/neg_test_unlinked_intrinsic.cma > "$$out" 2>&1; if grep -qF "$$pat" "$$out" && grep -qF "$$fix" "$$out"; then echo "  PASS: unlinked intrinsic refused at PPX time"; else echo "  FAIL: expected [$$pat] and [$$fix]; got:"; cat "$$out"; rm -f "$$out"; exit 1; fi; rm -f "$$out"
	@echo "All negative tests checked"


# TODO: make following test v2 only
# sarek/tests/e2e/test_histogram.exe \
# Run new comprehensive Sarek e2e tests (GPU required)
test_comprehensive:
	@echo "=== Comprehensive Sarek e2e tests ==="
	dune build \
		sarek/tests/e2e/test_stencil.exe \
		sarek/tests/e2e/test_matrix_mul.exe \
		sarek/tests/e2e/test_reduce.exe \
		sarek/tests/e2e/test_complex_types.exe \
		sarek/tests/e2e/test_math_intrinsics.exe \
		sarek/tests/e2e/test_bitwise_ops.exe \
		sarek/tests/e2e/test_scan.exe \
		sarek/tests/e2e/test_transpose.exe \
		sarek/tests/e2e/test_sort.exe \
		sarek/tests/e2e/test_convolution.exe \
		sarek/tests/e2e/test_mandelbrot.exe \
		sarek/tests/e2e/test_inline_pragma.exe
	@echo "Running comprehensive tests..."
	LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_stencil.exe -- -s 4096
	LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_matrix_mul.exe -- -s 1024
	LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_reduce.exe -- -s 8192
	LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_histogram.exe -- -s 4096
	LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_complex_types.exe -- -s 4096
	LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_math_intrinsics.exe -- -s 4096
	LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_bitwise_ops.exe -- -s 4096
	LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_scan.exe -- -s 256
	LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_transpose.exe -- -s 4096
	LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_sort.exe -- -s 512
	LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_convolution.exe -- -s 4096
	LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_mandelbrot.exe -- -s 4096
	@echo "Running inline pragma tests on GPU..."
	LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_inline_pragma.exe
	@echo "=== Comprehensive e2e tests passed ==="

# Run spoc package unit tests (framework, ir, registry)
test_spoc:
	@echo "=== SPOC package unit tests ==="
	dune build @spoc/runtest
	@echo "=== SPOC package tests passed ==="

# Run sarek/core unit tests
test_sarek_core:
	@echo "=== Sarek core unit tests ==="
	dune build @sarek/core/test/runtest
	@echo "=== Sarek core tests passed ==="

# Compile every ocaml block of the documentation (sarek/tests/doc_snippets)
snippets:
	@echo "=== Documentation snippets ==="
	dune build @snippets
	@echo "=== Documentation snippets compile ==="

# Run all tests: unit tests, e2e tests, negative tests, spoc tests and
# documentation snippets
# check-opam-clean pulls in check-dune-opam-portability as a prerequisite, which
# orders them under `-j` whatever else lists them; naming both here would just
# be redundant.
test-all: test test_spoc test_sarek_core test_interpreter test_negative snippets check-opam-clean
	@echo "=== All tests passed ==="

# Review-pipeline gate contracts. Kept OUT of test-all on purpose: test-all runs
# the GPU suites, and these must stay checkable on a machine with no GPU. Node
# only, no framework, no network.
#
# Each suite constructs inputs that SHOULD be rejected and asserts the refusal —
# schema/review-json-schema.md and schema/mandated-steps-schema.md are the
# contracts under test. They need the review-tool bundle installed
# (scripts/REVIEW-BUNDLE.md) and FAIL rather than skip when it is absent, because
# a skipped contract check reads exactly like a passing one.
.PHONY: test-review-tools
test-review-tools:
	@echo "=== Review-pipeline gate contracts (no GPU, no network) ==="
	node scripts/review-verdict-assemble.test.js
	node scripts/check-review-convergence-hardening.test.js
	node scripts/check-mandated-steps.test.js
	node scripts/review-bundle-verify.js
	@echo "=== Review-tool contracts hold ==="

# E2E tests - quick verification with small datasets comparing GPU vs native CPU
# removed test for v2 compatibilit: test_histogram
E2E_TESTS = test_stencil test_matrix_mul test_reduce  \
            test_complex_types test_math_intrinsics test_bitwise_ops \
            test_scan test_transpose test_sort test_convolution test_mandelbrot

test-e2e:
	@echo "=== E2E Tests (small datasets, verification enabled) ==="
	@dune build $(addprefix sarek/tests/e2e/,$(addsuffix .exe,$(E2E_TESTS)))
	@echo ""
	@echo "--- Stencil ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_stencil.exe -- -s 1024
	@echo ""
	@echo "--- Matrix Multiplication ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_matrix_mul.exe -- -s 256
	@echo ""
	@echo "--- Reduction ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_reduce.exe -- -s 2048
	@echo ""
	@echo "--- Histogram ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_histogram.exe -- -s 1024
	@echo ""
	@echo "--- Complex Types ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_complex_types.exe -- -s 1024
	@echo ""
	@echo "--- Math Intrinsics ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_math_intrinsics.exe -- -s 1024
	@echo ""
	@echo "--- Bitwise Operations ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_bitwise_ops.exe -- -s 1024
	@echo ""
	@echo "--- Scan ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_scan.exe -- -s 256
	@echo ""
	@echo "--- Transpose ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_transpose.exe -- -s 1024
	@echo ""
	@echo "--- Sort ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_sort.exe -- -s 256
	@echo ""
	@echo "--- Convolution ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_convolution.exe -- -s 1024
	@echo ""
	@echo "--- Mandelbrot ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_mandelbrot.exe -- -s 1024
	@echo ""
	@echo "=== All E2E tests passed ==="

# E2E Performance Benchmarks - run all e2e tests with --benchmark to compare devices
e2e:
	@echo "=============================================="
	@echo "       SAREK E2E PERFORMANCE BENCHMARKS"
	@echo "=============================================="
	@echo ""
	@dune build $(addprefix sarek/tests/e2e/,$(addsuffix .exe,$(E2E_TESTS)))
	@echo ""
	@echo "--- Stencil (1D/2D with shared memory) ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_stencil.exe -- --benchmark -s 1048576
	@echo ""
	@echo "--- Matrix Multiplication (naive + tiled) ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_matrix_mul.exe -- --benchmark -s 262144
	@echo ""
	@echo "--- Reduction (sum, max, dot product) ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_reduce.exe -- --benchmark -s 4194304
	@echo ""
	@echo "--- Histogram (shared memory atomics) ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_histogram.exe -- --benchmark -s 4194304
	@echo ""
	@echo "--- Complex Types (records, particles) ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_complex_types.exe -- --benchmark -s 1048576
	@echo ""
	@echo "--- Math Intrinsics (sin, cos, exp, log, sqrt) ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_math_intrinsics.exe -- --benchmark -s 4194304
	@echo ""
	@echo "--- Bitwise Operations ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_bitwise_ops.exe -- --benchmark -s 4194304
	@echo ""
	@echo "--- Scan (prefix sum) ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_scan.exe -- --benchmark -s 256
	@echo ""
	@echo "--- Transpose (naive + coalesced) ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_transpose.exe -- --benchmark -s 4194304
	@echo ""
	@echo "--- Sort (bitonic, odd-even) ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_sort.exe -- --benchmark -s 65536
	@echo ""
	@echo "--- Convolution (1D, 2D, Sobel) ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_convolution.exe -- --benchmark -s 4194304
	@echo ""
	@echo "--- Mandelbrot / Julia ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_mandelbrot.exe -- --benchmark -s 4194304
	@echo ""
	@echo "=============================================="
	@echo "       E2E BENCHMARK COMPLETE"
	@echo "=============================================="

# Fast e2e benchmarks for CI - small sizes, Native+OpenCL only
e2e-fast:
	@echo "=============================================="
	@echo "   SAREK FAST E2E (CI-friendly)"
	@echo "=============================================="
	@echo ""
	@dune build sarek/tests/e2e/test_vector_add.exe \
		sarek/tests/e2e/test_matrix_mul.exe \
		sarek/tests/e2e/test_reduce.exe \
		sarek/tests/e2e/test_transpose.exe \
		sarek/tests/e2e/test_math_intrinsics.exe
	@echo ""
	@echo "--- Vector Add ---"
	@dune exec sarek/tests/e2e/test_vector_add.exe -- -s 4096
	@echo ""
	@echo "--- Matrix Mul ---"
	@dune exec sarek/tests/e2e/test_matrix_mul.exe -- -s 1024
	@echo ""
	@echo "--- Reduction ---"
	@dune exec sarek/tests/e2e/test_reduce.exe -- -s 8192
	@echo ""
	@echo "--- Transpose ---"
	@dune exec sarek/tests/e2e/test_transpose.exe -- -s 4096
	@echo ""
	@echo "--- Math Intrinsics ---"
	@dune exec sarek/tests/e2e/test_math_intrinsics.exe -- -s 4096
	@echo ""
	@echo "=============================================="
	@echo "   FAST E2E COMPLETE"
	@echo "=============================================="

# Hardware-gated e2e suites. Each runs a dune alias whose rules need a real
# device (docs review D-49); no CI runner has one, so these are run by hand on
# a machine that does. HAND-RUN ONLY: no CI job runs them (backlog-178 tracks a
# self-hosted runner). --force re-runs the tests when nothing changed.
.PHONY: e2e-hip e2e-hip-bench e2e-gpu e2e-metal e2e-metal-bench

# sarek-hip suite (ROCm/HIP AMD device)
e2e-hip:
	./scripts/gpu-kernel-log-gate.sh -- dune build --force @sarek-hip/test/e2e-hip

# HIP host<->device bandwidth report (information only, never a gate)
e2e-hip-bench:
	dune build --force @sarek-hip/test/e2e-hip-bench

# Launch window benchmark on every non-CPU device (SPOC_BENCH_FRAMEWORK=HIP,
# Metal or CUDA/PTX narrows it); information only
bench-launch-window:
	dune exec sarek/tests/e2e/bench_launch_window.exe

# Vulkan tests with no Native/Interpreter fallback
e2e-gpu:
	./scripts/gpu-kernel-log-gate.sh -- dune build --force @sarek/tests/e2e/e2e-gpu

# Vulkan backend suite on a real device, failed when the kernel log shows a GPU
# fault since the run started (scripts/gpu-kernel-log-gate.sh; Sarek #503/#504).
# On a machine with several GPUs select the device first (RADV:
# MESA_VK_DEVICE_SELECT=<vendor>:<device>). Host-memory import stays off unless
# SPOC_VULKAN_HOST_IMPORT=1 (set by the dune stanza of the two import-capable
# tests only) and is refused on AMD drivers; alloc_pinned uses driver-allocated
# memory and imports nothing. The Vulkan GPU tests share one dune lock: they
# run one at a time. Batching is on (SPOC_VULKAN_BATCH=32 default).
.PHONY: test-vulkan-gpu test-gpu-kernel-log-gate
test-vulkan-gpu:
	./scripts/gpu-kernel-log-gate.sh -- dune build --force @sarek-vulkan/test/runtest

# Red-path harness of the kernel-log gate (no GPU, no journal).
test-gpu-kernel-log-gate:
	./scripts/gpu-kernel-log-gate.test.sh

# Metal device-buffers suite (Apple GPU; run on a Mac)
e2e-metal:
	dune build --force @sarek-metal/test/e2e-metal

# Metal ranged-copy bandwidth report (information only, Apple GPU)
e2e-metal-bench:
	dune build --force @sarek-metal/test/e2e-metal-bench

# Tiered test suite - tests organized by complexity
# Tier 1: Simple kernels (low complexity, good starting point)
TIER1_TESTS = test_vector_add test_bitwise_ops test_math_intrinsics test_transpose

# Tier 2: Medium complexity (2D indexing, neighbor access, atomics, shared memory)
TIER2_TESTS = test_matrix_mul test_stencil test_convolution test_reduce test_scan test_sort

# Tier 3: Complex types (custom types, type registration, variants)
TIER3_TESTS = test_ktype_record test_registered_type test_registered_variant test_complex_types test_nested_types

# Tier 4: Advanced features (real algorithms, physics, raytracing, polymorphism)
TIER4_TESTS = test_mandelbrot test_nbody_ppx test_ray_ppx test_polymorphism

# Run a single tier
test-tier1:
	@echo "=============================================="
	@echo "  TIER 1: Simple Kernels"
	@echo "=============================================="
	@dune build $(addprefix sarek/tests/e2e/,$(addsuffix .exe,$(TIER1_TESTS)))
	@for t in $(TIER1_TESTS); do \
		echo ""; \
		echo "--- $$t ---"; \
		LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/$$t.exe -- -s 1024 || exit 1; \
	done
	@echo ""
	@echo "=== Tier 1 PASSED ==="

test-tier2:
	@echo "=============================================="
	@echo "  TIER 2: Medium Complexity (Metal)"
	@echo "=============================================="
	@dune build $(addprefix sarek/tests/e2e/,$(addsuffix .exe,$(TIER2_TESTS)))
	@echo ""
	@echo "--- test_matrix_mul ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_matrix_mul.exe -- --metal -s 256
	@echo ""
	@echo "--- test_stencil ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_stencil.exe -- --metal -s 1024
	@echo ""
	@echo "--- test_convolution ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_convolution.exe -- --metal -s 1024
	@echo ""
	@echo "--- test_reduce ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_reduce.exe -- --metal -s 2048
	@echo ""
	@echo "--- test_scan ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_scan.exe -- --metal -s 256
	@echo ""
	@echo "--- test_sort ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_sort.exe -- --metal -s 256
	@echo ""
	@echo "=== Tier 2 PASSED ==="

test-tier3:
	@echo "=============================================="
	@echo "  TIER 3: Complex Types"
	@echo "=============================================="
	@dune build $(addprefix sarek/tests/e2e/,$(addsuffix .exe,$(TIER3_TESTS)))
	@for t in $(TIER3_TESTS); do \
		echo ""; \
		echo "--- $$t ---"; \
		LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/$$t.exe || exit 1; \
	done
	@echo ""
	@echo "=== Tier 3 PASSED ==="

test-tier4:
	@echo "=============================================="
	@echo "  TIER 4: Advanced Features"
	@echo "=============================================="
	@dune build $(addprefix sarek/tests/e2e/,$(addsuffix .exe,$(TIER4_TESTS)))
	@echo ""
	@echo "--- test_mandelbrot ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_mandelbrot.exe -- -s 1024
	@echo ""
	@echo "--- test_nbody_ppx ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_nbody_ppx.exe -- -d 0
	@echo ""
	@echo "--- test_ray_ppx ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_ray_ppx.exe -- -d 0
	@echo ""
	@echo "--- test_polymorphism ---"
	@LD_LIBRARY_PATH=/opt/cuda/lib64:$$LD_LIBRARY_PATH dune exec sarek/tests/e2e/test_polymorphism.exe
	@echo ""
	@echo "=== Tier 4 PASSED ==="

# Run all tiers sequentially
test-tiers: test-tier1 test-tier2 test-tier3 test-tier4
	@echo ""
	@echo "=============================================="
	@echo "  ALL TIERS PASSED"
	@echo "=============================================="

check: all test

mr_proper: clean
	rm -rf _build

release:
	dune-release tag
	dune-release distrib
	dune-release publish
	dune-release opam pkg
	dune-release opam submit

# Benchmark suite targets - standalone benchmarks with JSON output
.PHONY: benchmarks bench-all bench-update bench-generate-code bench-deduplicate bench-preview

# Run all benchmarks in benchmarks/ directory
benchmarks: bench-all

bench-all:
	@./benchmarks/run_all_benchmarks.sh

# GPU benchmark regression check: run the self-verifying suite on the available
# GPU backends and fail on any "verified": false (or crash). Correctness gate
# for the nightly local GPU run; not a performance threshold.
# Override size/iters: make bench-gpu-check SIZE=4096 ITERS=5
bench-gpu-check:
	@SIZE=$(or $(SIZE),2048) ITERS=$(or $(ITERS),3) ./scripts/gpu-bench-check.sh

# WGSL backend GPU acceptance: transpile kernels to WGSL and run them on a real
# GPU via WebGPU (Playwright + flagged Chrome -> Dawn/Vulkan). Skips where
# playwright/chrome/WebGPU are unavailable; fails on a wrong GPU result.
wgsl-gpu-test:
	@dune build sarek/transpile/web/transpile_js.bc.js
	@node sarek/transpile/web/test/webgpu_wgsl_test.mjs _build/default/sarek/transpile/web/transpile_js.bc.js

# Interactive GPU course page acceptance test: for each lesson inject correct
# and wrong kernel bodies and assert PASS/FAIL. Skips where playwright/chrome/
# WebGPU are unavailable; fails on a real wrong GPU result.
lessons-gpu-test:
	@dune build sarek/transpile/web/transpile_js.bc.js
	@node gh-pages/learn/test/lessons_gpu_test.mjs _build/default/sarek/transpile/web/transpile_js.bc.js


# SpocRT WebGPU runtime acceptance test: compile kernels via OCaml jsoo runtime
# driver and run on a real GPU (Playwright + flagged Chrome -> Dawn/Vulkan).
# Skips where playwright/chrome/WebGPU are unavailable; fails on wrong GPU result.
webgpu-runtime-test:
	@dune build sarek/core_js/webgpu/test/runtime_driver.bc.js
	@node sarek/core_js/webgpu/test/webgpu_runtime_test.mjs _build/default/sarek/core_js/webgpu/test/runtime_driver.bc.js

# Kernel-composition course lesson GPU acceptance test: run two chained kernels
# via the OCaml jsoo compose driver on a real GPU (Playwright + flagged Chrome).
# Skips where playwright/chrome/WebGPU are unavailable; fails on wrong GPU result.
compose-gpu-test:
	@dune build sarek/core_js/webgpu/lessons/compose_driver.bc.js
	@node gh-pages/learn/test/compose_gpu_test.mjs _build/default/sarek/core_js/webgpu/lessons/compose_driver.bc.js


bench-update:
	@echo "Running benchmarks and updating web data..."
	@./benchmarks/run_all_benchmarks.sh results
	@echo "Benchmark data updated. Review and commit changes."

bench-deduplicate:
	@echo "Checking for duplicate benchmark results (dry-run)..."
	@echo "Usage: make bench-deduplicate               (check for duplicates, keep oldest)"
	@echo "       dune exec benchmarks/deduplicate_results.exe -- --dry-run"
	@echo "       dune exec benchmarks/deduplicate_results.exe -- --keep-latest"
	@echo "       dune exec benchmarks/deduplicate_results.exe -- --help"
	@echo ""
	@dune build benchmarks/deduplicate_results.exe
	@dune exec benchmarks/deduplicate_results.exe -- --dry-run

# Preview benchmark results locally with Jekyll
# Usage: make bench-preview
# Then open http://localhost:4000/Sarek/benchmarks/ in your browser
bench-preview:
	@echo "📊 Starting local benchmark viewer..."
	@echo ""
	@echo "Prerequisites:"
	@echo "  1. Ruby and Bundler installed (gem install bundler)"
	@echo "  2. Run 'cd gh-pages && bundle install --path vendor/bundle' once"
	@echo ""
	@if [ ! -f gh-pages/Gemfile.lock ]; then \
		echo "⚠️  Jekyll dependencies not installed. Run:"; \
		echo "   cd gh-pages && bundle config set --local path 'vendor/bundle' && bundle install"; \
		exit 1; \
	fi
	@echo "🔄 Converting benchmark results to web format..."
	@opam exec -- dune build benchmarks/to_web.exe
	@opam exec -- dune exec benchmarks/to_web.exe -- \
		gh-pages/benchmarks/data/latest.json \
		benchmarks/results/*.json || echo "No results found"
	@echo ""
	@echo "🚀 Starting Jekyll server..."
	@echo "   Preview at: http://localhost:4000/Sarek/benchmarks/"
	@echo "   Press Ctrl+C to stop"
	@echo ""
	@cd gh-pages && bundle exec jekyll serve

bench-generate-code:
	@echo "Regenerating backend code for all benchmarks..."
	@dune build benchmarks/generate_backend_code.exe
	@dune exec benchmarks/generate_backend_code.exe
	@echo "Copying to gh-pages..."
	@mkdir -p gh-pages/benchmarks/descriptions/generated
	@cp benchmarks/descriptions/generated/*.md gh-pages/benchmarks/descriptions/generated/
	@echo "✓ Backend code regenerated"
	@echo ""
	@echo "Review changes:"
	@git diff --stat benchmarks/descriptions/generated/ gh-pages/benchmarks/descriptions/generated/

