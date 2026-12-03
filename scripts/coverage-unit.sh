#!/bin/bash
# SPDX-License-Identifier: CECILL-B
# SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com>
# Run unit tests with code coverage measurement

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT"

# Clean previous coverage data
rm -f _coverage/*.coverage 2>/dev/null || true
mkdir -p _coverage

# bisect_ppx must already be available in the current build environment. This
# script never installs anything and never selects an opam switch: run it
# inside the switch you want (CI image, or `opam exec --switch=<path> --`, with
# OPAMSWITCH set for tools that read it). `ocamlfind query` is read-only and
# prints nothing useful when the library is absent, so test its exit code
# (docs review D-48).
echo "Checking for bisect_ppx..."
if ! ocamlfind query bisect_ppx >/dev/null 2>&1; then
  echo "ERROR: bisect_ppx is not available in the current environment." >&2
  echo "Install it in the switch you build with (the CI image must provide it)," >&2
  echo "then re-run. This script does not install packages." >&2
  exit 1
fi
if ! command -v bisect-ppx-report >/dev/null 2>&1; then
  echo "ERROR: bisect-ppx-report is not on PATH in the current environment." >&2
  exit 1
fi

echo "Building and running the unit tests with coverage instrumentation..."
aliases="@sarek/tests/unit/runtest @sarek/core/test/runtest"
all_targets="@sarek/tests/unit/all @sarek/core/test/all"
for dir in spoc/*/test; do
  aliases="$aliases @$dir/runtest"
  all_targets="$all_targets @$dir/all"
done

# Build first, with build-time coverage sent to a throwaway directory:
# instrumented programs that run during the build (the PPX driver) would
# otherwise write into _coverage/ and could satisfy the check below without
# any test having run.
build_coverage=$(mktemp -d)
# shellcheck disable=SC2086 # the targets are separate words on purpose
LIBRARY_PATH=/opt/cuda/targets/x86_64-linux/lib:$LIBRARY_PATH \
  BISECT_FILE="$build_coverage/build" \
  dune build --instrument-with bisect_ppx $all_targets
rm -r "$build_coverage"

# Run through dune's runtest aliases, not by executing test_*.exe directly:
# a test's dune rule may set its environment or arguments (for example
# SAREK_OPT_DISABLE for test_epilogue_env_off), and a direct run would test
# something else. --force reruns tests dune considers up to date, so every
# test writes its coverage data.
export BISECT_FILE="$PROJECT_ROOT/_coverage/unit"
# shellcheck disable=SC2086 # the aliases are separate words on purpose
LIBRARY_PATH=/opt/cuda/targets/x86_64-linux/lib:$LIBRARY_PATH \
  dune build --force --instrument-with bisect_ppx $aliases

# The run must have produced coverage data; an empty _coverage means the
# instrumentation did not take effect and a green report would be a lie.
if ! ls _coverage/*.coverage >/dev/null 2>&1; then
  echo "ERROR: no _coverage/*.coverage files were produced by the unit tests" >&2
  exit 1
fi

echo ""
echo "Generating coverage report..."
bisect-ppx-report html \
  --coverage-path _coverage \
  -o _coverage/unit-report

bisect-ppx-report summary \
  --coverage-path _coverage

if [ ! -s _coverage/unit-report/index.html ]; then
  echo "ERROR: coverage report _coverage/unit-report/index.html was not generated" >&2
  exit 1
fi

echo ""
echo "Coverage report generated at: _coverage/unit-report/index.html"
