#!/usr/bin/env bash
# SPDX-License-Identifier: CECILL-B
# SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com>
#
# Build and test every Sarek package the way opam-repository's CI does, from a
# source archive and not from the checkout.
#
# WHY. A green build in the checkout says little about what opam-repository
# will see: its CI unpacks the release archive (no .git, no _build, no untracked
# or ignored file), builds ONE package at a time with `dune build -p PKG
# @install @runtest`, in a sandbox with a read-only HOME, no XDG_CACHE_HOME and
# no GPU, on hosts whose core count is anything. Each of those has broken a
# Sarek release candidate at least once. This script reproduces them on every
# PR so that the next one is found here and not in a submitted opam PR.
#
# THE PITFALL IT HANDLES. `dune build -p PKG` hides every other package of the
# workspace: a backend links against the INSTALLED sarek, not against the local
# source. Building each package in isolation would therefore test the backends
# against whatever sarek the switch happens to hold (or fail for lack of one).
# The packages are built and tested in dependency order, and each one is
# `dune install`ed before the next, so a later package is tested against the
# code of this tree.
#
# Usage:
#   scripts/ci-opam-conditions.sh [PKG...]
#
# With no argument: spoc sarek sarek-cuda sarek-hip sarek-opencl sarek-vulkan
# sarek-web sarek-tools, in that order (sarek-tools last: it links whatever
# backends are installed). sarek-metal is left out: it builds only on macOS
# (see the macOS workflow).
#
# Environment:
#   CI_ARCHIVE_DIR   where the archive is unpacked (default: a fresh mktemp -d
#                    under $TMPDIR). It must not exist or must be empty.
#   CI_PREFIX        install prefix for the intermediate `dune install`
#                    (default: the current opam switch prefix). The script puts
#                    $CI_PREFIX/lib on OCAMLPATH.
#   CI_SKIP_DEPS=1   do not run `opam install --deps-only` (local dry runs in a
#                    switch that already holds the dependencies).
#   CI_JOBS          dune -j value (default 4)
#
# Exit: 0 every package built and passed; 1 a package failed (all packages are
# still attempted, the summary lists them); 2 the script itself could not run.

set -u

PACKAGES=("$@")
if [ "${#PACKAGES[@]}" -eq 0 ]; then
  PACKAGES=(spoc sarek sarek-cuda sarek-hip sarek-opencl sarek-vulkan sarek-web sarek-tools)
fi

die() {
  echo "ci-opam-conditions: $*" >&2
  exit 2
}

git rev-parse --is-inside-work-tree >/dev/null 2>&1 || die "run it inside the git checkout"
repo_root=$(git rev-parse --show-toplevel) || die "cannot find the repository root"
command -v dune >/dev/null 2>&1 || die "dune is not on PATH (run it under 'opam exec --')"

scratch=${TMPDIR:-/tmp}
archive_dir=${CI_ARCHIVE_DIR:-}
if [ -z "$archive_dir" ]; then
  archive_dir=$(mktemp -d "$scratch/sarek-opam-conditions.XXXXXX") || die "mktemp failed"
fi
if [ -n "$(ls -A "$archive_dir" 2>/dev/null)" ]; then
  die "$archive_dir is not empty"
fi
mkdir -p "$archive_dir"

if [ -n "${CI_PREFIX:-}" ]; then
  prefix=$CI_PREFIX
else
  prefix=$(opam var prefix 2>/dev/null) || die "CI_PREFIX unset and 'opam var prefix' failed"
fi
export OCAMLPATH="$prefix/lib${OCAMLPATH:+:$OCAMLPATH}"
jobs=${CI_JOBS:-4}

# 1. The archive: the tracked files of HEAD, nothing else. Same property as
# the release tarball that matters here: no .git directory and nothing the
# checkout accumulated (_build, generated files, stray untracked files).
echo "== archive: git archive HEAD -> $archive_dir"
(cd "$repo_root" && git archive --format=tar HEAD) | tar -x -C "$archive_dir" ||
  die "git archive failed"
cd "$archive_dir" || die "cannot enter $archive_dir"
[ ! -e .git ] || die "the archive contains .git"

# 2. External dependencies, including the with-test ones, resolved from the
# archive's own opam files. The packages of this tree are pinned in the same
# command, so the solver finds spoc.dev, sarek.dev... and installs only what
# they need.
if [ "${CI_SKIP_DEPS:-0}" != 1 ]; then
  echo "== opam install --deps-only --with-test"
  opam_files=()
  for pkg in "${PACKAGES[@]}"; do
    opam_files+=("./$pkg.opam")
  done
  opam install -y --deps-only --with-test "${opam_files[@]}" ||
    die "dependency installation failed"
fi

# 3. The conditions of opam's sandbox. HOME is an empty directory without write
# permission; XDG_CACHE_HOME is unset; no GPU is visible; the requested CPU
# pool size is above OCaml's domain limit. The dune cache is disabled because
# it could not be created there and its absence must not be the test.
ro_home=$(mktemp -d "$scratch/sarek-ro-home.XXXXXX") || die "mktemp failed"
chmod 555 "$ro_home"

run_in_conditions() {
  (
    unset XDG_CACHE_HOME
    export HOME=$ro_home
    export DUNE_CACHE=disabled
    export SAREK_DOMAIN_COUNT=255
    export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES=-1
    export OCL_ICD_VENDORS=/nonexistent VK_ICD_FILENAMES=/nonexistent
    export SPOC_DISABLE_GPU=1
    "$@"
  )
}

failed=()
passed=()
for pkg in "${PACKAGES[@]}"; do
  echo
  echo "== $pkg: dune build -p $pkg @install @runtest"
  if run_in_conditions dune build -p "$pkg" -j "$jobs" @install @runtest; then
    # Make this package visible to the next ones (see "THE PITFALL").
    if dune install -p "$pkg" --prefix "$prefix" >/dev/null; then
      passed+=("$pkg")
    else
      echo "ci-opam-conditions: dune install -p $pkg failed" >&2
      failed+=("$pkg (install)")
    fi
  else
    failed+=("$pkg")
  fi
done

echo
echo "== summary"
echo "passed: ${passed[*]:-none}"
echo "failed: ${failed[*]:-none}"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  {
    echo "### opam-repository conditions (archive build)"
    echo "- passed: ${passed[*]:-none}"
    echo "- failed: ${failed[*]:-none}"
  } >>"$GITHUB_STEP_SUMMARY"
fi
[ "${#failed[@]}" -eq 0 ]
