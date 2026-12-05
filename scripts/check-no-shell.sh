#!/usr/bin/env bash
# SPDX-License-Identifier: CECILL-B
# SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com>
#
# Library code must not start a shell.
#
# WHY. opam-repository runs a security scan on submitted packages that flags
# calls running a string through /bin/sh. A shell command line built from a
# path, a device name or an environment variable is also an injection and a
# quoting bug waiting for a hostile or merely unusual value. Library code that
# needs a subprocess uses Unix.create_process / Unix.open_process_args_in (and
# friends), which take an argv and start no shell.
#
# WHAT IT REFUSES, in every tracked .ml .mli .mll .mly outside the excluded
# directories below:
#   Sys.command            runs its argument through /bin/sh
#   Unix.system            same
#   Unix.open_process, _in, _out, _full
#                          same (the _args variants are the no-shell ones and
#                          are allowed)
#   shell-literal          a string literal naming a shell ("sh", "/bin/sh",
#                          "bash", "dash", "zsh", "ksh") in a file that calls
#                          create_process / open_process_args* / execv*: an
#                          argv of ["sh"; "-c"; ...] is the same thing in a
#                          different spelling.
#
# SCOPE. Excluded: any path with a component named test, tests, test_*,
# example, examples, bench, benchmarks or tools. Tests and tools may probe for
# an external compiler with `command -v`; they are not shipped.
#
# ALLOWLIST. scripts/no-shell-allowlist.tsv, one row per (file, symbol), with a
# reason. A row without a reason is exit 2. A row that matches nothing is exit 1
# (a stale exemption would silently cover a future use). An allowlisted symbol
# is allowed throughout its file.
#
# LIMITS, on purpose and stated: this is a lexical check. It reads comments and
# string literals too, so a comment that names a forbidden call must be
# rephrased (a false positive is fixed in the source, not exempted). It does
# not see a shell reached through an alias (`module U = Unix`), through
# `(system ...)` / `(run sh -c ...)` in a dune file, or through a C stub.
#
# Exit: 0 clean - 1 a forbidden use, or a stale allowlist row - 2 the check
# could not run (fails closed).

set -uo pipefail

cd "$(dirname "$0")/.." || { echo "::error::cannot reach repo root" >&2; exit 2; }

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "::error::not a git work tree -- this check reads 'git ls-files'" >&2
  exit 2
fi

ALLOWLIST="scripts/no-shell-allowlist.tsv"
[ -f "$ALLOWLIST" ] || { echo "::error::$ALLOWLIST missing" >&2; exit 2; }

EXCLUDED_DIRS='(^|/)(test|tests|test_[A-Za-z0-9_]*|examples?|bench|benchmarks|tools)/'
SHELL_CALL='(^|[^A-Za-z0-9_.'"'"'])(Stdlib\.)?(Sys\.command|(Unix|UnixLabels)\.(system|open_process(_in|_out|_full)?))([^A-Za-z0-9_'"'"']|$)'
EXEC_CALL='(create_process|open_process_args|execv)'
SHELL_LITERAL='"(/usr/bin/|/bin/)?(ba|da|z|k)?sh"'

files=$(git ls-files -z -- '*.ml' '*.mli' '*.mll' '*.mly' | tr '\0' '\n' | grep -vE "$EXCLUDED_DIRS")
[ -n "$files" ] || { echo "::error::no library .ml files found -- the scope is broken" >&2; exit 2; }

# Findings as "file<TAB>line<TAB>symbol".
findings=$(mktemp) || exit 2
trap 'rm -f "$findings"' EXIT

while IFS= read -r f; do
  [ -f "$f" ] || continue
  grep -nE "$SHELL_CALL" "$f" 2>/dev/null | while IFS= read -r hit; do
    line=${hit%%:*}
    sym=$(printf '%s\n' "$hit" | grep -oE '(Sys\.command|(Unix|UnixLabels)\.(system|open_process(_in|_out|_full)?))' | head -n 1)
    case $sym in
      Unix*.open_process*) sym="Unix.open_process" ;;
      UnixLabels.system) sym="Unix.system" ;;
    esac
    printf '%s\t%s\t%s\n' "$f" "$line" "$sym"
  done >>"$findings"
  if grep -qE "$EXEC_CALL" "$f" 2>/dev/null; then
    grep -nE "$SHELL_LITERAL" "$f" | while IFS= read -r hit; do
      printf '%s\t%s\t%s\n' "$f" "${hit%%:*}" "shell-literal"
    done >>"$findings"
  fi
done <<<"$files"

# Allowlist rows: file<TAB>symbol<TAB>reason.
declare -A allowed=()
declare -A used=()
while IFS= read -r row || [ -n "$row" ]; do
  case $row in '' | '#'*) continue ;; esac
  IFS=$'\t' read -r a_file a_sym a_reason <<<"$row"
  if [ -z "${a_file:-}" ] || [ -z "${a_sym:-}" ] || [ -z "${a_reason:-}" ]; then
    echo "::error::$ALLOWLIST: row needs <file><TAB><symbol><TAB><reason>: $row" >&2
    exit 2
  fi
  allowed["$a_file	$a_sym"]=1
done <"$ALLOWLIST"

status=0
while IFS=$'\t' read -r f line sym; do
  [ -n "$f" ] || continue
  key="$f	$sym"
  if [ -n "${allowed[$key]:-}" ]; then
    used["$key"]=1
    continue
  fi
  echo "::error file=$f,line=$line::$sym starts a shell. Use Unix.create_process or Unix.open_process_args_in (argv, no shell), or add a justified row to $ALLOWLIST"
  status=1
done <"$findings"

for key in "${!allowed[@]}"; do
  if [ -z "${used[$key]:-}" ]; then
    echo "::error::$ALLOWLIST: stale row (no such use any more): ${key//$'\t'/ : }" >&2
    status=1
  fi
done

if [ "$status" -eq 0 ]; then
  echo "OK: no shell-starting call in library code ($(printf '%s\n' "$files" | wc -l) files scanned, ${#allowed[@]} allowlisted)"
fi
exit "$status"
