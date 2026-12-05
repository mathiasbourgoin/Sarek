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
#   bare-call              a bare `system` or `open_process*` in a file that
#                          opens Unix (`open Unix`, `let open Unix in`) or uses
#                          the local open `Unix.( ... )`.
#   module-alias           `module X = Unix` / `= Sys` (also UnixLabels,
#                          Stdlib.), `include Unix`: a call through the alias
#                          is invisible to the lexical rules, so the alias
#                          itself is refused.
#
# SCOPE, decided by scripts/no-shell-scope.py from the dune files: a file is
# skipped only if it sits under a directory named test, tests, test_*,
# example(s), bench, benchmarks or tools AND its own dune file declares no
# shipped code (a library/executable/install stanza with public_name or
# package). tools/ is therefore scanned: it holds the backend_init library and
# the sarek-device-info executable of sarek-tools. Why derive it and not list
# directories: a name-based exclusion skipped shipped code, and a directory
# that changes role would stay wrong. Directories with other names are always
# scanned, shipped or not (a private helper is linked into shipped code).
#
# ALLOWLIST. scripts/no-shell-allowlist.tsv, one row per (file, symbol), with a
# reason. A row without a reason is exit 2. A row that matches nothing is exit 1
# (a stale exemption would silently cover a future use). An allowlisted symbol
# is allowed throughout its file.
#
# LIMITS, on purpose and stated: this is a lexical check. It reads comments and
# string literals too, so a comment that names a forbidden call, or (in a file
# that opens Unix) uses the word "system" before an identifier, must be
# rephrased (a false positive is fixed in the source, not exempted). It does not
# see a shell reached through a functor argument or a first-class module, through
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

SHELL_CALL='(^|[^A-Za-z0-9_.'"'"'])(Stdlib\.)?(Sys\.command|(Unix|UnixLabels)\.(system|open_process(_in|_out|_full)?))([^A-Za-z0-9_'"'"']|$)'
EXEC_CALL='(create_process|open_process_args|execv)'
OPENS_UNIX='(open[[:space:]]+(Unix|UnixLabels)\b|(^|[^A-Za-z0-9_.'"'"'])(Unix|UnixLabels)\.\()'
BARE_CALL='(^|[^A-Za-z0-9_.'"'"'])(system([[:space:]]+[("A-Za-z_]|[[:space:]]*$)|open_process(_in|_out|_full)?([^A-Za-z0-9_'"'"']|$))'
MODULE_ALIAS='(module[[:space:]]+[A-Z][A-Za-z0-9_]*[[:space:]]*=[[:space:]]*(Stdlib\.)?(Unix|UnixLabels|Sys)([^A-Za-z0-9_.'"'"']|$)|include[[:space:]]+(Stdlib\.)?(Unix|UnixLabels)([^A-Za-z0-9_.'"'"']|$))'
SHELL_LITERAL='"(/usr/bin/|/bin/)?(ba|da|z|k)?sh"'

files=$(python3 -I scripts/no-shell-scope.py) || { echo "::error::scripts/no-shell-scope.py failed" >&2; exit 2; }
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
  grep -nE "$MODULE_ALIAS" "$f" 2>/dev/null | while IFS= read -r hit; do
    printf '%s\t%s\t%s\n' "$f" "${hit%%:*}" "module-alias"
  done >>"$findings"
  if grep -qE "$OPENS_UNIX" "$f" 2>/dev/null; then
    grep -nE "$BARE_CALL" "$f" | while IFS= read -r hit; do
      printf '%s\t%s\t%s\n' "$f" "${hit%%:*}" "bare-call"
    done >>"$findings"
  fi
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
