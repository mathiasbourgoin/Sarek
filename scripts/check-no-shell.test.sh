#!/usr/bin/env bash
# SPDX-License-Identifier: CECILL-B
# SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com>
#
# Self-test of check-no-shell.sh: the check must be green on clean library code
# and red on each shape it exists for. Every case runs in a throwaway git repo
# (the check reads `git ls-files`), so the real tree is never touched.
#
# Without a red case a check that never fires prints the same "OK" as one that
# works; the first case below is the proof that it fires on a Sys.command in a
# library file.
#
# Exit: 0 every case behaved - 1 a case did not - 2 setup failure.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)" || exit 2
CHECK_SRC="$REPO_ROOT/scripts/check-no-shell.sh"
[ -f "$CHECK_SRC" ] || { echo "missing $CHECK_SRC" >&2; exit 2; }

work=$(mktemp -d "${TMPDIR:-/tmp}/check-no-shell-test.XXXXXX") || exit 2
trap 'rm -r "$work"' EXIT

failures=0
cases=0

# new_repo NAME: a repo holding the check, an empty allowlist and one clean
# library file. Prints the directory.
new_repo() {
  local d="$work/$1"
  mkdir -p "$d/scripts" "$d/lib"
  cp "$CHECK_SRC" "$d/scripts/check-no-shell.sh"
  printf '# header only\n' >"$d/scripts/no-shell-allowlist.tsv"
  printf 'let add a b = a + b\n' >"$d/lib/clean.ml"
  git -C "$d" init -q
  printf '%s\n' "$d"
}

# check NAME EXPECTED_RC [EXPECTED_TEXT]: run the check in repo NAME (all files
# staged first) and compare.
check() {
  local name=$1 want=$2 text=${3:-} d="$work/$1" out rc
  git -C "$d" add -A
  out=$("$d/scripts/check-no-shell.sh" 2>&1)
  rc=$?
  cases=$((cases + 1))
  if [ "$rc" -ne "$want" ]; then
    echo "FAIL $name: exit $rc, wanted $want"
    printf '%s\n' "$out" | sed 's/^/    /'
    failures=$((failures + 1))
    return
  fi
  if [ -n "$text" ] && ! printf '%s' "$out" | grep -qF -- "$text"; then
    echo "FAIL $name: output lacks '$text'"
    printf '%s\n' "$out" | sed 's/^/    /'
    failures=$((failures + 1))
    return
  fi
  echo "ok   $name"
}

# --- red cases: a shell-starting call in library code -----------------------
d=$(new_repo sys_command_in_library)
printf 'let run c = Sys.command c\n' >"$d/lib/bad.ml"
check sys_command_in_library 1 "Sys.command starts a shell"

d=$(new_repo stdlib_sys_command)
printf 'let run c = Stdlib.Sys.command c\n' >"$d/lib/bad.ml"
check stdlib_sys_command 1 "Sys.command"

d=$(new_repo unix_system)
printf 'let run c = Unix.system c\n' >"$d/lib/bad.ml"
check unix_system 1 "Unix.system"

d=$(new_repo unix_system_next_line)
printf 'let run c =\n  Unix.system\n    (Printf.sprintf "x %%s" c)\n' >"$d/lib/bad.ml"
check unix_system_next_line 1 "Unix.system"

d=$(new_repo open_process_in)
printf 'let run c = Unix.open_process_in c\n' >"$d/lib/bad.ml"
check open_process_in 1 "Unix.open_process"

d=$(new_repo open_process_full)
printf 'let run c = Unix.open_process_full c [||]\n' >"$d/lib/bad.ml"
check open_process_full 1 "Unix.open_process"

d=$(new_repo mli_and_nested_dir)
mkdir -p "$d/lib/deep/inner"
printf 'let run c = Sys.command c\n' >"$d/lib/deep/inner/bad.ml"
check mli_and_nested_dir 1 "lib/deep/inner/bad.ml"

d=$(new_repo shell_argv)
printf 'let run c = Unix.create_process "/bin/sh" [| "sh"; "-c"; c |] Unix.stdin Unix.stdout Unix.stderr\n' >"$d/lib/bad.ml"
check shell_argv 1 "shell-literal"

d=$(new_repo shell_argv_open_process_args)
printf 'let run c = Unix.open_process_args_in "bash" [| "bash"; "-c"; c |]\n' >"$d/lib/bad.ml"
check shell_argv_open_process_args 1 "shell-literal"

# --- green cases ------------------------------------------------------------
d=$(new_repo clean_tree)
check clean_tree 0 "OK"

d=$(new_repo no_shell_variants_are_fine)
cat >"$d/lib/good.ml" <<'EOF'
let a prog args =
  Unix.create_process prog (Array.of_list (prog :: args)) Unix.stdin Unix.stdout Unix.stderr

let b prog args = Unix.open_process_args_in prog (Array.of_list (prog :: args))
let c prog args = Unix.open_process_args_full prog (Array.of_list (prog :: args)) [||]
let popen_expr = 1
let system_name = "sh is only a word here"
EOF
check no_shell_variants_are_fine 0 "OK"

d=$(new_repo excluded_directories)
for dir in test tests test_helpers examples example bench benchmarks tools lib/test; do
  mkdir -p "$d/$dir"
  printf 'let run c = Sys.command c\n' >"$d/$dir/probe.ml"
done
check excluded_directories 0 "OK"

d=$(new_repo similar_directory_name_is_not_excluded)
mkdir -p "$d/contest"
printf 'let run c = Sys.command c\n' >"$d/contest/bad.ml"
check similar_directory_name_is_not_excluded 1 "contest/bad.ml"

# --- allowlist --------------------------------------------------------------
d=$(new_repo allowlisted_use)
printf 'let run c = Sys.command c\n' >"$d/lib/legacy.ml"
printf 'lib/legacy.ml\tSys.command\tfixed command line, no external input\n' >>"$d/scripts/no-shell-allowlist.tsv"
check allowlisted_use 0 "OK"

d=$(new_repo allowlist_is_per_symbol)
printf 'let run c = Sys.command c\nlet r c = Unix.system c\n' >"$d/lib/legacy.ml"
printf 'lib/legacy.ml\tSys.command\tfixed command line, no external input\n' >>"$d/scripts/no-shell-allowlist.tsv"
check allowlist_is_per_symbol 1 "Unix.system"

d=$(new_repo stale_allowlist_row)
printf 'lib/gone.ml\tSys.command\tused to exist\n' >>"$d/scripts/no-shell-allowlist.tsv"
check stale_allowlist_row 1 "stale row"

d=$(new_repo allowlist_row_without_reason)
printf 'let run c = Sys.command c\n' >"$d/lib/legacy.ml"
printf 'lib/legacy.ml\tSys.command\n' >>"$d/scripts/no-shell-allowlist.tsv"
check allowlist_row_without_reason 2 "row needs"

# --- fails closed -----------------------------------------------------------
d=$(new_repo missing_allowlist)
rm "$d/scripts/no-shell-allowlist.tsv"
check missing_allowlist 2 "missing"

d=$(new_repo no_library_files)
rm "$d/lib/clean.ml"
check no_library_files 2 "scope is broken"

echo
echo "$cases cases, $failures failed"
[ "$failures" -eq 0 ]
