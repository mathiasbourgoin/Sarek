#!/usr/bin/env python3
# SPDX-License-Identifier: CECILL-B
# SPDX-FileCopyrightText: 2026 Mathias Bourgoin <mathias.bourgoin@gmail.com>
"""Print the tracked OCaml files that check-no-shell.sh must read.

A file is OUT of scope only when it sits below a directory whose name says
"not shipped" (test, tests, test_*, example(s), bench, benchmarks, tools) AND
the dune file of the file's own directory (or of an ancestor that uses
`include_subdirs`) declares shipped code. A dune file declares shipped code
when one of its `library`, `executable`,
`executables` or `install` stanzas has a direct `public_name`, `public_names`
or `package` field. `test` and `tests` stanzas never count: their `(package ...)`
only says which package's @runtest runs them.

Why derive it from dune instead of listing directories by name: tools/ holds
the `backend_init` library and the sarek-device-info executable of the
sarek-tools package, so a name-based exclusion skipped shipped code. Following
dune keeps the rule true when a directory changes role. A directory not named
like a test or tool directory is always in scope, shipped or not (a private
helper library is linked into shipped code).

Usage: no-shell-scope.py   (run at the repository root; reads `git ls-files`)
Exit: 0, files on stdout, one per line - 2 the scan could not run.
"""
import os
import re
import subprocess
import sys

NOT_SHIPPED_NAME = re.compile(r"^(test|tests|test_[A-Za-z0-9_]*|examples?|bench|benchmarks|tools)$")
LIB_STANZAS = {"library", "executable", "executables", "install"}
SHIPPING_FIELDS = {"public_name", "public_names", "package"}


def sexps(text):
    """Top-level s-expressions as nested lists of atoms (strings and
    comments skipped)."""
    pos, n = 0, len(text)
    stack, out = [], []
    while pos < n:
        c = text[pos]
        if c == ";":
            while pos < n and text[pos] != "\n":
                pos += 1
        elif c == "#" and text.startswith("#|", pos):
            end = text.find("|#", pos + 2)
            pos = n if end < 0 else end + 1
            pos += 1
        elif c == '"':
            pos += 1
            while pos < n and text[pos] != '"':
                pos += 2 if text[pos] == "\\" else 1
            pos += 1
            if stack:
                stack[-1].append('"str"')
        elif c == "(":
            stack.append([])
            pos += 1
        elif c == ")":
            if not stack:
                raise ValueError("unbalanced )")
            done = stack.pop()
            (stack[-1] if stack else out).append(done)
            pos += 1
        elif c.isspace():
            pos += 1
        else:
            m = re.match(r"[^\s()\";]+", text[pos:])
            if stack:
                stack[-1].append(m.group(0))
            pos += len(m.group(0))
    if stack:
        raise ValueError("unbalanced (")
    return out


def ships_code(dune_text):
    for stanza in sexps(dune_text):
        if not stanza or stanza[0] not in LIB_STANZAS:
            continue
        for field in stanza[1:]:
            if isinstance(field, list) and field and field[0] in SHIPPING_FIELDS:
                return True
    return False


def main():
    tracked = subprocess.run(
        ["git", "ls-files", "-z"], check=True, capture_output=True, text=True
    ).stdout.split("\0")
    tracked = [f for f in tracked if f]
    shipping_dirs, recursive_dirs = set(), set()
    for f in tracked:
        if os.path.basename(f) == "dune" and os.path.isfile(f):
            with open(f, encoding="utf-8") as fh:
                text = fh.read()
            if ships_code(text):
                shipping_dirs.add(os.path.dirname(f))
            if re.search(r"\(include_subdirs\s+(?!no\b)", text):
                recursive_dirs.add(os.path.dirname(f))
    for f in tracked:
        if not f.endswith((".ml", ".mli", ".mll", ".mly")):
            continue
        parts = f.split("/")[:-1]
        excluded = False
        for i, comp in enumerate(parts):
            if NOT_SHIPPED_NAME.match(comp):
                own = "/".join(parts)
                covering = [
                    "/".join(parts[:j])
                    for j in range(i + 1, len(parts))
                    if "/".join(parts[:j]) in recursive_dirs
                ]
                if not any(d in shipping_dirs for d in [own, *covering]):
                    excluded = True
                break
        if not excluded:
            print(f)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        print(f"no-shell-scope: {e}", file=sys.stderr)
        sys.exit(2)
