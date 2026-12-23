#!/usr/bin/env python3
"""CI Gate: Enforce 600-line hard ceiling on new or modified logic .rs files.

Sweet spot is 250-450 lines; 600 lines is the hard ceiling so coding agents
can read every logic file in one clean tool call with zero truncation.
Tests (`tests/`, `tests.rs`, `*_test.rs`) and static tables (`constants.rs`)
are excluded from the ceiling.
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

HARD_CEILING = 600
SWEET_SPOT_MAX = 450


def is_excluded(rel: str) -> bool:
    norm = rel.replace("\\", "/")
    parts = norm.split("/")
    name = parts[-1]
    if not name.endswith(".rs"):
        return True
    if any(seg in ("tests", "benches", "examples", "target") for seg in parts[:-1]):
        return True
    if name in ("tests.rs", "constants.rs") or name.endswith("_test.rs") or name.endswith("_tests.rs"):
        return True
    return False


def changed_rust_files(base_ref: str) -> list[str]:
    cmd = ["git", "diff", "--name-only", "--diff-filter=ACMR", base_ref]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        print(f"ERROR: git diff failed: {res.stderr.strip()}", file=sys.stderr)
        sys.exit(2)
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="HEAD~1", help="Git ref to diff against")
    parser.add_argument("--all-new-only", action="store_true", help="Only fail on newly added files or modified files that grew over 600 lines")
    args = parser.parse_args()

    files = [f for f in changed_rust_files(args.base) if not is_excluded(f)]
    if not files:
        print("check-logic-line-ceiling: OK (0 modified logic .rs files)")
        return 0

    violations: list[tuple[str, int, int | None]] = []
    warnings: list[tuple[str, int]] = []
    for rel in files:
        p = pathlib.Path(rel)
        if not p.is_file():
            continue
        lines = sum(1 for _ in p.open("r", encoding="utf-8", errors="replace"))
        if lines > HARD_CEILING:
            prev_lines: int | None = None
            prev = subprocess.run(["git", "show", f"{args.base}:{rel}"], capture_output=True, text=True, check=False)
            if prev.returncode == 0:
                prev_lines = len(prev.stdout.splitlines())
            if args.all_new_only and prev_lines is not None and (prev_lines > HARD_CEILING or lines <= prev_lines):
                warnings.append((rel, lines))
                continue
            violations.append((rel, lines, prev_lines))
        elif lines > SWEET_SPOT_MAX:
            warnings.append((rel, lines))

    for rel, lines in warnings:
        print(f"WARN: {rel} is {lines} lines (sweet spot: 250-450, hard ceiling: {HARD_CEILING})")

    if violations:
        print(f"FAIL: {len(violations)} logic .rs file(s) violate the {HARD_CEILING}-line hard ceiling:", file=sys.stderr)
        for rel, lines, prev_lines in violations:
            delta = f" (was {prev_lines})" if prev_lines is not None else " (new file)"
            print(f"  - {rel}: {lines} lines{delta}", file=sys.stderr)
        return 1

    print(f"check-logic-line-ceiling: OK ({len(files)} file(s) checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
