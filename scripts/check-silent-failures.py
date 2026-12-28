#!/usr/bin/env python3
"""CI Gate: Deny new unannotated silent-failure patterns on critical paths.

Scans added lines in security, hook, receipt, passport, rule, and Strata
storage modules for bare `.ok()`, empty `catch {}`, `unwrap_or_default()`,
and discarded `let _ =` unless annotated with `// SILENT-OK: <reason>`.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys

CRITICAL_PREFIXES = (
    "crates/vestige-hook/src/",
    "crates/vestige-mcp/src/native_gate.rs",
    "crates/vestige-mcp/src/native_gate/",
    "crates/vestige-mcp/src/native_hook.rs",
    "crates/vestige-mcp/src/native_init_proxy.rs",
    "crates/vestige-mcp/src/native_init_proxy/",
    "crates/vestige-mcp/src/tools/reflex",
    "crates/vestige-mcp/src/cognitive_kernel.rs",
    "crates/vestige-mcp/src/cognitive_kernel/",
    "crates/vestige-mcp/src/server/",
    "crates/vestige-mcp/src/attach/",
    "crates/strata/src/",
    "packages/vestige-mcp-npm/",
    "packages/vestige-client",
)

PATTERNS = [
    ("bare-.ok()", re.compile(r"\.ok\(\)")),
    ("unwrap_or_default()", re.compile(r"\.unwrap_or_default\(\)")),
    ("discarded-let-underscore", re.compile(r"\blet\s+_\s*=")),
    ("empty-catch", re.compile(r"catch\s*(?:\([^)]*\))?\s*\{\s*\}")),
    ("is_ok_and()", re.compile(r"\.is_ok_and\(")),
    ("PoisonError::into_inner", re.compile(r"PoisonError::into_inner")),
    ("discarded-sync_all()", re.compile(r"\blet\s+_\s*=.*\.sync_all\(\)")),
    ("serde_json-unwrap_or", re.compile(r"serde_json::to_[a-z_]+\([^)]*\)\.unwrap_or")),
]


def test_module_start(lines: list[str]) -> int | None:
    """Line where the inline test module starts. A `#[cfg(test)]` on a `use`, a helper or a
    `mod name;` declaration does not end the production code in a file."""
    for idx, line in enumerate(lines):
        if line.rstrip() != "#[cfg(test)]":
            continue
        rest = (l for l in lines[idx + 1 :] if l.strip() and not l.lstrip().startswith(("#[", "//")))
        if re.match(r"(pub(\([^)]*\))?\s+)?mod\s+\w+\s*\{", next(rest, "")):
            return idx + 1
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="HEAD~1", help="Git ref to diff against")
    args = parser.parse_args()

    res = subprocess.run(
        ["git", "diff", "-U0", args.base, "--", *CRITICAL_PREFIXES],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        print(f"ERROR: git diff failed: {res.stderr.strip()}", file=sys.stderr)
        return 2

    current_file = ""
    current_line_no = 0
    cfg_test_starts: dict[str, int | None] = {}
    findings: list[tuple[str, str, str]] = []
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    for raw in res.stdout.splitlines():
        if raw.startswith("+++ b/"):
            current_file = raw[6:].strip()
            if current_file not in cfg_test_starts:
                try:
                    with open(current_file, "r", encoding="utf-8", errors="replace") as fh:
                        cfg_test_starts[current_file] = test_module_start(fh.read().splitlines())
                except OSError:
                    cfg_test_starts[current_file] = None
            continue
        m_hunk = hunk_re.match(raw)
        if m_hunk:
            current_line_no = int(m_hunk.group(1))
            continue
        if not raw.startswith("+") or raw.startswith("+++"):
            continue
        ln = current_line_no
        current_line_no += 1
        test_start = cfg_test_starts.get(current_file)
        if test_start is not None and ln >= test_start:
            continue
        line = raw[1:]
        if "SILENT-OK:" in line:
            continue
        stripped = line.strip()
        if stripped.startswith("//") or stripped.startswith("/*"):
            continue
        for label, pat in PATTERNS:
            if pat.search(line):
                findings.append((current_file, label, stripped[:120]))

    if findings:
        print(f"FAIL: {len(findings)} new unannotated silent-failure pattern(s) detected:", file=sys.stderr)
        for path, label, snippet in findings[:50]:
            print(f"  - {path} [{label}]: {snippet}", file=sys.stderr)
        print("Fix by propagating/logging the error or adding `// SILENT-OK: <reason>`.", file=sys.stderr)
        return 1

    print("check-silent-failures: OK (0 new unannotated suppressions on critical paths)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
