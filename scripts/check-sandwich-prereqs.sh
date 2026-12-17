#!/usr/bin/env bash
# check-sandwich-prereqs.sh — Verify pure-Rust Vestige binaries (`vestige`, `vestige-mcp`, `vestige-hook`).
set -euo pipefail

FAIL=0
ok()   { printf '  [ OK ] %s\n' "$*"; }
miss() { printf '  [MISS] %s\n' "$*"; FAIL=1; }

echo "Vestige Pure-Rust Runtime — Prereq Check"
echo "  Platform: $(uname -s) $(uname -m)"

for bin in vestige vestige-mcp vestige-hook; do
  if command -v "$bin" >/dev/null 2>&1; then
    ok "$bin ($(command -v "$bin"))"
  elif [ -x "$HOME/.local/bin/$bin" ]; then
    ok "$bin ($HOME/.local/bin/$bin)"
  else
    miss "$bin not found — install via scripts/install.sh"
  fi
done

exit "$FAIL"
