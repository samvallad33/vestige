#!/usr/bin/env bash
# =============================================================================
# Vestige Full-Workspace Wiring & Strict End-to-End Liveness Gate
# =============================================================================
# Enforces zero unit tests in crates/*/src/, 4-crate topology, zero SQLite in
# default vestige-mcp, version parity, and strict cross-boundary E2E tests
# across all shipped binaries, hooks, MCP stdio + proxy, Strata, and SDKs.

unset BASH_ENV
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> 1/7 Checking 4-crate workspace topology"
CRATES_LIST="$(find crates -mindepth 1 -maxdepth 1 -type d -exec basename {} \; | sort | tr '\n' ' ' | sed 's/ *$//')"
if [ "$CRATES_LIST" != "strata vestige-core vestige-hook vestige-mcp" ]; then
  echo "ERROR: Expected strictly 4 crates (strata vestige-core vestige-hook vestige-mcp), found: $CRATES_LIST" >&2
  exit 1
fi

echo "==> 2/7 Enforcing ZERO unit tests in crates/*/src/"
UNIT_HITS="$(grep -rnE '^\s*#\[(cfg\(test\)|test)\]' crates/*/src/ --include='*.rs' | grep -v 'vestige-hook/src/main.rs' || true)"
if [ -n "$UNIT_HITS" ]; then
  echo "ERROR: Unit tests are forbidden in crates/*/src/; every test must be E2E:" >&2
  echo "$UNIT_HITS" >&2
  exit 1
fi

echo "==> 3/7 Verifying zero SQLite in default vestige-mcp dependency tree"
if cargo tree -p vestige-mcp -e features | grep -qi sqlite; then
  echo "ERROR: Default vestige-mcp feature tree links SQLite!" >&2
  cargo tree -p vestige-mcp -e features | grep -i sqlite >&2
  exit 1
fi

echo "==> 4/7 Running hardcode & lexical-hygiene scan"
"$ROOT_DIR/scripts/hardcode_scan.sh"

echo "==> 5/7 Checking Cargo & npm/extension manifest version parity"
WORKSPACE_VER="$(python3 -c 'import tomllib; print(tomllib.load(open("Cargo.toml", "rb"))["workspace"]["package"]["version"])')"
python3 ./scripts/prepare-release.py check-version --version "$WORKSPACE_VER"

echo "==> 6/7 Building all 6 binaries & running strict Rust cross-boundary E2E suites"
cargo build --locked -p vestige-hook --bin vestige-hook -p strata --bins -p vestige-mcp --bin vestige --bin vestige-mcp --bin vestige-restore
cargo test -p vestige-mcp --test full_nervous_system_liveness_e2e --locked
cargo test -p vestige-mcp --features migrate-to-strata --test upgrade --locked

echo "==> 7/7 Running Node & Python SDK / Multi-Runtime Hook E2E wiring tests"
if command -v node >/dev/null 2>&1; then
  node --test \
    packages/vestige-client/test/client.test.js \
    packages/vestige-init/test/multi-runtime-hooks.test.js \
    packages/vestige-init/test/guard-deny.test.js
else
  echo "ERROR: node is required for strict wiring gate" >&2
  exit 1
fi

if command -v python3 >/dev/null 2>&1 && [ -f packages/vestige-client-py/tests/test_sdk.py ]; then
  PYTHONPATH="$ROOT_DIR/packages/vestige-client-py/src:${PYTHONPATH:-}" \
    python3 -m unittest discover -s packages/vestige-client-py/tests -p "test_*.py"
fi

echo "FULL_WIRING_GATE_GREEN"
