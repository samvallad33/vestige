#!/usr/bin/env bash
# =============================================================================
# Vestige Full-Workspace Wiring & Strict End-to-End Liveness Gate
# =============================================================================
# Enforces zero unit tests (including #[tokio::test] and #[cfg(...test...)]) in
# crates/*/src/, 4-crate topology, zero SQLite in default vestige-mcp, version
# parity, and runs EVERY Rust, Node, and Python end-to-end suite in the repo.

unset BASH_ENV
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PATH="$HOME/.rust-1.100.1/bin:$HOME/.local/bin:$PATH"
export CARGO_INCREMENTAL="${CARGO_INCREMENTAL:-0}"
export CARGO_PROFILE_DEV_DEBUG="${CARGO_PROFILE_DEV_DEBUG:-0}"
export CARGO_PROFILE_TEST_DEBUG="${CARGO_PROFILE_TEST_DEBUG:-0}"

echo "==> 1/9 Checking 4-crate workspace topology"
CRATES_LIST="$(find crates -mindepth 1 -maxdepth 1 -type d -exec basename {} \; | sort | tr '\n' ' ' | sed 's/ *$//')"
if [ "$CRATES_LIST" != "strata vestige-core vestige-hook vestige-mcp" ]; then
  echo "ERROR: Expected strictly 4 crates (strata vestige-core vestige-hook vestige-mcp), found: $CRATES_LIST" >&2
  exit 1
fi

echo "==> 2/9 Enforcing ZERO unit tests & ZERO cfg(test) in crates/*/src/"
UNIT_HITS="$(grep -rnE '^\s*#\[((.*::)?test\b|cfg\((test\b|not\(test\)|.*[,( ]test[,) ]))' crates/*/src/ --include='*.rs' || true)"
if [ -n "$UNIT_HITS" ]; then
  echo "ERROR: Unit tests and cfg(test) blocks are forbidden in crates/*/src/; every test must live in tests/ E2E suites:" >&2
  echo "$UNIT_HITS" >&2
  exit 1
fi

echo "==> 3/9 Verifying zero SQLite in default vestige-mcp dependency tree"
if cargo tree -p vestige-mcp -e features | grep -qi sqlite; then
  echo "ERROR: Default vestige-mcp feature tree links SQLite!" >&2
  cargo tree -p vestige-mcp -e features | grep -i sqlite >&2
  exit 1
fi

echo "==> 4/9 Running hardcode & lexical-hygiene scan"
"$ROOT_DIR/scripts/hardcode_scan.sh"

echo "==> 5/9 Checking Cargo & npm/extension manifest version parity"
WORKSPACE_VER="$(python3 -c 'import tomllib; print(tomllib.load(open("Cargo.toml", "rb"))["workspace"]["package"]["version"])')"
python3 ./scripts/prepare-release.py check-version --version "$WORKSPACE_VER"

echo "==> 6/9 Running vestige-core, vestige-hook, and strata (--all-features) E2E suites"
cargo test --locked -p vestige-core --features connectors,codebase-git --tests
cargo test --locked -p vestige-hook --tests
cargo test --locked -p strata --all-features --tests
find target/debug/build/strata -type f -executable ! -name "strata_verify*" ! -name "vestige_verify_proof*" ! -name "build-script-build" -delete 2>/dev/null || true

echo "==> 7/9 Running vestige-mcp migrate-to-strata E2E suites"
cargo build --locked -p vestige-mcp --features migrate-to-strata --bin vestige --bin vestige-upgrade
for t in upgrade imported_graph_stdio retire_policy_stdio reviewed_at_stdio; do
  VESTIGE_BIN="$ROOT_DIR/target/debug/vestige" cargo test --locked -p vestige-mcp --features migrate-to-strata --test "$t"
  find target/debug/build/vestige-mcp -type f -executable -name "${t}-*" -delete 2>/dev/null || true
done

echo "==> 8/9 Building all 6 default SQLite-free binaries & running all 40 default vestige-mcp E2E suites"
cargo build --locked -p vestige-hook --bin vestige-hook
cargo build --locked -p strata --bins
cargo build --locked -p vestige-mcp --bin vestige --bin vestige-mcp --bin vestige-restore
for tf in crates/vestige-mcp/tests/*.rs; do
  t="$(basename "$tf" .rs)"
  case "$t" in
    upgrade|imported_graph_stdio|retire_policy_stdio|reviewed_at_stdio)
      continue
      ;;
  esac
  cargo test --locked -p vestige-mcp --test "$t"
  find target/debug/build/vestige-mcp -type f -executable -name "${t}-*" -delete 2>/dev/null || true
done

echo "==> 9/9 Running ALL Node & Python E2E suites across packages, viewer, and integrations"
node --test \
  packages/vestige-client/test/*.test.js \
  packages/vestige-guard/test/*.test.js \
  packages/vestige-mcp-npm/tests/*.test.js \
  packages/vestige-init/test/*.test.js \
  benchmarks/before-you-change-that/viewer/replay-core.test.mjs \
  benchmarks/before-you-change-that/viewer/serve.test.mjs

PYTHONPATH="$ROOT_DIR/packages/vestige-client-py/src:${PYTHONPATH:-}" \
  python3 -m unittest discover -s packages/vestige-client-py/tests -p "test_*.py"

PYTHONPATH="$ROOT_DIR/integrations/python/src:$ROOT_DIR/integrations/python:${PYTHONPATH:-}" \
  python3 -m unittest discover -s integrations/python/tests -p "test_*.py"

echo "FULL_WIRING_GATE_GREEN"
