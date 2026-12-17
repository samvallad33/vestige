#!/usr/bin/env bash
# =============================================================================
# Vestige Full-Workspace Wiring & Strict End-to-End Liveness Gate
# =============================================================================
# Enforces 9-crate topology, Gate 1 (vestige-ast-audit), Gate 2 (vestige-wiring-audit),
# rustfmt cleanliness, zero SQLite in default vestige-mcp tree & binaries, version
# parity, pure-Rust clean-room install E2E, and Node/Python client SDK contracts.

unset BASH_ENV
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PATH="$HOME/.rust-1.100.1/bin:$HOME/.local/node/bin:$HOME/.local/bin:$PATH"
export CARGO_INCREMENTAL="${CARGO_INCREMENTAL:-0}"
export CARGO_PROFILE_DEV_DEBUG="${CARGO_PROFILE_DEV_DEBUG:-0}"
export CARGO_PROFILE_TEST_DEBUG="${CARGO_PROFILE_TEST_DEBUG:-0}"

echo "==> 1/9 Checking 9-crate workspace topology & cargo fmt"
EXPECTED_CRATES="strata vestige-ast-audit vestige-audio vestige-core vestige-hook vestige-mcp vestige-observatory vestige-telemetry vestige-wiring-audit"
CRATES_LIST="$(find crates -mindepth 1 -maxdepth 1 -type d -exec basename {} \; | sort | tr '\n' ' ' | sed 's/ *$//')"
if [ "$CRATES_LIST" != "$EXPECTED_CRATES" ]; then
  echo "ERROR: Expected strictly 9 crates ($EXPECTED_CRATES), found: $CRATES_LIST" >&2
  exit 1
fi
cargo fmt --all -- --check

echo "==> 2/9 Running Gate 1 (vestige-ast-audit) & Gate 2 (vestige-wiring-audit)"
cargo run --locked -p vestige-ast-audit -- --workspace-root .
cargo run --locked -p vestige-wiring-audit -- --workspace-root .

echo "==> 3/9 Verifying zero SQLite & zero reqwest in default vestige-mcp dependency tree"
if cargo tree -p vestige-mcp -e features | grep -qi sqlite; then
  echo "ERROR: Default vestige-mcp feature tree links SQLite!" >&2
  cargo tree -p vestige-mcp -e features | grep -i sqlite >&2
  exit 1
fi
bash "$ROOT_DIR/scripts/check-release-no-reqwest.sh"
bash "$ROOT_DIR/scripts/check-no-private-cloud.sh"

echo "==> 4/9 Checking Cargo & npm/extension manifest version parity"
WORKSPACE_VER="$(python3 -c 'import tomllib; print(tomllib.load(open("Cargo.toml", "rb"))["workspace"]["package"]["version"])')"
python3 ./scripts/prepare-release.py check-version --version "$WORKSPACE_VER"

echo "==> 5/9 Building default SQLite-free binaries & auditing zero SQLite symbols"
cargo build --locked -p vestige-hook --bin vestige-hook
cargo build --locked -p strata --bins
cargo build --locked -p vestige-mcp --bin vestige --bin vestige-mcp --bin vestige-restore
for bin_check in target/debug/vestige target/debug/vestige-mcp target/debug/vestige-restore target/debug/vestige-hook; do
  if command -v nm >/dev/null 2>&1 && nm "$bin_check" 2>/dev/null | grep -qi 'sqlite3_open'; then
    echo "ERROR: Default binary $bin_check links sqlite3_open!" >&2
    exit 1
  fi
done

echo "==> 6/9 Running dynamic workspace test suites across all crates & features"
if cargo nextest --version >/dev/null 2>&1; then
  cargo nextest run --profile ci --workspace --all-targets --all-features
  python3 ./scripts/check-nextest-junit.py target/nextest/ci/junit.xml
else
  cargo test --workspace --all-targets --all-features
fi

echo "==> 7/9 Running pure-Rust Clean-Room Zero-Toolchain Install / Hook / MCP E2E"
node ./scripts/clean-room-install-e2e.mjs --bin-dir "$ROOT_DIR/target/debug"

echo "==> 8/9 Running Node SDK & binary-wrapper suites (zero skips)"
node ./scripts/ci-node-test.mjs --require-no-skips \
  packages/vestige-client/test/*.test.js \
  packages/vestige-mcp-npm/tests/*.test.js

echo "==> 9/9 Running Python release & SDK contract suites"
python3 -m unittest discover -s tests -p "test_*.py"
PYTHONPATH="$ROOT_DIR/packages/vestige-client-py:$ROOT_DIR/packages/vestige-client-py/src:${PYTHONPATH:-}" \
  python3 -m unittest discover -s packages/vestige-client-py/tests -p "test_*.py"
if [ -d "$ROOT_DIR/integrations/python/tests" ]; then
  PYTHONPATH="$ROOT_DIR/integrations/python/src:$ROOT_DIR/integrations/python:${PYTHONPATH:-}" \
    python3 -m unittest discover -s integrations/python/tests -p "test_*.py"
fi

echo "FULL_WIRING_GATE_GREEN"
