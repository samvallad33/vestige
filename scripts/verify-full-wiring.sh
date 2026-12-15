#!/usr/bin/env bash
# =============================================================================
# Vestige Full-Workspace Wiring & Strict End-to-End Liveness Gate
# =============================================================================
# Enforces zero unit tests (including #[tokio::test] and #[cfg(...test...)]) in
# crates/*/src/, 4-crate topology, rustfmt cleanliness, zero SQLite in default
# vestige-mcp tree & binaries, version parity, dashboard type/unit checks, and
# runs EVERY Rust, Node (with --require-no-skips), and Python E2E suite.

unset BASH_ENV
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PATH="$HOME/.rust-1.100.1/bin:$HOME/.local/node/bin:$HOME/.local/bin:$PATH"
export CARGO_INCREMENTAL="${CARGO_INCREMENTAL:-0}"
export CARGO_PROFILE_DEV_DEBUG="${CARGO_PROFILE_DEV_DEBUG:-0}"
export CARGO_PROFILE_TEST_DEBUG="${CARGO_PROFILE_TEST_DEBUG:-0}"

echo "==> 1/10 Checking 7-crate workspace topology & cargo fmt"
CRATES_LIST="$(find crates -mindepth 1 -maxdepth 1 -type d -exec basename {} \; | sort | tr '\n' ' ' | sed 's/ *$//')"
if [ "$CRATES_LIST" != "strata vestige-audio vestige-core vestige-hook vestige-mcp vestige-observatory vestige-telemetry" ]; then
  echo "ERROR: Expected strictly 7 crates (strata vestige-audio vestige-core vestige-hook vestige-mcp vestige-observatory vestige-telemetry), found: $CRATES_LIST" >&2
  exit 1
fi
cargo fmt --all -- --check

echo "==> 2/10 Enforcing ZERO unit tests & ZERO cfg(test) in crates/*/src/"
UNIT_HITS="$(grep -rnE '^\s*#\[((.*::)?test\b|cfg\((test\b|not\(test\)|.*[,( ]test[,) ]))' crates/*/src/ --include='*.rs' || true)"
if [ -n "$UNIT_HITS" ]; then
  echo "ERROR: Unit tests and cfg(test) blocks are forbidden in crates/*/src/; every test must live in tests/ E2E suites:" >&2
  echo "$UNIT_HITS" >&2
  exit 1
fi

echo "==> 3/10 Verifying zero SQLite in default vestige-mcp dependency tree"
if cargo tree -p vestige-mcp -e features | grep -qi sqlite; then
  echo "ERROR: Default vestige-mcp feature tree links SQLite!" >&2
  cargo tree -p vestige-mcp -e features | grep -i sqlite >&2
  exit 1
fi

echo "==> 4/10 Running hardcode & lexical-hygiene scan"
"$ROOT_DIR/scripts/hardcode_scan.sh"

echo "==> 5/10 Checking Cargo & npm/extension manifest version parity"
WORKSPACE_VER="$(python3 -c 'import tomllib; print(tomllib.load(open("Cargo.toml", "rb"))["workspace"]["package"]["version"])')"
python3 ./scripts/prepare-release.py check-version --version "$WORKSPACE_VER"

echo "==> 6/10 Running vestige-telemetry, vestige-audio, vestige-core, vestige-hook, and strata (--all-features) E2E suites"
cargo test --locked -p vestige-telemetry --tests
cargo test --locked -p vestige-audio --tests
cargo test --locked -p vestige-observatory --tests
cargo test --locked -p vestige-core --features connectors,codebase-git --tests
find -L target/debug/build/vestige-core -type f -executable ! -name "build-script-build" -delete 2>/dev/null || true
cargo test --locked -p vestige-hook --tests
find -L target/debug/build/vestige-hook -type f -executable ! -name "vestige-hook*" ! -name "vestige_hook*" ! -name "build-script-build" -delete 2>/dev/null || true
cargo test --locked -p strata --all-features --tests
find -L target/debug/build/strata -type f -executable ! -name "strata_verify*" ! -name "vestige_verify_proof*" ! -name "build-script-build" -delete 2>/dev/null || true

echo "==> 7/10 Running vestige-mcp migrate-to-strata E2E suites"
cargo build --locked -p vestige-mcp --features migrate-to-strata --bin vestige --bin vestige-upgrade
for t in upgrade imported_graph_stdio retire_policy_stdio reviewed_at_stdio; do
  VESTIGE_BIN="$ROOT_DIR/target/debug/vestige" cargo test --locked -p vestige-mcp --features migrate-to-strata --test "$t"
  find -L target/debug/build/vestige-mcp -type f -executable -name "${t}-*" -delete 2>/dev/null || true
done
rm -f target/debug/vestige-upgrade target/debug/vestige 2>/dev/null || true
find -L target/debug/build/vestige-mcp -type f -executable -name "vestige_upgrade*" -delete 2>/dev/null || true

echo "==> 8/10 Building all 6 default SQLite-free binaries, auditing zero SQLite symbols, & running all default vestige-mcp E2E suites"
cargo build --locked -p vestige-hook --bin vestige-hook
cargo build --locked -p strata --bins
cargo build --locked -p vestige-mcp --bin vestige --bin vestige-mcp --bin vestige-restore
for bin_check in target/debug/vestige target/debug/vestige-mcp target/debug/vestige-restore target/debug/vestige-hook; do
  if command -v nm >/dev/null 2>&1 && nm "$bin_check" 2>/dev/null | grep -qi 'sqlite3_open'; then
    echo "ERROR: Default binary $bin_check links sqlite3_open!" >&2
    exit 1
  fi
done
for tf in crates/vestige-mcp/tests/*.rs; do
  t="$(basename "$tf" .rs)"
  case "$t" in
    upgrade|imported_graph_stdio|retire_policy_stdio|reviewed_at_stdio)
      continue
      ;;
  esac
  cargo test --locked -p vestige-mcp --test "$t"
  find -L target/debug/build/vestige-mcp -type f -executable -name "${t}-*" -delete 2>/dev/null || true
done

echo "==> 9/10 Running @vestige/dashboard svelte-check & Vitest suites"
pnpm --dir apps/dashboard run check
pnpm --dir apps/dashboard run test

echo "==> 10/10 Running ALL Node (zero-skip) & Python E2E suites across packages, viewer, and integrations"
export VESTIGE_HOOK_BIN="$ROOT_DIR/target/debug/vestige-hook"
export VESTIGE_MCP_BIN="$ROOT_DIR/target/debug/vestige-mcp"
export VESTIGE_TEST_MCP_BIN="$ROOT_DIR/target/debug/vestige-mcp"
export VESTIGE_BIN="$ROOT_DIR/target/debug/vestige"

# Run memory-setup with default deadline (<480ms child-shutdown assertion)
env -u VESTIGE_HOOK_DEADLINE_MS node scripts/ci-node-test.mjs --require-no-skips \
  packages/vestige-init/test/memory-setup.test.js

INIT_SUITES=()
for f in packages/vestige-init/test/*.test.js; do
  if [ "$(basename "$f")" != "memory-setup.test.js" ]; then
    INIT_SUITES+=("$f")
  fi
done

export VESTIGE_HOOK_DEADLINE_MS="${VESTIGE_HOOK_DEADLINE_MS:-1000}"
export VESTIGE_NATIVE_HOOK_BUDGET_MS="${VESTIGE_NATIVE_HOOK_BUDGET_MS:-1500}"
node scripts/ci-node-test.mjs --require-no-skips \
  --allow-skip-pattern "2\\. Live Antigravity installation" \
  packages/vestige-client/test/*.test.js \
  packages/vestige-guard/test/*.test.js \
  packages/vestige-mcp-npm/tests/*.test.js \
  "${INIT_SUITES[@]}" \
  benchmarks/before-you-change-that/viewer/replay-core.test.mjs \
  benchmarks/before-you-change-that/viewer/serve.test.mjs

PYTHONPATH="$ROOT_DIR/packages/vestige-client-py:$ROOT_DIR/packages/vestige-client-py/src:${PYTHONPATH:-}" \
  python3 -m unittest discover -s packages/vestige-client-py/tests -p "test_*.py"

PYTHONPATH="$ROOT_DIR/integrations/python/src:$ROOT_DIR/integrations/python:${PYTHONPATH:-}" \
  python3 -m unittest discover -s integrations/python/tests -p "test_*.py"

rm -rf "$ROOT_DIR/packages/vestige-init/.e2e-sandbox" 2>/dev/null || true
echo "FULL_WIRING_GATE_GREEN"
