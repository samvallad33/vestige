#!/usr/bin/env bash
# =============================================================================
# Vestige Rust 1.100.1 / 2024 Edition Iron Wall Quality Gate (Local & CI)
# =============================================================================
# Runs the 10-Gate Referee-Lock quality stack before any release tag or merge.
# Pass `--strict` (or set QUALITY_GATE_STRICT_TOOLS=1) to fail if optional
# supply-chain binaries (`cargo-machete`, `cargo-audit`, `cargo-deny`) are missing.

unset BASH_ENV
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

STRICT_TOOLS="${QUALITY_GATE_STRICT_TOOLS:-0}"
for arg in "$@"; do
  case "$arg" in
    --strict) STRICT_TOOLS=1 ;;
    -h|--help)
      echo "Usage: $0 [--strict]"
      echo "  --strict   Fail closed if cargo-machete, cargo-audit, or cargo-deny are not installed."
      exit 0
      ;;
    *)
      echo "Unknown flag: $arg" >&2
      exit 2
      ;;
  esac
done

run_optional_cargo_tool() {
  local subcmd="$1"
  local install_cmd="$2"
  shift 2
  if cargo "$subcmd" --version >/dev/null 2>&1; then
    echo "==> Running: cargo $subcmd $*"
    cargo "$subcmd" "$@"
  elif [ "$STRICT_TOOLS" = "1" ]; then
    echo "::error::Missing required tool cargo-$subcmd (strict mode). Install: $install_cmd" >&2
    return 1
  else
    echo "WARN: cargo-$subcmd not installed; skipping (install: $install_cmd)"
  fi
}

echo "==> 1/9 Toolchain & Formatting check"
rustc --version
cargo fmt --all -- --check

echo "==> 2/9 Gate 1 (vestige-ast-audit) & Gate 2 (vestige-wiring-audit)"
cargo run --locked -p vestige-ast-audit -- --workspace-root .
cargo run --locked -p vestige-wiring-audit -- --workspace-root .

echo "==> 3/9 Private-cloud & zero-reqwest release guards"
bash ./scripts/check-no-private-cloud.sh
bash ./scripts/check-release-no-reqwest.sh

echo "==> 4/9 Clippy Iron Wall (all workspace targets & features, -D warnings)"
cargo clippy --workspace --all-targets --all-features -- -D warnings

echo "==> 5/9 Feature-matrix orphan check (--no-default-features)"
cargo check -p vestige-core --no-default-features --locked
cargo check -p vestige-mcp --no-default-features --locked
cargo check -p strata --no-default-features --locked

echo "==> 6/9 Dynamic workspace test execution (Gates 3-10)"
if cargo nextest --version >/dev/null 2>&1; then
  cargo nextest run --profile ci --workspace --all-targets --all-features
  cargo run --locked -p vestige-ast-audit -- --check-junit target/nextest/ci/junit.xml
else
  echo "INFO: cargo-nextest not installed; falling back to cargo test (install: cargo install cargo-nextest --locked)"
  cargo test --workspace --all-targets --all-features
fi

echo "==> 7/9 Pure-Rust Clean-Room Install / Hook / MCP E2E"
cargo build -p vestige-hook --bin vestige-hook
cargo build -p vestige-mcp --bin vestige --bin vestige-mcp
node ./scripts/clean-room-install-e2e.mjs --bin-dir "$ROOT_DIR/target/debug"

echo "==> 8/9 Doctests & Documentation build (-D warnings)"
cargo test --workspace --doc --locked
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked

echo "==> 9/9 Dependency & supply-chain audits"
run_optional_cargo_tool machete "cargo install cargo-machete --locked"
run_optional_cargo_tool audit   "cargo install cargo-audit --locked"
run_optional_cargo_tool deny    "cargo install cargo-deny --locked" check

echo "ALL_QUALITY_GATES_GREEN"
