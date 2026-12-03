#!/usr/bin/env bash
# =============================================================================
# Vestige Rust 1.100.1 / 2024 Edition Iron Wall Quality Gate (Local & CI)
# =============================================================================
# Runs the Section 13 quality stack before any release tag or merge.
# Pass `--strict` (or set QUALITY_GATE_STRICT_TOOLS=1) to fail if optional
# supply-chain binaries (`cargo-machete`, `cargo-audit`, `cargo-deny`) are missing.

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

echo "==> 1/9 Toolchain check"
rustc --version

echo "==> 2/9 Formatting check"
cargo fmt --all -- --check

echo "==> 3/9 Hardcode & lexical-hygiene scan"
./scripts/hardcode_scan.sh

echo "==> 4/9 Clippy Iron Wall (workspace + standalone strata crates, -D warnings)"
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
for crate in strata strata-kernel strata-gate strata-store strata-verify strata-migrate; do
  cargo clippy --manifest-path "crates/$crate/Cargo.toml" --all-targets --all-features --locked -- -D warnings
done

echo "==> 5/9 Feature-matrix orphan check (--no-default-features)"
cargo check -p vestige-core --no-default-features --locked
cargo check -p vestige-mcp --no-default-features --locked
cargo check --manifest-path crates/strata-migrate/Cargo.toml --no-default-features --locked

echo "==> 6/9 Isolated unit & integration tests"
if cargo nextest --version >/dev/null 2>&1; then
  cargo nextest run --workspace --all-features --locked
  for crate in strata strata-kernel strata-gate strata-store strata-verify strata-migrate; do
    cargo nextest run --manifest-path "crates/$crate/Cargo.toml" --all-features --locked
  done
else
  echo "INFO: cargo-nextest not installed; falling back to cargo test (install: cargo install cargo-nextest --locked)"
  cargo test --workspace --all-features --locked
  for crate in strata strata-kernel strata-gate strata-store strata-verify strata-migrate; do
    cargo test --manifest-path "crates/$crate/Cargo.toml" --all-features --locked
  done
fi

echo "==> 7/9 Doctests"
cargo test --workspace --doc --locked

echo "==> 8/9 Documentation build (-D warnings)"
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked

echo "==> 9/9 Dependency & supply-chain audits"
run_optional_cargo_tool machete "cargo install cargo-machete --locked"
run_optional_cargo_tool audit   "cargo install cargo-audit --locked"
run_optional_cargo_tool deny    "cargo install cargo-deny --locked" check

echo "ALL_QUALITY_GATES_GREEN"
