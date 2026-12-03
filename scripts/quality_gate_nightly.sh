#!/usr/bin/env bash
# =============================================================================
# Vestige Nightly / Pre-Release Heavy-Hitter Gates
# =============================================================================
# Runs Miri UB detection on low-level / unsafe / core crates, diff-scoped
# mutation testing, SemVer compatibility, and feature-powerset matrix builds.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DIFF_BASE="${MUTANTS_DIFF_BASE:-main}"

echo "==> 1/4 Miri undefined-behavior & aliasing check"
if rustup run nightly miri --version >/dev/null 2>&1; then
  cargo +nightly miri test -p strata-simd --locked
  cargo +nightly miri test -p strata-passport --locked
  cargo +nightly miri test --manifest-path crates/strata-kernel/Cargo.toml --locked
  cargo +nightly miri test --manifest-path crates/strata-gate/Cargo.toml --locked
else
  echo "WARN: nightly + miri component not installed (install: rustup toolchain install nightly --component miri)"
fi

echo "==> 2/4 Mutation testing (cargo-mutants against diff $DIFF_BASE)"
if cargo mutants --version >/dev/null 2>&1; then
  cargo mutants --workspace --in-diff "$DIFF_BASE" --no-shuffle
else
  echo "WARN: cargo-mutants not installed (install: cargo install cargo-mutants --locked)"
fi

echo "==> 3/4 SemVer public API compatibility check"
if cargo semver-checks --version >/dev/null 2>&1; then
  cargo semver-checks --workspace
else
  echo "WARN: cargo-semver-checks not installed (install: cargo install cargo-semver-checks --locked)"
fi

echo "==> 4/4 Feature-powerset matrix verification"
if cargo hack --version >/dev/null 2>&1; then
  cargo hack check -p vestige-core --feature-powerset --no-dev-deps
  cargo hack check -p vestige-mcp --feature-powerset --no-dev-deps
else
  echo "INFO: cargo-hack not installed; running explicit no-default + all-features matrix"
  cargo check -p vestige-core --no-default-features --locked
  cargo check -p vestige-core --all-features --locked
  cargo check -p vestige-mcp --no-default-features --locked
  cargo check -p vestige-mcp --all-features --locked
  cargo check --manifest-path crates/strata-migrate/Cargo.toml --no-default-features --locked
  cargo check --manifest-path crates/strata-migrate/Cargo.toml --all-features --locked
fi

echo "NIGHTLY_QUALITY_GATES_COMPLETE"
