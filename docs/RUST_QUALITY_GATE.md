# Vestige Rust 1.100.1 / 2024 Edition Iron Wall Quality Gate

Vestige enforces a strict 13-part Rust compiler, static-analysis, runtime-safety, and auditor-agent standard across all 20 crates.

## 1. Toolchain, Edition & Profiles
- **Pinned toolchain:** [`rust-toolchain.toml`](../rust-toolchain.toml) locks `channel = "1.100.1"` with `rustfmt` and `clippy`. CI workflows pin `dtolnay/rust-toolchain@1.100.1`.
- **Workspace hygiene:** Root [`Cargo.toml`](../Cargo.toml) sets `edition = "2024"`, `rust-version = "1.100.1"`, `[workspace.dependencies]`, and centralized `[workspace.lints]`. Pure-safe crates inherit `[lints] workspace = true`; isolated FFI/SIMD/low-level crates (`strata-simd`, `strata`, `vestige-upgrade`, `vestige-mcp`, `strata-migrate`) use matching `[lints.rust]` (`unsafe_code = "deny"`, `unsafe_op_in_unsafe_fn = "deny"`) and `[lints.clippy]` rules.
- **Release & profiling profiles:** `[profile.release]` sets `lto = "thin"`, `codegen-units = 1`, `panic = "abort"`, `strip = true`, `opt-level = 3`, and `overflow-checks = true`. `[profile.profiling]` inherits `release` with `debug = true` and `strip = "none"` for flamegraphs and symbol stacks.

## 2. Compiler & Clippy Iron Wall
- Configured via [`Cargo.toml`](../Cargo.toml) and [`clippy.toml`](../clippy.toml) (allowing test ergonomics in `#[cfg(test)]` while holding production code strict):
  - `unsafe_code = "forbid"` by default (`"deny"` + `unsafe_op_in_unsafe_fn = "deny"` only in isolated FFI/SIMD crates).
  - Restriction denies/warns: `unwrap_used = "deny"`, `expect_used = "warn"`, `panic = "deny"`, `todo = "deny"`, `unimplemented = "deny"`, `dbg_macro = "deny"`, `indexing_slicing = "deny"`, `float_cmp = "deny"`, `undocumented_unsafe_blocks = "deny"`, `multiple_unsafe_ops_per_block = "deny"`, `print_stdout = "deny"`, `print_stderr = "deny"`, `mem_forget = "deny"`, `rc_mutex = "deny"`, `allow_attributes_without_reason = "deny"`, `or_fun_call = "deny"`, `cast_possible_truncation = "warn"`, `cast_sign_loss = "warn"`, `cast_precision_loss = "warn"`, `cast_lossless = "warn"`.
  - Every `#[allow(...)]` attribute must include `reason = "..."`.

## 3. Supply Chain Policy
- [`deny.toml`](../deny.toml) enforces clean RustSec advisories, approved SPDX licenses, wildcard ban, duplicate-version visibility, and trusted crates.io registry sources.

## 4. Automated Live Hook, PR Shield & Local Quality Gate
- **Pre-edit local hook (`vestige-hook`):** Blocks bare `#[allow(...)]` without `reason =`, blanket `clippy::all` / `warnings`, production `.unwrap()`, `todo!`/`unimplemented!`/`dbg!`/`mem::forget`, undocumented `unsafe {`, `.partial_cmp(...).unwrap()`, and tautological `assert!(r.is_ok())` test-only assertions on added Rust lines.
- **PR Diff Bot #4 (`vestige shield`):** Audits PR diffs (`VST-RS-ALLOW-001`, `VST-RS-STUB-001`, `VST-RS-UNSAFE-001`, `VST-RS-SORT-001`, `VST-RS-UNWRAP-001`) and emits SARIF 2.1.0 annotations alongside Biba integrity protection for `rust-toolchain.toml`, `Cargo.toml`, `clippy.toml`, `deny.toml`, `scripts/quality_gate*.sh`, and `agents/rust-auditor.md`.
- **Auditor Subagent Spec:** [`agents/rust-auditor.md`](../agents/rust-auditor.md).
- **One-Command Quality Gates:**
  - Pre-commit / pre-release: `./scripts/quality_gate.sh` (pass `--strict` to require `cargo-machete`, `cargo-audit`, and `cargo-deny`).
  - Nightly / pre-major-release: `./scripts/quality_gate_nightly.sh` (Miri, `cargo-mutants`, `cargo-semver-checks`, and feature-powerset checks).
