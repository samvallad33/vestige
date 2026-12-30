//! `vestige-ast-audit`: Gate 1 Referee-Lock & Permanent Anti-Sloppy-Test AST Auditor.
//!
//! Enforces:
//! - **AST-001**: Zero legacy scan-comment self-exemptions across `crates/**/*.rs`,
//!   `scripts/**`, and `apps/**`.
//! - **AST-002**: Zero `f32` / `f64` float drift tokens in `crates/vestige-core/src/retrieval/**/*_q16.rs`.
//! - **AST-003**: Zero synthetic UI telemetry (`strata-sim-` literals or `simulateBurst` identifiers)
//!   in `apps/dashboard/src/**` or `crates/vestige-observatory/src/**`.
//! - **AST-004**: Zero sloppy, tautological, zero-assertion, mock-daemon (`"vestige-attached/1"`),
//!   unauthorized `--control-plane`, or `|| true` exit-code-masked tests.
//! - **AST-005**: Zero runtime advisory warnings or soft-fail escape hatches in enforcement crates.

mod advisory_warning;
pub mod fail_open;
pub mod junit;
pub mod lexer;
pub mod line_ceiling;
mod scripts_ui;
pub mod silent_failures;
mod tests_audit;

use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use crate::lexer::{TokenKind, lex_rust};

const BANNED_SCAN_TAG: &str = concat!("hardcode", "-scan:");
const BANNED_SIM_PREFIX: &str = concat!("strata-sim", "-");
const BANNED_SIM_IDENT: &str = concat!("simulate", "Burst");

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AstRule {
    Ast001CommentSelfExemption,
    Ast002Q16FloatDrift,
    Ast003SyntheticUiTelemetry,
    Ast004SloppyTest,
    Ast005NoAdvisoryWarning,
}

impl AstRule {
    pub const fn code(self) -> &'static str {
        match self {
            Self::Ast001CommentSelfExemption => "AST-001",
            Self::Ast002Q16FloatDrift => "AST-002",
            Self::Ast003SyntheticUiTelemetry => "AST-003",
            Self::Ast004SloppyTest => "AST-004",
            Self::Ast005NoAdvisoryWarning => "AST-005",
        }
    }
}

impl fmt::Display for AstRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Finding {
    pub file: String,
    pub line: usize,
    pub rule: AstRule,
    pub detail: String,
}

impl fmt::Display for Finding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}: {}: {}",
            self.file, self.line, self.rule, self.detail
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditReport {
    pub scanned_files: usize,
    pub findings: Vec<Finding>,
}

impl AuditReport {
    pub fn is_clean(&self) -> bool {
        self.findings.is_empty()
    }
}

/// Audits `workspace_root` across `crates/`, `scripts/`, `apps/`, and `.github/workflows/`.
pub fn audit_workspace(workspace_root: &Path) -> Result<AuditReport, String> {
    if !workspace_root.exists() {
        return Err(format!(
            "workspace root does not exist: {}",
            workspace_root.display()
        ));
    }

    let mut files = Vec::new();
    for subdir in [
        "crates",
        "scripts",
        "apps",
        "fuzz",
        "tests",
        ".github/workflows",
    ] {
        let dir = workspace_root.join(subdir);
        if dir.exists() {
            collect_files_sorted(&dir, &mut files)?;
        }
    }

    let mut scanned_files = 0usize;
    let mut findings = Vec::new();

    for path in &files {
        let rel = normalize_rel_path(workspace_root, path);
        let ext = path
            .extension()
            .and_then(OsStr::to_str)
            .map(str::to_ascii_lowercase);

        // 1. Rust files under `crates/**/*.rs`
        if rel.starts_with("crates/") && ext.as_deref() == Some("rs") {
            let Ok(src) = fs::read_to_string(path) else {
                continue;
            };
            scanned_files = scanned_files.saturating_add(1);
            audit_rust_file(&rel, &src, &mut findings);
            continue;
        }

        // 2. GitHub Actions workflow YAML files (`.github/workflows/*.yml` / `*.yaml`)
        if rel.starts_with(".github/workflows/") && matches!(ext.as_deref(), Some("yml" | "yaml")) {
            let Ok(src) = fs::read_to_string(path) else {
                continue;
            };
            scanned_files = scanned_files.saturating_add(1);
            scripts_ui::scan_test_runner_exit_masking(&rel, &src, &mut findings);
            continue;
        }

        // 3. `scripts/**`
        if rel.starts_with("scripts/") {
            let Ok(src) = fs::read_to_string(path) else {
                continue;
            };
            scanned_files = scanned_files.saturating_add(1);
            match ext.as_deref() {
                Some("js" | "mjs" | "cjs" | "ts" | "tsx" | "jsx" | "rs") => {
                    scripts_ui::scan_c_or_js_like(&rel, &src, true, false, &mut findings);
                }
                _ => {
                    scripts_ui::scan_hash_comment_file(&rel, &src, &mut findings);
                }
            }
            if matches!(ext.as_deref(), Some("sh" | "bash")) {
                scripts_ui::scan_test_runner_exit_masking(&rel, &src, &mut findings);
            }
            continue;
        }

        // 4. `apps/**`
        if rel.starts_with("apps/") {
            if is_skipped_apps_binary_ext(ext.as_deref()) {
                continue;
            }
            let Ok(src) = fs::read_to_string(path) else {
                continue;
            };
            scanned_files = scanned_files.saturating_add(1);
            let in_dashboard_src = rel.starts_with("apps/dashboard/src/");
            match ext.as_deref() {
                Some("py" | "sh" | "yml" | "yaml" | "toml") => {
                    scripts_ui::scan_hash_comment_file(&rel, &src, &mut findings);
                }
                _ => {
                    scripts_ui::scan_c_or_js_like(
                        &rel,
                        &src,
                        true,
                        in_dashboard_src,
                        &mut findings,
                    );
                }
            }
        }
    }

    findings.sort();
    findings.dedup();

    Ok(AuditReport {
        scanned_files,
        findings,
    })
}

fn audit_rust_file(rel_path: &str, src: &str, findings: &mut Vec<Finding>) {
    let tokens = lex_rust(src);

    let is_q16_solver = rel_path.starts_with("crates/vestige-core/src/retrieval/")
        && Path::new(rel_path)
            .file_name()
            .and_then(OsStr::to_str)
            .is_some_and(|name| name.ends_with("_q16.rs"));

    let is_observatory_src = rel_path.starts_with("crates/vestige-observatory/src/");
    let is_integration_test = is_crate_integration_test_path(rel_path);

    for (tok_idx, tok) in tokens.iter().enumerate() {
        let prev_is_dot = tok_idx > 0
            && tokens
                .get(tok_idx - 1)
                .is_some_and(|t| matches!(&t.kind, TokenKind::Punct(s) if s == "."));
        match &tok.kind {
            // Rule AST-001: Zero legacy scan-comment self-exemptions
            TokenKind::LineComment(text) => {
                if text.contains(BANNED_SCAN_TAG) {
                    findings.push(Finding {
                        file: rel_path.to_string(),
                        line: tok.line,
                        rule: AstRule::Ast001CommentSelfExemption,
                        detail: format!("forbidden '{BANNED_SCAN_TAG}' comment self-exemption"),
                    });
                }
            }
            TokenKind::BlockComment(text) => {
                for (offset, line_text) in text.split('\n').enumerate() {
                    if line_text.contains(BANNED_SCAN_TAG) {
                        findings.push(Finding {
                            file: rel_path.to_string(),
                            line: tok.line.saturating_add(offset),
                            rule: AstRule::Ast001CommentSelfExemption,
                            detail: format!("forbidden '{BANNED_SCAN_TAG}' comment self-exemption"),
                        });
                    }
                }
            }
            // Rule AST-002 & AST-003 on identifiers
            TokenKind::Ident(ident) => {
                let clean = ident.strip_prefix("r#").unwrap_or(ident.as_str());
                if is_q16_solver && matches!(clean, "f32" | "f64") {
                    findings.push(Finding {
                        file: rel_path.to_string(),
                        line: tok.line,
                        rule: AstRule::Ast002Q16FloatDrift,
                        detail: format!("forbidden float token '{ident}' in Q16.16 solver"),
                    });
                }
                if is_observatory_src && ident == BANNED_SIM_IDENT {
                    findings.push(Finding {
                        file: rel_path.to_string(),
                        line: tok.line,
                        rule: AstRule::Ast003SyntheticUiTelemetry,
                        detail: format!(
                            "forbidden synthetic UI telemetry identifier '{BANNED_SIM_IDENT}'"
                        ),
                    });
                }
            }
            // Rule AST-002 on float literals (suffixed, decimal, or scientific notation)
            TokenKind::Number(num) => {
                let is_hex = num.starts_with("0x") || num.starts_with("0X");
                let is_int_suffix = num.ends_with("usize")
                    || num.ends_with("isize")
                    || num.ends_with("u8")
                    || num.ends_with("u16")
                    || num.ends_with("u32")
                    || num.ends_with("u64")
                    || num.ends_with("u128")
                    || num.ends_with("i8")
                    || num.ends_with("i16")
                    || num.ends_with("i32")
                    || num.ends_with("i64")
                    || num.ends_with("i128");
                let has_float_shape = !prev_is_dot
                    && !is_hex
                    && !is_int_suffix
                    && (num.contains('.')
                        || num.contains('e')
                        || num.contains('E')
                        || num.ends_with("f32")
                        || num.ends_with("f64"));
                if is_q16_solver && has_float_shape {
                    findings.push(Finding {
                        file: rel_path.to_string(),
                        line: tok.line,
                        rule: AstRule::Ast002Q16FloatDrift,
                        detail: format!("forbidden float literal '{num}' in Q16.16 solver"),
                    });
                }
            }
            // Rule AST-003 on string literals in `crates/vestige-observatory/src/**`
            TokenKind::StringLiteral(s) => {
                if is_observatory_src && s.contains(BANNED_SIM_PREFIX) {
                    findings.push(Finding {
                        file: rel_path.to_string(),
                        line: tok.line,
                        rule: AstRule::Ast003SyntheticUiTelemetry,
                        detail: format!(
                            "forbidden synthetic UI telemetry literal '{BANNED_SIM_PREFIX}'"
                        ),
                    });
                }
            }
            TokenKind::CharLiteral(_) | TokenKind::Lifetime(_) | TokenKind::Punct(_) => {}
        }
    }

    // Rule AST-004: Sloppy, tautological, zero-assertion, mock-daemon, & `--control-plane` tests
    tests_audit::audit_rust_tests(rel_path, is_integration_test, &tokens, findings);

    // Rule AST-005: Ban runtime advisory warnings and soft-fail escape hatches
    advisory_warning::scan_file(rel_path, src, findings);
}

fn is_crate_integration_test_path(rel_path: &str) -> bool {
    // Matches `crates/<crate>/tests/**/*.rs`
    let mut parts = rel_path.split('/');
    matches!(
        (parts.next(), parts.next(), parts.next()),
        (Some("crates"), Some(_), Some("tests"))
    )
}

fn is_skipped_apps_binary_ext(ext: Option<&str>) -> bool {
    matches!(
        ext,
        Some(
            "png"
                | "jpg"
                | "jpeg"
                | "gif"
                | "webp"
                | "ico"
                | "woff"
                | "woff2"
                | "ttf"
                | "otf"
                | "wasm"
                | "br"
                | "gz"
                | "mp3"
                | "wav"
                | "ogg"
                | "mp4"
                | "webm"
                | "pdf"
                | "zip"
        )
    )
}

fn collect_files_sorted(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;

    let mut children: Vec<PathBuf> = Vec::new();
    for entry_res in entries {
        let entry =
            entry_res.map_err(|e| format!("failed reading entry in {}: {e}", dir.display()))?;
        children.push(entry.path());
    }
    children.sort();

    for path in children {
        let name = path.file_name().and_then(OsStr::to_str).unwrap_or_default();
        if matches!(
            name,
            ".git" | "target" | "node_modules" | ".svelte-kit" | "dist"
        ) {
            continue;
        }
        if path.is_dir() {
            collect_files_sorted(&path, out)?;
        } else if path.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

fn normalize_rel_path(root: &Path, full: &Path) -> String {
    let rel = full.strip_prefix(root).unwrap_or(full);
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}
