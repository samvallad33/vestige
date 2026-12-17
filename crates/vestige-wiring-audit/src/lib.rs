//! `vestige-wiring-audit`: Gate 2 Zero-Island & Zero-Fake-Wiring Referee.
//!
//! Enforces:
//! - **WIRE-001**: Zero forbidden network clients (`reqwest`, `ureq`, `curl`, `surf`) as
//!   non-optional or default-enabled production dependencies in local kernel crates.
//! - **WIRE-002**: Strata-only storage law across all `crates/**/Cargo.toml`.
//! - **WIRE-003**: Zero fake no-op self-loops (`push_frame` + `let _ = ...pop_frame()`,
//!   discarded `let _ = ...is_satisfiable(...)`, literal-zero `CognitiveSuiteInput` placeholders
//!   in production `src/`, and resurrected legacy deleted packages/hooks).

mod lexer;
mod rust_wiring;
mod toml_audit;

use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

const RETIRED_CUTOVER_PATHS: &[&str] = &[
    "packages/vestige-init",
    "packages/vestige-guard",
    "hooks/sanhedrin-local.py",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum WiringRule {
    Wire001ForbiddenNetworkClient,
    Wire002StrataOnlyStorage,
    Wire003FakeNoOpWiring,
}

impl WiringRule {
    pub const fn code(self) -> &'static str {
        match self {
            Self::Wire001ForbiddenNetworkClient => "WIRE-001",
            Self::Wire002StrataOnlyStorage => "WIRE-002",
            Self::Wire003FakeNoOpWiring => "WIRE-003",
        }
    }
}

impl fmt::Display for WiringRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Finding {
    pub file: String,
    pub line: usize,
    pub rule: WiringRule,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WiringAuditOptions {
    /// Enforce deletion of retired legacy cutover packages/hooks (default: `true`).
    pub enforce_cutover: bool,
}

impl Default for WiringAuditOptions {
    fn default() -> Self {
        Self {
            enforce_cutover: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WiringAuditReport {
    pub scanned_manifests: usize,
    pub scanned_sources: usize,
    pub findings: Vec<Finding>,
}

impl WiringAuditReport {
    pub fn is_clean(&self) -> bool {
        self.findings.is_empty()
    }
}

/// Audits `workspace_root` with strict default enforcement (`enforce_cutover: true`).
pub fn audit_workspace(workspace_root: &Path) -> Result<WiringAuditReport, String> {
    audit_workspace_with_options(workspace_root, WiringAuditOptions::default())
}

/// Audits `workspace_root` using custom [`WiringAuditOptions`].
pub fn audit_workspace_with_options(
    workspace_root: &Path,
    options: WiringAuditOptions,
) -> Result<WiringAuditReport, String> {
    if !workspace_root.exists() {
        return Err(format!(
            "workspace root does not exist: {}",
            workspace_root.display()
        ));
    }

    let mut findings = Vec::new();
    let mut scanned_manifests = 0usize;
    let mut scanned_sources = 0usize;

    let crates_dir = workspace_root.join("crates");
    if crates_dir.exists() {
        let mut files = Vec::new();
        collect_files_sorted(&crates_dir, &mut files)?;

        for path in &files {
            let rel = normalize_rel_path(workspace_root, path);
            let file_name = path.file_name().and_then(OsStr::to_str).unwrap_or_default();
            let ext = path.extension().and_then(OsStr::to_str);

            if file_name == "Cargo.toml" {
                let src = fs::read_to_string(path)
                    .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
                scanned_manifests = scanned_manifests.saturating_add(1);
                toml_audit::audit_cargo_manifest(&rel, &src, &mut findings);
            } else if ext == Some("rs") && is_crate_production_src_path(&rel) {
                let src = fs::read_to_string(path)
                    .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
                scanned_sources = scanned_sources.saturating_add(1);
                rust_wiring::audit_rust_production_source(&rel, &src, &mut findings);
            }
        }
    }

    if options.enforce_cutover {
        for retired_rel in RETIRED_CUTOVER_PATHS {
            let candidate = workspace_root.join(retired_rel);
            if candidate.exists() {
                findings.push(Finding {
                    file: (*retired_rel).to_string(),
                    line: 1,
                    rule: WiringRule::Wire003FakeNoOpWiring,
                    detail: format!(
                        "legacy deleted cutover path '{retired_rel}' still exists in workspace"
                    ),
                });
            }
        }
    }

    findings.sort();
    findings.dedup();

    Ok(WiringAuditReport {
        scanned_manifests,
        scanned_sources,
        findings,
    })
}

fn is_crate_production_src_path(rel_path: &str) -> bool {
    // Matches `crates/<crate>/src/**/*.rs`
    let mut parts = rel_path.split('/');
    matches!(
        (parts.next(), parts.next(), parts.next()),
        (Some("crates"), Some(_), Some("src"))
    )
}

fn collect_files_sorted(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory {}: {e}", dir.display()))?;
    let mut children = Vec::new();
    for entry_res in entries {
        let entry =
            entry_res.map_err(|e| format!("failed reading entry in {}: {e}", dir.display()))?;
        children.push(entry.path());
    }
    children.sort();

    for path in children {
        let name = path.file_name().and_then(OsStr::to_str).unwrap_or_default();
        if matches!(name, ".git" | "target" | "node_modules") {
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
