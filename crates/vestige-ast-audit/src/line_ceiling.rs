//! CI Gate: Enforce 600-line hard ceiling on new or modified logic `.rs` files.
//!
//! Pure-Rust replacement for `scripts/check-logic-line-ceiling.py`.
//! Sweet spot is 250-450 lines; 600 lines is the hard ceiling so coding agents
//! can read every logic file in one clean tool call with zero truncation.

use std::fs;
use std::path::Path;
use std::process::Command;

pub const HARD_CEILING: usize = 600;
pub const SWEET_SPOT_MAX: usize = 450;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineCeilingViolation {
    pub file: String,
    pub lines: usize,
    pub prev_lines: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineCeilingWarning {
    pub file: String,
    pub lines: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineCeilingReport {
    pub checked_files: usize,
    pub warnings: Vec<LineCeilingWarning>,
    pub violations: Vec<LineCeilingViolation>,
}

pub fn is_excluded(rel: &str) -> bool {
    let norm = rel.replace('\\', "/");
    let parts: Vec<&str> = norm.split('/').collect();
    let Some(&name) = parts.last() else {
        return true;
    };
    if !Path::new(name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("rs"))
    {
        return true;
    }
    let dir_parts = parts
        .get(..parts.len().saturating_sub(1))
        .unwrap_or_default();
    if dir_parts
        .iter()
        .any(|seg| matches!(*seg, "tests" | "benches" | "examples" | "target"))
    {
        return true;
    }
    matches!(name, "tests.rs" | "constants.rs")
        || name.ends_with("_test.rs")
        || name.ends_with("_tests.rs")
}

pub fn check_line_ceiling(
    workspace_root: &Path,
    base_ref: &str,
    all_new_only: bool,
) -> Result<LineCeilingReport, String> {
    let out = Command::new("git")
        .current_dir(workspace_root)
        .args(["diff", "--name-only", "--diff-filter=ACMR", base_ref])
        .output()
        .map_err(|e| format!("failed to spawn git diff: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("git diff failed: {}", stderr.trim()));
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let files: Vec<String> = stdout
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !is_excluded(s))
        .map(str::to_string)
        .collect();

    let mut violations = Vec::new();
    let mut warnings = Vec::new();

    for rel in &files {
        let full = workspace_root.join(rel);
        if !full.is_file() {
            continue;
        }
        let Ok(content) = fs::read_to_string(&full) else {
            continue;
        };
        let lines = content.lines().count();
        if lines > HARD_CEILING {
            let prev_lines = previous_line_count(workspace_root, base_ref, rel);
            if all_new_only
                && let Some(prev) = prev_lines
                && (prev > HARD_CEILING || lines <= prev)
            {
                warnings.push(LineCeilingWarning {
                    file: rel.clone(),
                    lines,
                });
                continue;
            }
            violations.push(LineCeilingViolation {
                file: rel.clone(),
                lines,
                prev_lines,
            });
        } else if lines > SWEET_SPOT_MAX {
            warnings.push(LineCeilingWarning {
                file: rel.clone(),
                lines,
            });
        }
    }

    Ok(LineCeilingReport {
        checked_files: files.len(),
        warnings,
        violations,
    })
}

fn previous_line_count(workspace_root: &Path, base_ref: &str, rel: &str) -> Option<usize> {
    let spec = format!("{base_ref}:{rel}");
    let out = Command::new("git")
        .current_dir(workspace_root)
        .args(["show", &spec])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    Some(text.lines().count())
}
