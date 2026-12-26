//! Vestige Deterministic GitHub Bot Fleet Engines (Shield, Bisector, Hygiene).

use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::walk_verify::biscepter::{
    CommitRiskSignals, score_commit_prior_q16, simulate_uniform_probes, simulate_weighted_probes,
    weighted_median_pivot,
};

fn git_stdout(repo: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args([
            "-c",
            "core.fsmonitor=false",
            "-c",
            "color.ui=false",
            "-c",
            "diff.external=",
        ])
        .args(args)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("failed to run git {args:?}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn jstr<'a>(v: &'a Value, k: &str, def: &'a str) -> &'a str {
    v.get(k).and_then(Value::as_str).unwrap_or(def)
}

fn ju64(v: &Value, k: &str, def: u64) -> u64 {
    v.get(k).and_then(Value::as_u64).unwrap_or(def)
}

fn prefix(s: &str, n: usize) -> &str {
    s.get(..n).unwrap_or(s)
}

pub use crate::unicode_firewall::{ConcealmentHit, scan_concealed_unicode};

#[path = "bot_fleet/hygiene.rs"]
mod hygiene;
#[path = "bot_fleet/shield.rs"]
mod shield;
pub use hygiene::*;
pub use shield::*;

fn is_biba_high_integrity_path(path: &str) -> bool {
    const EXACT_OR_PREFIX: &[&str] = &[
        ".github/workflows/",
        ".git/hooks/",
        "AGENTS.md",
        "CLAUDE.md",
        ".cursorrules",
        ".clinerules",
        "rust-toolchain.toml",
        "clippy.toml",
        "deny.toml",
        "Cargo.toml",
        "agents/",
        "scripts/hardcode_scan.sh",
        "scripts/hardcode_scan_selftest.sh",
        "scripts/quality_gate.sh",
        "scripts/quality_gate_nightly.sh",
    ];
    let norm = path.replace('\\', "/");
    EXACT_OR_PREFIX
        .iter()
        .any(|p| norm == *p || norm.starts_with(p) || norm.ends_with(&format!("/{p}")))
}

pub fn scan_rust_iron_wall_alerts(line: &str) -> Vec<(&'static str, &'static str)> {
    let t = line.trim();
    if t.is_empty() || t.starts_with("//") || t.starts_with("/*") || t.starts_with('*') {
        return Vec::new();
    }
    let mut alerts = Vec::new();
    if (t.contains("#[allow(") || t.contains("#![allow("))
        && (t.contains("clippy::all") || t.contains("allow(warnings)") || !t.contains("reason"))
    {
        alerts.push((
            "VST-RS-ALLOW-001",
            "Suppression attribute without `reason = \"...\"` or blanket `allow(clippy::all)`/`allow(warnings)` weakens the Iron Wall.",
        ));
    }
    if t.contains("todo!()") || t.contains("unimplemented!()") {
        alerts.push((
            "VST-RS-STUB-001",
            "Incomplete stub macro (`todo!()`/`unimplemented!()`) panics at runtime.",
        ));
    }
    if t.contains("std::mem::forget(")
        || (t.contains("unsafe {") && !t.to_ascii_uppercase().contains("// SAFETY:"))
    {
        alerts.push((
            "VST-RS-UNSAFE-001",
            "Undocumented `unsafe` block or `std::mem::forget(...)` detected; document invariant with `// SAFETY:` or use `ManuallyDrop`.",
        ));
    }
    if (t.contains(".sort_by(") || t.contains(".sort_unstable_by("))
        && t.contains("partial_cmp")
        && !t.contains("total_cmp")
    {
        alerts.push((
            "VST-RS-SORT-001",
            "Float sort comparator using `partial_cmp` can panic on NaN; use `f64::total_cmp` / `f32::total_cmp`.",
        ));
    }
    if t.contains(".unwrap()") && !t.contains("//") && !t.starts_with("#[test") {
        alerts.push((
            "VST-RS-UNWRAP-001",
            "Unchecked `.unwrap()` in added Rust code can panic in production; propagate error or document invariant.",
        ));
    }
    alerts
}

pub fn scan_unsafe_rust_utf8_slices(line: &str) -> Vec<String> {
    const SAFE_HINTS: &[&str] = &[
        "floor_char_boundary",
        "ceil_char_boundary",
        "is_char_boundary",
        ".as_bytes()",
        ".into_bytes()",
        ".bytes()",
    ];
    const SAFE_LEAVES: &[&str] = &[
        "byte", "buf", "digest", "hex", "hash", "sha", "vec", "arr", "slice", "turns", "sess",
        "items", "args", "ids",
    ];
    let trimmed = line.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("//")
        || trimmed.starts_with("/*")
        || trimmed.starts_with('*')
        || SAFE_HINTS.iter().any(|h| trimmed.contains(h))
    {
        return Vec::new();
    }

    let bytes = trimmed.as_bytes();
    let mut findings = Vec::new();
    let mut i = 0usize;
    while let Some(&byte_i) = bytes.get(i) {
        if byte_i == b'&' {
            let start = i + 1;
            let mut j = start;
            while let Some(&byte_j) = bytes.get(j)
                && (byte_j.is_ascii_alphanumeric() || byte_j == b'_' || byte_j == b'.')
            {
                j += 1;
            }
            if j > start
                && bytes.get(j).copied() == Some(b'[')
                && let Some(expr) = trimmed.get(start..j)
                && let Some(after_open) = trimmed.get(j + 1..)
                && let Some(close_rel) = after_open.find(']')
                && let Some(inner_raw) = after_open.get(..close_rel)
            {
                let ident_leaf = expr.rsplit('.').next().unwrap_or(expr).to_ascii_lowercase();
                let inner = inner_raw.trim();
                if !SAFE_LEAVES.iter().any(|s| ident_leaf.contains(s)) && inner.contains("..") {
                    let is_len_sub = inner.contains(".len()")
                        && (inner.contains('-') || inner.contains("saturating_sub"));
                    let has_byte_bound =
                        inner
                            .split("..")
                            .filter(|part| !part.is_empty())
                            .any(|part| {
                                let p = part.trim().trim_start_matches('=');
                                p.parse::<usize>().is_ok_and(|n| n >= 4) || p.contains(".min(")
                            });
                    if is_len_sub || has_byte_bound {
                        findings.push(format!("&{expr}[{inner}]"));
                    }
                }
                i = j + 1 + close_rel + 1;
                continue;
            }
        }
        i += 1;
    }
    findings
}

pub fn scan_python_mutable_defaults(line: &str) -> Option<&'static str> {
    let t = line.trim();
    ((t.starts_with("def ") || t.starts_with("async def "))
        && (t.contains("=[]") || t.contains("= []") || t.contains("={}") || t.contains("= {}")))
    .then_some("Python mutable default argument (`=[]` / `={}`) shares state across calls; default to `None`.")
}

pub fn scan_typescript_unsafe_bypasses(line: &str) -> Option<&'static str> {
    let t = line.trim();
    if t.contains("@ts-ignore") || t.contains("@ts-nocheck") {
        Some(
            "TypeScript compiler suppression (`@ts-ignore`/`@ts-nocheck`) hides type errors; use explicit types or `@ts-expect-error` with rationale.",
        )
    } else if !t.starts_with("//") && t.contains(" as any") {
        Some(
            "Unsafe TypeScript cast (`as any`) disables static type checking; narrow with `unknown` or a type guard.",
        )
    } else {
        None
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ShieldReport {
    pub base_sha: String,
    pub head_sha: String,
    pub files_scanned: usize,
    pub added_lines_scanned: usize,
    pub blocked: bool,
    pub unicode_findings: Vec<Value>,
    pub secret_findings: Vec<Value>,
    pub utf8_slice_alerts: Vec<Value>,
    pub language_rule_alerts: Vec<Value>,
    pub biba_touches: Vec<String>,
    pub proof_digest_blake3: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct BisectPlanCandidate {
    pub index_oldest_first: usize,
    pub sha: String,
    pub author: String,
    pub subject: String,
    pub prior_weight_q16: u64,
    pub touches_failing_anchor: bool,
    pub oscillation_neighbor: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct BisectPlanReport {
    pub good_sha: String,
    pub bad_sha: String,
    pub total_commits: usize,
    pub recommended_pivot: Option<BisectPlanCandidate>,
    pub top_suspects: Vec<BisectPlanCandidate>,
    pub expected_biscepter_probes_top1: usize,
    pub uniform_bisect_probes_top1: usize,
    pub proof_digest_blake3: String,
}

pub fn run_bisect_plan(
    repo: &Path,
    good: &str,
    bad: &str,
    failing_files: &[String],
) -> Result<BisectPlanReport, String> {
    if !repo.is_dir() {
        return Err(format!("repo '{}' is not a directory", repo.display()));
    }
    let good_sha = git_stdout(repo, &["rev-parse", good])?
        .trim()
        .to_ascii_lowercase();
    let bad_sha = git_stdout(repo, &["rev-parse", bad])?
        .trim()
        .to_ascii_lowercase();
    let range = format!("{good_sha}..{bad_sha}");
    let shas: Vec<String> = git_stdout(repo, &["rev-list", "--reverse", "--no-merges", &range])?
        .lines()
        .map(str::trim)
        .filter(|s| s.len() == 40)
        .map(str::to_ascii_lowercase)
        .collect();
    let norm_failing: Vec<String> = failing_files
        .iter()
        .map(|f| {
            f.trim()
                .replace('\\', "/")
                .trim_start_matches("./")
                .to_string()
        })
        .filter(|f| !f.is_empty())
        .collect();

    let total = shas.len();
    let mut candidates = Vec::with_capacity(total);
    let mut weights = Vec::with_capacity(total);

    for (idx, sha) in shas.iter().enumerate() {
        let meta = git_stdout(repo, &["show", "-s", "--format=%an\t%s", sha]).unwrap_or_default();
        let (author, subject) = meta.trim().split_once('\t').map_or_else(
            || ("unknown".to_string(), String::new()),
            |(a, s)| (a.to_string(), s.to_string()),
        );
        let touched_files: Vec<String> = git_stdout(
            repo,
            &["diff-tree", "--no-commit-id", "--name-only", "-r", sha],
        )
        .unwrap_or_default()
        .lines()
        .map(|l| l.trim().replace('\\', "/"))
        .filter(|l| !l.is_empty())
        .collect();
        let touches_failing_anchor = !norm_failing.is_empty()
            && touched_files.iter().any(|tf| {
                norm_failing
                    .iter()
                    .any(|ff| tf == ff || tf.ends_with(&format!("/{ff}")))
            });
        let lower_subj = subject.to_ascii_lowercase();
        let oscillation_neighbor = lower_subj.starts_with("revert ")
            || lower_subj.contains("fix(")
            || lower_subj.starts_with("fix:");
        let w = score_commit_prior_q16(&CommitRiskSignals {
            age_from_bad: total.saturating_sub(1).saturating_sub(idx),
            touches_failing_anchor,
            unwitnessed: git_stdout(
                repo,
                &["notes", "--ref=refs/notes/vestige-proof", "show", sha],
            )
            .is_err(),
            oscillation_neighbor,
            bad_outcomes: 0,
            good_outcomes: 0,
        });
        weights.push(w);
        candidates.push(BisectPlanCandidate {
            index_oldest_first: idx,
            sha: sha.clone(),
            author,
            subject,
            prior_weight_q16: w,
            touches_failing_anchor,
            oscillation_neighbor,
        });
    }

    let pivot_idx = weighted_median_pivot(&weights);
    let recommended_pivot = pivot_idx.and_then(|i| candidates.get(i).cloned());
    let mut ranked = candidates;
    ranked.sort_by(|a, b| {
        b.prior_weight_q16
            .cmp(&a.prior_weight_q16)
            .then(b.index_oldest_first.cmp(&a.index_oldest_first))
    });
    ranked.truncate(10);

    let top1_idx = ranked.first().map_or(0, |c| c.index_oldest_first);
    let expected_biscepter_probes_top1 = simulate_weighted_probes(&weights, top1_idx);
    let uniform_bisect_probes_top1 = simulate_uniform_probes(total, top1_idx);
    let digest_input = format!(
        "bisect-plan:{good_sha}..{bad_sha}:n={total}:pivot={}:probes={expected_biscepter_probes_top1}/{uniform_bisect_probes_top1}",
        pivot_idx.unwrap_or(0)
    );
    Ok(BisectPlanReport {
        good_sha,
        bad_sha,
        total_commits: total,
        recommended_pivot,
        top_suspects: ranked,
        expected_biscepter_probes_top1,
        uniform_bisect_probes_top1,
        proof_digest_blake3: blake3::hash(digest_input.as_bytes()).to_hex().to_string(),
    })
}
