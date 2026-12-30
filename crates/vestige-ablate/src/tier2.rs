//! Tier 2 detached sibling shadow-worktree TRIM + coverage-gated hunk ablation.
//! Never runs `git stash`, `git checkout --`, `git restore`, `git add -A`, or `git write-tree`
//! against the user's checkout.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::atomic::{atomic_write_file_safe, blake3_hex, sha256_hex};

pub const DEFAULT_ORACLE_TIMEOUT_SECS: u64 = 30;
pub const DEFAULT_TOTAL_BUDGET_SECS: u64 = 90;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OracleRun {
    pub exit_code: Option<i32>,
    pub pass_count: usize,
    pub output_sha256: String,
    pub duration_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tier2Outcome {
    pub status: String,
    pub shadow_worktree: Option<String>,
    pub baseline_runs: Vec<OracleRun>,
    pub protected_uncovered_lines: Vec<usize>,
    pub pruned_hunk_ids: Vec<String>,
    pub proposal_path: Option<String>,
}

pub fn shadow_worktree_path(repo_root: &Path) -> PathBuf {
    let hash = blake3_hex(repo_root.to_string_lossy().as_bytes());
    let short = hash.get(..8).unwrap_or("repo");
    let parent = repo_root.parent().unwrap_or(repo_root);
    parent.join(format!(".vestige-wt-{short}"))
}

pub fn ensure_shadow_worktree(repo_root: &Path) -> Result<PathBuf, String> {
    let wt = shadow_worktree_path(repo_root);
    if wt.join(".git").exists() {
        let _ = Command::new("git")
            .arg("-C")
            .arg(&wt)
            .args(["reset", "--hard", "HEAD"])
            .output(); // SILENT-OK: best-effort reset before reusing shadow worktree
        let _ = Command::new("git")
            .arg("-C")
            .arg(&wt)
            .args(["clean", "-fd"])
            .output(); // SILENT-OK: best-effort clean before reusing shadow worktree
        return Ok(wt);
    }
    let out = Command::new("git")
        .args(["-C"])
        .arg(repo_root)
        .args(["-c", "core.longpaths=true", "worktree", "add", "--detach"])
        .arg(&wt)
        .arg("HEAD")
        .output()
        .map_err(|e| format!("git worktree add failed to spawn: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "git worktree add failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(wt)
}

pub fn parse_pass_count(stdout_stderr: &str) -> usize {
    let mut total = 0usize;
    for line in stdout_stderr.lines() {
        let lower = line.to_ascii_lowercase();
        if let Some(pos) = lower.find(" passed") {
            let before = lower.get(..pos).unwrap_or("");
            if let Some(num) = before
                .split(|c: char| !c.is_ascii_digit())
                .rfind(|s| !s.is_empty())
                && let Ok(n) = num.parse::<usize>()
                && n > 0
            {
                total = total.saturating_add(n);
            }
        }
    }
    total
}

pub fn parse_lcov_uncovered_lines(lcov: &str, target_rel: &str) -> BTreeSet<usize> {
    let mut uncovered = BTreeSet::new();
    let target_norm = target_rel.replace('\\', "/");
    let mut in_file = false;
    for line in lcov.lines() {
        if let Some(sf) = line.strip_prefix("SF:") {
            let norm = sf.trim().replace('\\', "/");
            in_file = norm.ends_with(&target_norm) || norm == target_norm;
        } else if line == "end_of_record" {
            in_file = false;
        } else if in_file
            && let Some(da) = line.strip_prefix("DA:")
            && let Some((ln_s, hits_s)) = da.split_once(',')
            && let (Ok(ln), Ok(hits)) = (ln_s.trim().parse::<usize>(), hits_s.trim().parse::<u64>())
            && hits == 0
        {
            uncovered.insert(ln);
        }
    }
    uncovered
}

pub fn is_hunk_coverage_protected(range: (usize, usize), uncovered: &BTreeSet<usize>) -> bool {
    (range.0..=range.1).any(|ln| uncovered.contains(&ln))
}

pub fn run_oracle_once(
    wt: &Path,
    program: &str,
    args: &[String],
    timeout_secs: u64,
) -> Result<OracleRun, String> {
    let t0 = Instant::now();
    let target_dir = wt.join(".vestige-target");
    let build_dir = wt.join(".vestige-build");
    let mut child = Command::new(program)
        .args(args)
        .current_dir(wt)
        .env("CARGO_TARGET_DIR", &target_dir)
        .env("CARGO_BUILD_BUILD_DIR", &build_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn oracle `{program}` failed: {e}"))?;
    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();
    let out_t = std::thread::spawn(move || {
        use std::io::Read;
        let mut buf = Vec::new();
        if let Some(ref mut s) = stdout {
            let _ = s.read_to_end(&mut buf); // SILENT-OK: capture oracle stdout on background thread
        }
        buf
    });
    let err_t = std::thread::spawn(move || {
        use std::io::Read;
        let mut buf = Vec::new();
        if let Some(ref mut s) = stderr {
            let _ = s.read_to_end(&mut buf); // SILENT-OK: capture oracle stderr on background thread
        }
        buf
    });
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill(); // SILENT-OK: timeout abort
                let _ = child.wait(); // SILENT-OK: reap timed-out oracle
                let _ = out_t.join(); // SILENT-OK: join stdout reader
                let _ = err_t.join(); // SILENT-OK: join stderr reader
                return Err(format!(
                    "oracle `{program}` timed out after {timeout_secs}s"
                ));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(25)),
            Err(e) => {
                let _ = out_t.join(); // SILENT-OK: join stdout reader
                let _ = err_t.join(); // SILENT-OK: join stderr reader
                return Err(format!("oracle wait failed: {e}"));
            }
        }
    };
    let out_bytes = out_t.join().unwrap_or_default(); // SILENT-OK: reader panic treated as empty stdout
    let err_bytes = err_t.join().unwrap_or_default(); // SILENT-OK: reader panic treated as empty stderr
    let mut combined = String::from_utf8_lossy(&out_bytes).to_string();
    combined.push_str(&String::from_utf8_lossy(&err_bytes));
    let pass_count = parse_pass_count(&combined);
    Ok(OracleRun {
        exit_code: status.code(),
        pass_count,
        output_sha256: sha256_hex(combined.as_bytes()),
        duration_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(0),
    })
}

/// Runs the DRA Appendix G.1 repeatability gate: requires 2 consecutive exit 0 runs
/// with identical non-zero passing test counts.
pub fn run_repeatability_gate(
    wt: &Path,
    program: &str,
    args: &[String],
    timeout_secs: u64,
) -> Result<(Vec<OracleRun>, bool), String> {
    let r1 = run_oracle_once(wt, program, args, timeout_secs)?;
    let r2 = run_oracle_once(wt, program, args, timeout_secs)?;
    let reliable = r1.exit_code == Some(0)
        && r2.exit_code == Some(0)
        && r1.pass_count > 0
        && r1.pass_count == r2.pass_count;
    Ok((vec![r1, r2], reliable))
}

#[derive(Clone, Debug)]
pub struct Tier2Candidate {
    pub hunk_id: String,
    pub rel_path: String,
    pub line_range: (usize, usize),
    pub reverted_source: String,
}

/// Executes shadow-worktree TRIM + coverage-gated hunk ablation.
pub fn run_tier2_ablation(
    repo_root: &Path,
    program: &str,
    args: &[String],
    lcov_content: Option<&str>,
    candidates: &[Tier2Candidate],
    proposal_rel_path: &Path,
) -> Result<Tier2Outcome, String> {
    let total_deadline = Instant::now() + Duration::from_secs(DEFAULT_TOTAL_BUDGET_SECS);
    let wt = ensure_shadow_worktree(repo_root)?;
    let (baseline_runs, reliable) =
        run_repeatability_gate(&wt, program, args, DEFAULT_ORACLE_TIMEOUT_SECS)?;
    if !reliable {
        return Ok(Tier2Outcome {
            status: "skipped_unreliable_oracle".to_string(),
            shadow_worktree: Some(wt.display().to_string()),
            baseline_runs,
            protected_uncovered_lines: Vec::new(),
            pruned_hunk_ids: Vec::new(),
            proposal_path: None,
        });
    }
    let baseline_pass = baseline_runs.first().map_or(0, |r| r.pass_count);
    let mut protected_uncovered = Vec::new();
    let mut pruned = Vec::new();
    let mut remaining_code_hunks = candidates.len();
    let mut proposal_patch = String::new();

    for cand in candidates.iter().rev() {
        if Instant::now() >= total_deadline || remaining_code_hunks <= 1 {
            break;
        }
        if let Some(lcov) = lcov_content {
            let uncov = parse_lcov_uncovered_lines(lcov, &cand.rel_path);
            if is_hunk_coverage_protected(cand.line_range, &uncov) {
                protected_uncovered.extend(uncov.into_iter().take(8));
                continue;
            }
        }
        let target = crate::ledger::ensure_contained_path(&wt, &cand.rel_path)?;
        let Ok(prev_bytes) = fs::read(&target) else {
            continue;
        };
        let prev_text = String::from_utf8_lossy(&prev_bytes).to_string();
        if atomic_write_file_safe(&target, cand.reverted_source.as_bytes()).is_err() {
            continue;
        }
        match run_oracle_once(&wt, program, args, DEFAULT_ORACLE_TIMEOUT_SECS) {
            Ok(run) if run.exit_code == Some(0) && run.pass_count == baseline_pass => {
                proposal_patch
                    .push_str(&diffy::create_patch(&prev_text, &cand.reverted_source).to_string());
                pruned.push(cand.hunk_id.clone());
                remaining_code_hunks = remaining_code_hunks.saturating_sub(1);
            }
            _ => {
                let _ = atomic_write_file_safe(&target, &prev_bytes); // SILENT-OK: rollback rejected hunk inside disposable shadow worktree
            }
        }
    }

    let proposal_out = if proposal_patch.is_empty() {
        None
    } else {
        let proposal_target = if proposal_rel_path.is_absolute() {
            let root_canon = dunce::canonicalize(repo_root)
                .map_err(|e| format!("canonicalize repo root failed: {e}"))?;
            let rel = proposal_rel_path.strip_prefix(repo_root).map_err(|_| {
                format!(
                    "refusing proposal path outside repo root: `{}`",
                    proposal_rel_path.display()
                )
            })?;
            crate::ledger::ensure_contained_path(&root_canon, &rel.to_string_lossy())?
        } else {
            crate::ledger::ensure_contained_path(repo_root, &proposal_rel_path.to_string_lossy())?
        };
        atomic_write_file_safe(&proposal_target, proposal_patch.as_bytes())?;
        Some(proposal_target.display().to_string())
    };
    Ok(Tier2Outcome {
        status: "completed".to_string(),
        shadow_worktree: Some(wt.display().to_string()),
        baseline_runs,
        protected_uncovered_lines: protected_uncovered,
        pruned_hunk_ids: pruned,
        proposal_path: proposal_out,
    })
}
