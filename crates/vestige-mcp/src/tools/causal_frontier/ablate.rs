use super::{
    Command, GuardAuthority, GuardDecision, GuardEvalRequest, MAX_ABLATE_HUNKS_CAP, Path, PathBuf,
    Stdio, Value, Write, git_cmd, git_stdout, json, validate_repo_dir,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AblationHunk {
    pub index: usize,
    pub file: String,
    pub header: String,
    pub patch: String,
}

pub fn split_unified_diff_into_hunks(diff: &str) -> Vec<AblationHunk> {
    let mut out = Vec::new();
    let mut file_header = String::new();
    let mut current_file = String::new();
    let mut current_hunk_header = String::new();
    let mut current_hunk_body = String::new();

    let flush = |out: &mut Vec<AblationHunk>,
                 file_header: &str,
                 current_file: &str,
                 hunk_header: &mut String,
                 hunk_body: &mut String| {
        if !hunk_header.is_empty() && !file_header.is_empty() {
            let mut patch = String::with_capacity(file_header.len() + hunk_body.len());
            patch.push_str(file_header);
            patch.push_str(hunk_body);
            let idx = out.len();
            out.push(AblationHunk {
                index: idx,
                file: current_file.to_string(),
                header: hunk_header.clone(),
                patch,
            });
            hunk_header.clear();
            hunk_body.clear();
        }
    };

    for line in diff.lines() {
        if line.starts_with("diff --git ") {
            flush(
                &mut out,
                &file_header,
                &current_file,
                &mut current_hunk_header,
                &mut current_hunk_body,
            );
            file_header.clear();
            current_file.clear();
            file_header.push_str(line);
            file_header.push('\n');
        } else if line.starts_with("@@ ") {
            flush(
                &mut out,
                &file_header,
                &current_file,
                &mut current_hunk_header,
                &mut current_hunk_body,
            );
            current_hunk_header = line.to_string();
            current_hunk_body.push_str(line);
            current_hunk_body.push('\n');
        } else if current_hunk_header.is_empty() {
            if let Some(rest) = line.strip_prefix("+++ b/") {
                current_file = rest.to_string();
            } else if current_file.is_empty()
                && let Some(rest) = line.strip_prefix("--- a/")
            {
                current_file = rest.to_string();
            }
            file_header.push_str(line);
            file_header.push('\n');
        } else {
            current_hunk_body.push_str(line);
            current_hunk_body.push('\n');
        }
    }
    flush(
        &mut out,
        &file_header,
        &current_file,
        &mut current_hunk_header,
        &mut current_hunk_body,
    );
    out
}

pub(super) struct WorktreeGuard {
    pub(super) repo: PathBuf,
    pub(super) worktree: PathBuf,
    pub(super) _tempdir: tempfile::TempDir,
}

impl WorktreeGuard {
    pub(super) fn create(repo: &Path, rev: &str) -> Result<Self, String> {
        let tempdir = tempfile::tempdir().map_err(|e| format!("tempdir failed: {e}"))?;
        let worktree = tempdir.path().join("wt");
        let wt_str = worktree
            .to_str()
            .ok_or_else(|| "non-UTF-8 worktree path".to_string())?;
        git_stdout(
            repo,
            &["worktree", "add", "--detach", "--quiet", wt_str, rev],
        )?;
        Ok(Self {
            repo: repo.to_path_buf(),
            worktree,
            _tempdir: tempdir,
        })
    }
}

impl Drop for WorktreeGuard {
    fn drop(&mut self) {
        if let Some(wt) = self.worktree.to_str() {
            let _ = git_cmd(&self.repo)
                .args(["worktree", "remove", "--force", wt])
                .output();
        }
    }
}

pub(super) fn verify_oracle_gate(cwd: &Path, oracle_cmd: &str) -> Result<(), String> {
    let gate_verdict = crate::native_gate::evaluate_gate_request(GuardEvalRequest {
        event: "PreToolUse".into(),
        runtime: "vestige-mcp-ablate".into(),
        tool_name: "Bash".into(),
        command: Some(oracle_cmd.to_string()),
        cwd: Some(cwd.display().to_string()),
        authority: GuardAuthority::Agent,
        ..Default::default()
    });
    if gate_verdict.decision != GuardDecision::Allow {
        let rule = gate_verdict.rule_id.unwrap_or_else(|| "OPERATOR".into());
        return Err(format!(
            "oracle_cmd blocked by Operator gate ({rule}): {}",
            gate_verdict.reason
        ));
    }
    Ok(())
}

pub(super) fn run_oracle(
    worktree: &Path,
    oracle_argv: &[String],
    per_run_timeout: std::time::Duration,
    global_deadline: std::time::Instant,
) -> Result<bool, String> {
    let outcome = super::super::git_native::run_sandboxed_oracle(
        worktree,
        oracle_argv,
        per_run_timeout,
        global_deadline,
    )?;
    if outcome.timed_out {
        return Err(format!(
            "sandboxed oracle {:?} timed out after {}ms",
            oracle_argv, outcome.elapsed_ms
        ));
    }
    Ok(outcome.passed)
}

/// Apply reverse patch purely in memory via byte-slice hunk rewriting first
/// (zero `git apply` subprocess), falling back to `git apply -R` only if needed.
pub(super) fn apply_reverse_patch_hunk(worktree: &Path, hunk: &AblationHunk) -> bool {
    let rel = super::super::git_native::unquote_git_c_path(&hunk.file);
    let target = worktree.join(&rel);
    if let Ok(content) = std::fs::read_to_string(&target)
        && let Ok(parsed) = super::super::git_native::parse_unified_hunks(&hunk.patch)
        && !parsed.is_empty()
        && let Ok(reverted) =
            super::super::git_native::apply_hunks_in_memory(&content, &parsed, true)
        && std::fs::write(&target, reverted).is_ok()
    {
        return true;
    }
    let Ok(mut child) = Command::new("git")
        .arg("-C")
        .arg(worktree)
        .args(["apply", "-R", "--whitespace=nowarn", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(hunk.patch.as_bytes());
    }
    child.wait().is_ok_and(|s| s.success())
}

pub async fn execute_ablate(args: Option<Value>) -> Result<Value, String> {
    let raw = args.unwrap_or_else(|| json!({}));
    let repo = validate_repo_dir(&raw)?;
    let commit_ref = raw
        .get("commit")
        .and_then(Value::as_str)
        .unwrap_or("HEAD")
        .trim()
        .to_string();
    let oracle_argv: Vec<String> = if let Some(arr) = raw
        .get("oracle_argv")
        .or_else(|| raw.get("oracleArgv"))
        .and_then(Value::as_array)
    {
        let parsed: Vec<String> = arr
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        if parsed.is_empty() {
            return Err("oracle_argv must be a non-empty array of strings".to_string());
        }
        parsed
    } else {
        let oracle_cmd = raw
            .get("oracle_cmd")
            .or_else(|| raw.get("oracleCmd"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                "causal_walk action='ablate' requires `oracle_argv` or `oracle_cmd` (direct executable + arguments, no shell metacharacters)"
                    .to_string()
            })?;
        super::super::git_native::parse_oracle_argv(oracle_cmd)?
    };
    let oracle_cmd = oracle_argv.join(" ");
    let per_run_timeout_secs = raw
        .get("timeout_secs")
        .or_else(|| raw.get("timeoutSecs"))
        .and_then(Value::as_u64)
        .unwrap_or(super::super::git_native::DEFAULT_ORACLE_TIMEOUT_SECS)
        .clamp(1, super::super::git_native::MAX_ORACLE_TIMEOUT_SECS);
    let per_run_timeout = std::time::Duration::from_secs(per_run_timeout_secs);
    let global_deadline = std::time::Instant::now()
        + std::time::Duration::from_secs(super::super::git_native::GLOBAL_ABLATE_BUDGET_SECS);
    let max_hunks = raw
        .get("max_hunks")
        .or_else(|| raw.get("maxHunks"))
        .and_then(Value::as_u64)
        .map_or(16, |n| {
            usize::try_from(n)
                .unwrap_or(usize::MAX)
                .clamp(1, MAX_ABLATE_HUNKS_CAP)
        });

    verify_oracle_gate(&repo, &oracle_cmd)?;

    tokio::task::spawn_blocking(move || {
        let target_sha = git_stdout(
            &repo,
            &["rev-parse", "--verify", "--end-of-options", &commit_ref],
        )?
        .trim()
        .to_ascii_lowercase();
        let Ok(parent_raw) = git_stdout(
            &repo,
            &[
                "rev-parse",
                "--verify",
                "--end-of-options",
                &format!("{target_sha}^"),
            ],
        ) else {
            return Ok(json!({
                "tool": "causal_walk",
                "action": "ablate",
                "status": "root_commit_unsupported",
                "code": "ROOT_COMMIT_NO_PARENT",
                "commit": target_sha,
                "joint_minimality_verified": false,
                "detail": "Target commit is a root commit with no parent; differential hunk ablation requires a parent commit.",
            }));
        };
        let parent_sha = parent_raw.trim().to_ascii_lowercase();
        let guard = WorktreeGuard::create(&repo, &parent_sha)?;

        // Step 1: Tautology / Self-Confirming Test Proof (oracle MUST FAIL on parent commit!).
        let parent_passes = run_oracle(&guard.worktree, &oracle_argv, per_run_timeout, global_deadline)?;
        if parent_passes {
            return Ok(json!({
                "tool": "causal_walk",
                "action": "ablate",
                "status": "rejected_tautology",
                "code": "TAUTOLOGICAL_SELF_CONFIRMING_TEST",
                "commit": target_sha,
                "parent": parent_sha,
                "tautology_check": "failed",
                "detail": "oracle_cmd ALREADY PASSED on parent commit (before the fix). This is a self-confirming test and proves zero causal effect for the commit.",
            }));
        }

        // Step 2: Target commit MUST PASS oracle_cmd.
        git_stdout(&guard.worktree, &["checkout", "--quiet", "--force", &target_sha])?;
        let target_passes = run_oracle(&guard.worktree, &oracle_argv, per_run_timeout, global_deadline)?;
        if !target_passes {
            return Ok(json!({
                "tool": "causal_walk",
                "action": "ablate",
                "status": "target_failed",
                "code": "TARGET_NOT_GREEN",
                "commit": target_sha,
                "parent": parent_sha,
                "tautology_check": "passed",
                "detail": "oracle_cmd failed on target commit; cannot ablate a non-passing fix.",
            }));
        }

        let diff = git_stdout(
            &repo,
            &[
                "diff",
                "--no-ext-diff",
                "--no-color",
                "--unified=3",
                &parent_sha,
                &target_sha,
            ],
        )?;
        let hunks = split_unified_diff_into_hunks(&diff);
        if hunks.is_empty() {
            return Ok(json!({
                "tool": "causal_walk",
                "action": "ablate",
                "status": "no_text_hunks",
                "code": "NO_TEXT_DIFF_HUNKS",
                "commit": target_sha,
                "parent": parent_sha,
                "total_hunks": 0,
                "necessary_hunks": [],
                "superstitious_hunks": [],
                "coupled_hunks": [],
                "joint_minimality_verified": false,
                "detail": "Diff between parent and target produced zero text hunks (binary, mode-only, or pure rename); joint minimality cannot be claimed.",
            }));
        }
        let truncated_hunks = hunks.len() > max_hunks;
        let tested_hunks: Vec<&AblationHunk> = hunks.iter().take(max_hunks).collect();

        let mut necessary = Vec::new();
        let mut superstitious = Vec::new();
        let mut coupled = Vec::new();

        for hunk in &tested_hunks {
            let _ = git_stdout(
                &guard.worktree,
                &["checkout", "--quiet", "--force", &target_sha],
            );
            let _ = git_stdout(&guard.worktree, &["clean", "-fdq"]);
            if !apply_reverse_patch_hunk(&guard.worktree, hunk) {
                coupled.push(*hunk);
                continue;
            }
            let still_passes =
                run_oracle(&guard.worktree, &oracle_argv, per_run_timeout, global_deadline)?;
            if still_passes {
                superstitious.push(*hunk);
            } else {
                necessary.push(*hunk);
            }
        }

        let (joint_minimality_verified, interacting_hunk_warning) = if superstitious.is_empty() {
            (true, false)
        } else {
            let _ = git_stdout(
                &guard.worktree,
                &["checkout", "--quiet", "--force", &target_sha],
            );
            let _ = git_stdout(&guard.worktree, &["clean", "-fdq"]);
            let all_applied = superstitious
                .iter()
                .all(|h| apply_reverse_patch_hunk(&guard.worktree, h));
            if all_applied {
                let joint_passes =
                    run_oracle(&guard.worktree, &oracle_argv, per_run_timeout, global_deadline)?;
                (joint_passes, !joint_passes)
            } else {
                (false, true)
            }
        };

        let digest_input = format!(
            "ablate:{parent_sha}->{target_sha}:nec={}:sup={}:coup={}:joint={joint_minimality_verified}",
            necessary.len(),
            superstitious.len(),
            coupled.len()
        );
        let proof_digest = blake3::hash(digest_input.as_bytes()).to_hex().to_string();

        let hunk_json = |h: &&AblationHunk, verdict: &str| {
            json!({
                "index": h.index,
                "file": h.file,
                "header": h.header,
                "verdict": verdict,
            })
        };

        Ok(json!({
            "tool": "causal_walk",
            "action": "ablate",
            "status": "completed",
            "commit": target_sha,
            "parent": parent_sha,
            "tautology_check": "passed",
            "total_hunks": hunks.len(),
            "tested_hunks": tested_hunks.len(),
            "truncated": truncated_hunks,
            "necessary_hunks": necessary.iter().map(|h| hunk_json(h, "NECESSARY_CAUSE")).collect::<Vec<_>>(),
            "superstitious_hunks": superstitious.iter().map(|h| hunk_json(h, "SUPERSTITIOUS_NOISE")).collect::<Vec<_>>(),
            "coupled_hunks": coupled.iter().map(|h| hunk_json(h, "COUPLED_HUNK")).collect::<Vec<_>>(),
            "joint_minimality_verified": joint_minimality_verified,
            "interacting_hunk_warning": interacting_hunk_warning,
            "proof_digest_blake3": proof_digest,
            "note": "Halpern-Pearl counterfactual hunk ablation in an isolated temporary git worktree: verified oracle RED on parent, GREEN on target, and leave-one-hunk-out necessity per hunk.",
        }))
    })
    .await
    .map_err(|e| format!("ablate task failed: {e}"))?
}
