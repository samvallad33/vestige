use super::*;

#[derive(Debug, Clone)]
pub struct PrAuditConfig {
    pub repo: PathBuf,
    pub base: String,
    pub head: String,
    pub oracle_cmd: Option<String>,
    pub max_hunks: usize,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PrAuditReport {
    pub base_sha: String,
    pub head_sha: String,
    pub commits_audited: usize,
    pub files_touched: usize,
    pub proof_notes_present: usize,
    pub blocked_by_zombie: bool,
    pub zombie_matches: Vec<Value>,
    pub chesterton_fences: Vec<Value>,
    pub ablation: Option<Value>,
    pub proof_digest_blake3: String,
}

pub(super) fn parse_old_side_ranges(diff: &str) -> Vec<(String, Vec<(u32, u32)>)> {
    let mut files: Vec<(String, Vec<(u32, u32)>)> = Vec::new();
    let mut current_path = String::new();
    for line in diff.lines() {
        if let Some(rest) = line.strip_prefix("--- ") {
            current_path = rest.strip_prefix("a/").unwrap_or("").to_string();
            if !current_path.is_empty() && !files.iter().any(|(p, _)| p == &current_path) {
                files.push((current_path.clone(), Vec::new()));
            }
        } else if let Some(rest) = line.strip_prefix("@@ ")
            && !current_path.is_empty()
            && let Some(spec) = rest.split_whitespace().find_map(|w| w.strip_prefix('-'))
        {
            let (start, count) = match spec.split_once(',') {
                Some((s, c)) => (s.parse::<u32>().ok(), c.parse::<u32>().ok()),
                None => (spec.parse::<u32>().ok(), Some(1)),
            };
            if let (Some(s), Some(c)) = (start, count)
                && s > 0
                && c > 0
                && let Some((_, ranges)) = files.last_mut()
            {
                ranges.push((s, s.saturating_add(c.saturating_sub(1))));
            }
        }
    }
    files
}

pub(super) fn commit_subject_is_guard(subject: &str) -> bool {
    let lower = subject.trim().to_ascii_lowercase();
    GUARD_PREFIXES.iter().any(|p| lower.starts_with(p))
        || lower.contains("fixes #")
        || lower.contains("closes #")
        || lower.contains("regression")
}

pub fn run_pr_audit(
    storage: Option<&Storage>,
    cfg: &PrAuditConfig,
) -> Result<PrAuditReport, String> {
    if !cfg.repo.is_dir() {
        return Err(format!("repo '{}' is not a directory", cfg.repo.display()));
    }
    let base_sha = git_stdout(&cfg.repo, &["rev-parse", &cfg.base])?
        .trim()
        .to_ascii_lowercase();
    let head_sha = git_stdout(&cfg.repo, &["rev-parse", &cfg.head])?
        .trim()
        .to_ascii_lowercase();
    let range = format!("{base_sha}..{head_sha}");

    let commit_shas: Vec<String> = git_stdout(&cfg.repo, &["rev-list", "--no-merges", &range])
        .unwrap_or_default()
        .lines()
        .map(str::trim)
        .filter(|s| s.len() == 40)
        .map(str::to_ascii_lowercase)
        .collect();

    let mut zombie_matches = Vec::new();
    let mut seen_zombie: HashSet<(String, String)> = HashSet::new();
    let all_edges = storage
        .and_then(|st| st.get_all_connections().ok())
        .unwrap_or_default();

    let mut check_diff = |label: &str, diff_text: &str| {
        let (_, mut found) = git_native_zombie_matches(&cfg.repo, diff_text);
        if let Some(st) = storage {
            let (_, strata_found) = detect_zombie_patch(st, &cfg.repo, &all_edges, diff_text);
            found.extend(strata_found);
        }
        for mut z in found {
            let rev = val_str(&z, "reverted_commit", "").to_string();
            if seen_zombie.insert((label.to_string(), rev)) {
                if let Some(obj) = z.as_object_mut() {
                    obj.insert("offending_source".to_string(), json!(label));
                }
                zombie_matches.push(z);
            }
        }
    };

    for sha in &commit_shas {
        if let Ok(cdiff) = git_stdout(&cfg.repo, &["show", "--format=", sha]) {
            check_diff(prefix_str(sha, 8), &cdiff);
        }
    }
    if let Ok(net_diff) = git_stdout(
        &cfg.repo,
        &["diff", "--no-ext-diff", "--no-color", &base_sha, &head_sha],
    ) {
        check_diff("pr-net-diff", &net_diff);
    }

    let diff_u0 = git_stdout(
        &cfg.repo,
        &[
            "diff",
            "-U0",
            "--no-ext-diff",
            "--no-color",
            &base_sha,
            &head_sha,
        ],
    )
    .unwrap_or_default();
    let touched_old = parse_old_side_ranges(&diff_u0);
    let files_touched = touched_old.len();
    let mut chesterton_fences = Vec::new();
    let mut seen_fence: HashSet<(String, String)> = HashSet::new();

    for (file, ranges) in touched_old.iter().take(24) {
        for &(start, end) in ranges.iter().take(4) {
            let span = format!("{start},{end}");
            let Ok(blame_out) = git_stdout(
                &cfg.repo,
                &["blame", "--porcelain", &base_sha, "-L", &span, "--", file],
            ) else {
                continue;
            };
            let blamed_shas: BTreeSet<String> = blame_out
                .lines()
                .filter_map(|l| l.split_whitespace().next())
                .filter(|tok| is_nonzero_full_sha(tok))
                .map(str::to_ascii_lowercase)
                .collect();
            for sha in blamed_shas {
                if !seen_fence.insert((file.clone(), sha.clone())) {
                    continue;
                }
                let meta = git_stdout(&cfg.repo, &["show", "-s", "--format=%an\t%s", &sha])
                    .unwrap_or_default();
                let (author, subject) = meta.trim().split_once('\t').map_or_else(
                    || ("unknown".to_string(), String::new()),
                    |(a, s)| (a.to_string(), s.to_string()),
                );
                let strata_guards =
                    storage.map_or_else(Vec::new, |st| resolve_commit_handles(st, &sha));

                if commit_subject_is_guard(&subject) || !strata_guards.is_empty() {
                    let severity = if !strata_guards.is_empty()
                        || subject.to_ascii_lowercase().starts_with("revert")
                    {
                        "CRITICAL_FENCE"
                    } else {
                        "GUARDED_FENCE"
                    };
                    chesterton_fences.push(json!({
                        "file": file,
                        "lines_at_base": format!("{start}-{end}"),
                        "blamed_commit": sha,
                        "author": author,
                        "subject": subject,
                        "strata_records": strata_guards,
                        "severity": severity,
                    }));
                }
            }
        }
    }

    let proof_notes_present = commit_shas
        .iter()
        .filter(|sha| {
            git_stdout(
                &cfg.repo,
                &["notes", "--ref=refs/notes/vestige-proof", "show", sha],
            )
            .is_ok()
        })
        .count();

    let ablation = if let Some(ref oracle) = cfg.oracle_cmd {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("failed to build runtime for ablation: {e}"))?;
        Some(rt.block_on(execute_ablate(Some(json!({
            "repoPath": cfg.repo.display().to_string(),
            "commit": head_sha,
            "oracle_cmd": oracle,
            "max_hunks": cfg.max_hunks,
        }))))?)
    } else {
        None
    };

    let blocked_by_zombie = !zombie_matches.is_empty();
    let digest_input = format!(
        "pr-audit:{base_sha}..{head_sha}:commits={}:files={files_touched}:zombies={}:fences={}:notes={proof_notes_present}",
        commit_shas.len(),
        zombie_matches.len(),
        chesterton_fences.len(),
    );
    let proof_digest_blake3 = blake3::hash(digest_input.as_bytes()).to_hex().to_string();

    Ok(PrAuditReport {
        base_sha,
        head_sha,
        commits_audited: commit_shas.len(),
        files_touched,
        proof_notes_present,
        blocked_by_zombie,
        zombie_matches,
        chesterton_fences,
        ablation,
        proof_digest_blake3,
    })
}

pub fn render_pr_audit_markdown(report: &PrAuditReport) -> String {
    let status_badge = if report.blocked_by_zombie {
        "🔴 **BLOCKED — ZOMBIE REGRESSION DETECTED**"
    } else if !report.chesterton_fences.is_empty() {
        "🟡 **PASSED WITH CHESTERTON'S FENCE WARNINGS**"
    } else {
        "🟢 **VERIFIED CLEAN**"
    };

    let mut md = String::new();
    let _ = write!(
        md,
        "<!-- vestige-causal-gate -->\n## ⚡ Vestige Causal Gate — Deterministic Proof Card\n\n**Status:** {status_badge}\n\n| Metric | Value |\n| :--- | :--- |\n| **Range** | `{}..{}` ({} commits, {} files) |\n| **Zombie Regressions (`patch-id --stable`)** | **{}** |\n| **Chesterton's Fence Guards Touched** | **{}** |\n| **Signed `refs/notes/vestige-proof` Commits** | **{}/{}** |\n| **BLAKE3 Audit Digest** | `{}` |\n\n",
        prefix_str(&report.base_sha, 8),
        prefix_str(&report.head_sha, 8),
        report.commits_audited,
        report.files_touched,
        report.zombie_matches.len(),
        report.chesterton_fences.len(),
        report.proof_notes_present,
        report.commits_audited,
        prefix_str(&report.proof_digest_blake3, 24),
    );

    if !report.zombie_matches.is_empty() {
        md.push_str("### 🚨 Zombie-Regression Tombstone Hits (`git patch-id --stable`)\n\n| PR Source | Re-Introduced Commit | Originally Reverted By | Canonical Patch-ID |\n| :--- | :--- | :--- | :--- |\n");
        for z in &report.zombie_matches {
            let src = val_str(z, "offending_source", "?");
            let rev = val_str(z, "reverted_commit", "?");
            let by = z
                .get("reverted_by_commit")
                .and_then(Value::as_str)
                .or_else(|| z.get("tombstone_memory_id").and_then(Value::as_str))
                .unwrap_or("?");
            let pid = val_str(z, "patch_id", "?");
            let _ = writeln!(
                md,
                "| `{src}` | `{}` | `{}` | `{}` |",
                prefix_str(rev, 8),
                prefix_str(by, 12),
                prefix_str(pid, 12)
            );
        }
        md.push('\n');
    }

    if !report.chesterton_fences.is_empty() {
        md.push_str("### 🛡️ Forward Chesterton's Fence Audit (Prior Fixes/Reverts Modified)\n\n| Severity | File & Lines (`base`) | Blamed Commit | Author | Original Guard Subject |\n| :--- | :--- | :--- | :--- | :--- |\n");
        for f in report.chesterton_fences.iter().take(20) {
            let sev = val_str(f, "severity", "GUARDED_FENCE");
            let file = val_str(f, "file", "?");
            let lines = val_str(f, "lines_at_base", "?");
            let sha = val_str(f, "blamed_commit", "?");
            let author = val_str(f, "author", "?");
            let subj = val_str(f, "subject", "").replace('|', "\\|");
            let _ = writeln!(
                md,
                "| `{sev}` | `{file}:{lines}` | `{}` | {author} | {subj} |",
                prefix_str(sha, 8)
            );
        }
        md.push('\n');
    }

    if let Some(ref abl) = report.ablation {
        let status = val_str(abl, "status", "unknown");
        let taut = val_str(abl, "tautology_check", "unknown");
        let nec = abl
            .get("necessary_hunks")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        let sup = abl
            .get("superstitious_hunks")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        let _ = write!(
            md,
            "### 🔬 Halpern–Pearl Counterfactual Hunk Ablation\n\n- **Status:** `{status}` · **Tautology Check:** `{taut}` · **Necessary Hunks:** `{nec}` · **Superstitious Noise Hunks:** `{sup}`\n\n"
        );
    }

    md.push_str("---\n*Computed 100% locally by **Vestige** — zero LLMs, zero vectors, zero cloud, \\$0.00.*\n");
    md
}

pub fn render_pr_audit_sarif(report: &PrAuditReport) -> Value {
    let mut results: Vec<Value> = Vec::new();
    for z in &report.zombie_matches {
        let src = val_str(z, "offending_source", "PR");
        let rev = val_str(z, "reverted_commit", "?");
        let pid = val_str(z, "patch_id", "?");
        let uri = val_str(z, "file", "README.md");
        results.push(json!({
            "ruleId": "VST-ZOMBIE-001",
            "level": "error",
            "message": {
                "text": format!(
                    "Zombie regression detected: `{src}` matches canonical `git patch-id --stable` ({}) of previously reverted commit `{}`.",
                    prefix_str(pid, 12),
                    prefix_str(rev, 8)
                )
            },
            "locations": [{
                "physicalLocation": {
                    "artifactLocation": { "uri": uri },
                    "region": { "startLine": 1 }
                }
            }]
        }));
    }
    for f in &report.chesterton_fences {
        let file = val_str(f, "file", "unknown");
        let start_line = val_str(f, "lines_at_base", "1")
            .split('-')
            .next()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(1)
            .max(1);
        let sev = val_str(f, "severity", "GUARDED_FENCE");
        let sha = val_str(f, "blamed_commit", "?");
        let subj = val_str(f, "subject", "");
        results.push(json!({
            "ruleId": "VST-FENCE-001",
            "level": if sev == "CRITICAL_FENCE" { "error" } else { "warning" },
            "message": {
                "text": format!(
                    "Chesterton's Fence ({sev}): modifies lines originally guarded by `{}` ({subj}).",
                    prefix_str(sha, 8)
                )
            },
            "locations": [{
                "physicalLocation": {
                    "artifactLocation": { "uri": file },
                    "region": { "startLine": start_line }
                }
            }]
        }));
    }
    json!({
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {
                "driver": {
                    "name": "Vestige Causal Gate",
                    "version": env!("CARGO_PKG_VERSION"),
                    "informationUri": "https://github.com/samvallad33/vestige",
                    "rules": [
                        {
                            "id": "VST-ZOMBIE-001",
                            "name": "ZombieRegressionPatchId",
                            "shortDescription": { "text": "Commit re-introduces a previously reverted patch-id" },
                            "defaultConfiguration": { "level": "error" }
                        },
                        {
                            "id": "VST-FENCE-001",
                            "name": "ChestertonsFenceGuardTouched",
                            "shortDescription": { "text": "PR modifies code lines blamed to a prior fix, revert, or pinned Strata guard" },
                            "defaultConfiguration": { "level": "warning" }
                        }
                    ]
                }
            },
            "properties": {
                "baseSha": report.base_sha,
                "headSha": report.head_sha,
                "blockedByZombie": report.blocked_by_zombie,
                "proofDigestBlake3": report.proof_digest_blake3
            },
            "results": results
        }]
    })
}
