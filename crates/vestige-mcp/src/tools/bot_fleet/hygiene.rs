use super::*;

pub fn render_bisect_plan_markdown(report: &BisectPlanReport) -> String {
    let mut md = format!(
        "<!-- vestige-bisector -->\n## 🎯 Vestige Bisector — BISCEPTER Q16.16 Red-Main Triage\n\n\
         | Metric | Value |\n| :--- | :--- |\n\
         | **Range (`good..bad`)** | `{}..{}` ({} commits) |\n",
        prefix(&report.good_sha, 8),
        prefix(&report.bad_sha, 8),
        report.total_commits
    );
    if let Some(ref p) = report.recommended_pivot {
        let _ = writeln!(
            md,
            "| **Recommended BISCEPTER First Pivot** | `{}` (#{}/{}) — {} |",
            prefix(&p.sha, 8),
            p.index_oldest_first + 1,
            report.total_commits,
            p.subject.replace('|', "\\|")
        );
    }
    let _ = writeln!(
        md,
        "| **Probes to Top-1 Suspect (BISCEPTER vs 50/50)** | **{}** vs **{}** |\n\
         | **BLAKE3 Plan Digest** | `{}` |\n",
        report.expected_biscepter_probes_top1,
        report.uniform_bisect_probes_top1,
        prefix(&report.proof_digest_blake3, 24)
    );

    if !report.top_suspects.is_empty() {
        md.push_str("### 🔬 Top Ranked Suspects (Deterministic Q16.16 Mass)\n\n| Rank | Commit | Q16 Mass | Anchor Hit | Author | Subject |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n");
        for (i, c) in report.top_suspects.iter().enumerate() {
            let _ = writeln!(
                md,
                "| #{} | `{}` | `{}` | {} | {} | {} |",
                i + 1,
                prefix(&c.sha, 8),
                c.prior_weight_q16,
                if c.touches_failing_anchor { "YES" } else { "-" },
                c.author,
                c.subject.replace('|', "\\|")
            );
        }
        md.push('\n');
    }
    let _ = writeln!(
        md,
        "### ▶️ Run Deterministic Proof Locally\n\n```sh\n\
         vestige prove --repo . --good {} --bad {} --test <repro-script>\n\
         ```\n\n---\n*Computed offline by **Vestige Bisector (BISCEPTER Q16.16)** — zero LLMs, zero cloud, \\$0.00.*",
        prefix(&report.good_sha, 10),
        prefix(&report.bad_sha, 10)
    );
    md
}

#[derive(Debug, Clone, Serialize)]
pub struct HygieneReport {
    pub commits_scanned: usize,
    pub hygiene_score: u32,
    pub oscillation_hotspots: Vec<Value>,
    pub rule_file_audits: Vec<Value>,
    pub proof_digest_blake3: String,
}

pub(super) fn strip_vestige_projection_fence(content: &str) -> String {
    let mut out = String::new();
    let mut inside = false;
    for line in content.lines() {
        if line.contains("vestige:projection:begin") {
            inside = true;
        } else if line.contains("vestige:projection:end") {
            inside = false;
        } else if !inside {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

pub(super) fn extract_cited_repo_paths(text: &str) -> Vec<String> {
    const EXTS: &[&str] = &[
        ".rs", ".ts", ".tsx", ".js", ".svelte", ".py", ".sh", ".toml", ".yml", ".yaml", ".md",
    ];
    let mut out = Vec::new();
    for raw in text.split_whitespace() {
        let cleaned = raw.trim_end_matches('.').trim_matches(|c: char| {
            matches!(
                c,
                '`' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '<' | '>'
            )
        });
        if cleaned.contains("://") || !cleaned.contains('/') || cleaned.starts_with('/') {
            continue;
        }
        let path_part = cleaned
            .rsplit_once(':')
            .map_or(cleaned, |(l, _)| l)
            .split('#')
            .next()
            .unwrap_or(cleaned)
            .strip_prefix("./")
            .unwrap_or(cleaned);
        if path_part.contains('*') || path_part.contains('<') || path_part.contains('{') {
            continue;
        }
        let lower = path_part.to_ascii_lowercase();
        if EXTS.iter().any(|e| lower.ends_with(e))
            && !out.iter().any(|existing| existing == path_part)
        {
            out.push(path_part.to_string());
        }
    }
    out
}

pub fn run_hygiene_audit(repo: &Path, max_commits: usize) -> Result<HygieneReport, String> {
    const SEP: &str = "---VESTIGE-HYGIENE-SEP---";
    const RULE_FILES: &[&str] = &["AGENTS.md", "CLAUDE.md", ".cursorrules"];

    if !repo.is_dir() {
        return Err(format!("repo '{}' is not a directory", repo.display()));
    }
    let limit = max_commits.clamp(10, 2000);
    let log = git_stdout(
        repo,
        &[
            "log",
            "-n",
            &limit.to_string(),
            "--no-merges",
            "--name-only",
            &format!("--format={SEP}%H%x09%s"),
        ],
    )?;

    let mut commits_scanned = 0usize;
    let mut file_reverts: BTreeMap<String, usize> = BTreeMap::new();
    let mut file_fixes: BTreeMap<String, usize> = BTreeMap::new();
    let mut file_touches: BTreeMap<String, usize> = BTreeMap::new();

    for block in log.split(SEP).skip(1) {
        let mut lines = block.lines();
        let Some(header) = lines.next() else {
            continue;
        };
        commits_scanned += 1;
        let lower = header
            .split_once('\t')
            .map_or("", |(_, s)| s)
            .trim()
            .to_ascii_lowercase();
        let is_revert = lower.starts_with("revert ") || lower.contains("revert \"");
        let is_fix = lower.starts_with("fix:") || lower.starts_with("fix(");
        for file in lines.map(str::trim).filter(|l| !l.is_empty()) {
            *file_touches.entry(file.to_string()).or_insert(0) += 1;
            if is_revert {
                *file_reverts.entry(file.to_string()).or_insert(0) += 1;
            }
            if is_fix {
                *file_fixes.entry(file.to_string()).or_insert(0) += 1;
            }
        }
    }

    let mut hotspots: Vec<(usize, usize, usize, String)> = file_touches
        .into_iter()
        .filter_map(|(file, touches)| {
            if !repo.join(&file).is_file() {
                return None;
            }
            let rev = *file_reverts.get(&file).unwrap_or(&0);
            let fix = *file_fixes.get(&file).unwrap_or(&0);
            (rev >= 1 || fix >= 4).then_some((rev * 10 + fix, rev, touches, file))
        })
        .collect();
    hotspots.sort_by(|a, b| b.0.cmp(&a.0).then(a.3.cmp(&b.3)));

    let oscillation_hotspots: Vec<Value> = hotspots
        .into_iter()
        .take(12)
        .map(|(risk, reverts, total_touches, file)| {
            json!({
                "file": file,
                "reverts": reverts,
                "fixes": *file_fixes.get(&file).unwrap_or(&0),
                "total_touches": total_touches,
                "oscillation_risk": risk,
            })
        })
        .collect();

    let mut rule_file_audits = Vec::new();
    let mut penalty: u32 = 0;
    for name in RULE_FILES {
        let full: PathBuf = repo.join(name);
        if !full.is_file() {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&full) else {
            continue;
        };
        let authored = strip_vestige_projection_fence(&raw);
        let authored_lines = authored.lines().count();
        let bloated = authored_lines > 250;
        if bloated {
            penalty = penalty.saturating_add(15);
        }
        let dead_refs: Vec<String> = extract_cited_repo_paths(&authored)
            .into_iter()
            .filter(|p| !repo.join(p).exists())
            .collect();
        penalty = penalty.saturating_add(
            u32::try_from(dead_refs.len())
                .unwrap_or(u32::MAX)
                .saturating_mul(5),
        );
        rule_file_audits.push(json!({
            "file": name,
            "authored_lines": authored_lines,
            "bloated": bloated,
            "dead_file_refs": dead_refs,
            "status": if !dead_refs.is_empty() {
                "STALE_DEAD_FILE_REFS"
            } else if bloated {
                "CONTEXT_ROT_BLOATED"
            } else {
                "HEALTHY"
            },
        }));
    }

    let revert_hotspot_count = u32::try_from(
        oscillation_hotspots
            .iter()
            .filter(|h| ju64(h, "reverts", 0) >= 1)
            .count(),
    )
    .unwrap_or(u32::MAX);
    let hygiene_score =
        100u32.saturating_sub(penalty.saturating_add(revert_hotspot_count.saturating_mul(5)));
    let digest_input = format!(
        "hygiene:commits={commits_scanned}:score={hygiene_score}:hotspots={}:rules={}",
        oscillation_hotspots.len(),
        rule_file_audits.len()
    );
    Ok(HygieneReport {
        commits_scanned,
        hygiene_score,
        oscillation_hotspots,
        rule_file_audits,
        proof_digest_blake3: blake3::hash(digest_input.as_bytes()).to_hex().to_string(),
    })
}

pub fn render_hygiene_markdown(report: &HygieneReport) -> String {
    let badge = if report.hygiene_score >= 85 {
        "🟢 **HEALTHY**"
    } else if report.hygiene_score >= 60 {
        "🟡 **DRIFT DETECTED**"
    } else {
        "🔴 **HYGIENE ATTENTION NEEDED**"
    };
    let mut md = format!(
        "<!-- vestige-hygiene -->\n## 🧹 Vestige Weekly Memory Hygiene & RETRACE Oscillation Report\n\n\
         **Score:** **{}/100** ({badge}) · Scanned **{}** commits · Digest `{}`\n\n",
        report.hygiene_score,
        report.commits_scanned,
        prefix(&report.proof_digest_blake3, 24)
    );

    if !report.rule_file_audits.is_empty() {
        md.push_str("### 📄 Agent Rule-File Rot & Context-Bloat Audit\n\n| Rule File | Authored Lines | Status | Dead File References |\n| :--- | :--- | :--- | :--- |\n");
        for r in &report.rule_file_audits {
            let dead: Vec<&str> = r
                .get("dead_file_refs")
                .and_then(Value::as_array)
                .map_or_default(|a| a.iter().filter_map(Value::as_str).collect());
            let dead_str = if dead.is_empty() {
                "none".to_string()
            } else {
                dead.iter()
                    .map(|d| format!("`{d}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let _ = writeln!(
                md,
                "| `{}` | {} | `{}` | {} |",
                jstr(r, "file", "?"),
                ju64(r, "authored_lines", 0),
                jstr(r, "status", "?"),
                dead_str
            );
        }
        md.push('\n');
    }
    if !report.oscillation_hotspots.is_empty() {
        md.push_str("### 🔁 RETRACE Oscillation & Churn Hotspots\n\n| File | Reverts | Fix Commits | Total Touches | Risk |\n| :--- | :--- | :--- | :--- | :--- |\n");
        for h in &report.oscillation_hotspots {
            let _ = writeln!(
                md,
                "| `{}` | **{}** | {} | {} | `{}` |",
                jstr(h, "file", "?"),
                ju64(h, "reverts", 0),
                ju64(h, "fixes", 0),
                ju64(h, "total_touches", 0),
                ju64(h, "oscillation_risk", 0),
            );
        }
        md.push('\n');
    }
    md.push_str("---\n*Generated offline by **Vestige Memory Hygiene Bot** — zero LLMs, zero vectors, \\$0.00.*\n");
    md
}
