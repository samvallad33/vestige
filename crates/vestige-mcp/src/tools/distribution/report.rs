use super::*;

pub fn render_churn_heatmap_svg(report: &HygieneReport) -> String {
    let rows: Vec<_> = report.oscillation_hotspots.iter().take(12).collect();
    let height = 96 + (rows.len().max(1) * 28);
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"760\" height=\"{height}\" viewBox=\"0 0 760 {height}\">\n\
         \x20 <rect width=\"760\" height=\"100%\" rx=\"12\" fill=\"#0d1117\" stroke=\"#30363d\"/>\n\
         \x20 <text x=\"20\" y=\"30\" fill=\"#e6edf3\" font-family=\"ui-monospace,SFMono-Regular,Menlo,monospace\" font-size=\"14\" font-weight=\"700\">Vestige RETRACE Code Churn Heatmap</text>\n\
         \x20 <text x=\"20\" y=\"50\" fill=\"#8b949e\" font-family=\"ui-monospace,SFMono-Regular,Menlo,monospace\" font-size=\"11\">Commits scanned: {} | Hygiene score: {}/100 | BLAKE3: {}</text>\n",
        report.commits_scanned,
        report.hygiene_score,
        prefix(&report.proof_digest_blake3, 16)
    );

    if rows.is_empty() {
        svg.push_str("  <text x=\"20\" y=\"88\" fill=\"#3fb950\" font-family=\"ui-monospace,SFMono-Regular,Menlo,monospace\" font-size=\"12\">Zero oscillation hotspots detected across scanned commit window.</text>\n");
    } else {
        for (idx, h) in rows.iter().enumerate() {
            let y = 78 + idx * 28;
            let file = h.get("file").and_then(Value::as_str).unwrap_or("?");
            let reverts = h.get("reverts").and_then(Value::as_u64).unwrap_or(0);
            let fixes = h.get("fixes").and_then(Value::as_u64).unwrap_or(0);
            let touches = h.get("total_touches").and_then(Value::as_u64).unwrap_or(1);
            let char_count = file.chars().count();
            let short_file = if char_count > 44 {
                let tail: String = file.chars().skip(char_count - 41).collect();
                format!("...{tail}")
            } else {
                file.to_string()
            };
            let _ = writeln!(
                svg,
                "  <text x=\"20\" y=\"{}\" fill=\"#c9d1d9\" font-family=\"ui-monospace,SFMono-Regular,Menlo,monospace\" font-size=\"11\">{}</text>",
                y + 12,
                xml_escape(&short_file)
            );
            let blocks = usize::try_from(touches.min(12)).unwrap_or(12);
            for b in 0..12 {
                let bx = 390 + b * 18;
                let fill = if b >= blocks {
                    "#161b22"
                } else if reverts >= 2 {
                    "#f85149"
                } else if reverts >= 1 || fixes >= 3 {
                    "#d29922"
                } else {
                    "#2ea043"
                };
                let _ = writeln!(
                    svg,
                    "  <rect x=\"{bx}\" y=\"{y}\" width=\"14\" height=\"14\" rx=\"3\" fill=\"{fill}\"/>"
                );
            }
            let _ = writeln!(
                svg,
                "  <text x=\"616\" y=\"{}\" fill=\"#8b949e\" font-family=\"ui-monospace,SFMono-Regular,Menlo,monospace\" font-size=\"11\">{reverts}r / {fixes}f / {touches}t</text>",
                y + 12
            );
        }
    }
    svg.push_str("</svg>\n");
    svg
}

pub fn format_ablation_trailer(before_lines: usize, after_lines: usize) -> String {
    let pct_x10 = before_lines
        .saturating_sub(after_lines)
        .saturating_mul(1000)
        .checked_div(before_lines)
        .unwrap_or(0);
    format!(
        "Vestige-Ablation: {before_lines}->{after_lines} (-{}.{}%)",
        pct_x10 / 10,
        pct_x10 % 10
    )
}

pub fn append_commit_trailer(msg_file: &Path, trailer: &str) -> Result<bool, String> {
    let body =
        fs::read_to_string(msg_file).map_err(|e| format!("read {}: {e}", msg_file.display()))?;
    if body.lines().any(|l| l.trim() == trailer.trim()) {
        return Ok(false);
    }
    let mut next = body;
    if !next.ends_with('\n') {
        next.push('\n');
    }
    if !next.ends_with("\n\n") {
        next.push('\n');
    }
    next.push_str(trailer.trim());
    next.push('\n');
    fs::write(msg_file, next).map_err(|e| format!("write {}: {e}", msg_file.display()))?;
    Ok(true)
}

#[derive(Debug, Clone, Serialize)]
pub struct StreakReport {
    pub clean_commit_streak: usize,
    pub scanned_commits: usize,
    pub signed_proof_notes_in_streak: usize,
    pub last_break_sha: Option<String>,
    pub last_break_subject: Option<String>,
    pub shields_badge: Value,
    pub proof_digest_blake3: String,
}

pub fn compute_zero_slop_streak(repo: &Path, max_commits: usize) -> Result<StreakReport, String> {
    let lim = max_commits.clamp(1, 500).to_string();
    let log = git_stdout(repo, &["log", "-n", &lim, "--format=%H\t%s"])?;
    let mut streak = 0usize;
    let mut scanned = 0usize;
    let mut signed = 0usize;
    let mut last_break_sha = None;
    let mut last_break_subject = None;

    for line in log.lines() {
        let Some((sha, subj)) = line.split_once('\t') else {
            continue;
        };
        scanned += 1;
        let low = subj.trim().to_ascii_lowercase();
        if low.starts_with("revert ") || low.starts_with("revert\"") {
            last_break_sha = Some(sha.to_string());
            last_break_subject = Some(subj.to_string());
            break;
        }
        streak += 1;
        if git_stdout(
            repo,
            &["notes", "--ref=refs/notes/vestige-proof", "show", sha],
        )
        .is_ok()
        {
            signed += 1;
        }
    }

    let color = if streak >= 20 {
        "brightgreen"
    } else if streak >= 5 {
        "green"
    } else {
        "yellow"
    };
    let digest_src = format!("streak:{streak}:scanned:{scanned}:signed:{signed}");
    Ok(StreakReport {
        clean_commit_streak: streak,
        scanned_commits: scanned,
        signed_proof_notes_in_streak: signed,
        last_break_sha,
        last_break_subject,
        shields_badge: json!({
            "schemaVersion": 1,
            "label": "Vestige Streak",
            "message": format!("{streak} clean commits"),
            "color": color
        }),
        proof_digest_blake3: blake3::hash(digest_src.as_bytes()).to_hex().to_string(),
    })
}

pub fn render_pr_body(
    repo: &Path,
    base: &str,
    head: &str,
    ablation_json: Option<&Path>,
) -> Result<String, String> {
    let base_sha = git_stdout(repo, &["rev-parse", base])?.trim().to_string();
    let head_sha = git_stdout(repo, &["rev-parse", head])?.trim().to_string();
    let stat = git_stdout(
        repo,
        &["diff", "--numstat", "--no-ext-diff", &base_sha, &head_sha],
    )?;

    let mut files = Vec::new();
    let mut added_total = 0usize;
    let mut deleted_total = 0usize;
    for line in stat.lines() {
        let mut parts = line.split('\t');
        let a = parts
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let d = parts
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        if let Some(path) = parts.next() {
            added_total += a;
            deleted_total += d;
            files.push((path.to_string(), a, d));
        }
    }

    let mut out = format!(
        "## Summary\n\nThis pull request covers `{}..{}` across {} files (+{added_total} / -{deleted_total} lines).\n\n",
        prefix(&base_sha, 8),
        prefix(&head_sha, 8),
        files.len(),
    );

    if let Some(p) = ablation_json
        && let Ok(raw) = fs::read_to_string(p)
        && let Ok(val) = serde_json::from_str::<Value>(&raw)
    {
        for (heading, key, empty_msg) in [
            (
                "### Necessary Core Changes (Halpern-Pearl Verified)\n\n",
                "necessary_hunks",
                "No necessary hunks were isolated in the ablation report.\n\n",
            ),
            (
                "### Refactored Boilerplate / Non-Essential Hunks\n\n",
                "superstitious_hunks",
                "Zero superstitious hunks detected.\n\n",
            ),
        ] {
            out.push_str(heading);
            let hunks = val.get(key).and_then(Value::as_array);
            if let Some(list) = hunks.filter(|l| !l.is_empty()) {
                for h in list {
                    let _ = writeln!(
                        out,
                        "- `{}` ({})",
                        h.get("file").and_then(Value::as_str).unwrap_or("?"),
                        h.get("header").and_then(Value::as_str).unwrap_or("hunk")
                    );
                }
                out.push('\n');
            } else {
                out.push_str(empty_msg);
            }
        }
    } else {
        out.push_str("### Modified Files\n\n");
        for (path, a, d) in files.iter().take(25) {
            let _ = writeln!(out, "- `{path}` (+{a} / -{d})");
        }
        out.push('\n');
    }

    out.push_str("Verified locally with Vestige.\n");
    Ok(out)
}

#[derive(Debug, Clone, Serialize)]
pub struct ContextRotFinding {
    pub instruction_file: String,
    pub dead_references: Vec<String>,
    pub concealed_unicode_hits: usize,
    pub line_count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ContextRotReport {
    pub files_scanned: usize,
    pub total_dead_references: usize,
    pub total_concealed_unicode: usize,
    pub findings: Vec<ContextRotFinding>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub claude_stop_hook_block_cap: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub stop_cap_warnings: Vec<String>,
}

pub(super) fn extract_backticked_repo_paths(text: &str) -> Vec<String> {
    const EXTS: &[&str] = &[
        ".rs", ".ts", ".tsx", ".js", ".py", ".go", ".toml", ".yml", ".yaml", ".md", ".sh",
    ];
    let mut out = BTreeSet::new();
    let mut chars = text.split('`');
    let _ = chars.next();
    while let Some(seg) = chars.next() {
        let s = seg.trim().trim_start_matches("./");
        let _ = chars.next();
        if s.len() < 4 || s.len() > 140 || s.contains(' ') || s.contains("://") {
            continue;
        }
        let clean = s.split(':').next().unwrap_or(s);
        if clean.contains('/')
            && EXTS.iter().any(|ext| clean.ends_with(ext))
            && !clean.contains('*')
            && !clean.contains('<')
        {
            out.insert(clean.to_string());
        }
    }
    out.into_iter().collect()
}

pub fn run_context_rot_doctor(repo: &Path) -> ContextRotReport {
    let mut targets: Vec<PathBuf> = [
        "AGENTS.md",
        "CLAUDE.md",
        "GEMINI.md",
        ".cursorrules",
        ".clinerules",
    ]
    .iter()
    .map(|f| repo.join(f))
    .filter(|p| p.is_file())
    .collect();
    if let Ok(entries) = fs::read_dir(repo.join(".cursor").join("rules")) {
        targets.extend(entries.flatten().map(|e| e.path()).filter(|p| p.is_file()));
    }

    let mut findings = Vec::new();
    let mut total_dead = 0usize;
    let mut total_unicode = 0usize;
    for path in &targets {
        let Ok(body) = fs::read_to_string(path) else {
            continue;
        };
        let line_count = body.lines().count();
        let unicode = scan_concealed_unicode(&body).len();
        let dead: Vec<String> = extract_backticked_repo_paths(&body)
            .into_iter()
            .filter(|rel| !repo.join(rel).exists())
            .collect();
        total_dead += dead.len();
        total_unicode += unicode;
        findings.push(ContextRotFinding {
            instruction_file: path
                .strip_prefix(repo)
                .unwrap_or(path)
                .display()
                .to_string()
                .replace('\\', "/"),
            dead_references: dead,
            concealed_unicode_hits: unicode,
            line_count,
        });
    }
    let claude_stop_hook_block_cap = detect_claude_stop_hook_block_cap();
    let mut stop_cap_warnings = Vec::new();
    if claude_stop_hook_block_cap.as_deref() != Some("0") {
        stop_cap_warnings.push(
            "WARNING: CLAUDE_CODE_STOP_HOOK_BLOCK_CAP is not set to \"0\" in ~/.claude/settings.json env or process environment; Claude Code ends turns after 8 Stop blocks. Run `vestige init --runtime claude-code` or set CLAUDE_CODE_STOP_HOOK_BLOCK_CAP=0."
                .to_string(),
        );
    }
    ContextRotReport {
        files_scanned: targets.len(),
        total_dead_references: total_dead,
        total_concealed_unicode: total_unicode,
        findings,
        claude_stop_hook_block_cap,
        stop_cap_warnings,
    }
}
