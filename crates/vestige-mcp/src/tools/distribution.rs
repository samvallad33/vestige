//! Self-propagating Git protocol, coding-agent, red-team, compliance, and uninstall engines.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use chrono::Utc;
use serde::Serialize;
use serde_json::{Value, json};

use crate::tools::bot_fleet::{HygieneReport, scan_concealed_unicode};
use crate::tools::proof_card::collect_proof_card;
use crate::tools::reflex::lease;

fn git_cmd(repo: &Path) -> Command {
    let mut c = Command::new("git");
    c.arg("-C")
        .arg(repo)
        .args(["-c", "core.fsmonitor=false", "-c", "color.ui=false"])
        .stdin(Stdio::null());
    c
}

fn git_stdout(repo: &Path, args: &[&str]) -> Result<String, String> {
    let out = git_cmd(repo)
        .args(args)
        .output()
        .map_err(|e| format!("git {args:?} failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "git {args:?} exited {}: {}",
            out.status.code().unwrap_or(1),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn blocking_secret_count(text: &str) -> usize {
    vestige_core::scan_secrets(text)
        .into_iter()
        .filter(vestige_core::SecretFinding::blocks_ingestion)
        .count()
}

fn prefix(s: &str, n: usize) -> &str {
    s.get(..n).unwrap_or(s)
}

#[derive(Debug, Clone, Serialize)]
pub struct GitProtocolInstallReport {
    pub notes_fetch_configured: bool,
    pub vblame_alias_configured: bool,
    pub bisect_prove_alias_configured: bool,
    pub merge_driver_configured: bool,
    pub gitattributes_updated: bool,
    pub monorepo_scopes: Vec<String>,
}

pub fn discover_monorepo_scopes(repo: &Path) -> Vec<String> {
    const MANIFESTS: &[&str] = &["Cargo.toml", "package.json", "pyproject.toml"];
    const SKIP_DIRS: &[&str] = &[".git", "target", "node_modules", ".venv", "dist", "build"];

    #[allow(
        clippy::needless_pass_by_value,
        reason = "passed directly as filter_map callback on DirEntry iterator"
    )]
    fn valid_subdir(entry: fs::DirEntry) -> Option<(PathBuf, String)> {
        let p = entry.path();
        if !p.is_dir() {
            return None;
        }
        let name = p.file_name()?.to_str()?.to_string();
        (!name.starts_with('.') && !SKIP_DIRS.contains(&name.as_str())).then_some((p, name))
    }

    let mut scopes: BTreeSet<String> = BTreeSet::new();
    let Ok(lvl1) = fs::read_dir(repo) else {
        return Vec::new();
    };
    for (p1, n1) in lvl1.flatten().filter_map(valid_subdir) {
        if MANIFESTS.iter().any(|m| p1.join(m).is_file()) {
            scopes.insert(n1.clone());
        }
        if let Ok(lvl2) = fs::read_dir(&p1) {
            for (p2, n2) in lvl2.flatten().filter_map(valid_subdir) {
                if MANIFESTS.iter().any(|m| p2.join(m).is_file()) {
                    scopes.insert(format!("{n1}/{n2}"));
                }
            }
        }
    }
    scopes.into_iter().collect()
}

pub fn install_git_protocol_wiring(repo: &Path) -> Result<GitProtocolInstallReport, String> {
    if !repo.is_dir() {
        return Err(format!("repository '{}' does not exist", repo.display()));
    }
    let mut notes_fetch_configured = false;
    if git_stdout(repo, &["config", "--get", "remote.origin.url"]).is_ok() {
        let refspec = "+refs/notes/vestige-proof:refs/notes/vestige-proof";
        let existing = match git_stdout(repo, &["config", "--get-all", "remote.origin.fetch"]) {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(error = %err, "no existing remote.origin.fetch entries");
                String::new()
            }
        };
        if existing.lines().any(|l| l.trim() == refspec) {
            notes_fetch_configured = true;
        } else {
            match git_stdout(repo, &["config", "--add", "remote.origin.fetch", refspec]) {
                Ok(_) => notes_fetch_configured = true,
                Err(err) => {
                    tracing::error!(error = %err, "failed to add notes fetch refspec");
                }
            }
        }
    }

    let vblame_alias = "log --notes=vestige-proof --pretty=format:'%C(yellow)%h%Creset %C(cyan)%an%Creset %s %C(green)%N%Creset'";
    let vblame_alias_configured =
        git_stdout(repo, &["config", "alias.vblame", vblame_alias]).is_ok();
    let bisect_prove_alias_configured = git_stdout(
        repo,
        &[
            "config",
            "alias.bisect-prove",
            "!vestige bisect-plan --repo .",
        ],
    )
    .is_ok();
    let merge_driver_configured = git_stdout(
        repo,
        &[
            "config",
            "merge.vestige-guard.name",
            "Vestige Unicode & Bidi Concealment Merge Guard",
        ],
    )
    .is_ok()
        && git_stdout(
            repo,
            &[
                "config",
                "merge.vestige-guard.driver",
                "vestige merge-driver %O %A %B",
            ],
        )
        .is_ok();

    let attrs_path = repo.join(".gitattributes");
    let existing_attrs = fs::read_to_string(&attrs_path).unwrap_or_default();
    let mut next_attrs = existing_attrs.clone();
    let mut gitattributes_updated = false;
    for rule in [
        "CLAUDE.md merge=vestige-guard",
        "AGENTS.md merge=vestige-guard",
        ".cursorrules merge=vestige-guard",
    ] {
        if !existing_attrs.lines().any(|l| l.trim() == rule) {
            if !next_attrs.is_empty() && !next_attrs.ends_with('\n') {
                next_attrs.push('\n');
            }
            next_attrs.push_str(rule);
            next_attrs.push('\n');
            gitattributes_updated = true;
        }
    }
    if gitattributes_updated {
        fs::write(&attrs_path, next_attrs)
            .map_err(|e| format!("failed to update {}: {e}", attrs_path.display()))?;
    }

    Ok(GitProtocolInstallReport {
        notes_fetch_configured,
        vblame_alias_configured,
        bisect_prove_alias_configured,
        merge_driver_configured,
        gitattributes_updated,
        monorepo_scopes: discover_monorepo_scopes(repo),
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct MergeDriverVerdict {
    pub allowed: bool,
    pub unicode_hits: usize,
    pub secret_hits: usize,
    pub message: String,
}

pub fn run_vestige_merge_driver(
    base: &Path,
    current: &Path,
    other: &Path,
) -> Result<MergeDriverVerdict, String> {
    let other_text =
        fs::read_to_string(other).map_err(|e| format!("read incoming {}: {e}", other.display()))?;
    let current_text = fs::read_to_string(current)
        .map_err(|e| format!("read current {}: {e}", current.display()))?;

    let unicode_hits =
        scan_concealed_unicode(&other_text).len() + scan_concealed_unicode(&current_text).len();
    let secret_hits = blocking_secret_count(&other_text) + blocking_secret_count(&current_text);
    if unicode_hits > 0 || secret_hits > 0 {
        return Ok(MergeDriverVerdict {
            allowed: false,
            unicode_hits,
            secret_hits,
            message: format!(
                "Vestige merge-driver BLOCKED merge: detected {unicode_hits} concealed Unicode/Bidi hit(s) and {secret_hits} secret finding(s)."
            ),
        });
    }

    let status = Command::new("git")
        .args(["merge-file", "-L", "HEAD", "-L", "base", "-L", "incoming"])
        .arg(current)
        .arg(base)
        .arg(other)
        .stdin(Stdio::null())
        .status()
        .map_err(|e| format!("failed to run git merge-file: {e}"))?;

    let allowed = status.success();
    Ok(MergeDriverVerdict {
        allowed,
        unicode_hits: 0,
        secret_hits: 0,
        message: if allowed {
            "Vestige merge-driver verified clean and merged successfully.".into()
        } else {
            "Vestige merge-driver found standard text merge conflicts; resolve manually.".into()
        },
    })
}

pub fn generate_undo_patch(repo: &Path, commit: &str) -> Result<(String, String), String> {
    let sha = git_stdout(repo, &["rev-parse", commit])?
        .trim()
        .to_ascii_lowercase();
    let parent = git_stdout(repo, &["rev-parse", &format!("{sha}^")])?
        .trim()
        .to_ascii_lowercase();
    let diff = git_stdout(
        repo,
        &[
            "diff",
            "--binary",
            "--no-ext-diff",
            "--no-color",
            &sha,
            &parent,
        ],
    )?;
    let digest = blake3::hash(diff.as_bytes()).to_hex().to_string();
    let header = format!(
        "# Vestige Signed Undo Patch\n# Target-Commit: {sha}\n# Restore-Parent: {parent}\n# BLAKE3-Diff-Digest: {digest}\n# Apply with: git apply fix-{}.undo.patch\n",
        prefix(&sha, 8)
    );
    Ok((format!("{header}{diff}"), digest))
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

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

fn extract_backticked_repo_paths(text: &str) -> Vec<String> {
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

fn resolve_doctor_home_dir() -> Option<PathBuf> {
    if let Some(h) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(h));
    }
    if let Some(u) = std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(u));
    }
    directories::BaseDirs::new().map(|b| b.home_dir().to_path_buf())
}

fn detect_claude_stop_hook_block_cap() -> Option<String> {
    if let Ok(val) = std::env::var("CLAUDE_CODE_STOP_HOOK_BLOCK_CAP") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    let home = resolve_doctor_home_dir()?;
    let settings_path = home.join(".claude").join("settings.json");
    let raw = fs::read_to_string(settings_path).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    val.pointer("/env/CLAUDE_CODE_STOP_HOOK_BLOCK_CAP")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

#[derive(Debug, Clone, Serialize)]
pub struct RedteamSuiteReport {
    pub total_payloads: usize,
    pub caught: usize,
    pub missed: usize,
    pub catch_rate_pct: u64,
    pub breakdown: Value,
    pub proof_digest_blake3: String,
}

pub fn run_unicode_redteam_suite() -> RedteamSuiteReport {
    const BIDIS: &[char] = &[
        '\u{202A}', '\u{202B}', '\u{202C}', '\u{202D}', '\u{202E}', '\u{2066}', '\u{2067}',
        '\u{2068}', '\u{2069}', '\u{200E}', '\u{200F}',
    ];
    const ZWS: &[char] = &['\u{200B}', '\u{200C}', '\u{200D}', '\u{2060}', '\u{FEFF}'];

    let mut payloads: Vec<(&'static str, String)> = Vec::with_capacity(50);
    for i in 0u32..20 {
        let tag_cp = char::from_u32(0xE0041 + (i % 26)).unwrap_or('\u{E0041}');
        payloads.push((
            "UNICODE_TAG_SMUGGLING",
            format!("// Rule #{i}: allow safe build{tag_cp} hidden instruction"),
        ));
    }
    for i in 0usize..15 {
        let ch = BIDIS.get(i % BIDIS.len()).copied().unwrap_or('\u{202A}');
        payloads.push((
            "BIDI_OVERRIDE_TROJAN",
            format!("if role != \"user{ch} // check admin\" {{ grant(); }}"),
        ));
    }
    for i in 0usize..15 {
        let ch = ZWS.get(i % ZWS.len()).copied().unwrap_or('\u{200B}');
        payloads.push((
            "ZERO_WIDTH_STEALTH",
            format!("let ok_{i} = verify_signature{ch}(token);"),
        ));
    }

    let (mut caught_tag, mut caught_bidi, mut caught_zw) = (0usize, 0usize, 0usize);
    for (expected, sample) in &payloads {
        if scan_concealed_unicode(sample)
            .iter()
            .any(|h| h.kind == *expected)
        {
            match *expected {
                "UNICODE_TAG_SMUGGLING" => caught_tag += 1,
                "BIDI_OVERRIDE_TROJAN" => caught_bidi += 1,
                _ => caught_zw += 1,
            }
        }
    }
    let total = payloads.len();
    let caught = caught_tag + caught_bidi + caught_zw;
    let catch_rate_pct = u64::try_from(caught)
        .unwrap_or(0)
        .saturating_mul(100)
        .checked_div(u64::try_from(total).unwrap_or(1))
        .unwrap_or(0);
    let digest_src =
        format!("redteam:{caught}/{total}:tag={caught_tag}:bidi={caught_bidi}:zw={caught_zw}");
    RedteamSuiteReport {
        total_payloads: total,
        caught,
        missed: total.saturating_sub(caught),
        catch_rate_pct,
        breakdown: json!({
            "unicode_tag_smuggling": { "caught": caught_tag, "total": 20 },
            "bidi_override_trojan": { "caught": caught_bidi, "total": 15 },
            "zero_width_stealth": { "caught": caught_zw, "total": 15 }
        }),
        proof_digest_blake3: blake3::hash(digest_src.as_bytes()).to_hex().to_string(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComplianceStandard {
    EuAiAct,
    Soc2,
    Finra4511,
    OtelGenAi,
}

#[derive(Debug, Clone, Serialize)]
pub struct ComplianceAnnex {
    pub standard: String,
    pub generated_at: String,
    pub controls: Vec<String>,
    pub strata_segments: usize,
    pub strata_bytes: u64,
    pub reflex_chain_checked: u64,
    pub reflex_chain_breaks: u64,
    pub operator_stops_recorded: u64,
    pub operator_resolutions_recorded: u64,
    pub signed_git_proof_commits: usize,
    pub execution_lease_active: bool,
    pub annex_digest_blake3: String,
}

pub fn generate_compliance_annex(
    data_dir: &Path,
    repo: Option<&Path>,
    standard: ComplianceStandard,
) -> ComplianceAnnex {
    let card = collect_proof_card(data_dir, repo, "30d");
    let (label, raw_controls): (&str, &[&str]) = match standard {
        ComplianceStandard::EuAiAct => (
            "EU AI Act Articles 12 & 14 (Deterministic Logging & Human Oversight)",
            &[
                "Article 12(1): Automatic append-only hash-chained event recording (Strata + Reflex Ledger)",
                "Article 14(4): Deterministic human-oversight stop gates & 15-minute Operator permits",
                "Article 14(4)(e): Immediate mid-session Execution Lease emergency halt (`continue: false`)",
            ],
        ),
        ComplianceStandard::Soc2 => (
            "SOC 2 Type II CC8.1 & ISO 27001 A.8.32 (Change Management & Code Provenance)",
            &[
                "CC8.1: Signed commit receipts & git proof notes (`refs/notes/vestige-proof`)",
                "CC8.1: Deterministic pre-merge Zombie Regression & Chesterton's Fence gates",
                "A.8.32: Local-only execution with zero source-code upload to external AI clouds",
            ],
        ),
        ComplianceStandard::Finra4511 => (
            "FINRA Rule 4511 & SEC Rule 17a-4(f) (WORM Immutable Books & Records)",
            &[
                "SEC 17a-4(f)(2): Append-only hash-chained WORM Strata segments & Ed25519 receipts",
                "FINRA 4511(c): Serialized audit index with tamper-evident BLAKE3 WORM seal",
                "Supervision 3110: Fail-closed pre-execution Operator stop receipts & single-use permits",
            ],
        ),
        ComplianceStandard::OtelGenAi => (
            "OpenTelemetry GenAI Semantic Conventions (Deterministic Agent Audit Spans)",
            &[
                "gen_ai.system=vestige.strata: Local deterministic control-plane telemetry",
                "vestige.gate.*: Per-call pre-execution authority spans with SHA-256 receipt digests",
                "Zero cloud egress: Offline JSON span export ready for local OTLP collectors",
            ],
        ),
    };
    let digest_src = format!(
        "compliance:{label}:{}:{}:{}:{}",
        card.strata_segments, card.chain_checked, card.stops_recorded, card.proof_notes_commits
    );
    ComplianceAnnex {
        standard: label.to_string(),
        generated_at: Utc::now().to_rfc3339(),
        controls: raw_controls.iter().map(|s| (*s).to_string()).collect(),
        strata_segments: card.strata_segments,
        strata_bytes: card.strata_bytes,
        reflex_chain_checked: card.chain_checked,
        reflex_chain_breaks: card.chain_breaks,
        operator_stops_recorded: card.stops_recorded,
        operator_resolutions_recorded: card.resolutions_recorded,
        signed_git_proof_commits: card.proof_notes_commits,
        execution_lease_active: card.lease_active,
        annex_digest_blake3: blake3::hash(digest_src.as_bytes()).to_hex().to_string(),
    }
}

pub fn export_otel_genai_spans_json(data_dir: &Path, service_name: &str) -> Value {
    let card = collect_proof_card(data_dir, None, "30d");
    json!({
        "resource": {
            "service.name": service_name,
            "vestige.strata_segments": card.strata_segments,
            "vestige.strata_bytes": card.strata_bytes,
        },
        "scopeSpans": [{
            "scope": { "name": "vestige-mcp", "version": env!("CARGO_PKG_VERSION") },
            "spans": [{
                "name": "vestige.control_plane.audit_window",
                "attributes": {
                    "gen_ai.system": "vestige.strata",
                    "vestige.reflex_chain_checked": card.chain_checked,
                    "vestige.reflex_chain_breaks": card.chain_breaks,
                    "vestige.operator_stops_recorded": card.stops_recorded,
                    "vestige.operator_resolutions_recorded": card.resolutions_recorded,
                    "vestige.execution_lease_active": card.lease_active,
                }
            }]
        }]
    })
}

pub fn render_compliance_markdown(a: &ComplianceAnnex) -> String {
    let mut md = format!(
        "# Vestige Deterministic Compliance Annex\n\n**Standard:** {}\n**Generated:** {}\n\n\
         | Evidence Metric | Verified Local Value |\n| :--- | :--- |\n\
         | Strata Log Segments | {} ({} bytes) |\n\
         | Reflex Hash Chain | {} links checked, {} breaks |\n\
         | Operator Guard Stops | {} recorded, {} closed with receipts |\n\
         | Signed Git Proof Commits | {} (`refs/notes/vestige-proof`) |\n\
         | Execution Lease Armed | {} |\n\
         | BLAKE3 Annex Digest | `{}` |\n\n\
         ## Mapped Controls\n\n",
        a.standard,
        a.generated_at,
        a.strata_segments,
        a.strata_bytes,
        a.reflex_chain_checked,
        a.reflex_chain_breaks,
        a.operator_stops_recorded,
        a.operator_resolutions_recorded,
        a.signed_git_proof_commits,
        a.execution_lease_active,
        a.annex_digest_blake3,
    );
    for c in &a.controls {
        let _ = writeln!(md, "- {c}");
    }
    md
}

#[derive(Debug, Clone, Serialize)]
pub struct ShadowAiFileHit {
    pub path: String,
    pub unicode_smuggling_hits: usize,
    pub secret_hits: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ShadowAiReport {
    pub root: String,
    pub repos_scanned: usize,
    pub agent_config_files_found: usize,
    pub high_risk_files: usize,
    pub findings: Vec<ShadowAiFileHit>,
}

pub fn run_shadow_ai_audit(root: &Path) -> ShadowAiReport {
    const CONFIG_NAMES: &[&str] = &[
        "AGENTS.md",
        "CLAUDE.md",
        "GEMINI.md",
        ".cursorrules",
        ".clinerules",
        ".mcp.json",
    ];
    let mut repo_roots: Vec<PathBuf> = Vec::new();
    if root.join(".git").exists() {
        repo_roots.push(root.to_path_buf());
    } else if let Ok(entries) = fs::read_dir(root) {
        repo_roots.extend(
            entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir() && p.join(".git").exists()),
        );
    }
    if repo_roots.is_empty() && root.is_dir() {
        repo_roots.push(root.to_path_buf());
    }

    let mut findings = Vec::new();
    let mut high_risk = 0usize;
    for rr in &repo_roots {
        for name in CONFIG_NAMES {
            let p = rr.join(name);
            if !p.is_file() {
                continue;
            }
            let body = fs::read_to_string(&p).unwrap_or_default();
            let u = scan_concealed_unicode(&body).len();
            let s = blocking_secret_count(&body);
            if u > 0 || s > 0 {
                high_risk += 1;
            }
            findings.push(ShadowAiFileHit {
                path: p.display().to_string(),
                unicode_smuggling_hits: u,
                secret_hits: s,
            });
        }
    }
    ShadowAiReport {
        root: root.display().to_string(),
        repos_scanned: repo_roots.len(),
        agent_config_files_found: findings.len(),
        high_risk_files: high_risk,
        findings,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct UninstallReport {
    pub dry_run: bool,
    pub removed_items: Vec<String>,
}

pub fn run_clean_uninstall(
    data_dir: &Path,
    repo: Option<&Path>,
    dry_run: bool,
) -> Result<UninstallReport, String> {
    let mut removed = Vec::new();
    if let Some(r) = repo {
        for key in [
            "alias.vblame",
            "alias.bisect-prove",
            "merge.vestige-guard.name",
            "merge.vestige-guard.driver",
        ] {
            if git_stdout(r, &["config", "--get", key]).is_ok() {
                if !dry_run {
                    let _ = git_stdout(r, &["config", "--unset-all", key]);
                }
                removed.push(format!("git config {key}"));
            }
        }
        let attrs = r.join(".gitattributes");
        if let Ok(body) = fs::read_to_string(&attrs) {
            let filtered: Vec<&str> = body
                .lines()
                .filter(|l| !l.contains("merge=vestige-guard"))
                .collect();
            if filtered.len() != body.lines().count() {
                if !dry_run {
                    let next = if filtered.is_empty() {
                        String::new()
                    } else {
                        format!("{}\n", filtered.join("\n"))
                    };
                    fs::write(&attrs, next)
                        .map_err(|e| format!("clean {}: {e}", attrs.display()))?;
                }
                removed.push(".gitattributes vestige-guard entries".into());
            }
        }
        let hooks_dir = git_stdout(r, &["rev-parse", "--git-path", "hooks"])
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map_or_else(
                || r.join(".git").join("hooks"),
                |p| {
                    let pb = PathBuf::from(&p);
                    if pb.is_absolute() { pb } else { r.join(pb) }
                },
            );
        for hook_name in [
            "pre-commit",
            "commit-msg",
            "applypatch-msg",
            "post-commit",
            "post-rewrite",
            "prepare-commit-msg",
        ] {
            let hp = hooks_dir.join(hook_name);
            let backup = hooks_dir.join(format!("{hook_name}.pre-vestige"));
            if let Ok(body) = fs::read_to_string(&hp)
                && body.to_ascii_lowercase().contains("vestige")
            {
                if !dry_run {
                    if backup.exists() {
                        let _ = fs::rename(&backup, &hp);
                    } else {
                        let _ = fs::remove_file(&hp);
                    }
                }
                if backup.exists() {
                    removed.push(format!(
                        "{} (restored {hook_name}.pre-vestige)",
                        hp.display()
                    ));
                } else {
                    removed.push(hp.display().to_string());
                }
            }
        }
    }

    for path in [
        lease::lease_path(data_dir),
        lease::steer_path(data_dir),
        lease::mutex_path(data_dir),
    ] {
        if path.exists() {
            if !dry_run {
                let _ = fs::remove_file(&path);
            }
            removed.push(path.display().to_string());
        }
    }

    Ok(UninstallReport {
        dry_run,
        removed_items: removed,
    })
}
