//! Unified imperative Mission Contract capture and `Stop`-gate verification.
//!
//! Shared across `vestige-hook` (`vestige-hook dispatch`) and `vestige-mcp` (`vestige hook dispatch`)
//! so zero logic is duplicated and zero feature skew can occur between standalone and daemon binaries.
//!
//! Eliminates false-positive `MISSION-INCOMPLETE` blocks from:
//! 1. Substring matching inside prose discussions (`"shrinking token cost"`, `"strips out anomalies"`,
//!    `"local"`, `"block"`, `"pipelines"`).
//! 2. Vestige's own auto-projected `<!-- vestige:projection:begin ... -->` .. `<!-- vestige:projection:end -->`
//!    sections in `AGENTS.md`, `CLAUDE.md`, and `GEMINI.md` inflating `git diff --numstat HEAD`.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Maximum consecutive Stop blocks per mission contract before releasing cleanly.
pub const MAX_MISSION_STOP_BLOCKS: u32 = 3;

const fn default_max_stop_blocks() -> u32 {
    MAX_MISSION_STOP_BLOCKS
}

/// Persisted imperative mission contract automatically captured on `UserPromptSubmit`
/// and enforced on `Stop` without requiring the agent to voluntarily register a goal.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissionContract {
    pub session_id: String,
    pub cwd: String,
    pub prompt_excerpt: String,
    pub required_deleted_paths: Vec<String>,
    #[serde(default)]
    pub required_net_loc_negative: bool,
    #[serde(default)]
    pub stop_blocks: u32,
    #[serde(default = "default_max_stop_blocks")]
    pub max_stop_blocks: u32,
    pub active: bool,
    pub created_at: String,
}

/// Deterministic SHA-256 session file path under `dir/<sha24>.json`.
#[must_use]
pub fn mission_file_path(dir: &Path, session_id: &str) -> PathBuf {
    let key = if session_id.trim().is_empty() {
        "default"
    } else {
        session_id.trim()
    };
    let mut hex = String::with_capacity(64);
    for b in Sha256::digest(key.as_bytes()) {
        let _ = std::fmt::Write::write_fmt(&mut hex, format_args!("{b:02x}"));
    }
    dir.join(format!("{}.json", &hex[..24]))
}

fn ascii_words(text: &str) -> Vec<&str> {
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
        .filter(|w| !w.is_empty())
        .collect()
}

fn split_clauses(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = text.as_bytes();
    for (idx, b) in bytes.iter().enumerate() {
        let is_sep = matches!(*b, b'!' | b'?' | b'\n' | b';')
            || (*b == b'.' && bytes.get(idx + 1).is_none_or(u8::is_ascii_whitespace));
        if is_sep {
            if let Some(slice) = text.get(start..idx) {
                out.push(slice);
            }
            start = idx + 1;
        }
    }
    if let Some(tail) = text.get(start..) {
        out.push(tail);
    }
    out
}

fn is_disallowed_target_token(cleaned: &str) -> bool {
    cleaned.is_empty()
        || cleaned.starts_with("http://")
        || cleaned.starts_with("https://")
        || cleaned.contains("..")
        || Path::new(cleaned).is_absolute()
}

fn looks_like_path_token(cleaned: &str, has_trailing_slash: bool, is_dir: bool) -> bool {
    cleaned.contains('/')
        || cleaned.contains('\\')
        || cleaned.contains('.')
        || has_trailing_slash
        || (cleaned.len() >= 3 && is_dir)
}

/// Extract relative paths explicitly targeted for deletion or removal in a user prompt
/// within a 6-token clause window after an imperative deletion verb.
/// Only records paths that exist under `cwd` when the prompt arrives.
#[must_use]
pub fn extract_deletion_targets(prompt: &str, cwd: &Path) -> Vec<String> {
    // hardcode-scan: closed-class (generic repo directory names excluded from bare-word delete capture)
    const GENERIC_DIR_WORDS: &[&str] = &[
        "tests", "test", "hooks", "hook", "docs", "doc", "src", "lib", "bin", "crates", "packages",
        "scripts", "apps", "build", "dist", "target",
    ];

    let mut targets = Vec::new();
    for clause in split_clauses(prompt) {
        let mut tokens_after_delete: Option<usize> = None;
        for raw_tok in clause.split_whitespace() {
            let raw_low = raw_tok
                .trim_matches(|c: char| !c.is_ascii_alphanumeric())
                .to_ascii_lowercase();
            if matches!(
                raw_low.as_str(),
                "delete" | "remove" | "prune" | "purge" | "strip" | "rm"
            ) {
                tokens_after_delete = Some(0);
                continue;
            }
            let Some(dist) = tokens_after_delete else {
                continue;
            };
            if dist > 6 {
                tokens_after_delete = None;
                continue;
            }
            tokens_after_delete = Some(dist + 1);
            let unquoted = raw_tok.trim_matches(|c: char| {
                matches!(c, ',' | ';' | ':' | '(' | ')' | '[' | ']' | '.' | '!' | '?')
            });
            let was_backticked = unquoted.starts_with('`') && unquoted.ends_with('`');
            let has_trailing_slash = unquoted
                .trim_matches(|c: char| matches!(c, '`' | '\'' | '"' | '\\'))
                .ends_with('/')
                || unquoted
                    .trim_matches(|c: char| matches!(c, '`' | '\'' | '"'))
                    .ends_with('\\');
            let cleaned = unquoted
                .trim_matches(|c: char| {
                    matches!(
                        c,
                        '`' | '\''
                            | '"'
                            | ','
                            | ';'
                            | ':'
                            | '('
                            | ')'
                            | '['
                            | ']'
                            | '.'
                            | '!'
                            | '?'
                    )
                })
                .trim_end_matches(['/', '\\']);
            if is_disallowed_target_token(cleaned) {
                continue;
            }
            let is_generic_bare_dir = !has_trailing_slash
                && !was_backticked
                && GENERIC_DIR_WORDS.contains(&cleaned.to_ascii_lowercase().as_str());
            if is_generic_bare_dir {
                continue;
            }
            let target_path = cwd.join(cleaned);
            let looks_like_path =
                looks_like_path_token(cleaned, has_trailing_slash, target_path.is_dir());
            if looks_like_path
                && target_path.exists()
                && !targets.iter().any(|t: &String| t == cleaned)
            {
                targets.push(cleaned.to_string());
            }
        }
    }
    targets
}

/// Word-boundary, clause-scoped check for genuine code-LOC consolidation commands.
///
/// Rejects:
/// - Questions (`trimmed.ends_with('?')`) without concrete deletion targets.
/// - Substring collisions (`"local"`, `"block"`, `"pipelines"`, `"strips"`).
/// - Telemetry/LLM budget phrasing (`"shrinking token cost"`, `"shrink prompt window"`).
#[must_use]
pub fn prompt_requires_net_loc_shrink(prompt: &str, has_concrete_targets: bool) -> bool {
    // hardcode-scan: closed-class (non-code telemetry objects that "shrink" may describe in architecture chat)
    const NON_CODE_SHRINK_OBJECTS: &[&str] = &[
        "token",
        "tokens",
        "cost",
        "costs",
        "prompt",
        "prompts",
        "memory",
        "window",
        "context",
        "budget",
        "latency",
        "payload",
        "wire",
        "footprint",
        "overhead",
    ];
    // hardcode-scan: closed-class (explicit code/LOC nouns establishing a real codebase shrink directive)
    const EXPLICIT_CODE_SHRINK_NOUNS: &[&str] = &[
        "loc",
        "lines",
        "code",
        "codebase",
        "dead-code",
        "crate",
        "crates",
        "files",
        "modules",
    ];

    let trimmed = prompt.trim();
    if trimmed.ends_with('?') && !has_concrete_targets {
        return false;
    }

    for clause in split_clauses(trimmed) {
        let low = clause.to_ascii_lowercase();
        let words = ascii_words(&low);
        if words.is_empty() {
            continue;
        }
        let has_consolidate = words
            .iter()
            .any(|w| matches!(*w, "consolidate" | "consolidation" | "consolidating"));
        let has_shrink = words.iter().any(|w| matches!(*w, "shrink" | "shrinking"));
        if !has_consolidate && !has_shrink {
            continue;
        }

        // Notice third-person descriptive `"strips"` is deliberately excluded: only imperative/infinitive
        // `"strip"` / `"stripping"`, `"delete"` / `"deleting"`, `"remove"` / `"removing"`, `"loc"`, `"lines"`.
        let has_removal_or_loc_word = words.iter().any(|w| {
            matches!(
                *w,
                "delete"
                    | "deleting"
                    | "remove"
                    | "removing"
                    | "strip"
                    | "stripping"
                    | "loc"
                    | "lines"
            )
        });
        if !has_removal_or_loc_word && !has_concrete_targets {
            continue;
        }

        let has_explicit_code_noun = words.iter().any(|w| EXPLICIT_CODE_SHRINK_NOUNS.contains(w));
        let targets_non_code_budget = words.iter().any(|w| NON_CODE_SHRINK_OBJECTS.contains(w));

        // `"shrinking token cost"` without explicit code/LOC target or concrete repo deletion paths is NOT a LOC contract.
        if has_shrink
            && !has_consolidate
            && targets_non_code_budget
            && !has_explicit_code_noun
            && !has_concrete_targets
        {
            continue;
        }

        return true;
    }
    false
}

fn is_projection_instruction_file(rel_path: &str) -> bool {
    let leaf = rel_path
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(rel_path)
        .to_ascii_lowercase();
    matches!(leaf.as_str(), "agents.md" | "claude.md" | "gemini.md")
}

/// Compute `(added_lines_outside_projection, deleted_lines_outside_projection)` for an instruction
/// file (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`) so Vestige's auto-projected
/// `<!-- vestige:projection:begin ... -->` .. `<!-- vestige:projection:end -->` block never poisons
/// `git_net_loc_delta`.
fn non_projection_hunk_delta(cwd: &Path, rel_path: &str) -> Option<(i64, i64)> {
    let disk_text = fs::read_to_string(cwd.join(rel_path)).unwrap_or_default();
    let mut proj_ranges: Vec<(usize, usize)> = Vec::new();
    let mut cur_start: Option<usize> = None;
    for (idx, line) in disk_text.lines().enumerate() {
        let line_no = idx + 1;
        if line.contains("<!-- vestige:projection:begin") {
            cur_start = Some(line_no);
        } else if line.contains("<!-- vestige:projection:end")
            && let Some(s) = cur_start.take()
        {
            proj_ranges.push((s, line_no));
        }
    }
    if let Some(s) = cur_start {
        proj_ranges.push((s, disk_text.lines().count().max(s)));
    }

    let head_out = std::process::Command::new("git")
        .args(["show", &format!("HEAD:{rel_path}")])
        .current_dir(cwd)
        .output()
        .ok();
    let mut old_proj_ranges: Vec<(usize, usize)> = Vec::new();
    if let Some(ho) = head_out
        && ho.status.success()
    {
        let old_text = String::from_utf8_lossy(&ho.stdout);
        let mut old_start: Option<usize> = None;
        for (idx, line) in old_text.lines().enumerate() {
            let line_no = idx + 1;
            if line.contains("<!-- vestige:projection:begin") {
                old_start = Some(line_no);
            } else if line.contains("<!-- vestige:projection:end")
                && let Some(s) = old_start.take()
            {
                old_proj_ranges.push((s, line_no));
            }
        }
        if let Some(s) = old_start {
            old_proj_ranges.push((s, old_text.lines().count().max(s)));
        }
    }

    let out = std::process::Command::new("git")
        .args(["diff", "-U0", "HEAD", "--", rel_path])
        .current_dir(cwd)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }

    let diff_text = String::from_utf8_lossy(&out.stdout);
    let mut manual_add = 0i64;
    let mut manual_del = 0i64;
    let mut old_line = 0usize;
    let mut new_line = 0usize;
    let mut in_hunk = false;

    for raw in diff_text.lines() {
        if let Some(rest) = raw.strip_prefix("@@ ") {
            in_hunk = true;
            // Format: @@ -old_start[,old_count] +new_start[,new_count] @@
            let header = rest.split(" @@").next().unwrap_or("");
            for part in header.split_whitespace() {
                if let Some(o) = part.strip_prefix('-') {
                    old_line = o
                        .split(',')
                        .next()
                        .and_then(|n| n.parse::<usize>().ok())
                        .unwrap_or(1);
                } else if let Some(n) = part.strip_prefix('+') {
                    new_line = n
                        .split(',')
                        .next()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(1);
                }
            }
            continue;
        }
        if !in_hunk {
            continue;
        }
        if let Some(body) = raw.strip_prefix('+') {
            let in_proj = proj_ranges
                .iter()
                .any(|(s, e)| new_line >= *s && new_line <= *e)
                || body.contains("vestige:projection:");
            if !in_proj && !body.trim().is_empty() {
                manual_add += 1;
            } else if !in_proj && body.trim().is_empty() {
                // Ignore a single adjacent blank separator line next to a projection fence
                let adjacent_to_proj = proj_ranges.iter().any(|(s, e)| {
                    new_line.saturating_add(1) == *s || new_line == e.saturating_add(1)
                });
                if !adjacent_to_proj {
                    manual_add += 1;
                }
            }
            new_line += 1;
        } else if let Some(body) = raw.strip_prefix('-') {
            let in_old_proj = old_proj_ranges
                .iter()
                .any(|(s, e)| old_line >= *s && old_line <= *e)
                || body.contains("vestige:projection:");
            if !in_old_proj {
                manual_del += 1;
            }
            old_line += 1;
        }
    }

    Some((manual_add, manual_del))
}

/// Compute `(added, deleted)` lines across `git diff --numstat HEAD`, excluding auto-projected
/// `<!-- vestige:projection:begin ... -->` .. `<!-- vestige:projection:end -->` hunks in
/// `AGENTS.md`, `CLAUDE.md`, and `GEMINI.md`.
#[must_use]
pub fn git_net_loc_delta(cwd: &Path) -> Option<(i64, i64)> {
    let out = std::process::Command::new("git")
        .args(["diff", "--numstat", "HEAD"])
        .current_dir(cwd)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut added = 0i64;
    let mut deleted = 0i64;
    for line in text.lines() {
        let mut parts = line.split('\t');
        let (Some(a_str), Some(d_str), Some(rel_path)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let (Ok(ai), Ok(di)) = (a_str.trim().parse::<i64>(), d_str.trim().parse::<i64>()) else {
            continue;
        };
        let clean_path = rel_path.trim();
        if is_projection_instruction_file(clean_path)
            && let Some((ma, md)) = non_projection_hunk_delta(cwd, clean_path)
        {
            added += ma;
            deleted += md;
        } else {
            added += ai;
            deleted += di;
        }
    }
    Some((added, deleted))
}

/// Automatically capture an imperative mission contract from `UserPromptSubmit` into `dir`.
pub fn capture_mission_from_prompt(
    dir: &Path,
    session_id: &str,
    cwd: &str,
    prompt: &str,
    created_at: impl Into<String>,
) -> Option<MissionContract> {
    let cwd_path = Path::new(cwd.trim());
    if !cwd_path.is_dir() {
        return None;
    }
    let targets = extract_deletion_targets(prompt, cwd_path);
    let need_shrink = prompt_requires_net_loc_shrink(prompt, !targets.is_empty());
    if targets.is_empty() && !need_shrink {
        return None;
    }
    let excerpt: String = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    let contract = MissionContract {
        session_id: session_id.to_string(),
        cwd: cwd.to_string(),
        prompt_excerpt: excerpt.chars().take(240).collect(),
        required_deleted_paths: targets,
        required_net_loc_negative: need_shrink,
        stop_blocks: 0,
        max_stop_blocks: MAX_MISSION_STOP_BLOCKS,
        active: true,
        created_at: created_at.into(),
    };
    let path = mission_file_path(dir, session_id);
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(text) = serde_json::to_string_pretty(&contract) {
        let _ = fs::write(&path, text);
    }
    Some(contract)
}

/// Verify an active mission contract on `Stop`. Enforces up to `max_stop_blocks` (default 3)
/// even when `stop_hook_active` is true so an agent cannot escape after 1 incomplete retry.
pub fn verify_mission_on_stop(dir: &Path, session_id: &str) -> Option<String> {
    let path = mission_file_path(dir, session_id);
    let raw = fs::read_to_string(&path).ok()?;
    let mut contract: MissionContract = serde_json::from_str(&raw).ok()?;
    if !contract.active {
        return None;
    }
    let max_blocks = if contract.max_stop_blocks == 0 {
        MAX_MISSION_STOP_BLOCKS
    } else {
        contract.max_stop_blocks
    };
    if contract.stop_blocks >= max_blocks {
        contract.active = false;
        if let Ok(text) = serde_json::to_string_pretty(&contract) {
            let _ = fs::write(&path, text);
        }
        return None;
    }
    let cwd = Path::new(&contract.cwd);
    let mut failures: Vec<String> = Vec::new();
    let remaining: Vec<String> = contract
        .required_deleted_paths
        .iter()
        .filter(|rel| cwd.join(rel).exists())
        .cloned()
        .collect();
    if !remaining.is_empty() {
        failures.push(format!(
            "{} target(s) requested for removal still exist on disk ({})",
            remaining.len(),
            remaining.join(", ")
        ));
    }
    if contract.required_net_loc_negative
        && let Some((added, deleted)) = git_net_loc_delta(cwd)
        && added >= deleted
    {
        failures.push(format!(
            "consolidation contract requires negative net LOC, got +{added}/-{deleted}"
        ));
    }
    if failures.is_empty() {
        contract.active = false;
        if let Ok(text) = serde_json::to_string_pretty(&contract) {
            let _ = fs::write(&path, text);
        }
        return None;
    }
    contract.stop_blocks = contract.stop_blocks.saturating_add(1);
    if let Ok(text) = serde_json::to_string_pretty(&contract) {
        let _ = fs::write(&path, text);
    }
    Some(format!(
        "Mission contract unfinished (block {}/{}): {}. Complete the mission before stopping.",
        contract.stop_blocks,
        max_blocks,
        failures.join("; ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn word_boundaries_and_non_code_budget_phrases_never_arm_false_shrink_contracts() {
        assert!(!prompt_requires_net_loc_shrink(
            "We are shrinking token cost down to zero while Bartlett systematically strips out weird high-information anomalies across local pipelines and block caches",
            false
        ));
        assert!(!prompt_requires_net_loc_shrink(
            "Should we consolidate the local memory pipelines later?",
            false
        ));
        assert!(prompt_requires_net_loc_shrink(
            "Consolidate the Rust crates and delete dead lines of code.",
            false
        ));
        assert!(prompt_requires_net_loc_shrink(
            "Shrink codebase LOC by removing unused helpers.",
            false
        ));
    }

    #[test]
    fn vestige_auto_projection_in_agents_md_evaluates_to_zero_loc_delta() {
        let repo = tempdir().expect("repo");
        let run_git = |args: &[&str]| {
            let status = std::process::Command::new("git")
                .args(args)
                .current_dir(repo.path())
                .status()
                .expect("git");
            assert!(status.success());
        };
        fs::write(
            repo.path().join("AGENTS.md"),
            "# Agent Guidance\n\nKeep code clean.\n",
        )
        .expect("write initial AGENTS.md");
        fs::write(
            repo.path().join("lib.rs"),
            "pub fn a() {}\npub fn b() {}\npub fn c() {}\n",
        )
        .expect("write lib.rs");
        run_git(&["init", "-q"]);
        run_git(&["config", "user.email", "test@vestige.local"]);
        run_git(&["config", "user.name", "Vestige Test"]);
        run_git(&["add", "."]);
        run_git(&["commit", "-q", "-m", "init"]);

        // Append a +30-line Vestige auto-projection block into AGENTS.md without touching code:
        let mut projected = String::from(
            "# Agent Guidance\n\nKeep code clean.\n\n<!-- vestige:projection:begin scope=user format=claude-md -->\n",
        );
        for idx in 0..28 {
            projected.push_str(&format!("- mem-{idx:016x}: projected rule line {idx}\n"));
        }
        projected.push_str("<!-- vestige:projection:end -->\n");
        fs::write(repo.path().join("AGENTS.md"), &projected).expect("write projected AGENTS.md");

        assert_eq!(
            git_net_loc_delta(repo.path()),
            Some((0, 0)),
            "auto-projected AGENTS.md block must evaluate to +0/-0 agent LOC"
        );

        // Shrinking lib.rs by 2 lines while +30 projected lines sit in AGENTS.md must satisfy net-LOC shrink!
        fs::write(repo.path().join("lib.rs"), "pub fn a() {}\n").expect("shrink lib.rs");
        assert_eq!(git_net_loc_delta(repo.path()), Some((0, 2)));
    }

    #[test]
    fn split_clauses_preserves_dotted_filenames_and_splits_sentence_boundaries() {
        assert_eq!(
            split_clauses("ab. cd!ef;gh\nij?"),
            vec!["ab", " cd", "ef", "gh", "ij", ""]
        );
        assert_eq!(
            split_clauses("delete hooks/save-gate.py right now"),
            vec!["delete hooks/save-gate.py right now"]
        );
        assert_eq!(
            split_clauses("delete hooks/save-gate.py."),
            vec!["delete hooks/save-gate.py", ""]
        );
    }

    #[test]
    fn helpers_and_mission_path_enforce_exact_boundaries() {
        let dir = tempdir().expect("dir");
        let p1 = mission_file_path(dir.path(), "sess-1");
        let p2 = mission_file_path(dir.path(), "sess-2");
        let p_blank = mission_file_path(dir.path(), "   ");
        let p_default = mission_file_path(dir.path(), "default");
        assert!(p1.starts_with(dir.path()));
        assert_eq!(p1.extension().and_then(|e| e.to_str()), Some("json"));
        assert_ne!(p1, p2);
        assert_eq!(p_blank, p_default);

        // Serde default_max_stop_blocks must default to MAX_MISSION_STOP_BLOCKS (3).
        let minimal_json = r#"{"session_id":"s","cwd":".","prompt_excerpt":"x","required_deleted_paths":[],"active":true,"created_at":"t"}"#;
        let parsed: MissionContract = serde_json::from_str(minimal_json).expect("deserialize");
        assert_eq!(parsed.max_stop_blocks, MAX_MISSION_STOP_BLOCKS);
        assert_eq!(parsed.max_stop_blocks, 3);

        // Disallowed tokens: empty, http, https, parent traversal, absolute.
        assert!(is_disallowed_target_token(""));
        assert!(is_disallowed_target_token("http://example.com/a"));
        assert!(is_disallowed_target_token("https://example.com/a"));
        assert!(is_disallowed_target_token("../escape.rs"));
        assert!(is_disallowed_target_token(
            dir.path().to_str().expect("utf8 path")
        ));
        assert!(!is_disallowed_target_token("src/lib.rs"));

        // Path-token heuristics across every disjunct and exact length boundary 2 vs 3.
        assert!(looks_like_path_token("sub/Makefile", false, false));
        assert!(looks_like_path_token("sub\\Makefile", false, false));
        assert!(looks_like_path_token("README.md", false, false));
        assert!(looks_like_path_token("ab", true, false));
        assert!(looks_like_path_token("old", false, true));
        assert!(!looks_like_path_token("ab", false, true));
        assert!(!looks_like_path_token("foo", false, false));

        // Projection instruction file allowlist vs regular code files.
        assert!(is_projection_instruction_file("AGENTS.md"));
        assert!(is_projection_instruction_file("docs/CLAUDE.md"));
        assert!(is_projection_instruction_file("sub\\GEMINI.md"));
        assert!(!is_projection_instruction_file("src/lib.rs"));
    }

    #[test]
    fn extract_deletion_targets_handles_compound_dotted_paths_windows_and_filters() {
        let root = tempdir().expect("root");
        let ws = root.path().join("workspace");
        fs::create_dir_all(ws.join("operator-lite")).expect("op-lite");
        fs::create_dir_all(ws.join("hooks")).expect("hooks");
        fs::create_dir_all(ws.join("old")).expect("old");
        fs::create_dir_all(ws.join("ab")).expect("ab");
        fs::create_dir_all(ws.join("sub")).expect("sub");
        fs::write(ws.join("hooks").join("save-gate.py"), "# legacy\n").expect("save-gate");
        fs::write(ws.join("sub").join("Makefile"), "all:\n").expect("makefile");
        fs::write(ws.join("at_six.rs"), "// 6\n").expect("at6");
        fs::write(ws.join("at_seven.rs"), "// 7\n").expect("at7");
        fs::write(ws.join("README.md"), "# hi\n").expect("readme");
        fs::write(ws.join("foo"), "plain file\n").expect("foo");
        fs::write(root.path().join("outside.rs"), "// outside\n").expect("outside");

        // Compound dotted filename + trailing-slash dir both captured in order.
        assert_eq!(
            extract_deletion_targets(
                "Execute mega consolidation: delete operator-lite/ and hooks/save-gate.py right now",
                &ws
            ),
            vec![
                "operator-lite".to_string(),
                "hooks/save-gate.py".to_string()
            ]
        );

        // Punctuated verb (`delete:`), 6-token window exact boundary (dist 6 included, dist 7 excluded).
        assert_eq!(
            extract_deletion_targets(
                "delete: one two three four five six at_six.rs at_seven.rs",
                &ws
            ),
            vec!["at_six.rs".to_string()]
        );

        // Generic bare dir `hooks` skipped unless backticked or given trailing slash (forward or backslash).
        assert!(extract_deletion_targets("delete hooks", &ws).is_empty());
        assert!(extract_deletion_targets("delete `hooks", &ws).is_empty());
        assert_eq!(
            extract_deletion_targets("delete `hooks`", &ws),
            vec!["hooks".to_string()]
        );
        assert_eq!(
            extract_deletion_targets("delete hooks/", &ws),
            vec!["hooks".to_string()]
        );
        assert_eq!(
            extract_deletion_targets("delete hooks\\", &ws),
            vec!["hooks".to_string()]
        );

        // Non-generic 3-char dir captured, 2-char dir needs trailing slash, plain 3-char file skipped.
        assert_eq!(
            extract_deletion_targets("delete old ab foo sub/Makefile", &ws),
            vec!["old".to_string(), "sub/Makefile".to_string()]
        );
        assert_eq!(
            extract_deletion_targets("delete ab/", &ws),
            vec!["ab".to_string()]
        );

        // Duplicates collapsed, missing files ignored, traversal and absolute paths rejected.
        let abs_existing = ws.join("README.md");
        let prompt = format!(
            "delete README.md and README.md ghost.rs ../outside.rs {}",
            abs_existing.display()
        );
        assert_eq!(
            extract_deletion_targets(&prompt, &ws),
            vec!["README.md".to_string()]
        );
    }

    #[test]
    fn prompt_requires_net_loc_shrink_covers_all_guard_branches() {
        assert!(!prompt_requires_net_loc_shrink("", true));
        assert!(!prompt_requires_net_loc_shrink("   ", false));
        assert!(prompt_requires_net_loc_shrink(
            "Consolidate and delete dead lines?",
            true
        ));
        assert!(prompt_requires_net_loc_shrink(
            "Consolidate the architecture",
            true
        ));
        assert!(prompt_requires_net_loc_shrink(
            "Consolidate and shrink token cost by deleting it",
            false
        ));
        assert!(prompt_requires_net_loc_shrink(
            "Shrink token cost and delete lines",
            false
        ));
        assert!(prompt_requires_net_loc_shrink(
            "Shrink token cost and remove it",
            true
        ));
        assert!(!prompt_requires_net_loc_shrink(
            "Should we consolidate the crate and delete dead lines of code?",
            false
        ));
    }

    #[test]
    fn non_projection_hunk_delta_and_git_net_loc_delta_track_manual_and_projected_edits() {
        let repo = tempdir().expect("repo");
        let run_git = |args: &[&str]| {
            let status = std::process::Command::new("git")
                .args(args)
                .current_dir(repo.path())
                .status()
                .expect("git");
            assert!(status.success(), "git {args:?} failed");
        };

        // Initial AGENTS.md has asymmetric manual lines above (1 deleted) and below (2 deleted)
        // an existing 3-rule projection block so boundary mutations cannot cancel out.
        let initial_agents = [
            "# Agent Guidance",
            "Header two",
            "Header three",
            "<!-- vestige:projection:begin scope=user -->",
            "- old projected rule 1",
            "- old projected rule 2",
            "- old projected rule 3",
            "<!-- vestige:projection:end -->",
            "Footer nine",
            "Footer ten",
            "Footer eleven",
            "",
        ]
        .join("\n");
        let initial_claude = ["# Claude", "Keep one", "Drop c1", "Drop c2", ""].join("\n");
        let initial_lib = "a\nb\nc\nd\ne\n";
        let initial_other = "x\ny\nz\nw\n";

        fs::write(repo.path().join("AGENTS.md"), &initial_agents).expect("AGENTS.md");
        fs::write(repo.path().join("CLAUDE.md"), &initial_claude).expect("CLAUDE.md");
        fs::write(repo.path().join("lib.rs"), initial_lib).expect("lib.rs");
        fs::write(repo.path().join("other.rs"), initial_other).expect("other.rs");

        run_git(&["init", "-q"]);
        run_git(&["config", "user.email", "test@vestige.local"]);
        run_git(&["config", "user.name", "Vestige Test"]);
        run_git(&["add", "."]);
        run_git(&["commit", "-q", "-m", "init"]);

        // Edit AGENTS.md with a contiguous hunk spanning manual line 3 across projection lines 4..7:
        // - Delete Header three (1 manual del above projection) + old projection begin & 3 rules (+0/-0)
        // - Add Manual top 1, blank, Manual top 2, blank, Manual top 3 (+5 manual adds)
        // - Add blank immediately before projection begin (adjacent -> +0)
        // - Add 2 new projected lines + 1 blank inside projection (+0/-0)
        // - Add blank immediately after projection end (adjacent -> +0)
        // - Delete Footer ten & Footer eleven (2 manual dels below projection -> total 3 manual dels)
        let updated_agents = [
            "# Agent Guidance",
            "Header two",
            "Manual top 1",
            "",
            "Manual top 2",
            "",
            "Manual top 3",
            "",
            "<!-- vestige:projection:begin scope=user -->",
            "- new projected rule 1",
            "",
            "- new projected rule 2",
            "<!-- vestige:projection:end -->",
            "",
            "Footer nine",
            "",
        ]
        .join("\n");
        fs::write(repo.path().join("AGENTS.md"), &updated_agents).expect("update AGENTS.md");
        // Verify AGENTS.md exact non-projection delta: +5 (3 non-blank + 2 non-adjacent blanks) / -3 (1 above + 2 below).
        assert_eq!(
            non_projection_hunk_delta(repo.path(), "AGENTS.md"),
            Some((5, 3))
        );

        // Edit CLAUDE.md (+2/-2 manual), lib.rs (+3/-2), other.rs (+2/-3) so every += accumulates from >0.
        let updated_claude = "# Claude\nKeep one\nAdd c1\nAdd c2\n";
        fs::write(repo.path().join("CLAUDE.md"), updated_claude).expect("update CLAUDE.md");
        fs::write(repo.path().join("lib.rs"), "a\nb\nc\nn1\nn2\nn3\n").expect("update lib.rs");
        fs::write(repo.path().join("other.rs"), "x\nm1\nm2\n").expect("update other.rs");

        // Total expected: added = 5 + 2 + 3 + 2 = 12, deleted = 3 + 2 + 2 + 3 = 10.
        assert_eq!(git_net_loc_delta(repo.path()), Some((12, 10)));

        // Single contiguous deletion hunk starting inside old_proj_ranges (line 4) and crossing
        // past projection end (line 8) into manual Footer nine (line 9): proves old_line advances
        // past line 8 so manual Footer nine is counted (+0/-1), killing old_line *= 1.
        let cross_end_agents = [
            "# Agent Guidance",
            "Header two",
            "Header three",
            "Footer ten",
            "Footer eleven",
            "",
        ]
        .join("\n");
        fs::write(repo.path().join("AGENTS.md"), &cross_end_agents)
            .expect("write cross-end AGENTS.md");
        assert_eq!(
            non_projection_hunk_delta(repo.path(), "AGENTS.md"),
            Some((0, 1))
        );
    }

    #[test]
    fn capture_and_verify_mission_cover_all_lifecycle_and_stop_branches() {
        let repo = tempdir().expect("repo");
        let missions = tempdir().expect("missions");
        let run_git = |args: &[&str]| {
            let status = std::process::Command::new("git")
                .args(args)
                .current_dir(repo.path())
                .status()
                .expect("git");
            assert!(status.success());
        };
        let dead_file = repo.path().join("dead.rs");
        fs::write(&dead_file, "fn d1() {}\nfn d2() {}\n").expect("dead.rs");
        fs::write(repo.path().join("keep.rs"), "fn k1() {}\nfn k2() {}\n").expect("keep.rs");
        run_git(&["init", "-q"]);
        run_git(&["config", "user.email", "test@vestige.local"]);
        run_git(&["config", "user.name", "Vestige Test"]);
        run_git(&["add", "."]);
        run_git(&["commit", "-q", "-m", "init"]);

        let cwd = repo.path().to_str().expect("utf8");

        // Reject blank cwd, missing cwd (even on shrink-only prompts), and non-mission prompts.
        assert!(
            capture_mission_from_prompt(
                missions.path(),
                "s0",
                "",
                "Consolidate the crate and delete dead lines of code",
                "t"
            )
            .is_none()
        );
        let missing_dir = repo.path().join("does-not-exist");
        assert!(
            capture_mission_from_prompt(
                missions.path(),
                "s0",
                missing_dir.to_str().expect("utf8"),
                "Consolidate the crate and delete dead lines of code",
                "t"
            )
            .is_none()
        );
        assert!(
            capture_mission_from_prompt(missions.path(), "s0", cwd, "Explain this module", "t")
                .is_none()
        );

        // Missing mission file returns None on Stop.
        assert!(verify_mission_on_stop(missions.path(), "no-such-session").is_none());

        // Question with concrete target still arms shrink (`!targets.is_empty()` == true).
        let q_contract = capture_mission_from_prompt(
            missions.path(),
            "s-q",
            cwd,
            "Consolidate and remove dead.rs?",
            "t",
        )
        .expect("question with concrete target arms");
        assert_eq!(
            q_contract.required_deleted_paths,
            vec!["dead.rs".to_string()]
        );
        assert!(q_contract.required_net_loc_negative);

        // Shrink-only mission with zero deletion targets.
        let shrink_only = capture_mission_from_prompt(
            missions.path(),
            "s-shrink",
            cwd,
            "Consolidate the crate and delete dead lines of code",
            "t",
        )
        .expect("shrink-only arms");
        assert!(shrink_only.required_deleted_paths.is_empty());
        assert!(shrink_only.required_net_loc_negative);

        // When added == deleted (+2/-2, net 0), verify_mission_on_stop MUST block (`added >= deleted`).
        fs::write(
            repo.path().join("keep.rs"),
            "fn k1_new() {}\nfn k2_new() {}\n",
        )
        .expect("even edit");
        let even_block =
            verify_mission_on_stop(missions.path(), "s-shrink").expect("net zero LOC must block");
        assert!(even_block.contains("negative net LOC"), "{even_block}");

        // When added < deleted (+0/-1, net -1), verify_mission_on_stop allows and closes mission.
        fs::write(repo.path().join("keep.rs"), "fn k1() {}\n").expect("shrink edit");
        assert!(verify_mission_on_stop(missions.path(), "s-shrink").is_none());
        // Calling again on now-inactive mission returns None immediately (`!contract.active`).
        assert!(verify_mission_on_stop(missions.path(), "s-shrink").is_none());

        // Deletion-only mission with max_stop_blocks == 0 falls back to MAX_MISSION_STOP_BLOCKS (3).
        let del_only =
            capture_mission_from_prompt(missions.path(), "s-del", cwd, "delete dead.rs", "t")
                .expect("deletion-only arms");
        assert!(!del_only.required_net_loc_negative);
        let del_path = mission_file_path(missions.path(), "s-del");
        let mut custom = del_only.clone();
        custom.max_stop_blocks = 0;
        custom.stop_blocks = 1;
        fs::write(&del_path, serde_json::to_string(&custom).expect("json")).expect("write");
        let b2 = verify_mission_on_stop(missions.path(), "s-del").expect("block 2/3");
        assert!(b2.contains("block 2/3"), "{b2}");
        assert!(b2.contains("dead.rs"), "{b2}");
        let b3 = verify_mission_on_stop(missions.path(), "s-del").expect("block 3/3");
        assert!(b3.contains("block 3/3"), "{b3}");
        // At stop_blocks == max_blocks (3 == 3), mission auto-releases with None (`>=` boundary).
        assert!(verify_mission_on_stop(missions.path(), "s-del").is_none());
    }
}
