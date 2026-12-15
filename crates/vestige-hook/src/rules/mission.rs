//! Unified imperative Mission Contract capture and `Stop`-gate verification.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const MAX_MISSION_STOP_BLOCKS: u32 = 3;

const fn default_max_stop_blocks() -> u32 {
    MAX_MISSION_STOP_BLOCKS
}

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

fn write_contract(path: &Path, contract: &MissionContract) {
    if let Ok(text) = serde_json::to_string_pretty(contract) {
        let _ = fs::write(path, text);
    }
}

#[must_use]
pub fn mission_file_path(dir: &Path, session_id: &str) -> PathBuf {
    let key = if session_id.trim().is_empty() {
        "default"
    } else {
        session_id.trim()
    };
    let mut hex = String::with_capacity(64);
    for b in Sha256::digest(key.as_bytes()) {
        let _ = write!(hex, "{b:02x}");
    }
    dir.join(format!("{}.json", hex.get(..24).unwrap_or(&hex)))
}

fn split_clauses(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = text.as_bytes();
    for (idx, b) in bytes.iter().enumerate() {
        if matches!(*b, b'!' | b'?' | b'\n' | b';')
            || (*b == b'.' && bytes.get(idx + 1).is_none_or(u8::is_ascii_whitespace))
        {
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
            let unquoted = raw_tok.trim_matches([',', ';', ':', '(', ')', '[', ']', '.', '!', '?']);
            let was_backticked = unquoted.starts_with('`') && unquoted.ends_with('`');
            let has_trailing_slash = unquoted.trim_matches(['`', '\'', '"', '\\']).ends_with('/')
                || unquoted.trim_matches(['`', '\'', '"']).ends_with('\\');
            let cleaned = unquoted
                .trim_matches([
                    '`', '\'', '"', ',', ';', ':', '(', ')', '[', ']', '.', '!', '?',
                ])
                .trim_end_matches(['/', '\\']);
            if cleaned.is_empty()
                || cleaned.starts_with("http://")
                || cleaned.starts_with("https://")
                || cleaned.contains("..")
                || Path::new(cleaned).is_absolute()
                || (!has_trailing_slash
                    && !was_backticked
                    && GENERIC_DIR_WORDS.contains(&cleaned.to_ascii_lowercase().as_str()))
            {
                continue;
            }
            let target_path = cwd.join(cleaned);
            let looks_like_path = cleaned.contains(['/', '\\', '.'])
                || has_trailing_slash
                || (cleaned.len() >= 3 && target_path.is_dir());
            if looks_like_path && target_path.exists() && !targets.iter().any(|t| t == cleaned) {
                targets.push(cleaned.to_string());
            }
        }
    }
    targets
}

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
        let words: Vec<&str> = low
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
            .filter(|w| !w.is_empty())
            .collect();
        let has_consolidate = words
            .iter()
            .any(|w| matches!(*w, "consolidate" | "consolidation" | "consolidating"));
        let has_shrink = words.iter().any(|w| matches!(*w, "shrink" | "shrinking"));
        if !has_consolidate && !has_shrink {
            continue;
        }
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
        if has_shrink
            && !has_consolidate
            && words.iter().any(|w| NON_CODE_SHRINK_OBJECTS.contains(w))
            && !words.iter().any(|w| EXPLICIT_CODE_SHRINK_NOUNS.contains(w))
            && !has_concrete_targets
        {
            continue;
        }
        return true;
    }
    false
}

fn projection_ranges(text: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut total_lines = 0usize;
    for (idx, line) in text.lines().enumerate() {
        let line_no = idx + 1;
        total_lines = line_no;
        if line.contains("<!-- vestige:projection:begin") {
            cur_start = Some(line_no);
        } else if line.contains("<!-- vestige:projection:end")
            && let Some(s) = cur_start.take()
        {
            ranges.push((s, line_no));
        }
    }
    if let Some(s) = cur_start {
        ranges.push((s, total_lines.max(s)));
    }
    ranges
}

fn non_projection_hunk_delta(cwd: &Path, rel_path: &str) -> Option<(i64, i64)> {
    let proj_ranges =
        projection_ranges(&fs::read_to_string(cwd.join(rel_path)).unwrap_or_default());
    let old_proj_ranges = Command::new("git")
        .args(["show", &format!("HEAD:{rel_path}")])
        .current_dir(cwd)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map_or_default(|o| projection_ranges(&String::from_utf8_lossy(&o.stdout)));

    let out = Command::new("git")
        .args(["diff", "-U0", "HEAD", "--", rel_path])
        .current_dir(cwd)
        .output()
        .ok()
        .filter(|o| o.status.success())?;

    let diff_text = String::from_utf8_lossy(&out.stdout);
    let (mut manual_add, mut manual_del) = (0i64, 0i64);
    let (mut old_line, mut new_line, mut in_hunk) = (0usize, 0usize, false);
    let parse_start = |s: &str| {
        s.split(',')
            .next()
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or(1)
    };
    for raw in diff_text.lines() {
        if let Some(rest) = raw.strip_prefix("@@ ") {
            in_hunk = true;
            for part in rest.split(" @@").next().unwrap_or("").split_whitespace() {
                if let Some(o) = part.strip_prefix('-') {
                    old_line = parse_start(o);
                } else if let Some(n) = part.strip_prefix('+') {
                    new_line = parse_start(n);
                }
            }
        } else if in_hunk && let Some(body) = raw.strip_prefix('+') {
            let in_proj = proj_ranges
                .iter()
                .any(|&(s, e)| (s..=e).contains(&new_line))
                || body.contains("vestige:projection:");
            let adj_blank = body.trim().is_empty()
                && proj_ranges.iter().any(|&(s, e)| {
                    new_line.saturating_add(1) == s || new_line == e.saturating_add(1)
                });
            if !in_proj && !adj_blank {
                manual_add += 1;
            }
            new_line += 1;
        } else if in_hunk && let Some(body) = raw.strip_prefix('-') {
            let in_old = old_proj_ranges
                .iter()
                .any(|&(s, e)| (s..=e).contains(&old_line))
                || body.contains("vestige:projection:");
            if !in_old {
                manual_del += 1;
            }
            old_line += 1;
        }
    }
    Some((manual_add, manual_del))
}

#[must_use]
pub fn git_net_loc_delta(cwd: &Path) -> Option<(i64, i64)> {
    let out = Command::new("git")
        .args(["diff", "--numstat", "HEAD"])
        .current_dir(cwd)
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    let (mut added, mut deleted) = (0i64, 0i64);
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let mut parts = line.split('\t');
        let (Some(a_s), Some(d_s), Some(rel)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let (Ok(ai), Ok(di)) = (a_s.trim().parse::<i64>(), d_s.trim().parse::<i64>()) else {
            continue;
        };
        let clean_path = rel.trim();
        let leaf = clean_path
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(clean_path)
            .to_ascii_lowercase();
        let (da, dd) = if matches!(leaf.as_str(), "agents.md" | "claude.md" | "gemini.md")
            && let Some(pair) = non_projection_hunk_delta(cwd, clean_path)
        {
            pair
        } else {
            (ai, di)
        };
        added += da;
        deleted += dd;
    }
    Some((added, deleted))
}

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
    let excerpt = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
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
    write_contract(&path, &contract);
    Some(contract)
}

pub fn verify_mission_on_stop(dir: &Path, session_id: &str) -> Option<String> {
    let path = mission_file_path(dir, session_id);
    let mut contract: MissionContract =
        serde_json::from_str(&fs::read_to_string(&path).ok()?).ok()?;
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
        write_contract(&path, &contract);
        return None;
    }
    let cwd = Path::new(&contract.cwd);
    let mut failures = Vec::new();
    let remaining: Vec<&str> = contract
        .required_deleted_paths
        .iter()
        .map(String::as_str)
        .filter(|rel| cwd.join(rel).exists())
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
        write_contract(&path, &contract);
        return None;
    }
    contract.stop_blocks = contract.stop_blocks.saturating_add(1);
    write_contract(&path, &contract);
    Some(format!(
        "Mission contract unfinished (block {}/{max_blocks}): {}. Complete the mission before stopping.",
        contract.stop_blocks,
        failures.join("; ")
    ))
}
