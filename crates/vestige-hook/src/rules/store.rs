//! Atomic `O(1)` incremental disk snapshot (`<data_dir>/rules/compiled_rules.json`),
//! multi-store rule merging, and shell outbound-copy flag extraction (`gh`, `git commit`).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

use crate::rules::compiler::compile_memory_to_rules;
use crate::rules::{CompiledRule, CompiledRuleSet, RuleSurface};

const SNAPSHOT_REL_DIR: &str = "rules";
const SNAPSHOT_FILENAME: &str = "compiled_rules.json";
const MAX_READ_BODY_FILE_BYTES: usize = 256 * 1024;

/// Active schema version for `compiled_rules.json`. Snapshots with an older
/// `schema_version` are treated as stale so upgrades recompile cleanly from Strata.
pub const RULES_SCHEMA_VERSION: u32 = 3;

/// Canonical path to the active compiled rule snapshot inside `data_dir`.
pub fn rules_snapshot_path(data_dir: &Path) -> PathBuf {
    data_dir.join(SNAPSHOT_REL_DIR).join(SNAPSHOT_FILENAME)
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

fn canonical_rules_sha256(rules: &[CompiledRule]) -> String {
    use std::fmt::Write as _;
    let serialized = serde_json::to_vec(rules).unwrap_or_default();
    let digest = Sha256::digest(&serialized);
    let mut hex = String::with_capacity(64);
    for b in &digest {
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

/// Loads `compiled_rules.json` from `data_dir`, returning an empty rule set if missing,
/// corrupt, or built under an older rule-compiler `schema_version`.
pub fn load_snapshot(data_dir: &Path) -> CompiledRuleSet {
    let path = rules_snapshot_path(data_dir);
    let Ok(raw) = fs::read_to_string(&path) else {
        return CompiledRuleSet::default();
    };
    let Ok(parsed) = serde_json::from_str::<CompiledRuleSet>(&raw) else {
        return CompiledRuleSet::default();
    };
    if parsed.schema_version < RULES_SCHEMA_VERSION {
        return CompiledRuleSet::default();
    }
    if parsed.sha256 != canonical_rules_sha256(&parsed.rules) {
        return CompiledRuleSet::default();
    }
    parsed
}

fn holds_vestige_store(dir: &Path) -> bool {
    dir.join("vestige.db").is_file()
        || dir.join("rules").join("compiled_rules.json").is_file()
        || (dir.join("log").is_dir()
            && ["store.meta", "actor.key", "receipt-signing.key"]
                .iter()
                .any(|name| dir.join(name).is_file()))
}

fn resolve_home_dir() -> PathBuf {
    for key in ["HOME", "USERPROFILE"] {
        if let Ok(v) = std::env::var(key)
            && !v.trim().is_empty()
        {
            return PathBuf::from(v);
        }
    }
    PathBuf::from(".")
}

/// Platform default store directory matching `vestige_core::data_dir::default_data_dir()`
/// without pulling external directory crates into `vestige-rules` or `vestige-hook`.
pub fn platform_default_data_dir() -> PathBuf {
    if let Ok(raw) = std::env::var("VESTIGE_DATA_DIR") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    let home = resolve_home_dir();
    if cfg!(target_os = "macos") {
        home.join("Library")
            .join("Application Support")
            .join("com.vestige.core")
    } else if cfg!(windows) {
        let appdata = std::env::var("APPDATA")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map_or_else(|| home.join("AppData").join("Roaming"), PathBuf::from);
        appdata.join("vestige").join("core").join("data")
    } else {
        let xdg_base = std::env::var("XDG_DATA_HOME")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map_or_else(|| home.join(".local").join("share"), PathBuf::from);
        let preferred = xdg_base.join("vestige");
        let legacy = xdg_base.join("core");
        if !holds_vestige_store(&preferred) && holds_vestige_store(&legacy) {
            legacy
        } else {
            preferred
        }
    }
}

/// Discovers optional secondary store paths from `~/.vestige/stores.json` (both `"path"` and `"data_dir"` keys)
/// plus legacy `~/.vestige/store` when present.
pub fn discover_registered_store_dirs(home_dir: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let reg = std::env::var("VESTIGE_STORES_REGISTRY")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map_or_else(
            || home_dir.join(".vestige").join("stores.json"),
            PathBuf::from,
        );
    if let Ok(raw) = fs::read_to_string(reg)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
    {
        let arr_opt = val
            .as_array()
            .or_else(|| val.get("stores").and_then(|v| v.as_array()));
        if let Some(arr) = arr_opt {
            for item in arr {
                if let Some(s) = item
                    .as_str()
                    .or_else(|| item.get("path").and_then(|v| v.as_str()))
                    .or_else(|| item.get("data_dir").and_then(|v| v.as_str()))
                {
                    let p = PathBuf::from(s);
                    if p.exists() && !dirs.contains(&p) {
                        dirs.push(p);
                    }
                }
            }
        }
    }
    let legacy_dot_vestige = home_dir.join(".vestige").join("store");
    if holds_vestige_store(&legacy_dot_vestige) && !dirs.contains(&legacy_dot_vestige) {
        dirs.push(legacy_dot_vestige);
    }
    dirs
}

/// Loads and merges rules from `primary_dir` plus any `extra_dirs`, deduplicating by `rule_id`.
pub fn load_merged_snapshot(primary_dir: &Path, extra_dirs: &[PathBuf]) -> CompiledRuleSet {
    let mut base = load_snapshot(primary_dir);
    if extra_dirs.is_empty() {
        return base;
    }
    let mut seen: HashSet<String> = base.rules.iter().map(|r| r.rule_id.clone()).collect();
    for dir in extra_dirs {
        if dir == primary_dir {
            continue;
        }
        let extra = load_snapshot(dir);
        for rule in extra.rules {
            if seen.insert(rule.rule_id.clone()) {
                base.rules.push(rule);
            }
        }
    }
    base.sha256 = canonical_rules_sha256(&base.rules);
    base
}

/// Atomically persists `set` to `<data_dir>/rules/compiled_rules.json` using temp file + rename
/// (safe on both POSIX and Windows where overwriting an existing target may need fallback write).
pub fn save_snapshot_atomic(data_dir: &Path, set: &mut CompiledRuleSet) -> Result<(), String> {
    let path = rules_snapshot_path(data_dir);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create rules dir failed: {e}"))?;
    }
    set.schema_version = RULES_SCHEMA_VERSION;
    set.revision = set.revision.saturating_add(1);
    set.updated_at_ms = now_epoch_ms();
    set.sha256 = canonical_rules_sha256(&set.rules);

    let json =
        serde_json::to_vec_pretty(set).map_err(|e| format!("serialize rules failed: {e}"))?;
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let tmp_path = path.with_file_name(format!("compiled_rules.json.tmp.{pid}.{nanos}"));
    fs::write(&tmp_path, &json).map_err(|e| format!("write temp rules file failed: {e}"))?;

    let mut last_err = None;
    for _attempt in 0..6u64 {
        match fs::rename(&tmp_path, &path) {
            Ok(()) => {
                last_err = None;
                break;
            }
            Err(err) => {
                last_err = Some(err);
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
        }
    }
    if let Some(rename_err) = last_err {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("atomic swap rules snapshot failed: {rename_err}"));
    }
    Ok(())
}

/// `O(1)` incremental update: compiles rules for `memory_id` and replaces ONLY entries owned by it.
pub fn upsert_memory_rules(
    data_dir: &Path,
    memory_id: &str,
    content: &str,
    node_type: &str,
    tags: &[String],
    scope: &str,
    created_at_ms: i64,
) -> Result<Vec<CompiledRule>, String> {
    let compiled =
        compile_memory_to_rules(memory_id, content, node_type, tags, scope, created_at_ms);
    let mut snap = load_snapshot(data_dir);
    let had_prev = snap.rules.iter().any(|r| r.source_memory_id == memory_id);
    if !had_prev && compiled.is_empty() && rules_snapshot_path(data_dir).exists() {
        return Ok(compiled);
    }
    snap.rules.retain(|r| r.source_memory_id != memory_id);
    snap.rules.extend(compiled.iter().cloned());
    save_snapshot_atomic(data_dir, &mut snap)?;
    Ok(compiled)
}

/// `O(1)` incremental removal: evicts rules owned by `memory_id` (e.g. on `curate suppress`/`demote`/`edit`).
pub fn remove_memory_rules(data_dir: &Path, memory_id: &str) -> Result<usize, String> {
    if !rules_snapshot_path(data_dir).exists() {
        return Ok(0);
    }
    let mut snap = load_snapshot(data_dir);
    let before = snap.rules.len();
    snap.rules.retain(|r| r.source_memory_id != memory_id);
    let removed = before.saturating_sub(snap.rules.len());
    if removed > 0 {
        save_snapshot_atomic(data_dir, &mut snap)?;
    }
    Ok(removed)
}

/// Cold-start snapshot builder from pre-indexed tag/type handle lookups (never linear scan).
pub fn bootstrap_snapshot<'a, I>(data_dir: &Path, memories: I) -> Result<CompiledRuleSet, String>
where
    I: IntoIterator<Item = (&'a str, &'a str, &'a str, &'a [String], &'a str, i64)>,
{
    let mut snap = load_snapshot(data_dir);
    let mut all_rules = Vec::new();
    let mut seen_ids = HashSet::new();
    for (id, content, node_type, tags, scope, created_at_ms) in memories {
        for r in compile_memory_to_rules(id, content, node_type, tags, scope, created_at_ms) {
            if seen_ids.insert(r.rule_id.clone()) {
                all_rules.push(r);
            }
        }
    }
    snap.rules = all_rules;
    save_snapshot_atomic(data_dir, &mut snap)?;
    Ok(snap)
}

/// Extracts outbound prose/title/body text from CLI publishing commands such as
/// `gh issue create`, `gh pr create`, `gh release create`, and `git commit -m`.
pub fn extract_shell_copy_payloads(cmd: &str, cwd: Option<&Path>) -> Vec<(RuleSurface, String)> {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let tokens = tokenize_shell(trimmed);
    if tokens.is_empty() {
        return Vec::new();
    }

    let mut payloads = Vec::new();
    let is_gh_publish = tokens.iter().enumerate().any(|(idx, tok)| {
        if base_name(tok) != "gh" {
            return false;
        }
        let mut iter = tokens.iter().skip(idx + 1);
        while let Some(arg) = iter.next() {
            if matches!(arg.as_str(), "-R" | "--repo" | "--hostname") {
                let _ = iter.next();
                continue;
            }
            if arg.starts_with('-') {
                continue;
            }
            let res = arg.to_ascii_lowercase();
            let act = iter.next().map_or_default(|s| s.to_ascii_lowercase());
            return matches!(res.as_str(), "issue" | "pr" | "release")
                && matches!(act.as_str(), "create" | "edit" | "comment" | "close");
        }
        false
    });
    let is_git_commit = tokens.iter().enumerate().any(|(idx, tok)| {
        if base_name(tok) != "git" {
            return false;
        }
        let mut iter = tokens.iter().skip(idx + 1);
        while let Some(arg) = iter.next() {
            if matches!(arg.as_str(), "-C" | "-c" | "--git-dir" | "--work-tree") {
                let _ = iter.next();
                continue;
            }
            if arg.starts_with('-') {
                continue;
            }
            return arg.eq_ignore_ascii_case("commit");
        }
        false
    });

    if !is_gh_publish && !is_git_commit {
        return payloads;
    }

    let target_surface = RuleSurface::PublicCopy;
    let mut i = 0usize;
    while let Some(tok) = tokens.get(i) {
        let low = tok.to_ascii_lowercase();
        let is_git_combined_m = is_git_commit
            && low.starts_with('-')
            && low.chars().skip(1).all(|c| c.is_ascii_alphabetic())
            && low.ends_with('m');
        if matches!(
            low.as_str(),
            "--body" | "-b" | "--title" | "-t" | "-m" | "--message" | "--notes" | "--subject"
        ) || is_git_combined_m
        {
            if let Some(val) = tokens.get(i + 1) {
                payloads.push((target_surface, val.clone()));
                i += 2;
                continue;
            }
        } else if let Some(val) = tok
            .strip_prefix("--body=")
            .or_else(|| tok.strip_prefix("--title="))
            .or_else(|| tok.strip_prefix("--message="))
            .or_else(|| tok.strip_prefix("--notes="))
            .or_else(|| tok.strip_prefix("--subject="))
            .or_else(|| tok.strip_prefix("-m="))
        {
            payloads.push((target_surface, val.to_string()));
        } else if (tok == "-F" || matches!(low.as_str(), "--body-file" | "--notes-file" | "--file"))
            && let Some(path_str) = tokens.get(i + 1)
        {
            if let Some(contents) = read_bounded_payload_file(path_str, cwd) {
                payloads.push((target_surface, contents));
            }
            i += 2;
            continue;
        } else if let Some(path_str) = tok
            .strip_prefix("--body-file=")
            .or_else(|| tok.strip_prefix("--notes-file="))
            .or_else(|| tok.strip_prefix("--file="))
            && let Some(contents) = read_bounded_payload_file(path_str, cwd)
        {
            payloads.push((target_surface, contents));
        }
        i += 1;
    }

    payloads
}

fn read_bounded_payload_file(raw_path: &str, cwd: Option<&Path>) -> Option<String> {
    if raw_path == "-" {
        return None;
    }
    let candidate = Path::new(raw_path);
    let resolved = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else if let Some(base) = cwd {
        base.join(candidate)
    } else {
        candidate.to_path_buf()
    };
    let meta = fs::metadata(&resolved).ok()?;
    let file_bytes = usize::try_from(meta.len()).unwrap_or(usize::MAX);
    if !meta.is_file() || file_bytes > MAX_READ_BODY_FILE_BYTES {
        return None;
    }
    fs::read_to_string(&resolved).ok()
}

fn base_name(tok: &str) -> String {
    let norm = tok.replace('\\', "/");
    let base = norm.rsplit('/').next().unwrap_or(&norm);
    base.strip_suffix(".exe")
        .unwrap_or(base)
        .to_ascii_lowercase()
}

fn tokenize_shell(cmd: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escape = false;

    for ch in cmd.chars() {
        if escape {
            cur.push(ch);
            escape = false;
            continue;
        }
        if ch == '\\' && in_double {
            escape = true;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            continue;
        }
        if !in_single && !in_double && ch.is_whitespace() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            continue;
        }
        cur.push(ch);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}
