//! Atomic `O(1)` incremental disk snapshot (`<data_dir>/rules/compiled_rules.json`),
//! multi-store rule merging, and shell outbound-copy flag extraction (`gh`, `git commit`).

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::rules::compiler::{compile_memory_to_rules, validate_rule_lines_with_authority};
use crate::rules::{
    CompiledPredicate, CompiledRule, CompiledRuleSet, RuleSurface, is_public_copy_path_in_cwd,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuleStoreError {
    IoError(String),
    CorruptJson(String),
    SchemaMismatch { found: u32, expected: u32 },
    Sha256Mismatch { expected: String, actual: String },
    CacheLockError(String),
}

impl std::fmt::Display for RuleStoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::IoError(msg) => write!(f, "OP-RULES-CORRUPT io error: {msg}"),
            Self::CorruptJson(msg) => write!(f, "OP-RULES-CORRUPT corrupt json: {msg}"),
            Self::SchemaMismatch { found, expected } => {
                write!(
                    f,
                    "OP-RULES-CORRUPT schema mismatch: found {found}, expected >= {expected}"
                )
            }
            Self::Sha256Mismatch { expected, actual } => {
                write!(
                    f,
                    "OP-RULES-CORRUPT sha256 mismatch: expected {expected}, computed {actual}"
                )
            }
            Self::CacheLockError(msg) => write!(f, "OP-RULES-CORRUPT cache lock error: {msg}"),
        }
    }
}

impl std::error::Error for RuleStoreError {}

const MAX_READ_BODY_FILE_BYTES: usize = 256 * 1024;
pub const RULES_SCHEMA_VERSION: u32 = 4;
const RULES_MIN_COMPAT_SCHEMA_VERSION: u32 = 3;

pub fn rules_snapshot_path(data_dir: &Path) -> PathBuf {
    data_dir.join("rules").join("compiled_rules.json")
}

fn rules_lock_path(data_dir: &Path) -> PathBuf {
    data_dir.join("rules").join("compiled_rules.lock")
}

fn rules_backup_path(data_dir: &Path) -> PathBuf {
    data_dir.join("rules").join("compiled_rules.last_good.json")
}

fn rules_backup_sig_path(data_dir: &Path) -> PathBuf {
    data_dir.join("rules").join("compiled_rules.last_good.sig")
}

pub fn preserve_corrupt_snapshot_copy(data_dir: &Path) -> Option<PathBuf> {
    let path = rules_snapshot_path(data_dir);
    let bytes = fs::read(&path).ok()?;
    let h = blake3::hash(&bytes).to_hex();
    let short_h = h.as_str().get(..12).unwrap_or(h.as_str());
    let dest = data_dir
        .join("rules")
        .join(format!("compiled_rules.corrupt.{short_h}.json"));
    if !dest.exists() {
        let _ = fs::write(&dest, &bytes);
    }
    Some(dest)
}

fn compute_last_good_mac(data_dir: &Path, json: &[u8]) -> [u8; 32] {
    let key_path = data_dir.join("rules").join("offline.key");
    if let Ok(key) = fs::read(&key_path)
        && key.len() == 32
    {
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&key);
        return *blake3::keyed_hash(&arr, json).as_bytes();
    }
    *blake3::hash(json).as_bytes()
}

pub fn try_load_last_good_snapshot(
    data_dir: &Path,
) -> Result<Option<CompiledRuleSet>, RuleStoreError> {
    let backup = rules_backup_path(data_dir);
    let raw = match fs::read(&backup) {
        Ok(b) => b,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(RuleStoreError::IoError(format!(
                "read {} failed: {err}",
                backup.display()
            )));
        }
    };
    let sig_path = rules_backup_sig_path(data_dir);
    if let Ok(sig_bytes) = fs::read(&sig_path) {
        let expected_hex = String::from_utf8_lossy(&sig_bytes).trim().to_string();
        let actual = compute_last_good_mac(data_dir, &raw);
        let actual_hex = actual.iter().fold(String::with_capacity(64), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        });
        if !expected_hex.is_empty() && expected_hex != actual_hex {
            return Err(RuleStoreError::Sha256Mismatch {
                expected: expected_hex,
                actual: actual_hex,
            });
        }
    }
    let parsed: CompiledRuleSet = serde_json::from_slice(&raw)
        .map_err(|e| RuleStoreError::CorruptJson(format!("{}: {e}", backup.display())))?;
    let computed_sha = canonical_rules_sha256(&parsed.rules);
    if parsed.sha256 != computed_sha {
        return Err(RuleStoreError::Sha256Mismatch {
            expected: parsed.sha256,
            actual: computed_sha,
        });
    }
    Ok(Some(parsed))
}

struct RulesLockGuard {
    _file: fs::File,
}

fn acquire_rules_lock(data_dir: &Path) -> Result<RulesLockGuard, String> {
    let lock_path = rules_lock_path(data_dir);
    if let Some(parent) = lock_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create rules dir failed: {e}"))?;
    }
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|e| format!("open rules lock {} failed: {e}", lock_path.display()))?;
    file.lock()
        .map_err(|e| format!("lock rules {} failed: {e}", lock_path.display()))?;
    Ok(RulesLockGuard { _file: file })
}

fn validate_snapshot_rules(rules: &[CompiledRule]) -> Result<(), String> {
    for rule in rules {
        match &rule.predicate {
            CompiledPredicate::NumericFloor { min_value, .. } if !min_value.is_finite() => {
                return Err(format!(
                    "refusing to save rule `{}` with non-finite NumericFloor min_value ({min_value})",
                    rule.rule_id
                ));
            }
            CompiledPredicate::NumericCeiling { max_value, .. } if !max_value.is_finite() => {
                return Err(format!(
                    "refusing to save rule `{}` with non-finite NumericCeiling max_value ({max_value})",
                    rule.rule_id
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

fn write_file_atomic(path: &Path, bytes: &[u8], label: &str) -> Result<(), String> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let base_name = path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("compiled_rules.json");
    let tmp_path = path.with_file_name(format!("{base_name}.tmp.{}.{nanos}", std::process::id()));
    fs::write(&tmp_path, bytes).map_err(|e| format!("write temp {label} failed: {e}"))?;

    let mut last_err = None;
    for _ in 0..6u8 {
        match fs::rename(&tmp_path, path) {
            Ok(()) => return Ok(()),
            Err(err) => {
                last_err = Some(err);
                std::thread::sleep(Duration::from_millis(25));
            }
        }
    }
    let _ = fs::remove_file(&tmp_path);
    Err(format!(
        "atomic swap {label} failed: {}",
        last_err.map_or_else(|| "unknown".into(), |e| e.to_string())
    ))
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|s| !s.trim().is_empty())
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

fn canonical_rules_sha256(rules: &[CompiledRule]) -> String {
    let digest = Sha256::digest(serde_json::to_vec(rules).unwrap_or_default());
    digest.iter().fold(String::with_capacity(64), |mut hex, b| {
        let _ = write!(hex, "{b:02x}");
        hex
    })
}

type SnapshotCacheMap = std::collections::HashMap<PathBuf, ([u8; 32], CompiledRuleSet)>;

fn snapshot_cache() -> &'static std::sync::Mutex<SnapshotCacheMap> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<SnapshotCacheMap>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// Strict loader that distinguishes `NotFound` (`Ok(None)`) from I/O, JSON,
/// schema, and SHA-256 tamper failures (`Err(RuleStoreError)`). Never caches errors.
pub fn try_load_snapshot(data_dir: &Path) -> Result<Option<CompiledRuleSet>, RuleStoreError> {
    let path = rules_snapshot_path(data_dir);
    let raw = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(RuleStoreError::IoError(format!(
                "read {} failed: {err}",
                path.display()
            )));
        }
    };
    let raw_hash = *blake3::hash(&raw).as_bytes();
    {
        let guard = snapshot_cache()
            .lock()
            .map_err(|e| RuleStoreError::CacheLockError(e.to_string()))?;
        if let Some((cached_hash, cached_set)) = guard.get(&path)
            && *cached_hash == raw_hash
        {
            return Ok(Some(cached_set.clone()));
        }
    }
    let parsed: CompiledRuleSet = serde_json::from_slice(&raw)
        .map_err(|e| RuleStoreError::CorruptJson(format!("{}: {e}", path.display())))?;
    if parsed.schema_version < RULES_MIN_COMPAT_SCHEMA_VERSION {
        return Err(RuleStoreError::SchemaMismatch {
            found: parsed.schema_version,
            expected: RULES_MIN_COMPAT_SCHEMA_VERSION,
        });
    }
    let computed_sha = canonical_rules_sha256(&parsed.rules);
    if parsed.sha256 != computed_sha {
        return Err(RuleStoreError::Sha256Mismatch {
            expected: parsed.sha256,
            actual: computed_sha,
        });
    }
    let mut guard = snapshot_cache()
        .lock()
        .map_err(|e| RuleStoreError::CacheLockError(e.to_string()))?;
    if guard.len() >= 32 {
        guard.clear();
    }
    guard.insert(path, (raw_hash, parsed.clone()));
    Ok(Some(parsed))
}

pub fn load_snapshot(data_dir: &Path) -> CompiledRuleSet {
    try_load_snapshot(data_dir)
        .ok() // SILENT-OK: non-strict compat wrapper; security gates use try_load_snapshot
        .flatten()
        .unwrap_or_default() // SILENT-OK: non-strict compat wrapper; security gates use try_load_snapshot
}

fn holds_vestige_store(dir: &Path) -> bool {
    dir.join("vestige.db").is_file()
        || rules_snapshot_path(dir).is_file()
        || (dir.join("log").is_dir()
            && [
                "store.meta",
                "actor.key",
                "receipt-signing.key",
                "passport.key",
            ]
            .iter()
            .any(|name| dir.join(name).is_file()))
}

pub fn platform_default_data_dir() -> PathBuf {
    if let Some(raw) = env_non_empty("VESTIGE_DATA_DIR") {
        return PathBuf::from(raw.trim());
    }
    let home = env_non_empty("HOME")
        .or_else(|| env_non_empty("USERPROFILE"))
        .map_or_else(|| std::env::temp_dir().join("vestige-home"), PathBuf::from);
    if cfg!(target_os = "macos") {
        home.join("Library/Application Support/com.vestige.core")
    } else if cfg!(windows) {
        let appdata =
            env_non_empty("APPDATA").map_or_else(|| home.join("AppData/Roaming"), PathBuf::from);
        appdata.join("vestige/core/data")
    } else {
        let xdg =
            env_non_empty("XDG_DATA_HOME").map_or_else(|| home.join(".local/share"), PathBuf::from);
        let (preferred, legacy) = (xdg.join("vestige"), xdg.join("core"));
        if holds_vestige_store(&preferred) || !holds_vestige_store(&legacy) {
            preferred
        } else {
            legacy
        }
    }
}

pub fn discover_registered_store_dirs(home_dir: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let reg = env_non_empty("VESTIGE_STORES_REGISTRY")
        .map_or_else(|| home_dir.join(".vestige/stores.json"), PathBuf::from);
    match fs::read_to_string(&reg) {
        Ok(raw) => {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
                && let Some(arr) = val
                    .as_array()
                    .or_else(|| val.get("stores").and_then(serde_json::Value::as_array))
            {
                for item in arr {
                    if let Some(s) = item
                        .as_str()
                        .or_else(|| item.get("path").and_then(serde_json::Value::as_str))
                        .or_else(|| item.get("data_dir").and_then(serde_json::Value::as_str))
                    {
                        let p = PathBuf::from(s);
                        if p.exists() && !dirs.contains(&p) {
                            dirs.push(p);
                        }
                    }
                }
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(_) => {}
    }
    let legacy = home_dir.join(".vestige/store");
    if holds_vestige_store(&legacy) && !dirs.contains(&legacy) {
        dirs.push(legacy);
    }
    dirs
}

/// Strict multi-store loader propagating any corrupt, tampered, or unreadable rule snapshot.
pub fn try_load_merged_snapshot(
    primary_dir: &Path,
    extra_dirs: &[PathBuf],
) -> Result<CompiledRuleSet, RuleStoreError> {
    let mut base = try_load_snapshot(primary_dir)?.unwrap_or_else(CompiledRuleSet::default);
    if extra_dirs.is_empty() {
        return Ok(base);
    }
    let mut seen: HashSet<String> = base.rules.iter().map(|r| r.rule_id.clone()).collect();
    for dir in extra_dirs {
        if dir != primary_dir
            && let Some(extra) = try_load_snapshot(dir)?
        {
            for rule in extra.rules {
                if seen.insert(rule.rule_id.clone()) {
                    base.rules.push(rule);
                }
            }
        }
    }
    base.sha256 = canonical_rules_sha256(&base.rules);
    Ok(base)
}

pub fn load_merged_snapshot(primary_dir: &Path, extra_dirs: &[PathBuf]) -> CompiledRuleSet {
    let mut base = load_snapshot(primary_dir);
    if extra_dirs.is_empty() {
        return base;
    }
    let mut seen: HashSet<String> = base.rules.iter().map(|r| r.rule_id.clone()).collect();
    for dir in extra_dirs {
        if dir != primary_dir {
            for rule in load_snapshot(dir).rules {
                if seen.insert(rule.rule_id.clone()) {
                    base.rules.push(rule);
                }
            }
        }
    }
    base.sha256 = canonical_rules_sha256(&base.rules);
    base
}

fn save_snapshot_atomic_locked(data_dir: &Path, set: &mut CompiledRuleSet) -> Result<(), String> {
    validate_snapshot_rules(&set.rules)?;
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
    // Verify serialized snapshot round-trips cleanly with matching SHA-256 before swapping.
    let verified: CompiledRuleSet = serde_json::from_slice(&json)
        .map_err(|e| format!("verify serialized rules failed: {e}"))?;
    let verified_sha = canonical_rules_sha256(&verified.rules);
    if verified.sha256 != verified_sha {
        return Err(format!(
            "verify serialized rules sha256 mismatch: expected {}, got {verified_sha}",
            verified.sha256
        ));
    }

    write_file_atomic(&path, &json, "rules snapshot")?;
    // Write verified last-good backup + MAC ONLY after primary snapshot succeeds so failed saves never wipe it.
    write_file_atomic(&rules_backup_path(data_dir), &json, "rules backup")?;
    let mac = compute_last_good_mac(data_dir, &json);
    let mac_hex = mac.iter().fold(String::with_capacity(64), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    });
    let _ = write_file_atomic(
        &rules_backup_sig_path(data_dir),
        mac_hex.as_bytes(),
        "rules backup sig",
    );
    Ok(())
}

pub fn save_snapshot_atomic(data_dir: &Path, set: &mut CompiledRuleSet) -> Result<(), String> {
    validate_snapshot_rules(&set.rules)?;
    let _lock = acquire_rules_lock(data_dir)?;
    save_snapshot_atomic_locked(data_dir, set)
}

pub fn upsert_memory_rules(
    data_dir: &Path,
    memory_id: &str,
    content: &str,
    node_type: &str,
    tags: &[String],
    scope: &str,
    created_at_ms: i64,
) -> Result<Vec<CompiledRule>, String> {
    validate_rule_lines_with_authority(content, tags)?;
    let compiled =
        compile_memory_to_rules(memory_id, content, node_type, tags, scope, created_at_ms);
    // Never mutate or create compiled_rules.json when casual prose compiles to 0 rules and no snapshot exists yet.
    if compiled.is_empty() && !rules_snapshot_path(data_dir).exists() {
        return Ok(compiled);
    }
    let _lock = acquire_rules_lock(data_dir)?;
    let mut snap = match try_load_snapshot(data_dir) {
        Ok(Some(s)) => s,
        Ok(None) => CompiledRuleSet::default(),
        Err(RuleStoreError::SchemaMismatch { .. }) => CompiledRuleSet::default(),
        Err(e) => return Err(e.to_string()),
    };
    let had_prev = snap.rules.iter().any(|r| r.source_memory_id == memory_id);
    if !had_prev && compiled.is_empty() {
        return Ok(compiled);
    }
    snap.rules.retain(|r| r.source_memory_id != memory_id);
    snap.rules.extend(compiled.iter().cloned());
    save_snapshot_atomic_locked(data_dir, &mut snap)?;
    Ok(compiled)
}

pub fn remove_memory_rules(data_dir: &Path, memory_id: &str) -> Result<usize, String> {
    if !rules_snapshot_path(data_dir).exists() {
        return Ok(0);
    }
    let _lock = acquire_rules_lock(data_dir)?;
    let mut snap = match try_load_snapshot(data_dir) {
        Ok(Some(s)) => s,
        Ok(None) => CompiledRuleSet::default(),
        Err(RuleStoreError::SchemaMismatch { .. }) => CompiledRuleSet::default(),
        Err(e) => return Err(e.to_string()),
    };
    let before = snap.rules.len();
    snap.rules.retain(|r| r.source_memory_id != memory_id);
    let removed = before.saturating_sub(snap.rules.len());
    if removed > 0 {
        save_snapshot_atomic_locked(data_dir, &mut snap)?;
    }
    Ok(removed)
}

pub fn bootstrap_snapshot<'a, I>(data_dir: &Path, memories: I) -> Result<CompiledRuleSet, String>
where
    I: IntoIterator<Item = (&'a str, &'a str, &'a str, &'a [String], &'a str, i64)>,
{
    bootstrap_snapshot_preserving_live(data_dir, memories, None)
}

/// Rebuild `compiled_rules.json` from live memories while optionally carrying forward
/// rules from a valid prior snapshot whose `source_memory_id` is still present in `live_ids`.
/// Prevents schema-version bumps from silently wiping valid legacy heuristic rules.
pub fn bootstrap_snapshot_preserving_live<'a, I>(
    data_dir: &Path,
    memories: I,
    live_ids: Option<&HashSet<String>>,
) -> Result<CompiledRuleSet, String>
where
    I: IntoIterator<Item = (&'a str, &'a str, &'a str, &'a [String], &'a str, i64)>,
{
    let _lock = acquire_rules_lock(data_dir)?;
    let (mut snap, prior_rules) = match try_load_snapshot(data_dir) {
        Ok(Some(s)) => {
            let prev = s.rules.clone();
            (s, prev)
        }
        Ok(None) => (CompiledRuleSet::default(), Vec::new()),
        Err(RuleStoreError::SchemaMismatch { .. }) => (CompiledRuleSet::default(), Vec::new()),
        Err(_) => {
            let _ = preserve_corrupt_snapshot_copy(data_dir);
            (CompiledRuleSet::default(), Vec::new())
        }
    };
    let mut seen_ids = HashSet::new();
    let mut rebuilt: Vec<CompiledRule> = memories
        .into_iter()
        .flat_map(|(id, c, nt, tags, sc, ts)| compile_memory_to_rules(id, c, nt, tags, sc, ts))
        .filter(|r| seen_ids.insert(r.rule_id.clone()))
        .collect();
    if let Some(live) = live_ids {
        for old_rule in prior_rules {
            if live.contains(&old_rule.source_memory_id)
                && seen_ids.insert(old_rule.rule_id.clone())
            {
                rebuilt.push(old_rule);
            }
        }
    }
    snap.rules = rebuilt;
    save_snapshot_atomic_locked(data_dir, &mut snap)?;
    Ok(snap)
}

fn find_subcommand_after<'a>(
    tokens: &'a [String],
    bin: &str,
    arg_flags: &[&str],
) -> Option<(&'a str, Option<&'a str>)> {
    let head = tokens.first()?;
    if base_name(head) != bin {
        return None;
    }
    let mut iter = tokens.iter().skip(1);
    while let Some(arg) = iter.next() {
        if arg_flags.contains(&arg.as_str()) {
            let _ = iter.next();
        } else if !arg.starts_with('-') {
            return Some((arg.as_str(), iter.next().map(String::as_str)));
        }
    }
    None
}

pub fn extract_shell_copy_payloads(cmd: &str, cwd: Option<&Path>) -> Vec<(RuleSurface, String)> {
    let mut payloads = extract_shell_file_write_payloads(cmd, cwd);
    let tokens = tokenize_shell(cmd.trim());
    if tokens.is_empty() {
        return payloads;
    }
    let is_gh_publish = find_subcommand_after(&tokens, "gh", &["-R", "--repo", "--hostname"])
        .is_some_and(|(res, act)| {
            matches!(
                res.to_ascii_lowercase().as_str(),
                "issue" | "pr" | "release"
            ) && act.is_some_and(|a| {
                matches!(
                    a.to_ascii_lowercase().as_str(),
                    "create" | "edit" | "comment" | "close"
                )
            })
        });
    let is_git_commit =
        find_subcommand_after(&tokens, "git", &["-C", "-c", "--git-dir", "--work-tree"])
            .is_some_and(|(sub, _)| sub.eq_ignore_ascii_case("commit"));
    if !is_gh_publish && !is_git_commit {
        return payloads;
    }

    let mut i = 0usize;
    while let Some(tok) = tokens.get(i) {
        let low = tok.to_ascii_lowercase();
        let is_git_combined_m = is_git_commit
            && low
                .strip_prefix('-')
                .is_some_and(|s| s.ends_with('m') && s.chars().all(|c| c.is_ascii_alphabetic()));
        if (matches!(
            low.as_str(),
            "--body" | "-b" | "--title" | "-t" | "-m" | "--message" | "--notes" | "--subject"
        ) || is_git_combined_m)
            && let Some(val) = tokens.get(i + 1)
        {
            payloads.push((RuleSurface::PublicCopy, val.clone()));
            i += 2;
            continue;
        }
        if let Some(val) = [
            "--body=",
            "--title=",
            "--message=",
            "--notes=",
            "--subject=",
            "-m=",
        ]
        .into_iter()
        .find_map(|p| tok.strip_prefix(p))
        {
            payloads.push((RuleSurface::PublicCopy, val.to_string()));
        } else if (tok == "-F" || matches!(low.as_str(), "--body-file" | "--notes-file" | "--file"))
            && let Some(path_str) = tokens.get(i + 1)
        {
            if let Some(contents) = read_bounded_payload_file(path_str, cwd) {
                payloads.push((RuleSurface::PublicCopy, contents));
            }
            i += 2;
            continue;
        } else if let Some(path_str) = ["--body-file=", "--notes-file=", "--file="]
            .into_iter()
            .find_map(|p| tok.strip_prefix(p))
            && let Some(contents) = read_bounded_payload_file(path_str, cwd)
        {
            payloads.push((RuleSurface::PublicCopy, contents));
        }
        i += 1;
    }
    payloads
}

fn extract_shell_file_write_payloads(cmd: &str, cwd: Option<&Path>) -> Vec<(RuleSurface, String)> {
    let mut out = Vec::new();
    // 1. Capture inline heredoc bodies routed to a file (`<<EOF > path` or `<<'EOF' > path`).
    if let Some(hd_pos) = cmd.find("<<")
        && let Some(after_hd) = cmd.get(hd_pos + 2..)
    {
        let header_end = after_hd.find('\n').unwrap_or(after_hd.len());
        let header = after_hd.get(..header_end).unwrap_or("");
        let body = after_hd.get(header_end..).unwrap_or("").trim();
        if !body.is_empty()
            && let Some(target) = extract_redirect_target(header)
        {
            push_file_copy_surfaces(&mut out, &target, body, cwd);
        }
    }
    // 2. Capture shell echo/printf/cat/tee/Set-Content redirections (`echo '...' > README.md`).
    let tokens = tokenize_shell_preserving_redirs(cmd);
    let mut i = 0usize;
    let mut redirect_target: Option<String> = None;
    let mut cmd_text_parts: Vec<String> = Vec::new();
    while let Some(tok) = tokens.get(i) {
        if matches!(tok.as_str(), ">" | ">>" | "1>" | "1>>" | ">|")
            && let Some(nxt) = tokens.get(i + 1)
        {
            redirect_target = Some(nxt.clone());
            i += 2;
            continue;
        }
        if let Some(rest) = tok
            .strip_prefix(">>")
            .or_else(|| tok.strip_prefix("1>>"))
            .or_else(|| tok.strip_prefix(">|"))
            .or_else(|| tok.strip_prefix("1>"))
            .or_else(|| tok.strip_prefix('>'))
            && !rest.is_empty()
        {
            redirect_target = Some(rest.to_string());
            i += 1;
            continue;
        }
        let low = tok.to_ascii_lowercase();
        if matches!(low.as_str(), "tee" | "out-file")
            && let Some(nxt) = tokens.get(i + 1)
            && !nxt.starts_with('-')
        {
            redirect_target = Some(nxt.clone());
        } else if matches!(low.as_str(), "set-content" | "add-content")
            && let Some(nxt) = tokens.get(i + 1)
        {
            if !nxt.starts_with('-') {
                redirect_target = Some(nxt.clone());
            } else if matches!(nxt.to_ascii_lowercase().as_str(), "-path" | "-literalpath")
                && let Some(p) = tokens.get(i + 2)
            {
                redirect_target = Some(p.clone());
            }
        } else if !matches!(
            low.as_str(),
            "echo" | "printf" | "-n" | "-e" | "|" | ";" | "&&" | "||" | "-value"
        ) {
            cmd_text_parts.push(tok.clone());
        }
        i += 1;
    }
    if let Some(target) = redirect_target
        && !cmd_text_parts.is_empty()
    {
        let joined = cmd_text_parts.join(" ");
        push_file_copy_surfaces(&mut out, &target, &joined, cwd);
    }
    out
}

fn push_file_copy_surfaces(
    out: &mut Vec<(RuleSurface, String)>,
    target: &str,
    payload: &str,
    cwd: Option<&Path>,
) {
    if is_public_copy_path_in_cwd(target, cwd) {
        out.push((RuleSurface::PublicCopy, payload.to_string()));
    }
    out.push((RuleSurface::ToolFileWrite, payload.to_string()));
}

fn extract_redirect_target(header: &str) -> Option<String> {
    let toks = tokenize_shell_preserving_redirs(header);
    for (idx, tok) in toks.iter().enumerate() {
        if matches!(tok.as_str(), ">" | ">>" | "1>" | ">|")
            && let Some(t) = toks.get(idx + 1)
        {
            return Some(t.clone());
        }
        if let Some(rest) = tok.strip_prefix(">>").or_else(|| tok.strip_prefix('>'))
            && !rest.is_empty()
        {
            return Some(rest.to_string());
        }
    }
    None
}

fn tokenize_shell_preserving_redirs(cmd: &str) -> Vec<String> {
    let (mut out, mut cur) = (Vec::new(), String::new());
    let (mut in_single, mut in_double, mut escape) = (false, false, false);
    for ch in cmd.chars() {
        if escape {
            cur.push(ch);
            escape = false;
        } else if ch == '\\' && in_double {
            escape = true;
        } else if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double && (ch.is_whitespace() || ch == ';') {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else if !in_single
            && !in_double
            && matches!(ch, '>' | '|')
            && !cur.is_empty()
            && !cur.ends_with(['>', '1', '2'])
        {
            out.push(std::mem::take(&mut cur));
            cur.push(ch);
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn read_bounded_payload_file(raw_path: &str, cwd: Option<&Path>) -> Option<String> {
    if raw_path == "-" {
        return None;
    }
    let candidate = Path::new(raw_path);
    let resolved = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        cwd.map_or_else(|| candidate.to_path_buf(), |base| base.join(candidate))
    };
    let meta = fs::metadata(&resolved).ok()?;
    (meta.is_file()
        && usize::try_from(meta.len()).unwrap_or(usize::MAX) <= MAX_READ_BODY_FILE_BYTES)
        .then(|| fs::read_to_string(&resolved).ok())
        .flatten()
}

fn base_name(tok: &str) -> String {
    let norm = tok.replace('\\', "/");
    let base = norm.rsplit('/').next().unwrap_or(&norm);
    base.strip_suffix(".exe")
        .unwrap_or(base)
        .to_ascii_lowercase()
}

fn tokenize_shell(cmd: &str) -> Vec<String> {
    let (mut out, mut cur) = (Vec::new(), String::new());
    let (mut in_single, mut in_double, mut escape) = (false, false, false);
    for ch in cmd.chars() {
        if escape {
            cur.push(ch);
            escape = false;
        } else if ch == '\\' && in_double {
            escape = true;
        } else if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double && ch.is_whitespace() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OfflineRuleContextItem {
    pub id: String,
    pub node_type: String,
    pub content: String,
    pub enforced: bool,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub repo_roots: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OfflineRulesContextEnvelope {
    pub version: u32,
    pub mac_hex: String,
    pub items: Vec<OfflineRuleContextItem>,
}

pub fn rules_context_path(data_dir: &Path) -> PathBuf {
    data_dir.join("rules").join("rules_context.json")
}

pub fn write_offline_rules_context_with_key(
    data_dir: &Path,
    key: &[u8; 32],
    items: &[OfflineRuleContextItem],
) -> Result<(), String> {
    let rules_dir = data_dir.join("rules");
    fs::create_dir_all(&rules_dir).map_err(|e| format!("create rules dir failed: {e}"))?;
    let canonical =
        serde_json::to_vec(items).map_err(|e| format!("serialize rules context failed: {e}"))?;
    let mac_hex = blake3::keyed_hash(key, &canonical).to_hex().to_string();
    let env = OfflineRulesContextEnvelope {
        version: 1,
        mac_hex,
        items: items.to_vec(),
    };
    let encoded = serde_json::to_vec_pretty(&env)
        .map_err(|e| format!("encode rules context envelope failed: {e}"))?;
    let dest = rules_context_path(data_dir);
    let tmp = rules_dir.join(format!("rules_context.json.tmp.{}", std::process::id()));
    fs::write(&tmp, encoded).map_err(|e| format!("write {} failed: {e}", tmp.display()))?;
    if fs::rename(&tmp, &dest).is_err() {
        let _ = fs::remove_file(&dest);
        fs::rename(&tmp, &dest).map_err(|e| format!("rename {} failed: {e}", dest.display()))?;
    }
    Ok(())
}

pub fn load_offline_rules_context(data_dir: &Path) -> Result<Vec<OfflineRuleContextItem>, String> {
    let path = rules_context_path(data_dir);
    let raw = match fs::read(&path) {
        Ok(b) => b,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(format!(
                "OP-RULES-CORRUPT: read {} failed: {err}",
                path.display()
            ));
        }
    };
    let key_path = data_dir.join("rules").join("offline.key");
    let key_bytes = fs::read(&key_path).map_err(|e| {
        format!(
            "OP-RULES-CORRUPT: missing or unreadable {}: {e}",
            key_path.display()
        )
    })?;
    if key_bytes.len() != 32 {
        return Err(format!(
            "OP-RULES-CORRUPT: invalid offline.key length {} bytes",
            key_bytes.len()
        ));
    }
    let mut key_arr = [0u8; 32];
    key_arr.copy_from_slice(&key_bytes);
    let env: OfflineRulesContextEnvelope = serde_json::from_slice(&raw)
        .map_err(|e| format!("OP-RULES-CORRUPT: invalid {}: {e}", path.display()))?;
    let canonical = serde_json::to_vec(&env.items)
        .map_err(|e| format!("OP-RULES-CORRUPT: serialize items failed: {e}"))?;
    let expected_hex = blake3::keyed_hash(&key_arr, &canonical)
        .to_hex()
        .to_string();
    if env.mac_hex != expected_hex {
        return Err("OP-RULES-CORRUPT: rules_context.json MAC signature mismatch".to_string());
    }
    Ok(env.items)
}

fn norm_repo_str(raw: &str) -> String {
    let mut s = raw.trim().replace('\\', "/");
    while let Some(rest) = s.strip_prefix("//?/") {
        s = rest.to_string();
    }
    while s.len() > 1 && s.ends_with('/') {
        s.pop();
    }
    s.to_ascii_lowercase()
}

fn is_generic_ws_seg(seg: &str) -> bool {
    matches!(
        seg,
        "users"
            | "home"
            | "worktrees"
            | "documents"
            | "projects"
            | "repos"
            | "src"
            | "tmp"
            | "temp"
            | "desktop"
            | "downloads"
            | "bridge"
    )
}

fn collect_ws_names_and_paths(cwd: &str) -> (Vec<String>, Vec<String>) {
    let mut names = Vec::new();
    let mut paths = Vec::new();
    let add_norm = |norm: &str, names: &mut Vec<String>, paths: &mut Vec<String>| {
        if norm.is_empty() {
            return;
        }
        let segs: Vec<&str> = norm.split('/').filter(|s| !s.is_empty()).collect();
        if segs.len() >= 2
            && segs
                .get(segs.len() - 2)
                .is_some_and(|p| *p == "users" || *p == "home")
        {
            return;
        }
        if !paths.iter().any(|p| p == norm) {
            paths.push(norm.to_string());
        }
        if let Some(&leaf) = segs.last()
            && leaf.len() >= 3
            && !is_generic_ws_seg(leaf)
            && !names.iter().any(|n| n == leaf)
        {
            names.push(leaf.to_string());
        }
    };
    let norm_cwd = norm_repo_str(cwd);
    add_norm(&norm_cwd, &mut names, &mut paths);
    let mut cur = Path::new(cwd);
    for _ in 0..16 {
        let dot_git = cur.join(".git");
        if dot_git.is_dir() {
            let root_norm = norm_repo_str(&cur.to_string_lossy());
            add_norm(&root_norm, &mut names, &mut paths);
            break;
        }
        if dot_git.is_file()
            && let Ok(text) = fs::read_to_string(&dot_git)
        {
            for line in text.lines() {
                if let Some(rest) = line.trim().strip_prefix("gitdir:") {
                    let norm_g = norm_repo_str(rest);
                    if let Some((repo_root, _)) = norm_g.split_once("/.git/worktrees/") {
                        add_norm(repo_root.trim_end_matches('/'), &mut names, &mut paths);
                    }
                }
            }
            break;
        }
        let Some(parent) = cur.parent() else {
            break;
        };
        cur = parent;
    }
    (names, paths)
}

pub fn offline_rule_matches_cwd(item: &OfflineRuleContextItem, cwd: Option<&str>) -> bool {
    let mut anchor_names: Vec<String> = Vec::new();
    let mut anchor_paths: Vec<String> = Vec::new();
    for root in &item.repo_roots {
        let norm = norm_repo_str(root);
        if !norm.is_empty() {
            anchor_paths.push(norm.clone());
            if let Some(leaf) = norm.rsplit('/').next()
                && leaf.len() >= 3
                && !is_generic_ws_seg(leaf)
            {
                anchor_names.push(leaf.to_string());
            }
        }
    }
    for tag in &item.tags {
        if let Some(v) = tag
            .strip_prefix("codebase:")
            .or_else(|| tag.strip_prefix("project:"))
        {
            let low = v.trim().to_ascii_lowercase();
            if low.len() >= 2 && !anchor_names.iter().any(|n| n == &low) {
                anchor_names.push(low);
            }
        } else if let Some(v) = tag
            .strip_prefix("git-root:")
            .or_else(|| tag.strip_prefix("repo:"))
        {
            let norm = norm_repo_str(v);
            if !norm.is_empty() {
                if !anchor_paths.iter().any(|p| p == &norm) {
                    anchor_paths.push(norm.clone());
                }
                if !norm.contains('/')
                    && norm.len() >= 2
                    && !anchor_names.iter().any(|n| n == &norm)
                {
                    anchor_names.push(norm.clone());
                } else if let Some(leaf) = norm.rsplit('/').next()
                    && leaf.len() >= 3
                    && !is_generic_ws_seg(leaf)
                    && !anchor_names.iter().any(|n| n == leaf)
                {
                    anchor_names.push(leaf.to_string());
                }
            }
        }
    }
    if anchor_names.is_empty() && anchor_paths.is_empty() {
        return true;
    }
    let Some(cwd_str) = cwd.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    let (ws_names, ws_paths) = collect_ws_names_and_paths(cwd_str);
    if ws_names.is_empty() && ws_paths.is_empty() {
        return true;
    }
    anchor_paths.iter().any(|p| ws_paths.iter().any(|w| w == p))
        || anchor_names.iter().any(|n| ws_names.iter().any(|w| w == n))
}

pub fn render_authoritative_rules_block(
    items: &[OfflineRuleContextItem],
    header: &str,
    max_chars: usize,
) -> (String, Vec<String>) {
    if items.is_empty() || max_chars == 0 {
        return (String::new(), Vec::new());
    }
    let cap = max_chars.min(9_000);
    let mut sorted: Vec<&OfflineRuleContextItem> = items.iter().collect();
    sorted.sort_by(|a, b| a.enforced.cmp(&b.enforced).then_with(|| a.id.cmp(&b.id)));

    let formatted: Vec<(&str, String)> = sorted
        .into_iter()
        .filter_map(|item| {
            let clean = item
                .content
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            if clean.is_empty() {
                return None;
            }
            let label = if item.enforced {
                "[enforced]"
            } else {
                "[inline context, not enforced]"
            };
            Some((
                item.id.as_str(),
                format!("- {} {} {}", item.id, label, clean),
            ))
        })
        .collect();
    if formatted.is_empty() {
        return (String::new(), Vec::new());
    }

    let mut full = String::from(header);
    for (_, line) in &formatted {
        full.push('\n');
        full.push_str(line);
    }
    if full.chars().count() <= cap {
        return (full, Vec::new());
    }

    let mut kept_indices: Vec<usize> = Vec::new();
    let mut used_chars = header.chars().count();
    let mut omitted_ids: Vec<String> = Vec::new();
    // Reserve modest space for the omitted footer while fitting whole lines; exact trim loop below guarantees <= cap.
    for (idx, (id, line)) in formatted.iter().enumerate() {
        let add = 1 + line.chars().count();
        let projected_omitted_count = formatted.len() - kept_indices.len() - 1;
        let est_footer = if projected_omitted_count == 0 {
            0
        } else {
            32 + projected_omitted_count * 22
        };
        if used_chars + add + est_footer <= cap {
            kept_indices.push(idx);
            used_chars += add;
        } else {
            omitted_ids.push((*id).to_string());
        }
    }

    let build_with_omitted = |kept: &[usize], omit: &[String]| -> String {
        let mut s = String::from(header);
        for &k in kept {
            if let Some((_, line)) = formatted.get(k) {
                s.push('\n');
                s.push_str(line);
            }
        }
        if !omit.is_empty() {
            s.push_str("\nOmitted rules (budget cap): ");
            s.push_str(&omit.join(", "));
        }
        s
    };

    let mut rendered = build_with_omitted(&kept_indices, &omitted_ids);
    while rendered.chars().count() > cap {
        if let Some(popped) = kept_indices.pop() {
            if let Some((id, _)) = formatted.get(popped) {
                omitted_ids.insert(0, (*id).to_string());
            }
            rendered = build_with_omitted(&kept_indices, &omitted_ids);
        } else {
            if rendered.chars().count() > cap {
                rendered = rendered.chars().take(cap).collect();
            }
            break;
        }
    }
    (rendered, omitted_ids)
}
