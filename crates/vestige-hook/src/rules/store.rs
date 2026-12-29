//! Atomic `O(1)` incremental disk snapshot (`<data_dir>/rules/compiled_rules.json`),
//! multi-store rule merging, and shell outbound-copy flag extraction (`gh`, `git commit`).

use std::collections::HashSet;
use std::collections::hash_map::RandomState;
use std::fmt::Write as _;
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

use crate::rules::compiler::compile_memory_to_rules;
use crate::rules::prose::validate_rule_lines_with_authority;
use crate::rules::{CompiledPredicate, CompiledRule, CompiledRuleSet, RuleCompileError};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuleStoreError {
    IoError(String),
    CorruptJson(String),
    SchemaMismatch { found: u32, expected: u32 },
    Sha256Mismatch { expected: String, actual: String },
    CacheLockError(String),
    Compile(RuleCompileError),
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
            Self::Compile(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for RuleStoreError {}

pub(super) const MAX_READ_BODY_FILE_BYTES: usize = 256 * 1024;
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
    let bytes = fs::read(&path).ok()?; // SILENT-OK: nothing to preserve when it cannot be read
    let h = blake3::hash(&bytes).to_hex();
    let short_h = h.as_str().get(..12).unwrap_or(h.as_str());
    let dest = data_dir
        .join("rules")
        .join(format!("compiled_rules.corrupt.{short_h}.json"));
    if !dest.exists() {
        let _ = fs::write(&dest, &bytes); // SILENT-OK: extra copy only; the caller still reports the corruption
    }
    Some(dest)
}

fn load_or_create_offline_key(data_dir: &Path) -> Result<[u8; 32], String> {
    let key_path = data_dir.join("rules").join("offline.key");
    if key_path.exists() {
        let key = fs::read(&key_path).map_err(|e| format!("read {}: {e}", key_path.display()))?;
        return key
            .try_into()
            .map_err(|_| format!("offline.key must be 32 bytes ({})", key_path.display()));
    }
    if let Some(parent) = key_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let mut h = blake3::Hasher::new();
    h.update(b"vestige-offline-key-v1:");
    for idx in 0_u64..8 {
        let mut sh = RandomState::new().build_hasher();
        sh.write_u64(idx ^ u64::from(std::process::id()));
        h.update(&sh.finish().to_le_bytes());
    }
    let key = *h.finalize().as_bytes();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let tmp_path =
        key_path.with_file_name(format!("offline.key.tmp.{}.{nanos}", std::process::id()));
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    opts.mode(0o600);
    let write_res = opts.open(&tmp_path).and_then(|mut f| {
        f.write_all(&key)?;
        f.sync_all()
    });
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path); // SILENT-OK: cleanup partial temp key file
        return Err(format!("create offline key temp failed: {err}"));
    }
    if let Err(err) = fs::rename(&tmp_path, &key_path) {
        let _ = fs::remove_file(&tmp_path); // SILENT-OK: cleanup temp key file on rename failure
        return Err(format!(
            "rename offline key {} failed: {err}",
            key_path.display()
        ));
    }
    Ok(key)
}

fn keyed_last_good_mac(key: &[u8; 32], json: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new_keyed(key);
    h.update(b"vestige:rules:last-good:v2\0");
    h.update(json);
    *h.finalize().as_bytes()
}

fn compute_last_good_mac(data_dir: &Path, json: &[u8]) -> Result<[u8; 32], RuleStoreError> {
    let key_path = data_dir.join("rules").join("offline.key");
    let key = fs::read(&key_path).map_err(|err| {
        RuleStoreError::IoError(format!(
            "cannot read offline.key for last_good MAC ({}): {err}",
            key_path.display()
        ))
    })?;
    let arr: [u8; 32] = key.try_into().map_err(|_| {
        RuleStoreError::CorruptJson(format!(
            "offline.key must be exactly 32 bytes ({})",
            key_path.display()
        ))
    })?;
    Ok(keyed_last_good_mac(&arr, json))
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
    // An unsigned backup is anyone's file, so it is never served.
    let sig_path = rules_backup_sig_path(data_dir);
    let sig_bytes = fs::read(&sig_path).map_err(|err| {
        RuleStoreError::IoError(format!("read {} failed: {err}", sig_path.display()))
    })?;
    let expected_hex = String::from_utf8_lossy(&sig_bytes).trim().to_string();
    let actual = compute_last_good_mac(data_dir, &raw)?;
    let mac_ok = blake3::Hash::from_hex(expected_hex.as_str())
        .is_ok_and(|given| given == blake3::Hash::from_bytes(actual)); // SILENT-OK: malformed hex fails closed with mac_ok=false
    if !mac_ok {
        return Err(RuleStoreError::Sha256Mismatch {
            expected: "<redacted>".to_string(),
            actual: "<mac-mismatch>".to_string(),
        });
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
    let _ = fs::remove_file(&tmp_path); // SILENT-OK: leftover temp file only; the write result is reported
    Err(format!(
        "atomic swap {label} failed: {}",
        last_err.map_or_else(|| "unknown".into(), |e| e.to_string())
    ))
}

pub(super) fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|s| !s.trim().is_empty())
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

pub(super) fn canonical_rules_sha256(rules: &[CompiledRule]) -> String {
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

/// True when this store has a snapshot or a last-good copy of one, or when that cannot be told.
pub fn has_rules_state(data_dir: &Path) -> bool {
    [rules_snapshot_path(data_dir), rules_backup_path(data_dir)]
        .iter()
        .any(|path| !matches!(path.try_exists(), Ok(false)))
}

/// Strict loader that distinguishes a store with no rules (`Ok(None)`: neither snapshot nor last-good
/// copy) from a missing snapshot beside its copy and from I/O, JSON, schema, and SHA-256 tamper
/// failures (`Err(RuleStoreError)`). Never caches errors.
pub fn try_load_snapshot(data_dir: &Path) -> Result<Option<CompiledRuleSet>, RuleStoreError> {
    let path = rules_snapshot_path(data_dir);
    let raw = match fs::read(&path) {
        Ok(bytes) => bytes,
        // A last-good copy is only written after a snapshot, so without one the snapshot was lost.
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let backup = rules_backup_path(data_dir);
            return match backup.try_exists() {
                Ok(false) => Ok(None),
                Ok(true) => Err(RuleStoreError::IoError(format!(
                    "{} is missing but {} exists",
                    path.display(),
                    backup.display()
                ))),
                Err(err) => Err(RuleStoreError::IoError(format!(
                    "stat {} failed: {err}",
                    backup.display()
                ))),
            };
        }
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

pub(super) fn holds_vestige_store(dir: &Path) -> bool {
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

/// Strict multi-store loader propagating any corrupt, tampered, or unreadable rule snapshot.
pub fn try_load_merged_snapshot(
    primary_dir: &Path,
    extra_dirs: &[PathBuf],
) -> Result<CompiledRuleSet, RuleStoreError> {
    try_load_merged_snapshot_with(primary_dir, extra_dirs, try_load_snapshot)
}

/// [`try_load_merged_snapshot`] with the caller's own way of loading one store.
pub fn try_load_merged_snapshot_with(
    primary_dir: &Path,
    extra_dirs: &[PathBuf],
    load: impl Fn(&Path) -> Result<Option<CompiledRuleSet>, RuleStoreError>,
) -> Result<CompiledRuleSet, RuleStoreError> {
    let mut base = load(primary_dir)?.unwrap_or_else(CompiledRuleSet::default);
    if extra_dirs.is_empty() {
        return Ok(base);
    }
    let mut seen: HashSet<String> = base.rules.iter().map(|r| r.rule_id.clone()).collect();
    for dir in extra_dirs {
        if dir != primary_dir
            && let Some(extra) = load(dir)?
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
    // Provision offline.key when absent so every saved last-good backup carries a keyed BLAKE3 MAC.
    let key = load_or_create_offline_key(data_dir)?;
    let mac = keyed_last_good_mac(&key, &json);
    write_file_atomic(&rules_backup_path(data_dir), &json, "rules backup")?;
    let mac_hex = mac.iter().fold(String::with_capacity(64), |mut s, b| {
        let _ = write!(s, "{b:02x}"); // SILENT-OK: writing to a String cannot fail
        s
    });
    write_file_atomic(
        &rules_backup_sig_path(data_dir),
        mac_hex.as_bytes(),
        "rules backup sig",
    )?;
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
        Ok(None) | Err(RuleStoreError::SchemaMismatch { .. }) => CompiledRuleSet::default(),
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
        Ok(None) | Err(RuleStoreError::SchemaMismatch { .. }) => CompiledRuleSet::default(),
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
    bootstrap_snapshot_preserving_live(data_dir, memories, None::<&HashSet<String>>)
}

/// Rebuild `compiled_rules.json` from live memories while optionally carrying forward
/// rules from a valid prior snapshot whose `source_memory_id` is still present in `live_ids`.
/// Prevents schema-version bumps from silently wiping valid legacy heuristic rules.
pub fn bootstrap_snapshot_preserving_live<'a, I, S>(
    data_dir: &Path,
    memories: I,
    live_ids: Option<&HashSet<String, S>>,
) -> Result<CompiledRuleSet, String>
where
    I: IntoIterator<Item = (&'a str, &'a str, &'a str, &'a [String], &'a str, i64)>,
    S: std::hash::BuildHasher,
{
    let _lock = acquire_rules_lock(data_dir)?;
    let (mut snap, prior_rules) = match try_load_snapshot(data_dir) {
        Ok(Some(s)) => {
            let prev = s.rules.clone();
            (s, prev)
        }
        Ok(None) | Err(RuleStoreError::SchemaMismatch { .. }) => {
            (CompiledRuleSet::default(), Vec::new())
        }
        Err(_) => {
            let _ = preserve_corrupt_snapshot_copy(data_dir); // SILENT-OK: extra copy only; the rules are rebuilt from the signed log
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

#[cfg(test)]
mod tests;
