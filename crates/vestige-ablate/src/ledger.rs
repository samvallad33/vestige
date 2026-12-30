use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::atomic::{
    AdvisoryLock, atomic_write_file_safe, blake3_hex, compute_tree_digest, ensure_blob, now_ms,
    read_blob,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TouchedEntry {
    pub path: String,
    pub touched_line_ranges: Vec<(usize, usize)>,
    pub post_write_blake3: String,
    #[serde(default)]
    pub created_symbols: Vec<String>,
    pub timestamp_ms: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AblateState {
    #[serde(default)]
    pub sessions: BTreeMap<String, SessionCycle>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionCycle {
    pub last_diff_hash: String,
    pub run_count: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndoFileEntry {
    pub rel_path: String,
    pub pre_blake3: String,
    pub post_blake3: String,
    pub inverse_patch: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndoSnapshot {
    pub snapshot_id: String,
    pub pre_ablation_tree_digest: String,
    pub inverse_patch_digest: String,
    pub files: Vec<UndoFileEntry>,
    pub created_at_ms: u64,
}

pub fn ablate_root(repo_root: &Path) -> PathBuf {
    repo_root.join(".vestige").join("ablate")
}

pub fn sanitize_session_id(session_id: &str) -> String {
    let clean: String = session_id
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .take(64)
        .collect();
    if clean.is_empty() {
        "default".to_string()
    } else {
        clean
    }
}

pub fn session_ledger_path(repo_root: &Path, session_id: &str) -> PathBuf {
    ablate_root(repo_root)
        .join("sessions")
        .join(format!("{}.jsonl", sanitize_session_id(session_id)))
}

pub fn resolve_git_common_dir(repo_root: &Path) -> Option<PathBuf> {
    let out = Command::new("git")
        .args(["-C"])
        .arg(repo_root)
        .args(["rev-parse", "--git-common-dir"])
        .output();
    let Ok(out) = out else {
        return None;
    };
    if !out.status.success() {
        return None;
    }
    let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if raw.is_empty() {
        return None;
    }
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        Some(p)
    } else {
        Some(repo_root.join(p))
    }
}

pub fn acquire_ablate_lock(repo_root: &Path) -> Result<AdvisoryLock, String> {
    let lock_path = resolve_git_common_dir(repo_root)
        .unwrap_or_else(|| ablate_root(repo_root))
        .join("vestige-ablate.lock");
    AdvisoryLock::try_acquire(&lock_path)
}

pub fn normalize_rel_path(repo_root: &Path, raw: &str) -> String {
    let p = Path::new(raw);
    let rel = p.strip_prefix(repo_root).unwrap_or(p);
    rel.to_string_lossy()
        .replace('\\', "/")
        .trim_start_matches("./")
        .to_string()
}

pub fn record_touched_entry(
    repo_root: &Path,
    session_id: &str,
    entry: &TouchedEntry,
) -> Result<(), String> {
    let _lock = acquire_ablate_lock(repo_root)?;
    let path = session_ledger_path(repo_root, session_id);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create sessions dir `{}` failed: {e}", parent.display()))?;
    }
    let line =
        serde_json::to_string(entry).map_err(|e| format!("serialize ledger entry failed: {e}"))?;
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("open ledger `{}` failed: {e}", path.display()))?;
    writeln!(f, "{line}").map_err(|e| format!("append ledger `{}` failed: {e}", path.display()))?;
    f.sync_all()
        .map_err(|e| format!("sync ledger `{}` failed: {e}", path.display()))?;
    Ok(())
}

pub fn load_session_entries(repo_root: &Path, session_id: &str) -> Vec<TouchedEntry> {
    let path = session_ledger_path(repo_root, session_id);
    let Ok(raw) = fs::read_to_string(&path) else {
        return Vec::new();
    };
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<TouchedEntry>(l).ok()) // SILENT-OK: skip malformed ledger line
        .collect()
}

pub fn has_touched_source_files(repo_root: &Path, session_id: &str) -> bool {
    !load_session_entries(repo_root, session_id).is_empty()
}

#[derive(Clone, Debug)]
pub struct MergedFileAttribution {
    pub rel_path: String,
    pub touched_ranges: Vec<(usize, usize)>,
    pub latest_post_write_blake3: String,
    pub session_created_symbols: BTreeSet<String>,
}

pub fn merge_session_attributions(entries: &[TouchedEntry]) -> Vec<MergedFileAttribution> {
    let mut by_path: BTreeMap<String, MergedFileAttribution> = BTreeMap::new();
    for e in entries {
        let slot = by_path
            .entry(e.path.clone())
            .or_insert_with(|| MergedFileAttribution {
                rel_path: e.path.clone(),
                touched_ranges: Vec::new(),
                latest_post_write_blake3: e.post_write_blake3.clone(),
                session_created_symbols: BTreeSet::new(),
            });
        slot.touched_ranges
            .extend(e.touched_line_ranges.iter().copied());
        slot.latest_post_write_blake3
            .clone_from(&e.post_write_blake3);
        for sym in &e.created_symbols {
            slot.session_created_symbols.insert(sym.clone());
        }
    }
    by_path.into_values().collect()
}

pub fn check_and_record_cycle(
    repo_root: &Path,
    session_id: &str,
    diff_hash: &str,
) -> Result<bool, String> {
    let state_path = ablate_root(repo_root).join("state.json");
    let mut state = match fs::read_to_string(&state_path) {
        Ok(raw) => serde_json::from_str::<AblateState>(&raw).unwrap_or_default(), // SILENT-OK: rebuild state if JSON is corrupt
        Err(_) => AblateState::default(),
    };
    let key = sanitize_session_id(session_id);
    let slot = state.sessions.entry(key).or_default();
    if slot.last_diff_hash == diff_hash || slot.run_count >= 2 {
        return Ok(false);
    }
    slot.last_diff_hash = diff_hash.to_string();
    slot.run_count = slot.run_count.saturating_add(1);
    let encoded =
        serde_json::to_vec_pretty(&state).map_err(|e| format!("serialize ablate state: {e}"))?;
    atomic_write_file_safe(&state_path, &encoded)?;
    Ok(true)
}

pub fn create_undo_snapshot(
    repo_root: &Path,
    snapshot_id: &str,
    edits: &[(String, Vec<u8>, Vec<u8>)],
) -> Result<UndoSnapshot, String> {
    let root = ablate_root(repo_root);
    let mut files = Vec::with_capacity(edits.len());
    let mut pre_pairs = Vec::with_capacity(edits.len());
    let mut inv_hasher = blake3::Hasher::new();

    for (rel, pre_bytes, post_bytes) in edits {
        let pre_hex = ensure_blob(&root, pre_bytes)?;
        let post_hex = ensure_blob(&root, post_bytes)?;
        let pre_text = String::from_utf8_lossy(pre_bytes);
        let post_text = String::from_utf8_lossy(post_bytes);
        let inverse_patch = diffy::create_patch(&post_text, &pre_text).to_string();
        inv_hasher.update(rel.as_bytes());
        inv_hasher.update(b"\0");
        inv_hasher.update(inverse_patch.as_bytes());
        pre_pairs.push((rel.clone(), pre_hex.clone()));
        files.push(UndoFileEntry {
            rel_path: rel.clone(),
            pre_blake3: pre_hex,
            post_blake3: post_hex,
            inverse_patch,
        });
    }

    let snap = UndoSnapshot {
        snapshot_id: snapshot_id.to_string(),
        pre_ablation_tree_digest: compute_tree_digest(&pre_pairs),
        inverse_patch_digest: inv_hasher.finalize().to_hex().to_string(),
        files,
        created_at_ms: now_ms(),
    };
    let snap_path = root.join("undo").join(format!("{snapshot_id}.json"));
    let body = serde_json::to_vec_pretty(&snap).map_err(|e| format!("serialize undo snap: {e}"))?;
    atomic_write_file_safe(&snap_path, &body)?;
    Ok(snap)
}

pub fn validate_snapshot_id(id: &str) -> Result<(), String> {
    if id.is_empty()
        || id.len() > 64
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(format!("invalid snapshot id `{id}`"));
    }
    Ok(())
}

pub fn ensure_contained_path(repo_root: &Path, rel_path: &str) -> Result<PathBuf, String> {
    let rel = Path::new(rel_path);
    if rel.is_absolute()
        || rel.components().any(|c| {
            matches!(
                c,
                std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
            )
        })
    {
        return Err(format!("refusing path outside repo root: `{rel_path}`"));
    }
    let root_canon = dunce::canonicalize(repo_root).map_err(|e| {
        format!(
            "canonicalize repo root `{}` failed: {e}",
            repo_root.display()
        )
    })?;
    let joined = root_canon.join(rel);
    let check_canon = if joined.exists() {
        dunce::canonicalize(&joined)
            .map_err(|e| format!("canonicalize target `{rel_path}` failed: {e}"))?
    } else if let Some(parent) = joined.parent() {
        let p_canon = dunce::canonicalize(parent)
            .map_err(|e| format!("canonicalize parent for `{rel_path}` failed: {e}"))?;
        let leaf = joined
            .file_name()
            .ok_or_else(|| format!("missing filename for `{rel_path}`"))?;
        p_canon.join(leaf)
    } else {
        return Err(format!("invalid target path `{rel_path}`"));
    };
    if !check_canon.starts_with(&root_canon) {
        return Err(format!("path escape blocked for `{rel_path}`"));
    }
    Ok(check_canon)
}

pub fn restore_undo_snapshot(
    repo_root: &Path,
    snapshot_id: &str,
    force: bool,
) -> Result<String, String> {
    validate_snapshot_id(snapshot_id)?;
    let root = ablate_root(repo_root);
    let snap_path = root.join("undo").join(format!("{snapshot_id}.json"));
    let raw = fs::read_to_string(&snap_path)
        .map_err(|e| format!("undo snapshot `{}` not found: {e}", snap_path.display()))?;
    let snap: UndoSnapshot = serde_json::from_str(&raw)
        .map_err(|e| format!("corrupt undo snapshot `{snapshot_id}`: {e}"))?;

    // Validate containment, pre-hash, and capture rollback buffers before modifying disk.
    let mut plan: Vec<(PathBuf, String, Vec<u8>, Vec<u8>)> = Vec::with_capacity(snap.files.len());
    for entry in &snap.files {
        let target = ensure_contained_path(repo_root, &entry.rel_path)?;
        let restore_bytes = read_blob(&root, &entry.pre_blake3)?;
        let cur_bytes =
            fs::read(&target).map_err(|e| format!("read `{}` failed: {e}", target.display()))?;
        if !force && blake3_hex(&cur_bytes) != entry.post_blake3 {
            return Err(format!(
                "refusing undo on `{}`: file changed since ablation (pass --force to override)",
                entry.rel_path
            ));
        }
        plan.push((target, entry.rel_path.clone(), cur_bytes, restore_bytes));
    }

    let mut applied: Vec<(PathBuf, Vec<u8>)> = Vec::with_capacity(plan.len());
    let mut restored_pairs = Vec::with_capacity(plan.len());
    for (target, rel, prev_bytes, restore_bytes) in plan {
        if let Err(err) = atomic_write_file_safe(&target, &restore_bytes) {
            for (rb_path, rb_bytes) in applied.into_iter().rev() {
                let _ = atomic_write_file_safe(&rb_path, &rb_bytes); // SILENT-OK: rollback prior writes on undo error
            }
            return Err(err);
        }
        applied.push((target.clone(), prev_bytes));
        let disk_bytes = fs::read(&target)
            .map_err(|e| format!("verify read `{}` failed: {e}", target.display()))?;
        restored_pairs.push((rel, blake3_hex(&disk_bytes)));
    }
    let verified = compute_tree_digest(&restored_pairs);
    if verified != snap.pre_ablation_tree_digest {
        return Err(format!(
            "undo digest mismatch: expected {}, got {verified}",
            snap.pre_ablation_tree_digest
        ));
    }
    Ok(verified)
}
