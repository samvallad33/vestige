//! Vestige Execution Lease — deterministic mid-session drift & loop control.
//!
//! Enforces owner-issued execution bounds inside Reflex hooks (`PreToolUse`,
//! `PostToolUse`, `PostToolUseFailure`, `PostToolBatch`, `UserPromptSubmit`)
//! with zero LLM calls and fail-closed semantics: emergency halt, file-scope
//! lock, shell command gate, exclusive heavy-command TTL mutex, turn budget &
//! spin-loop circuit breaker, and mid-session owner steering.

use std::fs;
use std::path::{Path, PathBuf};

use chrono::Utc;
use serde::Serialize;

use super::cap_vec_tail;

#[path = "lease_types.rs"]
mod lease_types;
pub use lease_types::*;

#[path = "lease/checks.rs"]
mod checks;
pub use checks::*;

const LEASE_FILE: &str = "lease.json";
const STEER_FILE: &str = "steer.json";
const MUTEX_FILE: &str = "cmd_mutex.json";
const DEFAULT_MUTEX_TTL_SECS: i64 = 15 * 60;
const MAX_STEER_HISTORY: usize = 32;

pub fn lease_path(data_dir: &Path) -> PathBuf {
    data_dir.join("reflex").join(LEASE_FILE)
}

pub fn steer_path(data_dir: &Path) -> PathBuf {
    data_dir.join("reflex").join(STEER_FILE)
}

pub fn mutex_path(data_dir: &Path) -> PathBuf {
    data_dir.join("reflex").join(MUTEX_FILE)
}

fn lease_io_lock() -> &'static std::sync::Mutex<()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
}

fn is_corrupt_json_file<T: serde::de::DeserializeOwned>(path: &Path) -> bool {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return false,
        Err(err) => {
            tracing::warn!(error = %err, path = %path.display(), "lease metadata check failed closed");
            return true;
        }
    };
    meta.file_type().is_symlink()
        || fs::read_to_string(path)
            .ok()
            .is_none_or(|raw| serde_json::from_str::<T>(&raw).is_err())
}

struct LeaseFileLock {
    _file: fs::File,
}

fn acquire_lease_file_lock(data_dir: &Path) -> Option<LeaseFileLock> {
    let dir = data_dir.join("reflex");
    fs::create_dir_all(&dir).ok()?;
    let lock_path = dir.join(".lease.lock");
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&lock_path)
        .ok()?;
    for _ in 0..200 {
        match file.try_lock() {
            Ok(()) => return Some(LeaseFileLock { _file: file }),
            Err(std::fs::TryLockError::WouldBlock) => {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(std::fs::TryLockError::Error(_)) => return None,
        }
    }
    None
}

fn write_json_atomic<T: Serialize>(path: &Path, val: &T) -> Result<(), String> {
    static NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create dir {}: {e}", parent.display()))?;
    }
    let n = NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{}.{n}", std::process::id()));
    let body = serde_json::to_string_pretty(val).map_err(|e| format!("serialize: {e}"))?;
    fs::write(&tmp, &body).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    let mut last_err = None;
    for attempt in 0..6u64 {
        match fs::rename(&tmp, path) {
            Ok(()) => return Ok(()),
            Err(err) => {
                last_err = Some(err);
                std::thread::sleep(std::time::Duration::from_millis(5 + attempt * 5));
            }
        }
    }
    let _ = fs::remove_file(&tmp);
    Err(format!(
        "atomic rename {} -> {} failed: {}",
        tmp.display(),
        path.display(),
        last_err.map_or_else(|| "unknown error".to_string(), |e| e.to_string())
    ))
}

pub fn load_lease(data_dir: &Path) -> Option<ExecutionLease> {
    let path = lease_path(data_dir);
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return None,
        Err(err) => {
            tracing::warn!(error = %err, path = %path.display(), "failed reading execution lease");
            return None;
        }
    };
    match serde_json::from_str(&raw) {
        Ok(lease) => Some(lease),
        Err(err) => {
            tracing::warn!(error = %err, path = %path.display(), "corrupt execution lease JSON");
            None
        }
    }
}

pub fn save_lease(data_dir: &Path, lease: &ExecutionLease) -> Result<(), String> {
    let _guard = lease_io_lock()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _file_lock = acquire_lease_file_lock(data_dir)
        .ok_or_else(|| "failed to acquire cross-process lease file lock".to_string())?;
    write_json_atomic(&lease_path(data_dir), lease)
}

pub fn clear_lease(data_dir: &Path) -> Result<(), String> {
    let _guard = lease_io_lock()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _file_lock = acquire_lease_file_lock(data_dir)
        .ok_or_else(|| "failed to acquire cross-process lease file lock".to_string())?;
    let lp = lease_path(data_dir);
    if lp.exists() {
        fs::remove_file(&lp).map_err(|e| format!("remove {}: {e}", lp.display()))?;
    }
    let mp = mutex_path(data_dir);
    if mp.exists() {
        let _ = fs::remove_file(&mp);
    }
    Ok(())
}

pub fn set_emergency_halt(
    data_dir: &Path,
    reason: &str,
    session_filter: Option<String>,
) -> Result<ExecutionLease, String> {
    let _guard = lease_io_lock()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _file_lock = acquire_lease_file_lock(data_dir)
        .ok_or_else(|| "failed to acquire cross-process lease file lock".to_string())?;
    let now = Utc::now().timestamp();
    let mut lease = load_lease(data_dir).unwrap_or_else(|| ExecutionLease {
        id: format!("lease-{now}"),
        active: true,
        ..ExecutionLease::default()
    });
    lease.active = true;
    lease.halted = true;
    lease.halt_reason = Some(reason.trim().to_string());
    if session_filter.is_some() {
        lease.session_filter = session_filter;
    }
    lease.updated_at = now;
    write_json_atomic(&lease_path(data_dir), &lease)?;
    Ok(lease)
}

pub fn load_steer_queue(data_dir: &Path) -> SteerQueue {
    let path = steer_path(data_dir);
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return SteerQueue::default(),
        Err(err) => {
            tracing::warn!(error = %err, path = %path.display(), "failed reading steer queue");
            return SteerQueue::default();
        }
    };
    match serde_json::from_str(&raw) {
        Ok(q) => q,
        Err(err) => {
            tracing::warn!(error = %err, path = %path.display(), "corrupt steer queue JSON");
            SteerQueue::default()
        }
    }
}

pub fn push_steer(
    data_dir: &Path,
    message: &str,
    halt: bool,
    session_filter: Option<String>,
) -> Result<SteerDirective, String> {
    let _guard = lease_io_lock()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _file_lock = acquire_lease_file_lock(data_dir)
        .ok_or_else(|| "failed to acquire cross-process lease file lock".to_string())?;
    let now = Utc::now().timestamp();
    let mut q = load_steer_queue(data_dir);
    let item = SteerDirective {
        id: format!("steer-{now}-{}", q.items.len() + 1),
        message: message.trim().to_string(),
        halt,
        session_filter,
        created_at: now,
        delivered_sessions: Vec::new(),
    };
    q.items.push(item.clone());
    cap_vec_tail(&mut q.items, MAX_STEER_HISTORY);
    write_json_atomic(&steer_path(data_dir), &q)?;
    Ok(item)
}

pub fn consume_steers_for_session(data_dir: &Path, session: &str) -> (Vec<String>, Option<String>) {
    let path = steer_path(data_dir);
    if session.is_empty() || !path.exists() {
        return (Vec::new(), None);
    }
    let _guard = lease_io_lock()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(_file_lock) = acquire_lease_file_lock(data_dir) else {
        return (Vec::new(), None);
    };
    let mut q = load_steer_queue(data_dir);
    let mut lines = Vec::new();
    let mut halt_reason = None;
    let mut changed = false;

    for item in &mut q.items {
        if !item.pending_for(session) {
            continue;
        }
        item.delivered_sessions.push(session.to_string());
        changed = true;
        if item.halt {
            let line = item.halt_line();
            lines.push(line.clone());
            halt_reason = Some(line);
        } else {
            lines.push(format!(
                "Vestige Execution Lease [OWNER STEER {}]: {}",
                item.id, item.message
            ));
        }
    }
    if changed && let Err(err) = write_json_atomic(&path, &q) {
        tracing::warn!(error = %err, path = %path.display(), "failed persisting steer queue after consume");
    }
    (lines, halt_reason)
}

pub fn pending_halt_steer(data_dir: &Path, session: &str) -> Option<String> {
    if session.is_empty() || !steer_path(data_dir).exists() {
        return None;
    }
    load_steer_queue(data_dir)
        .items
        .iter()
        .rev()
        .find(|item| item.halt && item.pending_for(session))
        .map(SteerDirective::halt_line)
}

pub fn load_mutex(data_dir: &Path) -> Option<CommandMutex> {
    let path = mutex_path(data_dir);
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return None,
        Err(err) => {
            tracing::warn!(error = %err, path = %path.display(), "failed reading command mutex");
            return None;
        }
    };
    match serde_json::from_str(&raw) {
        Ok(m) => Some(m),
        Err(err) => {
            tracing::warn!(error = %err, path = %path.display(), "corrupt command mutex JSON");
            None
        }
    }
}

pub fn release_mutex_for_session(data_dir: &Path, session: &str) {
    let _guard = lease_io_lock()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(_file_lock) = acquire_lease_file_lock(data_dir) else {
        return;
    };
    if let Some(cur) = load_mutex(data_dir)
        && (cur.session == session || Utc::now().timestamp() >= cur.expires_at)
    {
        let _ = fs::remove_file(mutex_path(data_dir));
    }
}
