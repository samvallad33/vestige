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
    serde_json::from_str(&fs::read_to_string(lease_path(data_dir)).ok()?).ok()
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
    fs::read_to_string(steer_path(data_dir))
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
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
    if changed {
        let _ = write_json_atomic(&path, &q);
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
    serde_json::from_str(&fs::read_to_string(mutex_path(data_dir)).ok()?).ok()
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

fn normalize_path_key(raw: &str) -> String {
    let slash = raw.trim().replace('\\', "/");
    let mut parts: Vec<&str> = Vec::new();
    let has_leading_slash = slash.starts_with('/');
    for seg in slash.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            if let Some(last) = parts.last()
                && *last != ".."
                && !last.ends_with(':')
            {
                parts.pop();
            } else if !has_leading_slash {
                parts.push("..");
            }
            continue;
        }
        parts.push(seg);
    }
    let joined = parts.join("/").to_ascii_lowercase();
    if has_leading_slash {
        format!("/{joined}")
    } else {
        joined
    }
}

fn glob_match_path(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);
    while ti < t.len() {
        if let Some(&pc) = p.get(pi) {
            if pc == '*' {
                let is_doublestar = p.get(pi + 1) == Some(&'*');
                while p.get(pi) == Some(&'*') {
                    pi += 1;
                }
                if is_doublestar && p.get(pi) == Some(&'/') {
                    pi += 1;
                }
                star_p = Some((pi, is_doublestar));
                star_t = ti;
                continue;
            }
            let tc = t.get(ti).copied().unwrap_or_default();
            if pc == tc || (pc == '?' && tc != '/') {
                pi += 1;
                ti += 1;
                continue;
            }
        }
        if let Some((sp, doublestar)) = star_p {
            let skipped = t.get(star_t).copied().unwrap_or_default();
            if !doublestar && skipped == '/' {
                return false;
            }
            star_t += 1;
            ti = star_t;
            pi = sp;
            continue;
        }
        return false;
    }
    while p.get(pi) == Some(&'*') {
        pi += 1;
    }
    pi == p.len()
}

fn path_matches_rule(target_norm: &str, rule: &str) -> bool {
    let t = normalize_path_key(target_norm);
    let r = normalize_path_key(rule);
    if r.is_empty() {
        return false;
    }
    if r.contains('*') || r.contains('?') {
        return glob_match_path(&r, &t)
            || (!r.starts_with('/') && glob_match_path(&format!("**/{r}"), &t));
    }
    let r_trimmed = r.trim_end_matches('/');
    r_trimmed.is_empty()
        || t == r_trimmed
        || t.starts_with(&format!("{r_trimmed}/"))
        || t.ends_with(&format!("/{r_trimmed}"))
        || t.contains(&format!("/{r_trimmed}/"))
}

fn command_matches_pattern(command: &str, pattern: &str) -> bool {
    let pat = pattern.trim().to_ascii_lowercase();
    !pat.is_empty() && command.to_ascii_lowercase().contains(&pat)
}

pub fn failure_key(tool: &str, file: &str, command: &str) -> String {
    let t = tool.trim().to_ascii_lowercase();
    if !command.trim().is_empty() {
        let norm_cmd: String = command
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(180)
            .collect();
        return format!("{t}:{norm_cmd}");
    }
    if !file.trim().is_empty() {
        return format!("{t}:{}", normalize_path_key(file));
    }
    t
}

fn evaluate_common_gates(
    data_dir: &Path,
    session: &str,
    now: i64,
) -> Result<Option<ExecutionLease>, LeaseVerdict> {
    if is_corrupt_json_file::<ExecutionLease>(&lease_path(data_dir))
        || is_corrupt_json_file::<SteerQueue>(&steer_path(data_dir))
    {
        return Err(LeaseVerdict::deny(
            "Vestige Execution Lease [CORRUPT-STATE]: lease.json or steer.json is corrupt on disk; failing closed until repaired or cleared.",
            true,
        ));
    }
    let live_lease = load_lease(data_dir).filter(|l| l.is_live(now, session));
    if let Some(ref lease) = live_lease
        && lease.halted
    {
        let msg = lease
            .halt_reason
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("owner halted execution via `vestige lease halt`");
        return Err(LeaseVerdict::deny(
            format!("Vestige Execution Lease [HALT {}]: {msg}", lease.id),
            true,
        ));
    }
    if let Some(reason) = pending_halt_steer(data_dir, session) {
        return Err(LeaseVerdict::deny(reason, true));
    }
    Ok(live_lease)
}

fn check_turn_budget(lease: &ExecutionLease, calls: u32, tail: &str) -> Option<LeaseVerdict> {
    let limit = lease.max_tool_calls_per_turn.filter(|&n| n > 0)?;
    (calls >= limit).then(|| {
        LeaseVerdict::deny(
            format!(
                "Vestige Execution Lease [BUDGET {}]: turn reached {calls}/{limit} tool calls; {tail}.",
                lease.id
            ),
            true,
        )
    })
}

fn check_fail_loop(
    lease: &ExecutionLease,
    streak: u32,
    key: &str,
    other: &str,
    note: &str,
) -> Option<LeaseVerdict> {
    let max_fail = lease.max_identical_failures.filter(|&n| n > 0)?;
    (streak >= max_fail && !key.is_empty() && key == other).then(|| {
        LeaseVerdict::deny(
            format!("Vestige Execution Lease [CIRCUIT-BREAKER {}]: `{key}` failed {streak} consecutive times without an intervening edit; {note}.", lease.id),
            true,
        )
    })
}

pub fn check_pre_tool(ctx: &PreToolCheck<'_>) -> LeaseVerdict {
    let now = Utc::now().timestamp();
    let lease = match evaluate_common_gates(ctx.data_dir, ctx.session, now) {
        Ok(Some(l)) => l,
        Ok(None) => return LeaseVerdict::default(),
        Err(v) => return v,
    };
    if let Some(v) = check_turn_budget(
        &lease,
        ctx.tool_calls_this_turn,
        "halting loop for owner check-in",
    ) {
        return v;
    }
    let est = ctx.consecutive_same_fail.saturating_mul(70);
    let note = format!(
        "halting spin loop (saved ~${}.{:02} in retry burn)",
        est / 100,
        est % 100
    );
    if let Some(v) = check_fail_loop(
        &lease,
        ctx.consecutive_same_fail,
        ctx.last_fail_key,
        ctx.current_fail_key,
        &note,
    ) {
        return v;
    }

    // 4. File-scope lock (`denied_paths` then `allowed_paths`).
    if !lease.denied_paths.is_empty() || !lease.allowed_paths.is_empty() {
        if ctx.is_shell && ctx.has_dynamic_write {
            return LeaseVerdict {
                deny_reason: Some(format!(
                    "Vestige Execution Lease [SCOPE-DYNAMIC {}]: dynamic or unparseable shell write target is forbidden while path scope rules are active.",
                    lease.id
                )),
                halt_loop: false,
            };
        }
        let mut scope_targets: Vec<&str> = Vec::new();
        if ctx.is_edit && !ctx.file.trim().is_empty() {
            scope_targets.push(ctx.file);
        }
        for extra in ctx.extra_files {
            if !extra.trim().is_empty() {
                scope_targets.push(extra.as_str());
            }
        }
        for raw_target in scope_targets {
            let norm = normalize_path_key(raw_target);
            for denied in &lease.denied_paths {
                if path_matches_rule(&norm, denied) {
                    return LeaseVerdict {
                        deny_reason: Some(format!(
                            "Vestige Execution Lease [SCOPE-DENY {}]: writing `{raw_target}` is forbidden by protected path rule `{denied}`.",
                            lease.id
                        )),
                        halt_loop: false,
                    };
                }
            }
            if !lease.allowed_paths.is_empty()
                && !lease
                    .allowed_paths
                    .iter()
                    .any(|allowed| path_matches_rule(&norm, allowed))
            {
                return LeaseVerdict {
                    deny_reason: Some(format!(
                        "Vestige Execution Lease [SCOPE-LOCK {}]: writing `{raw_target}` is outside allowed scope [{}].",
                        lease.id,
                        lease.allowed_paths.join(", ")
                    )),
                    halt_loop: false,
                };
            }
        }
    }

    if ctx.is_shell && !ctx.command.trim().is_empty() {
        if let Some(pat) = lease
            .denied_command_patterns
            .iter()
            .find(|p| command_matches_pattern(ctx.command, p))
        {
            return LeaseVerdict::deny(
                format!(
                    "Vestige Execution Lease [CMD-DENY {}]: shell command matches forbidden pattern `{pat}`. Ask the owner or update the lease before running it.",
                    lease.id
                ),
                false,
            );
        }
        if let Some(pat) = lease
            .mutex_command_patterns
            .iter()
            .find(|p| command_matches_pattern(ctx.command, p))
        {
            let _guard = lease_io_lock()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(_file_lock) = acquire_lease_file_lock(ctx.data_dir) else {
                return LeaseVerdict::deny(
                    format!(
                        "Vestige Execution Lease [MUTEX-LOCK-FAILED {}]: failed to acquire cross-process lease file lock; failing closed.",
                        lease.id
                    ),
                    false,
                );
            };
            if is_corrupt_json_file::<CommandMutex>(&mutex_path(ctx.data_dir)) {
                return LeaseVerdict::deny(
                    format!(
                        "Vestige Execution Lease [CORRUPT-MUTEX {}]: cmd_mutex.json is corrupt on disk; failing closed.",
                        lease.id
                    ),
                    false,
                );
            }
            if let Some(existing) = load_mutex(ctx.data_dir)
                && now < existing.expires_at
                && existing.session != ctx.session
            {
                return LeaseVerdict::deny(
                    format!(
                        "Vestige Execution Lease [CMD-MUTEX {}]: `{pat}` is already running under session `{}` (`{}`). Wait for it to finish before launching another run.",
                        lease.id, existing.session, existing.command_preview
                    ),
                    false,
                );
            }
            let ttl = lease
                .mutex_ttl_secs
                .filter(|&t| t > 0)
                .unwrap_or(DEFAULT_MUTEX_TTL_SECS);
            let lock = CommandMutex {
                session: ctx.session.to_string(),
                pattern: pat.clone(),
                command_preview: ctx.command.chars().take(120).collect(),
                acquired_at: now,
                expires_at: now + ttl,
            };
            if let Err(err) = write_json_atomic(&mutex_path(ctx.data_dir), &lock) {
                tracing::error!(error = %err, "failed to persist cmd_mutex.json; failing closed");
                return LeaseVerdict::deny(
                    format!(
                        "Vestige Execution Lease [MUTEX-WRITE-FAILED {}]: could not persist cmd_mutex.json ({err}); failing closed.",
                        lease.id
                    ),
                    false,
                );
            }
        }
    }

    LeaseVerdict::default()
}

pub fn check_post_batch(ctx: &PostBatchCheck<'_>) -> LeaseVerdict {
    let now = Utc::now().timestamp();
    let lease = match evaluate_common_gates(ctx.data_dir, ctx.session, now) {
        Ok(Some(l)) => l,
        Ok(None) => return LeaseVerdict::default(),
        Err(v) => return v,
    };

    if let Some(v) = check_turn_budget(
        &lease,
        ctx.tool_calls_this_turn,
        "halting loop before next model turn",
    ) {
        return v;
    }

    if let Some(v) = check_fail_loop(
        &lease,
        ctx.consecutive_same_fail,
        ctx.last_fail_key,
        ctx.last_fail_key,
        "stopping batch loop",
    ) {
        return v;
    }

    LeaseVerdict::default()
}
