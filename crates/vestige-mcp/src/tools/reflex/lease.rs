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
use serde::{Deserialize, Serialize};

use super::cap_vec_tail;

const LEASE_FILE: &str = "lease.json";
const STEER_FILE: &str = "steer.json";
const MUTEX_FILE: &str = "cmd_mutex.json";
const DEFAULT_MUTEX_TTL_SECS: i64 = 15 * 60;
const MAX_STEER_HISTORY: usize = 32;

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExecutionLease {
    pub id: String,
    pub active: bool,
    #[serde(default)]
    pub halted: bool,
    #[serde(default)]
    pub halt_reason: Option<String>,
    #[serde(default)]
    pub session_filter: Option<String>,
    #[serde(default)]
    pub allowed_paths: Vec<String>,
    #[serde(default)]
    pub denied_paths: Vec<String>,
    #[serde(default)]
    pub denied_command_patterns: Vec<String>,
    #[serde(default)]
    pub mutex_command_patterns: Vec<String>,
    #[serde(default)]
    pub mutex_ttl_secs: Option<i64>,
    #[serde(default)]
    pub max_tool_calls_per_turn: Option<u32>,
    #[serde(default)]
    pub max_identical_failures: Option<u32>,
    #[serde(default)]
    pub expires_at: Option<i64>,
    #[serde(default)]
    pub updated_at: i64,
}

impl ExecutionLease {
    pub fn is_live(&self, now: i64, session: &str) -> bool {
        self.active
            && self.expires_at.is_none_or(|exp| now < exp)
            && self
                .session_filter
                .as_deref()
                .is_none_or(|f| f.is_empty() || f == session)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct SteerDirective {
    pub id: String,
    pub message: String,
    #[serde(default)]
    pub halt: bool,
    #[serde(default)]
    pub session_filter: Option<String>,
    pub created_at: i64,
    #[serde(default)]
    pub delivered_sessions: Vec<String>,
}

impl SteerDirective {
    fn pending_for(&self, session: &str) -> bool {
        self.session_filter
            .as_deref()
            .is_none_or(|f| f.is_empty() || f == session)
            && !self.delivered_sessions.iter().any(|s| s == session)
    }

    fn halt_line(&self) -> String {
        format!(
            "Vestige Execution Lease [OWNER HALT {}]: {}",
            self.id, self.message
        )
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct SteerQueue {
    #[serde(default)]
    pub items: Vec<SteerDirective>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct CommandMutex {
    pub session: String,
    pub pattern: String,
    pub command_preview: String,
    pub acquired_at: i64,
    pub expires_at: i64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LeaseVerdict {
    pub deny_reason: Option<String>,
    pub halt_loop: bool,
}

impl LeaseVerdict {
    fn deny(reason: impl Into<String>, halt_loop: bool) -> Self {
        Self {
            deny_reason: Some(reason.into()),
            halt_loop,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PreToolCheck<'a> {
    pub data_dir: &'a Path,
    pub session: &'a str,
    pub is_edit: bool,
    pub is_shell: bool,
    pub file: &'a str,
    pub extra_files: &'a [String],
    pub has_dynamic_write: bool,
    pub command: &'a str,
    pub tool_calls_this_turn: u32,
    pub last_fail_key: &'a str,
    pub consecutive_same_fail: u32,
    pub current_fail_key: &'a str,
}

#[derive(Clone, Copy, Debug)]
pub struct PostBatchCheck<'a> {
    pub data_dir: &'a Path,
    pub session: &'a str,
    pub tool_calls_this_turn: u32,
    pub consecutive_same_fail: u32,
    pub last_fail_key: &'a str,
}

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
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    meta.file_type().is_symlink()
        || fs::read_to_string(path)
            .ok()
            .is_none_or(|raw| serde_json::from_str::<T>(&raw).is_err())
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
    if fs::rename(&tmp, path).is_ok() {
        return Ok(());
    }
    let fallback = fs::write(path, &body);
    let _ = fs::remove_file(&tmp);
    fallback.map_err(|e| format!("write {}: {e}", path.display()))
}

pub fn load_lease(data_dir: &Path) -> Option<ExecutionLease> {
    serde_json::from_str(&fs::read_to_string(lease_path(data_dir)).ok()?).ok()
}

pub fn save_lease(data_dir: &Path, lease: &ExecutionLease) -> Result<(), String> {
    write_json_atomic(&lease_path(data_dir), lease)
}

pub fn clear_lease(data_dir: &Path) -> Result<(), String> {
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
    save_lease(data_dir, &lease)?;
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
    if let Some(cur) = load_mutex(data_dir)
        && (cur.session == session || Utc::now().timestamp() >= cur.expires_at)
    {
        let _ = fs::remove_file(mutex_path(data_dir));
    }
}

fn normalize_path_key(raw: &str) -> String {
    raw.trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .to_ascii_lowercase()
}

fn path_matches_rule(target_norm: &str, rule: &str) -> bool {
    let r = normalize_path_key(rule);
    if r.is_empty() {
        return false;
    }
    let r_trimmed = r.trim_end_matches('*').trim_end_matches('/');
    r_trimmed.is_empty()
        || target_norm == r_trimmed
        || target_norm.starts_with(&format!("{r_trimmed}/"))
        || target_norm.ends_with(&format!("/{r_trimmed}"))
        || target_norm.contains(&format!("/{r_trimmed}/"))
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

pub fn check_pre_tool(ctx: &PreToolCheck<'_>) -> LeaseVerdict {
    let now = Utc::now().timestamp();
    let lease = match evaluate_common_gates(ctx.data_dir, ctx.session, now) {
        Ok(Some(l)) => l,
        Ok(None) => return LeaseVerdict::default(),
        Err(v) => return v,
    };

    if let Some(limit) = lease.max_tool_calls_per_turn
        && limit > 0
        && ctx.tool_calls_this_turn >= limit
    {
        return LeaseVerdict::deny(
            format!(
                "Vestige Execution Lease [BUDGET {}]: turn reached {}/{} tool calls; halting loop for owner check-in.",
                lease.id, ctx.tool_calls_this_turn, limit
            ),
            true,
        );
    }

    if let Some(max_fail) = lease.max_identical_failures
        && max_fail > 0
        && ctx.consecutive_same_fail >= max_fail
        && !ctx.last_fail_key.is_empty()
        && ctx.last_fail_key == ctx.current_fail_key
    {
        let est_cents = ctx.consecutive_same_fail.saturating_mul(70);
        return LeaseVerdict::deny(
            format!(
                "Vestige Execution Lease [CIRCUIT-BREAKER {}]: `{}` failed {} consecutive times without an intervening edit; halting spin loop (saved ~${}.{:02} in retry burn).",
                lease.id,
                ctx.current_fail_key,
                ctx.consecutive_same_fail,
                est_cents / 100,
                est_cents % 100
            ),
            true,
        );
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
            let _ = write_json_atomic(&mutex_path(ctx.data_dir), &lock);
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

    if let Some(limit) = lease.max_tool_calls_per_turn
        && limit > 0
        && ctx.tool_calls_this_turn >= limit
    {
        return LeaseVerdict::deny(
            format!(
                "Vestige Execution Lease [BUDGET {}]: turn reached {}/{} tool calls; halting loop before next model turn.",
                lease.id, ctx.tool_calls_this_turn, limit
            ),
            true,
        );
    }

    if let Some(max_fail) = lease.max_identical_failures
        && max_fail > 0
        && ctx.consecutive_same_fail >= max_fail
        && !ctx.last_fail_key.is_empty()
    {
        return LeaseVerdict::deny(
            format!(
                "Vestige Execution Lease [CIRCUIT-BREAKER {}]: `{}` failed {} consecutive times without an intervening edit; stopping batch loop.",
                lease.id, ctx.last_fail_key, ctx.consecutive_same_fail
            ),
            true,
        );
    }

    LeaseVerdict::default()
}
