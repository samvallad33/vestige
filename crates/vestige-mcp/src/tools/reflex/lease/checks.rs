use super::{
    CommandMutex, DEFAULT_MUTEX_TTL_SECS, ExecutionLease, LeaseVerdict, Path, PostBatchCheck,
    PreToolCheck, SteerQueue, Utc, acquire_lease_file_lock, is_corrupt_json_file, lease_io_lock,
    lease_path, load_lease, load_mutex, mutex_path, pending_halt_steer, steer_path,
    write_json_atomic,
};

pub(super) fn normalize_path_key(raw: &str) -> String {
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

pub(super) fn glob_match_path(pattern: &str, text: &str) -> bool {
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

pub(super) fn path_matches_rule(target_norm: &str, rule: &str) -> bool {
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

pub(super) fn command_matches_pattern(command: &str, pattern: &str) -> bool {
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

pub(super) fn evaluate_common_gates(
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

pub(super) fn check_turn_budget(
    lease: &ExecutionLease,
    calls: u32,
    tail: &str,
) -> Option<LeaseVerdict> {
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

pub(super) fn check_fail_loop(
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

const DEFAULT_MAX_IDENTICAL_FAILURES: u32 = 5;

pub fn check_pre_tool(ctx: &PreToolCheck<'_>) -> LeaseVerdict {
    let now = Utc::now().timestamp();
    let lease = match evaluate_common_gates(ctx.data_dir, ctx.session, now) {
        Ok(Some(l)) => l,
        Ok(None) => {
            if ctx.consecutive_same_fail >= DEFAULT_MAX_IDENTICAL_FAILURES
                && !ctx.last_fail_key.is_empty()
                && ctx.last_fail_key == ctx.current_fail_key
            {
                return LeaseVerdict::deny(
                    format!(
                        "Vestige Execution Lease [CIRCUIT-BREAKER default]: `{}` failed {} consecutive times without an intervening edit; halting spin loop.",
                        ctx.last_fail_key, ctx.consecutive_same_fail
                    ),
                    true,
                );
            }
            return LeaseVerdict::default();
        }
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
