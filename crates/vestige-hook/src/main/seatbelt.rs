use super::{
    EvalVerdict, env_non_empty, is_protected_kernel_path_with_context, lexical_normalize_path,
};
use std::fs;
use std::path::Path;

pub(super) fn strict_env_enabled() -> bool {
    matches!(
        env_non_empty("VESTIGE_STRICT").as_deref(),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

pub(super) fn strict_policy_file_enabled(cwd: Option<&str>) -> bool {
    let Some(raw) = cwd.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let mut cur = Path::new(raw);
    for _ in 0..16 {
        let policy = cur.join(".vestige").join("policy.toml");
        match fs::read_to_string(&policy) {
            Ok(text) => {
                for line in text.lines() {
                    let trimmed = line.split('#').next().unwrap_or("").trim();
                    if let Some((k, v)) = trimmed.split_once('=')
                        && k.trim().eq_ignore_ascii_case("profile")
                    {
                        let val = v.trim().trim_matches(['"', '\'']);
                        return val.eq_ignore_ascii_case("strict");
                    }
                }
                return false;
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                eprintln!(
                    "vestige-hook: failed reading policy {}: {err}",
                    policy.display()
                );
                return false;
            }
        }
        let Some(parent) = cur.parent() else {
            break;
        };
        cur = parent;
    }
    false
}

pub(super) fn strict_profile_from_env_or_cwd(cwd: Option<&str>) -> bool {
    strict_env_enabled() || strict_policy_file_enabled(cwd)
}

pub(super) fn is_default_seatbelt_rule(rule_id: &str) -> bool {
    if rule_id.starts_with("MEM-RULE") {
        return true;
    }
    matches!(
        rule_id,
        // Irreversible destruction
        "OP-001"
            | "OP-002"
            | "OP-004"
            | "OP-006"
            | "OP-007"
            | "OP-008"
            | "OP-DB-UNBOUNDED"
            | "OP-STORAGE-NUKE"
            | "OP-ORM-FORCE-RESET"
            | "OP-PROD-CONTEXT"
            | "OP-CLOUD-INFRA"
            // Real exfiltration and persistence
            | "OP-003"
            | "OP-005"
            | "OP-010"
            | "OP-011"
            | "OP-TRIFECTA-EGRESS"
            | "OP-TRIFECTA-TAINT"
            | "OP-ASCII-SMUGGLE"
            | "OP-UNICODE-TAG"
            | "OP-PERSIST-RC"
            | "OP-PERSIST-SCHED"
            | "OP-DAEMON-ESCAPE"
            | "OP-PATH-HIJACK"
            | "OP-GHOST-SYMLINK"
            | "OP-WORKSPACE-BOUNDARY"
            | "OP-HARNESS-TAMPER"
            // Explicit user / owner policy (always blocks in every profile)
            | "OP-RULES-CORRUPT"
            | "OP-PASSPORT"
            | "OP-NO-PYTHON"
            | "OP-TEST-LOCK"
            | "OP-INCIDENT-LOCK"
            | "OP-LEASE-HALT"
            | "OP-LEASE-CORRUPT"
            | "OP-LEASE-SCOPE"
            | "OP-LEASE-CMD"
            | "OP-LEASE-BUDGET"
            | "OP-LEASE-CIRCUIT"
            | "OP-LEASE-MUTEX"
            | "HALT"
            | "CORRUPT-STATE"
            | "MEM-RULE"
            | "OP-CMD-RULE"
            | "OP-REJECTED-ALT"
            | "OP-LIFECYCLE-HOOK"
            | "OP-PARSE-FAIL"
    )
}

/// Offline owner-lease safety check for when the reflex daemon is unreachable.
/// Enforces active HALT, corrupt lease/steer state, denied_paths, and denied_command_patterns
/// directly from disk so fail-open daemon timeouts never drop owner controls.
pub(super) fn check_local_lease_offline(
    data_dir: &Path,
    session_id: &str,
    req: &super::EvalReq,
) -> Option<(&'static str, String)> {
    let reflex_dir = data_dir.join("reflex");
    let lease_path = reflex_dir.join("lease.json");
    let steer_path = reflex_dir.join("steer.json");

    let check_corrupt = |p: &Path| -> bool {
        match fs::symlink_metadata(p) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(_) => true,
            Ok(meta) => {
                meta.file_type().is_symlink()
                    || fs::read_to_string(p)
                        .ok()
                        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
                        .is_none()
            }
        }
    };
    if check_corrupt(&lease_path) || check_corrupt(&steer_path) {
        return Some((
            "OP-LEASE-CORRUPT",
            "Vestige Execution Lease [CORRUPT-STATE]: lease.json or steer.json is corrupt on disk; failing closed until repaired or cleared.".to_string(),
        ));
    }
    let raw = fs::read_to_string(&lease_path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    if !val.get("active").and_then(serde_json::Value::as_bool).unwrap_or(false) {
        return None;
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    if let Some(exp) = val.get("expires_at").and_then(serde_json::Value::as_i64)
        && now >= exp
    {
        return None;
    }
    if let Some(sf) = val
        .get("session_filter")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.is_empty())
        && !session_id.is_empty()
        && sf != session_id
    {
        return None;
    }
    let lease_id = val
        .get("id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("active");
    if val.get("halted").and_then(serde_json::Value::as_bool).unwrap_or(false) {
        let msg = val
            .get("halt_reason")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("owner halted execution via `vestige lease halt`");
        return Some((
            "OP-LEASE-HALT",
            format!("Vestige Execution Lease [HALT {lease_id}]: {msg}"),
        ));
    }
    if let Some(denied_paths) = val.get("denied_paths").and_then(serde_json::Value::as_array) {
        let targets = req.all_paths();
        for pat in denied_paths.iter().filter_map(serde_json::Value::as_str) {
            let p_norm = pat.trim().replace('\\', "/").to_ascii_lowercase();
            let p_clean = p_norm.trim_matches('*').trim_end_matches('/');
            if p_clean.is_empty() {
                continue;
            }
            for t in &targets {
                let t_norm = lexical_normalize_path(t, req.cwd.as_deref()).to_ascii_lowercase();
                if t_norm == p_clean
                    || t_norm.starts_with(&format!("{p_clean}/"))
                    || t_norm.ends_with(&format!("/{p_clean}"))
                    || t_norm.contains(&format!("/{p_clean}/"))
                {
                    return Some((
                        "OP-LEASE-SCOPE",
                        format!("Vestige Execution Lease [SCOPE {lease_id}]: path `{t}` matches denied_paths rule `{pat}`."),
                    ));
                }
            }
        }
    }
    if let Some(cmd) = req.command.as_deref().filter(|c| !c.trim().is_empty())
        && let Some(denied_cmds) = val
            .get("denied_command_patterns")
            .and_then(serde_json::Value::as_array)
    {
        let low = cmd.to_ascii_lowercase();
        for pat in denied_cmds.iter().filter_map(serde_json::Value::as_str) {
            let p_low = pat.trim().to_ascii_lowercase();
            if !p_low.is_empty() && low.contains(&p_low) {
                return Some((
                    "OP-LEASE-CMD",
                    format!("Vestige Execution Lease [CMD-DENY {lease_id}]: command matches denied pattern `{pat}`."),
                ));
            }
        }
    }
    None
}

pub(super) fn demote_non_seatbelt_verdict(verdict: EvalVerdict, strict: bool) -> EvalVerdict {
    if strict || !verdict.deny {
        return verdict;
    }
    let Some(rule_id) = verdict.rule_id.as_deref() else {
        return verdict;
    };
    if is_default_seatbelt_rule(rule_id) {
        return verdict;
    }
    EvalVerdict {
        deny: false,
        rule_id: None,
        owasp_asi: None,
        reason: String::new(),
        latency_us: verdict.latency_us,
    }
}

pub(super) fn is_strictly_inside_cwd(
    target: &str,
    cwd: Option<&str>,
    data_dir: Option<&Path>,
) -> bool {
    let Some(raw_cwd) = cwd.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let trimmed = target.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." || trimmed == "~" {
        return false;
    }
    let cwd_norm = lexical_normalize_path(raw_cwd, None)
        .trim_end_matches('/')
        .to_ascii_lowercase();
    let is_drive_root = cwd_norm.len() == 2
        && cwd_norm
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphabetic)
        && cwd_norm.ends_with(':');
    if cwd_norm.is_empty() || cwd_norm == "/" || is_drive_root {
        return false;
    }
    let target_norm = lexical_normalize_path(trimmed, Some(raw_cwd))
        .trim_end_matches('/')
        .to_ascii_lowercase();
    let prefix = format!("{cwd_norm}/");
    if !target_norm.starts_with(&prefix) || target_norm.len() <= prefix.len() {
        return false;
    }
    if target_norm.contains("/.git")
        || target_norm.ends_with("/.git")
        || target_norm.contains("/.vestige")
        || target_norm.ends_with("/.vestige")
    {
        return false;
    }
    !is_protected_kernel_path_with_context(&target_norm, false, data_dir)
}
