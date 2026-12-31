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
            // Explicit user policy
            | "OP-RULES-CORRUPT"
            | "OP-PASSPORT"
            | "OP-NO-PYTHON"
            | "MEM-RULE"
            | "OP-CMD-RULE"
            | "OP-CMD-MEMORY"
            | "OP-REJECTED-ALT"
            | "OP-CAUSAL-FIRST"
            | "OP-WALK-REQUIRED"
            | "OP-LIFECYCLE-HOOK"
            | "OP-RESEARCH-REQUIRED"
            | "OP-AMNESIA-LOCK"
            | "OP-PARSE-FAIL"
    )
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
        ..verdict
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
