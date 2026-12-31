//! Deterministic PreToolUse / PostToolUse escalation ladder.
//!
//! Two hard rungs enforced strictly from ledger state:
//! 1. `OP-WALK-REQUIRED`: After 2 successful reads on the same target with no
//!    completed `retrotrace` covering that target, read #3 is blocked until
//!    `PostToolUse` observes a successful `retrotrace` result on that target.
//! 2. `OP-RESEARCH-REQUIRED`: After 2 failed tool calls matching an external
//!    error, upstream API, crate/package version, or CLI usage failure, the
//!    next retry is blocked until `PostToolUse` observes a non-empty web or
//!    docs lookup result.

use super::*;

pub(super) const READ_ESCALATION_LIMIT: u32 = 2;
pub(super) const CROSS_FILE_READ_LIMIT: u32 = 4;
const IN_FLIGHT_READ_TTL_SECS: i64 = 60;
const MAX_IN_FLIGHT_TRACKED: usize = 64;
pub(super) const EXTERNAL_FAIL_ESCALATION_LIMIT: u32 = 2;

pub(super) fn is_read_only_file_tool(tool: &str) -> bool {
    let norm = tool_leaf(tool).to_ascii_lowercase().replace('-', "_");
    matches!(
        norm.as_str(),
        "read"
            | "read_file"
            | "read_files"
            | "read_resource"
            | "view"
            | "view_file"
            | "view_file_outline"
            | "view_code_item"
            | "open_file"
            | "cat"
    )
}

pub(super) fn read_target_key(inp: &Input) -> Option<String> {
    let raw = extract_all_candidate_paths(&inp.file, &inp.tool_input)
        .into_iter()
        .find(|p| !p.trim().is_empty())?;
    let norm = normalize_repo_path(&raw, &inp.cwd);
    if !norm.is_empty() {
        return Some(norm.replace('\\', "/").to_ascii_lowercase());
    }
    let clean = raw.trim().replace('\\', "/");
    (!clean.is_empty()).then(|| clean.to_ascii_lowercase())
}

fn extract_walk_targets_from_obj(obj: &Value, cwd: &str, out: &mut Vec<String>) {
    let push_target = |raw: &str, out: &mut Vec<String>| {
        let trimmed = raw.trim();
        let stripped = trimmed
            .strip_prefix("file:")
            .or_else(|| trimmed.strip_prefix("symbol:"))
            .unwrap_or(trimmed);
        let no_range = stripped
            .split('#')
            .next()
            .unwrap_or(stripped)
            .split("::")
            .next()
            .unwrap_or(stripped);
        let no_line = match no_range.rsplit_once(':') {
            Some((lhs, rhs))
                if !rhs.is_empty()
                    && rhs.bytes().all(|b| b.is_ascii_digit() || b == b'-')
                    && rhs.bytes().any(|b| b.is_ascii_digit()) =>
            {
                lhs
            }
            _ => no_range,
        };
        let norm = normalize_repo_path(no_line, cwd);
        let key = if norm.is_empty() {
            no_line.trim().replace('\\', "/").to_ascii_lowercase()
        } else {
            norm.replace('\\', "/").to_ascii_lowercase()
        };
        if !key.is_empty() && !out.iter().any(|x| x == &key) {
            out.push(key);
        }
    };
    for key in ["from_handle", "handle", "id"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str) {
            push_target(s, out);
        }
    }
    if let Some(arr) = obj.get("targets").and_then(Value::as_array) {
        for item in arr.iter().filter_map(Value::as_str) {
            push_target(item, out);
        }
    }
    if let Some(arr) = obj.get("start_points").and_then(Value::as_array) {
        for sp in arr {
            for k in ["frame", "name", "node_id"] {
                if let Some(s) = sp.get(k).and_then(Value::as_str) {
                    push_target(s, out);
                }
            }
        }
    }
}

pub(super) fn extract_walk_targets(inp: &Input) -> Vec<String> {
    let mut out = Vec::new();
    let cwd = v_str(&inp.tool_input, &["repoPath", "repo_path"])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&inp.cwd);
    extract_walk_targets_from_obj(&inp.tool_input, cwd, &mut out);
    if let Some(nested) = inp
        .tool_input
        .get("Arguments")
        .or_else(|| inp.tool_input.get("arguments"))
    {
        let n_cwd = v_str(nested, &["repoPath", "repo_path"])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(cwd);
        extract_walk_targets_from_obj(nested, n_cwd, &mut out);
    }
    out
}

fn target_matches(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let a_leaf = a.rsplit('/').next().unwrap_or(a);
    let b_leaf = b.rsplit('/').next().unwrap_or(b);
    !a_leaf.is_empty()
        && a_leaf == b_leaf
        && (a.ends_with(&format!("/{b}")) || b.ends_with(&format!("/{a}")))
}

fn prune_expired_in_flight(ledger: &mut TurnLedger, now_sec: i64) {
    ledger.in_flight_reads.retain(|(_, _, exp)| *exp > now_sec);
}

fn release_in_flight_read(ledger: &mut TurnLedger, key: &str, call_id: &str) {
    if !call_id.is_empty()
        && let Some(pos) = ledger
            .in_flight_reads
            .iter()
            .position(|(k, c, _)| c == call_id && target_matches(k, key))
    {
        ledger.in_flight_reads.remove(pos);
        return;
    }
    if let Some(pos) = ledger
        .in_flight_reads
        .iter()
        .position(|(k, _, _)| target_matches(k, key))
    {
        ledger.in_flight_reads.remove(pos);
    }
}

pub(super) fn observe_read_post_tool(ledger: &mut TurnLedger, inp: &Input, ok: bool) {
    if !is_read_only_file_tool(&inp.tool) {
        return;
    }
    let Some(key) = read_target_key(inp) else {
        return;
    };
    prune_expired_in_flight(ledger, Utc::now().timestamp());
    release_in_flight_read(ledger, &key, inp.call.trim());
    if !ok {
        return;
    }
    if ledger
        .walked_targets
        .iter()
        .any(|w| target_matches(w, &key))
    {
        return;
    }
    let entry = ledger.reads_without_walk_by_target.entry(key).or_insert(0);
    *entry = entry.saturating_add(1);
    ledger.unwalked_reads_total = ledger.unwalked_reads_total.saturating_add(1);
}

pub(super) fn clear_walk_rung(ledger: &mut TurnLedger, inp: &Input, ok: bool) {
    if !ok || !is_causal_walk_tool(inp) {
        return;
    }
    let targets = extract_walk_targets(inp);
    if targets.is_empty() {
        return;
    }
    for t in targets {
        push_unique(&mut ledger.walked_targets, &t);
        ledger
            .reads_without_walk_by_target
            .retain(|k, _| !target_matches(k, &t));
        ledger
            .in_flight_reads
            .retain(|(k, _, _)| !target_matches(k, &t));
    }
    ledger.unwalked_reads_total = ledger.reads_without_walk_by_target.values().copied().sum();
}

pub(super) fn check_and_reserve_read_escalation(
    ledger: &mut TurnLedger,
    inp: &Input,
) -> Option<String> {
    if inp.no_enforce || inp.synthetic_probe || !is_read_only_file_tool(&inp.tool) {
        return None;
    }
    let key = read_target_key(inp)?;
    if ledger
        .walked_targets
        .iter()
        .any(|w| target_matches(w, &key))
    {
        return None;
    }
    let now_sec = Utc::now().timestamp();
    prune_expired_in_flight(ledger, now_sec);
    let committed_target = ledger
        .reads_without_walk_by_target
        .iter()
        .find_map(|(k, v)| target_matches(k, &key).then_some(*v))
        .unwrap_or(0);
    let in_flight_target = u32::try_from(
        ledger
            .in_flight_reads
            .iter()
            .filter(|(k, _, _)| target_matches(k, &key))
            .count(),
    )
    .unwrap_or(u32::MAX);
    let effective_target = committed_target.saturating_add(in_flight_target);
    if effective_target >= READ_ESCALATION_LIMIT {
        return Some(format!(
            "Vestige Escalation Ladder [OP-WALK-REQUIRED]: `{key}` already has {effective_target} unwalked reads ({committed_target} completed, {in_flight_target} in flight) without a completed `retrotrace` on that target. Call `retrotrace(action=\"walk\", from_handle=\"file:{key}\")` or `retrotrace(action=\"fence\", targets=[\"{key}:1-1\"])` first; read #{next} unlocks only after `PostToolUse` records a successful `retrotrace` result on `{key}`.",
            next = effective_target.saturating_add(1)
        ));
    }
    let in_flight_total = u32::try_from(ledger.in_flight_reads.len()).unwrap_or(u32::MAX);
    let effective_total = ledger.unwalked_reads_total.saturating_add(in_flight_total);
    if effective_total >= CROSS_FILE_READ_LIMIT {
        return Some(format!(
            "Vestige Escalation Ladder [OP-WALK-REQUIRED]: already issued {effective_total} blind file reads across targets ({committed} completed, {in_flight_total} in flight) without a completed `retrotrace`. Call `retrotrace(action=\"walk\", from_handle=\"file:{key}\")` first before opening more unwalked files.",
            committed = ledger.unwalked_reads_total
        ));
    }
    let call_trim = inp.call.trim();
    if !call_trim.is_empty() {
        ledger.in_flight_reads.retain(|(_, c, _)| c != call_trim);
    }
    if ledger.in_flight_reads.len() >= MAX_IN_FLIGHT_TRACKED {
        ledger.in_flight_reads.remove(0);
    }
    ledger.in_flight_reads.push((
        key,
        call_trim.to_string(),
        now_sec.saturating_add(IN_FLIGHT_READ_TTL_SECS),
    ));
    None
}

pub(super) fn is_external_or_cli_error(inp: &Input) -> bool {
    const MARKERS: &[&str] = &[
        "http 401",
        "http 403",
        "http 404",
        "http 429",
        "http 500",
        "http 502",
        "http 503",
        "http 504",
        "404 not found",
        "status 401",
        "status 403",
        "status 404",
        "status 429",
        "status 500",
        "status 502",
        "status 503",
        "rate limit",
        "timed out",
        "econnrefused",
        "econnreset",
        "enotfound",
        "certificate",
        "tls handshake",
        "ssl error",
        "unauthorized",
        "bad gateway",
        "service unavailable",
        "no matching package",
        "failed to select a version",
        "version mismatch",
        "yanked",
        "checksum failed",
        "crates.io",
        "npmjs",
        "pypi",
        "modulenotfounderror",
        "importerror",
        "unknown option",
        "unexpected argument",
        "unrecognized flag",
        "accepts 1 arg",
        "invalid flag",
        "no such option",
        "flag provided but not defined",
        "function not defined",
        "gh: http ",
    ];
    let combined = format!(
        "{}\n{}\n{}\n{}\n{}",
        inp.error, inp.error_raw, inp.stderr, inp.stdout, inp.tool_response
    )
    .to_ascii_lowercase();
    MARKERS.iter().any(|m| combined.contains(m))
}

pub(super) fn observe_external_failure(ledger: &mut TurnLedger, inp: &Input) {
    if !is_external_or_cli_error(inp) {
        return;
    }
    ledger.external_fails_without_research =
        ledger.external_fails_without_research.saturating_add(1);
    ledger.last_external_fail_sig =
        super::super::lease::failure_key(&inp.tool, &inp.file, &inp.command);
}

fn research_response_has_result(resp: &Value) -> bool {
    match resp {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::String(s) => !s.trim().is_empty(),
        Value::Array(arr) => !arr.is_empty(),
        Value::Object(map) => !map.is_empty(),
        Value::Number(_) => true,
    }
}

pub(super) fn clear_research_rung(ledger: &mut TurnLedger, inp: &Input, ok: bool) {
    if !ok || !is_external_research_tool(&inp.tool) || is_async_subagent_launch(inp) {
        return;
    }
    if !research_response_has_result(&inp.tool_response) {
        return;
    }
    ledger.external_fails_without_research = 0;
    ledger.last_external_fail_sig.clear();
}

pub(super) fn check_research_escalation(ledger: &TurnLedger, inp: &Input) -> Option<String> {
    if inp.no_enforce
        || is_vestige_tool_name(&inp.tool)
        || is_external_research_tool(&inp.tool)
        || is_non_code_ui_tool(&inp.tool)
    {
        return None;
    }
    if ledger.external_fails_without_research < EXTERNAL_FAIL_ESCALATION_LIMIT {
        return None;
    }
    Some(format!(
        "Vestige Escalation Ladder [OP-RESEARCH-REQUIRED]: {} failed tool calls hit an external error, upstream API, crate/package version, or CLI usage error without a completed web/docs lookup. Call `search_web` or `fetch_url` first; retries unlock only after `PostToolUse` records a non-empty research result.",
        ledger.external_fails_without_research
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_read_input(event: &str, call: &str, file: &str) -> Input {
        Input {
            event: event.to_string(),
            session: "warm-probe-sess".to_string(),
            call: call.to_string(),
            tool: "Read".to_string(),
            file: file.to_string(),
            cwd: "/repo".to_string(),
            tool_input: serde_json::json!({"file_path": file}),
            ..Input::default()
        }
    }

    #[test]
    fn op_walk_required_blocks_parallel_batch_and_allows_explicit_synthetic_probes() {
        let mut ledger = TurnLedger::default();
        // Explicit synthetic warm probes never consume read budget.
        for i in 0..5 {
            let mut probe = mk_read_input("PreToolUse", &format!("warm-{i}"), "src/retry.rs");
            probe.synthetic_probe = true;
            assert!(
                check_and_reserve_read_escalation(&mut ledger, &probe).is_none(),
                "synthetic probe {i} must not trip OP-WALK-REQUIRED"
            );
        }
        // Real turn-1 parallel batch: reads #1 and #2 reserve in-flight slots, read #3 blocks immediately!
        for i in 0..2 {
            let inp = mk_read_input("PreToolUse", &format!("par-{i}"), "src/retry.rs");
            assert!(check_and_reserve_read_escalation(&mut ledger, &inp).is_none());
        }
        let read3 = mk_read_input("PreToolUse", "par-2", "src/retry.rs");
        let deny = check_and_reserve_read_escalation(&mut ledger, &read3)
            .expect("parallel read #3 before PostToolUse must deny with OP-WALK-REQUIRED");
        assert!(deny.contains("OP-WALK-REQUIRED"), "got: {deny}");

        let walk = Input {
            event: "PostToolUse".to_string(),
            session: "warm-probe-sess".to_string(),
            call: "cw-1".to_string(),
            tool: "mcp__vestige__retrotrace".to_string(),
            cwd: "/repo".to_string(),
            tool_input: serde_json::json!({
                "action": "walk",
                "from_handle": "file:src/retry.rs"
            }),
            ..Input::default()
        };
        clear_walk_rung(&mut ledger, &walk, true);
        assert!(
            check_and_reserve_read_escalation(&mut ledger, &read3).is_none(),
            "read #3 must unlock after successful causal_walk"
        );
    }
}
