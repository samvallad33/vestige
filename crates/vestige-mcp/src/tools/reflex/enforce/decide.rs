use super::*;

pub(in crate::tools::reflex) fn decide(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    _delivered: &str,
    probes: &ExternalProbes,
) -> HostDecision {
    let mut d = HostDecision::default();
    if inp.session.is_empty() {
        if inp.event == "PreToolUse" && !inp.no_enforce {
            let pre_t0 = Instant::now();
            pre_tool_decision(g, inp, storage, &mut d);
            emit_reflex_pre_tool_telemetry(inp, storage.data_dir(), &d, pre_t0.elapsed());
            d.ledger = pre_tool_ledger_entry(&d);
        }
        return d;
    }
    if inp.event == "UserPromptSubmit" {
        let s = g.session(&inp.session);
        if !s.ledger.pending.is_empty() {
            d.ledger =
                json!({"pending_save": {"turn": s.turn, "phrases": s.ledger.pending.clone()}});
        }
    }
    if inp.no_enforce {
        if inp.event == "PreToolUse" && (is_edit_tool(&inp.tool) || pairing::is_shell(&inp.tool)) {
            let pre_t0 = Instant::now();
            pre_tool_security_gates(g, inp, storage, &mut d);
            emit_reflex_pre_tool_telemetry(inp, storage.data_dir(), &d, pre_t0.elapsed());
            d.ledger = pre_tool_ledger_entry(&d);
        }
        return d;
    }
    match inp.event.as_str() {
        "Stop" | "SubagentStop" => stop_decision(g, inp, storage, probes, &mut d),
        "PreToolUse" => {
            let pre_t0 = Instant::now();
            pre_tool_decision(g, inp, storage, &mut d);
            emit_reflex_pre_tool_telemetry(inp, storage.data_dir(), &d, pre_t0.elapsed());
            d.ledger = pre_tool_ledger_entry(&d);
        }
        "PermissionRequest" => permit_decision(g, inp, &mut d),
        "PermissionDenied" => permission_denied_decision(g, inp, &mut d),
        "PreModelSwitch" => model_decision(g, inp, &mut d),
        "WorktreeRemove" => worktree_decision(probes, &mut d),
        "PostToolBatch" => batch_decision(g, inp, storage, &mut d),
        _ => {}
    }
    if matches!(inp.event.as_str(), "Stop" | "SubagentStop") {
        let s = g.session(&inp.session);
        let blocks = if inp.agent.is_empty() {
            s.ledger.stop_blocks
        } else {
            s.ledger
                .agent_stop_blocks
                .get(&inp.agent)
                .copied()
                .unwrap_or(0)
        };
        let mut enforce = json!({
            "decision": if d.block_reason.is_some() { "block" } else { "allow" },
            "stopBlocks": blocks,
            "overdue": d.overdue_item.is_some(),
        });
        if let Some(ref reason) = d.block_reason
            && let Some(obj) = enforce.as_object_mut()
        {
            obj.insert("rule".into(), json!(extract_reflex_rule_tag(reason)));
            obj.insert("reason".into(), json!(reason));
        }
        d.ledger = json!({ "enforce": enforce });
    }
    d
}

pub(super) fn pre_tool_ledger_entry(d: &HostDecision) -> Value {
    let denied =
        d.permission_decision.as_deref() == Some("deny") || d.block_reason.is_some() || d.halt_loop;
    if !denied {
        return json!({ "enforce": { "decision": "allow" } });
    }
    let reason = d
        .permission_reason
        .as_deref()
        .or(d.block_reason.as_deref())
        .or(d.stop_reason.as_deref())
        .unwrap_or("");
    let rule = extract_reflex_rule_tag(reason);
    json!({
        "enforce": {
            "decision": "deny",
            "rule": rule,
            "reason": reason,
        }
    })
}

pub(super) fn extract_reflex_rule_tag(reason: &str) -> &str {
    if let Some(open) = reason.find('[')
        && let Some(rel_close) = reason.get(open + 1..).and_then(|s| s.find(']'))
        && let Some(inner) = reason.get(open + 1..open + 1 + rel_close)
    {
        let token = inner.split_whitespace().next().unwrap_or(inner).trim();
        if !token.is_empty() {
            return token;
        }
    }
    if reason.contains("Operator already stopped") {
        return "OP-REPEAT-STOP";
    }
    if reason.contains("SubagentPassport") {
        return "PASSPORT-CAP";
    }
    if reason.contains("Execution Lease") || reason.contains("spin-loop") {
        return "EXEC-LEASE";
    }
    if reason.contains("Anti-Spiral") {
        return "ANTI-SPIRAL";
    }
    "REFLEX-GATE"
}

pub(super) fn emit_reflex_pre_tool_telemetry(
    inp: &Input,
    data_dir: &Path,
    d: &HostDecision,
    elapsed: std::time::Duration,
) {
    let denied =
        d.permission_decision.as_deref() == Some("deny") || d.block_reason.is_some() || d.halt_loop;
    let mut pre = crate::dashboard::state::zeroed_pre_tool_use_payload();
    pre.runtime_id = vestige_telemetry::RuntimeKind::from_label(&inp.host) as u8;
    pre.verdict = if denied {
        vestige_telemetry::GateVerdict::Block as u8
    } else {
        vestige_telemetry::GateVerdict::Pass as u8
    };
    let reason = d
        .permission_reason
        .as_deref()
        .or(d.block_reason.as_deref())
        .or(d.stop_reason.as_deref())
        .unwrap_or("");
    pre.block_reason = if denied {
        let rl = reason.to_ascii_lowercase();
        if rl.contains("spiral") || rl.contains("spin-loop") || rl.contains("loop") {
            vestige_telemetry::BlockReason::LophatBeta1Loop as u8
        } else {
            vestige_telemetry::BlockReason::VestigeRules as u8
        }
    } else {
        vestige_telemetry::BlockReason::None as u8
    };
    let tlen = vestige_telemetry::copy_truncated_utf8(inp.tool.as_bytes(), &mut pre.tool_label);
    pre.tool_label_len = u8::try_from(tlen).unwrap_or(32);
    pre.latency_us = u32::try_from(elapsed.as_nanos().div_ceil(1_000)).unwrap_or(u32::MAX);
    pre.tool_name_hash = vestige_telemetry::fnv1a_64(inp.tool.as_bytes());
    let target = if !inp.command.is_empty() {
        inp.command.as_str()
    } else if !inp.file.is_empty() {
        inp.file.as_str()
    } else {
        reason
    };
    pre.target_resource_id = if target.is_empty() {
        0
    } else {
        vestige_telemetry::fnv1a_64(target.as_bytes())
    };
    pre.session_hash = if inp.session.is_empty() {
        0
    } else {
        vestige_telemetry::fnv1a_64(inp.session.as_bytes())
    };
    if denied {
        pre.set_rule_id(extract_reflex_rule_tag(reason));
    }
    pre.set_target_preview(target.as_bytes());
    let frame = vestige_telemetry::TelemetryFrame::from_pre_tool_use(
        0,
        crate::dashboard::state::AppState::now_us(),
        &pre,
    );
    crate::dashboard::state::emit_udp_telemetry_nonblocking(data_dir, &frame);
}

pub(super) fn emit_reflex_post_tool_telemetry(
    g: &mut Global,
    inp: &Input,
    data_dir: &Path,
    is_failure_event: bool,
) {
    let mut post = crate::dashboard::state::zeroed_post_tool_use_payload();
    post.runtime_id = vestige_telemetry::RuntimeKind::from_label(&inp.host) as u8;
    let mcp_has_error = inp.tool_response.get("error").is_some()
        || inp.tool_response.get("isError").and_then(Value::as_bool) == Some(true);
    let reported_code = inp
        .tool_response
        .get("exitCode")
        .or_else(|| inp.tool_response.get("exit_code"))
        .and_then(Value::as_i64);
    post.exit_code = if let Some(code) = reported_code {
        i32::try_from(code).unwrap_or(1)
    } else {
        i32::from(is_failure_event || mcp_has_error || !inp.error.is_empty())
    };
    post.tool_name_hash = vestige_telemetry::fnv1a_64(inp.tool.as_bytes());
    let target = if !inp.file.is_empty() {
        inp.file.as_str()
    } else if !inp.command.is_empty() {
        inp.command.as_str()
    } else {
        ""
    };
    post.target_resource_id = if target.is_empty() {
        0
    } else {
        vestige_telemetry::fnv1a_64(target.as_bytes())
    };
    let mut touched_hashes: Vec<u64> = Vec::with_capacity(4);
    if !inp.file.is_empty() {
        touched_hashes.push(vestige_telemetry::fnv1a_64(inp.file.as_bytes()));
    }
    if let Some(nid) = inp
        .tool_response
        .get("nodeId")
        .and_then(Value::as_str)
        .filter(|id| is_memory_id(id))
    {
        let h = vestige_telemetry::fnv1a_64(nid.as_bytes());
        if !touched_hashes.contains(&h) && touched_hashes.len() < 4 {
            touched_hashes.push(h);
        }
    }
    if let Some(s) = g.sessions.get(&inp.session) {
        for ed in s.ledger.edited.iter().rev() {
            if touched_hashes.len() >= 4 {
                break;
            }
            let h = vestige_telemetry::fnv1a_64(ed.as_bytes());
            if !touched_hashes.contains(&h) {
                touched_hashes.push(h);
            }
        }
    }
    for (idx, &h) in touched_hashes.iter().take(4).enumerate() {
        if let Some(slot) = post.touched_node_ids.get_mut(idx) {
            *slot = h;
        }
    }
    post.touched_count = u8::try_from(touched_hashes.len().min(4)).unwrap_or(0);
    post.session_hash = if inp.session.is_empty() {
        0
    } else {
        vestige_telemetry::fnv1a_64(inp.session.as_bytes())
    };
    let tlen = vestige_telemetry::copy_truncated_utf8(inp.tool.as_bytes(), &mut post.tool_label);
    post.tool_label_len = u8::try_from(tlen).unwrap_or(32);

    let preview_src = if !inp.stdout.is_empty() {
        inp.stdout.as_str()
    } else if !inp.stderr.is_empty() {
        inp.stderr.as_str()
    } else if !inp.error_raw.is_empty() {
        inp.error_raw.as_str()
    } else if !inp.error.is_empty() {
        inp.error.as_str()
    } else {
        target
    };
    let slen =
        vestige_telemetry::copy_truncated_utf8(preview_src.as_bytes(), &mut post.stdout_diff_slice);
    post.slice_len = u16::try_from(slen).unwrap_or(128);

    let frame = vestige_telemetry::TelemetryFrame::from_post_tool_use(
        0,
        crate::dashboard::state::AppState::now_us(),
        &post,
    );
    crate::dashboard::state::emit_udp_telemetry_nonblocking(data_dir, &frame);
}

pub(super) fn note_intentions(g: &mut Global, inp: &Input) {
    let Some(rows) = inp.open_intentions.as_array() else {
        return;
    };
    let s = g.session(&inp.session);
    for row in rows {
        let id = v_str(row, &["id"]).unwrap_or("").trim();
        if id.is_empty() || id.len() > 80 || s.ledger.intentions.iter().any(|i| i.id == id) {
            continue;
        }
        let tags = row
            .get("tags")
            .and_then(Value::as_array)
            .map_or_default(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .filter(|t| t.len() <= 64)
                    .take(8)
                    .map(str::to_string)
                    .collect()
            });
        s.ledger.intentions.push(Intention {
            id: id.to_string(),
            tags,
        });
    }
}

pub(super) fn handle_lines(g: &mut Global, inp: &Input, storage: &Arc<Storage>) -> Vec<String> {
    proactive::proactive_handle_lines(g, inp, storage)
}

pub(super) fn scope_lines(g: &mut Global, inp: &Input, storage: &Arc<Storage>) -> Vec<String> {
    let mut lines = Vec::new();
    let held = held_ids(g, &inp.session, &inp.agent);
    for scope in touched_scopes(inp) {
        let s = g.session(&inp.session);
        if s.ledger.scopes_seen.iter().any(|x| x == &scope) {
            continue;
        }
        s.ledger.scopes_seen.push(scope.clone());
        let resolution = storage.resolve_handle(&format!("scope:{scope}"));
        let [id] = resolution.ids.as_slice() else {
            continue;
        };
        if held.contains(id) {
            continue;
        }
        lines.push(format!(
            "Vestige ledger: scope {scope} is on the log as {id}."
        ));
        let turn = s.turn;
        s.context(&inp.agent).hold(id, turn, "reflex", None);
        if lines.len() == 3 {
            break;
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pre_tool_ledger_entry_records_denial_rule_and_reason() {
        let mut d = HostDecision::default();
        d.deny_pre_tool(
            "Vestige Counterfactual Gate [OP-REJECTED-ALT]: Edit to `witness.rs` re-introduces `parsed_count.max(1)`.",
        );
        let entry = pre_tool_ledger_entry(&d);
        assert_eq!(
            entry.pointer("/enforce/decision").and_then(Value::as_str),
            Some("deny")
        );
        assert_eq!(
            entry.pointer("/enforce/rule").and_then(Value::as_str),
            Some("OP-REJECTED-ALT")
        );
        assert!(
            entry
                .pointer("/enforce/reason")
                .and_then(Value::as_str)
                .is_some_and(|r| r.contains("parsed_count.max(1)"))
        );

        let allow = pre_tool_ledger_entry(&HostDecision::default());
        assert_eq!(
            allow.pointer("/enforce/decision").and_then(Value::as_str),
            Some("allow")
        );
    }
}
