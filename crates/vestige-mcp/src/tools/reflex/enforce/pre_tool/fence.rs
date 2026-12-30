use super::*;

pub(super) fn finalize_pre_tool_allowed(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    d: &mut HostDecision,
) {
    if !inp.no_enforce
        && strict_workflow_enabled(inp)
        && let Some(deny_reason) = {
            let current_fail_key =
                super::super::super::lease::failure_key(&inp.tool, &inp.file, &inp.command);
            anti_spiral_pre_tool_check(g, inp, &current_fail_key)
        }
    {
        d.deny_pre_tool(deny_reason);
        return;
    }
    if !inp.cwd.is_empty() && !is_vestige_tool_name(&inp.tool) {
        let s = g.session(&inp.session);
        if let Some(why) = capture_effect_snapshots(&mut s.ledger, storage.as_ref(), &inp.cwd)
            && !inp.no_enforce
        {
            d.deny_pre_tool(why);
            return;
        }
    }
    if let Err(deny_reason) = coach_check_limits(inp) {
        d.deny_pre_tool(deny_reason);
        return;
    }
    let mut current_input = inp.tool_input.clone();
    let mut rewritten = false;
    let mut notes = Vec::new();
    if let Some((coached, _)) = coach_rewrite_input(&inp.tool, &current_input) {
        current_input = coached;
        rewritten = true;
    }
    let mut swapped_inp = inp.clone();
    swapped_inp.tool_input = current_input.clone();
    if let Some((updated, swap_note)) = swap_replaced(&swapped_inp, storage) {
        current_input = updated;
        rewritten = true;
        notes.push(swap_note);
    }
    if rewritten {
        d.updated_input = Some(current_input);
        d.rewrite_notes.extend(notes);
    }
    if !inp.no_enforce
        && d.permission_decision.is_none()
        && !d.halt_loop
        && is_subagent_spawn_tool(&inp.tool)
        && resolve_owner_subagent_limit(storage.as_ref(), &inp.cwd).is_some()
    {
        let s = g.session(&inp.session);
        if inp.call.is_empty() {
            s.ledger.subagents_spawned_this_turn =
                s.ledger.subagents_spawned_this_turn.saturating_add(1);
            s.ledger.pending_subagent_reservations =
                s.ledger.pending_subagent_reservations.saturating_add(1);
        } else {
            push_unique(&mut s.ledger.spawned_subagent_ids, &inp.call);
        }
    }
}

pub(super) fn check_command_permit_or_repeat(
    g: &mut Global,
    inp: &Input,
    d: &mut HostDecision,
) -> bool {
    if inp.no_enforce || inp.command.is_empty() {
        return false;
    }
    let cmd_hash = super::super::super::command_hash(&inp.command);
    let norm_cmd = normalize_command(&inp.command);
    let now = Utc::now().timestamp();
    if let Some(pos) = find_valid_permit_pos(&g.p.permits, &inp.session, &norm_cmd, &cmd_hash, now)
    {
        if let Some(permit) = g.p.permits.get_mut(pos) {
            permit.consumed = true;
            permit.consumed_call.clone_from(&inp.call);
            g.dirty = true;
        }
        return false;
    }
    if let Some(d16) = super::super::super::lookup(&g.p.commands, &cmd_hash).cloned()
        && g.p.open.iter().any(|o| o.d16 == d16)
    {
        let node = super::super::super::lookup(&g.p.done, &d16)
            .cloned()
            .unwrap_or_default(); // SILENT-OK: missing memory id renders empty string in deny hint
        let (rule, ts) =
            g.p.recent
                .iter()
                .find(|r| r.d16 == d16)
                .map(|r| (r.rule.clone(), r.ts.clone()))
                .or_else(|| {
                    g.p.open
                        .iter()
                        .find(|o| o.d16 == d16)
                        .map(|o| (o.rule.clone(), o.ts.clone()))
                })
                .unwrap_or_default(); // SILENT-OK: missing rule/ts metadata omits optional suffix in deny message
        let when = if rule.is_empty() {
            String::new()
        } else {
            format!(" under {rule} at {}", super::super::super::hhmm(&ts))
        };
        d.deny_pre_tool(format!(
            "Operator already stopped this exact command{when} (receipt {d16}, memory {node}). Call recall(handle=\"op-receipt-{d16}\") and take the safe path it named, or ask the owner for a one-time permit."
        ));
        return true;
    }
    false
}

pub(super) fn strict_workflow_enabled(inp: &Input) -> bool {
    inp.strict_workflow_override.unwrap_or_else(|| {
        std::env::var("VESTIGE_STRICT_WORKFLOW").as_deref() == Ok("1")
            || std::env::var("VESTIGE_STRICT").as_deref() == Ok("1")
    })
}

pub(super) fn check_workflow_gates(g: &mut Global, inp: &Input, d: &mut HostDecision) -> bool {
    if !strict_workflow_enabled(inp) {
        return false;
    }
    if !inp.no_enforce
        && !inp.tool.trim().is_empty()
        && !is_vestige_tool_name(&inp.tool)
        && !is_non_code_ui_tool(&inp.tool)
        && g.sessions.get(&inp.session).is_some_and(|s| {
            s.ledger.require_causal_walk_this_turn && !s.ledger.causal_walk_satisfied_this_turn
        })
    {
        let suggested = extract_all_candidate_paths(&inp.file, &inp.tool_input)
            .into_iter()
            .next()
            .map(|p| normalize_repo_path(&p, &inp.cwd))
            .filter(|p| !p.is_empty())
            .map_or_else(|| "vst:focusing".to_string(), |p| format!("file:{p}"));
        d.deny_pre_tool(format!(
            "Vestige Causal-First Gate [OP-CAUSAL-FIRST]: this prompt reported a bug, regression, or failure. Call `causal_walk(action=\"walk\", from_handle=\"{suggested}\")` first before reading, searching, editing files, or running shell commands. `causal_walk` and `recall` remain open, and all tools unlock immediately once `causal_walk` succeeds."
        ));
        return true;
    }
    if let Some(reason) = g
        .sessions
        .get(&inp.session)
        .and_then(|s| super::super::escalation::check_research_escalation(&s.ledger, inp))
    {
        d.deny_pre_tool(reason);
        return true;
    }
    if super::super::escalation::is_read_only_file_tool(&inp.tool)
        && let Some(reason) = super::super::escalation::check_and_reserve_read_escalation(
            &mut g.session(&inp.session).ledger,
            inp,
        )
    {
        d.deny_pre_tool(reason);
        return true;
    }
    false
}

pub(super) fn cmd_rule_deny_reason(g: &Global, inp: &Input, storage: &Storage) -> Option<String> {
    if inp.no_enforce || !pairing::is_shell(&inp.tool) || inp.command.trim().is_empty() {
        return None;
    }
    let tokens: Vec<&str> = inp.command.split_whitespace().collect();
    let mut cmd_handles: Vec<String> = Vec::new();
    if let Some(bin) = tokens.first() {
        let bare = bin.rsplit(['/', '\\']).next().unwrap_or(bin);
        cmd_handles.push(format!("cmd:{bare}"));
        cmd_handles.push(bare.to_string());
    }
    for pair in tokens.windows(2) {
        if let [flag, val] = pair
            && matches!(*flag, "--profile" | "--target")
        {
            cmd_handles.push((*val).to_string());
        }
    }
    if tokens.contains(&"--release") {
        cmd_handles.push("--release".to_string());
    }
    let retired = match storage.superseded_node_ids() {
        Ok(set) => set,
        Err(err) => {
            tracing::warn!(error = %err, "cmd rule gate failed loading superseded ids");
            HashSet::new()
        }
    };
    let held = held_ids(g, &inp.session, &inp.agent);
    for h in cmd_handles {
        for id in storage.resolve_handle(&h).ids {
            if retired.contains(&id) || held.contains(&id) {
                continue;
            }
            if let Ok(Some(node)) = storage.get_node(&id)
                && node.suppression_count == 0
                && node.is_currently_valid()
            {
                let is_authority = node.node_type == "rule"
                    || node
                        .tags
                        .iter()
                        .any(|t| t == "owner-directive" || t == "pinned");
                let lower = node.content.to_ascii_lowercase();
                let is_prohibition = [
                    "never ",
                    "do not ",
                    "don't ",
                    "avoid ",
                    "forbid ",
                    "ban ",
                    "must not ",
                ]
                .iter()
                .any(|p| lower.contains(p));
                if is_authority || is_prohibition {
                    let code = if is_authority {
                        "OP-CMD-RULE"
                    } else {
                        "OP-CMD-MEMORY"
                    };
                    let summary = node
                        .content
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ");
                    return Some(format!(
                        "Vestige Command Gate [{code}] ({}): {summary} (matched `{h}` before execution).",
                        node.id
                    ));
                }
            }
        }
    }
    None
}
