use super::*;

pub(super) fn finalize_pre_tool_allowed(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    d: &mut HostDecision,
) {
    if !inp.no_enforce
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
