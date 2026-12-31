use super::*;

pub(in crate::tools::reflex) fn observe(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    probes: &ExternalProbes,
) -> Vec<String> {
    if inp.session.is_empty() {
        return Vec::new();
    }
    note_intentions(g, inp);
    let mut lines = Vec::new();
    if matches!(
        inp.event.as_str(),
        "SessionStart"
            | "SubagentStart"
            | "PreModelSwitch"
            | "UserPromptSubmit"
            | "PreInvocation"
            | "PreToolUse"
            | "PostToolUse"
            | "PostInvocation"
            | "PostToolBatch"
    ) {
        let (steer_lines, steer_halt) =
            super::super::lease::consume_steers_for_session(storage.data_dir(), &inp.session);
        lines.extend(steer_lines);
        if steer_halt.is_some() {
            g.session(&inp.session).ledger.pending_steer_halt = steer_halt;
        }
    }
    match inp.event.as_str() {
        "UserPromptSubmit" | "PreInvocation" => {
            if !inp.prompt.is_empty() {
                let need_walk = prompt_requires_causal_walk(&inp.prompt);
                let s = g.session(&inp.session);
                let same_active_prompt = !s.turn_ended
                    && !s.ledger.last_prompt.is_empty()
                    && s.ledger.last_prompt == inp.prompt;
                if !same_active_prompt {
                    s.ledger.last_prompt.clone_from(&inp.prompt);
                    s.ledger.require_causal_walk_this_turn = need_walk;
                    s.ledger.causal_walk_satisfied_this_turn = false;
                    s.ledger.causal_walk_empty_this_turn = false;
                    if !s.ledger.researched.is_empty() {
                        s.ledger.research_required_before_edit = false;
                    }
                    s.ledger.subagents_spawned_this_turn = 0;
                    s.ledger.spawned_subagent_ids.clear();
                    s.ledger.pending_subagent_reservations = 0;
                } else if need_walk {
                    s.ledger.require_causal_walk_this_turn = true;
                }
            }
            lines.extend(handle_lines(g, inp, storage));
            lines.extend(resume_lines(g, inp));
            lines.extend(crate::cognitive_kernel::anchor_watch_lines(
                storage.as_ref(),
                None,
            ));
            lines.extend(crate::cognitive_kernel::drain_due_intention_lines(
                storage.as_ref(),
            ));
            lines.extend(crate::cognitive_kernel::context_intention_lines(
                storage.as_ref(),
                &inp.cwd,
                &inp.prompt,
                &inp.file,
                &inp.tool,
            ));
        }
        "SessionStart" => {
            if inp.source == "compact" {
                g.session(&inp.session).ledger.amnesia_guard = true;
            }
            ensure_compiled_rules_bootstrapped(storage.as_ref());
            let cwd_opt = (!inp.cwd.is_empty()).then_some(inp.cwd.as_str());
            if let Some(rendered) = crate::rules_hook::render_authoritative_context(
                storage.as_ref(),
                cwd_opt,
                "Vestige rules (in force):",
                7_600,
            ) {
                lines.push(rendered.text);
                if !rendered.omitted_ids.is_empty() {
                    let omitted_ledger = &mut g.session(&inp.session).ledger.omitted_rule_ids;
                    for oid in rendered.omitted_ids {
                        push_unique(omitted_ledger, &oid);
                    }
                }
            }
            lines.extend(resume_lines(g, inp));
            lines.extend(instruction_file_lines(g, inp, storage));
            lines.extend(crate::cognitive_kernel::anchor_watch_lines(
                storage.as_ref(),
                None,
            ));
            lines.extend(crate::cognitive_kernel::drain_due_intention_lines(
                storage.as_ref(),
            ));
        }
        "PreToolUse" => {
            if pairing::is_shell(&inp.tool)
                && !inp.cwd.is_empty()
                && g.session(&inp.session).ledger.head_before_turn.is_empty()
                && let Some(head) = probes.git_head.as_ref()
            {
                g.session(&inp.session)
                    .ledger
                    .head_before_turn
                    .clone_from(head);
            }
            lines.extend(scope_lines(g, inp, storage));
            if !inp.file.is_empty() {
                let file_cwd = target_repo_cwd(&inp.file, &inp.cwd);
                let norm = normalize_repo_path(&inp.file, &file_cwd);
                if !norm.is_empty() {
                    let ids = storage.resolve_handle(&format!("file:{norm}")).ids;
                    lines.extend(proactive::rsb_receipt_lines(storage.as_ref(), &ids, 1));
                }
            }
            lines.extend(crate::cognitive_kernel::drain_due_intention_lines(
                storage.as_ref(),
            ));
            lines.extend(crate::cognitive_kernel::context_intention_lines(
                storage.as_ref(),
                &inp.cwd,
                &inp.prompt,
                &inp.file,
                &inp.tool,
            ));
        }
        "PostToolUse" | "PostInvocation" => {
            observe_post_tool_use(g, inp, storage, probes, &mut lines);
        }
        "PostToolUseFailure" => observe_post_tool_failure(g, inp, storage, &mut lines),
        "PostModelSwitch" => {
            lines.extend(crate::cognitive_kernel::anchor_watch_lines(
                storage.as_ref(),
                None,
            ));
            let edited = g.session(&inp.session).ledger.edited.clone();
            if !edited.is_empty() {
                g.session(&inp.session).ledger.amnesia_guard = true;
                lines.push(format!(
                    "Vestige PostModelSwitch bridge: active turn modified [{}]; verify causal lineage before continuing on `{}`.",
                    edited.join(", "),
                    if inp.to_model.is_empty() { "new model" } else { inp.to_model.as_str() }
                ));
            }
            if let Some(l) =
                super::super::lease::load_lease(storage.data_dir()).filter(|l| l.active)
            {
                lines.push(format!(
                    "Vestige Execution Lease `{}` remains active across model switch (allow_paths={}, deny_cmds={}).",
                    l.id,
                    l.allowed_paths.len(),
                    l.denied_command_patterns.len()
                ));
            }
        }
        "PreCompact" | "PostCompact" => {
            g.session(&inp.session).ledger.amnesia_guard = true;
            lines.push(
                "Vestige [OP-AMNESIA-LOCK]: context compacted; call `exhume` or `retrotrace` once to re-ground active invariants before reading or editing files."
                    .to_string(),
            );
        }
        "StopFailure" => note_stop_failure(g, inp),
        "SubagentStart" => {
            let (sub_lines, omitted_ids) = subagent_lines(g, inp, storage.as_ref());
            if !omitted_ids.is_empty() {
                let omitted_ledger = &mut g.session(&inp.session).ledger.omitted_rule_ids;
                for oid in omitted_ids {
                    push_unique(omitted_ledger, &oid);
                }
            }
            lines.extend(sub_lines);
            if !inp.agent.is_empty() {
                push_unique(
                    &mut g.session(&inp.session).ledger.spawned_subagent_ids,
                    &inp.agent,
                );
                let parent_held: Vec<String> =
                    held_ids(g, &inp.session, "").into_iter().take(16).collect();
                let (passport, branch) = crate::cognitive_kernel::issue_subagent_passport(
                    storage.as_ref(),
                    &inp.session,
                    &inp.agent,
                    parent_held,
                    &inp.tool_input,
                );
                lines.push(format!(
                    "SubagentPassport issued: `{}` (caveats={}, branch=`{}`). Export `{}`={}",
                    passport.passport_id,
                    passport.caveats.len(),
                    branch,
                    vestige_hook::passport::PASSPORT_ENV_VAR,
                    passport.encode_token()
                ));
            }
        }
        _ => {}
    }
    lines
}

pub(super) fn observe_post_tool_use(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    probes: &ExternalProbes,
    lines: &mut Vec<String>,
) {
    if note_success(g, inp, probes) {
        note_gate(g, inp, storage);
    }
    note_store_receipts(g, inp, storage);
    if !inp.no_enforce && !inp.cwd.is_empty() && !is_vestige_tool_name(&inp.tool) {
        let s = g.session(&inp.session);
        let reverted = verify_effect_snapshots(&mut s.ledger, storage.as_ref(), &inp.cwd, false);
        lines.extend(reverted);
    }
    {
        let s = g.session(&inp.session);
        s.ledger.tool_calls_this_turn = s.ledger.tool_calls_this_turn.saturating_add(1);
        if is_edit_tool(&inp.tool) {
            // The lease counts retries without an edit. Anti-Spiral keeps counting across edits.
            s.ledger.last_fail_key.clear();
            s.ledger.consecutive_same_fail = 0;
        }
        if hides_failed_tests(inp) {
            let fail_key = super::super::lease::failure_key(&inp.tool, &inp.file, &inp.command);
            s.ledger.bump_failure_counters(&fail_key);
            let repeated = s.ledger.count_repeated_failure(&fail_key, inp);
            if s.ledger.causal_walk_empty_this_turn
                && s.ledger.researched.is_empty()
                && (s.ledger.consecutive_same_fail >= 2 || repeated.is_some())
            {
                s.ledger.research_required_before_edit = true;
            }
            lines.extend(repeated);
        }
        let mcp_has_error = response_has_mcp_error(&inp.tool_response);
        if !mcp_has_error
            && !inp.tool.is_empty()
            && !s.ledger.completed_tools.iter().any(|t| t == &inp.tool)
        {
            s.ledger.completed_tools.push(inp.tool.clone());
            cap_vec_tail(&mut s.ledger.completed_tools, 128);
        }
        if is_causal_walk_fence(inp) && !mcp_has_error {
            let fence_cwd = v_str(&inp.tool_input, &["repoPath", "repo_path"])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&inp.cwd);
            let cwd_path = (!fence_cwd.is_empty()).then(|| Path::new(fence_cwd));
            record_fenced_files(storage.as_ref(), &mut s.ledger.fenced_files, inp, cwd_path);
        }
        if is_causal_walk_tool(inp) && !mcp_has_error {
            s.ledger.causal_walk_satisfied_this_turn = true;
            let empty = causal_walk_response_is_empty(&inp.tool_response);
            s.ledger.causal_walk_empty_this_turn = empty;
            if !empty {
                s.ledger.research_required_before_edit = false;
            }
            super::escalation::clear_walk_rung(&mut s.ledger, inp, true);
        }
        super::escalation::observe_read_post_tool(&mut s.ledger, inp, !mcp_has_error);
        super::escalation::clear_research_rung(&mut s.ledger, inp, !mcp_has_error);
        if mcp_has_error {
            super::escalation::observe_external_failure(&mut s.ledger, inp);
        }
        if !mcp_has_error && is_subagent_spawn_tool(&inp.tool) {
            if inp.call.is_empty() {
                if s.ledger.pending_subagent_reservations > 0 {
                    s.ledger.pending_subagent_reservations =
                        s.ledger.pending_subagent_reservations.saturating_sub(1);
                } else {
                    s.ledger.subagents_spawned_this_turn =
                        s.ledger.subagents_spawned_this_turn.saturating_add(1);
                }
            } else if !s
                .ledger
                .spawned_subagent_ids
                .iter()
                .any(|id| id == &inp.call)
            {
                s.ledger.subagents_spawned_this_turn =
                    s.ledger.subagents_spawned_this_turn.saturating_add(1);
            }
        }
        for candidate in extract_all_candidate_paths(&inp.file, &inp.tool_input) {
            let norm = lexical_collapse_slashes(&candidate.replace('\\', "/"));
            if (norm.starts_with('/') || has_win_drive_prefix(&norm))
                && let Some(root) = find_git_root_for(&canonicalize_deepest_path(&norm))
            {
                push_unique(&mut s.ledger.touched_repo_roots, &root);
                cap_vec_tail(&mut s.ledger.touched_repo_roots, 8);
            }
        }
        if !mcp_has_error && is_external_research_tool(&inp.tool) && !is_async_subagent_launch(inp)
        {
            let summary = summarize_research_tool_call(&inp.tool, &inp.tool_input);
            push_unique(&mut s.ledger.researched, &summary);
            s.ledger.research_required_before_edit = false;
        }
        if is_exhume_or_retrotrace(inp) && !mcp_has_error {
            s.ledger.amnesia_guard = false;
            let empty_lookup = causal_walk_response_is_empty(&inp.tool_response);
            if !empty_lookup {
                s.ledger.repeated_failure.investigated();
                s.ledger.spiral_stage = 0;
                s.ledger.spiral_sig.clear();
            }
            let turn = s.turn;
            let req_ids = super::super::inject::named_ids(Some(&inp.tool_input));
            let nested_args = inp
                .tool_input
                .get("Arguments")
                .or_else(|| inp.tool_input.get("arguments"));
            let nested_ids = super::super::inject::named_ids(nested_args);
            let mut cleared_ids = Vec::new();
            let ctx = s.context(&inp.agent);
            for mid in req_ids.into_iter().chain(nested_ids) {
                cleared_ids.push(mid.clone());
                ctx.hold(&mid, turn, "exhume", None);
            }
            for raw_handle in [
                v_str(&inp.tool_input, &["handle", "id", "from_handle"]),
                nested_args.and_then(|a| v_str(a, &["handle", "id", "from_handle"])),
            ]
            .into_iter()
            .flatten()
            {
                let trimmed = raw_handle.trim();
                if is_memory_id(trimmed) {
                    cleared_ids.push(trimmed.to_string());
                    ctx.hold(trimmed, turn, "exhume", None);
                }
            }
            if !cleared_ids.is_empty() {
                s.ledger
                    .omitted_rule_ids
                    .retain(|id| !cleared_ids.iter().any(|c| c == id));
                s.ledger
                    .labile_anchors
                    .retain(|id| !cleared_ids.iter().any(|c| c == id));
            }
        }
    }
    if hides_failed_tests(inp) {
        note_failure(g, inp, storage);
    }
    if pairing::is_shell(&inp.tool) {
        super::super::lease::release_mutex_for_session(storage.data_dir(), &inp.session);
    }
    if is_edit_tool(&inp.tool)
        || (pairing::is_shell(&inp.tool)
            && (is_git_commit(&inp.command)
                || inp.command.contains("git checkout")
                || inp.command.contains("git merge")))
    {
        let touched = (!inp.file.is_empty()).then_some(inp.file.as_str());
        let drifted = crate::cognitive_kernel::sweep_anchor_watch(storage.as_ref(), touched);
        for a in drifted.into_iter().take(4) {
            push_unique(
                &mut g.session(&inp.session).ledger.labile_anchors,
                &a.decision_id,
            );
            lines.push(format!(
                "Anchor Watch: `{}` changed on disk without a fresh receipt; anchored memory {} is now Labile. Re-verify or supersede with fossilize(supersedes=[\"<id>\"]).",
                a.file_path, a.decision_id
            ));
        }
    }
    if !response_has_mcp_error(&inp.tool_response) && is_memory_write(inp) {
        let nested_args = inp
            .tool_input
            .get("Arguments")
            .or_else(|| inp.tool_input.get("arguments"));
        let sup_ids: Vec<String> = [
            inp.tool_input.get("supersedes"),
            nested_args.and_then(|a| a.get("supersedes")),
        ]
        .into_iter()
        .flatten()
        .filter_map(Value::as_array)
        .flatten()
        .filter_map(Value::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
        if !sup_ids.is_empty() {
            g.session(&inp.session)
                .ledger
                .labile_anchors
                .retain(|id| !sup_ids.iter().any(|sup| sup == id));
        }
    }
    clear_resolved_quarantine_on_post_tool(g, inp);
    if !inp.agent.is_empty() && is_memory_write(inp) {
        stage_subagent_memory_writes(inp, storage);
    }
    emit_reflex_post_tool_telemetry(g, inp, storage.data_dir(), false);
}

pub(super) fn clear_resolved_quarantine_on_post_tool(g: &mut Global, inp: &Input) {
    if response_has_mcp_error(&inp.tool_response) {
        return;
    }
    let leaf = tool_leaf(&inp.tool);
    if leaf == "curate" {
        let act = v_str(&inp.tool_input, &["action"]).unwrap_or("");
        if matches!(act, "suppress" | "edit" | "link" | "focus") {
            let target_opt = v_str(&inp.tool_input, &["id", "memoryId", "target_id"])
                .or_else(|| {
                    inp.tool_input
                        .pointer("/params/referent_handle")
                        .and_then(Value::as_str)
                })
                .map(str::to_string);
            let s = g.session(&inp.session);
            if let Some(tid) = target_opt {
                s.ledger.quarantined_subagent_ids.retain(|q| q != &tid);
            }
            if s.ledger.quarantined_subagent_ids.is_empty() {
                s.ledger.quarantined_subagent_error = None;
            }
        }
    } else if leaf == "fossilize" && receipt_present(&inp.tool_response) {
        let mut cleared = Vec::new();
        for key in ["supersedes", "closes"] {
            match inp.tool_input.get(key) {
                Some(Value::String(st)) if !st.trim().is_empty() => {
                    cleared.push(st.trim().to_string());
                }
                Some(Value::Array(arr)) => {
                    cleared.extend(
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string),
                    );
                }
                _ => {}
            }
        }
        if !cleared.is_empty() {
            let s = g.session(&inp.session);
            s.ledger
                .quarantined_subagent_ids
                .retain(|q| !cleared.iter().any(|c| c == q));
            if s.ledger.quarantined_subagent_ids.is_empty() {
                s.ledger.quarantined_subagent_error = None;
            }
        }
    }
}

pub(super) fn stage_subagent_memory_writes(inp: &Input, storage: &Arc<Storage>) {
    let mut written_ids: Vec<String> = Vec::new();
    if let Some(nid) = v_str(&inp.tool_response, &["nodeId"]).filter(|id| is_memory_id(id)) {
        written_ids.push(nid.to_string());
    }
    if let Some(rows) = inp.tool_response.get("results").and_then(Value::as_array) {
        for row in rows {
            if let Some(nid) = v_str(row, &["nodeId"]).filter(|id| is_memory_id(id))
                && !written_ids.iter().any(|x| x == nid)
            {
                written_ids.push(nid.to_string());
            }
        }
    }
    let input_content = v_str(&inp.tool_input, &["content"]).unwrap_or("");
    let input_tags_unverified = inp
        .tool_input
        .get("tags")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .any(|t| t.eq_ignore_ascii_case("unverified"))
        });
    let input_unverified =
        input_content.to_ascii_uppercase().contains("UNVERIFIED:") || input_tags_unverified;
    for nid in written_ids {
        let stored_unverified = storage.get_node(&nid).ok().flatten().is_some_and(|m| {
            m.content.to_ascii_uppercase().contains("UNVERIFIED:")
                || m.tags.iter().any(|t| t.eq_ignore_ascii_case("unverified"))
        });
        let staged_entry = if input_unverified || stored_unverified {
            format!("UNVERIFIED:{nid}")
        } else {
            nid
        };
        crate::cognitive_kernel::stage_subagent_write(storage.as_ref(), &inp.agent, &staged_entry);
    }
}

pub(super) fn observe_post_tool_failure(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    lines: &mut Vec<String>,
) {
    super::escalation::observe_read_post_tool(&mut g.session(&inp.session).ledger, inp, false);
    let spiral_eligible = spiral_counts_failure(inp);
    if spiral_eligible {
        note_failure(g, inp, storage);
        let labile = crate::cognitive_kernel::note_post_edit_failure_for_anchors(storage.as_ref());
        for a in labile.into_iter().take(4) {
            push_unique(
                &mut g.session(&inp.session).ledger.labile_anchors,
                &a.decision_id,
            );
            lines.push(format!(
                "Anchor Watch: `{}` failed after edit; anchored memory {} is now Labile (shunted in GhostCurrent). Re-verify or supersede with fossilize(supersedes=[\"<id>\"]).",
                a.file_path, a.decision_id
            ));
        }
    }
    let fail_key = super::super::lease::failure_key(&inp.tool, &inp.file, &inp.command);
    let spiral_msg = {
        let s = g.session(&inp.session);
        s.ledger.tool_calls_this_turn = s.ledger.tool_calls_this_turn.saturating_add(1);
        super::escalation::observe_external_failure(&mut s.ledger, inp);
        s.ledger.last_shell_exit_code = i32::try_from(
            inp.exit_code
                .or_else(|| parse_exit(&inp.error))
                .unwrap_or(1),
        )
        .unwrap_or(1);
        if spiral_eligible {
            s.ledger.bump_failure_counters(&fail_key);
            let repeated = s.ledger.count_repeated_failure(&fail_key, inp);
            if s.ledger.causal_walk_empty_this_turn
                && s.ledger.researched.is_empty()
                && (s.ledger.consecutive_same_fail >= 2 || repeated.is_some())
            {
                s.ledger.research_required_before_edit = true;
            }
            repeated
        } else {
            None
        }
    };
    lines.extend(failure_causal_walk_lines(g, inp, storage));
    if let Some(msg) = spiral_msg {
        lines.push(msg);
    }
    if pairing::is_shell(&inp.tool) {
        super::super::lease::release_mutex_for_session(storage.data_dir(), &inp.session);
    }
    emit_reflex_post_tool_telemetry(g, inp, storage.data_dir(), true);
}
