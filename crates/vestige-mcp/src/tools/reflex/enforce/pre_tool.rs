use super::*;

#[path = "pre_tool/fence.rs"]
mod fence;
use fence::finalize_pre_tool_allowed;

pub(super) fn pre_tool_decision(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    d: &mut HostDecision,
) {
    // Owner Execution Lease, instant mid-session HALT, SubagentPassport, and control-plane gates.
    if pre_tool_security_gates(g, inp, storage, d) {
        return;
    }
    if fence::check_command_permit_or_repeat(g, inp, d) {
        return;
    }
    if fence::check_workflow_gates(g, inp, d) {
        return;
    }
    if !inp.no_enforce
        && fence::strict_workflow_enabled(inp)
        && is_subagent_spawn_tool(&inp.tool)
        && let Some(limit) = resolve_owner_subagent_limit(storage.as_ref(), &inp.cwd)
    {
        let used = g.sessions.get(&inp.session).map_or(0, |s| {
            let ids = u32::try_from(s.ledger.spawned_subagent_ids.len()).unwrap_or(u32::MAX);
            s.ledger.subagents_spawned_this_turn.max(ids)
        });
        if used >= limit {
            d.deny_pre_tool(format!(
                "Vestige Subagent Cap [OP-SUBAGENT-LIMIT]: already spawned {used}/{limit} subagents this turn (owner limit). Work directly or finish existing subagents."
            ));
            return;
        }
    }
    let is_mutating_edit_or_write = is_edit_tool(&inp.tool)
        || (pairing::is_shell(&inp.tool) && is_shell_command_mutating_write(&inp.command));
    if !inp.no_enforce
        && is_mutating_edit_or_write
        && let Some(s) = g.sessions.get(&inp.session)
    {
        if !s.ledger.omitted_rule_ids.is_empty() {
            d.deny_pre_tool(format!(
                "Vestige Rule Budget Gate [OP-OMITTED-RULES]: recall omitted rule IDs before mutating: {}",
                s.ledger.omitted_rule_ids.join(", ")
            ));
            return;
        }
        if let Some(ref err) = s.ledger.storage_error_pending {
            d.deny_pre_tool(format!("Vestige Storage Gate [OP-STORAGE-ERR]: {err}"));
            return;
        }
    }
    if let Some(reason) = fence::cmd_rule_deny_reason(inp, storage.as_ref()) {
        d.deny_pre_tool(reason);
        return;
    }
    let is_workspace_tool = !inp.tool.trim().is_empty()
        && !is_vestige_tool_name(&inp.tool)
        && !is_non_code_ui_tool(&inp.tool)
        && !is_known_safe_readonly_tool(&inp.tool);
    if !inp.no_enforce
        && fence::strict_workflow_enabled(inp)
        && (is_mutating_edit_or_write || is_workspace_tool)
        && g.sessions
            .get(&inp.session)
            .is_some_and(|s| s.ledger.amnesia_guard)
    {
        d.deny_pre_tool(
            "Vestige Amnesia Lock [OP-AMNESIA-LOCK]: context compacted this session. Call `exhume` or `retrotrace` once to re-ground active constraints before mutating files.",
        );
        return;
    }
    if !inp.no_enforce && is_mutating_edit_or_write {
        let now_sec = Utc::now().timestamp();
        let cur_agent = inp.agent.trim();
        let effective_agent = if cur_agent.is_empty() {
            "main"
        } else {
            cur_agent
        };
        let held = held_ids(g, &inp.session, cur_agent);
        let retired = storage.superseded_node_ids().unwrap_or_default(); // SILENT-OK: fail-safe keeps old incident nodes guarded
        let mut candidate_paths = extract_all_candidate_paths(&inp.file, &inp.tool_input);
        if pairing::is_shell(&inp.tool) {
            let (shell_targets, _) =
                extract_shell_write_candidates_fast(&inp.command, &inp.cwd, &[], None, None);
            for t in shell_targets {
                if !candidate_paths.iter().any(|p| p == &t) {
                    candidate_paths.push(t);
                }
            }
        }
        let mut lease_paths: Vec<String> = Vec::new();
        for raw_p in candidate_paths {
            let eff_cwd = target_repo_cwd(&raw_p, &inp.cwd);
            let norm = normalize_repo_path(&raw_p, &eff_cwd);
            if norm.is_empty() {
                continue;
            }
            // OP-LEASE-COLLISION: block concurrent distinct agents (including main) writing the same canonical file.
            if let Some((owner, exp)) = g
                .sessions
                .get(&inp.session)
                .and_then(|s| s.ledger.active_file_leases.get(&norm))
                && owner != effective_agent
                && !owner.is_empty()
                && *exp > now_sec
            {
                d.deny_pre_tool(format!(
                    "Vestige Lease Collision [OP-LEASE-COLLISION]: `{norm}` is currently leased by agent `{owner}` until epoch {exp}. Wait or release lease before editing."
                ));
                return;
            }
            // OP-INCIDENT-LOCK: require recalling active incident/postmortem nodes anchored to this file in this repo.
            let repo_scope = RepoScope::new(&eff_cwd);
            for anchor in [norm.as_str()] {
                for id in storage.resolve_handle(&format!("file:{anchor}")).ids {
                    if retired.contains(&id) || held.contains(&id) {
                        continue;
                    }
                    if let Ok(Some(node)) = storage.get_node(&id)
                        && node.suppression_count == 0
                        && node.is_currently_valid()
                        && repo_scope.matches(&node.tags)
                        && node
                            .tags
                            .iter()
                            .any(|t| matches!(t.as_str(), "incident" | "postmortem"))
                    {
                        d.deny_pre_tool(format!(
                            "Vestige Incident Lock [OP-INCIDENT-LOCK]: `{norm}` has active incident/postmortem `{id}`. Call `exhume(handle=\"{id}\")` before editing."
                        ));
                        return;
                    }
                }
            }
            lease_paths.push(norm);
        }
        // Grant leases only after every target passes both collision and incident checks.
        for norm in lease_paths {
            g.session(&inp.session)
                .ledger
                .active_file_leases
                .insert(norm, (effective_agent.to_string(), now_sec + 300));
        }
    }
    if fence::strict_workflow_enabled(inp)
        && !inp.no_enforce
        && is_mutating_edit_or_write
        && g.sessions.get(&inp.session).is_some_and(|s| {
            s.ledger.research_required_before_edit && s.ledger.researched.is_empty()
        })
    {
        d.deny_pre_tool(
            "Vestige Research Gate [OP-RESEARCH-REQUIRED]: causal_walk found no recorded cause and the same failure returned. Look it up first using WebSearch, search_web, WebFetch, or a research subagent before making another edit. Edits unlock immediately once research runs.",
        );
        return;
    }
    let is_real_file_edit = is_edit_tool(&inp.tool);
    let is_non_shell_mcp = inp.tool.trim().to_ascii_lowercase().starts_with("mcp__")
        && !pairing::is_shell(&inp.tool)
        && !pairing::is_shell(tool_leaf(&inp.tool));
    let carries_command = !inp.command.trim().is_empty() || inp.command_unreadable;
    let effective_is_shell = pairing::is_shell(&inp.tool)
        || (!is_real_file_edit
            && !is_vestige_tool_name(&inp.tool)
            && !is_known_safe_readonly_tool(&inp.tool)
            && !is_non_shell_mcp
            && carries_command);
    if !inp.no_enforce {
        if inp.tool.trim().is_empty() {
            d.deny_pre_tool(
                "Vestige Input Gate [OP-PARSE-FAIL]: tool call has no readable tool_name; blocked fail-closed.",
            );
            return;
        }
        if effective_is_shell && (inp.command_unreadable || inp.command.trim().is_empty()) {
            d.deny_pre_tool(format!(
                "Vestige Input Gate [OP-PARSE-FAIL]: shell tool `{}` has missing or unreadable command; blocked fail-closed.",
                inp.tool
            ));
            return;
        }
        if is_real_file_edit && extract_all_candidate_paths(&inp.file, &inp.tool_input).is_empty() {
            d.deny_pre_tool(format!(
                "Vestige Input Gate [OP-PARSE-FAIL]: edit/write tool `{}` has no readable target path; blocked fail-closed.",
                inp.tool
            ));
            return;
        }
        if !is_real_file_edit
            && !effective_is_shell
            && !is_vestige_tool_name(&inp.tool)
            && !is_known_safe_readonly_tool(&inp.tool)
            && !vestige_hook::rules::is_known_host_tool(&inp.tool)
        {
            // Unknown tool: hold a script to every shell rule and a named file to every write rule.
            if !is_non_shell_mcp
                && let Some(script) = vestige_hook::rules::unknown_tool_script(&inp.tool_input)
            {
                let mut as_shell = inp.clone();
                as_shell.command = script.to_string();
                as_shell.tool = "Bash".to_string();
                pre_tool_decision(g, &as_shell, storage, d);
                return;
            }
            let mut named = extract_all_candidate_paths(&inp.file, &inp.tool_input);
            named.extend(vestige_hook::rules::unknown_tool_paths(&inp.tool_input));
            if !named.is_empty() {
                let mut as_write = inp.clone();
                as_write.tool = if vestige_hook::rules::is_reader_tool(&inp.tool) {
                    "Read".to_string()
                } else {
                    "Write".to_string()
                };
                if let Some(map) = as_write.tool_input.as_object_mut() {
                    map.insert("paths".to_string(), json!(named));
                }
                pre_tool_decision(g, &as_write, storage, d);
                return;
            }
        }
    }
    let is_ro_exempt = is_known_safe_readonly_tool(&inp.tool)
        || is_vestige_tool_name(&inp.tool)
        || (!is_real_file_edit && effective_is_shell && is_readonly_corrupt_fallback(&inp.command));
    let mut cached_rule_engine: Option<Arc<vestige_hook::rules::RuleEngine>> = None;
    if !inp.no_enforce && !is_vestige_tool_name(&inp.tool) {
        ensure_compiled_rules_bootstrapped(storage.as_ref());
        let engine_opt = match try_load_effective_rule_engine(storage.data_dir()) {
            Ok(e) => e,
            Err(err) => {
                if is_ro_exempt {
                    None
                } else {
                    d.deny_pre_tool(format!(
                        "Vestige Active Rule Gate [OP-RULES-CORRUPT]: failed to load compiled rules ({err}); failing closed."
                    ));
                    return;
                }
            }
        };
        cached_rule_engine.clone_from(&engine_opt);
        if let Some(engine) = engine_opt {
            let write_text = is_real_file_edit
                .then(|| extract_added_write_payload_text(&inp.tool_input))
                .flatten();
            let old_text_for_rule = is_real_file_edit
                .then(|| extract_old_payload_text(&inp.tool_input))
                .flatten();
            let cwd_path = (!inp.cwd.is_empty()).then(|| Path::new(&inp.cwd));
            let cmd_opt = (!inp.command.is_empty()).then_some(inp.command.as_str());
            let eval_tool = if effective_is_shell && !pairing::is_shell(&inp.tool) {
                "Bash"
            } else {
                inp.tool.as_str()
            };
            let is_reader_check = vestige_hook::rules::is_reader_tool(&inp.tool);
            let candidate_paths = if is_real_file_edit || is_reader_check {
                extract_all_candidate_paths(&inp.file, &inp.tool_input)
            } else {
                Vec::new()
            };
            let mut violations = if !is_real_file_edit && !is_reader_check && cmd_opt.is_none() {
                Vec::new()
            } else if candidate_paths.is_empty() {
                engine.evaluate_tool_payload_with_old(
                    eval_tool,
                    None,
                    old_text_for_rule.as_deref(),
                    write_text.as_deref(),
                    cmd_opt,
                    cwd_path,
                )
            } else {
                candidate_paths
                    .iter()
                    .find_map(|p| {
                        let file_cwd = target_repo_cwd(p, &inp.cwd);
                        let file_cwd_path = (!file_cwd.is_empty()).then(|| Path::new(&file_cwd));
                        let v = engine.evaluate_tool_payload_with_old(
                            eval_tool,
                            Some(p.as_str()),
                            old_text_for_rule.as_deref(),
                            write_text.as_deref(),
                            cmd_opt,
                            file_cwd_path.or(cwd_path),
                        );
                        (!v.is_empty()).then_some(v)
                    })
                    .unwrap_or_default()
            };
            if violations.is_empty() {
                let mut completed = g
                    .sessions
                    .get(&inp.session)
                    .map_or_default(|s| s.ledger.completed_tools.clone());
                for t in &inp.completed_tools {
                    push_unique(&mut completed, t);
                }
                violations = engine.evaluate_tool_order(eval_tool, cmd_opt, &completed);
            }
            if let Some(v) = violations.first() {
                let rule_full = full_rule_text(storage.as_ref(), &v.source_memory_id, &v.summary);
                d.deny_pre_tool(format!(
                    "Vestige Active Rule Gate [MEM-RULE {} / {}]: {} (matched: `{}`). Remediation: {} Causal context: exhume(handle=\"{}\"). Do not run this. Only the owner can lift it.",
                    v.rule_id,
                    v.source_memory_id,
                    rule_full,
                    v.matched_snippet,
                    v.remediation,
                    v.source_memory_id
                ));
                return;
            }
        }
    }
    // Verify no out-of-band / background rejected write landed on disk before running the next tool or commit.
    if !inp.no_enforce
        && !inp.cwd.is_empty()
        && !is_vestige_tool_name(&inp.tool)
        && !is_known_safe_readonly_tool(&inp.tool)
    {
        let s = g.session(&inp.session);
        let reverted = verify_effect_snapshots(&mut s.ledger, storage.as_ref(), &inp.cwd, false);
        if let Some(first_rev) = reverted.first() {
            d.deny_pre_tool(first_rev.clone());
            return;
        }
    }
    let dw_entry = if effective_is_shell {
        match active_decision_why_cached(storage.as_ref(), &inp.cwd) {
            Ok(entry) => Some((RepoScope::new(&inp.cwd), entry)),
            Err(why) if !inp.no_enforce => {
                d.deny_pre_tool(why);
                return;
            }
            Err(why) => {
                tracing::warn!(reason = %why, "active_decision_why_cached failed while no_enforce is active");
                None
            }
        }
    } else {
        None
    };
    let (dw_protected_files, dw_matcher) = dw_entry
        .as_ref()
        .map_or((Vec::new(), None), |(_, entry)| entry.clone());
    let (shell_static_targets, shell_hidden_var_target) = if effective_is_shell {
        let repo_ref = dw_entry.as_ref().map(|(r, _)| r);
        extract_shell_write_candidates_fast(
            &inp.command,
            &inp.cwd,
            &dw_protected_files,
            dw_matcher.as_deref(),
            repo_ref,
        )
    } else {
        (Vec::new(), false)
    };
    if !inp.no_enforce
        && effective_is_shell
        && shell_hidden_var_target
        && !dw_protected_files.is_empty()
    {
        d.deny_pre_tool(
            "Vestige Counterfactual Gate [OP-REJECTED-ALT]: shell write target is hidden inside a variable while protected Decision-Why invariants exist. Pass the literal file path so Vestige can verify it.",
        );
        return;
    }
    if !inp.no_enforce
        && effective_is_shell
        && let Some(bypass_reason) = detect_shell_control_or_git_bypass(&inp.command)
    {
        d.deny_pre_tool(bypass_reason);
        return;
    }
    // Check `ForbidPathPrefix` compiled rules against shell write/delete targets too.
    if !inp.no_enforce
        && effective_is_shell
        && !shell_static_targets.is_empty()
        && let Some(ref engine) = cached_rule_engine
    {
        let cwd_path = (!inp.cwd.is_empty()).then(|| Path::new(&inp.cwd));
        for st in &shell_static_targets {
            let vs = engine.evaluate_tool_payload("Write", Some(st.as_str()), None, None, cwd_path);
            if let Some(v) = vs.first() {
                let rule_full = full_rule_text(storage.as_ref(), &v.source_memory_id, &v.summary);
                d.deny_pre_tool(format!(
                    "Vestige Active Rule Gate [MEM-RULE {} / {}]: {} (matched: `{}`). Remediation: {} Causal context: exhume(handle=\"{}\"). Do not run this. Only the owner can lift it.",
                    v.rule_id,
                    v.source_memory_id,
                    rule_full,
                    v.matched_snippet,
                    v.remediation,
                    v.source_memory_id
                ));
                return;
            }
        }
    }
    // Pre-Edit Gate + Organ 2 (Matzinger Danger Co-Stimulation): match strictly on repo-relative
    // `file:<repo_rel_path>` within active scope, surface non-owner fences as advisory context,
    // and pass real session telemetry counts into `CognitiveSuiteInput`.
    if !inp.no_enforce && (is_real_file_edit || !shell_static_targets.is_empty()) {
        let mut candidate_paths = extract_all_candidate_paths(&inp.file, &inp.tool_input);
        for st in &shell_static_targets {
            if !candidate_paths.iter().any(|p| p == st) {
                candidate_paths.push(st.clone());
            }
        }
        // Ignore caller-supplied `tool_input.scope`; use server-controlled active scope only.
        let active_scope = "user";
        let (
            has_open_danger,
            open_failure_count,
            falsified_streak,
            expected_min_tests,
            executed_tests,
            last_exit_code,
            last_stdout,
        ) = g.sessions.get(&inp.session).map_or(
            (false, 0usize, 0u32, 0usize, 0usize, 0i32, Vec::new()),
            |s| {
                let fail_cnt = s.open_failures.len().max(s.ledger.unpaired.len());
                let danger = fail_cnt > 0
                    || s.ledger
                        .quarantined_subagent_error
                        .as_deref()
                        .is_some_and(|e| !e.is_empty());
                let has_ran_tests = !s.ledger.gates.is_empty() || s.ledger.last_executed_tests > 0;
                (
                    danger,
                    fail_cnt,
                    s.ledger.consecutive_same_fail,
                    usize::from(has_ran_tests),
                    s.ledger.last_executed_tests,
                    s.ledger.last_shell_exit_code,
                    s.ledger.last_test_stdout.as_bytes().to_vec(),
                )
            },
        );
        let new_write_text = extract_added_write_payload_text(&inp.tool_input);
        let old_write_text = extract_old_payload_text(&inp.tool_input);
        for candidate in candidate_paths {
            let file_cwd = target_repo_cwd(&candidate, &inp.cwd);
            let file_cwd_path = (!file_cwd.is_empty()).then(|| Path::new(&file_cwd));
            let norm_file = normalize_repo_path(&candidate, &file_cwd);
            if is_real_file_edit
                && let Some(rejected_deny) = check_counterfactual_rejected_alternatives(
                    storage.as_ref(),
                    &norm_file,
                    &candidate,
                    old_write_text.as_deref(),
                    new_write_text.as_deref(),
                    &file_cwd,
                )
            {
                d.deny_pre_tool(rejected_deny);
                return;
            }
            let required_sigs = match compute_file_fence_sigs(
                storage.as_ref(),
                &norm_file,
                file_cwd_path,
                active_scope,
            ) {
                Ok(sigs) => sigs,
                Err(err) => {
                    d.deny_pre_tool(format!(
                        "Vestige Pre-Edit Gate [OP-STORAGE-ERR]: failed to verify fences on `{norm_file}` ({err}); failing closed."
                    ));
                    return;
                }
            };
            let already_fenced = g.sessions.get(&inp.session).is_some_and(|s| {
                if required_sigs.is_empty() {
                    s.ledger.fenced_files.iter().any(|f| {
                        f == &norm_file
                            || f == &candidate
                            || f.starts_with(&format!("{norm_file}#"))
                    })
                } else {
                    required_sigs
                        .iter()
                        .all(|sig| s.ledger.fenced_files.iter().any(|f| f == sig))
                }
            });
            if !already_fenced {
                let report = crate::cognitive_kernel::simulate_edit_blast_radius(
                    storage.as_ref(),
                    &norm_file,
                    file_cwd_path,
                );
                if let Some(danger_deny) =
                    crate::cognitive_kernel::evaluate_danger_costimulation_with_blast(
                        storage.as_ref(),
                        &norm_file,
                        &report,
                        has_open_danger,
                    )
                {
                    d.deny_pre_tool(danger_deny);
                    return;
                }
                let owner_fence_line = classify_repo_rel_fence(
                    storage.as_ref(),
                    &norm_file,
                    file_cwd_path,
                    active_scope,
                );
                let gov_report = crate::cognitive_kernel::evaluate_cognitive_governors(
                    &vestige_core::cognitive::CognitiveSuiteInput {
                        expected_min_tests: u32::try_from(expected_min_tests).unwrap_or(u32::MAX),
                        executed_tests: u32::try_from(executed_tests).unwrap_or(u32::MAX),
                        exit_code: last_exit_code,
                        stdout: last_stdout.clone(),
                        open_failures: open_failure_count,
                        drifted_fences: report.labile_drifted_memories.len(),
                        target_out_degree: report.anchored_memories.len(),
                        has_walk_proof: already_fenced,
                        signal2_damage_active: open_failure_count >= 2
                            && !report.labile_drifted_memories.is_empty(),
                        falsified_streak,
                    },
                );
                let has_blocking_drift_or_gov = !report.labile_drifted_memories.is_empty()
                    || matches!(
                        gov_report.highest_decision,
                        vestige_core::cognitive::CognitiveDecision::Block
                            | vestige_core::cognitive::CognitiveDecision::Quarantine
                    );
                if owner_fence_line.is_some() || (has_open_danger && has_blocking_drift_or_gov) {
                    let mut detail = Vec::new();
                    if let Some(f) = owner_fence_line {
                        detail.push(f);
                    }
                    if !report.labile_drifted_memories.is_empty() {
                        detail.push(format!(
                            "Labile/drifted anchored memories: [{}]",
                            report.labile_drifted_memories.join(", ")
                        ));
                    }
                    if !gov_report.receipts.is_empty() {
                        let codes: Vec<&str> = gov_report
                            .receipts
                            .iter()
                            .map(|r| r.governor_code)
                            .collect();
                        detail.push(format!("governors=[{}]", codes.join(",")));
                    }
                    let repo_root = if file_cwd.trim().is_empty() {
                        ".".to_string()
                    } else {
                        find_git_root_for(&file_cwd).unwrap_or_else(|| file_cwd.clone())
                    };
                    let line_count = read_repo_file_text(&norm_file, &file_cwd)
                        .map_or(1, |s| s.lines().count().max(1));
                    let fence_json = serde_json::json!({
                        "action": "fence",
                        "repoPath": repo_root,
                        "targets": [format!("{norm_file}:1-{line_count}")],
                    })
                    .to_string();
                    d.deny_pre_tool(format!(
                        "Vestige Pre-Edit Gate [FENCE/LABILE]: `{norm_file}` has active invariants ({}). Call: retrotrace({fence_json}) before editing.",
                        detail.join("; ")
                    ));
                    return;
                }
            }
            // One changed line can complete a rejected fix whose rest is already in the file, so the
            // file is checked as it would be.
            if is_real_file_edit
                && let Some(rejected_deny) = check_file_after_edit(
                    storage.as_ref(),
                    &norm_file,
                    &candidate,
                    &file_cwd,
                    &inp.tool_input,
                )
            {
                d.deny_pre_tool(rejected_deny);
                return;
            }
            if effective_is_shell {
                let disk_old = read_repo_file_text(&norm_file, &file_cwd);
                if let Some(rejected_deny) = check_counterfactual_rejected_alternatives_shell(
                    storage.as_ref(),
                    &norm_file,
                    &candidate,
                    disk_old.as_deref(),
                    &inp.command,
                    &file_cwd,
                ) {
                    d.deny_pre_tool(rejected_deny);
                    return;
                }
            }
        }
    }
    finalize_pre_tool_allowed(g, inp, storage, d);
}
