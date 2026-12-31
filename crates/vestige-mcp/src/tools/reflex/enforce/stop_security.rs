use super::*;

pub(super) fn stop_decision(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    probes: &ExternalProbes,
    d: &mut HostDecision,
) {
    let mut reasons = debts(g, inp, storage, probes);
    let agent_key = if inp.agent.is_empty() {
        "__main__".to_string()
    } else {
        inp.agent.clone()
    };
    let blocks = g
        .session(&inp.session)
        .ledger
        .agent_stop_blocks
        .get(&agent_key)
        .copied()
        .unwrap_or(0);
    if inp.event == "SubagentStop"
        && let Some(fault) = crate::cognitive_kernel::kernel_runtime_fault(storage.as_ref())
    {
        reasons.push(fault);
    }
    if inp.event == "SubagentStop" && !inp.agent.is_empty() {
        if reasons.is_empty() {
            if let Some(fold) =
                crate::cognitive_kernel::fold_subagent_stop(storage.as_ref(), &inp.agent)
            {
                if fold.branch_merged {
                    g.session(&inp.session)
                        .ledger
                        .subagent_stopped_with_debt
                        .retain(|a| a != &inp.agent);
                } else if let Some(err) = fold.merge_error {
                    let handles_note = if fold.quarantined_handles.is_empty() {
                        String::new()
                    } else {
                        format!(" [{}]", fold.quarantined_handles.join(", "))
                    };
                    let msg = format!(
                        "Output Operator blocked [COGNITIVE-KERNEL]: SubagentPassport `{}` branch merge quarantined{handles_note}: {err}. Verify with an execution receipt or supersede/close via fossilize(..., supersedes=[...]) before stopping.",
                        fold.passport_id
                    );
                    let s = g.session(&inp.session);
                    for qid in fold.quarantined_handles {
                        if !qid.is_empty() && !s.ledger.quarantined_subagent_ids.contains(&qid) {
                            s.ledger.quarantined_subagent_ids.push(qid);
                        }
                    }
                    s.ledger.quarantined_subagent_error = Some(msg.clone());
                    push_unique(&mut s.ledger.subagent_stopped_with_debt, &inp.agent);
                    reasons.push(msg);
                }
            }
        } else {
            let s = g.session(&inp.session);
            push_unique(&mut s.ledger.subagent_stopped_with_debt, &inp.agent);
        }
    }
    let has_hard_security_debt = reasons.iter().any(|r| {
        r.contains("[COGNITIVE-KERNEL]")
            || r.contains("[OP-STORAGE-DEGRADED]")
            || r.contains("[MEM-RULE]")
    });
    if !reasons.is_empty() && (inp.stop_hook_active || blocks >= 2) && !has_hard_security_debt {
        let advisory = format!(
            "[VESTIGE-STOP-ADVISORY] Allowing stop after {} block(s) to prevent an infinite loop. Remaining open debt(s): {}",
            blocks,
            reasons.join(" | ")
        );
        d.system_message = Some(match d.system_message.take() {
            Some(prev) => format!("{prev}\n{advisory}"),
            None => advisory,
        });
        return;
    }
    let (mut reason, next, overdue) = apply_valve(blocks, &reasons);
    if overdue && let Some(ref mut text) = reason {
        let _ = // SILENT-OK: fmt::Write for String is infallible
            write!(
                text,
                "\n[STOP-ESCALATION] Repeated Stop block #{next}: resolve the listed open debt directly or ask the owner before attempting to stop again."
            );
    }
    {
        let s = g.session(&inp.session);
        s.ledger.agent_stop_blocks.insert(agent_key, next);
        if inp.agent.is_empty() {
            s.ledger.stop_blocks = next;
        }
    }
    d.block_reason = reason;
}

pub(super) fn pre_tool_security_gates(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    d: &mut HostDecision,
) -> bool {
    if let Some(reason) = g.session(&inp.session).ledger.pending_steer_halt.take() {
        d.deny_pre_tool_with_halt(reason, true);
        return true;
    }
    let is_shell = pairing::is_shell(&inp.tool);
    let (shell_write_targets, shell_has_dynamic_write) = if is_shell {
        super::super::shell_ast::extract_write_targets(&inp.command)
    } else {
        (Vec::new(), false)
    };
    let current_fail_key = super::super::lease::failure_key(&inp.tool, &inp.file, &inp.command);
    let (tool_calls_this_turn, last_fail_key, consecutive_same_fail) = {
        let s = g.session(&inp.session);
        (
            s.ledger.tool_calls_this_turn,
            s.ledger.last_fail_key.clone(),
            s.ledger.consecutive_same_fail,
        )
    };
    let verdict = super::super::lease::check_pre_tool(&super::super::lease::PreToolCheck {
        data_dir: storage.data_dir(),
        session: &inp.session,
        is_edit: is_edit_tool(&inp.tool),
        is_shell,
        file: &inp.file,
        extra_files: &shell_write_targets,
        has_dynamic_write: shell_has_dynamic_write,
        command: &inp.command,
        tool_calls_this_turn,
        last_fail_key: &last_fail_key,
        consecutive_same_fail,
        current_fail_key: &current_fail_key,
    });
    if let Some(reason) = verdict.deny_reason {
        d.deny_pre_tool_with_halt(reason, verdict.halt_loop);
        return true;
    }
    // Cryptographic SubagentPassport capability gate: enforced BEFORE any tool executes.
    let env_pass_tok = std::env::var(vestige_hook::passport::PASSPORT_ENV_VAR)
        .ok()
        .filter(|s| !s.trim().is_empty());
    let inp_pass_tok = env_pass_tok.or_else(|| {
        inp.tool_input
            .get("vestige_passport")
            .or_else(|| inp.tool_input.get("passport"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
    });
    let require_passport = std::env::var("VESTIGE_REQUIRE_PASSPORT").ok().as_deref() == Some("1");
    if !inp.agent.is_empty() || inp_pass_tok.is_some() || require_passport {
        if is_shell && shell_has_dynamic_write {
            d.permission_decision = Some("deny".into());
            d.permission_reason = Some(
                "Vestige SubagentPassport [DYNAMIC-WRITE-DENY]: dynamic or unparseable shell write target is refused under SubagentPassport.".into(),
            );
            return true;
        }
        let all_candidates = extract_all_candidate_paths(&inp.file, &inp.tool_input);
        let primary_target = (!inp.file.is_empty())
            .then_some(inp.file.as_str())
            .or_else(|| all_candidates.first().map(String::as_str))
            .or_else(|| shell_write_targets.first().map(String::as_str));
        let mut extra_targets: Vec<String> = all_candidates
            .iter()
            .filter(|p| Some(p.as_str()) != primary_target)
            .cloned()
            .collect();
        for st in &shell_write_targets {
            if Some(st.as_str()) != primary_target
                && !extra_targets.iter().any(|existing| existing == st)
            {
                extra_targets.push(st.clone());
            }
        }
        let cwd_opt = (!inp.cwd.is_empty()).then(|| Path::new(&inp.cwd));
        let ns = inp
            .tool_input
            .get("scope")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let pre_mem_mut = {
            let leaf = tool_leaf(&inp.tool);
            let act = inp
                .tool_input
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("save");
            (leaf == "fossilize"
                && (act.is_empty()
                    || act.eq_ignore_ascii_case("save")
                    || act.eq_ignore_ascii_case("backfill")))
                || (leaf == "curate" && !matches!(act, "list" | "get" | "status" | "inspect"))
        };
        let is_mutation =
            is_edit_tool(&inp.tool) || pre_mem_mut || is_memory_write(inp) || is_shell;
        if let Err(deny_reason) = crate::cognitive_kernel::verify_subagent_tool_ext(
            storage.as_ref(),
            &inp.session,
            &inp.agent,
            inp_pass_tok.as_deref(),
            tool_leaf(&inp.tool),
            primary_target,
            &extra_targets,
            cwd_opt,
            ns,
            is_mutation,
        ) {
            d.permission_decision = Some("deny".into());
            d.permission_reason = Some(deny_reason);
            return true;
        }
    }
    if is_shell && let Some(bypass_reason) = detect_shell_control_or_git_bypass(&inp.command) {
        d.permission_decision = Some("deny".into());
        d.permission_reason = Some(bypass_reason);
        return true;
    }
    false
}

pub(super) fn full_rule_text(storage: &Storage, mem_id: &str, fallback: &str) -> String {
    storage
        .get_node(mem_id)
        .ok() // SILENT-OK: an unreadable memory is left out of the message text
        .flatten()
        .map(|node| {
            node.content
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join(" | ")
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| fallback.to_string())
}

pub(super) fn find_real_link_id(
    storage: &Storage,
    files: &[&str],
    sha: Option<&str>,
) -> Option<String> {
    let retired = storage.superseded_node_ids().unwrap_or_default(); // SILENT-OK: on error old lessons stay in force, which is stricter
    let is_usable = |id: &str, skip_stop: bool| -> bool {
        !id.is_empty()
            && !retired.contains(id)
            && matches!(storage.get_node(id), Ok(Some(ref n)) if n.suppression_count == 0
                && n.is_currently_valid()
                && (!skip_stop || !n.tags.iter().any(|t| t == "operator-stop")))
    };
    if let Some(s) = sha.filter(|s| !s.trim().is_empty()) {
        for id in storage.resolve_handle(&format!("commit:{s}")).ids {
            if is_usable(&id, true) {
                return Some(id);
            }
        }
    }
    for f in files {
        let clean = f.trim().trim_start_matches("./").replace('\\', "/");
        if clean.is_empty() {
            continue;
        }
        for id in storage.resolve_handle(&format!("file:{clean}")).ids {
            if is_usable(&id, true) {
                return Some(id);
            }
        }
    }
    // O(1) stop path: do not scan/sort all N nodes when commit:/file: handles miss.
    None
}

pub(super) fn build_ready_remember_call_json(
    repo_path: &str,
    files: &[String],
    content: &str,
    tags: &[String],
    link_id: Option<&str>,
) -> String {
    let links = match link_id {
        Some(id) => serde_json::json!([{ "kind": "derived_from", "to": id }]),
        None => serde_json::json!([]),
    };
    serde_json::json!({
        "action": "save",
        "node_type": "decision",
        "repo_path": repo_path,
        "files": files,
        "tags": tags,
        "content": content,
        "decision_why": {
            "root_cause": "Describe the bug or requirement that prompted this change",
            "invariant": "Describe the condition future edits must preserve",
            "rejected_alternatives": [{
                "alternative": "Leaving previous unguarded implementation unchanged",
                "why_rejected": "Failed to satisfy the required invariant for this change"
            }],
            "verification": "Describe the test command and observed pass output"
        },
        "links": links,
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn global(dir: &Path) -> Global {
        Global {
            dir: dir.join("reflex"),
            p: Persisted::default(),
            sessions: HashMap::new(),
            in_flight: Vec::new(),
            dirty: false,
            last_persist: 0,
            last_heartbeat: 0,
            bg_running: false,
        }
    }

    /// The reason a `SubagentStop` is blocked, or "" when it passes.
    fn subagent_stop(g: &mut Global, storage: &Arc<Storage>, agent: &str) -> String {
        let inp = Input {
            event: "SubagentStop".to_string(),
            session: "s".to_string(),
            agent: agent.to_string(),
            ..Default::default()
        };
        let mut decision = HostDecision::default();
        stop_decision(g, &inp, storage, &ExternalProbes::default(), &mut decision);
        decision.block_reason.unwrap_or_default()
    }

    #[test]
    fn a_corrupt_kernel_file_blocks_subagent_stop_until_it_is_dealt_with() -> TestResult {
        let dir = tempfile::tempdir()?;
        let storage = crate::strata_memory::open(dir.path())?;
        let reflex = storage.data_dir().join("reflex");
        let file = reflex.join("kernel-runtime.json");
        std::fs::create_dir_all(&reflex)?;
        std::fs::write(&file, "{torn")?;
        let mut g = global(dir.path());
        let reason = subagent_stop(&mut g, &storage, "child");
        assert!(
            reason.contains("subagent records are missing"),
            "{reason:?}"
        );
        // A new record heals the file. The lost ones are still lost.
        let _ = crate::cognitive_kernel::issue_subagent_passport(
            &*storage,
            "s",
            "child",
            Vec::new(),
            &Value::Null,
        );
        for agent in ["child", ""] {
            let reason = subagent_stop(&mut g, &storage, agent);
            assert!(
                reason.contains("subagent records are missing"),
                "{reason:?}"
            );
        }
        std::fs::remove_file(reflex.join("kernel-runtime.json.corrupt"))?;
        let reason = subagent_stop(&mut g, &storage, "child");
        assert!(reason.is_empty(), "{reason:?}");
        Ok(())
    }

    #[test]
    fn an_unreadable_kernel_file_blocks_subagent_stop() -> TestResult {
        let dir = tempfile::tempdir()?;
        let storage = crate::strata_memory::open(dir.path())?;
        let file = storage
            .data_dir()
            .join("reflex")
            .join("kernel-runtime.json");
        std::fs::create_dir_all(&file)?;
        let mut g = global(dir.path());
        let reason = subagent_stop(&mut g, &storage, "child");
        assert!(reason.contains("cannot be read"), "{reason:?}");
        std::fs::remove_dir(&file)?;
        let reason = subagent_stop(&mut g, &storage, "child");
        assert!(reason.is_empty(), "{reason:?}");
        Ok(())
    }
}
