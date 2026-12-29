use super::*;

pub(super) fn debts(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    probes: &ExternalProbes,
) -> Vec<String> {
    let mut reasons = Vec::new();
    let waivers = match vestige_hook::rules::waivers::load_active_waivers(storage.data_dir()) {
        Ok(w) => w,
        Err(err) => {
            reasons.push(format!("Turn blocked [OP-WAIVER-CORRUPT]: {err}"));
            Vec::new()
        }
    };
    if !inp.no_enforce && !inp.last_assistant_message.trim().is_empty() {
        ensure_compiled_rules_bootstrapped(storage.as_ref());
        match try_load_effective_rule_engine(storage.data_dir()) {
            Ok(engine) => {
                for v in engine
                    .iter()
                    .flat_map(|e| e.evaluate_stop_message(&inp.last_assistant_message))
                {
                    if vestige_hook::rules::waivers::is_waived(
                        &waivers,
                        &[&v.rule_id, &v.source_memory_id],
                    ) {
                        continue;
                    }
                    let rule_full =
                        full_rule_text(storage.as_ref(), &v.source_memory_id, &v.summary);
                    reasons.push(format!(
                        "Turn blocked [MEM-RULE {} / {}]: {} (matched: `{}`). Remediation: {} Causal context: recall(handle=\"{}\"). Rewrite before stopping. Only the owner can lift it.",
                        v.rule_id,
                        v.source_memory_id,
                        rule_full,
                        v.matched_snippet,
                        v.remediation,
                        v.source_memory_id
                    ));
                }
            }
            Err(err) => {
                reasons.push(format!(
                    "Turn blocked [OP-RULES-CORRUPT]: failed to load compiled rules ({err})."
                ));
            }
        }
    }
    let agent = inp.agent.clone();
    let agent_key = if agent.is_empty() {
        "__main__".to_string()
    } else {
        agent.clone()
    };
    let (prev_blocks, stopped_debt_agents, edited_snap) = {
        let s = g.session(&inp.session);
        (
            s.ledger
                .agent_stop_blocks
                .get(&agent_key)
                .copied()
                .unwrap_or(0),
            s.ledger.subagent_stopped_with_debt.clone(),
            s.ledger.edited.clone(),
        )
    };
    let matches_agent = |u_agent: &str| {
        u_agent == agent || (agent.is_empty() && stopped_debt_agents.iter().any(|a| a == u_agent))
    };
    let mut unpaired_items: Vec<Unpaired> = g
        .session(&inp.session)
        .ledger
        .unpaired
        .iter()
        .filter(|u| matches_agent(&u.agent))
        // Only a failed test or build has a passing rerun that can clear it.
        .filter(|u| {
            is_test_execution_command(&u.command) || is_build_or_test_verification_cmd(&u.command)
        })
        .cloned()
        .collect();
    if prev_blocks >= 2 {
        for u in &mut unpaired_items {
            if !u.last_error.is_empty() {
                let wider = collect_rsb_cause_ids(
                    storage,
                    "",
                    &u.command,
                    &u.last_error,
                    &inp.cwd,
                    &edited_snap,
                    100,
                );
                for cid in wider {
                    if !u.cause_ids.contains(&cid) {
                        u.cause_ids.push(cid);
                    }
                }
            }
        }
    }
    let grounded_idk = matches!(inp.event.as_str(), "Stop" | "SubagentStop")
        && is_grounded_idk_report(&inp.last_assistant_message);
    if !grounded_idk {
        let mut seen_unpaired = HashSet::new();
        for u in &mut unpaired_items {
            let cmd_display = if u.command.is_empty() {
                u.sig.clone()
            } else {
                u.command.clone()
            };
            let waive_id = vestige_hook::rules::waivers::short_waiver_id("fail", &u.sig);
            if vestige_hook::rules::waivers::is_waived(&waivers, &[&waive_id, &u.sig, &cmd_display])
            {
                continue;
            }
            let mut block_msg = format!(
                "Turn blocked: {cmd_display} exited {} and has no passing rerun [waive:{waive_id}]. Fix it, then rerun exactly: `{cmd_display}`",
                u.exit_code
            );
            if !seen_unpaired.insert(block_msg.clone()) {
                continue;
            }
            let mut cause_lines: Vec<String> = Vec::new();
            let display_ids: Vec<String> = if prev_blocks >= 2 {
                let unseen: Vec<String> = u
                    .cause_ids
                    .iter()
                    .filter(|cid| !u.shown_cause_ids.contains(cid))
                    .cloned()
                    .collect();
                if unseen.is_empty() {
                    u.cause_ids.clone()
                } else {
                    unseen
                }
            } else {
                u.cause_ids.clone()
            };
            for cid in &display_ids {
                if let Some(detail) = format_rsb_cause_detail(storage.as_ref(), cid) {
                    if !u.shown_cause_ids.contains(cid) {
                        u.shown_cause_ids.push(cid.clone());
                    }
                    cause_lines.push(detail);
                }
            }
            if cause_lines.is_empty() {
                block_msg.push_str(" RSB trace found no prior causal memory for this failure; ask the owner for guidance.");
            } else {
                block_msg.push('\n');
                block_msg.push_str(&cause_lines.join("\n"));
            }
            reasons.push(block_msg);
        }
        if !unpaired_items.is_empty() {
            let s = g.session(&inp.session);
            for upd in unpaired_items {
                if let Some(slot) = s
                    .ledger
                    .unpaired
                    .iter_mut()
                    .find(|cur| cur.sig == upd.sig && cur.agent == upd.agent)
                {
                    slot.cause_ids = upd.cause_ids;
                    slot.shown_cause_ids = upd.shown_cause_ids;
                }
            }
        }
    }
    settle_from_store(g, &inp.session, &inp.cwd, storage);
    let (shas, gaps, commits_snap, gates_snap, commit_roots) = {
        let s = g.session(&inp.session);
        (
            s.ledger.unreceipted.clone(),
            s.ledger.receipt_gaps.clone(),
            s.ledger.commits.clone(),
            s.ledger.gates.clone(),
            s.ledger.commit_roots.clone(),
        )
    };
    for sha in shas {
        if vestige_hook::rules::waivers::is_waived(&waivers, &[&sha]) {
            continue;
        }
        let repo_root = match commit_roots.get(&sha) {
            Some(root) => root.clone(),
            None if inp.cwd.trim().is_empty() => ".".to_string(),
            None => find_git_root_for(&inp.cwd).unwrap_or_else(|| inp.cwd.clone()),
        };
        let facts_opt = commits_snap
            .iter()
            .find(|c| c.sha.eq_ignore_ascii_case(&sha))
            .cloned()
            .or_else(|| {
                (!inp.cwd.trim().is_empty())
                    .then(|| crate::commit_receipt::read(Path::new(&repo_root), &sha))
                    .flatten()
            });
        let commit_call_suffix = {
            let (files_vec, file_ranges, parents_str, branch_str, author_str) =
                if let Some(ref facts) = facts_opt {
                    let fvec: Vec<String> = facts.files.iter().map(|f| f.path.clone()).collect();
                    let franges: Vec<String> = facts
                        .file_lines()
                        .into_iter()
                        .map(|l| if l.contains(':') { l } else { format!("{l}:1") })
                        .collect();
                    let pstr = if facts.parents.is_empty() {
                        "none".to_string()
                    } else {
                        facts.parents.join(", ")
                    };
                    let bstr = facts.branch.clone().unwrap_or_else(|| "HEAD".to_string());
                    let astr = if facts.author.trim().is_empty() {
                        "author".to_string()
                    } else {
                        facts.author.clone()
                    };
                    (fvec, franges, pstr, bstr, astr)
                } else {
                    (
                        Vec::new(),
                        Vec::new(),
                        "none".to_string(),
                        "HEAD".to_string(),
                        "author".to_string(),
                    )
                };
            let file_refs: Vec<&str> = files_vec.iter().map(String::as_str).collect();
            let gates_str = if gates_snap.is_empty() {
                "none".to_string()
            } else {
                gates_snap.join(", ")
            };
            let ranges_str = if file_ranges.is_empty() {
                "no file diffs".to_string()
            } else {
                file_ranges.join(", ")
            };
            let content = format!(
                "Recorded commit {sha} (parent: {parents_str}; branch: {branch_str}; author: {author_str}) updating {ranges_str}; gates: {gates_str}."
            );
            let tags = vec![format!("commit:{sha}"), "code-change".to_string()];
            let link_id = find_real_link_id(storage.as_ref(), &file_refs, Some(&sha));
            let ready_json = build_ready_remember_call_json(
                &repo_root,
                &files_vec,
                &content,
                &tags,
                link_id.as_deref(),
            );
            format!(" Call: remember({ready_json})")
        };
        match gaps.iter().find(|(s, _)| s.eq_ignore_ascii_case(&sha)) {
            Some((_, missing)) => reasons.push(format!(
                "Turn blocked: the receipt for git commit {sha} leaves out {}.{commit_call_suffix}",
                missing.join(", ")
            )),
            None => reasons.push(format!(
                "Turn blocked: git commit {sha} has no receipt naming that SHA (RULE 6: SHA, parent, branch, author, files with git diff -U0 ranges, gate output).{commit_call_suffix}"
            )),
        }
    }
    let held = held_ids(g, &inp.session, &inp.agent);
    let (known_repo_files, touched_repo_roots): (Vec<String>, Vec<String>) = {
        let s = g.session(&inp.session);
        (
            s.ledger
                .edited
                .iter()
                .chain(s.ledger.fenced_files.iter())
                .cloned()
                .collect(),
            s.ledger.touched_repo_roots.clone(),
        )
    };
    reasons.extend(citation_reasons(
        storage,
        &g.p.retired,
        &held,
        &known_repo_files,
        &touched_repo_roots,
        inp,
        probes,
    ));
    if !inp.no_enforce
        && !inp.cwd.is_empty()
        && matches!(inp.event.as_str(), "Stop" | "SubagentStop")
    {
        let (reverted, disk_debts) = {
            let s = g.session(&inp.session);
            let rev = verify_effect_snapshots(&mut s.ledger, storage.as_ref(), &inp.cwd, true);
            (rev, s.ledger.rejected_disk_debts.clone())
        };
        reasons.extend(reverted);
        let mut remaining_disk_debts = Vec::new();
        let disk_base = find_git_root_for(&inp.cwd).unwrap_or_else(|| inp.cwd.clone());
        for (abs_key, rel) in disk_debts {
            let disk_waive_id = vestige_hook::rules::waivers::short_waiver_id("disk", &rel);
            if vestige_hook::rules::waivers::is_waived(&waivers, &[&disk_waive_id, &rel]) {
                continue;
            }
            let full = Path::new(&disk_base).join(&rel);
            let full_key = canonical_abs_key(&full);
            if full_key != abs_key {
                remaining_disk_debts.push((abs_key, rel));
                continue;
            }
            let disk_read = read_for_check(&full).unwrap_or_else(|why| {
                reasons.push(format!(
                    "Turn blocked [OP-REJECTED-ALT-DEBT]: `{rel}` cannot be checked for a rejected value ({why}) [waive:{disk_waive_id}]. Restore it or make it checkable before stopping."
                ));
                remaining_disk_debts.push((abs_key.clone(), rel.clone()));
                None
            });
            if let Some(disk_bytes) = disk_read {
                let disk_s = String::from_utf8_lossy(&disk_bytes);
                if let Some(deny) = check_counterfactual_rejected_alternatives(
                    storage.as_ref(),
                    &rel,
                    &rel,
                    None,
                    Some(&disk_s),
                    &inp.cwd,
                ) {
                    reasons.push(format!(
                        "Turn blocked [OP-REJECTED-ALT-DEBT]: `{rel}` on disk contains a rejected value forbidden by an active lesson [waive:{disk_waive_id}]. Remove the rejected value or supersede the lesson before stopping. {deny}"
                    ));
                    remaining_disk_debts.push((abs_key, rel));
                }
            }
        }
        g.session(&inp.session).ledger.rejected_disk_debts = remaining_disk_debts;
    }
    let (edited, saved, gates, last_prompt, edited_roots) = {
        let s = g.session(&inp.session);
        (
            s.ledger.edited.clone(),
            s.ledger.saved.clone(),
            s.ledger.gates.clone(),
            s.ledger.last_prompt.clone(),
            s.ledger.edited_roots.clone(),
        )
    };
    if !inp.no_enforce && matches!(inp.event.as_str(), "Stop" | "SubagentStop") {
        let cwd_root = if inp.cwd.trim().is_empty() {
            ".".to_string()
        } else {
            find_git_root_for(&inp.cwd).unwrap_or_else(|| inp.cwd.clone())
        };
        let ledger_snap = g.session(&inp.session).ledger.clone();
        let unsaved: Vec<&str> = edited
            .iter()
            .map(String::as_str)
            .filter(|path| !saved.iter().any(|sv| path_matches_covered(path, sv)))
            .filter(|path| {
                let wid = vestige_hook::rules::waivers::short_waiver_id("edit", path);
                !vestige_hook::rules::waivers::is_waived(&waivers, &[&wid, path])
            })
            .filter(|path| {
                let root = edited_roots
                    .get(*path)
                    .and_then(|rs| rs.first())
                    .map_or(cwd_root.as_str(), String::as_str);
                // Only exempt reverted/deleted files that were actually observed on disk
                // (never drop simulated/synthetic PostToolUse edits lacking a snapshot).
                let tracked_on_disk = ledger_snap
                    .effect_snapshots
                    .values()
                    .any(|s| s.rel_path == *path);
                if tracked_on_disk {
                    if came_from_git(&ledger_snap, root, path) {
                        return false;
                    }
                    let on_disk = Path::new(root).join(path).exists();
                    if !on_disk && Path::new(root).join(".git").exists() {
                        let has_head = std::process::Command::new("git")
                            .args(["-C", root, "rev-parse", "--verify", "HEAD"])
                            .stdin(std::process::Stdio::null())
                            .stdout(std::process::Stdio::null())
                            .stderr(std::process::Stdio::null())
                            .status()
                            .is_ok_and(|st| st.success()); // SILENT-OK: missing git HEAD skips created-then-deleted exemption
                        if has_head {
                            let in_head = std::process::Command::new("git")
                                .args(["-C", root, "cat-file", "-e", &format!("HEAD:{path}")])
                                .stdin(std::process::Stdio::null())
                                .stdout(std::process::Stdio::null())
                                .stderr(std::process::Stdio::null())
                                .status()
                                .is_ok_and(|st| st.success()); // SILENT-OK: absent HEAD file proves untracked create-then-delete
                            if !in_head {
                                return false;
                            }
                        }
                    }
                }
                true
            })
            .collect();
        let joined_wid = if unsaved.is_empty() {
            String::new()
        } else {
            vestige_hook::rules::waivers::short_waiver_id("edit", &unsaved.join(","))
        };
        if !unsaved.is_empty() && !vestige_hook::rules::waivers::is_waived(&waivers, &[&joined_wid])
        {
            let wid = joined_wid;
            // One call per repo: `remember` checks the files against its `repo_path`.
            let mut by_root: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
            for path in &unsaved {
                match edited_roots.get(*path) {
                    Some(roots) if !roots.is_empty() => {
                        for root in roots {
                            by_root.entry(root).or_default().push(path);
                        }
                    }
                    _ => by_root.entry(&cwd_root).or_default().push(path),
                }
            }
            let calls: Vec<String> = by_root
                .into_iter()
                .map(|(repo_root, files)| {
                    let files_vec: Vec<String> = files.iter().map(|s| (*s).to_string()).collect();
                    let anchors: Vec<String> = files_vec
                        .iter()
                        .map(|f| {
                            if f.contains(':') {
                                f.clone()
                            } else {
                                format!("{f}:1")
                            }
                        })
                        .collect();
                    let content = format!(
                        "Updated {} to record what changed and why.",
                        anchors.join(", ")
                    );
                    let tags = vec!["code-change".to_string()];
                    let link_id = find_real_link_id(storage.as_ref(), &files, None);
                    let ready_json = build_ready_remember_call_json(
                        repo_root,
                        &files_vec,
                        &content,
                        &tags,
                        link_id.as_deref(),
                    );
                    format!("remember({ready_json})")
                })
                .collect();
            reasons.push(format!(
                "Turn blocked [UNSAVED-EDITS]: edited {} without a matching remember(...) receipt [waive:{wid}]. Call: {}",
                unsaved.join(", "),
                calls.join(" and ")
            ));
        }
        if !grounded_idk {
            let (researched_items, research_saved) = {
                let s = g.session(&inp.session);
                (s.ledger.researched.clone(), s.ledger.research_saved)
            };
            if !researched_items.is_empty() && !research_saved {
                let joined = researched_items.join(", ");
                let wid = vestige_hook::rules::waivers::short_waiver_id("research", &joined);
                if !vestige_hook::rules::waivers::is_waived(&waivers, &[&wid, "research"]) {
                    let ready_json = serde_json::to_string(&json!({
                        "action": "save",
                        "node_type": "fact",
                        "tags": ["research"],
                        "content": format!("Recorded research findings from {joined} so future agents start with the answer."),
                        "evidence": "Summarize the verified source or finding",
                        "implication": "State how this changes future work"
                    }))
                    .unwrap_or_else(|_| "{}".to_string());
                    reasons.push(format!(
                        "Turn blocked [UNSAVED-RESEARCH]: researched {joined} without saving what you learned via remember(...) [waive:{wid}]. Call: remember({ready_json})"
                    ));
                }
            }
        }
    }
    if matches!(inp.event.as_str(), "Stop" | "SubagentStop") {
        let retired_ids = match storage.superseded_node_ids() {
            Ok(ids) => ids,
            Err(err) => {
                reasons.push(format!(
                    "Turn blocked [OP-STORAGE-ERR]: failed to load superseded_node_ids ({err}); refusing to clear quarantined subagent check fail-open."
                ));
                HashSet::new()
            }
        };
        let s = g.session(&inp.session);
        if !s.ledger.quarantined_subagent_ids.is_empty() {
            s.ledger.quarantined_subagent_ids.retain(|qid| {
                if !is_memory_id(qid) {
                    return true;
                }
                let retired_or_suppressed = retired_ids.contains(qid)
                    || crate::strata_memory::read_store(storage.as_ref(), |st| {
                        st.node_record(qid)
                            .is_some_and(|rec| !rec.is_live() || rec.superseded_by.is_some())
                    })
                    .unwrap_or(false)
                    || storage
                        .get_node(qid)
                        .ok()
                        .flatten()
                        .is_some_and(|n| n.suppression_count > 0 || !n.is_currently_valid());
                if retired_or_suppressed {
                    return false;
                }
                !storage
                    .get_connections_for_memory(qid)
                    .unwrap_or_default()
                    .iter()
                    .any(|e| {
                        (e.source_id == *qid && e.link_type == "closed_by")
                            || (e.target_id == *qid
                                && matches!(e.link_type.as_str(), "closes" | "supersedes"))
                    })
            });
            if s.ledger.quarantined_subagent_ids.is_empty() {
                s.ledger.quarantined_subagent_error = None;
            }
        }
        if let Some(quarantine_err) = s.ledger.quarantined_subagent_error.clone() {
            reasons.push(quarantine_err);
        }
    }
    let mut gates = gates;
    if matches!(inp.event.as_str(), "Stop" | "SubagentStop") {
        let cur_agent = inp.agent.trim();
        let (stale_green, contract_drifts, turn_started_ms) = {
            let s = g.session(&inp.session);
            if !cur_agent.is_empty() {
                s.ledger
                    .active_file_leases
                    .retain(|_, (owner, _)| owner != cur_agent);
            }
            let stale = if !s.ledger.last_green_code_hash.is_empty()
                && !inp.cwd.trim().is_empty()
                && let Some(root) = find_git_root_for(&inp.cwd)
                && let Some(digests) =
                    super::super::receipt_hash::compute_workspace_digests(Path::new(&root))
            {
                digests.semantic_code_hash != s.ledger.last_green_code_hash
                    || digests.test_tree_hash != s.ledger.last_green_test_hash
            } else {
                false
            };
            if stale {
                s.ledger.gates.clear();
                s.ledger.last_executed_tests = 0;
                s.ledger.last_green_code_hash.clear();
                s.ledger.last_green_test_hash.clear();
            }
            (
                stale,
                s.ledger.contract_drift_files.clone(),
                s.ledger.turn_started_ms,
            )
        };
        if stale_green {
            gates.clear();
        }
        if !inp.no_enforce && !contract_drifts.is_empty() {
            let joined = contract_drifts.join(", ");
            let wid = vestige_hook::rules::waivers::short_waiver_id("contract", &joined);
            if !vestige_hook::rules::waivers::is_waived(&waivers, &[&wid, "contract-drift"]) {
                reasons.push(format!(
                    "Turn blocked [OP-CONTRACT-DRIFT]: modified public/schema contract surface ({joined}) without a passing test run or superseding remember(...) receipt [waive:{wid}]. Run the relevant tests or record the contract change with `supersedes`."
                ));
            }
        }
        if !inp.no_enforce
            && !edited.is_empty()
            && let Ok(inv) =
                crate::cognitive_kernel::build_focusing_inventory(storage.as_ref(), None, 5)
            && let Some(queue) = inv
                .pointer("/expSummary/deepeningQueue")
                .and_then(Value::as_array)
        {
            let edited_set: HashSet<String> = edited.iter().cloned().collect();
            let mut risk_handles: Vec<String> = Vec::new();
            for item in queue {
                if !item
                    .get("prematureClosureRisk")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    continue;
                }
                let Some(handle) = item.get("handle").and_then(Value::as_str) else {
                    continue;
                };
                if let Ok(Some(node)) = storage.get_node(handle) {
                    let is_pre_turn_risk = (turn_started_ms == 0
                        || node.created_at.timestamp_millis() < turn_started_ms)
                        && node.tags.iter().any(|t| {
                            t.starts_with("fail-")
                                || matches!(
                                    t.as_str(),
                                    "failure"
                                        | "error"
                                        | "bug"
                                        | "incident"
                                        | "postmortem"
                                        | "tangle"
                                        | "regression"
                                        | "focus-risk"
                                )
                        });
                    let touches_edited = node.tags.iter().any(|t| {
                        t.strip_prefix("file:")
                            .is_some_and(|p| edited_set.contains(p))
                    });
                    if is_pre_turn_risk && touches_edited && !held.iter().any(|h| h == handle) {
                        risk_handles.push(handle.to_string());
                    }
                }
            }
            if !risk_handles.is_empty() {
                let joined = risk_handles.join(", ");
                let wid = vestige_hook::rules::waivers::short_waiver_id("focus", &joined);
                if !vestige_hook::rules::waivers::is_waived(&waivers, &[&wid, "focus-closure"]) {
                    reasons.push(format!(
                        "Turn blocked [OP-FOCUS-CLOSURE]: edited files have unresolved premature-closure focusing risks ({joined}) [waive:{wid}]. Call `recall` on each handle or resolve the underlying tangle before stopping."
                    ));
                }
            }
        }
    }
    reasons.extend(crate::cognitive_kernel::audit_stop_output(
        storage.as_ref(),
        &inp.last_assistant_message,
        &held,
        &edited,
        &gates,
        &last_prompt,
    ));
    reasons
}

#[cfg(test)]
mod tests {
    use super::*;
    use vestige_hook::rules::{CompiledPredicate, CompiledRule, CompiledRuleSet, RuleSurface};

    /// More rules than the compiler's depth limit (4096) can combine, so the set cannot compile.
    fn uncompilable_rules() -> CompiledRuleSet {
        let rules = (0..4100)
            .map(|n| CompiledRule {
                rule_id: format!("r{n}"),
                source_memory_id: format!("mem-{n}"),
                surface: RuleSurface::ToolShell,
                summary: String::new(),
                predicate: CompiledPredicate::ForbidPathPrefix {
                    path_fragment: format!("dir{n}/"),
                },
                scope: "user".to_string(),
                explicit_owner: true,
                created_at_ms: 0,
            })
            .collect();
        CompiledRuleSet {
            rules,
            ..CompiledRuleSet::default()
        }
    }

    fn stop_reasons_with_uncompilable_rules() -> Result<Vec<String>, String> {
        let td = tempfile::tempdir().map_err(|e| e.to_string())?;
        let store_dir = td.path().join("store");
        let storage = crate::strata_memory::open(&store_dir).map_err(|e| e.to_string())?;
        vestige_hook::rules::save_snapshot_atomic(storage.data_dir(), &mut uncompilable_rules())?;
        let mut global = Global {
            dir: store_dir.join("reflex"),
            p: Persisted::default(),
            sessions: HashMap::new(),
            in_flight: Vec::new(),
            dirty: false,
            last_persist: 0,
            last_heartbeat: 0,
            bg_running: false,
        };
        let input = Input {
            event: "Stop".to_string(),
            session: "uncompilable-rules".to_string(),
            last_assistant_message: "All done.".to_string(),
            ..Input::default()
        };
        Ok(debts(
            &mut global,
            &input,
            &storage,
            &ExternalProbes::default(),
        ))
    }

    #[test]
    fn rules_that_cannot_compile_block_the_stop() -> Result<(), Box<dyn std::error::Error>> {
        // The compiler recurses once per rule, deeper than a test thread's stack holds.
        let reasons = std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(stop_reasons_with_uncompilable_rules)?
            .join()
            .map_err(|_| "the stop check panicked")??;
        assert!(
            reasons
                .iter()
                .any(|r| r.contains("[OP-RULES-CORRUPT]") && r.contains("compile error")),
            "{reasons:?}"
        );
        Ok(())
    }
}
