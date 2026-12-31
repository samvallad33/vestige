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
    if d.permission_decision.is_none()
        && let Some(warn_line) = pairing::pre_tool_warning(g, inp)
    {
        d.rewrite_notes.push(warn_line);
    }
    attach_kernel_auto_walk(g, inp, storage, d);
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
            "Operator already stopped this exact command{when} (receipt {d16}, memory {node}). Call exhume(handle=\"op-receipt-{d16}\") and take the safe path it named, or ask the owner for a one-time permit."
        ));
        return true;
    }
    false
}

#[allow(dead_code)]
pub(super) fn is_blind_file_read_tool(tool: &str) -> bool {
    !is_vestige_tool_name(tool)
        && matches!(
            tool_leaf(tool).to_ascii_lowercase().as_str(),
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

pub(super) fn strict_workflow_enabled(inp: &Input) -> bool {
    inp.strict_workflow_override.unwrap_or_else(|| {
        std::env::var("VESTIGE_STRICT_WORKFLOW").as_deref() != Ok("0")
            && std::env::var("VESTIGE_STRICT").as_deref() != Ok("0")
    })
}

static WALK_CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<String, Option<String>>>> =
    std::sync::OnceLock::new();

fn collect_auto_walk_targets(inp: &Input) -> Vec<String> {
    let mut raw_paths = extract_all_candidate_paths(&inp.file, &inp.tool_input);
    if pairing::is_shell(&inp.tool) {
        let (shell_targets, _) =
            extract_shell_write_candidates_fast(&inp.command, &inp.cwd, &[], None, None);
        for st in shell_targets {
            if !raw_paths.iter().any(|p| p == &st) {
                raw_paths.push(st);
            }
        }
    }
    let mut normed = Vec::new();
    for raw_path in raw_paths {
        let eff_cwd = target_repo_cwd(&raw_path, &inp.cwd);
        let norm = normalize_repo_path(&raw_path, &eff_cwd);
        if !norm.is_empty() && !normed.iter().any(|p| p == &norm) {
            normed.push(norm);
        }
    }
    normed
}

fn direct_file_receipt_summary(
    storage: &Storage,
    handle: &str,
    norm: &str,
    repo_scope: &RepoScope,
) -> Option<String> {
    let retired = match storage.superseded_node_ids() {
        Ok(set) => set,
        Err(err) => {
            tracing::warn!(error = %err, handle = %handle, "auto-walk direct lookup failed loading superseded ids");
            return None;
        }
    };
    let mut top = Vec::new();
    for id in storage.resolve_handle(handle).ids {
        if retired.contains(&id) {
            continue;
        }
        let Ok(Some(node)) = storage.get_node(&id) else {
            continue;
        };
        if node.suppression_count > 0 || !node.is_currently_valid() || !repo_scope.matches(&node.tags) {
            continue;
        }
        if !matches!(
            node.node_type.as_str(),
            "decision" | "pattern" | "event" | "rule"
        ) {
            continue;
        }
        let clipped = compact_trim(&node.content, 140);
        if !clipped.is_empty() {
            top.push(format!("{}: {clipped}", node.id));
        }
        if top.len() >= 3 {
            break;
        }
    }
    (!top.is_empty()).then(|| format!("Vestige Auto-Walk [file:{norm}]: {}", top.join(" | ")))
}

fn attach_kernel_auto_walk(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    d: &mut HostDecision,
) {
    if inp.no_enforce
        || d.permission_decision.is_some()
        || d.halt_loop
        || is_vestige_tool_name(&inp.tool)
        || is_non_code_ui_tool(&inp.tool)
    {
        return;
    }
    let targets = collect_auto_walk_targets(inp);
    if targets.is_empty() {
        return;
    }
    let head_seq_opt = crate::strata_memory::head_seq(storage.as_ref());
    let canon_dir = dunce::canonicalize(storage.data_dir())
        .unwrap_or_else(|_| storage.data_dir().to_path_buf());
    let scope = "user";
    let repo_scope = RepoScope::new(&inp.cwd);
    let repo_key = repo_scope
        .canonical_repo()
        .unwrap_or_else(|| repo_scope.root_key());
    let cache = WALK_CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    for norm in targets {
        let cache_key = head_seq_opt.map(|seq| {
            format!("{}:{scope}:{repo_key}:{seq}:{norm}", canon_dir.display())
        });
        let cached = match cache_key.as_ref() {
            Some(key) => match cache.lock() {
                Ok(guard) => guard.get(key).cloned(),
                Err(poison) => poison.into_inner().get(key).cloned(),
            },
            None => None,
        };
        let summary = if let Some(hit) = cached {
            hit
        } else {
            let handle = format!("file:{norm}");
            let args = json!({
                "from_handle": handle,
                "scan_limit": 25,
                "detail_level": "brief",
            });
            let walk_res = crate::tools::retrotrace::recorded_backward_walk(storage, Some(args));
            let (computed, should_cache) = match walk_res {
                Ok(val) => {
                    let from_walk = val
                        .get("causes")
                        .and_then(Value::as_array)
                        .filter(|causes| !causes.is_empty())
                        .and_then(|causes| {
                            let top: Vec<String> = causes
                                .iter()
                                .take(3)
                                .filter_map(|c| {
                                    let id = c.get("id").and_then(Value::as_str).unwrap_or("?");
                                    let text = c
                                        .get("summary")
                                        .or_else(|| c.get("content"))
                                        .and_then(Value::as_str)
                                        .unwrap_or("");
                                    let clipped = compact_trim(text, 140);
                                    (!clipped.is_empty()).then(|| format!("{id}: {clipped}"))
                                })
                                .collect();
                            (!top.is_empty()).then(|| {
                                format!("Vestige Auto-Walk [file:{norm}]: {}", top.join(" | "))
                            })
                        });
                    let resolved = from_walk.or_else(|| {
                        direct_file_receipt_summary(storage.as_ref(), &handle, &norm, &repo_scope)
                    });
                    (resolved, true)
                }
                Err(err) => {
                    tracing::warn!(error = %err, handle = %handle, "kernel auto-walk failed");
                    (None, false)
                }
            };
            if should_cache
                && let Some(key) = cache_key
                && let Ok(mut guard) = cache.lock()
            {
                if guard.len() > 256 {
                    guard.clear();
                }
                guard.insert(key, computed.clone());
            }
            computed
        };
        if let Some(line) = summary {
            let s = g.session(&inp.session);
            push_unique(&mut s.ledger.walked_targets, &norm);
            d.rewrite_notes.push(line);
        }
    }
    attach_cross_repo_contract_walk(inp, storage.as_ref(), &repo_scope, d);
}

fn attach_cross_repo_contract_walk(
    inp: &Input,
    storage: &Storage,
    repo_scope: &RepoScope,
    d: &mut HostDecision,
) {
    let payload = extract_payload_text(
        &inp.tool_input,
        &["content", "new_string", "new_text", "new_str", "command", "CommandLine"],
        "ReplacementContent",
        &NEW_TEXT_KEYS,
    );
    let mut scan = inp.command.clone();
    if let Some(body) = payload {
        if !scan.is_empty() {
            scan.push('\n');
        }
        scan.push_str(&body);
    }
    let contracts = extract_contract_tags(&scan);
    if contracts.is_empty() {
        return;
    }
    let retired = storage.superseded_node_ids().unwrap_or_default(); // SILENT-OK: cross-repo contract hint is optional context
    let cur_org = repo_scope.canonical_org();
    for contract in contracts.into_iter().take(3) {
        let mut hits = Vec::new();
        for id in storage.resolve_handle(&contract).ids {
            if retired.contains(&id) {
                continue;
            }
            let Ok(Some(node)) = storage.get_node(&id) else {
                continue;
            };
            if node.suppression_count > 0 || !node.is_currently_valid() {
                continue;
            }
            // Only surface cross-repo contracts from *other* repos (same-org when known).
            if repo_scope.matches(&node.tags) {
                continue;
            }
            if let Some(org) = cur_org {
                let node_org = node
                    .tags
                    .iter()
                    .find_map(|t| t.strip_prefix("org:"))
                    .map(|s| s.trim().to_ascii_lowercase());
                if node_org.as_deref().is_some_and(|no| no != org) {
                    continue;
                }
            }
            let origin_repo = node
                .tags
                .iter()
                .find_map(|t| t.strip_prefix("repo:"))
                .unwrap_or("other-repo");
            let clipped = compact_trim(&node.content, 140);
            if !clipped.is_empty() {
                hits.push(format!("{id} [{origin_repo}]: {clipped}"));
            }
            if hits.len() >= 2 {
                break;
            }
        }
        if !hits.is_empty() {
            d.rewrite_notes.push(format!(
                "Vestige Cross-Repo Contract [{contract}]: {}",
                hits.join(" | ")
            ));
        }
    }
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
            "Vestige Causal-First Gate [OP-CAUSAL-FIRST]: this prompt reported a bug, regression, or failure. Call `retrotrace(action=\"walk\", from_handle=\"{suggested}\")` first before reading, searching, editing files, or running shell commands. `retrotrace` and `exhume` remain open, and all tools unlock immediately once `retrotrace` succeeds."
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
    if super::super::escalation::is_read_only_file_tool(&inp.tool) {
        let prev_in_flight = g.session(&inp.session).ledger.in_flight_reads.len();
        let deny = super::super::escalation::check_and_reserve_read_escalation(
            &mut g.session(&inp.session).ledger,
            inp,
        );
        if g.session(&inp.session).ledger.in_flight_reads.len() != prev_in_flight {
            g.dirty = true;
        }
        if let Some(reason) = deny {
            d.deny_pre_tool(reason);
            return true;
        }
    }
    false
}

fn extract_cmd_rule_handles(command: &str) -> Vec<String> {
    let mut handles: Vec<String> = Vec::new();
    let mut push_h = |h: String| {
        if !h.is_empty() && !handles.iter().any(|x| x == &h) {
            handles.push(h);
        }
    };
    // Split chained segments (`&&`, `||`, `;`, `|`, newlines) and strip quotes/wrappers (`env`, `FOO=1`, `bash -c`).
    let normalized = command
        .replace("&&", "\n")
        .replace("||", "\n")
        .replace([';', '|'], "\n");
    for seg in normalized.lines() {
        let raw_tokens: Vec<String> = seg
            .split_whitespace()
            .map(|t| t.trim_matches(['\"', '\'', '`', '(', ')']).to_string())
            .filter(|t| !t.is_empty())
            .collect();
        if raw_tokens.is_empty() {
            continue;
        }
        let mut idx = 0usize;
        while let Some(tok) = raw_tokens.get(idx).map(String::as_str) {
            let low = tok.to_ascii_lowercase();
            let bare = low.rsplit(['/', '\\']).next().unwrap_or(low.as_str());
            if bare.contains('=') && !bare.starts_with('-') {
                idx += 1;
                continue;
            }
            if matches!(bare, "env" | "command" | "exec" | "nohup" | "sudo" | "time") {
                idx += 1;
                while raw_tokens.get(idx).is_some_and(|t| t.starts_with('-')) {
                    idx += 1;
                }
                continue;
            }
            if matches!(bare, "sh" | "bash" | "zsh" | "dash" | "ksh")
                && raw_tokens
                    .get(idx + 1)
                    .is_some_and(|f| f == "-c" || f == "-lc")
            {
                let rest = raw_tokens.get(idx + 2..).unwrap_or(&[]).join(" ");
                for sub in extract_cmd_rule_handles(&rest) {
                    push_h(sub);
                }
                break;
            }
            if !bare.is_empty() {
                push_h(format!("cmd:{bare}"));
                if let Some(sub) = raw_tokens.get(idx + 1)
                    && !sub.starts_with('-')
                {
                    let sub_low = sub.to_ascii_lowercase();
                    push_h(format!("cmd:{bare} {sub_low}"));
                }
            }
            break;
        }
        for pair in raw_tokens.windows(2) {
            if let [flag, val] = pair
                && matches!(flag.as_str(), "--profile" | "--target")
            {
                push_h(val.to_ascii_lowercase());
            }
        }
        if raw_tokens.iter().any(|t| t == "--release") {
            push_h("--release".to_string());
        }
    }
    handles
}

pub(super) fn cmd_rule_deny_reason(inp: &Input, storage: &Storage) -> Option<String> {
    if inp.no_enforce || !pairing::is_shell(&inp.tool) || inp.command.trim().is_empty() {
        return None;
    }
    let scope = crate::tools::reflex::RepoScope::new(&inp.cwd);
    let cmd_handles = extract_cmd_rule_handles(&inp.command);
    let retired = match storage.superseded_node_ids() {
        Ok(set) => set,
        Err(err) => {
            tracing::warn!(error = %err, "cmd rule gate failed loading superseded ids");
            HashSet::new()
        }
    };
    for h in cmd_handles {
        for id in storage.resolve_handle(&h).ids {
            if retired.contains(&id) {
                continue;
            }
            if let Ok(Some(node)) = storage.get_node(&id)
                && node.suppression_count == 0
                && node.is_currently_valid()
                && scope.matches(&node.tags)
            {
                let is_unapproved_proposal = node
                    .tags
                    .iter()
                    .any(|t| t.eq_ignore_ascii_case("rule-proposal"));
                let is_authority = !is_unapproved_proposal
                    && (node.node_type == "rule"
                        || node
                            .tags
                            .iter()
                            .any(|t| matches!(t.as_str(), "owner-directive" | "pinned")));
                if is_authority {
                    let code = "OP-CMD-RULE";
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

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_input(tool: &str, file: &str, command: &str, cwd: &str, tool_input: Value) -> Input {
        Input {
            event: "PreToolUse".into(),
            session: "s-fence-autowalk".into(),
            host: "claude-code".into(),
            tool: tool.into(),
            file: file.into(),
            command: command.into(),
            cwd: cwd.into(),
            tool_input,
            ..Input::default()
        }
    }

    #[test]
    fn auto_walk_respects_no_enforce_walks_all_and_skips_empty()
    -> Result<(), Box<dyn std::error::Error>> {
        let td = tempfile::tempdir()?;
        let store_dir = td.path().join("store");
        let repo_dir = td.path().join("repo");
        std::fs::create_dir_all(repo_dir.join(".git"))?;
        std::fs::create_dir_all(repo_dir.join("src"))?;
        let storage = crate::strata_memory::open(&store_dir)?;
        let _d1 = storage.ingest(vestige_core::IngestInput {
            node_type: "decision".into(),
            content: "Keep alpha invariant intact.".into(),
            tags: vec!["file:src/alpha.rs".into()],
            ..vestige_core::IngestInput::default()
        })?;
        let _d2 = storage.ingest(vestige_core::IngestInput {
            node_type: "decision".into(),
            content: "Keep beta invariant intact.".into(),
            tags: vec!["file:src/beta.rs".into()],
            ..vestige_core::IngestInput::default()
        })?;
        let mut g = Global {
            dir: store_dir.join("reflex"),
            p: Persisted::default(),
            sessions: HashMap::new(),
            in_flight: Vec::new(),
            dirty: false,
            last_persist: 0,
            last_heartbeat: 0,
            bg_running: false,
        };
        let cwd = repo_dir.to_string_lossy().to_string();

        // 1. no_enforce must not mutate ledger or inject notes.
        let mut no_enf_inp = mk_input("Read", "src/alpha.rs", "", &cwd, json!({}));
        no_enf_inp.no_enforce = true;
        let mut d = HostDecision::default();
        attach_kernel_auto_walk(&mut g, &no_enf_inp, &storage, &mut d);
        assert_eq!(d.rewrite_notes, Vec::<String>::new());
        assert!(
            g.sessions
                .get("s-fence-autowalk")
                .is_none_or(|s| s.ledger.walked_targets.is_empty())
        );

        // 2. Empty walk must not mark walked_targets.
        let empty_inp = mk_input("Read", "src/no_history.rs", "", &cwd, json!({}));
        let mut d_empty = HostDecision::default();
        attach_kernel_auto_walk(&mut g, &empty_inp, &storage, &mut d_empty);
        assert_eq!(d_empty.rewrite_notes, Vec::<String>::new());
        assert!(
            g.sessions
                .get("s-fence-autowalk")
                .is_none_or(|s| s.ledger.walked_targets.is_empty())
        );

        // 3. Multi-file input walks every target (not just the first).
        let multi_inp = mk_input(
            "Edit",
            "",
            "",
            &cwd,
            json!({ "files": ["src/alpha.rs", "src/beta.rs"] }),
        );
        let mut d_multi = HostDecision::default();
        attach_kernel_auto_walk(&mut g, &multi_inp, &storage, &mut d_multi);
        let walked = &g.session("s-fence-autowalk").ledger.walked_targets;
        assert!(walked.iter().any(|p| p == "src/alpha.rs"));
        assert!(walked.iter().any(|p| p == "src/beta.rs"));
        assert_eq!(d_multi.rewrite_notes.len(), 2);

        // 4. Shell write target is walked too.
        let sh_inp = mk_input("Bash", "", "echo x > src/alpha.rs", &cwd, json!({}));
        let mut d_sh = HostDecision::default();
        attach_kernel_auto_walk(&mut g, &sh_inp, &storage, &mut d_sh);
        assert_ne!(d_sh.rewrite_notes, Vec::<String>::new());
        Ok(())
    }
}
