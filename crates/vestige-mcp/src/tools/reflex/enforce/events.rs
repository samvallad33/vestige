use super::*;

pub(super) fn permit_decision(g: &mut Global, inp: &Input, d: &mut HostDecision) {
    let command = normalize_command(&inp.command);
    if command.is_empty() {
        return;
    }
    let cmd_hash = super::super::command_hash(&inp.command);
    let now = Utc::now().timestamp();
    let pos_opt = find_valid_permit_pos(&g.p.permits, &inp.session, &command, &cmd_hash, now)
        .or_else(|| {
            (!inp.call.is_empty()).then(|| {
                g.p.permits.iter().position(|p| {
                    p.consumed
                        && p.consumed_call == inp.call
                        && p.session == inp.session
                        && p.expires > now
                        && (p.command == command
                            || (!p.command_hash.is_empty() && p.command_hash == cmd_hash))
                })
            })?
        });
    let Some(pos) = pos_opt else {
        return;
    };
    let Some(permit) = g.p.permits.get_mut(pos) else {
        return;
    };
    let id = permit.id.clone();
    permit.consumed = true;
    permit.consumed_call.clear();
    g.dirty = true;
    d.permit_behavior = Some("allow".into());
    d.permit_message = Some(format!(
        "Vestige ledger: one-use permit {id} covered this exact command once."
    ));
}

pub(super) fn permission_denied_decision(g: &mut Global, inp: &Input, d: &mut HostDecision) {
    let command = normalize_command(&inp.command);
    let cmd_hash = super::super::command_hash(&inp.command);
    if !command.is_empty()
        && find_valid_permit_pos(
            &g.p.permits,
            &inp.session,
            &command,
            &cmd_hash,
            Utc::now().timestamp(),
        )
        .is_some()
    {
        d.retry = Some(true);
    }
}

pub(super) fn model_decision(g: &mut Global, inp: &Input, d: &mut HostDecision) {
    if inp.no_enforce {
        return;
    }
    if let Some(s) = g.sessions.get(&inp.session)
        && (s.ledger.amnesia_guard
            || s.ledger.quarantined_subagent_error.is_some()
            || !s.ledger.unpaired.is_empty()
            || !s.ledger.edited.is_empty())
    {
        d.block_reason = Some(
            "OP-MODEL-SWITCH-DIRTY: resolve pending amnesia, quarantine, edit, or failed-test debts before switching models."
                .into(),
        );
        d.exit_code = Some(2);
    }
}

pub(super) fn worktree_decision(probes: &ExternalProbes, d: &mut HostDecision) {
    if let Some(reason) = probes.dirty_worktree_reason.as_ref() {
        d.block_reason = Some(reason.clone());
        d.exit_code = Some(2);
    }
}

pub(super) fn batch_decision(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    d: &mut HostDecision,
) {
    if let Some(reason) = g.session(&inp.session).ledger.pending_steer_halt.take() {
        d.block_reason = Some(reason.clone());
        d.halt_loop = true;
        d.stop_reason = Some(reason);
        return;
    }
    let (tool_calls_this_turn, last_fail_key, consecutive_same_fail) = {
        let s = g.session(&inp.session);
        (
            s.ledger.tool_calls_this_turn,
            s.ledger.last_fail_key.clone(),
            s.ledger.consecutive_same_fail,
        )
    };
    let verdict = super::super::lease::check_post_batch(&super::super::lease::PostBatchCheck {
        data_dir: storage.data_dir(),
        session: &inp.session,
        tool_calls_this_turn,
        consecutive_same_fail,
        last_fail_key: &last_fail_key,
    });
    if let Some(reason) = verdict.deny_reason {
        d.block_reason = Some(reason.clone());
        if verdict.halt_loop {
            d.halt_loop = true;
            d.stop_reason = Some(reason);
        }
        return;
    }
    if let Some(path) = colliding_path(&inp.tool_calls) {
        d.block_reason = Some(format!("Vestige ledger: parallel edits collide on {path}."));
    }
}

pub(super) fn extract_patch_paths_from_text(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut push = |raw: &str| {
        let mut p = raw.trim().trim_matches(|c| c == '"' || c == '\'');
        if let Some(rest) = p.strip_prefix("a/").or_else(|| p.strip_prefix("b/")) {
            p = rest;
        }
        p = p.trim();
        if !p.is_empty() && p != "/dev/null" && !p.starts_with('-') {
            push_unique(&mut out, p);
        }
    };
    for line in text.lines().map(str::trim) {
        for prefix in [
            "*** Update File:",
            "*** Add File:",
            "*** Delete File:",
            "*** Move to:",
        ] {
            if let Some(rest) = line.strip_prefix(prefix) {
                push(rest);
            }
        }
        if let Some(rest) = line.strip_prefix("diff --git ") {
            for tok in rest.split_whitespace().take(2) {
                push(tok);
            }
        } else if let Some(rest) = line.strip_prefix("+++ ") {
            push(rest.split('\t').next().unwrap_or(rest));
        }
    }
    out
}

pub(super) fn extract_all_candidate_paths(primary: &str, tool_input: &Value) -> Vec<String> {
    const SINGLE_KEYS: &[&str] = &[
        "file_path",
        "path",
        "Path",
        "TargetFile",
        "filePath",
        "target_file",
        "AbsolutePath",
        "FilePath",
        "File",
        "file",
        "notebook_path",
    ];
    let mut out = Vec::new();
    push_unique(&mut out, primary.trim());
    if let Some(obj) = tool_input.as_object() {
        for key in SINGLE_KEYS {
            if let Some(s) = obj.get(*key).and_then(Value::as_str) {
                push_unique(&mut out, s.trim());
            }
        }
        for arr_key in ["paths", "files", "targets", "edits", "ReplacementChunks"] {
            if let Some(arr) = obj.get(arr_key).and_then(Value::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        push_unique(&mut out, s.trim());
                    } else if let Some(sub) = item.as_object() {
                        for k in SINGLE_KEYS {
                            if let Some(s) = sub.get(*k).and_then(Value::as_str) {
                                push_unique(&mut out, s.trim());
                            }
                        }
                    }
                }
            }
        }
        for patch_key in ["patch", "diff", "input", "command"] {
            if let Some(text) = obj.get(patch_key).and_then(Value::as_str)
                && (text.contains("*** ") || text.contains("diff --git ") || text.contains("+++ "))
            {
                for p in extract_patch_paths_from_text(text) {
                    push_unique(&mut out, &p);
                }
            }
        }
    }
    out
}

pub(super) fn extract_added_lines_from_patch(diff_text: &str) -> String {
    let is_diff_shaped = diff_text.contains("@@ ")
        || diff_text.contains("diff --git ")
        || diff_text.contains("*** Begin Patch")
        || diff_text.contains("*** Update File:")
        || diff_text.contains("*** Add File:");
    if !is_diff_shaped {
        return diff_text.to_string();
    }
    let mut added = Vec::new();
    for line in diff_text.lines() {
        if line.starts_with("+++ ") || line.starts_with("+++\t") {
            continue;
        }
        if let Some(rest) = line.strip_prefix('+') {
            added.push(rest);
        }
    }
    added.join("\n")
}

pub(super) fn extract_added_write_payload_text(tool_input: &Value) -> Option<String> {
    let obj = tool_input.as_object()?;
    let mut parts: Vec<String> = Vec::new();
    for key in [
        "new_text",
        "new_string",
        "new_source",
        "new_str",
        "file_text",
        "content",
        "Content",
        "Replacement",
        "CodeContent",
        "ReplacementContent",
    ] {
        if let Some(s) = obj
            .get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            parts.push(s.to_string());
        }
    }
    for diff_key in ["patch", "diff", "input", "command"] {
        if let Some(s) = obj
            .get(diff_key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            let only_added = extract_added_lines_from_patch(s);
            if !only_added.is_empty() {
                parts.push(only_added);
            }
        }
    }
    if let Some(chunks) = obj.get("ReplacementChunks").and_then(Value::as_array) {
        for c in chunks {
            if let Some(s) = c
                .get("ReplacementContent")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                parts.push(s.to_string());
            }
        }
    }
    if let Some(edits) = obj
        .get("edits")
        .or_else(|| obj.get("Edits"))
        .and_then(Value::as_array)
    {
        for e in edits {
            for k in [
                "new_string",
                "new_text",
                "new_source",
                "new_str",
                "file_text",
                "content",
                "Content",
                "Replacement",
                "ReplacementContent",
            ] {
                if let Some(s) = e.get(k).and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    parts.push(s.to_string());
                }
            }
        }
    }
    (!parts.is_empty()).then(|| parts.join("\n"))
}

pub(super) fn classify_repo_rel_fence(
    storage: &Storage,
    norm_file: &str,
    cwd: Option<&Path>,
    active_scope: &str,
) -> Option<String> {
    let cwd_str = cwd.and_then(|p| p.to_str()).unwrap_or("");
    let clean = norm_file.trim().trim_start_matches("./").replace('\\', "/");
    if clean.is_empty() {
        return None;
    }
    let exact_tag = format!("file:{clean}");
    let retired = match storage.superseded_node_ids() {
        Ok(ids) => ids,
        Err(err) => {
            tracing::error!(error = %err, file = clean, "classify_repo_rel_fence failed closed on superseded_node_ids");
            return Some(format!(
                "Owner Chesterton's Fence [STORAGE-DEGRADED] on `{clean}`: could not load superseded_node_ids ({err})."
            ));
        }
    };
    let repo = RepoScope::new(cwd_str);
    let mut owner_entries = Vec::new();
    for id in storage.resolve_handle(&exact_tag).ids {
        if retired.contains(&id) {
            continue;
        }
        match storage.node_is_in_scope(&id, active_scope) {
            Ok(true) => {}
            Ok(false) => continue,
            Err(err) => {
                tracing::error!(error = %err, id, scope = active_scope, "fence scope check failed closed");
                owner_entries.push(id);
                continue;
            }
        }
        let node = match storage.get_node(&id) {
            Ok(Some(n)) => n,
            Ok(None) => continue,
            Err(err) => {
                tracing::error!(error = %err, id, "fence node read failed closed");
                owner_entries.push(id);
                continue;
            }
        };
        if node.suppression_count > 0 || !node.is_currently_valid() {
            continue;
        }
        if !repo.matches(&node.tags) {
            continue;
        }
        let has_exact_tag = node.tags.iter().any(|t| t.replace('\\', "/") == exact_tag);
        if !has_exact_tag {
            continue;
        }
        let has_decision_why = node.node_type.eq_ignore_ascii_case("decision")
            && (node.tags.iter().any(|t| t == "has:decision-why")
                || vestige_core::codebase::decision_why::DecisionWhy::parse_from_content(
                    &node.content,
                )
                .is_some());
        let is_owner_fence = has_decision_why
            || node.node_type.eq_ignore_ascii_case("rule")
            || node
                .tags
                .iter()
                .any(|t| vestige_hook::rules::is_authority_tag(t));
        if !is_owner_fence {
            continue;
        }
        let clean_text = node
            .content
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join(" | ");
        let entry = if clean_text.is_empty() {
            node.id
        } else {
            format!("{}: {}", node.id, clean_text)
        };
        owner_entries.push(entry);
    }
    (!owner_entries.is_empty()).then(|| {
        format!(
            "Owner Chesterton's Fence on `{clean}`: [{}]",
            owner_entries.join(" || ")
        )
    })
}

pub(super) fn compute_file_fence_sigs(
    storage: &Storage,
    norm_file: &str,
    cwd: Option<&Path>,
    active_scope: &str,
) -> Result<Vec<String>, String> {
    let cwd_str = cwd.and_then(|p| p.to_str()).unwrap_or("");
    let clean = norm_file.trim().trim_start_matches("./").replace('\\', "/");
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    let exact_tag = format!("file:{clean}");
    let retired = storage
        .superseded_node_ids()
        .map_err(|e| format!("superseded_node_ids: {e}"))?;
    let repo = RepoScope::new(cwd_str);
    let mut sigs = Vec::new();
    for id in storage.resolve_handle(&exact_tag).ids {
        if retired.contains(&id) {
            continue;
        }
        let in_scope = storage
            .node_is_in_scope(&id, active_scope)
            .map_err(|e| format!("node_is_in_scope({id}): {e}"))?;
        if !in_scope {
            continue;
        }
        let node_opt = storage
            .get_node(&id)
            .map_err(|e| format!("get_node({id}): {e}"))?;
        let Some(node) = node_opt else {
            continue;
        };
        if node.suppression_count > 0
            || !node.is_currently_valid()
            || !repo.matches(&node.tags)
            || !node.tags.iter().any(|t| t.replace('\\', "/") == exact_tag)
        {
            continue;
        }
        let has_dw = node.node_type.eq_ignore_ascii_case("decision")
            && (node.tags.iter().any(|t| t == "has:decision-why")
                || vestige_core::codebase::decision_why::DecisionWhy::parse_from_content(
                    &node.content,
                )
                .is_some());
        let is_owner = has_dw
            || node.node_type.eq_ignore_ascii_case("rule")
            || node
                .tags
                .iter()
                .any(|t| vestige_hook::rules::is_authority_tag(t));
        if is_owner {
            let h = blake3::hash(node.content.as_bytes()).to_hex();
            let short = h.as_str().get(..12).unwrap_or(h.as_str());
            sigs.push(format!("{clean}#{}#{short}", node.id));
        }
    }
    Ok(sigs)
}
