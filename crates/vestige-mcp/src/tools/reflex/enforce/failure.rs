use super::*;

pub(super) fn collect_rsb_cause_ids(
    storage: &Arc<Storage>,
    inp_file: &str,
    command: &str,
    error_blob: &str,
    cwd: &str,
    edited: &[String],
    scan_limit: usize,
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let repo_scope = RepoScope::new(cwd);
    let retired = storage.superseded_node_ids().unwrap_or_default(); // SILENT-OK: on error old lessons stay in force, which is stricter
    let mut push_live = |id: &str| {
        if !retired.contains(id)
            && !out.iter().any(|x| x == id)
            && let Ok(Some(node)) = storage.get_node(id)
            && node.suppression_count == 0
            && node.is_currently_valid()
            && repo_scope.matches(&node.tags)
            && !node.tags.iter().any(|t| {
                t == crate::commit_receipt::AUTO_TAG
                    || t == crate::commit_receipt::RECEIPT_TAG
                    || t == "operator-stop"
            })
        {
            out.push(id.to_string());
        }
    };
    for mid in memory_handles(error_blob) {
        push_live(&mid);
    }
    let mut anchors: Vec<String> = Vec::new();
    let mut push_anchor = |raw: &str| {
        let norm = raw.trim().replace('\\', "/");
        if !norm.is_empty() && !anchors.contains(&norm) && anchors.len() < 12 {
            anchors.push(norm);
        }
    };
    if !inp_file.is_empty() {
        push_anchor(inp_file);
    }
    for p in extract_failure_paths(error_blob)
        .into_iter()
        .chain(extract_failure_paths(command))
    {
        push_anchor(&p);
    }
    for p in edited.iter().rev().take(4) {
        push_anchor(p);
    }
    let cwd_norm = cwd
        .trim()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_string();
    let mut start_points: Vec<Value> = Vec::new();
    let mut seen_sp: HashSet<String> = HashSet::new();
    let mut push_sp = |sp: &mut Vec<Value>, handle: &str, limit: usize| {
        let mut added = 0usize;
        for id in storage.resolve_handle(handle).ids.into_iter().rev() {
            if added >= limit {
                break;
            }
            let Ok(Some(node)) = storage.get_node(&id) else {
                continue;
            };
            if !repo_scope.matches(&node.tags) {
                continue;
            }
            added += 1;
            if seen_sp.insert(id.clone()) && sp.len() < 16 {
                sp.push(json!({"kind": "logged_write", "node_id": id}));
            }
            push_live(&id);
        }
    };
    for mid in memory_handles(error_blob) {
        push_sp(&mut start_points, &mid, 2);
    }
    for path in &anchors {
        push_sp(&mut start_points, &format!("file:{path}"), 6);
        let rel = normalize_repo_path(path, cwd);
        if !rel.is_empty() && rel != *path {
            push_sp(&mut start_points, &format!("file:{rel}"), 6);
        }
        if !cwd_norm.is_empty()
            && let Some(stripped) = path
                .strip_prefix(&cwd_norm)
                .map(|s| s.trim_start_matches('/'))
                .filter(|s| !s.is_empty())
        {
            push_sp(&mut start_points, &format!("file:{stripped}"), 6);
        }
        if start_points.len() < 16 {
            start_points.push(json!({"kind": "failing_test", "name": path}));
        }
    }
    if !start_points.is_empty()
        && let Ok(walk) = crate::tools::retrotrace::recorded_backward_walk(
            storage,
            Some(json!({"start_points": start_points, "scan_limit": scan_limit})),
        )
        && let Some(causes) = walk.get("causes").and_then(Value::as_array)
    {
        for cause in causes {
            if let Some(id) = v_str(cause, &["id"]) {
                push_live(id);
            }
        }
    }
    out
}

pub(super) fn format_rsb_cause_detail(storage: &Storage, id: &str) -> Option<String> {
    let node = storage.get_node(id).ok().flatten()?; // SILENT-OK: an unreadable memory is left out of the message text
    if node.suppression_count > 0 || !node.is_currently_valid() {
        return None;
    }
    let files: Vec<&str> = node
        .tags
        .iter()
        .filter_map(|t| t.strip_prefix("file:"))
        .collect();
    let files_str = if files.is_empty() {
        String::new()
    } else {
        format!(" files=[{}]", files.join(", "))
    };
    if let Some(dw) = vestige_core::codebase::DecisionWhy::parse_from_content(&node.content) {
        let alts: Vec<String> = dw
            .rejected_alternatives
            .iter()
            .take(4)
            .map(|a| format!("{} ({})", a.alternative, a.why_rejected))
            .collect();
        Some(format!(
            "  RSB cause `{id}` [{}{}]: Invariant: {} | Root cause: {} | Rejected: {}",
            node.node_type,
            files_str,
            dw.invariant,
            dw.root_cause,
            if alts.is_empty() {
                "none".to_string()
            } else {
                alts.join("; ")
            }
        ))
    } else {
        let clean: String = node
            .content
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        Some(format!(
            "  RSB cause `{id}` [{}{}]: {}",
            node.node_type,
            files_str,
            trim_chars(&clean, 360)
        ))
    }
}

pub(super) fn note_failure(g: &mut Global, inp: &Input, storage: &Arc<Storage>) {
    let agent = inp.agent.clone();
    let error_blob = if inp.stderr.trim().is_empty() {
        inp.error.clone()
    } else if inp.error.trim().is_empty() {
        inp.stderr.clone()
    } else {
        format!("{}\n{}", inp.error, inp.stderr)
    };
    let exit = inp
        .exit_code
        .or_else(|| parse_exit(&error_blob))
        .unwrap_or(1);
    let command = if inp.command.is_empty() {
        String::new()
    } else {
        pairing::redact(&inp.command)
    };
    let last_error = trim_chars(error_blob.trim(), 320);
    let edited_snap = g.session(&inp.session).ledger.edited.clone();
    let cause_ids = collect_rsb_cause_ids(
        storage,
        &inp.file,
        &inp.command,
        &error_blob,
        &inp.cwd,
        &edited_snap,
        25,
    );
    let repo_root = if inp.cwd.trim().is_empty() {
        String::new()
    } else {
        find_git_root_for(&inp.cwd).unwrap_or_else(|| inp.cwd.clone())
    };
    let current_words = pairing::words_of(&inp.tool, &inp.command);
    let turn = g.session(&inp.session).turn;
    let s = g.session(&inp.session);
    for existing in &mut s.ledger.unpaired {
        if existing.agent == agent
            && ((!command.is_empty() && existing.command == command)
                || (!current_words.is_empty() && existing.command == current_words))
        {
            existing.exit_code = exit;
            if existing.repo_root.is_empty() && !repo_root.is_empty() {
                existing.repo_root.clone_from(&repo_root);
            }
            if !last_error.is_empty() {
                existing.last_error.clone_from(&last_error);
            }
            for cid in &cause_ids {
                if !existing.cause_ids.contains(cid) {
                    existing.cause_ids.push(cid.clone());
                }
            }
        }
    }
    let fresh: Vec<Unpaired> = s
        .open_failures
        .iter()
        .filter(|o| o.agent == agent && (current_words.is_empty() || o.words == current_words))
        .filter(|o| {
            !s.ledger
                .unpaired
                .iter()
                .any(|u| u.sig == o.sig && u.agent == agent)
        })
        .map(|o| Unpaired {
            sig: o.sig.clone(),
            agent: agent.clone(),
            command: if !command.is_empty() && !current_words.is_empty() && o.words == current_words
            {
                command.clone()
            } else {
                o.words.clone()
            },
            exit_code: exit,
            turn,
            repo_root: repo_root.clone(),
            cause_ids: cause_ids.clone(),
            shown_cause_ids: Vec::new(),
            last_error: last_error.clone(),
        })
        .collect();
    if fresh.is_empty() && !command.is_empty() && pairing::is_shell(&inp.tool) {
        let sig = super::super::sha256_prefix(&format!("{}\n{}", inp.tool, command), 16);
        if !s
            .ledger
            .unpaired
            .iter()
            .any(|u| u.agent == agent && (u.sig == sig || u.command == command))
        {
            s.ledger.unpaired.push(Unpaired {
                sig,
                agent,
                command,
                exit_code: exit,
                turn,
                repo_root,
                cause_ids,
                shown_cause_ids: Vec::new(),
                last_error,
            });
        }
    } else {
        s.ledger.unpaired.extend(fresh);
    }
}

pub(super) fn extract_failure_paths(text: &str) -> Vec<String> {
    let mut out = file_handles(text);
    for raw in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '<' | '>' | ','
            )
    }) {
        let trimmed = raw.trim_matches(|c: char| matches!(c, ':' | ';' | '.'));
        if trimmed.is_empty() || trimmed.len() > 260 || !trimmed.contains(['/', '\\']) {
            continue;
        }
        let norm = trimmed.replace('\\', "/");
        let base = if let Some((path_part, rest)) = norm.split_once(':') {
            if path_part.len() == 1 && path_part.bytes().all(|b| b.is_ascii_alphabetic()) {
                if let Some((win_path, win_rest)) = rest.split_once(':')
                    && win_rest.chars().next().is_some_and(|c| c.is_ascii_digit())
                {
                    format!("{path_part}:{win_path}")
                } else {
                    norm
                }
            } else if rest.chars().next().is_some_and(|c| c.is_ascii_digit()) {
                path_part.to_string()
            } else {
                norm
            }
        } else {
            norm
        };
        let has_ext = base.rsplit_once('.').is_some_and(|(_, ext)| {
            !ext.is_empty() && ext.len() <= 8 && ext.bytes().all(|b| b.is_ascii_alphanumeric())
        });
        if has_ext && !out.contains(&base) {
            out.push(base);
            if out.len() >= 12 {
                break;
            }
        }
    }
    out
}

pub(super) fn failure_causal_walk_lines(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
) -> Vec<String> {
    let mut anchors: Vec<String> = Vec::new();
    let mut push_anchor = |raw: &str| {
        let norm = raw.trim().replace('\\', "/");
        if !norm.is_empty() && !anchors.contains(&norm) && anchors.len() < 10 {
            anchors.push(norm);
        }
    };
    if !inp.file.is_empty() {
        push_anchor(&inp.file);
    }
    for path in extract_failure_paths(&inp.error)
        .into_iter()
        .chain(extract_failure_paths(&inp.command))
    {
        push_anchor(&path);
    }
    for path in g
        .session(&inp.session)
        .ledger
        .edited
        .clone()
        .iter()
        .rev()
        .take(4)
    {
        push_anchor(path);
    }

    let cwd_norm = inp
        .cwd
        .trim()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_string();
    let repo_scope = RepoScope::new(&inp.cwd);
    let mut start_points: Vec<Value> = Vec::new();
    let mut seen_ids: HashSet<String> = HashSet::new();
    let mut push_resolved = |out: &mut Vec<Value>, handle: &str, limit: usize| {
        let mut added = 0usize;
        for id in storage.resolve_handle(handle).ids.into_iter().rev() {
            if added >= limit {
                break;
            }
            let Ok(Some(node)) = storage.get_node(&id) else {
                continue;
            };
            if !repo_scope.matches(&node.tags) {
                continue;
            }
            added += 1;
            if seen_ids.insert(id.clone()) && out.len() < 12 {
                out.push(json!({"kind": "logged_write", "node_id": id}));
            }
        }
    };
    for mid in memory_handles(&inp.error) {
        push_resolved(&mut start_points, &mid, 2);
    }
    for path in &anchors {
        push_resolved(&mut start_points, &format!("file:{path}"), 4);
        if !cwd_norm.is_empty()
            && let Some(rel) = path
                .strip_prefix(&cwd_norm)
                .map(|s| s.trim_start_matches('/'))
                .filter(|s| !s.is_empty() && *s != path.as_str())
        {
            push_resolved(&mut start_points, &format!("file:{rel}"), 4);
        }
        if start_points.len() < 12 {
            start_points.push(json!({"kind": "failing_test", "name": path}));
        }
    }

    let mut lines = Vec::new();
    if !start_points.is_empty()
        && let Ok(walk) = crate::tools::retrotrace::recorded_backward_walk(
            storage,
            Some(json!({"start_points": start_points, "scan_limit": 25})),
        )
        && let Some(causes) = walk.get("causes").and_then(Value::as_array)
    {
        let held = held_ids(g, &inp.session, &inp.agent);
        let turn = g.session(&inp.session).turn;
        for cause in causes {
            let Some(id) = v_str(cause, &["id"]) else {
                continue;
            };
            if held.contains(id) {
                continue;
            }
            if let Ok(Some(node)) = storage.get_node(id)
                && !repo_scope.matches(&node.tags)
            {
                continue;
            }
            let snippet = v_str(cause, &["content_preview", "content"])
                .map_or_default(|s| s.split_whitespace().collect::<Vec<_>>().join(" "));
            let node_type = v_str(cause, &["node_type", "type"]).unwrap_or("record");
            g.session(&inp.session).context(&inp.agent).hold(
                id,
                turn,
                "reflex:auto-causal-walk",
                None,
            );
            lines.push(format!(
                "Vestige auto-causal_walk: {id} [{node_type}] {} — call retrotrace(from_handle='{id}') to expand.",
                trim_chars(&snippet, 180)
            ));
            if lines.len() >= 3 {
                break;
            }
        }
    }
    lines
}

pub(super) fn note_stop_failure(g: &mut Global, inp: &Input) {
    let error = if STOP_ERRORS.contains(&inp.error.as_str()) {
        inp.error.clone()
    } else {
        "unknown".to_string()
    };
    let s = g.session(&inp.session);
    s.ledger.amnesia_guard = true;
    s.ledger.stop_failure = Some(StopSnap {
        error,
        files: s.ledger.edited.clone(),
        turn: s.turn,
        told: false,
    });
}
