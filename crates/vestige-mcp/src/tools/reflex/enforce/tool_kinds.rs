use super::*;

pub(super) fn is_external_research_tool(tool: &str) -> bool {
    matches!(
        tool_leaf(tool).to_ascii_lowercase().as_str(),
        "websearch"
            | "webfetch"
            | "search_web"
            | "web_search"
            | "read_url_content"
            | "fetch_url"
            | "google_web_search"
            | "agent"
            | "task"
            | "invoke_subagent"
    )
}

pub(super) fn is_subagent_spawn_tool(tool: &str) -> bool {
    matches!(
        tool_leaf(tool).to_ascii_lowercase().as_str(),
        "agent" | "task" | "invoke_subagent"
    )
}

pub(super) fn is_async_subagent_launch(inp: &Input) -> bool {
    let leaf = tool_leaf(&inp.tool).to_ascii_lowercase();
    if leaf == "invoke_subagent" {
        return true;
    }
    if !matches!(leaf.as_str(), "agent" | "task") {
        return false;
    }
    if inp
        .tool_input
        .get("run_in_background")
        .and_then(Value::as_bool)
        == Some(true)
    {
        return true;
    }
    let resp = inp.tool_response.to_string();
    resp.contains("Created the following subagent")
        || resp.contains("will send you a message when it has completed")
}

pub(super) fn parse_subagent_cap_in_text(text: &str) -> Option<u32> {
    let norm = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    let mut best: Option<u32> = None;
    let mut record = |n: u32| {
        best = Some(best.map_or(n, |cur| cur.min(n)));
    };
    for prefix in ["max-subagents ", "max subagents "] {
        let mut rest = norm.as_str();
        while let Some((_, after)) = rest.split_once(prefix) {
            if let Some(tok) = after.split_whitespace().next() {
                let clean = tok.trim_matches(|c: char| !c.is_ascii_digit());
                if let Ok(n) = clean.parse::<u32>() {
                    record(n);
                }
            }
            rest = after;
        }
    }
    for prefix in ["at most ", "never launch more than "] {
        let mut rest = norm.as_str();
        while let Some((_, after)) = rest.split_once(prefix) {
            let mut words = after.split_whitespace();
            if let (Some(num_tok), Some(unit_tok)) = (words.next(), words.next()) {
                let clean_num = num_tok.trim_matches(|c: char| !c.is_ascii_digit());
                let clean_unit = unit_tok.trim_matches(|c: char| !c.is_ascii_alphanumeric());
                if (clean_unit.starts_with("subagent") || clean_unit.starts_with("agent"))
                    && let Ok(n) = clean_num.parse::<u32>()
                {
                    record(n);
                }
            }
            rest = after;
        }
    }
    best
}

pub(super) fn resolve_owner_subagent_limit(storage: &Storage, cwd: &str) -> Option<u32> {
    if let Ok(raw) = std::env::var("VESTIGE_MAX_SUBAGENTS")
        && let Ok(n) = raw.trim().parse::<u32>()
    {
        return Some(n);
    }
    let repo = RepoScope::new(cwd);
    let retired = storage.superseded_node_ids().unwrap_or_default();
    let mut seen = HashSet::new();
    let mut best: Option<u32> = None;
    for tag in [
        "owner-directive",
        "owner",
        "owner-rule",
        "hard-constraint",
        "standing-rule",
        "pinned",
    ] {
        for id in storage.resolve_handle(tag).ids {
            if !seen.insert(id.clone()) || retired.contains(&id) {
                continue;
            }
            let Ok(Some(node)) = storage.get_node(&id) else {
                continue;
            };
            if node.suppression_count > 0
                || !node.is_currently_valid()
                || !repo.matches(&node.tags)
                || vestige_hook::rules::is_unapproved_proposal(&node.tags)
            {
                continue;
            }
            let has_authority = node.node_type.eq_ignore_ascii_case("rule")
                || node
                    .tags
                    .iter()
                    .any(|t| vestige_hook::rules::is_authority_tag(t));
            if !has_authority {
                continue;
            }
            if let Some(cap) = parse_subagent_cap_in_text(&node.content) {
                best = Some(best.map_or(cap, |cur| cur.min(cap)));
            }
        }
    }
    best
}

pub(super) fn summarize_research_tool_call(tool: &str, tool_input: &Value) -> String {
    let leaf = tool_leaf(tool);
    let detail = v_str(tool_input, &["query", "url", "prompt", "Role", "role"])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| trim_chars(s, 60));
    match detail {
        Some(d) => format!("{leaf}({d})"),
        None => leaf.to_string(),
    }
}

pub(super) fn is_shell_command_mutating_write(cmd: &str) -> bool {
    let analysis = super::super::shell_ast::analyze_shell(cmd);
    let targets = super::super::shell_ast::write_targets_from_analysis(&analysis);
    !targets.is_empty()
        || analysis.has_dynamic_write
        || analysis
            .simple_commands
            .iter()
            .any(is_known_script_or_file_writer_cmd)
}

pub(super) fn is_grounded_idk_report(msg: &str) -> bool {
    const FALSE_GREEN_CLAIMS: &[&str] = &[
        "all tests pass",
        "tests pass",
        "tests are green",
        "clippy is clean",
        "build succeeded",
        "all green",
    ];
    const UNCERTAINTY_MARKERS: &[&str] = &[
        "i don't know",
        "i do not know",
        "cannot determine",
        "can't determine",
        "unable to determine",
        "root cause is unknown",
        "cause is unknown",
        "still unknown",
        "not sure why",
    ];
    const CHECKED_MARKERS: &[&str] = &[
        "checked",
        "inspected",
        "tested",
        "ran ",
        "searched",
        "looked up",
        "retrotrace",
        "recalled",
        "verified",
        "tried",
    ];
    const MISSING_MARKERS: &[&str] = &[
        "missing",
        "need ",
        "needs ",
        "unclear",
        "not in",
        "no access",
        "cannot access",
        "blocked on",
        "unknown whether",
        "requires ",
        "don't have",
        "do not have",
        "lacks",
    ];
    let norm = msg
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    if norm.is_empty() || FALSE_GREEN_CLAIMS.iter().any(|p| norm.contains(p)) {
        return false;
    }
    UNCERTAINTY_MARKERS.iter().any(|p| norm.contains(p))
        && CHECKED_MARKERS.iter().any(|p| norm.contains(p))
        && MISSING_MARKERS.iter().any(|p| norm.contains(p))
}

pub(super) fn is_non_code_ui_tool(tool: &str) -> bool {
    matches!(
        tool_leaf(tool).to_ascii_lowercase().as_str(),
        "todowrite"
            | "todo_write"
            | "todoread"
            | "askuserquestion"
            | "ask_user_question"
            | "enterplanmode"
            | "exitplanmode"
            | "skill"
            | "update_focus"
            | "update_steps"
            | "ask_question"
            | "toolsearch"
            | "tool_search"
    )
}

pub(super) fn prompt_requires_causal_walk(prompt: &str) -> bool {
    const TRIGGERS: &[&str] = &[
        "why did",
        "why is",
        "why does",
        "why was",
        "why aren't",
        "why isn't",
        "why won't",
        "what broke",
        "what caused",
        "what went wrong",
        "what failed",
        "what happened to",
        "is broken",
        "still broken",
        "regressed",
        "regression",
        "timed out",
        "timeout",
        "keeps failing",
        "is failing",
        "crashed",
        "crashing",
        "panicked",
        "stack trace",
        "traceback",
        "not working",
        "doesn't work",
        "does not work",
        "isn't working",
        "won't work",
        "root cause",
        "debugging",
        "debug why",
        "debug this",
        "debug the",
        "fix this bug",
        "fix the bug",
        "fix the error",
        "fix the failure",
        "error:",
    ];
    let norm = prompt
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    !norm.is_empty() && TRIGGERS.iter().any(|t| norm.contains(t))
}

pub(super) fn is_exhume_or_retrotrace(inp: &Input) -> bool {
    matches!(tool_leaf(&inp.tool), "exhume" | "retrotrace" | "prove")
}

pub(super) fn record_fenced_files(
    storage: &Storage,
    fenced: &mut Vec<String>,
    inp: &Input,
    cwd: Option<&Path>,
) {
    let active_scope = "user";
    let base_cwd = cwd.and_then(|p| p.to_str()).unwrap_or(&inp.cwd);
    let base_has_git = !base_cwd.trim().is_empty() && find_git_root_for(base_cwd).is_some();
    let mut push_path = |raw: &str| {
        let trimmed = raw.trim();
        let stripped = trimmed
            .strip_prefix("file:")
            .or_else(|| trimmed.strip_prefix("FILE:"))
            .unwrap_or(trimmed);
        let norm_slash = stripped.replace('\\', "/");
        let is_abs = norm_slash.starts_with('/') || has_win_drive_prefix(&norm_slash);
        let detected_root = (!base_has_git && is_abs)
            .then(|| find_git_root_for(&canonicalize_deepest_path(stripped)))
            .flatten();
        let effective_cwd = detected_root.as_deref().unwrap_or(base_cwd);
        let norm = normalize_repo_path(stripped, effective_cwd);
        if norm.is_empty() {
            return;
        }
        let eff_cwd_path = (!effective_cwd.trim().is_empty()).then(|| Path::new(effective_cwd));
        let Ok(sigs) = compute_file_fence_sigs(storage, &norm, eff_cwd_path, active_scope) else {
            return;
        };
        if sigs.is_empty() {
            if !fenced.iter().any(|f| f == &norm) {
                fenced.push(norm);
                cap_vec_tail(fenced, 256);
            }
        } else {
            for sig in sigs {
                if !fenced.iter().any(|f| f == &sig) {
                    fenced.push(sig);
                    cap_vec_tail(fenced, 256);
                }
            }
        }
    };
    if !inp.file.is_empty() {
        push_path(&inp.file);
    }
    if let Some(obj) = inp.tool_input.as_object() {
        for key in ["file", "path", "from_handle", "handle"] {
            if let Some(s) = obj.get(key).and_then(Value::as_str)
                && (s.contains('/') || s.contains('\\') || s.contains('.'))
            {
                push_path(s);
            }
        }
        for key in ["files", "targets", "start_points"] {
            if let Some(arr) = obj.get(key).and_then(Value::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        push_path(s);
                    } else if let Some(m) = item.as_object() {
                        for k in ["frame", "file", "path", "name"] {
                            if let Some(s) = m.get(k).and_then(Value::as_str)
                                && (s.contains('/') || s.contains('\\') || s.contains('.'))
                            {
                                push_path(s);
                            }
                        }
                    }
                }
            }
        }
    }
}
