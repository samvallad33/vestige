use super::*;

pub(super) fn instruction_file_lines(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
) -> Vec<String> {
    const FILES: &[&str] = &[
        "CLAUDE.md",
        "AGENTS.md",
        "GEMINI.md",
        ".cursorrules",
        ".windsurfrules",
        ".vestige-rules",
    ];
    if inp.cwd.is_empty() {
        return Vec::new();
    }
    if g.session(&inp.session).ledger.instruction_checked
        && !matches!(inp.source.as_str(), "compact" | "clear")
    {
        return Vec::new();
    }
    g.session(&inp.session).ledger.instruction_checked = true;
    let retired = g.p.retired.clone();
    let sup = match SupersessionIndex::load(storage) {
        Ok(idx) => idx,
        Err(err) => {
            let msg = format!("failed to load supersession index ({err})");
            g.session(&inp.session).ledger.storage_error_pending = Some(msg.clone());
            return vec![format!(
                "Vestige ledger [OP-STORAGE-ERR]: {msg}; instruction handle check failed closed."
            )];
        }
    };
    let cwd = Path::new(&inp.cwd);
    let mut issues = Vec::new();
    for rel in FILES {
        let path = cwd.join(rel);
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        if !meta.is_file() || meta.len() > 128 * 1024 {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        for handle in memory_handles(&text) {
            match classify_handle_with_index(storage, &retired, &handle, &sup) {
                HandleDisposition::Live(_) => {}
                HandleDisposition::Replaced(target) => {
                    issues.push(format!("{rel}: {handle} -> {target}"));
                }
                HandleDisposition::Suppressed => {
                    issues.push(format!("{rel}: {handle} (suppressed)"));
                }
                HandleDisposition::Missing => {
                    issues.push(format!("{rel}: {handle} (missing)"));
                }
            }
            if issues.len() >= 8 {
                break;
            }
        }
        if issues.len() >= 8 {
            break;
        }
    }
    if issues.is_empty() {
        Vec::new()
    } else {
        vec![trim_chars(
            &format!(
                "Vestige ledger: instruction files cite stale or missing handles ({}).",
                issues.join("; ")
            ),
            1500,
        )]
    }
}

pub(super) fn resume_lines(g: &mut Global, inp: &Input) -> Vec<String> {
    let s = g.session(&inp.session);
    let Some(snap) = s.ledger.stop_failure.clone().filter(|sf| !sf.told) else {
        return Vec::new();
    };
    if let Some(sf) = s.ledger.stop_failure.as_mut() {
        sf.told = true;
    }
    let files = if snap.files.is_empty() {
        "no".to_string()
    } else {
        snap.files.len().to_string()
    };
    vec![format!(
        "Vestige ledger: turn {} ended on {} before Stop; {files} touched files are in the session snapshot.",
        snap.turn, snap.error
    )]
}

pub(super) fn subagent_lines(
    g: &mut Global,
    inp: &Input,
    storage: &Storage,
) -> (Vec<String>, Vec<String>) {
    let mut out = Vec::new();
    let mut omitted_ids = Vec::new();
    let cwd_opt = (!inp.cwd.is_empty()).then_some(inp.cwd.as_str());
    if let Some(rendered) = crate::rules_hook::render_authoritative_context(
        storage,
        cwd_opt,
        "Vestige rules (in force):",
        7_600,
    ) {
        out.push(rendered.text);
        omitted_ids = rendered.omitted_ids;
    }
    let rules: Vec<String> =
        g.p.rules
            .iter()
            .rev()
            .take(6)
            .map(|(_, id)| id.clone())
            .collect();
    let mut debts = Vec::new();
    let mut intents = Vec::new();
    if let Some(s) = g.sessions.get(&inp.session) {
        debts.extend(s.ledger.pending.iter().cloned());
        intents.extend(s.ledger.intentions.iter().map(|i| i.id.clone()));
    }
    if !(rules.is_empty() && debts.is_empty() && intents.is_empty()) {
        out.push(trim_chars(
            &format!(
                "Vestige ledger: parent rulebook {}; open debts {}; intentions {}.",
                list_or_none(&rules),
                list_or_none(&debts),
                list_or_none(&intents)
            ),
            1_200,
        ));
    }
    (out, omitted_ids)
}

pub(super) fn response_has_mcp_error(resp: &Value) -> bool {
    resp.get("error").is_some() || resp.get("isError").and_then(Value::as_bool) == Some(true)
}

pub(super) fn count_executed_tests_from_output(stdout: &str, stderr: &str) -> usize {
    let combined = format!(
        "{stdout}
{stderr}"
    );
    let mut total = 0usize;
    for line in combined.lines().map(str::trim) {
        let words: Vec<&str> = line.split_whitespace().collect();
        for w in words.windows(2) {
            if let [count_tok, label_tok] = w
                && label_tok.starts_with("passed")
                && let Ok(n) = count_tok.parse::<usize>()
            {
                total = total.saturating_add(n);
            }
        }
        if total == 0
            && let Some(rest) = line.strip_prefix("running ")
            && let Some(num_str) = rest.split_whitespace().next()
            && rest.contains(" test")
            && let Ok(n) = num_str.parse::<usize>()
        {
            total = total.saturating_add(n);
        }
    }
    total
}

pub(super) fn is_build_or_test_verification_cmd(cmd: &str) -> bool {
    let trimmed = cmd.trim();
    if trimmed.is_empty()
        || trimmed.contains([';', '|', '&', '\n', '\r', '`'])
        || trimmed.contains("$(")
    {
        return false;
    }
    let toks: Vec<String> = trimmed
        .split_whitespace()
        .skip_while(|t| {
            t.contains('=') && !t.starts_with('-') && !t.contains('/') && !t.contains('\\')
        })
        .map(|t| {
            let clean = t.trim_matches(['"', '\'']);
            let leaf = clean.rsplit(['/', '\\']).next().unwrap_or(clean);
            leaf.strip_suffix(".exe")
                .unwrap_or(leaf)
                .to_ascii_lowercase()
        })
        .collect();
    let Some(head) = toks.first().map(String::as_str) else {
        return false;
    };
    let sub = toks.get(1).map_or("", String::as_str);
    let sub2 = toks.get(2).map_or("", String::as_str);
    match head {
        "cargo" => {
            let eff = if sub.starts_with('+') { sub2 } else { sub };
            matches!(eff, "test" | "nextest" | "check" | "clippy" | "build")
        }
        "pytest" | "vitest" | "jest" | "mocha" | "tsc" => true,
        "go" => matches!(sub, "test" | "build" | "vet"),
        "python" | "python3" | "py" => sub == "-m" && matches!(sub2, "pytest" | "unittest"),
        "npm" | "pnpm" | "yarn" | "bun" => {
            matches!(sub, "test" | "build")
                || (sub == "run" && matches!(sub2, "test" | "build" | "check" | "lint"))
        }
        _ => false,
    }
}

pub(super) fn explicit_exit_zero_or_unknown(resp: &Value) -> Option<bool> {
    let raw = resp
        .get("exit_code")
        .or_else(|| resp.get("exitCode"))
        .and_then(Value::as_i64);
    raw.map(|c| c == 0)
}

pub(super) fn note_success(g: &mut Global, inp: &Input, probes: &ExternalProbes) -> bool {
    let agent = inp.agent.clone();
    let s = g.session(&inp.session);
    let stopped_debt_agents = s.ledger.subagent_stopped_with_debt.clone();
    let matches_target_agent = |u_agent: &str| {
        u_agent == agent || (agent.is_empty() && stopped_debt_agents.iter().any(|sa| sa == u_agent))
    };
    let mcp_has_error = response_has_mcp_error(&inp.tool_response);
    let resp_exit = explicit_exit_zero_or_unknown(&inp.tool_response);
    let no_error_exit = inp.exit_code.is_none_or(|c| c == 0) && resp_exit != Some(false);
    let resp_bg = inp
        .tool_response
        .get("backgroundTaskId")
        .is_some_and(|v| !v.is_null() && v.as_str() != Some(""))
        || inp.tool_response.get("background") == Some(&Value::Bool(true))
        || inp.tool_response.get("run_in_background") == Some(&Value::Bool(true));
    let is_bg = inp.background || resp_bg;
    let host_low = inp.host.trim().to_ascii_lowercase();
    // These hosts report a failed command through `error` or a failure event, never an exit code.
    let is_claude_code = matches!(
        host_low.as_str(),
        "claude" | "claude-code" | "claude_code" | "antigravity" | "gemini" | "gemini-cli"
    );
    let claude_bash_implicit_ok = is_claude_code
        && inp.event == "PostToolUse"
        && inp.error.trim().is_empty()
        && inp.error_raw.trim().is_empty()
        && !inp.interrupt
        && !is_bg
        && !mcp_has_error
        && no_error_exit
        && inp.exit_code.is_none()
        && resp_exit.is_none();
    let shell_exit_zero = !hides_failed_tests(inp)
        && !mcp_has_error
        && !is_bg
        && !inp.interrupt
        && no_error_exit
        && (inp.exit_code == Some(0) || resp_exit == Some(true) || claude_bash_implicit_ok);
    let is_passing_shell_verify = pairing::is_shell(&inp.tool) && shell_exit_zero;
    let cur_repo_root = if inp.cwd.trim().is_empty() {
        String::new()
    } else {
        find_git_root_for(&inp.cwd).unwrap_or_else(|| inp.cwd.clone())
    };
    if is_prove(inp)
        && !mcp_has_error
        && inp.error.trim().is_empty()
        && inp.error_raw.trim().is_empty()
        && !inp.interrupt
        && !is_bg
        && no_error_exit
    {
        s.ledger
            .unpaired
            .retain(|u| !matches_target_agent(&u.agent));
        s.open_failures.retain(|o| !matches_target_agent(&o.agent));
        s.ledger.reset_spiral_state();
    } else if is_passing_shell_verify {
        s.ledger.unpaired.retain(|u| {
            !(matches_target_agent(&u.agent)
                && command_clears_unpaired_with_repo(
                    &u.command,
                    &inp.command,
                    &u.repo_root,
                    &cur_repo_root,
                ))
        });
        let still_open_sigs: HashSet<String> = s
            .ledger
            .unpaired
            .iter()
            .filter(|u| matches_target_agent(&u.agent))
            .map(|u| u.sig.clone())
            .collect();
        s.open_failures
            .retain(|o| !matches_target_agent(&o.agent) || still_open_sigs.contains(&o.sig));
        if is_test_execution_command(&inp.command) && still_open_sigs.is_empty() {
            s.ledger.reset_spiral_state();
        }
    }
    if pairing::is_shell(&inp.tool) && !mcp_has_error && !is_bg && !inp.interrupt && no_error_exit {
        if shell_exit_zero {
            s.ledger.last_shell_exit_code = 0;
            if is_test_execution_command(&inp.command) {
                let parsed_count = count_executed_tests_from_output(&inp.stdout, &inp.stderr);
                s.ledger.last_executed_tests = parsed_count;
                s.ledger.last_test_stdout = trim_chars(
                    &format!(
                        "{}
{}",
                        inp.stdout, inp.stderr
                    ),
                    256,
                );
                push_unique(&mut s.ledger.gates, inp.command.trim());
                s.ledger.contract_drift_files.clear();
                if let Some(root) = find_git_root_for(&inp.cwd)
                    && let Some(digests) =
                        super::super::receipt_hash::compute_workspace_digests(Path::new(&root))
                {
                    s.ledger.last_green_code_hash = digests.semantic_code_hash;
                    s.ledger.last_green_test_hash = digests.test_tree_hash;
                }
            }
        }
        let (shell_write_targets, _) = super::super::shell_ast::extract_write_targets(&inp.command);
        for raw_t in shell_write_targets {
            let eff_cwd = target_repo_cwd(&raw_t, &inp.cwd);
            if is_ignored_or_ephemeral_shell_target(&raw_t, &eff_cwd) {
                continue;
            }
            let norm = normalize_repo_path(&raw_t, &eff_cwd);
            if !norm.is_empty() && is_savable_repo_path(&raw_t, &eff_cwd) {
                if s.ledger.turn_started_ms == 0 {
                    s.ledger.turn_started_ms = Utc::now().timestamp_millis();
                }
                push_unique(&mut s.ledger.edited, &norm);
                if !is_doc_only_edit_path(&norm) {
                    s.ledger.gates.clear();
                    s.ledger.last_executed_tests = 0;
                }
                s.ledger
                    .note_edit_root(&norm, edit_repo_root(&raw_t, &eff_cwd));
                s.ledger.saved.retain(|sv| !path_matches_covered(&norm, sv));
            }
        }
    }
    let cur_fail_key = super::super::lease::failure_key(&inp.tool, &inp.file, &inp.command);
    let matches_locked_key = !mcp_has_error
        && no_error_exit
        && !is_bg
        && !inp.interrupt
        && (!pairing::is_shell(&inp.tool) || shell_exit_zero)
        && !hides_failed_tests(inp)
        && s.ledger.repeated_failure.has_command(&cur_fail_key);
    if matches_locked_key {
        s.ledger.reset_spiral_state();
    }
    if is_edit_tool(&inp.tool) && !mcp_has_error && no_error_exit {
        let declared = extract_all_candidate_paths(&inp.file, &inp.tool_input);
        for d in &declared {
            let eff_cwd = target_repo_cwd(d, &inp.cwd);
            if !is_savable_repo_path(d, &eff_cwd) {
                continue;
            }
            let norm = normalize_repo_path(d, &eff_cwd);
            if s.ledger.turn_started_ms == 0 {
                s.ledger.turn_started_ms = Utc::now().timestamp_millis();
            }
            push_unique(&mut s.ledger.edited, &norm);
            if is_contract_drift_edit(&norm, &inp.tool_input) {
                push_unique(&mut s.ledger.contract_drift_files, &norm);
            }
            if !is_doc_only_edit_path(&norm) {
                s.ledger.gates.clear();
                s.ledger.last_executed_tests = 0;
            }
            s.ledger.note_edit_root(&norm, edit_repo_root(d, &eff_cwd));
            s.ledger.saved.retain(|sv| !path_matches_covered(&norm, sv));
        }
        let mut observed: Vec<String> = Vec::new();
        for key in [
            "modifiedFiles",
            "modified_files",
            "files",
            "paths",
            "editedFiles",
        ] {
            if let Some(arr) = inp.tool_response.get(key).and_then(Value::as_array) {
                observed.extend(arr.iter().filter_map(Value::as_str).map(str::to_string));
            }
        }
        for single_key in ["filePath", "file_path", "path"] {
            if let Some(p) =
                v_str(&inp.tool_response, &[single_key]).filter(|p| !p.trim().is_empty())
            {
                observed.push(p.to_string());
            }
        }
        for collateral in isolate_unexpected_efference_diff(&declared, &observed, &inp.cwd) {
            if !is_savable_repo_path(&collateral, &inp.cwd) {
                continue;
            }
            push_unique(&mut s.ledger.edited, &collateral);
            if !is_doc_only_edit_path(&collateral) {
                s.ledger.gates.clear();
                s.ledger.last_executed_tests = 0;
            }
            for raw in &observed {
                if normalize_repo_path(raw, &inp.cwd) == collateral {
                    s.ledger
                        .note_edit_root(&collateral, edit_repo_root(raw, &inp.cwd));
                }
            }
            s.ledger
                .saved
                .retain(|sv| !path_matches_covered(&collateral, sv));
        }
    }
    if pairing::is_shell(&inp.tool)
        && !mcp_has_error
        && (is_git_commit(&inp.command) || is_git_history_write(&inp.command))
        && let Some(sha_ref) = probes.git_head.as_ref()
    {
        let mut sha = sha_ref.clone();
        if let Some(facts) = probes.commit_facts.as_ref() {
            sha.clone_from(&facts.sha);
            s.ledger.commits.retain(|c| c.sha != facts.sha);
            s.ledger.commits.push(facts.clone());
        }
        let out_low = format!("{}\n{}", inp.stdout, inp.stderr).to_ascii_lowercase();
        let is_noop_commit = out_low.contains("nothing to commit")
            || out_low.contains("nothing added to commit")
            || out_low.contains("no changes added to commit");
        let parent_matches_head_before = probes.commit_facts.as_ref().is_none_or(|facts| {
            facts.parents.is_empty()
                || facts
                    .parents
                    .iter()
                    .any(|p| p.eq_ignore_ascii_case(&s.ledger.head_before_turn))
        });
        if is_git_commit(&inp.command)
            && shell_exit_zero
            && !is_noop_commit
            && parent_matches_head_before
            && !s.ledger.head_before_turn.trim().is_empty()
            && !sha.trim().is_empty()
            && !sha.eq_ignore_ascii_case(&s.ledger.head_before_turn)
        {
            push_unique(&mut s.ledger.unreceipted, &sha);
            if let Some(root) = find_git_root_for(&inp.cwd) {
                s.ledger.commit_roots.insert(sha.clone(), root);
            }
        }
        if shell_exit_zero {
            s.ledger.head_before_turn = sha;
        }
    }
    if is_memory_write(inp) && !mcp_has_error && receipt_present(&inp.tool_response) {
        let blob = format!("{}{}", inp.tool_response, inp.tool_input);
        s.ledger.pending.clear();
        settle_receipts(&mut s.ledger, &blob);
        if !s.ledger.researched.is_empty() && memory_write_covers_research(&inp.tool_input) {
            s.ledger.researched.clear();
            s.ledger.research_saved = true;
        }
        let edited = s.ledger.edited.clone();
        let covered = extract_remember_covered_files(&inp.tool_input, &inp.cwd);
        let has_supersedes = inp
            .tool_input
            .get("supersedes")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty())
            || inp
                .tool_input
                .get("links")
                .and_then(Value::as_array)
                .is_some_and(|a| {
                    a.iter()
                        .any(|l| l.get("kind").and_then(Value::as_str) == Some("supersedes"))
                });
        if has_supersedes {
            s.ledger
                .contract_drift_files
                .retain(|p| !covered.iter().any(|(c, _)| path_matches_covered(p, c)));
        }
        for (c, repo) in &covered {
            let mut hits: Vec<&String> = edited.iter().filter(|p| *p == c).collect();
            if hits.is_empty() {
                hits = edited
                    .iter()
                    .filter(|p| path_matches_covered(p, c))
                    .collect();
                // A short name that fits several edited paths says nothing about which.
                if hits.len() > 1 {
                    hits.clear();
                }
            }
            for path in hits {
                if s.ledger.pay_edit_root(path, repo.as_deref(), &inp.cwd) {
                    push_unique(&mut s.ledger.saved, path);
                }
            }
        }
    }
    is_passing_shell_verify
}

fn is_contract_drift_edit(norm: &str, tool_input: &Value) -> bool {
    let low = norm.replace('\\', "/").to_ascii_lowercase();
    if low.contains("/migrations/")
        || low.starts_with("migrations/")
        || Path::new(&low)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("sql"))
        || low.ends_with("schema.json")
        || low.contains("openapi.")
    {
        return true;
    }
    if Path::new(&low)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("rs"))
    {
        for key in [
            "new_string",
            "ReplacementContent",
            "content",
            "Content",
            "patch",
            "diff",
        ] {
            if let Some(txt) = tool_input.get(key).and_then(Value::as_str)
                && [
                    "pub fn ",
                    "pub async fn ",
                    "pub struct ",
                    "pub enum ",
                    "pub trait ",
                ]
                .iter()
                .any(|kw| txt.contains(kw))
            {
                return true;
            }
        }
    }
    false
}

fn is_doc_only_edit_path(path: &str) -> bool {
    let low = path.replace('\\', "/").to_ascii_lowercase();
    let leaf = low.rsplit('/').next().unwrap_or(low.as_str());
    // By file name only: a `docs/` folder or a `license_` prefix can hold real code.
    if matches!(leaf, "requirements.txt" | "cmakelists.txt") {
        return false;
    }
    [".md", ".txt", ".rst", ".adoc"]
        .iter()
        .any(|ext| leaf.ends_with(ext))
        || matches!(leaf, "changelog" | "license" | "readme")
        || leaf.starts_with("license-")
}
