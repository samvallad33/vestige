use super::{
    EvalReq, EvalVerdict, GateReceipt, HashMap, HookMode, Path, append_receipt_logged,
    base_exe_name, compute_action_digest, decode_ps_encoded_command, env_non_empty, evaluate_gate,
    fs, has_drive_prefix, is_ps_encoded_flag, is_strictly_readonly_shell_in_cwd, operator_home_dir,
    split_top_level_segments_with_ops, strip_shell_wrappers, today_receipts_path,
    tokenize_shell_segment, try_consume_single_use_permit,
};

pub(super) fn eval_with_permit_and_receipt(
    req: &EvalReq,
    write_receipt: bool,
    mode: HookMode,
) -> (EvalVerdict, Option<GateReceipt>) {
    let mut verdict = evaluate_gate(req);
    let mut decision_override = None;
    let mut via_override = None;
    if verdict.deny {
        let op_home = operator_home_dir();
        let ad = compute_action_digest(req);
        if try_consume_single_use_permit(&op_home, req.data_dir.as_deref(), &ad) {
            verdict.deny = false;
            verdict.reason = "Authorized by single-use owner permit.".into();
            decision_override = Some("ALLOW");
        } else if mode == HookMode::Shadow {
            decision_override = Some("SHADOW_STOP");
            via_override = Some("shadow");
        }
    } else if mode == HookMode::Shadow {
        decision_override = Some("PASS");
        via_override = Some("shadow");
    }
    let receipt = write_receipt
        .then(|| {
            append_receipt_logged(
                &today_receipts_path(&operator_home_dir()),
                req,
                &verdict,
                decision_override,
                via_override,
            )
        })
        .flatten();
    if write_receipt && receipt.is_none() && !verdict.deny && !is_fail_closed_exempt_read(req) {
        verdict = EvalVerdict {
            deny: true,
            rule_id: Some("OP-RECEIPT-FAIL".into()),
            owasp_asi: Some("ASI09".into()),
            reason: "Operator receipt could not be written; mutating call blocked fail-closed."
                .into(),
            latency_us: verdict.latency_us,
        };
    }
    (verdict, receipt)
}

pub(super) fn is_vestige_readonly_mcp_tool(tool: &str) -> bool {
    matches!(
        tool.trim().to_ascii_lowercase().as_str(),
        "recall"
            | "causal_walk"
            | "mcp__vestige__recall"
            | "mcp__vestige__causal_walk"
            | "mcp__vestige_vestige__recall"
            | "mcp__vestige_vestige__causal_walk"
            | "mcp__vestige-mcp__recall"
            | "mcp__vestige-mcp__causal_walk"
    )
}

pub(super) fn is_exact_native_read_tool(tool: &str) -> bool {
    let raw = tool.trim().to_ascii_lowercase();
    if raw.starts_with("mcp__") {
        return false;
    }
    matches!(
        raw.as_str(),
        "read"
            | "read_file"
            | "read_files"
            | "read_many_files"
            | "view"
            | "view_file"
            | "view_file_outline"
            | "view_code_item"
            | "cat"
            | "grep"
            | "grep_search"
            | "ripgrep"
            | "search"
            | "search_files"
            | "find_in_files"
            | "glob"
            | "find_by_name"
            | "list_dir"
            | "list_files"
            | "list_code_definition_names"
            | "ls"
    )
}

pub(super) fn is_nonmutating_status_or_research_tool(tool: &str) -> bool {
    let raw = tool.trim().to_ascii_lowercase();
    if raw.starts_with("mcp__") {
        return false;
    }
    matches!(
        raw.as_str(),
        "search_web"
            | "web_search"
            | "websearch"
            | "fetch_url"
            | "webfetch"
            | "google_web_search"
            | "read_url_content"
            | "update_focus"
            | "command_status"
    )
}

pub(super) fn is_fail_closed_exempt_read(req: &EvalReq) -> bool {
    let raw_tool = req.tool_name.trim();
    if raw_tool.is_empty() {
        return false;
    }
    if is_exact_native_read_tool(raw_tool)
        || is_nonmutating_status_or_research_tool(raw_tool)
        || is_vestige_readonly_mcp_tool(raw_tool)
    {
        return true;
    }
    if raw_tool.to_ascii_lowercase().starts_with("mcp__") {
        return false;
    }
    is_shell_tool(raw_tool)
        && req.command.as_deref().is_some_and(|c| {
            !c.trim().is_empty()
                && is_strictly_readonly_shell_in_cwd(c, req.cwd.as_deref(), req.data_dir.as_deref())
        })
}

pub(super) fn strip_mcp_prefix(tool: &str) -> &str {
    let trimmed = tool.trim();
    if trimmed
        .as_bytes()
        .get(..5)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"mcp__"))
        && let Some((_, leaf)) = trimmed.get(5..).and_then(|r| r.split_once("__"))
    {
        return leaf;
    }
    trimmed
}

pub(super) fn is_shell_tool(tool: &str) -> bool {
    vestige_hook::rules::is_shell_tool_name(tool)
}

pub(super) fn is_read_tool(tool: &str) -> bool {
    let low = strip_mcp_prefix(tool).to_ascii_lowercase();
    matches!(
        low.as_str(),
        "browser_snapshot"
            | "browser_screenshot"
            | "browser_get_url"
            | "browser_console_logs"
            | "browser_get_text"
    ) || matches!(
        low.as_str(),
        "read"
            | "read_file"
            | "read_files"
            | "read_many_files"
            | "read_resource"
            | "list_resources"
            | "list_code_definition_names"
            | "list"
            | "view"
            | "view_file"
            | "view_file_outline"
            | "view_code_item"
            | "cat"
            | "grep"
            | "grep_search"
            | "ripgrep"
            | "search"
            | "search_files"
            | "find_in_files"
            | "glob"
            | "find_by_name"
            | "list_dir"
            | "list_files"
            | "websearch"
            | "webfetch"
            | "search_web"
            | "web_search"
            | "read_url_content"
            | "fetch_url"
            | "google_web_search"
    )
}

pub(super) fn is_write_tool(tool: &str) -> bool {
    matches!(
        strip_mcp_prefix(tool).to_ascii_lowercase().as_str(),
        "write"
            | "edit"
            | "multiedit"
            | "multi_edit"
            | "notebookedit"
            | "notebook_edit"
            | "apply_patch"
            | "apply_diff"
            | "str_replace_editor"
            | "create"
            | "create_file"
            | "edit_file"
            | "editfile"
            | "write_file"
            | "writefile"
            | "write_to_file"
            | "replace"
            | "replace_in_file"
            | "search_and_replace"
            | "insert_content"
            | "replace_file_content"
            | "multi_replace_file_content"
            | "fs_write"
            | "fswrite"
    )
}

pub(super) fn strip_windows_verbatim_prefix(path: &str) -> String {
    if let Some(stripped) = path
        .strip_prefix("//?/UNC/")
        .or_else(|| path.strip_prefix("//?/unc/"))
    {
        return format!("//{stripped}");
    }
    if let Some(stripped) = path.strip_prefix("//?/") {
        return stripped.to_string();
    }
    path.to_string()
}

pub(super) fn lexical_normalize_path(raw: &str, cwd: Option<&str>) -> String {
    let mut trimmed = strip_windows_verbatim_prefix(&raw.trim().replace('\\', "/"));
    if (trimmed == "~" || trimmed.starts_with("~/"))
        && let Some(home) = env_non_empty("HOME").or_else(|| env_non_empty("USERPROFILE"))
    {
        let h = strip_windows_verbatim_prefix(&home.trim().replace('\\', "/"));
        trimmed = if let Some(rest) = trimmed.strip_prefix("~/") {
            format!("{}/{rest}", h.trim_end_matches('/'))
        } else {
            h
        };
    }
    let combined = if trimmed.starts_with(['/', '~']) || has_drive_prefix(&trimmed) {
        trimmed
    } else if let Some(base) = cwd.filter(|c| !c.trim().is_empty()) {
        let base_norm = strip_windows_verbatim_prefix(&base.trim().replace('\\', "/"));
        format!("{base_norm}/{trimmed}")
    } else {
        trimmed
    };
    let leading_slash = combined.starts_with('/');
    let has_drive = has_drive_prefix(&combined);
    let mut parts: Vec<&str> = Vec::new();
    for seg in combined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.len() > usize::from(has_drive) && parts.last().copied() != Some("..") {
                    parts.pop();
                } else if !leading_slash && !has_drive {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    let lex = if leading_slash {
        format!("/{}", parts.join("/"))
    } else {
        parts.join("/")
    };
    if (!cfg!(windows) && leading_slash) || has_drive {
        let mut cur = std::path::PathBuf::from(&lex);
        for _ in 0..16 {
            let Ok(meta) = fs::symlink_metadata(&cur) else {
                break;
            };
            if !meta.file_type().is_symlink() {
                break;
            }
            let Ok(target) = fs::read_link(&cur) else {
                break;
            };
            cur = if target.is_absolute() {
                target
            } else {
                cur.parent()
                    .map_or_else(|| target.clone(), |p| p.join(&target))
            };
        }
        let mut probe: &Path = &cur;
        let mut suffix = Vec::new();
        while !probe.exists() {
            if let Ok(meta) = fs::symlink_metadata(probe)
                && meta.file_type().is_symlink()
                && let Ok(target) = fs::read_link(probe)
            {
                let resolved = if target.is_absolute() {
                    target
                } else {
                    probe
                        .parent()
                        .map_or_else(|| target.clone(), |p| p.join(&target))
                };
                let mut rebuilt = resolved;
                for comp in suffix.into_iter().rev() {
                    rebuilt.push(comp);
                }
                return strip_windows_verbatim_prefix(
                    &rebuilt.to_string_lossy().replace('\\', "/"),
                );
            }
            let (Some(name), Some(parent)) = (probe.file_name(), probe.parent()) else {
                break;
            };
            suffix.push(name);
            probe = parent;
        }
        if probe.exists()
            && let Ok(mut canon) = fs::canonicalize(probe)
        {
            for comp in suffix.into_iter().rev() {
                canon.push(comp);
            }
            return strip_windows_verbatim_prefix(&canon.to_string_lossy().replace('\\', "/"));
        }
        return strip_windows_verbatim_prefix(&cur.to_string_lossy().replace('\\', "/"));
    }
    lex
}

pub(super) fn strip_ntfs_ads_and_trailing_dots(norm: &str) -> String {
    let parts: Vec<&str> = norm.split('/').collect();
    let last_idx = parts.len().saturating_sub(1);
    parts
        .into_iter()
        .enumerate()
        .map(|(idx, seg)| {
            if seg == "." || seg == ".." || (idx == 0 && seg.len() == 2 && seg.ends_with(':')) {
                return seg;
            }
            let no_ads = if idx == last_idx && !seg.starts_with("$env:") {
                seg.split(':').next().unwrap_or(seg)
            } else {
                seg
            };
            no_ads.trim_end_matches(['.', ' '])
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// Quote-aware, post-comment PowerShell `-EncodedCommand` expander (`FP-28`):
/// - Runs strictly AFTER comment stripping and heredoc consumption.
/// - Resolves same-script `$var = "..."` bindings instead of failing closed on comments or unbound runtime `$var`!
pub(super) fn expand_ps_encoded_commands(
    stripped_cmd: &str,
) -> Result<Option<String>, &'static str> {
    let mut var_bindings: HashMap<String, String> = HashMap::new();
    let mut decoded_parts = Vec::new();

    for (seg, _) in split_top_level_segments_with_ops(stripped_cmd) {
        let raw_toks = tokenize_shell_segment(&seg);
        // Track same-script variable assignments `$b64 = "..."` or `b64="..."`.
        if let Some(first) = raw_toks.first() {
            if let Some((lhs, rhs)) = first.split_once('=') {
                let var_name = lhs.trim().trim_start_matches('$').to_string();
                if !var_name.is_empty() {
                    var_bindings.insert(var_name, rhs.trim().to_string());
                }
            } else if first.starts_with('$')
                && raw_toks.get(1).map(String::as_str) == Some("=")
                && let Some(val) = raw_toks.get(2)
            {
                let var_name = first.trim_start_matches('$').to_string();
                if !var_name.is_empty() {
                    var_bindings.insert(var_name, val.clone());
                }
            }
        }

        let toks = strip_shell_wrappers(&raw_toks);
        if !toks
            .first()
            .is_some_and(|f| matches!(base_exe_name(f).as_str(), "pwsh" | "powershell"))
        {
            continue;
        }
        for idx in 1..toks.len() {
            let Some(tok) = toks.get(idx) else {
                break;
            };
            let (flag_head, attached_val) = tok
                .split_once([':', '='])
                .map_or((tok.as_str(), None), |(h, v)| (h, Some(v)));
            if !is_ps_encoded_flag(&flag_head.to_ascii_lowercase()) {
                continue;
            }
            let Some(raw_payload) = attached_val.or_else(|| toks.get(idx + 1).map(String::as_str))
            else {
                return Err("Missing PowerShell -EncodedCommand payload is blocked (fail-closed).");
            };
            let resolved_payload = if let Some(var_ref) = raw_payload.strip_prefix('$') {
                let clean_var = var_ref.trim_matches(['{', '}']);
                if let Some(bound) = var_bindings.get(clean_var) {
                    bound.as_str()
                } else {
                    // Runtime variable not statically bound in script — do not fail closed!
                    break;
                }
            } else {
                raw_payload
            };
            let Some(decoded) = decode_ps_encoded_command(resolved_payload) else {
                return Err(
                    "Unparseable PowerShell -EncodedCommand payload is blocked (fail-closed).",
                );
            };
            decoded_parts.push(decoded);
            break;
        }
    }
    Ok(
        (!decoded_parts.is_empty())
            .then(|| format!("{stripped_cmd}\n{}", decoded_parts.join("\n"))),
    )
}
