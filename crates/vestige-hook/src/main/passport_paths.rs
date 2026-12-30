use super::{
    EvalReq, Path, Utc, Value, env_non_empty, fs, is_exact_native_read_tool, is_shell_tool,
    is_strictly_readonly_shell_in_cwd, is_vestige_readonly_mcp_tool, json,
};

pub(super) fn is_mutating_hook_tool(tool_name: &str, cmd: Option<&str>, cwd: Option<&str>) -> bool {
    let raw = tool_name.trim();
    if raw.is_empty() {
        return true;
    }
    if is_exact_native_read_tool(raw) || is_vestige_readonly_mcp_tool(raw) {
        return false;
    }
    if is_shell_tool(raw) {
        return !cmd.is_some_and(|c| {
            !c.trim().is_empty() && is_strictly_readonly_shell_in_cwd(c, cwd, None)
        });
    }
    true
}

pub(super) fn load_persisted_passport_for_agent(
    data_dir: &Path,
    parent_session: &str,
    agent_id: &str,
) -> Result<Option<vestige_hook::passport::SubagentPassport>, String> {
    let rt_path = data_dir.join("reflex/kernel-runtime.json");
    let raw = match fs::read_to_string(&rt_path) {
        Ok(r) => r,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("read {} failed: {err}", rt_path.display())),
    };
    let val: Value = serde_json::from_str(&raw)
        .map_err(|err| format!("corrupt {}: {err}", rt_path.display()))?;
    let Some(passports) = val.get("passports").and_then(Value::as_object) else {
        return Ok(None);
    };
    if !parent_session.is_empty()
        && let Some(entry) = passports.get(&format!("{parent_session}::{agent_id}"))
    {
        let p = serde_json::from_value(entry.clone()).map_err(|err| {
            format!("corrupt session passport `{parent_session}::{agent_id}`: {err}")
        })?;
        return Ok(Some(p));
    }
    match passports.get(agent_id) {
        Some(entry) => {
            let p: vestige_hook::passport::SubagentPassport = serde_json::from_value(entry.clone())
                .map_err(|err| format!("corrupt passport `{agent_id}`: {err}"))?;
            if !parent_session.is_empty() && p.parent_session_id != parent_session {
                return Ok(None);
            }
            Ok(Some(p))
        }
        None => Ok(None),
    }
}

pub(super) fn verify_hook_subagent_passport(req: &EvalReq, data_dir: &Path) -> Option<String> {
    let env_token = env_non_empty(vestige_hook::passport::PASSPORT_ENV_VAR);
    let passport = if let Some(raw_tok) = req.passport_token.as_ref().or(env_token.as_ref()) {
        match vestige_hook::passport::SubagentPassport::decode_token(raw_tok) {
            Ok(p) => p,
            Err(code) => {
                return Some(format!(
                    "SubagentPassport token rejected fail-closed ({code})."
                ));
            }
        }
    } else {
        let agent_id = req.agent_id.as_deref().filter(|s| !s.trim().is_empty())?;
        match load_persisted_passport_for_agent(data_dir, &req.session_id, agent_id) {
            Ok(Some(p)) => p,
            Ok(None) => {
                return Some(format!(
                    "Unregistered subagent `{agent_id}` has no issued SubagentPassport (fail-closed)."
                ));
            }
            Err(err) => {
                return Some(format!("SubagentPassport lookup failed closed ({err})."));
            }
        }
    };

    let secret = match vestige_hook::passport::try_derive_store_passport_secret(data_dir) {
        Ok(s) => s,
        Err(err) => {
            return Some(format!(
                "SubagentPassport root key unavailable fail-closed ({err})."
            ));
        }
    };
    let ctx = vestige_hook::passport::CapabilityContext {
        tool_name: req.tool_name.clone(),
        target_path: req.file_path.clone(),
        p2p_namespace: req
            .tool_input
            .get("scope")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        now_ms: Utc::now().timestamp_millis().max(0).cast_unsigned(),
        is_mutation: is_mutating_hook_tool(
            &req.tool_name,
            req.command.as_deref(),
            req.cwd.as_deref(),
        ),
    };
    // Enforce live revocation ledger even when bearer token was supplied via env or stdin!
    passport
        .verify_with_revocation(
            data_dir,
            &secret,
            &ctx,
            req.cwd.as_deref().map(Path::new),
            &req.extra_paths,
        )
        .err()
        .map(|code| {
            format!(
                "SubagentPassport `{}` denied `{}`: {code}",
                passport.passport_id, req.tool_name
            )
        })
}

pub(super) fn push_unique_path(out: &mut Vec<String>, raw: &str) {
    let trimmed = raw.trim().trim_matches(['"', '\'']);
    if !trimmed.is_empty() && trimmed != "/dev/null" && !out.iter().any(|e| e == trimmed) {
        out.push(trimmed.to_string());
    }
}

pub(super) fn strip_ab(s: &str) -> &str {
    s.strip_prefix("a/")
        .or_else(|| s.strip_prefix("b/"))
        .unwrap_or(s)
}

pub(super) fn extract_patch_paths(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        for prefix in [
            "*** Update File:",
            "*** Add File:",
            "*** Delete File:",
            "*** Move to:",
        ] {
            if let Some(rest) = line.strip_prefix(prefix) {
                push_unique_path(&mut out, rest);
            }
        }
        if let Some(rest) = line
            .strip_prefix("+++ ")
            .or_else(|| line.strip_prefix("--- "))
        {
            let head = rest
                .split('\t')
                .next()
                .unwrap_or(rest)
                .trim()
                .trim_matches(['"', '\'']);
            push_unique_path(&mut out, strip_ab(head));
        } else if let Some(rest) = line.strip_prefix("diff --git ") {
            for tok in rest.split_whitespace().take(2) {
                push_unique_path(&mut out, strip_ab(tok.trim_matches(['"', '\''])));
            }
        }
    }
    out
}

pub(super) fn extract_extra_paths(input: &Value, primary: Option<&str>) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(nb) = input.get("notebook_path").and_then(Value::as_str) {
        push_unique_path(&mut out, nb);
    }
    for key in ["paths", "files", "targets", "edits", "ReplacementChunks"] {
        if let Some(arr) = input.get(key).and_then(Value::as_array) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    push_unique_path(&mut out, s);
                } else if let Some(s) = json_val(
                    item,
                    &[
                        "file_path",
                        "path",
                        "Path",
                        "target_file",
                        "TargetFile",
                        "filePath",
                        "file",
                    ],
                )
                .and_then(Value::as_str)
                {
                    push_unique_path(&mut out, s);
                }
            }
        }
    }
    for patch_key in ["patch", "diff", "new_string", "input", "command"] {
        if let Some(text) = input.get(patch_key).and_then(Value::as_str)
            && (text.contains("*** ") || text.contains("diff --git ") || text.contains("+++ "))
        {
            for p in extract_patch_paths(text) {
                push_unique_path(&mut out, &p);
            }
        }
    }
    if let Some(prim) = primary {
        out.retain(|p| p != prim);
    }
    out
}

pub(super) fn parse_json_or_object(val: Value) -> Value {
    match val {
        Value::String(s) => match serde_json::from_str::<Value>(&s) {
            Ok(v @ Value::Object(_)) => v,
            _ if s.contains("*** ") || s.contains("diff --git ") || s.contains("+++ ") => {
                json!({ "patch": s })
            }
            _ => json!({ "__vestige_unreadable_input__": true }),
        },
        Value::Object(_) | Value::Null => val,
        _ => json!({ "__vestige_unreadable_input__": true }),
    }
}

pub(super) fn json_val<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a Value> {
    keys.iter().find_map(|k| {
        if k.starts_with('/') {
            v.pointer(k)
        } else {
            v.get(*k)
        }
    })
}

pub(super) fn json_str<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a str> {
    json_val(v, keys).and_then(Value::as_str)
}

pub(super) fn extract_primary_path_val(input: &Value) -> Option<&Value> {
    let Value::Object(map) = input else {
        return None;
    };
    for key in [
        "file_path",
        "path",
        "Path",
        "TargetFile",
        "filePath",
        "target_file",
        "AbsolutePath",
        "FilePath",
        "File",
        "notebook_path",
        "SearchPath",
        "search_path",
        "SearchDirectory",
        "search_directory",
        "DirectoryPath",
        "directory_path",
        "root",
        "glob",
        "Uri",
        "uri",
    ] {
        if let Some(v) = map.get(key) {
            return Some(v);
        }
    }
    None
}
