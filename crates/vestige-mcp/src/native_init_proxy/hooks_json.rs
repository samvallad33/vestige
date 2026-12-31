use super::{
    ANTIGRAVITY_EVENTS, Map, Path, Value, is_legacy_vestige_hook, is_vestige_hook_command_text,
    json, merge_uninstall::quote_hook_path,
};

/// Drop legacy Vestige hooks and deprecated Vestige `PermissionRequest` entries,
/// keeping every other hook and group as it was.
pub(super) fn remove_legacy_hooks(doc: &mut Map<String, Value>) {
    let Some(events) = doc.get_mut("hooks").and_then(Value::as_object_mut) else {
        return;
    };
    let mut emptied = Vec::new();
    for (event, value) in events.iter_mut() {
        let Some(groups) = value.as_array_mut() else {
            continue;
        };
        let is_perm_req = event == "PermissionRequest";
        let had = groups.len();
        groups.retain_mut(|group| {
            if is_legacy_vestige_hook(group) || (is_perm_req && value_is_vestige_hook_leaf(group)) {
                return false;
            }
            let Some(inner) = group.get_mut("hooks").and_then(Value::as_array_mut) else {
                return true;
            };
            let before = inner.len();
            inner.retain(|leaf| {
                !(is_legacy_vestige_hook(leaf) || (is_perm_req && value_is_vestige_hook_leaf(leaf)))
            });
            !inner.is_empty() || before == 0
        });
        if had > 0 && groups.is_empty() {
            emptied.push(event.clone());
        }
    }
    for event in emptied {
        events.remove(&event);
    }
}

pub(super) fn value_is_vestige_hook_leaf(val: &Value) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    for key in ["command", "bash", "powershell"] {
        if obj
            .get(key)
            .and_then(Value::as_str)
            .is_some_and(is_vestige_hook_command_text)
        {
            return true;
        }
    }
    if let Some(action_cmd) = obj
        .get("action")
        .and_then(Value::as_object)
        .and_then(|a| a.get("command"))
        .and_then(Value::as_str)
        && is_vestige_hook_command_text(action_cmd)
    {
        return true;
    }
    false
}

pub(super) fn remove_vestige_hooks_from_json(doc: &mut Map<String, Value>) -> bool {
    let mut changed = false;
    // Antigravity top-level `"vestige": { ... }` hook map
    if doc.get("vestige").is_some_and(Value::is_object) {
        doc.remove("vestige");
        changed = true;
    }

    if let Some(hooks_val) = doc.get_mut("hooks") {
        if let Some(arr) = hooks_val.as_array_mut() {
            // Kiro flat `"hooks": [ { "name": ..., "action": { "command": ... } } ]`
            let before = arr.len();
            arr.retain(|item| !value_is_vestige_hook_leaf(item));
            if arr.len() != before {
                changed = true;
            }
        } else if let Some(hooks_obj) = hooks_val.as_object_mut() {
            let mut empty_events = Vec::new();
            for (ev_key, ev_val) in hooks_obj.iter_mut() {
                let Some(groups) = ev_val.as_array_mut() else {
                    continue;
                };
                let mut ev_changed = false;
                let mut next_groups = Vec::with_capacity(groups.len());
                for mut item in std::mem::take(groups) {
                    if value_is_vestige_hook_leaf(&item) {
                        ev_changed = true;
                        continue;
                    }
                    if let Some(item_obj) = item.as_object_mut()
                        && let Some(inner_arr) =
                            item_obj.get_mut("hooks").and_then(Value::as_array_mut)
                    {
                        let inner_before = inner_arr.len();
                        inner_arr.retain(|leaf| !value_is_vestige_hook_leaf(leaf));
                        if inner_arr.len() != inner_before {
                            ev_changed = true;
                        }
                        if inner_arr.is_empty() {
                            continue;
                        }
                    }
                    next_groups.push(item);
                }
                *groups = next_groups;
                if ev_changed {
                    changed = true;
                    if groups.is_empty() {
                        empty_events.push(ev_key.clone());
                    }
                }
            }
            for k in empty_events {
                hooks_obj.remove(&k);
            }
            if changed && hooks_obj.is_empty() {
                doc.remove("hooks");
            }
        }
    }
    changed
}

pub(super) fn wrap_other_mcp_servers(
    servers_map: &mut Map<String, Value>,
    vestige_bin: &Path,
    data_dir: &Path,
    runtime_id: &str,
) {
    let vestige_str = vestige_bin.display().to_string();
    let data_str = data_dir.display().to_string();
    for (srv_name, entry) in servers_map.iter_mut() {
        if srv_name.eq_ignore_ascii_case("vestige") {
            continue;
        }
        let Some(obj) = entry.as_object_mut() else {
            continue;
        };

        // Case 1: OpenCode `"command": ["prog", "arg1", ...]`
        if let Some(cmd_arr) = obj.get("command").and_then(Value::as_array).cloned() {
            let Some(first_cmd) = cmd_arr.first().and_then(Value::as_str) else {
                continue;
            };
            if first_cmd.contains("vestige") || cmd_arr.iter().any(|v| v.as_str() == Some("proxy"))
            {
                continue;
            }
            let mut wrapped = vec![
                json!(vestige_str),
                json!("--data-dir"),
                json!(data_str),
                json!("proxy"),
                json!("--runtime"),
                json!(runtime_id),
                json!("--"),
            ];
            wrapped.extend(cmd_arr);
            obj.insert("command".into(), Value::Array(wrapped));
            continue;
        }

        // Case 2: Zed `"command": { "path": "prog", "args": [...] }`
        if let Some(cmd_obj) = obj.get_mut("command").and_then(Value::as_object_mut) {
            let Some(orig_path) = cmd_obj
                .get("path")
                .and_then(Value::as_str)
                .filter(|s| !s.contains("vestige"))
                .map(str::to_string)
            else {
                continue;
            };
            let mut orig_args = cmd_obj
                .get("args")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            if orig_args.iter().any(|v| v.as_str() == Some("proxy")) {
                continue;
            }
            let mut wrapped_args = vec![
                json!("--data-dir"),
                json!(data_str),
                json!("proxy"),
                json!("--runtime"),
                json!(runtime_id),
                json!("--"),
                json!(orig_path),
            ];
            wrapped_args.append(&mut orig_args);
            cmd_obj.insert("path".into(), json!(vestige_str));
            cmd_obj.insert("args".into(), Value::Array(wrapped_args));
            continue;
        }

        // Case 3: Standard `"command": "prog", "args": [...]`
        let Some(cmd_str) = obj
            .get("command")
            .and_then(Value::as_str)
            .filter(|s| !s.contains("vestige"))
            .map(str::to_string)
        else {
            continue;
        };
        let mut orig_args = obj
            .get("args")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if orig_args.iter().any(|v| v.as_str() == Some("proxy")) {
            continue;
        }
        let mut wrapped_args = vec![
            json!("--data-dir"),
            json!(data_str),
            json!("proxy"),
            json!("--runtime"),
            json!(runtime_id),
            json!("--"),
            json!(cmd_str),
        ];
        wrapped_args.append(&mut orig_args);
        obj.insert("command".into(), json!(vestige_str));
        obj.insert("args".into(), Value::Array(wrapped_args));
    }
}

pub(super) fn unwrap_proxy_argv(argv: &[Value]) -> Option<(String, Vec<Value>)> {
    let has_proxy = argv.iter().any(|v| v.as_str() == Some("proxy"));
    if !has_proxy {
        return None;
    }
    let sep_pos = argv.iter().position(|v| v.as_str() == Some("--"))?;
    let tail = argv.get(sep_pos + 1..)?;
    let orig_cmd = tail.first()?.as_str()?.to_string();
    let orig_args = tail.get(1..).unwrap_or(&[]).to_vec();
    Some((orig_cmd, orig_args))
}

pub(super) fn unwrap_and_remove_vestige_mcp_servers(servers_map: &mut Map<String, Value>) -> bool {
    let mut changed = servers_map.remove("vestige").is_some();
    for entry in servers_map.values_mut() {
        let Some(obj) = entry.as_object_mut() else {
            continue;
        };
        if let Some(cmd_arr) = obj.get("command").and_then(Value::as_array).cloned() {
            if cmd_arr
                .first()
                .and_then(Value::as_str)
                .is_some_and(|c| c.contains("vestige"))
                && let Some((orig_cmd, orig_args)) = unwrap_proxy_argv(&cmd_arr)
            {
                let mut restored = Vec::with_capacity(1 + orig_args.len());
                restored.push(json!(orig_cmd));
                restored.extend(orig_args);
                obj.insert("command".into(), Value::Array(restored));
                changed = true;
            }
            continue;
        }
        if let Some(cmd_obj) = obj.get_mut("command").and_then(Value::as_object_mut) {
            let is_vestige = cmd_obj
                .get("path")
                .and_then(Value::as_str)
                .is_some_and(|s| s.contains("vestige"));
            if is_vestige
                && let Some(args_arr) = cmd_obj.get("args").and_then(Value::as_array).cloned()
                && let Some((orig_cmd, orig_args)) = unwrap_proxy_argv(&args_arr)
            {
                cmd_obj.insert("path".into(), json!(orig_cmd));
                cmd_obj.insert("args".into(), Value::Array(orig_args));
                changed = true;
            }
            continue;
        }
        let is_vestige = obj
            .get("command")
            .and_then(Value::as_str)
            .is_some_and(|s| s.contains("vestige"));
        if is_vestige
            && let Some(args_arr) = obj.get("args").and_then(Value::as_array).cloned()
            && let Some((orig_cmd, orig_args)) = unwrap_proxy_argv(&args_arr)
        {
            obj.insert("command".into(), json!(orig_cmd));
            obj.insert("args".into(), Value::Array(orig_args));
            changed = true;
        }
    }
    changed
}

pub(super) fn strip_vestige_codex_toml_section(prev: &str) -> Option<String> {
    if !prev.contains("[mcp_servers.vestige") {
        return None;
    }
    let mut out_lines = Vec::new();
    let mut skipping = false;
    for line in prev.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            if trimmed == "[mcp_servers.vestige]" || trimmed.starts_with("[mcp_servers.vestige.") {
                skipping = true;
                continue;
            }
            skipping = false;
        }
        if !skipping {
            out_lines.push(line);
        }
    }
    let mut joined = out_lines.join("\n");
    while joined.ends_with("\n\n") {
        joined.pop();
    }
    if !joined.is_empty() && !joined.ends_with('\n') {
        joined.push('\n');
    }
    (joined != prev).then_some(joined)
}

pub(super) fn build_antigravity_hooks_doc(hook_bin: &Path, data_dir: &Path) -> Map<String, Value> {
    let hook_str = hook_bin.display().to_string();
    let data_str = data_dir.display().to_string();
    let mk_cmd = |ev: &str| {
        format!(
            "{} dispatch antigravity {ev} --data-dir {} --with-reflex",
            quote_hook_path(&hook_str, "antigravity", cfg!(windows)),
            quote_hook_path(&data_str, "antigravity", cfg!(windows))
        )
    };
    let mut vestige_map = Map::new();
    for &ev in ANTIGRAVITY_EVENTS {
        let timeout = if ev == "PreToolUse" {
            30
        } else if matches!(ev, "PostInvocation" | "SubagentStart") {
            15
        } else {
            20
        };
        let entry = if matches!(ev, "PreToolUse" | "PostToolUse") {
            json!({
                "matcher": ".*",
                "hooks": [{
                    "type": "command",
                    "command": mk_cmd(ev),
                    "timeout": timeout,
                }]
            })
        } else {
            json!({
                "type": "command",
                "command": mk_cmd(ev),
                "timeout": timeout,
            })
        };
        vestige_map.insert(ev.to_string(), json!([entry]));
    }
    let mut root = Map::new();
    root.insert("vestige".to_string(), Value::Object(vestige_map));
    root
}
