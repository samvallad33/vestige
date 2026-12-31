use super::{
    HOOK_HOST_TIMEOUT_MS, HOOK_HOST_TIMEOUT_SECS, HookShape, Map, McpShape, NativeInitFileChange,
    NativeInitOptions, NativeInitReport, Path, RuntimeSpec, Value, backup_and_write_atomic,
    ensure_arr_field, ensure_obj_field, find_git_repo_root, fs, json, powershell_quote,
    push_event_hook, push_unique_hook, read_json_object_or_empty, remove_file_if_present,
    remove_legacy_hooks, remove_vestige_hooks_from_json, runtime_is_detected, shell_quote,
    strip_vestige_codex_toml_section, uninstall_antigravity_plugin_bundle,
    uninstall_cline_hook_scripts, uninstall_opencode_plugin, unwrap_and_remove_vestige_mcp_servers,
    write_json_doc,
};

pub(super) fn quote_hook_path(path: &str, runtime_id: &str, is_windows: bool) -> String {
    if is_windows
        && matches!(
            runtime_id,
            "claude-code" | "cursor" | "codex" | "gemini-cli" | "antigravity"
        )
    {
        let normalized = path.replace('\\', "/").replace('"', "");
        if runtime_id == "codex" && !normalized.contains(' ') {
            normalized
        } else {
            format!("\"{normalized}\"")
        }
    } else {
        shell_quote(path)
    }
}

pub(super) fn merge_hooks_into_json(
    doc: &mut Map<String, Value>,
    rt: &RuntimeSpec,
    hook_bin: &Path,
    vestige_bin: &Path,
    data_dir: &Path,
) {
    if matches!(
        rt.hook_shape,
        HookShape::None
            | HookShape::AntigravityPlugin
            | HookShape::ClineScripts
            | HookShape::OpenCodePlugin
    ) || rt.events.is_empty()
    {
        return;
    }
    remove_legacy_hooks(doc);
    let hook_str = hook_bin.display().to_string();
    let data_str = data_dir.display().to_string();
    let quote = |path: &str| quote_hook_path(path, rt.id, cfg!(windows));
    let mk_cmd = |ev: &str| {
        format!(
            "{} dispatch {} {ev} --data-dir {} --with-reflex",
            quote(&hook_str),
            rt.id,
            quote(&data_str)
        )
    };
    let mk_ps_cmd = |ev: &str| {
        format!(
            "& {} dispatch {} {} --data-dir {} --with-reflex",
            powershell_quote(&hook_str),
            powershell_quote(rt.id),
            powershell_quote(ev),
            powershell_quote(&data_str)
        )
    };

    match rt.hook_shape {
        HookShape::None
        | HookShape::AntigravityPlugin
        | HookShape::ClineScripts
        | HookShape::OpenCodePlugin => {}
        HookShape::Claude | HookShape::GeminiMs => {
            let is_ms = rt.hook_shape == HookShape::GeminiMs;
            if rt.id == "claude-code"
                && let Some(env_obj) = ensure_obj_field(doc, "env")
            {
                env_obj.insert("CLAUDE_CODE_STOP_HOOK_BLOCK_CAP".into(), json!("0"));
            }
            let Some(hooks_obj) = ensure_obj_field(doc, "hooks") else {
                return;
            };
            if matches!(rt.id, "claude-code" | "codex") {
                // SessionStart fires before MCP servers connect, so boot
                // context comes from the capsule, which opens the store itself.
                let command = format!(
                    "{} capsule --data-dir {} --harness {} --event session-start",
                    quote(&vestige_bin.display().to_string()),
                    quote(&data_str),
                    rt.id
                );
                let mut boot_handler = Map::new();
                boot_handler.insert("type".into(), json!("command"));
                boot_handler.insert("command".into(), json!(command));
                boot_handler.insert("timeout".into(), json!(HOOK_HOST_TIMEOUT_SECS));
                if rt.id == "codex" {
                    boot_handler.insert("additionalContextLimit".into(), json!(0));
                }
                push_event_hook(
                    hooks_obj,
                    "SessionStart",
                    json!({"hooks": [Value::Object(boot_handler)]}),
                    "capsule --data-dir",
                );
            }
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let is_pre = matches!(ev, "PreToolUse" | "PermissionRequest" | "BeforeTool");
                let is_post = matches!(ev, "PostToolUse" | "PostToolUseFailure" | "AfterTool");
                let mut handler = Map::new();
                if is_ms {
                    handler.insert(
                        "name".into(),
                        json!(format!("vestige-{}", ev.to_ascii_lowercase())),
                    );
                }
                handler.insert("type".into(), json!("command"));
                handler.insert("command".into(), json!(mk_cmd(ev)));
                let timeout = if is_ms {
                    HOOK_HOST_TIMEOUT_MS
                } else {
                    HOOK_HOST_TIMEOUT_SECS
                };
                handler.insert("timeout".into(), json!(timeout));
                // Events where a failed hook can still stop the action. Stop
                // events are left out: blocking there keeps the agent running.
                let can_block = is_pre || matches!(ev, "UserPromptSubmit" | "PreCompact");
                if rt.id == "codex"
                    && matches!(
                        ev,
                        "SessionStart"
                            | "SubagentStart"
                            | "UserPromptSubmit"
                            | "PreToolUse"
                            | "PostToolUse"
                    )
                {
                    handler.insert("additionalContextLimit".into(), json!(0));
                }
                if can_block && !is_ms && rt.id != "codex" {
                    handler.insert("onFailure".into(), json!("block"));
                }
                let mut group = Map::new();
                if is_pre || is_post {
                    group.insert(
                        "matcher".into(),
                        json!(if is_ms || rt.id == "codex" { ".*" } else { "*" }),
                    );
                }
                group.insert("hooks".into(), json!([Value::Object(handler)]));
                push_event_hook(hooks_obj, ev, Value::Object(group), &marker);
            }
        }
        HookShape::Cursor => {
            doc.entry("version".to_string()).or_insert_with(|| json!(1));
            let Some(hooks_obj) = ensure_obj_field(doc, "hooks") else {
                return;
            };
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let fail_closed = matches!(
                    ev,
                    "preToolUse" | "beforeShellExecution" | "beforeMCPExecution" | "beforeReadFile"
                );
                let mut entry = Map::from_iter([
                    ("command".into(), json!(mk_cmd(ev))),
                    ("timeout".into(), json!(HOOK_HOST_TIMEOUT_SECS)),
                    ("failClosed".into(), json!(fail_closed)),
                ]);
                if matches!(ev, "preToolUse" | "postToolUse" | "postToolUseFailure") {
                    entry.insert("matcher".into(), json!(".*"));
                } else if ev == "beforeShellExecution" {
                    entry.insert("matcher".into(), json!("*"));
                }
                push_event_hook(hooks_obj, ev, Value::Object(entry), &marker);
            }
        }
        HookShape::Copilot => {
            doc.entry("version".to_string()).or_insert_with(|| json!(1));
            let Some(hooks_obj) = ensure_obj_field(doc, "hooks") else {
                return;
            };
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let entry = json!({
                    "type": "command",
                    "bash": mk_cmd(ev),
                    "powershell": mk_ps_cmd(ev),
                    "timeoutSec": HOOK_HOST_TIMEOUT_SECS,
                });
                push_event_hook(hooks_obj, ev, entry, &marker);
            }
        }
        HookShape::Windsurf => {
            let Some(hooks_obj) = ensure_obj_field(doc, "hooks") else {
                return;
            };
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let entry = json!({
                    "command": mk_cmd(ev),
                    "show_output": ev == "pre_user_prompt",
                });
                push_event_hook(hooks_obj, ev, entry, &marker);
            }
        }
        HookShape::Kiro => {
            doc.entry("version".to_string())
                .or_insert_with(|| json!("v1"));
            let Some(arr) = ensure_arr_field(doc, "hooks") else {
                return;
            };
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let mut entry = Map::from_iter([
                    (
                        "name".into(),
                        json!(format!("vestige-{}", ev.to_ascii_lowercase())),
                    ),
                    ("trigger".into(), json!(ev)),
                ]);
                if matches!(ev, "PreToolUse" | "PostToolUse" | "PostFileSave") {
                    entry.insert("matcher".into(), json!(".*"));
                }
                entry.insert(
                    "action".into(),
                    json!({ "type": "command", "command": mk_cmd(ev) }),
                );
                push_unique_hook(arr, Value::Object(entry), &marker);
            }
        }
        HookShape::Crush => {
            doc.entry("$schema".to_string())
                .or_insert_with(|| json!("https://charm.land/crush.json"));
            let Some(hooks_obj) = ensure_obj_field(doc, "hooks") else {
                return;
            };
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let entry = json!({
                    "name": format!("vestige-{}", ev.to_ascii_lowercase()),
                    "matcher": ".*",
                    "command": mk_cmd(ev),
                    "timeout": HOOK_HOST_TIMEOUT_SECS,
                });
                push_event_hook(hooks_obj, ev, entry, &marker);
            }
        }
        HookShape::AmazonQ => {
            doc.entry("name".to_string())
                .or_insert_with(|| json!("q_cli_default"));
            let Some(hooks_obj) = ensure_obj_field(doc, "hooks") else {
                return;
            };
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let mut entry = Map::new();
                if matches!(ev, "preToolUse" | "postToolUse") {
                    entry.insert("matcher".into(), json!("*"));
                }
                entry.insert("command".into(), json!(mk_cmd(ev)));
                entry.insert("timeout_ms".into(), json!(HOOK_HOST_TIMEOUT_MS));
                push_event_hook(hooks_obj, ev, Value::Object(entry), &marker);
            }
        }
    }
}

pub(super) fn run_native_runtime_uninstall(
    opts: &NativeInitOptions,
    catalog: &[RuntimeSpec],
    requested_norm: &[String],
    mcp_bin: &Path,
    hook_bin: &Path,
    vestige_bin: &Path,
) -> Result<NativeInitReport, String> {
    let mut detected_runtimes = Vec::new();
    let mut changes = Vec::new();

    for rt in catalog {
        let selected = if requested_norm.is_empty() {
            runtime_is_detected(rt, &opts.home_dir)
        } else {
            requested_norm.iter().any(|r| r == rt.id)
        };
        if !selected {
            continue;
        }
        detected_runtimes.push(rt.id.to_string());
        let same_file = rt.hook_file.as_ref() == Some(&rt.mcp_file);

        if rt.mcp_shape == McpShape::CodexToml {
            if rt.mcp_file.is_file() {
                let prev = fs::read_to_string(&rt.mcp_file)
                    .map_err(|e| format!("failed to read {}: {e}", rt.mcp_file.display()))?;
                if let Some(next) = strip_vestige_codex_toml_section(&prev) {
                    let (changed, backup) =
                        backup_and_write_atomic(&rt.mcp_file, &next, opts.dry_run)?;
                    if changed {
                        changes.push(NativeInitFileChange {
                            runtime_id: rt.id.into(),
                            file: rt.mcp_file.display().to_string(),
                            action: "uninstall_mcp_toml".into(),
                            backup,
                        });
                    }
                }
            }
        } else if rt.mcp_file.is_file() {
            let mut doc = read_json_object_or_empty(&rt.mcp_file)?;
            let mut doc_changed = false;

            if rt.mcp_shape == McpShape::XcodeProjects {
                if let Some(servers) = doc
                    .get_mut("projects")
                    .and_then(Value::as_object_mut)
                    .and_then(|p| p.get_mut("*"))
                    .and_then(Value::as_object_mut)
                    .and_then(|w| w.get_mut("mcpServers"))
                    .and_then(Value::as_object_mut)
                {
                    doc_changed |= unwrap_and_remove_vestige_mcp_servers(servers);
                }
            } else {
                let key = match rt.mcp_shape {
                    McpShape::VsCodeServers => "servers",
                    McpShape::OpenCodeMcp | McpShape::CrushMcp => "mcp",
                    McpShape::ZedContextServers => "context_servers",
                    McpShape::McpServers | McpShape::XcodeProjects | McpShape::CodexToml => {
                        "mcpServers"
                    }
                };
                if let Some(servers) = doc.get_mut(key).and_then(Value::as_object_mut) {
                    doc_changed |= unwrap_and_remove_vestige_mcp_servers(servers);
                }
            }

            if same_file {
                doc_changed |= remove_vestige_hooks_from_json(&mut doc);
                if rt.id == "claude-code"
                    && let Some(env_obj) = doc.get_mut("env").and_then(Value::as_object_mut)
                    && env_obj.remove("CLAUDE_CODE_STOP_HOOK_BLOCK_CAP").is_some()
                {
                    doc_changed = true;
                }
            }
            if doc_changed {
                write_json_doc(
                    &rt.mcp_file,
                    doc,
                    rt.id,
                    if same_file {
                        "uninstall_mcp+hooks"
                    } else {
                        "uninstall_mcp"
                    },
                    opts.dry_run,
                    &mut changes,
                )?;
            }
        }

        match rt.hook_shape {
            HookShape::None => {}
            HookShape::AntigravityPlugin => {
                uninstall_antigravity_plugin_bundle(&opts.home_dir, opts.dry_run, &mut changes)?;
            }
            HookShape::ClineScripts => {
                if let Some(hooks_dir) = &rt.hook_file {
                    uninstall_cline_hook_scripts(hooks_dir, opts.dry_run, &mut changes)?;
                }
            }
            HookShape::OpenCodePlugin => {
                if let Some(plugin_idx) = &rt.hook_file {
                    uninstall_opencode_plugin(plugin_idx, opts.dry_run, &mut changes)?;
                }
            }
            _ => {
                if !same_file
                    && let Some(hf) = &rt.hook_file
                    && hf.is_file()
                {
                    let mut hdoc = read_json_object_or_empty(hf)?;
                    let mut hchanged = remove_vestige_hooks_from_json(&mut hdoc);
                    if rt.id == "claude-code"
                        && let Some(env_obj) = hdoc.get_mut("env").and_then(Value::as_object_mut)
                        && env_obj.remove("CLAUDE_CODE_STOP_HOOK_BLOCK_CAP").is_some()
                    {
                        hchanged = true;
                    }
                    // Also unwrap/clean any mcpServers placed in settings.json (e.g. Claude settings.json).
                    if let Some(servers) = hdoc.get_mut("mcpServers").and_then(Value::as_object_mut)
                    {
                        hchanged |= unwrap_and_remove_vestige_mcp_servers(servers);
                    }
                    if matches!(rt.hook_shape, HookShape::Copilot | HookShape::Kiro)
                        && !hdoc.contains_key("hooks")
                    {
                        remove_file_if_present(
                            hf,
                            rt.id,
                            "uninstall_hooks",
                            opts.dry_run,
                            &mut changes,
                        )?;
                    } else if hchanged {
                        write_json_doc(
                            hf,
                            hdoc,
                            rt.id,
                            "uninstall_hooks",
                            opts.dry_run,
                            &mut changes,
                        )?;
                    }
                }
            }
        }
    }

    if let Ok(cwd) = std::env::current_dir()
        && let Some(repo_root) = find_git_repo_root(&cwd)
    {
        let rule_path = repo_root.join(".claude/rules/vestige-live.md");
        if rule_path.is_file()
            && fs::read_to_string(&rule_path)
                .is_ok_and(|raw| raw.contains("<!-- vestige-managed-rule -->"))
        {
            remove_file_if_present(
                &rule_path,
                "claude-code",
                "uninstall_live_rule",
                opts.dry_run,
                &mut changes,
            )?;
        }
    }

    Ok(NativeInitReport {
        data_dir: opts.data_dir.display().to_string(),
        mcp_binary: mcp_bin.display().to_string(),
        hook_binary: hook_bin.display().to_string(),
        vestige_binary: vestige_bin.display().to_string(),
        detected_runtimes,
        skipped_commented: Vec::new(),
        changes,
        dry_run: opts.dry_run,
    })
}
