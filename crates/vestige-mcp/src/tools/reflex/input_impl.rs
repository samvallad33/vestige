use super::*;

impl Input {
    pub(super) fn parse(args: Option<&Value>) -> Input {
        let empty = json!({});
        let a = args.unwrap_or(&empty);
        let raw_tool = field(a, &["tool", "tool_name", "toolName"]);
        let mut tool = raw_tool.clone();
        let mut nested = json_field(a, "tool_input");
        if raw_tool.eq_ignore_ascii_case("call_mcp_tool")
            && let Some(raw_leaf) = v_str(&nested, &["ToolName", "tool_name", "name"])
                .map(|s| s.trim().trim_matches('"'))
                .filter(|s| !s.is_empty())
        {
            let srv = v_str(&nested, &["ServerName", "server_name"])
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let is_vestige_srv = matches!(
                srv.as_str(),
                "vestige"
                    | "vestige-mcp"
                    | "vestige_mcp"
                    | "vestige_vestige"
                    | "plugin_vestige_vestige"
            );
            tool = if is_vestige_srv {
                if raw_leaf.to_ascii_lowercase().starts_with("mcp__") {
                    raw_leaf.to_string()
                } else {
                    format!("mcp__vestige__{raw_leaf}")
                }
            } else {
                raw_leaf.to_string()
            };
            if let Some(inner_raw) = nested
                .get("Arguments")
                .or_else(|| nested.get("arguments"))
                .or_else(|| nested.get("args"))
            {
                let decoded = decode_json(inner_raw, 0);
                if decoded.is_object() {
                    nested = decoded;
                }
            }
        }
        let (command, command_unreadable) = {
            let mut found = String::new();
            let mut unreadable = false;
            for src in [a, &nested] {
                for k in ["command", "cmd", "command_line", "CommandLine"] {
                    if let Some(v) = src.get(k) {
                        let (c, bad) = command_from_val(v);
                        if !c.is_empty() {
                            found = c;
                            unreadable = false;
                            break;
                        }
                        if bad {
                            unreadable = true;
                        }
                    }
                }
                if !found.is_empty() {
                    break;
                }
            }
            if found.is_empty() && !nested.is_null() && !nested.is_object() {
                unreadable = true;
            }
            (found, unreadable)
        };
        let action = field(a, &["action"]);
        let host = field(a, &["host", "client"]);
        let file = field(
            a,
            &[
                "file",
                "file_path",
                "filePath",
                "path",
                "Path",
                "TargetFile",
                "target_file",
                "absolute_path",
                "AbsolutePath",
                "FilePath",
                "File",
                "notebook_path",
            ],
        );
        let raw_tool_response = json_field(a, "tool_response");
        let exit_code = a
            .get("exit_code")
            .or_else(|| a.get("exitCode"))
            .or_else(|| raw_tool_response.get("exit_code"))
            .or_else(|| raw_tool_response.get("exitCode"))
            .and_then(parse_i64_val);
        let top_is_error = is_true(a, &["is_error", "isError"], &["is_error", "isError"]);
        let resp_is_error = is_true(
            &raw_tool_response,
            &["isError", "is_error"],
            &["isError", "is_error"],
        );
        let mut event = field(a, &["event", "hook_event_name", "hookEventName"]);
        let mut error = {
            let e = error_text_from_obj(a);
            if e.is_empty() {
                error_text_from_obj(&raw_tool_response)
            } else {
                e
            }
        };
        if event == "PostToolUse"
            && (!error.trim().is_empty()
                || top_is_error
                || resp_is_error
                || exit_code.is_some_and(|c| c != 0))
        {
            event = "PostToolUseFailure".into();
            if error.trim().is_empty() {
                error = exit_code.map_or_else(
                    || "tool returned error".to_string(),
                    |c| format!("Exit code {c}"),
                );
            }
        }
        let cwd_top = {
            let direct = field(
                a,
                &[
                    "cwd",
                    "Cwd",
                    "workdir",
                    "working_directory",
                    "workingDirectory",
                ],
            );
            if direct.is_empty() {
                raw(
                    a,
                    &[
                        "/workspace_roots/0",
                        "/workspaceRoots/0",
                        "/workspacePaths/0",
                    ],
                )
            } else {
                direct
            }
        };
        Input {
            action: if action.is_empty() {
                "hook".into()
            } else {
                action
            },
            event,
            session: field(
                a,
                &[
                    "session",
                    "session_id",
                    "sessionId",
                    "conversation_id",
                    "conversationId",
                ],
            ),
            host: if host.is_empty() {
                "claude".into()
            } else {
                host
            },
            tool,
            call: field(a, &["call", "tool_use_id", "toolUseId"]),
            agent: field(a, &["agent", "agent_id", "agentId"]),
            command,
            source: field(a, &["source"]),
            format: field(a, &["format"]),
            since: field(a, &["since"]),
            error,
            exit_code,
            interrupt: is_true(
                a,
                &["interrupt", "is_interrupt", "interrupted"],
                &["interrupt", "is_interrupt", "interrupted"],
            ) || is_true(
                &raw_tool_response,
                &["interrupt", "is_interrupt", "interrupted"],
                &["interrupt", "is_interrupt", "interrupted"],
            ),
            file: if file.is_empty() {
                field(
                    &nested,
                    &[
                        "file",
                        "file_path",
                        "filePath",
                        "path",
                        "Path",
                        "TargetFile",
                        "target_file",
                        "absolute_path",
                        "AbsolutePath",
                        "FilePath",
                        "File",
                        "notebook_path",
                    ],
                )
            } else {
                file
            },
            cwd: if cwd_top.is_empty() {
                field(
                    &nested,
                    &[
                        "cwd",
                        "Cwd",
                        "workdir",
                        "working_directory",
                        "workingDirectory",
                    ],
                )
            } else {
                cwd_top
            },
            summary: v_str(a, &["summary", "compact_summary"])
                .filter(|s| !is_unfilled_placeholder(s.trim()))
                .map_or_default(|s| trim_chars(s, 200_000)),
            trigger: field(a, &["trigger"]),
            stdout: {
                let s = raw(a, &["/stdout", "/output"]);
                if s.is_empty() {
                    let inner = raw(&raw_tool_response, &["/stdout", "/output"]);
                    if inner.is_empty() {
                        raw(a, &["/tool_response/stdout", "/tool_response/output"])
                    } else {
                        inner
                    }
                } else {
                    s
                }
            },
            stderr: {
                let s = raw(a, &["/stderr"]);
                if s.is_empty() {
                    let inner = raw(&raw_tool_response, &["/stderr"]);
                    if inner.is_empty() {
                        raw(a, &["/tool_response/stderr"])
                    } else {
                        inner
                    }
                } else {
                    s
                }
            },
            error_raw: {
                let s = raw(a, &["/error", "/error_message", "/errorMessage"]);
                if s.is_empty() {
                    raw(
                        &raw_tool_response,
                        &["/error", "/error_message", "/errorMessage"],
                    )
                } else {
                    s
                }
            },
            background: is_true(a, &["background"], &["background"])
                || nested.get("run_in_background") == Some(&Value::Bool(true)),
            prompt: clipped_text(a, &["prompt", "user_prompt", "message"], 16_000),
            last_assistant_message: clipped_text(
                a,
                &["last_assistant_message", "lastAssistantMessage"],
                32_000,
            ),
            stop_hook_active: is_true(
                a,
                &["stop_hook_active"],
                &["stop_hook_active", "stopHookActive"],
            ),
            tool_input: nested,
            tool_response: raw_tool_response,
            tool_calls: json_field(a, "tool_calls"),
            from_model: field(a, &["from_model", "fromModel"]),
            to_model: field(a, &["to_model", "toModel"]),
            worktree_path: field(a, &["worktree_path", "worktreePath"]),
            open_intentions: a.get("open_intentions").cloned().unwrap_or(Value::Null),
            no_enforce: matches!(a.get("enforce"), Some(Value::Bool(false)))
                || matches!(field(a, &["enforce"]).as_str(), "off" | "false" | "0"),
            completed_tools: a
                .get("completed_tools")
                .or_else(|| a.get("completedTools"))
                .and_then(Value::as_array)
                .map_or_default(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .collect()
                }),
            command_unreadable,
            strict_workflow_override: None,
            synthetic_probe: a
                .get("synthetic_probe")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        }
    }
}
