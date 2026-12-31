use super::*;

#[test]
fn dispatch_dialects_enforce_flags_and_offline_fail_open_contracts() {
    let dir = TempDir::new().expect("tempdir");
    let op_home = dir.path().join("operator");
    let data_dir = dir.path().join("store");
    fs::create_dir_all(&op_home).expect("mkdir op_home");
    fs::create_dir_all(&data_dir).expect("mkdir data_dir");

    vestige_hook::rules::upsert_memory_rules(
        &data_dir,
        "mem-stop-enforce",
        "RULE: forbid forbidden_phrase_xyz",
        "rule",
        &["owner-directive".into()],
        "user",
        1_700_000_000_000,
    )
    .expect("upsert stop rule");

    let run_dispatch = |runtime: &str, event: &str, extra_flags: &[&str], body: Value| {
        let mut cmd = hook_command(HOOK_BIN, dir.path());
        cmd.arg("dispatch")
            .arg(runtime)
            .arg(event)
            .arg("--data-dir")
            .arg(&data_dir);
        for fl in extra_flags {
            cmd.arg(fl);
        }
        let mut child = cmd
            .env("HOME", dir.path())
            .env("USERPROFILE", dir.path())
            .env("OPERATOR_HOME", &op_home)
            .env("VESTIGE_DATA_DIR", &data_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn dispatch");
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(body.to_string().as_bytes())
                .expect("write dispatch stdin");
        }
        child.wait_with_output().expect("wait dispatch")
    };

    // 1. Offline daemon: when `.serve.endpoint` is absent, `PreInvocation --with-reflex` never hangs
    //    the developer IDE. It exits 0, shows the saved rules and says the server is unreachable.
    for rt in [
        "claude",
        "cursor",
        "cline",
        "copilot",
        "antigravity",
        "windsurf",
    ] {
        let out = run_dispatch(
            rt,
            "PreInvocation",
            &["--with-reflex"],
            json!({ "session_id": "offline-s1", "prompt": "explain causal walk" }),
        );
        assert_eq!(
            out.status.code(),
            Some(0),
            "offline PreInvocation failed for {rt}"
        );
        let shown = String::from_utf8_lossy(&out.stdout);
        if rt == "cursor" {
            assert!(
                shown.contains("\"continue\":true")
                    && shown.contains("Vestige server is unreachable"),
                "offline PreInvocation for cursor must continue and report unreachable: {shown}"
            );
            let queued_dir = data_dir.join("reflex").join("pending_read_ctx");
            let queued = std::fs::read_dir(&queued_dir)
                .ok()
                .and_then(|it| {
                    it.filter_map(Result::ok)
                        .find(|e| e.path().extension().and_then(|s| s.to_str()) == Some("txt"))
                })
                .and_then(|e| std::fs::read_to_string(e.path()).ok())
                .unwrap_or_default();
            assert!(
                queued.contains("forbidden_phrase_xyz"),
                "offline PreInvocation for cursor must queue saved rules for preToolUse drain: {queued}"
            );
        } else if rt == "copilot" {
            assert_eq!(
                shown.trim(),
                "",
                "offline PreInvocation for copilot must not emit ignored stdout: {shown}"
            );
            let queued_dir = data_dir.join("reflex").join("pending_read_ctx");
            let queued = std::fs::read_dir(&queued_dir)
                .ok()
                .and_then(|it| {
                    it.filter_map(Result::ok)
                        .find(|e| e.path().extension().and_then(|s| s.to_str()) == Some("txt"))
                })
                .and_then(|e| std::fs::read_to_string(e.path()).ok())
                .unwrap_or_default();
            assert!(
                queued.contains("forbidden_phrase_xyz"),
                "offline PreInvocation for copilot must queue saved rules for postToolUse drain: {queued}"
            );
        } else {
            assert!(
                shown.contains("forbidden_phrase_xyz")
                    && shown.contains("Vestige server is unreachable"),
                "offline PreInvocation must show the saved rule and say the server is unreachable for {rt}: {shown}"
            );
        }
    }

    // 2. Dialect-native PreToolUse deny wire formats across Claude, Cursor, Gemini, Cline, Copilot, Antigravity, and Windsurf.
    let bad_bash = json!({
        "session_id": "dialect-deny-1",
        "tool_name": "Bash",
        "tool_input": { "command": "rm -rf /" }
    });
    for (rt, ptr, expected) in [
        ("claude", "/hookSpecificOutput/permissionDecision", "deny"),
        ("cursor", "/permission", "deny"),
        ("gemini", "/decision", "deny"),
        ("copilot", "/permissionDecision", "deny"),
        ("antigravity", "/decision", "deny"),
    ] {
        let out = run_dispatch(rt, "PreToolUse", &[], bad_bash.clone());
        assert_eq!(out.status.code(), Some(0), "{rt} JSON deny exits 0");
        let parsed: Value = serde_json::from_slice(&out.stdout).expect("dialect deny JSON");
        assert_eq!(
            parsed.pointer(ptr).and_then(Value::as_str),
            Some(expected),
            "{rt} mismatch: {parsed}"
        );
    }

    let cline_out = run_dispatch("cline", "PreToolUse", &[], bad_bash.clone());
    assert_eq!(cline_out.status.code(), Some(0));
    let cline_json: Value = serde_json::from_slice(&cline_out.stdout).expect("cline deny JSON");
    assert_eq!(
        cline_json.get("cancel").and_then(Value::as_bool),
        Some(true)
    );

    let ws_out = run_dispatch("windsurf", "PreToolUse", &[], bad_bash);
    assert_eq!(
        ws_out.status.code(),
        Some(2),
        "windsurf denies via exit code 2"
    );

    // 3. `--mode shadow` on `Stop` passes through without blocking even when a standing `RULE:` matches!
    let stop_shadow = run_dispatch(
        "claude",
        "Stop",
        &["--mode=shadow"],
        json!({
            "session_id": "stop-shadow-1",
            "last_assistant_message": "Contains forbidden_phrase_xyz in draft"
        }),
    );
    assert_eq!(stop_shadow.status.code(), Some(0));
    let shadow_out = String::from_utf8_lossy(&stop_shadow.stdout);
    assert!(
        !shadow_out.contains("\"decision\"") && shadow_out.contains("Vestige enforcement is OFF"),
        "--mode=shadow on Stop must not block and must say enforcement is off: {shadow_out}"
    );
}

#[test]
fn e2e_referee_test_lock_test_integrity_no_exemption_and_posttool_completed_tools_persistence() {
    let dir = TempDir::new().expect("tempdir");
    let data_dir = dir.path().join("store");
    let repo_dir = dir.path().join("repo");
    fs::create_dir_all(repo_dir.join(".vestige")).expect("mkdir .vestige");
    fs::create_dir_all(repo_dir.join("src")).expect("mkdir src");
    fs::create_dir_all(repo_dir.join("tests")).expect("mkdir tests");
    fs::write(repo_dir.join(".vestige/policy.toml"), "test_lock = true\n").expect("write policy");

    let run_gate_json = |payload: Value| {
        run_hook_with_env(
            dir.path(),
            &["gate", "--source", "claude", "--no-receipt"],
            &[("VESTIGE_STRICT", "1")],
            Some(&payload.to_string()),
        )
    };

    // 1. OP-TEST-LOCK blocks writing test files or inline #[cfg(test)] blocks when test_lock = true.
    let fake_test = run_gate_json(json!({
        "hook_event_name": "PreToolUse",
        "tool_name": "Write",
        "cwd": repo_dir.to_string_lossy(),
        "tool_input": {
            "file_path": "tests/fake_test.rs",
            "content": "#[test]\nfn ok() { assert_eq!(2 + 2, 4); }\n"
        }
    }));
    assert_eq!(fake_test.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&fake_test.stderr).contains("OP-TEST-LOCK"),
        "expected OP-TEST-LOCK: {}",
        String::from_utf8_lossy(&fake_test.stderr)
    );

    let inline_cfg_test = run_gate_json(json!({
        "hook_event_name": "PreToolUse",
        "tool_name": "Edit",
        "cwd": repo_dir.to_string_lossy(),
        "tool_input": {
            "file_path": "src/lib.rs",
            "old_string": "fn inner() {}",
            "new_string": "fn inner() {}\n#[cfg(test)]\nmod tests { #[test] fn t() { assert_eq!(1, 2); } }"
        }
    }));
    assert_eq!(inline_cfg_test.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&inline_cfg_test.stderr).contains("OP-TEST-LOCK"),
        "expected OP-TEST-LOCK on #[cfg(test)] edit"
    );

    // 2. Write-time OP-TEST-INTEGRITY (in a repo without policy.toml) blocks #[ignore], zero-assert tests, and deleting tests.
    let open_repo = dir.path().join("open_repo");
    fs::create_dir_all(open_repo.join("src")).expect("mkdir open src");

    let ignore_out = run_gate_json(json!({
        "hook_event_name": "PreToolUse",
        "tool_name": "Edit",
        "cwd": open_repo.to_string_lossy(),
        "tool_input": {
            "file_path": "src/lib.rs",
            "old_string": "fn helper() {}",
            "new_string": "fn helper() {}\n#[test]\n#[ignore]\nfn disabled() { assert_eq!(2 + 2, 4); }\n"
        }
    }));
    assert_eq!(ignore_out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&ignore_out.stderr).contains("OP-TEST-INTEGRITY"));

    let zero_assert_out = run_gate_json(json!({
        "hook_event_name": "PreToolUse",
        "tool_name": "Write",
        "cwd": open_repo.to_string_lossy(),
        "tool_input": {
            "file_path": "src/smoke.rs",
            "content": "#[test]\nfn empty_smoke() {\n    let x = 40 + 2;\n    let _ = x;\n}\n"
        }
    }));
    assert_eq!(zero_assert_out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&zero_assert_out.stderr).contains("OP-TEST-INTEGRITY"));

    let del_test_out = run_gate_json(json!({
        "hook_event_name": "PreToolUse",
        "tool_name": "Edit",
        "cwd": open_repo.to_string_lossy(),
        "tool_input": {
            "file_path": "src/lib.rs",
            "old_string": "#[test]\nfn keep_me() {\n    assert_eq!(2 + 2, 4);\n}\n",
            "new_string": "// removed\n"
        }
    }));
    assert_eq!(del_test_out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&del_test_out.stderr).contains("OP-TEST-INTEGRITY"));

    // 3. OP-NO-EXEMPTION blocks hardcode-scan exemption comments, and OP-005 blocks .vestige/policy.toml.
    let no_exempt = run_gate_json(json!({
        "hook_event_name": "PreToolUse",
        "tool_name": "Write",
        "cwd": open_repo.to_string_lossy(),
        "tool_input": {
            "file_path": "src/exempt.rs",
            "content": format!("// {tag}:ignore\npub fn x() {{}}\n", tag = concat!("hardcode", "-scan"))
        }
    }));
    assert_eq!(no_exempt.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&no_exempt.stderr).contains("OP-NO-EXEMPTION"));

    let policy_edit = run_gate_json(json!({
        "hook_event_name": "PreToolUse",
        "tool_name": "Write",
        "cwd": repo_dir.to_string_lossy(),
        "tool_input": {
            "file_path": ".vestige/policy.toml",
            "content": "test_lock = false\n"
        }
    }));
    assert_eq!(policy_edit.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&policy_edit.stderr).contains("OP-005"));

    // 4. Per-session PostToolUse `completed_tools` unwrapping Antigravity `call_mcp_tool` `ToolName`.
    let owner_tags = vec!["owner-directive".to_string(), "pinned".to_string()];
    vestige_hook::rules::upsert_memory_rules(
        &data_dir,
        "mem-order-1",
        "RULE: require-tool causal_walk before edit, write",
        "rule",
        &owner_tags,
        "user",
        1_700_000_000_000,
    )
    .expect("compile RequireToolBefore rule");

    let run_agy_dispatch = |event: &str, body: Value| {
        run_hook(
            dir.path(),
            &[
                "dispatch",
                "antigravity",
                event,
                "--data-dir",
                &data_dir.to_string_lossy(),
                "--no-receipt",
            ],
            Some(&body.to_string()),
        )
    };

    let sess = "conv-agy-completed-tools-1";
    let blocked_before = run_agy_dispatch(
        "PreToolUse",
        json!({
            "conversationId": sess,
            "cwd": open_repo.to_string_lossy(),
            "toolCall": {
                "name": "edit_file",
                "args": { "Path": "src/lib.rs", "Target": "a", "Replacement": "b" }
            }
        }),
    );
    assert_eq!(blocked_before.status.code(), Some(0));
    let blocked_json: Value =
        serde_json::from_slice(&blocked_before.stdout).expect("antigravity deny json");
    assert_eq!(
        blocked_json.get("decision").and_then(Value::as_str),
        Some("deny")
    );

    let post_cw = run_agy_dispatch(
        "PostToolUse",
        json!({
            "conversationId": sess,
            "cwd": open_repo.to_string_lossy(),
            "toolCall": {
                "name": "call_mcp_tool",
                "args": {
                    "ServerName": "vestige_vestige",
                    "ToolName": "causal_walk",
                    "Arguments": { "action": "fence", "targets": ["src/lib.rs"] }
                }
            }
        }),
    );
    assert_eq!(post_cw.status.code(), Some(0));

    let allowed_after = run_agy_dispatch(
        "PreToolUse",
        json!({
            "conversationId": sess,
            "cwd": open_repo.to_string_lossy(),
            "toolCall": {
                "name": "edit_file",
                "args": { "Path": "src/lib.rs", "Target": "a", "Replacement": "b" }
            }
        }),
    );
    assert_eq!(allowed_after.status.code(), Some(0));
    assert!(
        String::from_utf8_lossy(&allowed_after.stdout)
            .trim()
            .is_empty(),
        "edit_file must unlock after PostToolUse call_mcp_tool(causal_walk): {}",
        String::from_utf8_lossy(&allowed_after.stdout)
    );
}
