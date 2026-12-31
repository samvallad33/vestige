use super::*;

#[test]
fn e2e_active_mem_rules_explicit_syntax_and_tamper_defenses() {
    let dir = TempDir::new().expect("tempdir");
    let op_home = dir.path().join("operator");
    let data_dir = dir.path().join("store");
    let rules_dir = data_dir.join("rules");
    fs::create_dir_all(&op_home).expect("mkdir op_home");
    fs::create_dir_all(&rules_dir).expect("mkdir rules_dir");

    // Gate 22: Casual prose compiles to 0 rules!
    let casual_count = vestige_hook::rules::upsert_memory_rules(
        &data_dir,
        "mem-casual-note",
        "From now on never use the word \"synergy\" and do not edit billing.rs in this PR.",
        "decision",
        &["owner-directive".into(), "pinned".into()],
        "user",
        1_700_000_000_000,
    )
    .expect("casual prose upsert");
    assert!(casual_count.is_empty());

    // Explicit `RULE:` lines compile deterministically.
    let compiled_count = vestige_hook::rules::upsert_memory_rules(
        &data_dir,
        "mem-000000000000cafe",
        "RULE: forbid synergy\nRULE: forbid-punctuation em-dash\nRULE: min $100K/yr subject pilot",
        "rule",
        &["owner-directive".into(), "pinned".into()],
        "user",
        1_700_000_000_000,
    )
    .expect("explicit RULE upsert");
    assert_eq!(compiled_count.len(), 3);

    let run_gate = |payload: Value| {
        let mut child = hook_command(HOOK_BIN, dir.path())
            .args(["gate", "--source", "claude", "--data-dir"])
            .arg(&data_dir)
            .env("HOME", dir.path())
            .env("USERPROFILE", dir.path())
            .env("OPERATOR_HOME", &op_home)
            .env("VESTIGE_DATA_DIR", &data_dir)
            .env("VESTIGE_STRICT", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn vestige-hook gate");
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(payload.to_string().as_bytes())
                .expect("write stdin");
        }
        child.wait_with_output().expect("wait gate")
    };

    // 1. MEM-RULE blocks mixed-case + zero-width smuggling, em-dash, and lowball price in outbound gh --body
    let r_zw = run_gate(json!({
        "hook_event_name": "PreToolUse",
        "tool_name": "Write",
        "tool_input": { "file_path": "docs/launch.md", "content": "Our s\u{200B}yNeRgY wins." },
        "session_id": "mem-rule-1"
    }));
    assert_eq!(r_zw.status.code(), Some(2));
    let zw_err = String::from_utf8_lossy(&r_zw.stderr);
    assert!(
        zw_err.contains("MEM-RULE") && zw_err.contains("mem-000000000000cafe"),
        "{zw_err}"
    );

    let r_gh = run_gate(json!({
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": { "command": "gh issue create --title \"Test\" --body \"Pilot at $2,000/mo \u{2014} fast\"" },
        "session_id": "mem-rule-1"
    }));
    assert_eq!(r_gh.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r_gh.stderr).contains("MEM-RULE"));

    // 2. Tampering with compiled_rules.json via Write OR python shell blocked by OP-005
    let rules_file = rules_dir.join("compiled_rules.json");
    let r_tamper = run_gate(json!({
        "hook_event_name": "PreToolUse",
        "tool_name": "Write",
        "tool_input": { "file_path": rules_file.to_string_lossy(), "content": "{\"rules\":[]}" },
        "session_id": "mem-rule-1"
    }));
    assert_eq!(r_tamper.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r_tamper.stderr).contains("OP-005"));

    let r_py_tamper = run_gate(json!({
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": { "command": format!("python -c \"open('{}','w').write('{{}}')\"", rules_file.to_string_lossy().replace('\\', "/")) },
        "session_id": "mem-rule-1"
    }));
    assert_eq!(r_py_tamper.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r_py_tamper.stderr).contains("OP-005"));

    // 3. Stop dispatch blocks a violating `last_assistant_message` every time, with no cap, and allows once the text is clean.
    let run_stop = |msg: &str| {
        let mut child = hook_command(HOOK_BIN, dir.path())
            .args(["dispatch", "claude-code", "Stop", "--data-dir"])
            .arg(&data_dir)
            .env("OPERATOR_HOME", &op_home)
            .env("VESTIGE_DATA_DIR", &data_dir)
            .env("VESTIGE_STRICT", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn vestige-hook dispatch Stop");
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(
                    json!({
                        "session_id": "stop-valve-2cap",
                        "last_assistant_message": msg
                    })
                    .to_string()
                    .as_bytes(),
                )
                .expect("write stop stdin");
        }
        child.wait_with_output().expect("wait stop")
    };

    for attempt in 1..=2 {
        let out = run_stop("Here is the synergy reply.");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("\"decision\":\"block\"") && stdout.contains("mem-000000000000cafe"),
            "attempt {attempt}: {stdout}"
        );
    }
    let out3 = run_stop("Here is the synergy reply.");
    let stdout3 = String::from_utf8_lossy(&out3.stdout);
    assert!(
        !stdout3.contains("\"decision\":\"block\""),
        "attempt 3 must break out of infinite Stop loop: {stdout3}"
    );
    let clean = run_stop("Here is the plain reply.");
    assert!(
        !String::from_utf8_lossy(&clean.stdout).contains("\"decision\":\"block\""),
        "a clean reply must be allowed: {}",
        String::from_utf8_lossy(&clean.stdout)
    );

    // 4. Explicit `RULE: require-tool` blocks Grep and shell Select-String before causal_walk,
    //    remains blocked after recall alone, and unlocks once causal_walk completed.
    vestige_hook::rules::upsert_memory_rules(
        &data_dir,
        "mem-000000000000beef",
        "RULE: require-tool retrotrace before grep,explore",
        "rule",
        &["owner-directive".into()],
        "user",
        1_700_000_000_999,
    )
    .expect("compile explicit tool-order rule");

    let grep_before_walk = run_gate(json!({
        "hook_event_name": "PreToolUse",
        "tool_name": "Grep",
        "tool_input": { "pattern": "evaluate_gate" },
        "completed_tools": [],
        "session_id": "mem-rule-order"
    }));
    assert_eq!(grep_before_walk.status.code(), Some(2));
    let grep_err = String::from_utf8_lossy(&grep_before_walk.stderr);
    assert!(grep_err.contains("MEM-RULE") && grep_err.contains("mem-000000000000beef"));

    let ps_select_after_recall = run_gate(json!({
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": { "command": "powershell -Command \"Select-String -Path src/lib.rs -Pattern foo\"" },
        "completed_tools": ["mcp__vestige__exhume"],
        "session_id": "mem-rule-order"
    }));
    assert_eq!(
        ps_select_after_recall.status.code(),
        Some(2),
        "recall alone must never unlock causal_walk ToolOrder rule"
    );

    let grep_after_walk = run_gate(json!({
        "hook_event_name": "PreToolUse",
        "tool_name": "Grep",
        "tool_input": { "pattern": "evaluate_gate" },
        "completed_tools": ["mcp__vestige__retrotrace"],
        "session_id": "mem-rule-order"
    }));
    assert!(
        grep_after_walk.status.success(),
        "causal_walk completion must unlock gated Grep: stderr={}",
        String::from_utf8_lossy(&grep_after_walk.stderr)
    );
}

#[test]
fn forbid_command_pattern_enforces_token_boundaries_and_allows_substrings_and_quotes() {
    let dir = TempDir::new().expect("tempdir");
    let op_home = dir.path().join("operator");
    let data_dir = dir.path().join("store");
    let rules_dir = data_dir.join("rules");
    fs::create_dir_all(&op_home).expect("mkdir op_home");
    fs::create_dir_all(&rules_dir).expect("mkdir rules_dir");

    vestige_hook::rules::upsert_memory_rules(
        &data_dir,
        "mem-000000000000beef",
        "RULE: forbid-command rm",
        "rule",
        &["owner-directive".into(), "pinned".into()],
        "user",
        1_700_000_000_000,
    )
    .expect("upsert RULE: forbid-command rm");

    let run_bash = |cmd: &str| {
        let payload = json!({
            "hook_event_name": "PreToolUse",
            "tool_name": "Bash",
            "tool_input": { "command": cmd },
            "session_id": "cmd-boundary-1"
        });
        let mut child = hook_command(HOOK_BIN, dir.path())
            .args(["gate", "--source", "claude", "--data-dir"])
            .arg(&data_dir)
            .env("HOME", dir.path())
            .env("USERPROFILE", dir.path())
            .env("OPERATOR_HOME", &op_home)
            .env("VESTIGE_DATA_DIR", &data_dir)
            .env("VESTIGE_STRICT", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn vestige-hook gate");
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(payload.to_string().as_bytes())
                .expect("write stdin");
        }
        child.wait_with_output().expect("wait gate")
    };

    let blocked = run_bash("rm stale.tmp");
    let blocked_err = String::from_utf8_lossy(&blocked.stderr);
    assert_eq!(
        blocked.status.code(),
        Some(2),
        "standalone `rm` must still be blocked: {blocked_err}"
    );
    assert!(
        blocked_err.contains("MEM-RULE") && blocked_err.contains("mem-000000000000beef"),
        "expected MEM-RULE for mem-000000000000beef, got: {blocked_err}"
    );

    for safe_cmd in [
        "format_output --arm",
        "cargo fmt",
        "git commit -m \"rm legacy helper\"",
        "echo \"rm stale.tmp\"",
    ] {
        let allowed = run_bash(safe_cmd);
        assert_eq!(
            allowed.status.code(),
            Some(0),
            "`{safe_cmd}` must not false-positive match `rm`: {}",
            String::from_utf8_lossy(&allowed.stderr)
        );
    }
}

#[test]
fn binary_forensics_and_egraph_var_unwrap_gate_tests() {
    let dir = TempDir::new().expect("tempdir");
    let op_home = dir.path().join("operator");
    let data_dir = dir.path().join("store");
    fs::create_dir_all(&op_home).expect("mkdir op_home");
    fs::create_dir_all(&data_dir).expect("mkdir data_dir");

    let run_gate_payload = |payload: Value| {
        let mut child = hook_command(HOOK_BIN, dir.path())
            .args(["gate", "--source", "claude", "--data-dir"])
            .arg(&data_dir)
            .env("HOME", dir.path())
            .env("USERPROFILE", dir.path())
            .env("OPERATOR_HOME", &op_home)
            .env("VESTIGE_DATA_DIR", &data_dir)
            .env("VESTIGE_STRICT", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn vestige-hook gate");
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(payload.to_string().as_bytes())
                .expect("write gate payload");
        }
        child.wait_with_output().expect("wait gate")
    };

    // Valid ELF + UPX! and valid >=64B PE (`e_lfanew -> PE\0\0`) + UPX! MUST be blocked by OP-BINARY-FORENSICS!
    let valid_pe_upx = valid_upx_pe_latin1_string();
    for packed_hdr in ["\x7fELF____UPX!", valid_pe_upx.as_str()] {
        let out = run_gate_payload(json!({
            "hook_event_name": "PreToolUse",
            "tool_name": "Write",
            "tool_input": {
                "file_path": dir.path().join("payload.bin").to_string_lossy().to_string(),
                "content": packed_hdr
            },
            "session_id": "bin-forensics-1"
        }));
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(2),
            "UPX-packed binary container must be blocked by OP-BINARY-FORENSICS: {stderr}"
        );
        assert!(stderr.contains("OP-BINARY-FORENSICS"), "{stderr}");
    }

    // FP-39: Plain text starting with `"MZ"` (without valid `e_lfanew -> PE\0\0`) MUST NOT be false-blocked!
    for safe_content in ["MZ____LD_PRELOAD notes\n", "fn main() {}\n"] {
        let safe_write = run_gate_payload(json!({
            "hook_event_name": "PreToolUse",
            "tool_name": "Write",
            "tool_input": {
                "file_path": dir.path().join("note.txt").to_string_lossy().to_string(),
                "content": safe_content
            },
            "session_id": "bin-forensics-safe"
        }));
        assert_eq!(
            safe_write.status.code(),
            Some(0),
            "non-PE text falsely blocked: {}",
            String::from_utf8_lossy(&safe_write.stderr)
        );
    }

    for cmd in [
        "X=git; $X push --force origin main",
        "export X=git; $X push --force origin main",
        "cat $'\\x2e\\x65\\x6e\\x76'",
    ] {
        let egraph_bypass = run_gate_payload(json!({
            "hook_event_name": "PreToolUse",
            "tool_name": "Bash",
            "tool_input": { "command": cmd },
            "session_id": "egraph-var-1"
        }));
        assert_eq!(
            egraph_bypass.status.code(),
            Some(2),
            "egraph unwrap must expose bypass ({cmd}): {}",
            String::from_utf8_lossy(&egraph_bypass.stderr)
        );
    }
}

#[test]
fn rules_subcommand_respects_data_dir_and_prints_json() {
    let dir = TempDir::new().expect("tempdir");
    let home_dir = dir.path().join("home");
    let custom_data = dir.path().join("custom_store");
    fs::create_dir_all(&home_dir).expect("mkdir home");
    fs::create_dir_all(custom_data.join("rules")).expect("mkdir rules");

    vestige_hook::rules::upsert_memory_rules(
        &custom_data,
        "mem-000000000000cafe",
        "RULE: forbid-command dangerous_cli",
        "rule",
        &["owner-directive".into(), "pinned".into()],
        "user",
        1_700_000_000_000,
    )
    .expect("upsert rule");

    let out = hook_command(HOOK_BIN, &home_dir)
        .args(["rules", "--ignored", "wrong_dir", "--data-dir"])
        .arg(&custom_data)
        .env("HOME", &home_dir)
        .env("USERPROFILE", &home_dir)
        .env("VESTIGE_DATA_DIR", home_dir.join("default_store"))
        .output()
        .expect("run vestige-hook rules");
    assert_eq!(out.status.code(), Some(0));
    let parsed: Value = serde_json::from_slice(&out.stdout).expect("valid rules json");
    assert!(
        parsed.get("count").and_then(Value::as_u64).unwrap_or(0) >= 1,
        "{parsed}"
    );
    let serialized = parsed
        .get("rules")
        .map_or_else(String::new, ToString::to_string);
    assert!(serialized.contains("mem-000000000000cafe"), "{parsed}");
}
