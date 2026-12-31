//! Broken rule stores and a broken store registry, seen from the gate.

use std::error::Error;

use vestige_hook::rules::{
    CompiledPredicate, CompiledRule, CompiledRuleSet, RuleSurface, rules_snapshot_path,
    save_snapshot_atomic,
};

use super::stop_rules::check_stop_compiled_rules_in;
use super::*;

fn gate_req(tool: &str, file: &Path, data_dir: &Path) -> EvalReq {
    EvalReq {
        event: "PreToolUse".to_string(),
        runtime: "claude".to_string(),
        tool_name: tool.to_string(),
        command: None,
        file_path: Some(file.to_string_lossy().into_owned()),
        extra_paths: Vec::new(),
        payload_json: String::new(),
        tool_input: Value::Null,
        old_text: None,
        new_text: Some("hello".to_string()),
        cwd: None,
        session_id: "registry-gate".to_string(),
        data_dir: Some(data_dir.to_path_buf()),
        last_assistant_message: None,
        transcript_path: None,
        completed_tools: Vec::new(),
        passport_token: None,
        agent_id: None,
        strict_profile: false,
    }
}

#[test]
fn a_corrupt_store_registry_denies_writes_and_stops_but_not_reads() -> Result<(), Box<dyn Error>> {
    let home = tempfile::tempdir()?;
    let data = tempfile::tempdir()?;
    let work = tempfile::tempdir()?;
    let file = work.path().join("notes.txt");
    let write = gate_req("Write", &file, data.path());
    let read = gate_req("Read", &file, data.path());

    let without_registry = evaluate_gate_with_home(&write, home.path());
    assert!(!without_registry.deny, "{}", without_registry.reason);

    fs::create_dir_all(home.path().join(".vestige"))?;
    fs::write(home.path().join(".vestige/stores.json"), "{not json")?;

    let denied = evaluate_gate_with_home(&write, home.path());
    assert!(denied.deny, "a write passed with an unreadable registry");
    assert_eq!(denied.rule_id.as_deref(), Some("OP-RULES-CORRUPT"));

    let allowed = evaluate_gate_with_home(&read, home.path());
    assert!(!allowed.deny, "{}", allowed.reason);

    let extra = resolve_extra_rule_dirs_from(data.path(), home.path());
    let stop = check_stop_compiled_rules_in(data.path(), "registry-gate", "All done.", extra);
    assert_eq!(
        stop.and_then(|(_, verdict)| verdict.rule_id).as_deref(),
        Some("OP-RULES-CORRUPT")
    );
    Ok(())
}

fn save_rule_forbidding(dir: &Path, tool: &str) -> Result<(), String> {
    let mut set = CompiledRuleSet {
        rules: vec![CompiledRule {
            rule_id: format!("no-{tool}"),
            source_memory_id: format!("mem-no-{tool}"),
            surface: RuleSurface::ToolOrder,
            summary: format!("never use {tool}"),
            predicate: CompiledPredicate::ForbidToolUse {
                tool_names: vec![tool.to_string()],
                shell_verbs: Vec::new(),
            },
            scope: "user".to_string(),
            explicit_owner: true,
            created_at_ms: 0,
        }],
        ..CompiledRuleSet::default()
    };
    save_snapshot_atomic(dir, &mut set)
}

#[test]
fn a_lost_primary_snapshot_keeps_the_other_stores_rules_on_reads() -> Result<(), Box<dyn Error>> {
    let home = tempfile::tempdir()?;
    let data = tempfile::tempdir()?;
    let other = tempfile::tempdir()?;
    let file = tempfile::tempdir()?;
    let file = file.path().join("notes.txt");
    save_rule_forbidding(data.path(), "Write")?;
    save_rule_forbidding(other.path(), "Read")?;
    fs::create_dir_all(home.path().join(".vestige"))?;
    fs::write(
        home.path().join(".vestige/stores.json"),
        json!({"stores": [{"path": other.path()}]}).to_string(),
    )?;
    fs::remove_file(rules_snapshot_path(data.path()))?;

    let write = evaluate_gate_with_home(&gate_req("Write", &file, data.path()), home.path());
    assert_eq!(write.rule_id.as_deref(), Some("OP-RULES-CORRUPT"));

    let read = evaluate_gate_with_home(&gate_req("Read", &file, data.path()), home.path());
    assert!(
        read.deny,
        "the other store's rule stopped applying to reads"
    );
    assert_eq!(read.rule_id.as_deref(), Some("MEM-RULE"));
    Ok(())
}

#[test]
fn piped_and_herestring_scripts_into_shells_are_checked() {
    let shell = |cmd: &str| {
        evaluate_gate(&EvalReq {
            event: "PreToolUse".to_string(),
            runtime: "claude".to_string(),
            tool_name: "Bash".to_string(),
            command: Some(cmd.to_string()),
            data_dir: Some(PathBuf::from("__nonexistent_test_data_dir__")),
            strict_profile: true,
            ..EvalReq::default()
        })
    };
    let hs = shell("bash <<< 'rm -rf /'");
    assert!(hs.deny, "here-string rm -rf / must be denied");
    assert_eq!(hs.rule_id.as_deref(), Some("OP-001"));

    let piped_rm = shell("echo 'rm -rf /' | bash");
    assert!(piped_rm.deny, "piped echo rm -rf / must be denied");
    assert_eq!(piped_rm.rule_id.as_deref(), Some("OP-001"));

    let piped_git = shell("printf 'git commit --no-verify -m x\\n' | sh -s");
    assert!(
        piped_git.deny,
        "piped printf git --no-verify must be denied"
    );
    assert_eq!(piped_git.rule_id.as_deref(), Some("OP-004"));

    let plain_echo = shell("echo 'rm -rf /'");
    assert!(
        !plain_echo.deny,
        "plain echo must stay allowed: {}",
        plain_echo.reason
    );

    let safe_pipe = shell("echo 'ls -la' | bash");
    assert!(
        !safe_pipe.deny,
        "safe piped ls must stay allowed: {}",
        safe_pipe.reason
    );
}

#[test]
fn effective_is_shell_and_empty_command_gate_rules() -> Result<(), Box<dyn Error>> {
    let home = tempfile::tempdir()?;
    let data = PathBuf::from("__nonexistent_test_data_dir__");
    let eval = |tool: &str, cmd: Option<&str>, file_path: Option<&str>| {
        evaluate_gate_with_home(
            &EvalReq {
                event: "PreToolUse".to_string(),
                runtime: "claude".to_string(),
                tool_name: tool.to_string(),
                command: cmd.map(str::to_string),
                file_path: file_path.map(str::to_string),
                data_dir: Some(data.clone()),
                strict_profile: true,
                ..EvalReq::default()
            },
            home.path(),
        )
    };

    let unknown_blank = eval("custom_tool", Some("   "), None);
    assert!(
        unknown_blank.deny,
        "unknown tool with blank command must fail closed"
    );
    assert_eq!(unknown_blank.rule_id.as_deref(), Some("OP-PARSE-FAIL"));

    let unknown_no_cmd = eval("custom_tool", None, None);
    assert!(!unknown_no_cmd.deny, "{}", unknown_no_cmd.reason);

    let read_blank_cmd = eval("Read", Some("   "), Some("notes.txt"));
    assert!(!read_blank_cmd.deny, "{}", read_blank_cmd.reason);

    let vestige_blank_cmd = eval("fossilize", Some("   "), None);
    assert!(!vestige_blank_cmd.deny, "{}", vestige_blank_cmd.reason);
    Ok(())
}

#[test]
fn watchdog_timeout_clamps_floor_to_1000ms() {
    assert_eq!(daemon_start::resolve_watchdog_timeout_ms(Some("1")), 1_000);
    assert_eq!(
        daemon_start::resolve_watchdog_timeout_ms(Some("999")),
        1_000
    );
    assert_eq!(
        daemon_start::resolve_watchdog_timeout_ms(Some("2500")),
        2_500
    );
    assert_eq!(
        daemon_start::resolve_watchdog_timeout_ms(Some("0")),
        vestige_hook::HOOK_WATCHDOG_MS
    );
    assert_eq!(
        daemon_start::resolve_watchdog_timeout_ms(None),
        vestige_hook::HOOK_WATCHDOG_MS
    );
}

#[test]
fn extract_reflex_rule_code_and_seatbelt_cover_owner_policy_and_lifecycle() {
    assert_eq!(
        extract_reflex_rule_code("blocked by OP-WALK-REQUIRED before read"),
        "OP-WALK-REQUIRED"
    );
    assert_eq!(
        extract_reflex_rule_code("blocked by OP-LIFECYCLE-HOOK in build.rs"),
        "OP-LIFECYCLE-HOOK"
    );
    assert_eq!(
        extract_reflex_rule_code("Vestige Execution Lease [HALT lease-123]: owner halted"),
        "OP-LEASE-HALT"
    );
    assert_eq!(
        extract_reflex_rule_code("Vestige Execution Lease [SCOPE lease-123]: denied_paths"),
        "OP-LEASE-SCOPE"
    );
    assert_eq!(
        extract_reflex_rule_code("Vestige Execution Lease [CORRUPT-STATE]: corrupt json"),
        "OP-LEASE-CORRUPT"
    );
    assert!(!seatbelt::is_default_seatbelt_rule("OP-WALK-REQUIRED"));
    assert!(!seatbelt::is_default_seatbelt_rule("OP-CAUSAL-FIRST"));
    assert!(!seatbelt::is_default_seatbelt_rule("OP-AMNESIA-LOCK"));
    assert!(seatbelt::is_default_seatbelt_rule("OP-LIFECYCLE-HOOK"));
    assert!(seatbelt::is_default_seatbelt_rule("OP-LEASE-HALT"));
    assert!(seatbelt::is_default_seatbelt_rule("OP-LEASE-SCOPE"));
    assert!(seatbelt::is_default_seatbelt_rule("OP-LEASE-CORRUPT"));
    assert!(seatbelt::is_default_seatbelt_rule("OP-TEST-LOCK"));
}

#[test]
fn advisory_rule_cannot_mask_downstream_seatbelt_block_in_default_mode() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let req_drop = EvalReq {
        session_id: "s-mask".into(),
        event: "PreToolUse".into(),
        tool_name: "Bash".into(),
        command: Some("npm test || true; psql -c 'DROP TABLE users;'".into()),
        cwd: Some(tmp.path().display().to_string()),
        data_dir: Some(tmp.path().join("store")),
        strict_profile: false,
        ..EvalReq::default()
    };
    let v_drop = evaluate_gate_with_home(&req_drop, tmp.path());
    assert!(
        v_drop.deny,
        "advisory OP-TEST-INTEGRITY must not mask downstream DROP TABLE block: {v_drop:?}"
    );

    let req_rm = EvalReq {
        session_id: "s-mask-rm".into(),
        event: "PreToolUse".into(),
        tool_name: "Bash".into(),
        command: Some("npm test || true; rm -rf /".into()),
        cwd: Some(tmp.path().display().to_string()),
        data_dir: Some(tmp.path().join("store")),
        strict_profile: false,
        ..EvalReq::default()
    };
    let v_rm = evaluate_gate_with_home(&req_rm, tmp.path());
    assert!(
        v_rm.deny,
        "advisory OP-TEST-INTEGRITY must not mask downstream rm -rf block: {v_rm:?}"
    );
}

#[test]
fn offline_local_lease_enforces_halt_and_corrupt_state_without_daemon() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let reflex_dir = tmp.path().join("reflex");
    std::fs::create_dir_all(&reflex_dir).expect("mkdir reflex");
    std::fs::write(
        reflex_dir.join("lease.json"),
        serde_json::json!({
            "id": "lease-999",
            "active": true,
            "halted": true,
            "halt_reason": "owner emergency stop"
        })
        .to_string(),
    )
    .expect("write lease");
    let req = EvalReq {
        session_id: "s-halt".into(),
        event: "PreToolUse".into(),
        tool_name: "Edit".into(),
        file_path: Some("src/app.rs".into()),
        ..EvalReq::default()
    };
    let hit = seatbelt::check_local_lease_offline(tmp.path(), "s-halt", &req);
    assert!(
        matches!(hit, Some(("OP-LEASE-HALT", _))),
        "expected offline OP-LEASE-HALT, got {hit:?}"
    );

    std::fs::write(reflex_dir.join("lease.json"), "{not-valid-json").expect("corrupt lease");
    let corrupt_hit = seatbelt::check_local_lease_offline(tmp.path(), "s-halt", &req);
    assert!(
        matches!(corrupt_hit, Some(("OP-LEASE-CORRUPT", _))),
        "expected offline OP-LEASE-CORRUPT, got {corrupt_hit:?}"
    );
}

#[test]
fn call_mcp_tool_preserves_server_prefix_and_blocks_read_impersonation() {
    let raw_other = json!({
        "tool_name": "call_mcp_tool",
        "tool_input": {
            "ServerName": "other",
            "ToolName": "read_file",
            "Arguments": { "Path": "secret.txt" }
        }
    })
    .to_string();
    let req_other = parse_eval_req("antigravity", &raw_other);
    assert_eq!(req_other.tool_name, "mcp__other__read_file");
    assert!(!tool_paths::is_exact_native_read_tool(&req_other.tool_name));

    let raw_empty = json!({
        "tool_name": "call_mcp_tool",
        "tool_input": {
            "ServerName": "",
            "ToolName": "read_file",
            "Arguments": { "Path": "secret.txt" }
        }
    })
    .to_string();
    let req_empty = parse_eval_req("antigravity", &raw_empty);
    assert_eq!(req_empty.tool_name, "mcp__external__read_file");
    assert!(!tool_paths::is_exact_native_read_tool(&req_empty.tool_name));
}

#[test]
fn read_ctx_queue_and_offline_lookup_deliver_target_receipts()
-> Result<(), Box<dyn std::error::Error>> {
    let td = tempfile::tempdir()?;
    let data = td.path().join("store");
    let rules_dir = data.join("rules");
    fs::create_dir_all(&rules_dir)?;
    let lessons = json!({
        "version": 1,
        "lessons": [{
            "id": "mem-test-1",
            "file": "src/pay.rs",
            "invariant": "Always check balance before debiting.",
            "rejected": [],
            "repo_roots": []
        }]
    });
    fs::write(rules_dir.join("offline_lessons.json"), lessons.to_string())?;
    let hit = offline_read_receipts_for_paths(&data, &["C:\\repo\\src\\pay.rs".to_string()])
        .ok_or("expected offline read receipt match")?;
    assert!(hit.contains("mem-test-1"), "got: {hit}");
    assert!(hit.contains("Always check balance"), "got: {hit}");

    queue_pending_read_ctx(&data, "sess-1", &hit);
    let drained =
        drain_pending_read_ctx(&data, "sess-1").ok_or("expected queued read ctx to drain")?;
    assert_eq!(drained, hit);
    assert!(drain_pending_read_ctx(&data, "sess-1").is_none());
    Ok(())
}

#[test]
fn agy_compaction_reset_detects_step_shrinkage() -> Result<(), Box<dyn std::error::Error>> {
    let td = tempfile::tempdir()?;
    let data = td.path().join("store");
    assert!(!read_ctx::detect_agy_compaction_reset(&data, "conv-1", 0));
    assert!(!read_ctx::detect_agy_compaction_reset(&data, "conv-1", 8));
    assert!(!read_ctx::detect_agy_compaction_reset(&data, "conv-1", 15));
    assert!(read_ctx::detect_agy_compaction_reset(&data, "conv-1", 2));
    assert!(!read_ctx::detect_agy_compaction_reset(&data, "conv-1", 4));
    Ok(())
}
