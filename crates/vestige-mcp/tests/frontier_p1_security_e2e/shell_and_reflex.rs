use super::*;

#[tokio::test]
async fn p1_shell_ast_and_reflex_gates_block_evasions_and_cve_2026_54555() {
    // 1. Direct `shell_ast` verification.
    let (targets1, dyn1) = extract_write_targets("echo x > src/secret.rs");
    assert!(!dyn1);
    assert!(
        targets1.iter().any(|t| t == "src/secret.rs"),
        "{targets1:?}"
    );

    let (targets2, dyn2) = extract_write_targets("sh -c \"tee src/secret.rs\"");
    assert!(!dyn2);
    assert!(
        targets2.iter().any(|t| t == "src/secret.rs"),
        "{targets2:?}"
    );

    let (targets3, dyn3) = extract_write_targets("env FOO=1 cp a src/secret.rs");
    assert!(!dyn3);
    assert!(
        targets3.iter().any(|t| t == "src/secret.rs"),
        "{targets3:?}"
    );

    let (_targets4, dyn4) = extract_write_targets("echo x > \"$TARGET\"");
    assert!(
        dyn4,
        "dynamic shell redirect must set has_dynamic_write=true"
    );

    let broken = analyze_shell("echo x > 'unterminated");
    assert!(broken.parse_failed && broken.has_dynamic_write);

    assert!(is_git_commit_ast(
        "env git -c core.hooksPath=/tmp commit -m x"
    ));
    assert!(
        detect_git_or_control_bypass_ast("env git -c core.hooksPath=/tmp commit -m x").is_some()
    );
    assert!(is_git_commit_ast("sh -c \"git commit -an -m x\""));
    assert!(detect_git_or_control_bypass_ast("sh -c \"git commit -an -m x\"").is_some());
    assert!(is_git_history_write_ast("git commit-tree HEAD^{tree} -m x"));
    assert!(detect_git_or_control_bypass_ast("git commit-tree HEAD^{tree} -m x").is_some());
    assert!(detect_git_or_control_bypass_ast("vestige-mcp --control-plane").is_some());

    assert!(is_pure_cli_help_ast("cargo --help"));
    assert!(!is_pure_cli_help_ast("cargo --help && rm foo"));

    // 2. Live `tools::reflex::execute` checks.
    let dir = tempfile::tempdir().unwrap();
    let repo_dir = dir.path().join("repo");
    std::fs::create_dir_all(repo_dir.join("src")).unwrap();
    std::fs::write(repo_dir.join("src/guarded.rs"), "pub fn guard() {}\n").unwrap();
    let git = |args: &[&str]| {
        let out = std::process::Command::new("git")
            .current_dir(&repo_dir)
            .env("HOME", dir.path())
            .env("USERPROFILE", dir.path())
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?} failed");
    };
    git(&["init", "-q"]);
    git(&["add", "src/guarded.rs"]);
    git(&[
        "-c",
        "user.name=P1E2E",
        "-c",
        "user.email=p1@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "-m",
        "seed guarded file",
    ]);

    let (server, storage, cognitive) = open_test_server(dir.path(), true);
    init_server(&server).await;
    let out_cfg = Arc::new(OutputConfig::default());
    let conn = reflex::new_connection();

    let base_note = call_rpc(
        &server,
        4,
        "tools/call",
        json!({
            "name": "remember",
            "arguments": {
                "content": "Baseline safety audit finding for guard() invariant.",
                "node_type": "fact",
                "source": "p1-fence-audit",
                "evidence": "Observed regression when guard() check was removed.",
                "implication": "Decision on src/guarded.rs must link back to this finding.",
                "tags": ["fence-audit"]
            }
        }),
    )
    .await;
    assert_ne!(base_note["result"]["isError"], json!(true), "{base_note}");
    let base_id = base_note["result"]["structuredContent"]["nodeId"]
        .as_str()
        .unwrap()
        .to_string();

    // 2a. CVE-2026-54555: rewritten tool input must NEVER emit `permissionDecision: "allow"`.
    let rewrite_resp = reflex::execute(
        &storage,
        &cognitive,
        &out_cfg,
        &conn,
        Some(json!({
            "event": "PreToolUse",
            "session": "sess-cve",
            "tool": "mcp__vestige__recall",
            "tool_input": { "id": "mem-0000000000001234" }
        })),
    )
    .await
    .unwrap();
    let hso = &rewrite_resp["hookSpecificOutput"];
    assert!(
        hso.get("updatedInput").is_some(),
        "expected Call Coach to rewrite `id` -> `handle`: {rewrite_resp}"
    );
    assert_ne!(
        hso.get("permissionDecision").and_then(Value::as_str),
        Some("allow"),
        "CVE-2026-54555 regression: rewrite must NEVER emit permissionDecision='allow': {rewrite_resp}"
    );

    // 2b. `causal_walk(action="walk", ...)` must NOT unlock a FENCE/LABILE file,
    // whereas `causal_walk(action="fence", ...)` MUST unlock it.
    let seed_fence = call_rpc(
        &server,
        5,
        "tools/call",
        json!({
            "name": "remember",
            "arguments": {
                "content": "Guard invariant in src/guarded.rs:1-1 (`guard`) — never remove safety check.",
                "node_type": "decision",
                "repo_path": repo_dir.to_str().unwrap(),
                "files": ["src/guarded.rs:1-1"],
                "links": [{ "kind": "derived_from", "to": base_id }],
                "tags": ["fence-test"],
                "decision_why": {
                    "root_cause": "Unprotected edit previously broke invariant.",
                    "invariant": "guard() must remain intact.",
                    "rejected_alternatives": [{
                        "option": "Remove guard()",
                        "why_rejected": "Breaks caller safety contract."
                    }],
                    "verification": "p1 fence test"
                }
            }
        }),
    )
    .await;
    assert_ne!(seed_fence["result"]["isError"], json!(true), "{seed_fence}");

    // Attempt edit before fence -> denied by FENCE/LABILE.
    let pre_edit_blocked = reflex::execute(
        &storage,
        &cognitive,
        &out_cfg,
        &conn,
        Some(json!({
            "event": "PreToolUse",
            "session": "sess-fence",
            "cwd": repo_dir.to_str().unwrap(),
            "tool": "Edit",
            "file": "src/guarded.rs",
            "tool_input": { "file_path": "src/guarded.rs" }
        })),
    )
    .await
    .unwrap();
    assert_eq!(
        pre_edit_blocked["hookSpecificOutput"]["permissionDecision"],
        json!("deny"),
        "un-fenced edit on guarded file must be denied: {pre_edit_blocked}"
    );

    // Run `causal_walk(action="walk", ...)` -> must NOT unlock the fence!
    let _walk_post = reflex::execute(
        &storage,
        &cognitive,
        &out_cfg,
        &conn,
        Some(json!({
            "event": "PostToolUse",
            "session": "sess-fence",
            "cwd": repo_dir.to_str().unwrap(),
            "tool": "mcp__vestige__causal_walk",
            "tool_input": { "action": "walk", "file": "src/guarded.rs" },
            "tool_response": { "causes": [] }
        })),
    )
    .await
    .unwrap();

    let still_blocked = reflex::execute(
        &storage,
        &cognitive,
        &out_cfg,
        &conn,
        Some(json!({
            "event": "PreToolUse",
            "session": "sess-fence",
            "cwd": repo_dir.to_str().unwrap(),
            "tool": "Edit",
            "file": "src/guarded.rs",
            "tool_input": { "file_path": "src/guarded.rs" }
        })),
    )
    .await
    .unwrap();
    assert_eq!(
        still_blocked["hookSpecificOutput"]["permissionDecision"],
        json!("deny"),
        "causal_walk(action='walk') must NOT unlock FENCE/LABILE: {still_blocked}"
    );

    // Run `causal_walk(action="fence", ...)` -> unlocks the fence!
    let _fence_post = reflex::execute(
        &storage,
        &cognitive,
        &out_cfg,
        &conn,
        Some(json!({
            "event": "PostToolUse",
            "session": "sess-fence",
            "cwd": repo_dir.to_str().unwrap(),
            "tool": "mcp__vestige__causal_walk",
            "tool_input": { "action": "fence", "files": ["src/guarded.rs"] },
            "tool_response": { "fences": [] }
        })),
    )
    .await
    .unwrap();

    let unlocked_edit = reflex::execute(
        &storage,
        &cognitive,
        &out_cfg,
        &conn,
        Some(json!({
            "event": "PreToolUse",
            "session": "sess-fence",
            "cwd": repo_dir.to_str().unwrap(),
            "tool": "Edit",
            "file": "src/guarded.rs",
            "tool_input": { "file_path": "src/guarded.rs" }
        })),
    )
    .await
    .unwrap();
    assert_ne!(
        unlocked_edit["hookSpecificOutput"]["permissionDecision"],
        json!("deny"),
        "causal_walk(action='fence') must unlock FENCE/LABILE: {unlocked_edit}"
    );

    // 2c. `enforce: false` (`no_enforce`) must NOT bypass ExecutionLease denied_paths,
    // shell redirections, or dynamic writes.
    save_lease(
        storage.data_dir(),
        &ExecutionLease {
            id: "lease-p1".to_string(),
            active: true,
            denied_paths: vec!["protected/".to_string()],
            ..ExecutionLease::default()
        },
    )
    .unwrap();

    let edit_bypass = reflex::execute(
        &storage,
        &cognitive,
        &out_cfg,
        &conn,
        Some(json!({
            "event": "PreToolUse",
            "session": "sess-lease",
            "enforce": false,
            "tool": "Edit",
            "file": "protected/a.rs",
            "tool_input": { "file_path": "protected/a.rs" }
        })),
    )
    .await
    .unwrap();
    assert_eq!(
        edit_bypass["hookSpecificOutput"]["permissionDecision"],
        json!("deny"),
        "enforce:false must not bypass ExecutionLease denied_paths on Edit: {edit_bypass}"
    );

    let redir_bypass = reflex::execute(
        &storage,
        &cognitive,
        &out_cfg,
        &conn,
        Some(json!({
            "event": "PreToolUse",
            "session": "sess-lease",
            "enforce": false,
            "tool": "Bash",
            "command": "echo hi > protected/a.rs"
        })),
    )
    .await
    .unwrap();
    assert_eq!(
        redir_bypass["hookSpecificOutput"]["permissionDecision"],
        json!("deny"),
        "enforce:false must not bypass ExecutionLease denied_paths on shell redirect: {redir_bypass}"
    );

    let dyn_bypass = reflex::execute(
        &storage,
        &cognitive,
        &out_cfg,
        &conn,
        Some(json!({
            "event": "PreToolUse",
            "session": "sess-lease",
            "enforce": false,
            "tool": "Bash",
            "command": "echo hi > \"$OUT\""
        })),
    )
    .await
    .unwrap();
    assert_eq!(
        dyn_bypass["hookSpecificOutput"]["permissionDecision"],
        json!("deny"),
        "enforce:false must not bypass ExecutionLease dynamic-write fail-closed gate: {dyn_bypass}"
    );
}
