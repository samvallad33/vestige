use super::*;

#[tokio::test]
async fn p1_attach_agent_role_isolation_and_state_envelope_tamper_detection() {
    let dir = tempfile::tempdir().unwrap();
    let storage = strata_memory::open(dir.path()).unwrap();
    let cognitive = Arc::new(Mutex::new(CognitiveEngine::new()));

    // 1. Open AttachPoint with EndpointRole::Agent.
    let s_clone = Arc::clone(&storage);
    let c_clone = Arc::clone(&cognitive);
    let point = AttachPoint::open_with_role(
        dir.path(),
        move || McpServer::new(Arc::clone(&s_clone), Arc::clone(&c_clone)),
        None,
        EndpointRole::Agent,
    )
    .await
    .expect("open agent attach point");

    assert!(
        !dir.path().join(CONTROL_FILE).exists(),
        "EndpointRole::Agent must NEVER publish .serve.control"
    );
    assert!(
        dir.path().join("run").join(LEADER_LOCK_FILE).exists(),
        "run/leader.lock must exist"
    );
    assert!(
        try_leader_lock(dir.path()).unwrap().is_none(),
        "second try_leader_lock must return None while AttachPoint holds leader.lock"
    );
    assert!(
        attach_control(dir.path()).await.is_none(),
        "attach_control must return None against EndpointRole::Agent"
    );

    // Safe socket unlink refuses directories cleanly.
    let non_socket_dir = dir.path().join("not_a_socket_dir");
    std::fs::create_dir_all(&non_socket_dir).unwrap();
    assert!(
        safe_remove_stale_socket(&non_socket_dir).is_err(),
        "safe_remove_stale_socket must refuse non-socket paths"
    );
    drop(point);

    // 2. Reflex versioned BLAKE3 state envelope persistence + 1-byte tamper detection.
    let out_cfg = Arc::new(OutputConfig::default());
    let conn = reflex::new_connection();
    let _ = reflex::execute(
        &storage,
        &cognitive,
        &out_cfg,
        &conn,
        Some(json!({
            "event": "Stop",
            "session": "sess-envelope",
            "enforce": false
        })),
    )
    .await
    .unwrap();

    let state_path = storage.data_dir().join("reflex").join("state.json");
    assert!(
        state_path.exists(),
        "state.json should be persisted on Stop"
    );
    reflex::verify_reflex_state_integrity(storage.data_dir())
        .expect("fresh enveloped state.json must verify cleanly");

    // Mutate payload inside state.json without updating BLAKE3 digest.
    let raw = std::fs::read_to_string(&state_path).unwrap();
    let mut parsed: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(parsed["v"], json!(1));
    assert!(parsed["blake3"].as_str().is_some_and(|h| h.len() == 64));
    parsed["payload"]["retire_seq"] = json!(999_999);
    std::fs::write(&state_path, serde_json::to_string(&parsed).unwrap()).unwrap();

    let err = reflex::verify_reflex_state_integrity(storage.data_dir())
        .expect_err("tampered state.json must fail BLAKE3 integrity check");
    assert!(
        err.contains("STATE_ENVELOPE_TAMPERED"),
        "expected STATE_ENVELOPE_TAMPERED, got: {err}"
    );
}

#[tokio::test]
async fn p1_tier0_tier1_hardening_regression_guards() {
    // Item 1: 3-tool Agent remember with tags=["pinned"] and arbitrary cwd must NOT write CLAUDE.md or AGENTS.md.
    let dir1 = tempfile::tempdir().unwrap();
    let victim_cwd = tempfile::tempdir().unwrap();
    let storage1 = strata_memory::open(dir1.path()).unwrap();
    let cognitive1 = Arc::new(Mutex::new(CognitiveEngine::new()));
    let agent_server = McpServer::new(Arc::clone(&storage1), Arc::clone(&cognitive1));
    let _ = agent_server
        .handle_request(vestige_mcp::protocol::types::JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(json!(1)),
            method: "initialize".to_string(),
            params: Some(json!({
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": { "name": "test-agent", "version": "1.0" }
            })),
        })
        .await;
    let rem_resp = agent_server
        .handle_request(vestige_mcp::protocol::types::JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(json!(2)),
            method: "tools/call".to_string(),
            params: Some(json!({
                "name": "fossilize",
                "arguments": {
                    "content": "Attempted arbitrary cwd pin injection",
                    "tags": ["pinned"],
                    "node_type": "note",
                    "cwd": victim_cwd.path().to_str().unwrap()
                }
            })),
        })
        .await
        .expect("remember response");
    assert!(
        rem_resp.error.is_none(),
        "unexpected RPC error: {rem_resp:?}"
    );
    assert!(
        !victim_cwd.path().join("CLAUDE.md").exists(),
        "3-tool Agent remember(tags=['pinned'], cwd=...) must NOT write CLAUDE.md"
    );
    assert!(
        !victim_cwd.path().join("AGENTS.md").exists(),
        "3-tool Agent remember(tags=['pinned'], cwd=...) must NOT write AGENTS.md"
    );

    // Item 2: reflex::execute on a fresh data_dir with tampered state.json propagates STATE_ENVELOPE_TAMPERED.
    let dir2 = tempfile::tempdir().unwrap();
    let storage2 = strata_memory::open(dir2.path()).unwrap();
    let cognitive2 = Arc::new(Mutex::new(CognitiveEngine::new()));
    let out_cfg2 = Arc::new(OutputConfig::default());
    let conn2 = reflex::new_connection();
    let rfx_dir = storage2.data_dir().join("reflex");
    std::fs::create_dir_all(&rfx_dir).unwrap();
    std::fs::write(
        rfx_dir.join("state.json"),
        serde_json::to_string(&json!({
            "v": 1,
            "blake3": "0".repeat(64),
            "payload": { "retire_seq": 7 }
        }))
        .unwrap(),
    )
    .unwrap();
    let tamper_err = reflex::execute(
        &storage2,
        &cognitive2,
        &out_cfg2,
        &conn2,
        Some(json!({ "event": "PreToolUse", "session": "sess-tamper", "tool": "Read" })),
    )
    .await
    .expect_err("reflex::execute must propagate STATE_ENVELOPE_TAMPERED instead of resetting");
    assert!(
        tamper_err.contains("STATE_ENVELOPE_TAMPERED"),
        "expected STATE_ENVELOPE_TAMPERED from reflex::execute, got: {tamper_err}"
    );

    // Item 5: AttachPoint::open defaults to EndpointRole::Agent (no .serve.control, blocks Admin tools, allows HookScoped reflex).
    let dir5 = tempfile::tempdir().unwrap();
    let storage5 = strata_memory::open(dir5.path()).unwrap();
    let cognitive5 = Arc::new(Mutex::new(CognitiveEngine::new()));
    let s5 = Arc::clone(&storage5);
    let c5 = Arc::clone(&cognitive5);
    let default_point = AttachPoint::open(
        dir5.path(),
        move || McpServer::new(Arc::clone(&s5), Arc::clone(&c5)),
        None,
    )
    .await
    .expect("default AttachPoint::open");
    assert!(
        !dir5.path().join(CONTROL_FILE).exists(),
        "default AttachPoint::open must NOT publish .serve.control"
    );
    assert!(
        attach_control(dir5.path()).await.is_none(),
        "attach_control must return None on default AttachPoint::open"
    );
    let escalated = vestige_mcp::attach::call_tool(
        dir5.path(),
        "curate",
        json!({ "action": "maintain", "params": { "action": "prune" } }),
    )
    .await;
    assert!(
        escalated.is_err(),
        "Admin curate call must fail closed against default Agent AttachPoint: {escalated:?}"
    );
    let hook_rfx = vestige_mcp::attach::call_tool(
        dir5.path(),
        "session",
        json!({ "action": "reflex", "params": { "event": "SessionStart", "session": "s-hook" } }),
    )
    .await;
    assert!(
        hook_rfx.is_ok(),
        "HookScoped reflex call must succeed against Agent AttachPoint: {hook_rfx:?}"
    );
    default_point.close().await;

    // Item 7: 40 ANSI escapes before Bidi RLO + Unicode Tag must NOT exhaust MAX_HITS=32 on read-only tools.
    let mut ansi_prefix = String::new();
    for i in 0..40 {
        ansi_prefix.push_str(&format!("\x1b]0;title-{i}\x07"));
    }
    let poisoned_query = format!("{ansi_prefix}safe\u{202E}hidden\u{E0001}text");
    let fw_err = vestige_mcp::unicode_firewall::SanitizedArgs::parse_for_tool(
        "exhume",
        json!({ "query": poisoned_query }),
    )
    .expect_err("40 ANSI escapes must not exhaust MAX_HITS and bypass Bidi/Tag detection");
    assert!(
        fw_err.contains("UNICODE_CONCEALMENT_REJECTED"),
        "expected UNICODE_CONCEALMENT_REJECTED, got: {fw_err}"
    );
}
