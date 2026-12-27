use super::*;

#[tokio::test]
async fn observatory_bootstrap_and_strata_verify_serve_real_empty_and_live_strata_state() {
    use vestige_telemetry::fnv1a_64;

    let (_dir, storage) = strata();
    let app = router(&storage);

    // 1. Empty Strata store MUST answer 200 OK with nodes: [], edges: [], never 404.
    let empty_reply = own(&app, "GET", "/api/observatory/bootstrap", None).await;
    assert_eq!(empty_reply.status, StatusCode::OK, "{}", empty_reply.body);
    let empty_json = empty_reply.json();
    assert_eq!(empty_json["isStrata"], true, "{empty_json}");
    assert_eq!(empty_json["nodes"].as_array().unwrap().len(), 0);
    assert_eq!(empty_json["edges"].as_array().unwrap().len(), 0);
    assert_eq!(empty_json["mode"], "fast");

    // 2. Populate two linked memories and re-fetch bootstrap + verify endpoints.
    let first = remember(&storage, "Strata causal anchor alpha", &["observatory"]);
    let second = remember(&storage, "Strata derived invariant beta", &["observatory"]);
    link(&storage, &second, &first);

    let live_reply = own(&app, "GET", "/api/observatory/bootstrap", None).await;
    assert_eq!(live_reply.status, StatusCode::OK, "{}", live_reply.body);
    let live = live_reply.json();
    assert_eq!(live["nodes"].as_array().unwrap().len(), 2, "{live}");
    assert_eq!(live["edges"].as_array().unwrap().len(), 1, "{live}");
    assert!(live["headSeq"].as_u64().unwrap() > 0, "{live}");
    assert_eq!(live["headFrameHash"].as_str().unwrap().len(), 64);
    assert_eq!(live["meshDigest"].as_str().unwrap().len(), 64);
    assert_ne!(live["headFrameHash"].as_str().unwrap(), "0".repeat(64));

    let node0 = &live["nodes"][0];
    let id0 = node0["id"].as_str().unwrap();
    let expected_uid = fnv1a_64(id0.as_bytes());
    assert_eq!(node0["uidLo"].as_u64().unwrap(), expected_uid & 0xFFFF_FFFF);
    assert_eq!(node0["uidHi"].as_u64().unwrap(), expected_uid >> 32);
    assert_eq!(node0["sealed"], true);

    let edge0 = &live["edges"][0];
    assert_eq!(edge0["source"], second);
    assert_eq!(edge0["target"], first);
    assert_eq!(edge0["edgeType"], "derived_from");

    // 3. Cryptographic log verification endpoint.
    let verify_reply = own(&app, "GET", "/api/strata/verify", None).await;
    assert_eq!(verify_reply.status, StatusCode::OK, "{}", verify_reply.body);
    let verified = verify_reply.json();
    assert_eq!(verified["verified"], true, "{verified}");
    assert!(verified["error"].is_null(), "{verified}");
    assert!(verified["segments"].as_u64().unwrap() >= 1, "{verified}");
    assert!(verified["frames"].as_u64().unwrap() > 0, "{verified}");
    assert_eq!(
        verified["headFrameHash"], live["headFrameHash"],
        "{verified}"
    );
    assert_eq!(verified["meshDigest"], live["meshDigest"], "{verified}");
    assert!(
        verified["proofHeader"]
            .as_str()
            .unwrap_or("")
            .starts_with("PROOF "),
        "{verified}"
    );
}

#[tokio::test]
async fn event_tx_bridges_real_strata_commits_and_early_udp_without_duplicates() {
    use vestige_telemetry::{EventKind, RuntimeKind, fnv1a_64};

    let (dir, storage) = strata();
    let mem_id = remember(&storage, "real strata commit frame", &["strata"]);
    let (expected_tip, expected_mesh, expected_seq) =
        vestige_mcp::strata_memory::read_store(storage.as_ref(), |store| {
            let h = store.log().head();
            (h.last_frame_hash, store.mesh_digest(), h.last_acked_seq)
        })
        .expect("open strata store");

    let cognitive = Arc::new(tokio::sync::Mutex::new(
        vestige_mcp::cognitive::CognitiveEngine::new(),
    ));
    let (event_tx, _) = tokio::sync::broadcast::channel(32);
    let on_demand = vestige_mcp::dashboard::DashboardOnDemand::new(
        Arc::clone(&storage),
        cognitive,
        event_tx.clone(),
    );

    // Wait briefly for early `.telemetry.udp` socket binding in `DashboardOnDemand::new`.
    let udp_file = dir.path().join(".telemetry.udp");
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
    while !udp_file.is_file() && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(
        udp_file.is_file(),
        "DashboardOnDemand::new must bind .telemetry.udp before HTTP starts"
    );

    // Emit live McpServer-style events over `event_tx` BEFORE HTTP server starts.
    let _ = event_tx.send(
        vestige_mcp::dashboard::events::VestigeEvent::MemoryCreated {
            id: mem_id.clone(),
            content_preview: "real strata commit frame".into(),
            node_type: "fact".into(),
            tags: vec!["strata".into()],
            timestamp: chrono::Utc::now(),
        },
    );
    let _ = event_tx.send(
        vestige_mcp::dashboard::events::VestigeEvent::HookVerdictRecorded {
            hook: "cursor-pre-tool".into(),
            verdict: "deny".into(),
            phase: "PreToolUse".into(),
            reason: "git push --force origin main".into(),
            receipt_id: None,
            timestamp: chrono::Utc::now(),
        },
    );

    // Emit a native UDP frame using the early-bound `.telemetry.udp` file.
    let mut pre = vestige_mcp::dashboard::state::zeroed_pre_tool_use_payload();
    pre.runtime_id = RuntimeKind::Antigravity as u8;
    pre.latency_us = 17;
    pre.set_rule_id("OP-004");
    pre.set_target_preview(b"git reset --hard");
    let udp_frame = vestige_telemetry::TelemetryFrame::from_pre_tool_use(0, 0, &pre);
    vestige_mcp::dashboard::state::emit_udp_telemetry_nonblocking(dir.path(), &udp_frame);

    let wait_deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
    while on_demand.replay_telemetry().len() < 3 && tokio::time::Instant::now() < wait_deadline {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    let frames = on_demand.replay_telemetry();
    assert_eq!(
        frames.len(),
        3,
        "each event must be converted once with zero duplicate loops"
    );

    let commit_frame = frames
        .iter()
        .find(|f| f.kind() == EventKind::StrataCommit)
        .expect("StrataCommit frame");
    let commit = commit_frame.as_strata_commit().unwrap();
    assert_eq!(commit.merkle_tip, expected_tip);
    assert_eq!(commit.receipt_id, expected_mesh);
    assert_eq!(
        commit.parent_edge_ids,
        [fnv1a_64(mem_id.as_bytes()), expected_seq, 0, 0]
    );
    assert_eq!(commit.crypto_suite, 1);

    let hook_frame = frames
        .iter()
        .filter_map(|f| f.as_pre_tool_use())
        .find(|p| p.runtime_id == RuntimeKind::Cursor as u8)
        .expect("Cursor HookVerdictRecorded frame");
    assert_eq!(hook_frame.latency_us, 0, "must never fake 1_000 us");
    assert_eq!(
        &hook_frame.rule_id[..usize::from(hook_frame.rule_id_len)],
        b"cursor-pre-tool"
    );
    let (preview, plen) = hook_frame.target_preview_flat();
    assert_eq!(&preview[..plen], b"git push --force origin main");
}

#[tokio::test]
async fn native_gate_and_reflex_post_tool_use_emit_real_udp_telemetry_frames() {
    use vestige_telemetry::{EventKind, GateVerdict, RuntimeKind, decode_hex_32, fnv1a_64};

    let (dir, storage) = strata();
    let (_app, state) = vestige_mcp::dashboard::build_router(Arc::clone(&storage), None, PORT);
    let udp_addr = vestige_mcp::dashboard::bind_test_udp_listener(state.clone()).await;
    std::fs::write(dir.path().join(".telemetry.udp"), udp_addr.to_string()).unwrap();

    // 1. Native pre-tool gate evaluation -> receipt + UDP OperatorPreToolUse frame.
    let req = vestige_core::GuardEvalRequest {
        event: "PreToolUse".into(),
        runtime: "codex".into(),
        tool_name: "Bash".into(),
        command: Some("git push --force origin main".into()),
        cwd: Some("/workspace".into()),
        authority: vestige_core::GuardAuthority::Agent,
        session_id: "sess-gate-live-9".into(),
        deterministic_rule_hit: None,
        file_path: None,
        payload_json: String::new(),
        ..Default::default()
    };
    let verdict = vestige_mcp::native_gate::evaluate_gate_request(req.clone());
    assert!(
        verdict.latency_us >= 1,
        "expected real measured latency >= 1 us"
    );
    let op_home = tempfile::tempdir().unwrap();
    let receipt_path = vestige_mcp::native_gate::today_receipts_path(op_home.path());
    let receipt =
        vestige_mcp::native_gate::append_receipt_o1(&receipt_path, &req, &verdict).unwrap();
    vestige_mcp::native_gate::emit_pre_tool_telemetry_to_dir(
        dir.path(),
        &req,
        &verdict,
        Some(&receipt),
    );

    // 2. Reflex PostToolUse -> UDP OperatorPostToolUse frame.
    let conn = vestige_mcp::tools::reflex::new_connection();
    let cog = Arc::new(tokio::sync::Mutex::new(
        vestige_mcp::cognitive::CognitiveEngine::new(),
    ));
    let out_cfg = Arc::new(vestige_core::OutputConfig::default());
    let _ = vestige_mcp::tools::reflex::execute_with(
        &storage,
        &cog,
        &out_cfg,
        &conn,
        Some(serde_json::json!({
            "action": "hook",
            "event": "PostToolUse",
            "host": "cursor",
            "session": "sess-reflex-77",
            "tool": "Bash",
            "command": "cargo test -p vestige-mcp",
            "file": "crates/vestige-mcp/src/dashboard/state.rs",
            "stdout": "test result: ok. 29 passed; 0 failed",
            "tool_response": { "exitCode": 0 }
        })),
        op_home.path(),
    )
    .await
    .unwrap();

    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
    while state.replay_telemetry().len() < 2 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    let frames = state.replay_telemetry();

    let pre_frame = frames
        .iter()
        .find(|f| {
            f.kind() == EventKind::OperatorPreToolUse
                && f.as_pre_tool_use()
                    .is_some_and(|p| p.session_hash == fnv1a_64(b"sess-gate-live-9"))
        })
        .expect("native_gate PreToolUse UDP frame");
    let pre = pre_frame.as_pre_tool_use().unwrap();
    assert_eq!(pre.runtime_id, RuntimeKind::Codex as u8);
    assert_eq!(pre.verdict, GateVerdict::Block as u8);
    assert!(pre.latency_us >= 1);
    assert_eq!(&pre.rule_id[..usize::from(pre.rule_id_len)], b"OP-004");
    assert_eq!(&pre.owasp_asi[..usize::from(pre.owasp_asi_len)], b"ASI04");
    assert_eq!(pre.receipt_digest, decode_hex_32(&receipt.digest));
    let (tprev, tlen) = pre.target_preview_flat();
    assert_eq!(&tprev[..tlen], b"git push --force origin main");

    let post_frame = frames
        .iter()
        .find(|f| f.kind() == EventKind::OperatorPostToolUse)
        .expect("reflex PostToolUse UDP frame");
    let post = post_frame.as_post_tool_use().unwrap();
    assert_eq!(post.runtime_id, RuntimeKind::Cursor as u8);
    assert_eq!(post.exit_code, 0);
    assert_eq!(post.session_hash, fnv1a_64(b"sess-reflex-77"));
    assert_eq!(
        &post.tool_label[..usize::from(post.tool_label_len)],
        b"Bash"
    );
    assert_eq!(
        &post.stdout_diff_slice[..usize::from(post.slice_len)],
        b"test result: ok. 29 passed; 0 failed"
    );
    assert!(post.touched_count >= 1);

    state.stop();
}

#[tokio::test]
async fn observatory_bootstrap_enriches_anchors_sessions_contradictions_and_verify_commands() {
    let (dir, storage) = strata();

    let upstream = storage
        .ingest(IngestInput {
            content: "Enforce deterministic gate receipts\nFull body for `crates/vestige-mcp/src/tools/precedent.rs`".to_string(),
            node_type: "rule".to_string(),
            tags: vec![
                "symbol:build_item".to_string(),
                "commit:a35ab7d".to_string(),
                "project:vestige".to_string(),
            ],
            ..Default::default()
        })
        .unwrap()
        .id;

    let tagged = storage
        .ingest(IngestInput {
            content: "Keep Observatory bootstrap single-round-trip".to_string(),
            node_type: "decision".to_string(),
            tags: vec![
                "file:crates/vestige-mcp/src/dashboard/handlers.rs".to_string(),
                "symbol:get_observatory_bootstrap".to_string(),
                "project:vestige".to_string(),
            ],
            ..Default::default()
        })
        .unwrap()
        .id;

    let now = chrono::Utc::now();
    storage
        .save_connection(&vestige_core::ConnectionRecord {
            source_id: tagged.clone(),
            target_id: upstream.clone(),
            strength: 0.95,
            link_type: "corrects".to_string(),
            created_at: now,
            last_activated: now,
            activation_count: 1,
        })
        .unwrap();

    let reflex_dir = dir.path().join("reflex");
    std::fs::create_dir_all(&reflex_dir).unwrap();
    let sessions_payload = serde_json::json!({
        "sess-wave2a-1": {
            "turn": 4,
            "touched": 1_797_120_000_i64,
            "contexts": {
                "": {
                    "held": [
                        [upstream, { "turn": 1, "via": "hook", "chars": 80, "hashes": [] }],
                        [tagged, { "turn": 2, "via": "recall", "chars": 64, "hashes": [] }]
                    ],
                    "touched": 1_797_120_000_i64
                }
            }
        }
    });
    std::fs::write(
        reflex_dir.join("sessions.json"),
        serde_json::to_string(&sessions_payload).unwrap(),
    )
    .unwrap();

    let app = router(&storage);
    let reply = own(&app, "GET", "/api/observatory/bootstrap", None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let body = reply.json();

    assert_eq!(
        body["verifyCommands"]["commitProofCli"],
        "vestige verify-proof --repo . --commit HEAD"
    );
    assert_eq!(
        body["verifyCommands"]["strataVerifyEndpoint"],
        "/api/strata/verify"
    );

    let nodes = body["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(), 2);
    let up_node = nodes.iter().find(|n| n["id"] == upstream).unwrap();
    assert_eq!(up_node["headline"], "Enforce deterministic gate receipts");
    assert_eq!(
        up_node["fileAnchor"],
        "crates/vestige-mcp/src/tools/precedent.rs"
    );
    assert_eq!(up_node["symbolAnchor"], "build_item");
    assert_eq!(up_node["commitAnchor"], "a35ab7d");
    assert_eq!(up_node["projectAnchor"], "vestige");
    assert_eq!(up_node["isSuppressed"], false);

    let tag_node = nodes.iter().find(|n| n["id"] == tagged).unwrap();
    assert_eq!(
        tag_node["fileAnchor"],
        "crates/vestige-mcp/src/dashboard/handlers.rs"
    );
    assert_eq!(tag_node["symbolAnchor"], "get_observatory_bootstrap");

    let sessions = body["activeSessions"].as_array().unwrap();
    assert_eq!(sessions.len(), 1, "{body}");
    assert_eq!(sessions[0]["sessionId"], "sess-wave2a-1");
    assert_eq!(sessions[0]["lastActiveMs"], 1_797_120_000_000_i64);
    let injected = sessions[0]["injectedMemoryIds"].as_array().unwrap();
    assert_eq!(injected.len(), 2);

    let contradictions = body["contradictions"].as_array().unwrap();
    assert_eq!(contradictions.len(), 1, "{body}");
    assert_eq!(contradictions[0]["relation"], "corrects");
}

#[tokio::test]
async fn observatory_why_explains_stops_memories_and_files_with_causal_lineage() {
    use vestige_telemetry::fnv1a_64;

    let (dir, storage) = strata();
    let root_cause = storage
        .ingest(IngestInput {
            content: "Root Strata invariant on precedent fields".to_string(),
            node_type: "rule".to_string(),
            tags: vec!["file:crates/vestige-mcp/src/tools/precedent.rs".to_string()],
            ..Default::default()
        })
        .unwrap()
        .id;
    let mid_anchor = storage
        .ingest(IngestInput {
            content: "Mid causal node wiring Observatory bootstrap".to_string(),
            node_type: "decision".to_string(),
            tags: vec!["file:crates/vestige-mcp/src/dashboard/handlers.rs".to_string()],
            ..Default::default()
        })
        .unwrap()
        .id;
    let leaf_dep = storage
        .ingest(IngestInput {
            content:
                "Downstream HTTP router registration in `crates/vestige-mcp/src/dashboard/mod.rs`"
                    .to_string(),
            node_type: "fact".to_string(),
            tags: vec![],
            ..Default::default()
        })
        .unwrap()
        .id;

    // Causal chain: root_cause -> mid_anchor -> leaf_dep
    link(&storage, &root_cause, &mid_anchor);
    link(&storage, &mid_anchor, &leaf_dep);

    let reflex_dir = dir.path().join("reflex");
    std::fs::create_dir_all(&reflex_dir).unwrap();
    std::fs::write(
        reflex_dir.join("sessions.json"),
        serde_json::json!({
            "sess-why-9": {
                "touched": 1_797_120_500_i64,
                "injectedMemoryIds": [root_cause]
            }
        })
        .to_string(),
    )
    .unwrap();

    let app = router(&storage);

    // Case A: Agent tool call / STOP verdict explanation (synthesized live frame before disk flush)
    let stop_reply = own(
        &app,
        "GET",
        "/api/observatory/why?rule=OP-006&target=crates/vestige-mcp/src/dashboard/handlers.rs&session=sess-why-9",
        None,
    )
    .await;
    assert_eq!(stop_reply.status, StatusCode::OK, "{}", stop_reply.body);
    let stop_why = stop_reply.json();
    assert_eq!(stop_why["focusKind"], "stop");
    assert_eq!(stop_why["verdict"]["decision"], "STOP");
    assert_eq!(stop_why["verdict"]["processSpawned"], false);
    assert_eq!(stop_why["verdict"]["ruleId"], "OP-006");
    let stop_inputs = stop_why["inputs"].as_array().unwrap();
    let firing_rule = stop_inputs
        .iter()
        .find(|i| i["kind"] == "rule" && i["relation"] == "firing_rule")
        .expect("firing_rule input");
    let expected_rule_uid = fnv1a_64(b"OP-006");
    assert_eq!(
        firing_rule["uidLo"].as_u64().unwrap(),
        expected_rule_uid & 0xFFFF_FFFF
    );
    assert_eq!(
        firing_rule["uidHi"].as_u64().unwrap(),
        expected_rule_uid >> 32
    );
    assert!(
        stop_inputs.iter().any(|i| i["kind"] == "memory"
            && i["id"] == root_cause
            && i["relation"] == "hydrated_in_session"),
        "expected session-hydrated memory in inputs: {stop_why}"
    );
    assert!(
        stop_inputs.iter().any(|i| i["kind"] == "memory"
            && i["id"] == mid_anchor
            && i["relation"] == "file_context"),
        "expected file-anchored memory in inputs: {stop_why}"
    );
    assert!(
        stop_why["blastRadius"]["affectedFiles"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!(
                "crates/vestige-mcp/src/dashboard/handlers.rs"
            ))
    );

    // Case B1: Strata memory slab causal lineage (upstream cause + downstream blast radius)
    let mem_reply = own(
        &app,
        "GET",
        &format!("/api/observatory/why?memory_id={mid_anchor}"),
        None,
    )
    .await;
    assert_eq!(mem_reply.status, StatusCode::OK, "{}", mem_reply.body);
    let mem_why = mem_reply.json();
    assert_eq!(mem_why["focusKind"], "memory");
    assert_eq!(mem_why["verdict"]["decision"], "COMMITTED");
    assert_eq!(mem_why["verdict"]["processSpawned"], false);
    assert_eq!(
        mem_why["verdict"]["detail"],
        "Persisted in Strata append-only causal log"
    );
    let mem_inputs = mem_why["inputs"].as_array().unwrap();
    assert!(
        mem_inputs
            .iter()
            .any(|i| i["id"] == root_cause && i["relation"] == "upstream_cause"),
        "expected upstream cause in inputs: {mem_why}"
    );
    let deps = mem_why["blastRadius"]["dependentMemories"]
        .as_array()
        .unwrap();
    assert!(
        deps.iter().any(|d| d["id"] == leaf_dep),
        "expected downstream dependent memory in blastRadius: {mem_why}"
    );
    let files = mem_why["blastRadius"]["affectedFiles"].as_array().unwrap();
    assert!(files.contains(&serde_json::json!(
        "crates/vestige-mcp/src/dashboard/handlers.rs"
    )));
    assert!(files.contains(&serde_json::json!(
        "crates/vestige-mcp/src/dashboard/mod.rs"
    )));

    // Case A2: Allowed command explanation returns emerald `focusKind: "allow"` (never crimson `"stop"`!)
    let allow_reply = own(
        &app,
        "GET",
        "/api/observatory/why?decision=ALLOW&target=crates/vestige-mcp/src/dashboard/handlers.rs&session=sess-why-9",
        None,
    )
    .await;
    assert_eq!(allow_reply.status, StatusCode::OK, "{}", allow_reply.body);
    let allow_why = allow_reply.json();
    assert_eq!(
        allow_why["focusKind"],
        serde_json::json!("allow"),
        "allowed command must return focusKind='allow', got: {allow_why}"
    );
    assert_ne!(
        allow_why["verdict"]["decision"],
        serde_json::json!("STOP"),
        "allowed command must never synthesize STOP verdict: {allow_why}"
    );

    // Case B2: File filter focus
    let file_reply = own(
        &app,
        "GET",
        "/api/observatory/why?file=crates/vestige-mcp/src/dashboard/handlers.rs",
        None,
    )
    .await;
    assert_eq!(file_reply.status, StatusCode::OK, "{}", file_reply.body);
    assert_eq!(file_reply.json()["focusKind"], "file");
}
