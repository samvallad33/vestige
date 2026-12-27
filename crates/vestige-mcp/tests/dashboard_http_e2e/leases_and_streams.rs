use super::*;

// ---------------------------------------------------------------------------
// B29: a dashboard only `vestige dashboard` runs asked for stops with the last.
// ---------------------------------------------------------------------------

pub(super) fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

pub(super) async fn answers(port: u16) -> bool {
    tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .is_ok()
}

pub(super) fn on_demand(storage: &Arc<Storage>) -> vestige_mcp::dashboard::DashboardOnDemand {
    let cognitive = Arc::new(tokio::sync::Mutex::new(
        vestige_mcp::cognitive::CognitiveEngine::new(),
    ));
    let (event_tx, _) = tokio::sync::broadcast::channel(16);
    vestige_mcp::dashboard::DashboardOnDemand::new(Arc::clone(storage), cognitive, event_tx)
}

#[tokio::test]
async fn a_leased_dashboard_stops_with_its_last_lease() {
    let (_dir, storage) = strata();
    let dashboard = on_demand(&storage);
    let port = free_port();

    let first = dashboard.lease(port).await.unwrap();
    let second = dashboard.lease(free_port()).await.unwrap();
    assert_eq!(first.port, port);
    assert_eq!(second.port, port, "a second lease shares the running port");
    assert!(answers(port).await);

    second.release().await;
    assert!(answers(port).await, "one lease still holds it");
    first.release().await;
    let release_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while answers(port).await {
        assert!(
            std::time::Instant::now() < release_deadline,
            "the listener outlived its last lease"
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    // Dropping a lease (the attach connection closing) releases it too, and
    // the port serves again on the next request.
    let again = dashboard.lease(port).await.unwrap();
    assert!(answers(port).await);
    drop(again);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while answers(port).await {
        assert!(
            std::time::Instant::now() < deadline,
            "a dropped lease kept it serving"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn a_dashboard_this_process_asked_for_outlives_leases() {
    let (_dir, storage) = strata();
    let dashboard = on_demand(&storage);
    let port = free_port();

    assert_eq!(dashboard.ensure(port).await.unwrap(), port);
    let lease = dashboard.lease(free_port()).await.unwrap();
    assert_eq!(lease.port, port);
    lease.release().await;
    assert!(
        answers(port).await,
        "VESTIGE_DASHBOARD_ENABLED's dashboard stopped"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn sanhedrin_symlinked_latest_json_returns_forbidden() {
    let (_dir, storage) = strata();
    let app = router(&storage);
    // 6. Symlinked `latest.json` in `VESTIGE_SANHEDRIN_STATE_DIR` returns 403 FORBIDDEN!
    {
        let sanh_dir = tempfile::tempdir().expect("sanh tempdir");
        let target_secret = sanh_dir.path().join("outside.json");
        std::fs::write(&target_secret, r#"{"receiptId":"stolen"}"#).unwrap();
        std::os::unix::fs::symlink(&target_secret, sanh_dir.path().join("latest.json")).unwrap();
        // SAFETY: isolated test directory override for Sanhedrin latest.json symlink check.
        unsafe {
            std::env::set_var("VESTIGE_SANHEDRIN_STATE_DIR", sanh_dir.path());
        }
        let latest_res = own(&app, "GET", "/api/sanhedrin/latest", None).await;
        let appeal_res = own(
            &app,
            "POST",
            "/api/sanhedrin/appeal",
            Some(r#"{"reason":"stale","note":"test"}"#),
        )
        .await;
        // SAFETY: restoring env immediately after handler check.
        unsafe {
            std::env::remove_var("VESTIGE_SANHEDRIN_STATE_DIR");
        }
        assert_eq!(latest_res.status, StatusCode::FORBIDDEN);
        assert_eq!(appeal_res.status, StatusCode::FORBIDDEN);
    }
}

#[tokio::test]
async fn observatory_coop_coep_cinema_proof_frame_and_precedent_execution_fields() {
    let (_dir, storage) = strata();
    let app = router(&storage);

    // 1. Observatory bootstrap endpoint carries COOP + COEP isolation headers.
    let req = Request::builder()
        .method("GET")
        .uri("/api/observatory/bootstrap")
        .header("host", HOST)
        .header("origin", OWN_ORIGIN)
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("cross-origin-opener-policy")
            .and_then(|v| v.to_str().ok()),
        Some("same-origin")
    );
    assert_eq!(
        resp.headers()
            .get("cross-origin-embedder-policy")
            .and_then(|v| v.to_str().ok()),
        Some("require-corp")
    );
    let csp_hdr = resp
        .headers()
        .get("content-security-policy")
        .and_then(|v| v.to_str().ok())
        .expect("content-security-policy header must be present");
    assert!(
        csp_hdr.contains("'wasm-unsafe-eval'"),
        "CSP must allow WebAssembly instantiation ('wasm-unsafe-eval'): {csp_hdr}"
    );
    assert!(
        csp_hdr.contains("worker-src 'self' blob:"),
        "CSP must allow WebAssembly worker blobs (worker-src 'self' blob:): {csp_hdr}"
    );

    // Missing static `.js` and `.wasm` assets MUST return 404 Not Found (never 200 SPA HTML).
    for missing_asset in [
        "/dashboard/_app/immutable/chunks/nonexistent_missing_chunk.js",
        "/dashboard/wasm/nonexistent_missing_module.wasm",
    ] {
        let asset_res = own(&app, "GET", missing_asset, None).await;
        assert_eq!(
            asset_res.status,
            StatusCode::NOT_FOUND,
            "missing static asset `{missing_asset}` must return 404, got {}: {}",
            asset_res.status,
            asset_res.body
        );
    }

    // Intact populated Strata store must report `status: "healthy"` on `/api/health`.
    let _health_mem = remember(
        &storage,
        "Intact Strata log health check record",
        &["health-probe"],
    );
    let health_res = own(&app, "GET", "/api/health", None).await;
    assert_eq!(health_res.status, StatusCode::OK, "{}", health_res.body);
    let health_json = health_res.json();
    assert_eq!(
        health_json["status"],
        serde_json::json!("healthy"),
        "intact Strata store must report healthy status: {health_json}"
    );

    // 2. cinema_proof_frame shapes ALLOW vs STOP frames strictly without spawning external processes.
    let allow_frame = vestige_mcp::dashboard::handlers::cinema_proof_frame(&serde_json::json!({
        "decision": "ALLOW",
    }));
    assert_eq!(allow_frame["stop"], serde_json::json!(false));
    assert_eq!(allow_frame["kind"], serde_json::json!("not-stop"));

    let digest_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let stop_frame = vestige_mcp::dashboard::handlers::cinema_proof_frame(&serde_json::json!({
        "decision": "STOP",
        "digest": digest_hex,
        "commitment": "OP-006",
        "chain_break": false,
    }));
    assert_eq!(stop_frame["stop"], serde_json::json!(true));
    assert_eq!(stop_frame["kind"], serde_json::json!("stop"));
    assert_eq!(
        stop_frame["proof_handle"],
        serde_json::json!("op-receipt-0123456789abcdef")
    );
    assert_eq!(stop_frame["tool_process_created"], serde_json::json!(false));

    // 3. precedent::execute_wide_in_home preserves execution fields, derives runtime, and masks secrets.
    let op_home = tempfile::tempdir().unwrap();
    let receipts_dir = op_home.path().join("receipts");
    std::fs::create_dir_all(&receipts_dir).unwrap();
    let today_file = receipts_dir.join(format!("{}.jsonl", chrono::Utc::now().format("%Y-%m-%d")));
    let rec = serde_json::json!({
        "ts": chrono::Utc::now().to_rfc3339(),
        "decision": "STOP",
        "source": "vestige-hook:cursor",
        "session": "sess-exec-fields",
        "cwd": op_home.path().to_string_lossy(),
        "tool": "Bash",
        "action_preview": "curl api",
        "rule": "OP-006",
        "commitment": "OP-006",
        "why": "blocked command",
        "owasp_asi": "ASI01",
        "latency_us": 142,
        "event": "PreToolUse",
        "target": "deploy token=testval123",
        "command": "curl api_key=testval123 https://example.com",
        "call": "Bash(deploy)",
        "provider_id": "anthropic",
        "prev": "0".repeat(64),
        "digest": digest_hex,
    });
    std::fs::write(
        &today_file,
        format!("{}\n", serde_json::to_string(&rec).unwrap()),
    )
    .unwrap();

    let wide = vestige_mcp::tools::precedent::execute_wide_in_home(
        op_home.path(),
        Some(serde_json::json!({ "since": "24h", "limit": 10 })),
        100,
    )
    .unwrap();
    let items = wide["items"].as_array().unwrap();
    assert_eq!(items.len(), 1, "expected 1 wide precedent item: {wide}");
    let item = &items[0];
    assert_eq!(item["owasp_asi"], serde_json::json!("ASI01"));
    assert_eq!(item["latency_us"], serde_json::json!(142));
    assert_eq!(item["event"], serde_json::json!("PreToolUse"));
    assert_eq!(item["call"], serde_json::json!("Bash(deploy)"));
    assert_eq!(item["provider_id"], serde_json::json!("anthropic"));
    assert_eq!(item["runtime"], serde_json::json!("cursor"));
    assert_eq!(item["target"], serde_json::json!("deploy [REDACTED]"));
    assert_eq!(
        item["command"],
        serde_json::json!("curl [REDACTED] https://example.com")
    );
}

// ---------------------------------------------------------------------------
// Gate 6: End-to-End UDP -> /ws binary TelemetryFrame burst + latency check.
// ---------------------------------------------------------------------------

pub(super) async fn read_ws_frame(stream: &mut tokio::net::TcpStream) -> (u8, Vec<u8>) {
    use tokio::io::AsyncReadExt;
    let mut hdr = [0u8; 2];
    stream.read_exact(&mut hdr).await.unwrap();
    let opcode = hdr[0] & 0x0f;
    let masked = (hdr[1] & 0x80) != 0;
    let len_byte = hdr[1] & 0x7f;
    let payload_len: usize = match len_byte {
        126 => {
            let mut ext = [0u8; 2];
            stream.read_exact(&mut ext).await.unwrap();
            u16::from_be_bytes(ext) as usize
        }
        127 => {
            let mut ext = [0u8; 8];
            stream.read_exact(&mut ext).await.unwrap();
            u64::from_be_bytes(ext) as usize
        }
        n => n as usize,
    };
    let mask = if masked {
        let mut m = [0u8; 4];
        stream.read_exact(&mut m).await.unwrap();
        Some(m)
    } else {
        None
    };
    let mut payload = vec![0u8; payload_len];
    stream.read_exact(&mut payload).await.unwrap();
    if let Some(m) = mask {
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= m[i & 3];
        }
    }
    (opcode, payload)
}

#[tokio::test]
async fn telemetry_spine_udp_to_ws_e2e_burst_and_latency() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use vestige_telemetry::{
        BlockReason, EventKind, GateVerdict, PassportEventKind, PassportLifecyclePayload,
        RsbHydrationPayload, RuntimeKind, StrataCommitPayload, TELEMETRY_FRAME_BYTES,
        TelemetryFrame, fnv1a_64, q16_from_int,
    };

    let (_dir, storage) = strata();
    let port = free_port();
    let (app, state) = vestige_mcp::dashboard::build_router(Arc::clone(&storage), None, port);
    let udp_addr = vestige_mcp::dashboard::bind_test_udp_listener(state.clone()).await;

    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .unwrap();
    let stop_state = state.clone();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move { stop_state.stopped().await })
            .await;
    });

    // Perform RFC 6455 WebSocket upgrade on /ws with matching localhost Host/Origin.
    let mut ws = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .unwrap();
    let req = format!(
        "GET /ws HTTP/1.1\r\n\
         Host: 127.0.0.1:{port}\r\n\
         Origin: http://127.0.0.1:{port}\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
         Sec-WebSocket-Version: 13\r\n\r\n"
    );
    ws.write_all(req.as_bytes()).await.unwrap();

    // Read HTTP 101 response headers.
    let mut header_buf = Vec::new();
    let mut byte = [0u8; 1];
    while !header_buf.ends_with(b"\r\n\r\n") {
        ws.read_exact(&mut byte).await.unwrap();
        header_buf.push(byte[0]);
    }
    let header_str = String::from_utf8_lossy(&header_buf);
    assert!(
        header_str.starts_with("HTTP/1.1 101"),
        "expected 101 Switching Protocols, got: {header_str}"
    );

    // Build the 6-frame burst covering every Observatory telemetry event type.
    let mut tool_label = [0u8; 32];
    tool_label[..4].copy_from_slice(b"Bash");
    let mut stdout_slice = [0u8; 128];
    let pty_msg = b"\x1b]133;A\x07$ cargo test\n\x1b]133;C\x07ok\n\x1b]133;D;0\x07";
    stdout_slice[..pty_msg.len()].copy_from_slice(pty_msg);

    let mut pre_pass = vestige_mcp::dashboard::state::zeroed_pre_tool_use_payload();
    pre_pass.runtime_id = RuntimeKind::ClaudeCode as u8;
    pre_pass.verdict = GateVerdict::Pass as u8;
    pre_pass.block_reason = BlockReason::None as u8;
    pre_pass.tool_label_len = 4;
    pre_pass.latency_us = 320;
    pre_pass.tool_name_hash = fnv1a_64(b"Bash");
    pre_pass.target_resource_id = fnv1a_64(b"crates/vestige-observatory");
    pre_pass.tool_label = tool_label;
    pre_pass.session_hash = fnv1a_64(b"sess-e2e-1");
    pre_pass.set_target_preview(b"crates/vestige-observatory");

    let mut pre_block = vestige_mcp::dashboard::state::zeroed_pre_tool_use_payload();
    pre_block.runtime_id = RuntimeKind::Codex as u8;
    pre_block.verdict = GateVerdict::Block as u8;
    pre_block.block_reason = BlockReason::VestigeRules as u8;
    pre_block.tool_label_len = 4;
    pre_block.latency_us = 410;
    pre_block.tool_name_hash = fnv1a_64(b"Bash");
    pre_block.target_resource_id = fnv1a_64(b"rm -rf /");
    pre_block.tool_label = tool_label;
    pre_block.session_hash = fnv1a_64(b"sess-e2e-1");
    pre_block.set_rule_id("OP-001");
    pre_block.set_owasp_asi("ASI01");
    pre_block.set_target_preview(b"rm -rf /");

    let mut post_ok = vestige_mcp::dashboard::state::zeroed_post_tool_use_payload();
    post_ok.runtime_id = RuntimeKind::ClaudeCode as u8;
    post_ok.touched_count = 2;
    post_ok.slice_len = u16::try_from(pty_msg.len()).unwrap_or(128);
    post_ok.exit_code = 0;
    post_ok.tool_name_hash = fnv1a_64(b"Bash");
    post_ok.target_resource_id = fnv1a_64(b"crates/vestige-observatory");
    post_ok.touched_node_ids = [101, 102, 0, 0];
    post_ok.stdout_diff_slice = stdout_slice;
    post_ok.session_hash = fnv1a_64(b"sess-e2e-1");
    post_ok.tool_label = tool_label;
    post_ok.tool_label_len = 4;

    let burst = [
        TelemetryFrame::from_rsb_hydration(
            1,
            1_000,
            &RsbHydrationPayload {
                query_anchor: [q16_from_int(1), q16_from_int(2), 0, 0],
                candidate_count: 24,
                winning_count: 3,
                winning_node_ids: [101, 102, 103, 0],
                fsrs_stability_deltas: [q16_from_int(4), q16_from_int(2), q16_from_int(1), 0],
                retroactive_salience_boost: q16_from_int(3),
                _pad: 0,
                query_hash: fnv1a_64(b"observatory"),
            },
        ),
        TelemetryFrame::from_pre_tool_use(2, 2_000, &pre_pass),
        TelemetryFrame::from_pre_tool_use(3, 3_000, &pre_block),
        TelemetryFrame::from_post_tool_use(4, 4_000, &post_ok),
        TelemetryFrame::from_strata_commit(
            5,
            5_000,
            &StrataCommitPayload {
                merkle_tip: [0xAB; 32],
                receipt_id: [0xCD; 32],
                parent_edge_ids: [101, 102, 0, 0],
                parent_count: 2,
                crypto_suite: 1,
            },
        ),
        TelemetryFrame::from_passport_lifecycle(
            6,
            6_000,
            &PassportLifecyclePayload {
                lifecycle_kind: PassportEventKind::Fork as u8,
                _pad: [0; 3],
                status_code: 0,
                branch_id: 77,
                parent_branch_id: 1,
                itc_pair_bytes: [0x55; 32],
            },
        ),
    ];

    // Emit over non-blocking local UDP socket and measure per-frame latency.
    let sender = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    sender.set_nonblocking(true).unwrap();
    // Warm up socket send path once.
    let _ = sender.send_to(b"warm", udp_addr);

    let t0 = std::time::Instant::now();
    for frame in &burst {
        let sent = sender.send_to(frame.as_bytes(), udp_addr).unwrap();
        assert_eq!(sent, TELEMETRY_FRAME_BYTES);
    }
    let avg_udp_us = t0.elapsed().as_micros() / burst.len() as u128;
    assert!(
        avg_udp_us < 50,
        "non-blocking UDP emission exceeded 50 us budget: avg {avg_udp_us} us"
    );

    // Receive all 6 binary frames from /ws (ignoring any text/ping control frames).
    let mut received = Vec::with_capacity(burst.len());
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(3);
    while received.len() < burst.len() {
        let (opcode, payload) = tokio::time::timeout_at(deadline, read_ws_frame(&mut ws))
            .await
            .expect("timed out waiting for binary TelemetryFrame on /ws");
        if opcode == 0x2 && payload.len() == TELEMETRY_FRAME_BYTES {
            let frame = *TelemetryFrame::from_bytes(&payload).expect("valid TelemetryFrame");
            assert_ne!(
                frame.kind(),
                EventKind::EventsDropped,
                "unexpected EventsDropped backpressure marker"
            );
            received.push(frame);
        }
    }

    let kinds: Vec<EventKind> = received.iter().map(TelemetryFrame::kind).collect();
    assert_eq!(
        kinds,
        vec![
            EventKind::RsbHydration,
            EventKind::OperatorPreToolUse,
            EventKind::OperatorPreToolUse,
            EventKind::OperatorPostToolUse,
            EventKind::StrataCommit,
            EventKind::PassportLifecycle,
        ]
    );
    assert_eq!(
        received[1].as_pre_tool_use().unwrap().verdict,
        GateVerdict::Pass as u8
    );
    assert_eq!(
        received[2].as_pre_tool_use().unwrap().verdict,
        GateVerdict::Block as u8
    );

    state.stop();
    let _ = server.await;
}
