use super::*;

// ---------------------------------------------------------------------------
// C26: a feature 4.0 withholds answers with the reason, never a bare 500.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn withheld_features_answer_with_a_structured_reason() {
    let (_dir, storage) = strata();
    let id = remember(&storage, "a memory behind the withheld routes", &[]);
    let app = router_with_engine(&storage);

    // The per-memory audit trail is not withheld: on Strata it answers with
    // the memory's own recorded write.
    let audit = own(&app, "GET", &format!("/api/memories/{id}/audit"), None).await;
    assert_eq!(audit.status, StatusCode::OK, "{}", audit.body);
    let events = audit.json()["events"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        events.iter().any(|event| event["action"] == "created"),
        "{}",
        audit.body
    );

    let explore = format!(r#"{{"action":"associations","from_id":"{id}"}}"#);
    let calls: Vec<(&str, String, Option<&str>)> = vec![
        ("GET", "/api/changelog?limit=100".into(), None),
        ("GET", "/api/search?q=x".into(), None),
        ("GET", "/api/memories?q=x".into(), None),
        (
            "POST",
            "/api/deep_reference".into(),
            Some(r#"{"query":"x"}"#),
        ),
        ("POST", "/api/explore".into(), Some(explore.as_str())),
        ("POST", format!("/api/memories/{id}/unsuppress"), None),
    ];
    for (method, uri, body) in calls {
        let reply = own(&app, method, &uri, body).await;
        assert_eq!(
            reply.status,
            StatusCode::NOT_IMPLEMENTED,
            "{method} {uri}: {}",
            reply.body
        );
        let error = reply.json()["error"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        assert!(
            [
                "unavailable_in_4_0",
                "similarity_disabled",
                "pending_strata"
            ]
            .iter()
            .any(|code| error.starts_with(code)),
            "{method} {uri}: {error:?}"
        );
    }
}

#[tokio::test]
async fn backfill_is_available_and_http_preview_writes_nothing() {
    fn snapshot(dir: &std::path::Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
        let mut rows = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                rows.extend(snapshot(&path));
            } else if matches!(
                path.file_name().and_then(|n| n.to_str()),
                Some("strata.lock" | ".serve.lock")
            ) {
                // Live store holds mandatory exclusive LockFileEx on Windows; skip lock files before reading.
                continue;
            } else {
                rows.push((path.clone(), std::fs::read(path).unwrap()));
            }
        }
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        rows
    }
    let (dir, storage) = strata();
    let target = remember(
        &storage,
        "Maya felt off after dinner at Bangkok Garden",
        &["person:Maya", "place:Bangkok Garden"],
    );
    std::thread::sleep(std::time::Duration::from_millis(2));
    let trigger = remember(&storage, "Review Maya's older memories", &["person:Maya"]);
    let app = router_with_engine(&storage);
    let before = snapshot(dir.path());
    let missing = own(&app, "POST", "/api/backfill", Some("{}")).await;
    assert_eq!(missing.status, StatusCode::BAD_REQUEST, "{}", missing.body);
    let body = serde_json::json!({"trigger_id":trigger,"manual":true}).to_string();
    let preview = own(&app, "POST", "/api/backfill", Some(&body)).await;
    assert_eq!(preview.status, StatusCode::OK, "{}", preview.body);
    assert_eq!(preview.json()["would_change"], 1);
    assert_eq!(
        snapshot(dir.path()),
        before,
        "HTTP preview or invalid input wrote to Strata"
    );
    let body = serde_json::json!({"trigger_id":trigger,"manual":true,"dry_run":false}).to_string();
    let applied = own(&app, "POST", "/api/backfill", Some(&body)).await;
    assert_eq!(applied.status, StatusCode::OK, "{}", applied.body);
    assert_eq!(applied.json()["changes"][0]["memory_id"], target);
    assert!(
        applied.json()["changes"][0]["receipt_id"]
            .as_str()
            .is_some()
    );
}

// ---------------------------------------------------------------------------
// Receipts and runs on a Strata log: Field's receipt list and the Witness.
// ---------------------------------------------------------------------------

pub(super) fn mutation_kinds(receipts: &Value) -> Vec<String> {
    receipts
        .as_array()
        .unwrap()
        .iter()
        .map(|receipt| {
            receipt["mutations"][0]["kind"]
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect()
}

#[tokio::test]
async fn receipts_list_the_logs_write_effects_newest_first() {
    let (_dir, storage) = strata();
    let first = remember(&storage, "the first memory written", &[]);
    let second = remember(&storage, "the second memory written", &[]);
    link(&storage, &first, &second);
    storage.promote_memory(&first).unwrap();
    let hidden = remember(&storage, "a memory suppressed later", &[]);
    storage.suppress_memory(&hidden).unwrap();
    let app = router(&storage);

    let reply = own(&app, "GET", "/api/receipts?limit=60", None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let answer = reply.json();
    let receipts = &answer["receipts"];
    assert_eq!(answer["total"], 4, "{answer}");
    assert_eq!(
        mutation_kinds(receipts),
        ["promoted", "edge_recorded", "created", "created"],
        "{answer}"
    );
    let named: Vec<&str> = receipts
        .as_array()
        .unwrap()
        .iter()
        .map(|receipt| receipt["retrieved"][0].as_str().unwrap())
        .collect();
    assert_eq!(named, [&first, &first, &second, &first], "{answer}");
    assert!(
        !answer.to_string().contains(&hidden),
        "a suppressed memory's receipts stay hidden: {answer}"
    );

    // Each listed receipt is exactly the one its `eff-` id resolves to.
    for receipt in receipts.as_array().unwrap() {
        let id = receipt["receipt_id"].as_str().unwrap();
        assert!(id.starts_with("eff-"), "{id}");
        let one = own(&app, "GET", &format!("/api/receipts/{id}"), None).await;
        assert_eq!(one.status, StatusCode::OK, "{}", one.body);
        assert_eq!(&one.json(), receipt);
    }

    let reply = own(&app, "GET", "/api/receipts?limit=2", None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    assert_eq!(
        mutation_kinds(&reply.json()["receipts"]),
        ["promoted", "edge_recorded"]
    );
}

#[tokio::test]
async fn traces_list_each_memorys_recorded_history_as_a_run() {
    let (_dir, storage) = strata();
    let first = remember(&storage, "the memory a run is keyed by", &[]);
    let second = remember(&storage, "the memory it was derived from", &[]);
    link(&storage, &first, &second);
    storage.promote_memory(&first).unwrap();
    let hidden = remember(&storage, "a memory suppressed later", &[]);
    storage.suppress_memory(&hidden).unwrap();
    let app = router(&storage);

    let reply = own(&app, "GET", "/api/traces?limit=48", None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let answer = reply.json();
    assert_eq!(answer["total"], 2, "{answer}");
    let runs = answer["runs"].as_array().unwrap();
    // Newest activity first: the promote names `first`, the edge `second`.
    assert_eq!(runs[0]["runId"], first.as_str(), "{answer}");
    assert_eq!(runs[0]["firstTool"], "created", "{answer}");
    assert_eq!(runs[0]["eventCount"], 3, "{answer}");
    assert_eq!(runs[0]["writeCount"], 3, "{answer}");
    assert_eq!(runs[0]["retrievedCount"], 0, "{answer}");
    assert_eq!(runs[1]["runId"], second.as_str(), "{answer}");
    assert_eq!(runs[1]["eventCount"], 2, "{answer}");
    assert!(runs[0]["startedAt"].as_i64().unwrap() > 0, "{answer}");
    assert!(
        runs[0]["lastAt"].as_i64().unwrap() >= runs[0]["startedAt"].as_i64().unwrap(),
        "{answer}"
    );

    // The run's timeline, oldest first, one write per admitted effect.
    let reply = own(&app, "GET", &format!("/api/traces/{first}"), None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let trace = reply.json();
    assert_eq!(trace["runId"], first.as_str(), "{trace}");
    assert_eq!(trace["summary"]["eventCount"], 3, "{trace}");
    let events = trace["events"].as_array().unwrap();
    let kinds: Vec<&str> = events
        .iter()
        .map(|event| {
            assert_eq!(event["type"], "memory.write", "{event}");
            assert_eq!(event["runId"], first.as_str(), "{event}");
            event["diff"]["kind"].as_str().unwrap()
        })
        .collect();
    assert_eq!(kinds, ["created", "edge_recorded", "promoted"], "{trace}");
    assert_eq!(
        events[1]["diff"]["edge"]["target"],
        second.as_str(),
        "{trace}"
    );
    assert_eq!(
        events[1]["diff"]["edge"]["linkType"], "derived_from",
        "{trace}"
    );

    // The run's receipts are exactly the ones its events cite, newest first.
    let reply = own(
        &app,
        "GET",
        &format!("/api/receipts?run={first}&limit=24"),
        None,
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let run_receipts: Vec<Value> = reply.json()["receipts"].as_array().unwrap().clone();
    let cited: Vec<&Value> = events
        .iter()
        .rev()
        .map(|event| &event["diff"]["receiptId"])
        .collect();
    let listed: Vec<&Value> = run_receipts
        .iter()
        .map(|receipt| &receipt["receipt_id"])
        .collect();
    assert_eq!(listed, cited);

    // The edge is part of the target's run too, named by its writer.
    let reply = own(&app, "GET", &format!("/api/receipts?run={second}"), None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let receipts = reply.json()["receipts"].clone();
    assert_eq!(mutation_kinds(&receipts), ["edge_recorded", "created"]);
    assert_eq!(receipts[0]["retrieved"][0], first.as_str());

    let reply = own(&app, "GET", &format!("/api/traces/{first}/export"), None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    assert_eq!(reply.json()["events"].as_array().unwrap().len(), 3);

    // A suppressed memory, or an id no memory has, is no run.
    for missing in [hidden.as_str(), "mem-ffffffffffffffff"] {
        let reply = own(&app, "GET", &format!("/api/traces/{missing}"), None).await;
        assert_eq!(
            reply.status,
            StatusCode::NOT_FOUND,
            "{missing}: {}",
            reply.body
        );
        let reply = own(&app, "GET", &format!("/api/receipts?run={missing}"), None).await;
        assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
        assert_eq!(reply.json()["total"], 0, "{missing}");
    }
}

/// The Stats page's "Consolidate memory" button. On a Strata log every phase
/// is a no-op, so an all-zero reply would show as a completed pass. It is
/// refused with the reason, and no consolidation is announced.
#[tokio::test]
async fn consolidate_on_a_strata_log_is_refused_not_reported_as_a_zero_pass() {
    let (_dir, storage) = strata();
    remember(&storage, "a memory consolidation would not touch", &[]);
    let (app, state) = vestige_mcp::dashboard::build_guarded_router(
        vestige_mcp::dashboard::state::AppState::new(Arc::clone(&storage), None),
        vestige_mcp::dashboard::AccessGuard::with_token(PORT, Some(TEST_DASHBOARD_TOKEN)),
    );
    let mut events = state.subscribe();

    let reply = own(&app, "POST", "/api/consolidate", None).await;
    assert_eq!(reply.status, StatusCode::NOT_IMPLEMENTED, "{}", reply.body);
    let answer = reply.json();
    assert_eq!(answer["code"], "unavailable_in_4_0", "{answer}");
    let error = answer["error"].as_str().unwrap_or_default();
    assert!(error.starts_with("unavailable_in_4_0"), "{error}");
    assert!(error.contains("no-op on a Strata log"), "{error}");
    assert!(answer.get("nodesProcessed").is_none(), "{answer}");
    while let Ok(event) = events.try_recv() {
        assert!(
            !matches!(
                event,
                vestige_mcp::dashboard::events::VestigeEvent::ConsolidationStarted { .. }
                    | vestige_mcp::dashboard::events::VestigeEvent::ConsolidationCompleted { .. }
            ),
            "a refused consolidation was announced"
        );
    }
}

#[tokio::test]
async fn a_script_with_the_bearer_token_can_write() {
    let (_dir, storage) = strata();
    let target = remember(&storage, "promote me with the token", &[]);
    let before = storage.get_node(&target).unwrap().unwrap().reps;
    let token = "test-token-0123456789abcdef0123456789abcdef";
    let state = vestige_mcp::dashboard::state::AppState::new(Arc::clone(&storage), None);
    let (app, _) = vestige_mcp::dashboard::build_guarded_router(
        state,
        vestige_mcp::dashboard::AccessGuard::with_token(PORT, (!token.is_empty()).then_some(token)),
    );
    let uri = format!("/api/memories/{target}/promote");

    let wrong = send(
        &app,
        "POST",
        &uri,
        &[("host", HOST), ("authorization", "Bearer not-the-token")],
        None,
    )
    .await;
    assert_eq!(wrong.status, StatusCode::FORBIDDEN, "{}", wrong.body);
    assert_eq!(wrong.json()["code"], "auth_invalid");

    for scheme in ["Bearer", "bearer"] {
        let bearer = format!("{scheme} {token}");
        let reply = send(
            &app,
            "POST",
            &uri,
            &[("host", HOST), ("authorization", bearer.as_str())],
            None,
        )
        .await;
        assert_eq!(reply.status, StatusCode::OK, "{scheme}: {}", reply.body);
    }
    assert_eq!(storage.get_node(&target).unwrap().unwrap().reps, before + 2);

    // The token does not excuse a foreign page: a browser sends its Origin.
    let bearer_token = format!("Bearer {token}");
    let reply = send(
        &app,
        "POST",
        &uri,
        &[
            ("host", HOST),
            ("origin", "https://attacker.example"),
            ("authorization", bearer_token.as_str()),
        ],
        None,
    )
    .await;
    assert_eq!(reply.status, StatusCode::FORBIDDEN, "{}", reply.body);
}

/// #370 B31. The token file follows the data directory (#442). The refusal
/// must not send a script looking in the platform default.
#[tokio::test]
async fn a_script_is_told_the_token_lives_beside_the_data_directory() {
    let (_dir, storage) = strata();
    let target = remember(&storage, "needs a token", &[]);
    let app = router(&storage);
    let reply = send(
        &app,
        "POST",
        &format!("/api/memories/{target}/promote"),
        &[("host", HOST)],
        None,
    )
    .await;
    assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{}", reply.body);
    let message = reply.json()["error"].as_str().unwrap_or("").to_string();
    assert!(
        message.contains("beside this process's data directory"),
        "{message}"
    );
    assert!(
        !message.contains("default Vestige data directory"),
        "{message}"
    );
}

#[tokio::test]
async fn a_strata_suppression_does_not_claim_it_can_be_undone() {
    let (_dir, storage) = strata();
    let target = remember(&storage, "suppressed from the dashboard", &[]);
    let app = router(&storage);

    let reply = own(
        &app,
        "POST",
        &format!("/api/memories/{target}/suppress"),
        None,
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let answer = reply.json();
    assert_eq!(answer["suppressed"], true, "{answer}");
    assert_eq!(answer["reversible"], false, "{answer}");
    assert!(answer["reversibleUntil"].is_null(), "{answer}");
    assert!(!visible(&storage, &target));

    let reply = own(
        &app,
        "POST",
        &format!("/api/memories/{target}/unsuppress"),
        None,
    )
    .await;
    assert_eq!(reply.status, StatusCode::NOT_IMPLEMENTED, "{}", reply.body);
}
