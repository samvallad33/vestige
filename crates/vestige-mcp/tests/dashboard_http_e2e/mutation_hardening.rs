use super::*;

#[tokio::test]
async fn suppress_memory_http_endpoint_evicts_compiled_mem_rules() {
    let (_dir, storage) = strata();
    let rule_mem = storage
        .ingest(IngestInput {
            content: r#"RULE: forbid-command "git push --force""#.to_string(),
            node_type: "rule".to_string(),
            tags: vec!["owner-directive".to_string()],
            ..Default::default()
        })
        .unwrap()
        .id;

    let compiled = vestige_hook::rules::upsert_memory_rules(
        storage.data_dir(),
        &rule_mem,
        r#"RULE: forbid-command "git push --force""#,
        "rule",
        &["owner-directive".to_string()],
        "user",
        1_797_120_000_000,
    )
    .unwrap();
    assert!(
        !compiled.is_empty(),
        "expected compiled MEM-RULE before suppression"
    );
    let pre_snap = vestige_hook::rules::try_load_snapshot(storage.data_dir())
        .expect("load pre-suppress snapshot")
        .unwrap_or_default();
    assert!(
        pre_snap
            .rules
            .iter()
            .any(|r| r.source_memory_id == rule_mem)
    );

    let app = router(&storage);
    let reply = own(
        &app,
        "POST",
        &format!("/api/memories/{rule_mem}/suppress"),
        Some(r#"{"reason":"superseded rule"}"#),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);

    let remaining = vestige_hook::rules::try_load_snapshot(storage.data_dir())
        .expect("load post-suppress snapshot")
        .unwrap_or_default();
    assert!(
        remaining
            .rules
            .iter()
            .all(|r| r.source_memory_id != rule_mem),
        "HTTP suppress_memory left orphaned compiled MEM-RULEs: {:?}",
        remaining.rules
    );
}

#[tokio::test]
async fn strata_delete_endpoint_is_withheld_409_and_sec_fetch_site_cross_site_blocked() {
    let (_dir, storage) = strata();
    let target = remember(&storage, "append-only Strata record", &[]);
    let app = router(&storage);

    let del_reply = own(&app, "DELETE", &format!("/api/memories/{target}"), None).await;
    assert_eq!(del_reply.status, StatusCode::CONFLICT, "{}", del_reply.body);
    assert!(
        del_reply.body.contains("unavailable_in_4_0"),
        "expected unavailable_in_4_0 error code: {}",
        del_reply.body
    );
    assert!(
        visible(&storage, &target),
        "Strata node must remain visible after refused DELETE"
    );

    let spoofed = send(
        &app,
        "POST",
        &format!("/api/memories/{target}/suppress"),
        &[
            ("host", HOST),
            ("origin", OWN_ORIGIN),
            ("sec-fetch-site", "cross-site"),
        ],
        None,
    )
    .await;
    assert_eq!(spoofed.status, StatusCode::FORBIDDEN, "{}", spoofed.body);
    assert!(visible(&storage, &target));
}

#[tokio::test]
async fn dashboard_blocks_get_cross_site_spoofed_origin_symlinks_ws_hijack_and_emits_structured_contracts()
 {
    let (_dir, storage) = strata();
    let _m1 = remember(&storage, "first dashboard contract record", &["contract"]);
    let _m2 = remember(&storage, "second dashboard contract record", &["contract"]);
    let app = router(&storage);

    // 1. GET /api/memories with `Sec-Fetch-Site: cross-site` MUST fail 403 even if `Origin` is spoofed to OWN_ORIGIN!
    let cross_get = send(
        &app,
        "GET",
        "/api/memories",
        &[
            ("host", HOST),
            ("origin", OWN_ORIGIN),
            ("sec-fetch-site", "cross-site"),
        ],
        None,
    )
    .await;
    assert_eq!(
        cross_get.status,
        StatusCode::FORBIDDEN,
        "cross-site GET with spoofed Origin must fail closed: {}",
        cross_get.body
    );

    // 2. POST /api/predict emits finite numeric `urgency` on every item.
    let pred = own(&app, "POST", "/api/predict", Some("{}")).await;
    assert_eq!(pred.status, StatusCode::OK, "{}", pred.body);
    let pred_json: serde_json::Value = serde_json::from_str(&pred.body).expect("predict json");
    let preds = pred_json["predictions"]
        .as_array()
        .expect("predictions array");
    assert!(!preds.is_empty());
    for item in preds {
        let u = item["urgency"]
            .as_f64()
            .expect("urgency must be finite f64");
        assert!((0.0..=1.0).contains(&u), "urgency out of [0,1]: {u}");
    }

    // 3. POST /api/memory-prs/mode (`paranoid`) on Strata returns structured JSON 409 with `code: "pending_strata"`.
    let mode_res = own(
        &app,
        "POST",
        "/api/memory-prs/mode",
        Some(r#"{"mode":"paranoid"}"#),
    )
    .await;
    assert_eq!(mode_res.status, StatusCode::CONFLICT, "{}", mode_res.body);
    let mode_json: serde_json::Value =
        serde_json::from_str(&mode_res.body).expect("409 body must be valid JSON");
    assert_eq!(mode_json["code"], serde_json::json!("pending_strata"));

    // 4. POST /api/duplicates/plan on Strata returns 501 with structured `code`.
    let dup_res = own(
        &app,
        "POST",
        "/api/duplicates/plan",
        Some(r#"{"memberIds":["mem-1","mem-2"]}"#),
    )
    .await;
    assert_eq!(
        dup_res.status,
        StatusCode::NOT_IMPLEMENTED,
        "{}",
        dup_res.body
    );
    let dup_json: serde_json::Value = serde_json::from_str(&dup_res.body).expect("501 json");
    assert!(
        dup_json.get("code").and_then(|v| v.as_str()).is_some(),
        "{dup_json}"
    );

    // 5. Foreign Origin on `/ws` upgrade returns 403 FORBIDDEN.
    let ws_foreign = send(
        &app,
        "GET",
        "/ws",
        &[
            ("host", HOST),
            ("origin", "https://evil.example"),
            ("connection", "upgrade"),
            ("upgrade", "websocket"),
            ("sec-websocket-version", "13"),
            ("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ=="),
        ],
        None,
    )
    .await;
    assert_eq!(ws_foreign.status, StatusCode::FORBIDDEN);

    // 6. Symlinked `latest.json` in `VESTIGE_SANHEDRIN_STATE_DIR` returns 403 FORBIDDEN!
    #[cfg(unix)]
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
