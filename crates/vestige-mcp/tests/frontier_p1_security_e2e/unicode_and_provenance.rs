use super::*;

#[tokio::test]
async fn p1_unicode_firewall_blocks_attacks_and_allows_multilingual_rgi_emoji() {
    let attacks = [
        ("tag_block", "hello \u{E0041}\u{E0042} world"),
        ("bidi_override", "safe \u{202E}evil\u{202C} text"),
        ("zwsp", "stealth\u{200B}token"),
        ("word_joiner", "stealth\u{2060}token"),
        ("leading_bom", "\u{FEFF}leading bom"),
        ("mid_bom", "mid\u{FEFF}bom"),
        ("sneaky_bits", "sneaky\u{2061}bits"),
        ("hangul_filler", "blank\u{3164}filler"),
        ("vs_smuggling", "A\u{FE0F} smuggled variation selector"),
        (
            "osc_hyperlink",
            "\x1b]8;;https://evil.invalid\x07click\x1b]8;;\x07",
        ),
        ("csi_erase", "\x1b[2Jclear screen"),
        ("unterminated_esc", "trailing escape \x1b"),
    ];

    for (label, payload) in attacks {
        let hits = scan_concealed_unicode(payload);
        assert!(
            !hits.is_empty(),
            "attack `{label}` must be detected by scan_concealed_unicode"
        );
        let parsed = SanitizedArgs::parse(json!({ "query": payload }));
        assert!(
            parsed.is_err(),
            "attack `{label}` must be rejected by SanitizedArgs::parse"
        );
    }

    // Benign SGR color codes are stripped cleanly.
    let sgr = SanitizedArgs::parse(json!({ "query": "\x1b[31merror\x1b[0m: build failed" }))
        .expect("benign SGR should be stripped, not rejected");
    assert_eq!(sgr.as_value()["query"], json!("error: build failed"));

    // Zero false positives on legitimate multilingual scripts, ContextJ joiners, RGI ZWJ emojis, and balanced RTL isolates.
    let benign = [
        ("persian_zwnj", "می‌خواهم این کد را بررسی کنم"),
        ("devanagari_virama_zwj", "क्‍ष और हिंदी पाठ"),
        ("cjk_korean", "日本語テスト 中文测试 한국어 테스트"),
        ("rgi_zwj_family", "Team check: 👨‍👩‍👧‍👦 🇺🇸 ❤️"),
        (
            "balanced_rtl_isolate",
            "Status: \u{2067}مرحبا بالعالم\u{2069} ok",
        ),
    ];
    for (label, text) in benign {
        let hits = scan_concealed_unicode(text);
        assert!(
            hits.is_empty(),
            "benign `{label}` triggered false positive hits: {hits:?}"
        );
        let parsed = SanitizedArgs::parse(json!({ "text": text }));
        assert!(
            parsed.is_ok(),
            "benign `{label}` failed SanitizedArgs::parse: {parsed:?}"
        );
    }

    // End-to-end MCP tools/call rejection on both `recall` and `causal_walk`.
    let dir = tempfile::tempdir().unwrap();
    let (server, _storage, _cog) = open_test_server(dir.path(), false);
    init_server(&server).await;

    let recall_resp = call_rpc(
        &server,
        2,
        "tools/call",
        json!({"name": "exhume", "arguments": {"query": "auth\u{200B}bypass"}}),
    )
    .await;
    assert_eq!(
        recall_resp["result"]["isError"],
        json!(true),
        "recall must reject concealed Unicode: {recall_resp}"
    );

    let walk_resp = call_rpc(
        &server,
        3,
        "tools/call",
        json!({"name": "retrotrace", "arguments": {"from_handle": "mem-1234\u{202E}"}}),
    )
    .await;
    assert_eq!(
        walk_resp["result"]["isError"],
        json!(true),
        "causal_walk must reject concealed Unicode: {walk_resp}"
    );
}

#[tokio::test]
async fn p1_provenance_blocks_attribute_spoofing_clock_spoof_and_preflight_writes() {
    let dir = tempfile::tempdir().unwrap();
    let (server, storage, _cog) = open_test_server(dir.path(), false);
    init_server(&server).await;

    // 1. Reserved provenance claims rejected across attributes, entities, and batch items.
    let spoof_cases = [
        json!({
            "content": "Attempted actor spoofing via attributes",
            "node_type": "fact",
            "source": "test",
            "evidence": "Injected actor:human-git through attributes field.",
            "implication": "Must be rejected before smart_ingest::personal_metadata folds attributes into tags.",
            "tags": ["spoof-test"],
            "attributes": ["actor:human-git"]
        }),
        json!({
            "content": "Attempted waiver spoofing via attributes",
            "node_type": "fact",
            "source": "test",
            "evidence": "Injected owner-waiver through attributes field.",
            "implication": "Must be blocked by provenance firewall.",
            "tags": ["spoof-test"],
            "attributes": ["owner-waiver"]
        }),
        json!({
            "content": "Attempted receipt spoofing via entities",
            "node_type": "fact",
            "source": "test",
            "evidence": "Injected receipt:fake through entities field.",
            "implication": "Must be blocked by provenance firewall.",
            "tags": ["spoof-test"],
            "entities": ["receipt:fake"]
        }),
        json!({
            "items": [{
                "content": "Batch item operator-rule spoofing",
                "node_type": "fact",
                "source": "test",
                "evidence": "Injected operator-rule inside batch item attributes.",
                "implication": "Batch item provenance spoofing must fail closed.",
                "tags": ["spoof-batch"],
                "attributes": ["operator-rule"]
            }]
        }),
        json!({
            "content": "Attempted user-wide reach via tags",
            "node_type": "fact",
            "source": "test",
            "evidence": "Injected scope:user through the tags field.",
            "implication": "An agent must not make its own decision apply in every repo.",
            "tags": ["spoof-test", "scope:user"]
        }),
        json!({
            "content": "Attempted org-wide reach via tags",
            "node_type": "fact",
            "source": "test",
            "evidence": "Injected scope:org through the tags field.",
            "implication": "An agent must not make its own decision apply in every repo of an org.",
            "tags": ["spoof-test", "Scope:Org:github.com/acme"]
        }),
    ];

    for (idx, args) in spoof_cases.into_iter().enumerate() {
        let resp = call_rpc(
            &server,
            10 + idx as u64,
            "tools/call",
            json!({"name": "fossilize", "arguments": args}),
        )
        .await;
        assert_eq!(
            resp["result"]["isError"],
            json!(true),
            "spoof case #{idx} must fail closed: {resp}"
        );
        assert!(
            resp.to_string().contains("PROVENANCE_CLAIM_REJECTED"),
            "spoof case #{idx} must cite PROVENANCE_CLAIM_REJECTED: {resp}"
        );
    }

    // 2. BLAKE3 hook witness MAC verification and 1-bit flip rejection.
    let payload = b"hook-witness-payload-v1";
    let mac = sign_hook_witness(payload);
    assert!(verify_hook_witness(payload, &mac));
    let mut flipped = mac;
    flipped[0] ^= 0x01;
    assert!(!verify_hook_witness(payload, &flipped));
    let witness = ProvenanceWitness::mint(payload);
    assert!(witness.verify(payload));
    assert!(!witness.verify(b"hook-witness-payload-v2"));

    // 3. Direct pre-commit gate fails closed on missing anchors.
    let missing_anchor = verify_pre_commit_gate(strata::gate::ProvenanceInput {
        writer_id: "test-writer".to_string(),
        passport_digest: None,
        session_id: "quarantine-check".to_string(),
        prev_session_ts: None,
        session_ts: 100,
        explicit_links: Vec::new(),
        explicit_files: Vec::new(),
        active_tool_receipt: None,
    });
    assert!(
        missing_anchor
            .as_ref()
            .is_err_and(|e| e.contains("PROVENANCE_QUARANTINED")),
        "missing anchors must fail closed: {missing_anchor:?}"
    );

    // 4. Monotonic session clock: ts=2000 succeeds, ts=1000 fails with CLOCK_SPOOF_REJECTED and writes ZERO nodes.
    let ok_save = call_rpc(
        &server,
        30,
        "tools/call",
        json!({
            "name": "fossilize",
            "arguments": {
                "content": "Clock monotonicity baseline write at ts=2000",
                "node_type": "fact",
                "source": "clock-e2e",
                "evidence": "Recorded baseline session timestamp 2000.",
                "implication": "Subsequent writes in clock-test must satisfy ts >= 2000.",
                "tags": ["clock-e2e"],
                "session_id": "clock-test-p1",
                "session_ts": 2000
            }
        }),
    )
    .await;
    assert_ne!(ok_save["result"]["isError"], json!(true), "{ok_save}");
    let count_before = storage.get_stats().unwrap().total_nodes;

    let spoof_clock = call_rpc(
        &server,
        31,
        "tools/call",
        json!({
            "name": "fossilize",
            "arguments": {
                "content": "Backward clock jump write at ts=1000 must never land",
                "node_type": "fact",
                "source": "clock-e2e",
                "evidence": "Attempted ts=1000 after ts=2000.",
                "implication": "Pre-commit gate must reject before smart_ingest writes.",
                "tags": ["clock-e2e"],
                "session_id": "clock-test-p1",
                "session_ts": 1000
            }
        }),
    )
    .await;
    assert_eq!(
        spoof_clock["result"]["isError"],
        json!(true),
        "backward clock jump must be rejected: {spoof_clock}"
    );
    assert!(
        spoof_clock.to_string().contains("CLOCK_SPOOF_REJECTED"),
        "expected CLOCK_SPOOF_REJECTED: {spoof_clock}"
    );
    assert_eq!(
        storage.get_stats().unwrap().total_nodes,
        count_before,
        "backward clock jump must write ZERO nodes to Strata"
    );

    // 5. `previewTagSuggestions: true` with `tags: ["pinned"]` must write ZERO nodes and ZERO AGENTS.md files.
    let proj_dir = tempfile::tempdir().unwrap();
    let preflight = call_rpc(
        &server,
        32,
        "tools/call",
        json!({
            "name": "fossilize",
            "arguments": {
                "content": "Dry-run pinned rule preview must not write Strata or AGENTS.md",
                "node_type": "fact",
                "source": "preflight-e2e",
                "evidence": "Calling previewTagSuggestions=true with pinned tag.",
                "implication": "Zero Strata records and zero projected files may be created.",
                "tags": ["pinned", "preflight-e2e"],
                "path": proj_dir.path().join("AGENTS.md").to_str().unwrap(),
                "previewTagSuggestions": true
            }
        }),
    )
    .await;
    assert_ne!(preflight["result"]["isError"], json!(true), "{preflight}");
    let sc = &preflight["result"]["structuredContent"];
    assert_eq!(sc["decision"], json!("preflight"), "{preflight}");
    assert_eq!(sc["wouldWrite"], json!(false), "{preflight}");
    assert_eq!(
        storage.get_stats().unwrap().total_nodes,
        count_before,
        "previewTagSuggestions must create ZERO nodes in Strata"
    );
    assert!(
        !proj_dir.path().join("AGENTS.md").exists() && !proj_dir.path().join("CLAUDE.md").exists(),
        "previewTagSuggestions must not project AGENTS.md or CLAUDE.md"
    );
}
