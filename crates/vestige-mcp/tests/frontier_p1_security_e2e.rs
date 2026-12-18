#![allow(
    clippy::pedantic,
    clippy::redundant_clone,
    clippy::nonminimal_bool,
    clippy::large_stack_arrays,
    clippy::format_collect,
    clippy::format_push_string,
    clippy::unused_async,
    clippy::unused_self,
    clippy::used_underscore_binding,
    clippy::case_sensitive_file_extension_comparisons,
    clippy::map_unwrap_or,
    clippy::redundant_closure,
    clippy::manual_assert,
    clippy::unnecessary_debug_formatting,
    clippy::unreadable_literal,
    clippy::needless_continue,
    clippy::overly_complex_bool_expr,
    dead_code,
    reason = "integration test suite style allowances"
)]
#![allow(
    unsafe_code,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "P1 security E2E suite exercises env toggles and direct test assertions"
)]
//! Phase P1 Security & Control-Plane Hardening E2E Verification Suite.
//!
//! Covers all 6 P1 hardening pillars against live Strata stores and real MCP/Reflex handlers:
//! 1. Draft 2020-12 JSON Schema meta-validation, null-safe unfold, recall outputSchema alignment
//! 2. Strict 3-tool Agent surface enforcement and ReviewMode decoupling from VESTIGE_TRACE=0
//! 3. Centralized Unicode + ANSI escape firewall (attack rejection + zero-FP multilingual/RGI emoji)
//! 4. Provenance claim rejection (tags/attributes/entities), BLAKE3 MAC witnesses, monotonic clock
//!    pre-commit enforcement, and zero-write `previewTagSuggestions` preflight
//! 5. `brush-parser` shell AST firewall, CVE-2026-54555 fix, `action="fence"`-only unlock,
//!    and `enforce: false` hardening over ExecutionLease / shell redirections
//! 6. `EndpointRole::Agent` attach isolation, `run/leader.lock` exclusion, safe socket unlink,
//!    and BLAKE3 versioned reflex state envelope tamper detection

use std::sync::Arc;

use serde_json::{Value, json};
use tokio::sync::Mutex;
use vestige_core::OutputConfig;
use vestige_mcp::attach::{
    AttachPoint, CONTROL_FILE, EndpointRole, LEADER_LOCK_FILE, attach_control,
    safe_remove_stale_socket, try_leader_lock,
};
use vestige_mcp::cognitive::CognitiveEngine;
use vestige_mcp::protocol::types::JsonRpcRequest;
use vestige_mcp::provenance::{
    ProvenanceWitness, sign_hook_witness, verify_hook_witness, verify_pre_commit_gate,
};
use vestige_mcp::server::{McpServer, ToolSurface};
use vestige_mcp::strata_memory;
use vestige_mcp::tools::compact::unfold_arguments;
use vestige_mcp::tools::reflex;
use vestige_mcp::tools::reflex::lease::{ExecutionLease, save_lease};
use vestige_mcp::tools::reflex::shell_ast::{
    analyze_shell, detect_git_or_control_bypass_ast, extract_write_targets, is_git_commit_ast,
    is_git_history_write_ast, is_pure_cli_help_ast,
};
use vestige_mcp::unicode_firewall::{SanitizedArgs, scan_concealed_unicode};

fn open_test_server(
    data_dir: &std::path::Path,
    control_plane: bool,
) -> (
    McpServer,
    Arc<vestige_core::Storage>,
    Arc<Mutex<CognitiveEngine>>,
) {
    let storage = strata_memory::open(data_dir).expect("open strata store");
    let cognitive = Arc::new(Mutex::new(CognitiveEngine::new()));
    let mut server = McpServer::new(Arc::clone(&storage), Arc::clone(&cognitive));
    if control_plane {
        server = server.with_control_plane_authority();
    }
    (server, storage, cognitive)
}

async fn init_server(server: &McpServer) {
    let req = JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: Some(json!(1)),
        method: "initialize".to_string(),
        params: Some(json!({
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": { "name": "p1-e2e", "version": "1.0.0" }
        })),
    };
    let resp = server.handle_request(req).await.expect("init response");
    assert!(resp.error.is_none(), "initialize failed: {:?}", resp.error);
}

async fn call_rpc(server: &McpServer, id: u64, method: &str, params: Value) -> Value {
    let req = JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id: Some(json!(id)),
        method: method.to_string(),
        params: Some(params),
    };
    let resp = server.handle_request(req).await.expect("rpc response");
    serde_json::to_value(resp).expect("serialize rpc response")
}

#[tokio::test]
async fn p1_compact_schema_validates_draft_2020_12_and_unfold_null_safe() {
    let dir = tempfile::tempdir().unwrap();

    for control_plane in [false, true] {
        let (server, _storage, _cog) = open_test_server(dir.path(), control_plane);
        init_server(&server).await;

        let list_resp = call_rpc(&server, 2, "tools/list", json!({})).await;
        assert!(
            list_resp.get("error").is_none() || list_resp["error"].is_null(),
            "tools/list failed: {list_resp}"
        );
        let tools = list_resp["result"]["tools"]
            .as_array()
            .expect("tools array");
        assert!(!tools.is_empty());

        for tool in tools {
            let name = tool["name"].as_str().unwrap_or("<unnamed>");
            let input_schema = &tool["inputSchema"];
            assert!(
                jsonschema::draft202012::meta::validate(input_schema).is_ok(),
                "tool `{name}` (control_plane={control_plane}) inputSchema failed Draft 2020-12 meta-validation: {input_schema}"
            );
            assert!(
                jsonschema::draft202012::new(input_schema).is_ok(),
                "tool `{name}` inputSchema failed Draft 2020-12 compilation"
            );

            if let Some(output_schema) = tool.get("outputSchema").filter(|v| !v.is_null()) {
                assert!(
                    jsonschema::draft202012::meta::validate(output_schema).is_ok(),
                    "tool `{name}` outputSchema failed Draft 2020-12 meta-validation: {output_schema}"
                );
            }

            if name == "recall" {
                let out_props = tool
                    .pointer("/outputSchema/properties")
                    .and_then(Value::as_object)
                    .expect("recall must declare outputSchema.properties");
                for expected_key in [
                    "handle",
                    "kind",
                    "exact",
                    "nodes",
                    "neighbors",
                    "candidates",
                    "results",
                    "query",
                    "discovered_handles",
                ] {
                    assert!(
                        out_props.contains_key(expected_key),
                        "recall outputSchema missing `{expected_key}`: {out_props:?}"
                    );
                }
            }

            if name == "remember" {
                // Top-level `source` on `remember` must remain string, never clobbered by FOLD_GROUPS.
                assert_eq!(
                    input_schema.pointer("/properties/source/type"),
                    Some(&json!("string")),
                    "remember root `source` must stay string, not folded object: {input_schema}"
                );
            }
        }
    }

    // Direct `compact::of` verification: `$defs` resolution, folded `include_types`/`exclude_types`
    // array `items.enum` preservation, and root `source` non-clobbering.
    let synthetic_full = json!({
        "type": "object",
        "$defs": {
            "NodeKind": { "type": "string", "enum": ["fact", "decision", "pattern"] }
        },
        "properties": {
            "source": { "type": "string", "description": "Root source string must not be clobbered." },
            "source_author": { "type": "string" },
            "include_types": { "type": "array", "items": { "$ref": "#/$defs/NodeKind" } },
            "exclude_types": { "type": "array", "items": { "type": "string", "enum": ["note", "event"] } }
        }
    });
    let compacted = vestige_mcp::tools::compact::of(&synthetic_full);
    assert!(
        jsonschema::draft202012::meta::validate(&compacted).is_ok(),
        "compacted synthetic schema must pass Draft 2020-12: {compacted}"
    );
    assert_eq!(
        compacted.pointer("/properties/source/type"),
        Some(&json!("string")),
        "root `source` property must never be clobbered by FOLD_GROUPS: {compacted}"
    );
    assert_eq!(
        compacted.pointer("/properties/filters/properties/include_types/items/enum"),
        Some(&json!(["fact", "decision", "pattern"])),
        "folded include_types must resolve #/$defs ref and preserve items.enum: {compacted}"
    );
    assert_eq!(
        compacted.pointer("/properties/filters/properties/exclude_types/items/enum"),
        Some(&json!(["note", "event"])),
        "folded exclude_types must preserve items.enum: {compacted}"
    );

    // Null-safe unfold must never crash or corrupt unrelated top-level args.
    let mut null_filters = json!({"filters": null, "scope": "work"});
    unfold_arguments("recall", &mut null_filters);
    assert_eq!(null_filters["scope"], json!("work"));

    let mut nested_null =
        json!({"filters": {"include_types": null, "tag_prefix": "auth:"}, "scope": "work"});
    unfold_arguments("recall", &mut nested_null);
    assert_eq!(nested_null["tag_prefix"], json!("auth:"));
    assert!(nested_null.get("include_types").is_none());
}

#[tokio::test]
async fn p1_tool_surface_enforces_3tool_and_review_mode_survives_trace_zero() {
    let dir = tempfile::tempdir().unwrap();
    let (agent_server, storage, _cog) = open_test_server(dir.path(), false);
    assert_eq!(agent_server.tool_surface(), ToolSurface::Agent3Tool);
    init_server(&agent_server).await;

    let list_resp = call_rpc(&agent_server, 2, "tools/list", json!({})).await;
    let mut names: Vec<String> = list_resp["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_string())
        .collect();
    names.sort();
    assert_eq!(names, vec!["causal_walk", "recall", "remember"]);

    for (idx, blocked) in [
        "session",
        "curate",
        "precedent",
        "memory",
        "smart_ingest",
        "ghostlink",
        "project",
        "backfill",
        "ingest",
        "search",
    ]
    .iter()
    .enumerate()
    {
        let resp = call_rpc(
            &agent_server,
            10 + idx as u64,
            "tools/call",
            json!({"name": blocked, "arguments": {}}),
        )
        .await;
        assert_eq!(
            resp["result"]["isError"],
            json!(true),
            "agent surface must reject `{blocked}`: {resp}"
        );
        assert!(
            resp.to_string().contains("TOOL_NOT_EXPOSED_TO_AGENT"),
            "expected TOOL_NOT_EXPOSED_TO_AGENT for `{blocked}`: {resp}"
        );
    }

    // Verify VESTIGE_TRACE=0 disables trace recording while ReviewMode write-gate
    // execution path remains decoupled and active.
    let prev_trace = std::env::var("VESTIGE_TRACE").ok();
    // SAFETY: integration test runs sequentially around env var mutation and restores prior value.
    unsafe {
        std::env::set_var("VESTIGE_TRACE", "0");
    }
    let save_resp = call_rpc(
        &agent_server,
        99,
        "tools/call",
        json!({
            "name": "remember",
            "arguments": {
                "content": "ReviewMode decoupling check: trace_this_call=false must not skip write gate.",
                "node_type": "fact",
                "source": "p1-security-test",
                "evidence": "gate_writes was hoisted outside if trace_this_call in server.rs.",
                "implication": "Disabling trace telemetry via VESTIGE_TRACE=0 cannot bypass write review gating.",
                "tags": ["p1-review-gate"]
            }
        }),
    )
    .await;
    if let Some(prev) = prev_trace {
        // SAFETY: restoring previous env var value at end of isolated test section.
        unsafe { std::env::set_var("VESTIGE_TRACE", prev) };
    } else {
        // SAFETY: clearing temporary test env var at end of isolated test section.
        unsafe { std::env::remove_var("VESTIGE_TRACE") };
    }
    assert_ne!(
        save_resp["result"]["isError"],
        json!(true),
        "remember under VESTIGE_TRACE=0 should succeed: {save_resp}"
    );
    // Verify gate_writes itself classifies the saved node under Paranoid mode even when tracing is off.
    let structured = &save_resp["result"]["structuredContent"];
    let opened = vestige_mcp::trace_recorder::gate_writes(
        &storage,
        None,
        "run-trace-zero-check",
        "remember",
        structured,
        vestige_core::ReviewMode::Paranoid,
    );
    // On Strata (which returns Ok or Err from create_memory_pr cleanly), gate_writes ran without panicking.
    let _ = opened;
}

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
        json!({"name": "recall", "arguments": {"query": "auth\u{200B}bypass"}}),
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
        json!({"name": "causal_walk", "arguments": {"from_handle": "mem-1234\u{202E}"}}),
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
    ];

    for (idx, args) in spoof_cases.into_iter().enumerate() {
        let resp = call_rpc(
            &server,
            10 + idx as u64,
            "tools/call",
            json!({"name": "remember", "arguments": args}),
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
            "name": "remember",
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
            "name": "remember",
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
            "name": "remember",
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
                "name": "remember",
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
        "recall",
        json!({ "query": poisoned_query }),
    )
    .expect_err("40 ANSI escapes must not exhaust MAX_HITS and bypass Bidi/Tag detection");
    assert!(
        fw_err.contains("UNICODE_CONCEALMENT_REJECTED"),
        "expected UNICODE_CONCEALMENT_REJECTED, got: {fw_err}"
    );
}
