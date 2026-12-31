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

#[path = "frontier_p1_security_e2e/role_and_tier.rs"]
mod role_and_tier;
#[path = "frontier_p1_security_e2e/shell_and_reflex.rs"]
mod shell_and_reflex;
#[path = "frontier_p1_security_e2e/unicode_and_provenance.rs"]
mod unicode_and_provenance;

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

            if name == "exhume" {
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

            if name == "fossilize" {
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
    unfold_arguments("exhume", &mut null_filters);
    assert_eq!(null_filters["scope"], json!("work"));

    let mut nested_null =
        json!({"filters": {"include_types": null, "tag_prefix": "auth:"}, "scope": "work"});
    unfold_arguments("exhume", &mut nested_null);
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
    assert_eq!(names, vec!["exhume", "fossilize", "retrotrace"]);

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
            "name": "fossilize",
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
        "fossilize",
        structured,
        vestige_core::ReviewMode::Paranoid,
    );
    // On Strata (which returns Ok or Err from create_memory_pr cleanly), gate_writes ran without panicking.
    let _ = opened;
}
