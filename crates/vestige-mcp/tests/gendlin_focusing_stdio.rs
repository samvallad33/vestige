//! Real-stdio integration proof for Gendlin Focusing & EXP 1-7 structural audits.
//!
//! Verifies over live JSON-RPC stdio against `vestige-mcp` that:
//! 1. The six-tool envelope and `< 22 KiB` compact wire budget stay intact while
//!    `session(action="status", view="tools", tool="session")` advertises `"focusing"`.
//! 2. `session(action="status", view="focusing")` runs read-only Clearing a Space over
//!    recorded handles, prioritizing repeated unclosed failures (`StoppedProcess`) and
//!    flagging premature-closure / structure-bound risks on the EXP 1-7 scale.
//! 3. Closing a failure with a verified fix (`closes` link + execution receipt tag)
//!    clears the stopped process from the parked window and raises the clear-space ratio.

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

struct McpServer {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    seq: u64,
}

impl McpServer {
    fn open(data_dir: &Path) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_vestige-mcp"))
            .args(["--no-http", "--data-dir"])
            .arg(data_dir)
            .env("OPERATOR_HOME", data_dir.join("operator"))
            .env("VESTIGE_DASHBOARD_ENABLED", "false")
            .env("VESTIGE_HTTP_ENABLED", "0")
            .env("VESTIGE_AUTOPILOT_ENABLED", "0")
            .env("VESTIGE_TRACE_ENABLED", "1")
            .env("VESTIGE_BACKFILL_AUTOFIRE", "off")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn vestige-mcp");
        let input = child.stdin.take().expect("stdin");
        let output = BufReader::new(child.stdout.take().expect("stdout"));
        let mut server = Self {
            child,
            input,
            output,
            seq: 0,
        };
        server.rpc(
            "initialize",
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "gendlin-focusing-test", "version": "1.0" }
            }),
        );
        server
    }

    fn rpc(&mut self, method: &str, params: Value) -> Value {
        self.seq += 1;
        writeln!(
            self.input,
            "{}",
            json!({ "jsonrpc": "2.0", "id": self.seq, "method": method, "params": params })
        )
        .expect("write rpc request");
        self.input.flush().expect("flush rpc request");
        loop {
            let mut line = String::new();
            assert!(
                self.output.read_line(&mut line).expect("read rpc line") > 0,
                "vestige-mcp closed stdout unexpectedly"
            );
            let response: Value = serde_json::from_str(&line).expect("parse rpc json");
            if response["id"] == self.seq {
                assert!(response.get("error").is_none(), "{response}");
                return response["result"].clone();
            }
        }
    }

    fn call_tool(&mut self, name: &str, args: Value) -> Value {
        let result = self.rpc("tools/call", json!({ "name": name, "arguments": args }));
        assert_ne!(result["isError"], true, "{name}: {result}");
        result.get("structuredContent").cloned().unwrap_or_else(|| {
            serde_json::from_str(
                result["content"][0]["text"]
                    .as_str()
                    .expect("text fallback content"),
            )
            .expect("parse content json")
        })
    }
}

impl Drop for McpServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn focusing_view_preserves_six_tool_envelope_clears_space_and_tracks_carrying_forward() {
    let dir = tempfile::tempdir().expect("tempdir");
    let repo_dir = tempfile::tempdir().expect("repo tempdir");
    std::fs::create_dir_all(repo_dir.path().join("src")).expect("create src dir");
    std::fs::write(
        repo_dir.path().join("src/cli.rs"),
        "pub fn run() { println!(\"--help\"); }\n",
    )
    .expect("write src/cli.rs");
    let repo_str = repo_dir.path().to_string_lossy().to_string();

    let mut s = McpServer::open(dir.path());

    // 1. Canonical 6-tool wire budget and `focusing` view advertisement.
    let catalog = s.rpc("tools/list", json!({}));
    assert!(
        catalog.to_string().len() < 22 * 1024,
        "tools/list exceeded 22 KiB budget: {} bytes",
        catalog.to_string().len()
    );
    let names: Vec<_> = catalog["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert_eq!(
        names,
        [
            "causal_walk",
            "curate",
            "precedent",
            "recall",
            "remember",
            "session"
        ]
    );

    let guide = s.call_tool(
        "session",
        json!({ "action": "status", "view": "tools", "tool": "session" }),
    );
    let view_values = guide["tools"][0]["inputSchema"]["properties"]["view"]["enum"]
        .as_array()
        .expect("view enum");
    assert!(
        view_values.iter().any(|v| v == "focusing"),
        "session schema must advertise view='focusing': {view_values:?}"
    );

    // 2. Clean initial store has 100% clear space (10_000 bps).
    let initial = s.call_tool(
        "session",
        json!({ "action": "status", "view": "focusing", "all_scopes": true }),
    );
    assert_eq!(initial["view"], "focusing");
    assert_eq!(initial["protocol"], "gendlin-focusing-v1");
    assert_eq!(initial["clearingSpace"]["clear_space_ratio_bps"], 10_000);
    assert_eq!(initial["clearingSpace"]["total_unresolved"], 0);

    // 3. Record a repeated unclosed failure loop (leafing) + unverified decision claim.
    let fail_1 = s.call_tool(
        "remember",
        json!({
            "content": "TOOL FAILURE: cli command rejected unknown option --mode",
            "node_type": "note",
            "tags": ["reflex-failure", "fail-demo-leaf-1"],
            "outputProfile": "compact"
        }),
    );
    let fail_1_id = fail_1["nodeId"]
        .as_str()
        .expect("fail_1 nodeId")
        .to_string();

    let fail_2 = s.call_tool(
        "remember",
        json!({
            "content": "TOOL FAILURE: retried identical cli command without --help check",
            "node_type": "note",
            "tags": ["reflex-failure", "fail-demo-leaf-1"],
            "outputProfile": "compact"
        }),
    );
    let fail_2_id = fail_2["nodeId"]
        .as_str()
        .expect("fail_2 nodeId")
        .to_string();

    let unverified_claim = s.call_tool(
        "remember",
        json!({
            "content": "Assumed cli in src/cli.rs:1 uses --mode flag without verifying --help",
            "node_type": "decision",
            "repo_path": repo_str,
            "files": ["src/cli.rs"],
            "tags": ["assumption", "hold-conflict"],
            "links": [{ "kind": "derived_from", "to": fail_1_id }],
            "outputProfile": "compact"
        }),
    );
    let claim_id = unverified_claim["nodeId"]
        .as_str()
        .expect("claim nodeId")
        .to_string();

    // Verify Clearing a Space surfaces the repeated stopped process & conflict tangle.
    let mid = s.call_tool(
        "session",
        json!({ "action": "status", "view": "focusing", "all_scopes": true, "limit": 4 }),
    );
    let mid_parked = mid["clearingSpace"]["parked"]
        .as_array()
        .expect("parked concerns");
    assert!(
        mid["clearingSpace"]["total_unresolved"]
            .as_u64()
            .unwrap_or(0)
            >= 3,
        "expected unclosed failures + hold-conflict tangle in Clearing a Space: {mid}"
    );
    assert_eq!(mid_parked[0]["kind"], "stopped_process", "{mid}");
    assert_eq!(mid_parked[0]["repeat_count"], 2, "{mid}");
    assert!(
        mid_parked
            .iter()
            .any(|item| item["handle"] == claim_id && item["kind"] == "tangle_conflict"),
        "expected hold-conflict tangle {claim_id} in Clearing a Space: {mid}"
    );
    assert!(
        mid["clearingSpace"]["clear_space_ratio_bps"]
            .as_u64()
            .unwrap_or(10_000)
            < 10_000,
        "expected reduced clear space ratio while stoppages remain open: {mid}"
    );
    assert!(
        mid["expSummary"]["structureBoundLoopCount"]
            .as_u64()
            .unwrap_or(0)
            >= 2,
        "expected EXP structure-bound loop detection for repeated failure: {mid}"
    );

    // 4. Carry forward: supersede the unverified claim & close BOTH stopped failure handles.
    let fix = s.call_tool(
        "remember",
        json!({
            "content": "Verified src/cli.rs:1 --help output and closed --mode failure loop",
            "node_type": "decision",
            "repo_path": repo_str,
            "files": ["src/cli.rs"],
            "tags": ["verified", "fix-demo-leaf-1"],
            "links": [
                { "kind": "closes", "to": fail_1_id },
                { "kind": "closes", "to": fail_2_id },
                { "kind": "supersedes", "to": claim_id }
            ],
            "outputProfile": "compact"
        }),
    );
    assert!(fix.get("nodeId").is_some(), "{fix}");

    let after = s.call_tool(
        "session",
        json!({ "action": "status", "view": "focusing", "all_scopes": true }),
    );
    assert_eq!(
        after["clearingSpace"]["clear_space_ratio_bps"], 10_000,
        "closing both failures must restore 10_000 bps clear space: {after}"
    );
    assert_eq!(
        after["clearingSpace"]["total_unresolved"], 0,
        "zero stopped processes should remain after carrying forward: {after}"
    );
    assert_eq!(after["expSummary"]["structureBoundLoopCount"], 0, "{after}");
    assert!(
        after["expSummary"]["focusingAlphaCount"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "carried-forward resolution should register EXP >= 5 focusingAlphaCount: {after}"
    );
}
