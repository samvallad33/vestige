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

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::print_stderr,
    clippy::needless_pass_by_value,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "integration test harness helpers panic on assertion failure"
)]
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
            .arg("--control-plane")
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
    let git_status = Command::new("git")
        .current_dir(repo_dir.path())
        .args(["init", "--quiet"])
        .status()
        .expect("git init");
    assert!(git_status.success(), "git init failed");
    let _ = Command::new("git")
        .current_dir(repo_dir.path())
        .args(["config", "user.name", "Test"])
        .status();
    let _ = Command::new("git")
        .current_dir(repo_dir.path())
        .args(["config", "user.email", "test@example.invalid"])
        .status();
    let _ = Command::new("git")
        .current_dir(repo_dir.path())
        .args(["add", "src/cli.rs"])
        .status();
    let _ = Command::new("git")
        .current_dir(repo_dir.path())
        .args(["commit", "--quiet", "-m", "init"])
        .status();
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
            "retrotrace",
            "curate",
            "precedent",
            "exhume",
            "fossilize",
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

    // 2. Clean initial store has 100% clear space (10_000 bps) and defaults to "user" scope.
    let initial = s.call_tool("session", json!({ "action": "status", "view": "focusing" }));
    assert_eq!(initial["view"], "focusing");
    assert_eq!(initial["protocol"], "gendlin-focusing-v1");
    assert_eq!(initial["scope"], "user");
    assert_eq!(initial["clearingSpace"]["clear_space_ratio_bps"], 10_000);
    assert_eq!(initial["clearingSpace"]["total_unresolved"], 0);

    // 3. Record a repeated unclosed failure loop (leafing) + unverified decision claim.
    let fail_1 = s.call_tool(
        "fossilize",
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
        "fossilize",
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
        "fossilize",
        json!({
            "content": "Assumed cli in src/cli.rs:1 uses --mode flag without verifying --help",
            "node_type": "decision",
            "repo_path": repo_str,
            "files": ["src/cli.rs"],
            "tags": ["assumption", "hold-conflict"],
            "links": [{ "kind": "derived_from", "to": fail_1_id }],
            "decision_why": {
                "root_cause": "Guessed CLI flag syntax after first --mode error.",
                "invariant": "Check CLI --help output before proposing CLI flags.",
                "rejected_alternatives": [{ "alternative": "Retry `--mode` blindly", "why_rejected": "Fails parser validation without --help." }],
                "verification": "pending --help check"
            },
            "outputProfile": "compact"
        }),
    );
    let claim_id = unverified_claim["nodeId"]
        .as_str()
        .expect("claim nodeId")
        .to_string();

    // Scope isolation: another scope sees zero unresolved concerns from "user" scope.
    let isolated_scope = s.call_tool(
        "session",
        json!({ "action": "status", "view": "focusing", "scope": "isolated-team" }),
    );
    assert_eq!(isolated_scope["scope"], "isolated-team");
    assert_eq!(isolated_scope["clearingSpace"]["total_unresolved"], 0);

    // Titration cap: limit=1 parks only the single highest-salience stoppage and defers the rest.
    let titrated_one = s.call_tool(
        "session",
        json!({ "action": "status", "view": "focusing", "limit": 1 }),
    );
    assert_eq!(
        titrated_one["clearingSpace"]["parked"]
            .as_array()
            .expect("parked")
            .len(),
        1
    );
    // Titration cap: limit=1 parks only the single highest-salience stoppage (collapsing
    // both repeats of `fail-cli-empty-argv` into 1 concern with repeat_count=2) and defers the tangle.
    assert_eq!(titrated_one["clearingSpace"]["deferred_count"], 1);

    // Verify Clearing a Space surfaces the repeated stopped process & conflict tangle,
    // and EXP flags the unverified decision claim as premature closure without leaking
    // incoming `derived_from` onto fail_1.
    let mid = s.call_tool(
        "session",
        json!({ "action": "status", "view": "focusing", "all_scopes": true, "limit": 4 }),
    );
    assert!(mid["scope"].is_null(), "{mid}");
    let mid_parked = mid["clearingSpace"]["parked"]
        .as_array()
        .expect("parked concerns");
    assert_eq!(
        mid["clearingSpace"]["total_unresolved"]
            .as_u64()
            .unwrap_or(0),
        2,
        "expected 1 deduplicated repeated-failure concern + 1 hold-conflict tangle in Clearing a Space: {mid}"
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
    assert_eq!(
        mid["expSummary"]["structureBoundLoopCount"], 2,
        "both repeated unclosed failures must classify as structure-bound loops: {mid}"
    );
    assert_eq!(
        mid["expSummary"]["prematureClosureCount"], 1,
        "unverified decision claim must register prematureClosureCount=1: {mid}"
    );
    assert_eq!(
        mid["expSummary"]["focusingAlphaCount"], 0,
        "neither unclosed loops nor unverified conflicted decision may inflate focusingAlphaCount: {mid}"
    );
    let queue = mid["expSummary"]["deepeningQueue"]
        .as_array()
        .expect("deepeningQueue");
    assert!(
        queue
            .iter()
            .any(|item| item["handle"] == claim_id && item["prematureClosureRisk"] == true),
        "deepeningQueue must surface premature closure risk for {claim_id}: {mid}"
    );

    // 4. Carry forward: supersede the unverified claim & close BOTH stopped failure handles.
    let fix = s.call_tool(
        "fossilize",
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
            "decision_why": {
                "root_cause": "src/cli.rs rejected unknown --mode flag.",
                "invariant": "Inspect --help before passing subcommand options.",
                "rejected_alternatives": [{ "alternative": "Pass `--mode` without parser flag", "why_rejected": "Rejected with exit code 2." }],
                "verification": "cargo test --test gendlin_focusing_stdio"
            },
            "outputProfile": "compact"
        }),
    );
    let fix_id = fix["nodeId"].as_str().expect("fix nodeId").to_string();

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
    assert_eq!(after["expSummary"]["prematureClosureCount"], 0, "{after}");
    assert!(
        after["expSummary"]["focusingAlphaCount"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "carried-forward resolution should register EXP >= 5 focusingAlphaCount: {after}"
    );

    // 5. Partner-retirement untangling: retiring a conflicting counterpart untangles the survivor.
    let pole_b = s.call_tool(
        "fossilize",
        json!({
            "content": "Stale provisional constraint on src/cli.rs:1 before untangling",
            "node_type": "decision",
            "repo_path": repo_str,
            "files": ["src/cli.rs"],
            "tags": ["verified", "provisional-pole"],
            "links": [{ "kind": "derived_from", "to": fix_id }],
            "decision_why": {
                "root_cause": "Initial CLI rule applied globally to empty and populated argv.",
                "invariant": "Separate empty-argv and populated-argv dispatch contracts.",
                "rejected_alternatives": [{ "alternative": "Single unscoped argv rule", "why_rejected": "Collides with empty-slice fallback." }],
                "verification": "cargo test --test gendlin_focusing_stdio"
            },
            "outputProfile": "compact"
        }),
    );
    let pole_b_id = pole_b["nodeId"]
        .as_str()
        .expect("pole_b nodeId")
        .to_string();

    let pole_a = s.call_tool(
        "fossilize",
        json!({
            "content": "Scoped CLI rule in src/cli.rs:1 colliding with provisional pole",
            "node_type": "decision",
            "repo_path": repo_str,
            "files": ["src/cli.rs"],
            "tags": ["verified", format!("conflict:{pole_b_id}")],
            "links": [{ "kind": "derived_from", "to": fix_id }],
            "decision_why": {
                "root_cause": "Populated argv requires scoped dispatch separate from provisional pole.",
                "invariant": "Enforce scoped CLI dispatch on non-empty argv.",
                "rejected_alternatives": [{ "alternative": "Keep provisional pole unscoped", "why_rejected": "Creates active conflict hold on src/cli.rs." }],
                "verification": "cargo test --test gendlin_focusing_stdio"
            },
            "outputProfile": "compact"
        }),
    );
    let pole_a_id = pole_a["nodeId"]
        .as_str()
        .expect("pole_a nodeId")
        .to_string();

    let tangled = s.call_tool("session", json!({ "action": "status", "view": "focusing" }));
    assert_eq!(tangled["clearingSpace"]["total_unresolved"], 1, "{tangled}");
    assert_eq!(
        tangled["clearingSpace"]["parked"][0]["handle"], pole_a_id,
        "{tangled}"
    );
    assert_eq!(
        tangled["clearingSpace"]["parked"][0]["kind"], "tangle_conflict",
        "{tangled}"
    );

    let untangle_b = s.call_tool(
        "fossilize",
        json!({
            "content": "Scoped replacement for provisional pole in src/cli.rs:1",
            "node_type": "decision",
            "repo_path": repo_str,
            "files": ["src/cli.rs"],
            "tags": ["verified", "scoped-pole"],
            "links": [{ "kind": "supersedes", "to": pole_b_id }],
            "decision_why": {
                "root_cause": "Provisional pole conflicted with scoped argv rule.",
                "invariant": "Retire provisional pole via explicit scoped replacement.",
                "rejected_alternatives": [{ "alternative": "Leave both poles active", "why_rejected": "Leaves unresolved tangle_conflict in Clearing a Space." }],
                "verification": "cargo test --test gendlin_focusing_stdio"
            },
            "outputProfile": "compact"
        }),
    );
    assert!(untangle_b.get("nodeId").is_some(), "{untangle_b}");

    let untangled = s.call_tool("session", json!({ "action": "status", "view": "focusing" }));
    assert_eq!(
        untangled["clearingSpace"]["total_unresolved"], 0,
        "retiring conflict partner {pole_b_id} must untangle surviving {pole_a_id}: {untangled}"
    );
    assert_eq!(
        untangled["clearingSpace"]["clear_space_ratio_bps"], 10_000,
        "{untangled}"
    );
    assert_eq!(
        untangled["expSummary"]["prematureClosureCount"], 0,
        "{untangled}"
    );

    // 6. Epistemic fraud guard: an unverified decision that merely `supersedes` an older note
    //    and adds outgoing `evidence_of` (without a witness receipt or closing a stoppage) must
    //    register prematureClosureCount >= 1 rather than faking Stage6FeltShift.
    let baseline = s.call_tool(
        "fossilize",
        json!({
            "content": "Baseline CLI parser note before speculative rewrite",
            "node_type": "note",
            "tags": ["baseline-note"],
            "outputProfile": "compact"
        }),
    );
    let baseline_id = baseline["nodeId"]
        .as_str()
        .expect("baseline nodeId")
        .to_string();

    let fake_claim = s.call_tool(
        "fossilize",
        json!({
            "content": "Speculative decision on src/cli.rs:1 superseding baseline without witness",
            "node_type": "decision",
            "repo_path": repo_str,
            "files": ["src/cli.rs"],
            "tags": ["speculative-rewrite"],
            "links": [
                { "kind": "supersedes", "to": baseline_id },
                { "kind": "evidence_of", "to": fix_id }
            ],
            "decision_why": {
                "root_cause": "Proposed parser rewrite without running execution witness.",
                "invariant": "Require execution witness before claiming Stage6FeltShift.",
                "rejected_alternatives": [{ "alternative": "Skip witness check", "why_rejected": "Triggers EXP premature closure risk." }],
                "verification": "unwitnessed-speculative-check"
            },
            "outputProfile": "compact"
        }),
    );
    let fake_claim_id = fake_claim["nodeId"]
        .as_str()
        .expect("fake_claim nodeId")
        .to_string();

    let fraud_check = s.call_tool("session", json!({ "action": "status", "view": "focusing" }));
    assert_eq!(
        fraud_check["expSummary"]["prematureClosureCount"], 1,
        "supersedes + outgoing evidence_of without receipt must flag prematureClosureCount=1: {fraud_check}"
    );
    assert!(
        fraud_check["expSummary"]["deepeningQueue"]
            .as_array()
            .expect("deepeningQueue")
            .iter()
            .any(|item| item["handle"] == fake_claim_id && item["prematureClosureRisk"] == true),
        "speculative decision {fake_claim_id} must surface in deepeningQueue: {fraud_check}"
    );

    // 7. Strata `reopened` regression: reopening `fix_id` falsifies the prior Felt Shift live!
    let reopened_fail = s.call_tool(
        "fossilize",
        json!({
            "content": "Regression: --mode error returned after edge-case refactor",
            "node_type": "note",
            "tags": ["cli-regression"],
            "links": [{ "kind": "reopened", "to": fix_id }],
            "outputProfile": "compact"
        }),
    );
    let reopened_id = reopened_fail["nodeId"]
        .as_str()
        .expect("reopened nodeId")
        .to_string();

    let after_reopen = s.call_tool("session", json!({ "action": "status", "view": "focusing" }));
    let reopen_parked = after_reopen["clearingSpace"]["parked"]
        .as_array()
        .expect("parked");
    assert!(
        reopen_parked
            .iter()
            .any(|p| p["handle"] == reopened_id && p["kind"] == "stopped_process"),
        "reopened link must park regression {reopened_id} as stopped_process: {after_reopen}"
    );
    assert!(
        reopen_parked
            .iter()
            .any(|p| p["handle"] == fix_id && p["kind"] == "open_felt_crux"),
        "reopened link must resurface falsified fix {fix_id} as open_felt_crux: {after_reopen}"
    );

    // 8. `session(action="start")` surfaces non-null `focusing_space.lead_crux` scoped to "user".
    let boot = s.call_tool("session", json!({ "action": "start", "cwd": repo_str }));
    assert!(
        boot["focusing_space"]["lead_crux"].is_object(),
        "session(action='start') must populate non-null lead_crux when concerns exist: {boot}"
    );
    assert_eq!(
        boot["focusing_space"]["lead_crux"]["handle"], reopened_id,
        "lead_crux must prioritize the highest-salience stopped_process: {boot}"
    );

    // 9. Explicit 6-movement cycle via `curate(action="focus", params={...})`:
    //    open -> propose_handle -> reject_handle -> propose_handle -> attach_facet -> cross_facets -> untangle -> carry_forward.
    let opened = s.call_tool(
        "curate",
        json!({
            "action": "focus",
            "params": {
                "mode": "open",
                "referent_handle": reopened_id,
                "anchor_instance": "CLI --mode error reappeared on empty argument slice",
                "crux_tension": "Fix handled populated argv but failed on empty slice"
            }
        }),
    );
    assert_eq!(
        opened["process"]["state"], "direct_referent_anchored",
        "{opened}"
    );
    assert!(
        opened["process"]["cleared_space_ratio_bps"].is_number(),
        "{opened}"
    );

    let prop_bad = s.call_tool(
        "curate",
        json!({
            "action": "focus",
            "params": {
                "mode": "propose_handle",
                "referent_handle": reopened_id,
                "candidate_id": "cand-bad",
                "phrasing": "Disable --mode parser entirely"
            }
        }),
    );
    assert_eq!(prop_bad["process"]["state"], "handle_probing", "{prop_bad}");

    let rejected = s.call_tool(
        "curate",
        json!({
            "action": "focus",
            "params": {
                "mode": "reject_handle",
                "referent_handle": reopened_id,
                "reason": "Disabling --mode breaks valid callers"
            }
        }),
    );
    assert!(
        rejected["nodeId"].is_string(),
        "reject_handle records trace note: {rejected}"
    );
    assert_eq!(
        rejected["process"]["rejected_handles"][0]["rejection_reason"],
        "Disabling --mode breaks valid callers"
    );

    let prop_good = s.call_tool(
        "curate",
        json!({
            "action": "focus",
            "params": {
                "mode": "propose_handle",
                "referent_handle": reopened_id,
                "candidate_id": "cand-good",
                "phrasing": "Guard empty slice before --mode token dispatch"
            }
        }),
    );
    assert_eq!(
        prop_good["process"]["state"], "handle_probing",
        "{prop_good}"
    );

    let f1 = s.call_tool(
        "curate",
        json!({
            "action": "focus",
            "params": {
                "mode": "attach_facet",
                "referent_handle": reopened_id,
                "facet_id": "facet-empty-argv",
                "observation": "Empty argv unit test reproduces panic at slice index 0",
                "witness_handles": ["src/cli.rs", reopened_id],
                "supports": true,
                "reconciled": true
            }
        }),
    );
    assert_eq!(f1["resonance"], "resonates", "{f1}");

    let _f2 = s.call_tool(
        "curate",
        json!({
            "action": "focus",
            "params": {
                "mode": "attach_facet",
                "referent_handle": reopened_id,
                "facet_id": "facet-nonempty-argv",
                "observation": "Populated argv test continues passing with bounds guard",
                "witness_handles": ["src/cli.rs", fix_id],
                "supports": true,
                "reconciled": true
            }
        }),
    );

    let crossed = s.call_tool(
        "curate",
        json!({
            "action": "focus",
            "params": {
                "mode": "cross_facets",
                "referent_handle": reopened_id,
                "primary_facet_id": "facet-empty-argv",
                "lens_facet_id": "facet-nonempty-argv",
                "inherent_link": "Both paths share slice head inspection in src/cli.rs",
                "emergent_pattern": "Use .first() pattern match before flag dispatch"
            }
        }),
    );
    assert_eq!(
        crossed["crossing"]["shared_anchors"],
        json!(["src/cli.rs"]),
        "{crossed}"
    );

    let untangled_stance = s.call_tool(
        "curate",
        json!({
            "action": "focus",
            "params": {
                "mode": "untangle",
                "pole_a_handle": pole_a_id,
                "pole_b_handle": fix_id,
                "scope_a": "empty argv",
                "scope_b": "populated argv"
            }
        }),
    );
    assert!(
        untangled_stance["stance"]["disidentified_a"]
            .as_str()
            .unwrap_or("")
            .contains(&pole_a_id),
        "{untangled_stance}"
    );

    // Unverified/fabricated execution receipt (`receiptVerified == false`) MUST be rejected
    // by `carry_forward` without writing any `Closes` / `closed_by` edge!
    let fabricated_attempt = s.rpc(
        "tools/call",
        json!({
            "name": "curate",
            "arguments": {
                "action": "focus",
                "params": {
                    "mode": "carry_forward",
                    "referent_handle": reopened_id,
                    "execution_receipt": "rcpt-cli-empty-argv-fabricated",
                    "statement": "Use .first() slice guard in src/cli.rs before --mode dispatch",
                    "retroactive_affected_handles": [fix_id]
                }
            }
        }),
    );
    assert_eq!(
        fabricated_attempt["isError"],
        json!(true),
        "fabricated unverified execution receipt must fail carry_forward: {fabricated_attempt}"
    );
    let still_open = s.call_tool("session", json!({ "action": "status", "view": "focusing" }));
    assert!(
        still_open["clearingSpace"]["parked"]
            .as_array()
            .expect("parked after fabricated receipt rejection")
            .iter()
            .any(|p| p["handle"] == reopened_id && p["kind"] == "stopped_process"),
        "rejected fabricated carry_forward must NOT write a Closes edge for {reopened_id}: {still_open}"
    );

    // Attempting to forge reserved `"reflex-witness"` via public MCP `remember` MUST fail closed.
    let forged_witness = s.rpc(
        "tools/call",
        json!({
            "name": "fossilize",
            "arguments": {
                "content": "Forged witness attempt",
                "node_type": "event",
                "tags": ["reflex-witness", "verified"],
                "outputProfile": "compact"
            }
        }),
    );
    assert_eq!(
        forged_witness["isError"],
        json!(true),
        "forged reflex-witness tag must fail closed: {forged_witness}"
    );
    assert!(
        forged_witness
            .to_string()
            .contains("PROVENANCE_CLAIM_REJECTED"),
        "expected PROVENANCE_CLAIM_REJECTED: {forged_witness}"
    );

    // Record a real verified execution witness node in the same scope, then carry_forward succeeds!
    let real_witness = s.call_tool(
        "fossilize",
        json!({
            "content": "Execution witness: cargo test --test gendlin_focusing_stdio passed empty-argv bounds check",
            "node_type": "event",
            "tags": ["execution-witness", "verified"],
            "outputProfile": "compact"
        }),
    );
    let real_witness_id = real_witness["nodeId"]
        .as_str()
        .expect("real_witness nodeId")
        .to_string();

    let carried = s.call_tool(
        "curate",
        json!({
            "action": "focus",
            "params": {
                "mode": "carry_forward",
                "referent_handle": reopened_id,
                "execution_receipt": real_witness_id,
                "statement": "Use .first() slice guard in src/cli.rs before --mode dispatch",
                "retroactive_affected_handles": [fix_id]
            }
        }),
    );
    assert!(carried["nodeId"].is_string(), "{carried}");
    assert_eq!(carried["receiptVerified"], json!(true), "{carried}");
    assert_eq!(carried["reconsolidated"], true, "{carried}");
    assert!(
        carried["stateTransition"]
            .as_str()
            .unwrap_or("")
            .contains(&reopened_id),
        "{carried}"
    );
}
