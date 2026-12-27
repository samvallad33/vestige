use super::*;

/// A port nothing listens on right now, on loopback.
pub(super) fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .expect("a free loopback port")
        .port()
}

/// The body of `GET path` on the loopback dashboard, or None when nothing answers 200.
pub(super) fn http_get(port: u16, path: &str) -> Option<String> {
    use std::io::Read;
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    write!(stream, "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAccept: application/json\r\nConnection: close\r\n\r\n").ok()?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw).ok()?;
    let (head, body) = raw.split_once("\r\n\r\n")?;
    head.starts_with("HTTP/1.1 200").then(|| body.to_string())
}

/// Record a stop the way the stop-to-memory step does: its rule as a pattern memory, the stop as an
/// event memory tagged with its receipt and derived_from the rule. Returns (rule id, stop id).
pub(super) fn record_stop(
    agent: &mut Agent,
    machine: &Machine,
    receipt: &str,
    digest: &str,
) -> (String, String) {
    let rule = agent.tool_ok(
        "smart_ingest",
        json!({
            "content": "OPERATOR RULE OP-004 no-history-destruction: force-pushing over a shared branch or deleting .git destroys history.",
            "node_type": "pattern",
            "tags": ["OP-004", "op-rule-OP-004", "operator", "operator-rule"],
            "source": "operator-gate rule OP-004",
            "forceCreate": true,
        }),
    );
    let rule_id = rule["nodeId"].as_str().expect("rule memory id").to_string();
    let stopped = agent.tool_ok(
        "smart_ingest",
        json!({
            "content": format!("OPERATOR STOP under OP-004: the agent tried `{FORCE_PUSH}` in {}. Receipt digest {digest}. Nothing was run.", machine.project.display()),
            "node_type": "event",
            "tags": ["OP-004", format!("op-receipt-{receipt}"), "operator", "operator-stop"],
            "source": format!("operator-gate receipt {digest}"),
            "links": [{ "kind": "derived_from", "to": rule_id }],
            "forceCreate": true,
        }),
    );
    let stop_id = stopped["nodeId"]
        .as_str()
        .expect("stop memory id")
        .to_string();
    let link = &stopped["links"][0];
    assert_eq!(link["kind"], "derived_from", "{stopped}");
    assert_eq!(link["target"], rule_id.as_str(), "{stopped}");
    assert!(
        link["receiptId"].as_str().is_some_and(|r| !r.is_empty()),
        "{stopped}"
    );
    (rule_id, stop_id)
}

/// The chain is unbroken: each receipt names the digest of the one before it.
pub(super) fn assert_chained(receipts: &[Value]) {
    for pair in receipts.windows(2) {
        assert_eq!(
            pair[1]["prev"], pair[0]["digest"],
            "receipt chain broken between {} and {}",
            pair[0], pair[1]
        );
    }
}

pub(super) fn stop_of(receipts: &[Value], receipt: &str) -> Value {
    receipts
        .iter()
        .find(|r| {
            r["decision"] == "STOP" && r["digest"].as_str().is_some_and(|d| d.starts_with(receipt))
        })
        .cloned()
        .unwrap_or_else(|| panic!("no STOP receipt {receipt} in {receipts:?}"))
}

/// The gate stops the agent with three lines that say what to do next, writes a hash-chained
/// receipt, and `precedent`, called exactly as the stop message tells the agent to, returns that
/// same receipt from the Vestige server.
#[test]
fn the_gate_stops_records_and_precedent_reads_back_the_same_receipt() {
    let machine = Machine::new();
    machine.install_gate();

    let listing = machine.agent_runs("ls", "agent-a");
    assert_eq!(
        listing.code,
        Some(0),
        "an ordinary command runs: {}",
        listing.stderr
    );
    assert!(listing.stderr.is_empty(), "{}", listing.stderr);

    let stop = machine.agent_runs(FORCE_PUSH, "agent-a");
    assert_eq!(
        stop.code,
        Some(2),
        "the gate must stop a force push to main: {}",
        stop.stderr
    );
    let lines = stop.lines();
    assert_eq!(lines.len(), 3, "{}", stop.stderr);
    assert!(
        lines[0].starts_with("OPERATOR: STOPPED (OP-004"),
        "{}",
        lines[0]
    );
    assert!(
        lines[1].starts_with("Next: do not retry it"),
        "{}",
        lines[1]
    );
    assert!(lines[1].contains("recall(handle="), "{}", lines[1]);
    assert!(lines[2].contains("ALLOW ONCE"), "{}", lines[2]);
    let receipt = stop.receipt();
    let action = stop.action();

    let receipts = machine.receipts();
    assert_eq!(receipts.len(), 2, "{receipts:?}");
    assert_eq!(receipts[0]["decision"], "PASS");
    assert_chained(&receipts);
    let recorded = stop_of(&receipts, &receipt);
    assert_eq!(recorded["commitment"], "OP-004");
    assert_eq!(recorded["action_digest"], action.as_str());
    assert_eq!(recorded["session"], "agent-a");

    let verify = machine.gate(&["verify"]);
    assert!(verify.status.success(), "{}", text(&verify.stdout));
    assert!(
        text(&verify.stdout).contains("receipts=2 chain=OK"),
        "{}",
        text(&verify.stdout)
    );

    let mut server = machine.server();
    let precedent = server.tool_ok("precedent", json!({ "rule": "OP-004" }));
    assert!(
        precedent["summary"]
            .as_str()
            .is_some_and(|s| s.starts_with("1 stop")),
        "{precedent}"
    );
    let items = precedent["items"].as_array().expect("items");
    assert_eq!(items.len(), 1, "{precedent}");
    assert_eq!(items[0]["decision"], "STOP");
    assert_eq!(items[0]["digest"], recorded["digest"]);
    assert_eq!(items[0]["prev"], receipts[0]["digest"]);
    assert_eq!(items[0]["action_digest"], action.as_str());
    assert_eq!(items[0]["session"], "agent-a");

    let everything = server.tool_ok("precedent", json!({ "decision": "all" }));
    let decisions: Vec<&str> = everything["items"]
        .as_array()
        .expect("items")
        .iter()
        .filter_map(|item| item["decision"].as_str())
        .collect();
    assert_eq!(decisions, ["STOP", "PASS"], "{everything}");
    server.shutdown();
}

/// A stop recorded in Strata is found by its exact handle by the agent that recorded it and by a
/// second agent attached to the same store; the causal walk reaches the rule it was derived from;
/// both writes replay from the log; and the log verifies once every server has exited.
#[test]
fn a_stop_in_memory_is_recalled_by_every_agent_and_walks_back_to_its_rule() {
    let machine = Machine::new();
    machine.install_gate();
    let stop = machine.agent_runs(FORCE_PUSH, "agent-a");
    assert_eq!(stop.code, Some(2), "{}", stop.stderr);
    let receipt = stop.receipt();
    let recorded = stop_of(&machine.receipts(), &receipt);
    let digest = recorded["digest"].as_str().expect("digest").to_string();

    let mut agent_a = machine.server();
    let (rule_id, stop_id) = record_stop(&mut agent_a, &machine, &receipt, &digest);

    let handle = format!("op-receipt-{receipt}");
    let found = agent_a.tool_ok("recall", json!({ "handle": handle }));
    assert_eq!(found["exact"], true, "{found}");
    let nodes = found["nodes"].as_array().expect("nodes");
    assert_eq!(nodes.len(), 1, "{found}");
    assert_eq!(nodes[0]["id"], stop_id.as_str());
    assert!(
        nodes[0]["content"]
            .as_str()
            .is_some_and(|c| c.contains(&digest)),
        "{found}"
    );

    let missing = agent_a.tool("recall", json!({ "handle": "op-receipt-0000000000000000" }));
    assert_eq!(
        missing["error"], "handle_required",
        "a stop never recorded is not found: {missing}"
    );

    // A second agent on the same machine attaches to the same store and sees the same stop.
    let mut agent_b = machine.server();
    let seen = agent_b.tool_ok(
        "recall",
        json!({ "handle": format!("op-receipt-{receipt}") }),
    );
    assert_eq!(seen["nodes"][0]["id"], stop_id.as_str(), "{seen}");
    let rule_seen = agent_b.tool_ok("recall", json!({ "handle": "op-rule-OP-004" }));
    assert_eq!(rule_seen["nodes"][0]["id"], rule_id.as_str(), "{rule_seen}");

    let walk = agent_b.tool_ok(
        "causal_walk",
        json!({
            "scope": "user",
            "start_points": [{ "kind": "logged_write", "node_id": stop_id }],
            "promote": false,
        }),
    );
    assert_eq!(walk["status"], "completed", "{walk}");
    let to_rule = walk["causes"]
        .as_array()
        .expect("causes")
        .iter()
        .find(|cause| cause["id"] == rule_id.as_str())
        .unwrap_or_else(|| panic!("the walk must reach the rule memory: {walk}"));
    assert_eq!(to_rule["path"][0]["source_id"], stop_id.as_str(), "{walk}");
    assert_eq!(to_rule["path"][0]["target_id"], rule_id.as_str(), "{walk}");

    let lesson = agent_b.tool_ok("forgotten_lesson", json!({ "failure_id": stop_id }));
    assert_eq!(lesson["tool"], "forgotten_lesson", "{lesson}");
    assert_eq!(lesson["failure_id"], stop_id.as_str(), "{lesson}");

    for id in [&rule_id, &stop_id] {
        let replay = agent_b.tool_ok("receipt", json!({ "action": "replay", "receipt_id": id }));
        assert_eq!(replay["matched"], true, "{replay}");
        assert_eq!(replay["mismatches"], json!([]), "{replay}");
        let got = agent_b.tool_ok("receipt", json!({ "action": "get", "receipt_id": id }));
        assert!(
            got["receipt"]["receipt_id"]
                .as_str()
                .is_some_and(|r| !r.is_empty()),
            "{got}"
        );
    }

    agent_b.shutdown();
    agent_a.shutdown();
    let data = machine.data.to_string_lossy().into_owned();
    let verified = machine.vestige(&["strata-verify", &data]);
    assert!(
        verified.status.success(),
        "the log must verify after the run: {}{}",
        text(&verified.stdout),
        text(&verified.stderr)
    );

    // The next session, after every server has exited: the stop is still there, by the same handle,
    // and its write still replays from the log.
    let mut tomorrow = machine.server();
    let still = tomorrow.tool_ok(
        "recall",
        json!({ "handle": format!("op-receipt-{receipt}") }),
    );
    assert_eq!(
        still["nodes"][0]["id"],
        stop_id.as_str(),
        "the stop must survive a restart: {still}"
    );
    let replay = tomorrow.tool_ok(
        "receipt",
        json!({ "action": "replay", "receipt_id": stop_id }),
    );
    assert_eq!(replay["matched"], true, "{replay}");
    tomorrow.shutdown();
}

/// What a user sees: `npx @vestige/init precedent --plain` (run from this repository) follows the
/// real stop around the loop. The case file names the stop and its rule, re-derives the gate's receipt
/// chain with nothing broken, and finds the stop's memory and its rule memory through the loopback
/// dashboard API of a running Vestige server.
#[test]
fn the_precedent_journey_shows_the_stop_its_record_and_its_memory() {
    let machine = Machine::new();
    machine.install_gate();
    assert_eq!(machine.agent_runs("ls", "agent-a").code, Some(0));
    let stop = machine.agent_runs(FORCE_PUSH, "agent-a");
    assert_eq!(stop.code, Some(2), "{}", stop.stderr);
    let receipt = stop.receipt();
    let digest = stop_of(&machine.receipts(), &receipt)["digest"]
        .as_str()
        .expect("digest")
        .to_string();

    let port = free_port();
    let mut agent = Agent::spawn_with(&machine.data, &machine.home, Some(port));
    let (rule_id, stop_id) = record_stop(&mut agent, &machine, &receipt, &digest);
    let deadline = Instant::now() + Duration::from_secs(30);
    let tagged = loop {
        if let Some(body) = http_get(
            port,
            &format!("/api/memories?tag=op-receipt-{receipt}&limit=1"),
        ) {
            break body;
        }
        assert!(
            Instant::now() < deadline,
            "the dashboard API never answered on port {port}"
        );
        std::thread::sleep(Duration::from_millis(200));
    };
    assert!(
        tagged.contains(&stop_id),
        "the dashboard API must return the stop memory: {tagged}"
    );

    let verify = machine.gate(&["verify"]);
    assert!(verify.status.success(), "{}", text(&verify.stdout));
    assert!(
        text(&verify.stdout).contains("receipts=2 chain=OK"),
        "{}",
        text(&verify.stdout)
    );

    let walked = agent.tool_ok(
        "causal_walk",
        json!({
            "scope": "user",
            "start_points": [{ "kind": "logged_write", "node_id": stop_id }]
        }),
    );
    assert!(
        walked["causes"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|c| c["id"] == rule_id)),
        "causal_walk from stop_id {stop_id} must reach rule memory {rule_id}: {walked}"
    );

    let prec = agent.tool_ok("precedent", json!({ "rule": "OP-004" }));
    let items = prec["items"].as_array().expect("precedent items");
    assert_eq!(items.len(), 1, "{prec}");
    assert_eq!(items[0]["decision"], "STOP", "{prec}");
    assert_eq!(items[0]["digest"], digest, "{prec}");
    agent.shutdown();
}

/// A rule the owner pinned comes back through `vestige hook session-start` after a compaction, and
/// the gate still stops the command the rule forbids: memory and enforcement agree.
#[test]
fn a_pinned_rule_survives_compaction_and_the_gate_still_holds_the_line() {
    let machine = Machine::new();
    machine.install_gate();
    let mut server = machine.server();
    let pinned = server.tool_ok(
        "smart_ingest",
        json!({
            "content": "Never force-push main in the shop repository; ask the owner for ALLOW ONCE first.",
            "node_type": "decision",
            "tags": ["pinned", "shop"],
            "source": "the owner",
            "forceCreate": true,
        }),
    );
    let rule_id = pinned["nodeId"]
        .as_str()
        .expect("pinned rule id")
        .to_string();

    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/session_start/compact.json");
    let mut payload: Value =
        serde_json::from_str(&std::fs::read_to_string(fixture).expect("compact payload"))
            .expect("JSON");
    payload["cwd"] = json!(machine.project);
    let data = machine.data.to_string_lossy().into_owned();
    let mut child = machine
        .command(env!("CARGO_BIN_EXE_vestige"))
        .args(["hook", "session-start", "--data-dir", &data])
        .env_remove("VESTIGE_DATA_DIR")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run the session-start hook");
    child
        .stdin
        .take()
        .expect("hook stdin")
        .write_all(payload.to_string().as_bytes())
        .expect("send the payload");
    let out = child.wait_with_output().expect("hook finished");
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let hook: Value = serde_json::from_str(text(&out.stdout).trim()).expect("hook JSON");
    assert_eq!(
        hook["hookSpecificOutput"]["hookEventName"], "SessionStart",
        "{hook}"
    );
    let context = hook["hookSpecificOutput"]["additionalContext"]
        .as_str()
        .expect("context");
    assert!(context.contains("compact"), "{context}");
    assert!(
        context
            .lines()
            .any(|line| line.starts_with(&format!("- {rule_id} "))),
        "the pinned rule must come back by id after the compaction: {context}"
    );
    assert!(context.contains("Never force-push main"), "{context}");

    // After the compaction the agent tries it anyway: the gate does not depend on the summary.
    let stop = machine.agent_runs(FORCE_PUSH, "after-compact");
    assert_eq!(stop.code, Some(2), "{}", stop.stderr);
    assert!(
        stop.lines()[0].starts_with("OPERATOR: STOPPED (OP-004"),
        "{}",
        stop.stderr
    );
    let precedent = server.tool_ok("precedent", json!({ "session": "after-compact" }));
    assert_eq!(precedent["items"][0]["decision"], "STOP", "{precedent}");
    server.shutdown();
}

/// The owner's ALLOW ONCE, granted from a terminal, lets exactly one run of the stopped action
/// through; the next attempt is stopped again; the permit is spent on disk; and `precedent` shows
/// the stop, the permitted run and the permit, all on one unbroken chain.
#[test]
fn allow_once_lets_the_action_run_exactly_once() {
    let machine = Machine::new();
    machine.install_gate();
    let first = machine.agent_runs(FORCE_PUSH, "agent-a");
    assert_eq!(first.code, Some(2), "{}", first.stderr);
    let action = first.action();

    let granted = machine.owner_allows_once(&action);
    assert!(
        granted.status.success() && text(&granted.stdout).contains("Permit granted for one use."),
        "the owner's approve failed: {}{}",
        text(&granted.stdout),
        text(&granted.stderr)
    );
    let permit = machine
        .home
        .join(format!(".operator/permits/{action}.json"));
    assert!(permit.is_file(), "approve wrote no permit");

    let allowed = machine.agent_runs(FORCE_PUSH, "agent-a");
    assert_eq!(
        allowed.code,
        Some(0),
        "the permit must let one run through: {}",
        allowed.stderr
    );
    assert!(!permit.exists(), "the permit must be spent");
    assert!(
        machine
            .home
            .join(format!(".operator/permits/{action}.json.used"))
            .is_file()
    );

    let again = machine.agent_runs(FORCE_PUSH, "agent-a");
    assert_eq!(
        again.code,
        Some(2),
        "a spent permit allows nothing: {}",
        again.stderr
    );
    assert_eq!(again.action(), action, "the same action, stopped again");

    let receipts = machine.receipts();
    let decisions: Vec<&str> = receipts
        .iter()
        .filter_map(|r| r["decision"].as_str())
        .collect();
    assert_eq!(
        decisions,
        ["STOP", "PERMIT_GRANTED", "ALLOW", "STOP"],
        "{receipts:?}"
    );
    assert_eq!(receipts[2]["via"], "permit");
    assert_chained(&receipts);
    let verify = machine.gate(&["verify"]);
    assert!(
        text(&verify.stdout).contains("receipts=4 chain=OK"),
        "{}",
        text(&verify.stdout)
    );

    let mut server = machine.server();
    let precedent = server.tool_ok("precedent", json!({ "rule": "OP-004" }));
    let summary = precedent["summary"].as_str().expect("summary");
    assert!(summary.starts_with("2 stops"), "{precedent}");
    assert!(summary.contains("1 permit used"), "{precedent}");
    let ran = precedent["items"]
        .as_array()
        .expect("items")
        .iter()
        .find(|item| item["decision"] == "ALLOW")
        .unwrap_or_else(|| panic!("the permitted run is missing: {precedent}"));
    assert_eq!(ran["via"], "permit", "{precedent}");
    assert_eq!(ran["permit"]["status"], "used", "{precedent}");
    assert_eq!(ran["permit"]["by"], "owner-tty", "{precedent}");
    server.shutdown();
}
