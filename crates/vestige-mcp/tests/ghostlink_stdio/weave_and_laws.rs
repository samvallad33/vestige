use super::*;

#[test]
fn backfill_dry_run_writes_nothing_even_with_call_tracing_enabled() {
    fn snapshot(root: &Path) -> std::collections::BTreeMap<PathBuf, Vec<u8>> {
        fn visit(
            root: &Path,
            dir: &Path,
            files: &mut std::collections::BTreeMap<PathBuf, Vec<u8>>,
        ) {
            for entry in std::fs::read_dir(dir).expect("read log directory") {
                let path = entry.expect("log entry").path();
                if path.is_dir() {
                    visit(root, &path, files);
                } else {
                    files.insert(
                        path.strip_prefix(root).unwrap().to_path_buf(),
                        std::fs::read(path).expect("read log file"),
                    );
                }
            }
        }
        let mut files = std::collections::BTreeMap::new();
        visit(root, root, &mut files);
        files
    }

    let dir = data_dir();
    let home = data_dir();
    let mut server = Server::spawn_with_trace(dir.path(), home.path(), true);
    let earlier = server.call_tool_ok(
        "smart_ingest",
        json!({
            "content": "Maya felt off after dinner at Bangkok Garden",
            "tags": ["person:Maya", "place:Bangkok Garden"],
        }),
    );
    let trigger = server.call_tool_ok(
        "smart_ingest",
        json!({
            "content": "Maya has a peanut allergy",
            "tags": ["person:Maya", "allergy:peanut"],
        }),
    );
    assert_ne!(earlier["nodeId"], trigger["nodeId"]);
    let before = snapshot(&dir.path().join("log"));
    let preview = server.call_tool_ok(
        "backfill",
        json!({"trigger_id": trigger["nodeId"], "dry_run": true}),
    );
    assert_eq!(preview["dry_run"], json!(true), "{preview}");
    assert_eq!(
        snapshot(&dir.path().join("log")),
        before,
        "a dry run changed the log"
    );
    server.shutdown();
}

#[test]
fn propose_weave_and_inspect_carry_proofs_and_receipts() {
    let dir = data_dir();
    let home = data_dir();
    let mut server = spawn(dir.path(), home.path());
    let ids: Vec<String> = [
        ("Refunds need multi-row transactions.", "decision"),
        ("The March outage started in the retry loop.", "event"),
        ("Kettle descaling is due every six weeks.", "fact"),
        ("Invoices are rendered by the PDF worker.", "fact"),
    ]
    .iter()
    .map(|(content, kind)| save(&mut server, content, kind))
    .collect();

    // A cold log has no typed edges: the bridge lens is empty and says why.
    let bridge = server.call_tool_ok(
        "ghostlink",
        json!({ "mode": "propose", "lens": "bridge", "limit": 5 }),
    );
    assert!(pairs(&bridge).is_empty(), "{bridge}");
    assert!(
        bridge["admission"]["emptyBecause"].as_str().is_some(),
        "an empty bridge must explain itself: {bridge}"
    );

    // The divergent lens forces juxtapositions, each with its proof and no
    // claimed score.
    let divergent = server.call_tool_ok(
        "ghostlink",
        json!({ "mode": "propose", "lens": "divergent", "limit": 2 }),
    );
    let first = pairs(&divergent);
    assert!(!first.is_empty(), "{divergent}");
    for candidate in divergent["candidates"].as_array().unwrap() {
        assert_eq!(
            candidate["proof"]["noEdgeVerified"],
            json!(true),
            "{candidate}"
        );
        assert_eq!(candidate["proof"]["neverWoven"], json!(true), "{candidate}");
        assert_eq!(candidate["lane"], json!("juxtaposition"), "{candidate}");
        assert!(
            candidate["score"].is_null(),
            "unmeasured pairs claim no score: {candidate}"
        );
        assert!(
            candidate["compositionQuestion"]
                .as_str()
                .is_some_and(|q| q.contains("Force a composition")),
            "{candidate}"
        );
    }
    let members: Vec<&String> = first.iter().flat_map(|(a, b)| [a, b]).collect();
    let mut unique = members.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(
        unique.len(),
        members.len(),
        "each memory at most once per page"
    );
    let again = server.call_tool_ok(
        "ghostlink",
        json!({ "mode": "propose", "lens": "divergent", "limit": 2 }),
    );
    assert_eq!(pairs(&again), first, "same log head, same page");

    // Weave writes a composition record and two derived_from edges, each
    // with a receipt, and the pair leaves both lenses.
    let (a, b) = first[0].clone();
    let woven = server.call_tool_ok(
        "ghostlink",
        json!({ "mode": "weave", "first_id": a, "second_id": b,
                "outcome_type": "helpful", "lens": "divergent" }),
    );
    let receipts = woven["receipts"]
        .as_array()
        .unwrap_or_else(|| panic!("{woven}"));
    assert_eq!(receipts.len(), 3, "{woven}");
    for receipt in receipts {
        assert!(
            receipt["receiptId"]
                .as_str()
                .is_some_and(|r| r.starts_with("eff-")),
            "{receipt}"
        );
    }
    let record = woven["recordId"].as_str().unwrap().to_string();
    // Every write the weave reports resolves: the record and both edges.
    for receipt in receipts {
        let got = server.call_tool_ok(
            "receipt",
            json!({ "action": "get", "receipt_id": receipt["receiptId"] }),
        );
        assert!(got.get("error").is_none(), "{receipt}: {got}");
        let proof = server.call_tool_ok(
            "receipt",
            json!({ "action": "replay", "receipt_id": receipt["receiptId"] }),
        );
        assert_eq!(proof["matched"], json!(true), "{receipt}: {proof}");
    }

    let after = server.call_tool_ok(
        "ghostlink",
        json!({ "mode": "propose", "lens": "divergent", "limit": 50 }),
    );
    assert!(
        !pairs(&after)
            .iter()
            .any(|(x, y)| (x == &a && y == &b) || (x == &b && y == &a)),
        "a woven pair must not be proposed again: {after}"
    );
    assert!(
        !pairs(&after)
            .iter()
            .any(|(x, y)| x == &record || y == &record),
        "composition records are bridges, not ideas"
    );

    let recent = server.call_tool_ok("ghostlink", json!({ "mode": "inspect", "view": "recent" }));
    assert_eq!(recent["events"][0]["id"], json!(record), "{recent}");
    let neighbors = server.call_tool_ok(
        "ghostlink",
        json!({ "mode": "inspect", "view": "neighbors", "memory_id": a }),
    );
    assert_eq!(
        neighbors["neighbors"][0]["memoryId"],
        json!(b),
        "{neighbors}"
    );
    assert!(ids.contains(&a) && ids.contains(&b));

    // The hidden graph alias still dispatches, to the same engine.
    let alias = server.call_tool_ok("graph", json!({ "action": "never_composed", "limit": 3 }));
    assert_eq!(alias["lens"], json!("bridge"), "{alias}");
    server.shutdown();
}

#[test]
fn harden_seeds_once_then_reports_every_law_present() {
    let dir = data_dir();
    let home = data_dir();
    let mut server = spawn(dir.path(), home.path());
    let first = server.call_tool_ok("ghostlink", json!({ "mode": "harden" }));
    assert_eq!(first["lawsSource"]["kind"], json!("embedded"), "{first}");
    assert_eq!(first["laws"], json!(6), "{first}");
    assert_eq!(first["seeded"], json!(6), "{first}");
    assert_eq!(first["failed"], json!(0), "{first}");
    for result in first["results"].as_array().unwrap() {
        assert!(
            result["receiptId"]
                .as_str()
                .is_some_and(|r| r.starts_with("eff-")),
            "a seeded law carries its receipt: {result}"
        );
    }
    let second = server.call_tool_ok("ghostlink", json!({ "mode": "harden" }));
    assert_eq!(second["seeded"], json!(0), "{second}");
    assert_eq!(second["already_present"], json!(6), "{second}");
    let laws = server.call_tool_ok("recall", json!({ "handle": "invariant-law" }));
    assert_eq!(
        laws["nodes"].as_array().map(Vec::len),
        Some(6),
        "no duplicate law memories: {laws}"
    );
    server.shutdown();
}

#[test]
fn a_laws_file_wins_and_a_malformed_one_names_itself() {
    let dir = data_dir();
    let home = data_dir();
    std::fs::write(
        dir.path().join("ghostlink-laws.json"),
        json!({ "ghostlink_invariant_laws": [{
            "id": "LAW-TEST", "name": "Test law", "law": "Every retry carries its attempt id.",
            "signals": ["retry"], "severity_if_absent": "High"
        }]})
        .to_string(),
    )
    .unwrap();
    let mut server = spawn(dir.path(), home.path());
    let seeded = server.call_tool_ok("ghostlink", json!({ "mode": "harden" }));
    assert_eq!(seeded["lawsSource"]["kind"], json!("file"), "{seeded}");
    assert_eq!(seeded["laws"], json!(1), "{seeded}");
    assert_eq!(seeded["results"][0]["lawId"], json!("LAW-TEST"), "{seeded}");
    server.shutdown();

    let broken = data_dir();
    std::fs::write(broken.path().join("ghostlink-laws.json"), "{ not json").unwrap();
    let mut server = spawn(broken.path(), home.path());
    let refused = server.call_tool("ghostlink", json!({ "mode": "harden" }));
    let text = refused.to_string();
    assert!(
        text.contains("ghostlink-laws.json") && text.contains("malformed"),
        "a malformed laws file must be named, not skipped: {refused}"
    );
    server.shutdown();
}
