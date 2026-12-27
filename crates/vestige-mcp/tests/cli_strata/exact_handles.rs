use super::*;

#[test]
fn backup_copies_the_strata_log_and_never_vestige_db() {
    let seeded = seed();
    // An upgraded store keeps its v3 file beside the published log.
    let v3 = seeded.path().join("vestige.db");
    let v3_bytes = b"SQLite format 3\0CLI_STRATA_V3_ONLY".to_vec();
    std::fs::write(&v3, &v3_bytes).unwrap();

    let out = TempDir::new().unwrap();
    let dest = out.path().join("bk");
    let run = vestige(seeded.path(), &["backup", path_arg(&dest)]);
    assert!(run.ok, "{}", run.text());
    assert!(
        run.stdout.contains("Sealing and copying the Strata log"),
        "{}",
        run.text()
    );
    assert!(!run.stdout.contains("SQLite snapshot"), "{}", run.text());
    assert!(run.stdout.contains("not the live store"), "{}", run.text());

    let segments = std::fs::read_dir(dest.join("log"))
        .unwrap()
        .flatten()
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "seg"))
        .count();
    assert!(segments > 0, "backup has no log segments");
    assert!(!dest.join("vestige.db").exists());
    for entry in walk(&dest) {
        assert_ne!(
            std::fs::read(&entry).unwrap(),
            v3_bytes,
            "{entry:?} is vestige.db"
        );
    }
    assert_eq!(
        std::fs::read(&v3).unwrap(),
        v3_bytes,
        "vestige.db was modified"
    );

    // The copy is a working, verifiable log with every memory.
    let verify = Command::new(env!("CARGO_BIN_EXE_vestige"))
        .arg("strata-verify")
        .arg(&dest)
        .output()
        .unwrap();
    assert!(
        verify.status.success(),
        "{}",
        String::from_utf8_lossy(&verify.stdout)
    );
    assert_eq!(node_count(&dest), 3);

    // A second backup never mixes into an existing one.
    let again = vestige(seeded.path(), &["backup", path_arg(&dest)]);
    assert!(!again.ok);
    assert!(again.stderr.contains("already exists"), "{}", again.text());

    // Nor into the live log.
    let inside = seeded.path().join("log").join("bk");
    let nested = vestige(seeded.path(), &["backup", path_arg(&inside)]);
    assert!(!nested.ok);
    assert!(
        nested.stderr.contains("inside the live log"),
        "{}",
        nested.text()
    );
    assert!(!inside.exists());
}

#[test]
fn backup_refuses_a_directory_with_no_store() {
    let empty = TempDir::new().unwrap();
    let out = TempDir::new().unwrap();
    let run = vestige(empty.path(), &["backup", path_arg(&out.path().join("bk"))]);
    assert!(!run.ok);
    assert!(run.stderr.contains("nothing to back up"), "{}", run.text());
    assert!(!empty.path().join("log").exists(), "a store was created");
}

#[test]
fn recall_resolves_exact_handles_and_refuses_free_text() {
    let seeded = seed();
    let dir = seeded.path();

    let by_id = vestige(dir, &["recall", "--handle", &seeded.alpha]);
    assert!(by_id.ok, "{}", by_id.text());
    assert!(
        by_id.stdout.contains("CLI_STRATA_ALPHA"),
        "{}",
        by_id.text()
    );
    assert!(by_id.stdout.contains("kind=memory"), "{}", by_id.text());
    assert!(by_id.stdout.contains("derived_from"), "{}", by_id.text());

    let json = vestige(dir, &["recall", "--handle", &seeded.alpha, "--json"]);
    assert!(json.ok, "{}", json.text());
    let value: Value = serde_json::from_str(&json.stdout).unwrap();
    assert_eq!(value["nodes"][0]["id"], seeded.alpha.as_str());
    assert_eq!(value["neighbors"][0]["to"], seeded.beta.as_str());

    let by_tag = vestige(dir, &["recall", "--handle", "cli-tag"]);
    assert!(by_tag.ok, "{}", by_tag.text());
    assert!(by_tag.stdout.contains("kind=tag"), "{}", by_tag.text());
    assert!(
        by_tag.stdout.contains("CLI_STRATA_BETA"),
        "{}",
        by_tag.text()
    );
    assert!(
        !by_tag.stdout.contains("CLI_STRATA_GAMMA"),
        "{}",
        by_tag.text()
    );

    // Seeded ids share a long prefix: a prefix is never guessed between them.
    let prefix = &seeded.alpha[..8];
    let ambiguous = vestige(dir, &["recall", "--handle", prefix]);
    assert!(!ambiguous.ok);
    assert!(
        ambiguous.stderr.contains("ambiguous"),
        "{}",
        ambiguous.text()
    );

    let unknown = vestige(dir, &["recall", "--handle", "no_such_handle"]);
    assert!(!unknown.ok);
    assert!(
        unknown.stderr.contains("handle_required"),
        "{}",
        unknown.text()
    );

    let free = vestige(dir, &["recall", "what failed near cli-tag"]);
    assert!(!free.ok, "{}", free.text());
    assert!(free.stderr.contains("handle_required"), "{}", free.text());
}

#[test]
fn backfill_uses_the_strata_planner_and_requires_an_explicit_trigger() {
    let seeded = seed();
    let run = vestige(
        seeded.path(),
        &[
            "backfill",
            "--failure-id",
            &seeded.alpha,
            "--dry-run",
            "--json",
        ],
    );
    assert!(run.ok, "{}", run.text());
    let value: Value = serde_json::from_str(&run.stdout).unwrap();
    assert_eq!(value["trigger_id"], seeded.alpha);
    assert_eq!(value["dry_run"], true);
    assert_eq!(value["changed"], 0);
    let missing = vestige(seeded.path(), &["backfill"]);
    assert!(!missing.ok);
    assert!(
        missing.stderr.contains("explicit trigger"),
        "{}",
        missing.text()
    );
}

#[test]
fn causal_walk_on_strata_walks_recorded_edges_only_and_writes_nothing() {
    let dir = TempDir::new().unwrap();
    let (effect, cause, decoy) =
        vestige_mcp::tools::causal_walk::seed_recorded_cause(dir.path()).expect("seed");
    let edges_before = edge_count(dir.path());

    let json = vestige(
        dir.path(),
        &["causal-walk", "--logged-write", &effect, "--json"],
    );
    assert!(json.ok, "{}", json.text());
    let value: Value = serde_json::from_str(&json.stdout).unwrap();
    let causes: Vec<&str> = value["causes"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c["id"].as_str())
        .collect();
    assert_eq!(causes, vec![cause.as_str()], "{value}");
    assert!(!causes.contains(&decoy.as_str()));

    // Promote is the CLI default; a Strata walk still persists nothing.
    let human = vestige(dir.path(), &["causal-walk", "--logged-write", &effect]);
    assert!(human.ok, "{}", human.text());
    assert!(human.stdout.contains(&cause), "{}", human.text());
    assert!(
        human.stdout.contains("persists nothing"),
        "{}",
        human.text()
    );
    assert_eq!(edge_count(dir.path()), edges_before);

    // A test name is not a file path and not a shared-name search. The walk
    // runs and reports that it has no recorded node to start from.
    let named = vestige(
        dir.path(),
        &["causal-walk", "--failing-test", "t_login", "--json"],
    );
    assert!(named.ok, "{}", named.text());
    assert!(
        !named.stderr.contains("unavailable_in_4_0"),
        "{}",
        named.text()
    );
    let named_value: Value = serde_json::from_str(&named.stdout).unwrap();
    assert_eq!(
        named_value["needs_report"]["missing"],
        json!(["node_id"]),
        "{named_value}"
    );
}

#[test]
fn causal_walk_node_id_makes_a_named_start_point_walkable_on_strata() {
    let dir = TempDir::new().unwrap();
    let (effect, cause, decoy) =
        vestige_mcp::tools::causal_walk::seed_recorded_cause(dir.path()).expect("seed");
    let edges_before = edge_count(dir.path());

    // --node-id names the recorded memory the stack frame describes
    let walked = vestige(
        dir.path(),
        &[
            "causal-walk",
            "--stack-frame",
            "src/auth.rs:10",
            "--node-id",
            &effect,
            "--json",
        ],
    );
    assert!(walked.ok, "{}", walked.text());
    let value: Value = serde_json::from_str(&walked.stdout).unwrap();
    let causes: Vec<&str> = value["causes"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c["id"].as_str())
        .collect();
    assert!(causes.contains(&cause.as_str()), "{value}");
    assert!(!causes.contains(&decoy.as_str()), "{value}");
    assert_eq!(value["start_points"][0]["kind"], "stack_frame", "{value}");
    assert_eq!(value["start_points"][0]["status"], "walked", "{value}");
    assert_eq!(edge_count(dir.path()), edges_before, "a walk wrote edges");

    // without a recorded file anchor the frame is unresolved. It is not
    // refused as a shared-name search.
    let bare = vestige(
        dir.path(),
        &["causal-walk", "--stack-frame", "src/auth.rs:10", "--json"],
    );
    assert!(bare.ok, "{}", bare.text());
    assert!(
        !bare.stderr.contains("unavailable_in_4_0"),
        "{}",
        bare.text()
    );
    let bare_value: Value = serde_json::from_str(&bare.stdout).unwrap();
    assert_eq!(
        bare_value["needs_report"]["missing"],
        json!(["file"]),
        "{bare_value}"
    );

    // half a version range is refused, not walked as something else
    let half = vestige(
        dir.path(),
        &[
            "causal-walk",
            "--git-repo",
            "x",
            "--worked-in",
            "a",
            "--node-id",
            &effect,
        ],
    );
    assert!(!half.ok, "{}", half.text());
    assert!(half.stderr.contains("together"), "{}", half.text());

    // a complete range is a local rev-list bound, not a shared-name refusal
    let full = vestige(
        dir.path(),
        &[
            "causal-walk",
            "--git-repo",
            "/no/such/range-repo",
            "--worked-in",
            "good",
            "--broke-in",
            "bad",
            "--json",
        ],
    );
    assert!(full.ok, "{}", full.text());
    assert!(
        !full.stderr.contains("unavailable_in_4_0"),
        "{}",
        full.text()
    );
    let full_value: Value = serde_json::from_str(&full.stdout).unwrap();
    assert!(
        full_value["range"]["because"]
            .as_str()
            .unwrap_or("")
            .contains("not an available directory"),
        "{full_value}"
    );
}
