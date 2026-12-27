use super::*;

/// Ingest auto-connects on an exact identity: the first memory lands alone,
/// and the second — carrying the same exact `euler` tag — is joined by one
/// `touched` edge written by the ingest itself, earlier -> later, and the
/// ingest names the identity that joined the pair. A backward causal-walk
/// from the second then reaches the first with no `vestige connect` in
/// between (as a hypothesis: the edge records a shared tag, not a cause).
#[test]
fn ingest_auto_connects_an_exact_tag_then_causal_walk_reaches_the_earlier_memory() {
    let dir = TempDir::new().expect("temp dir");

    let ingest = |content: &str, source: &str, tags: &str| {
        let run = vestige(
            dir.path(),
            &["ingest", content, "--source", source, "--tags", tags],
        );
        assert!(run.ok, "{}", run.text());
        run.stdout
            .lines()
            .find_map(|line| line.strip_prefix("Node ID: "))
            .expect("ingest prints the node id")
            .trim()
            .to_string()
    };
    let cause = ingest(
        "PR 4337 removed npoints floor from euler() in path.py",
        "git-log",
        "euler,path.py",
    );
    // Nothing shares an identity with the first memory yet.
    assert_eq!(edge_count(dir.path()), 0, "the first ingest has no peer");

    let effect_run = vestige(
        dir.path(),
        &[
            "ingest",
            "Issue 4557: strange paths in euler bends, geometry deformed",
            "--source",
            "github-issue",
            "--tags",
            "bug,euler",
        ],
    );
    assert!(effect_run.ok, "{}", effect_run.text());
    assert!(
        effect_run
            .stdout
            .contains("Auto-connected: 1 edge(s) created on exact identities: tag:euler\n"),
        "{}",
        effect_run.text()
    );
    let effect = effect_run
        .stdout
        .lines()
        .find_map(|line| line.strip_prefix("Node ID: "))
        .expect("ingest prints the node id")
        .trim()
        .to_string();
    assert_eq!(edge_count(dir.path()), 1, "{}", effect_run.text());
    // The edge is explained: the pair, and the exact identity behind it.
    // `euler` and `paths` also appear as words in both texts; no word is
    // listed, because no word joined them.
    assert!(
        effect_run.stdout.contains(&format!(
            "  {cause} -[touched]-> {effect}  joined on: tag:euler\n"
        )),
        "{}",
        effect_run.text()
    );

    // The walk follows the auto-written touched edge back to the PR without
    // `vestige connect` ever running.
    let walk = vestige(dir.path(), &["causal-walk", "--logged-write", &effect]);
    assert!(walk.ok, "{}", walk.text());
    assert!(walk.stdout.contains(&cause), "{}", walk.text());
    assert!(walk.stdout.contains("touched"), "{}", walk.text());
    assert!(walk.stdout.contains("PR 4337"), "{}", walk.text());
    assert!(
        walk.stdout.contains("hypotheses, not proven causes"),
        "{}",
        walk.text()
    );

    // The connect command stays the full-scan catch-up, and it sees nothing
    // left to do: the pair is already joined by the auto-written edge.
    let again = vestige(dir.path(), &["connect"]);
    assert!(again.ok, "{}", again.text());
    assert!(again.stdout.contains("No new edges"), "{}", again.text());
    assert_eq!(edge_count(dir.path()), 1);
}

/// The CLI write goes through the same canonical gate as `smart_ingest`.
/// Whitespace that folds to the same text reinforces; a different case is a
/// new memory. A second identical reinforce reuses the echo.
#[test]
fn ingest_reinforces_a_canonical_duplicate_and_keeps_case() {
    let dir = TempDir::new().expect("temp dir");
    let first = vestige(
        dir.path(),
        &["ingest", "the cache ttl is 60 seconds", "--tags", "cache"],
    );
    assert!(first.ok, "{}", first.text());
    assert!(
        first.stdout.contains("Decision: create"),
        "{}",
        first.text()
    );
    let original = first
        .stdout
        .lines()
        .find_map(|line| line.strip_prefix("Node ID: "))
        .expect("node id")
        .trim()
        .to_string();

    let second = vestige(dir.path(), &["ingest", "  the   cache ttl is 60 seconds  "]);
    assert!(second.ok, "{}", second.text());
    assert!(
        second.stdout.contains("Decision: reinforce"),
        "{}",
        second.text()
    );
    let echo = second
        .stdout
        .lines()
        .find_map(|line| line.strip_prefix("Node ID: "))
        .expect("echo id")
        .trim()
        .to_string();
    assert_ne!(echo, original);
    assert_eq!(node_count(dir.path()), 2, "original plus one echo");

    let third = vestige(dir.path(), &["ingest", "  the   cache ttl is 60 seconds  "]);
    assert!(third.ok, "{}", third.text());
    let reused = third
        .stdout
        .lines()
        .find_map(|line| line.strip_prefix("Node ID: "))
        .expect("reused echo")
        .trim();
    assert_eq!(reused, echo);
    assert_eq!(node_count(dir.path()), 2, "the same echo is reused");

    let other_case = vestige(dir.path(), &["ingest", "THE CACHE TTL IS 60 SECONDS"]);
    assert!(other_case.ok, "{}", other_case.text());
    assert!(
        other_case.stdout.contains("Decision: create"),
        "{}",
        other_case.text()
    );
    assert_eq!(node_count(dir.path()), 3);
}

/// Auto-connect speaks only when it writes: a memory with no peer ingests
/// with the plain output, a later memory sharing a tag says so, and a third
/// joining two earlier memories adds exactly two edges — the edge between
/// the first two is never duplicated.
#[test]
fn ingest_auto_connect_is_quiet_without_peers_and_idempotent() {
    let dir = TempDir::new().expect("temp dir");

    let ingest = |content: &str, tags: &str| {
        let run = vestige(dir.path(), &["ingest", content, "--tags", tags]);
        assert!(run.ok, "{}", run.text());
        let id = run
            .stdout
            .lines()
            .find_map(|line| line.strip_prefix("Node ID: "))
            .expect("ingest prints the node id")
            .trim()
            .to_string();
        (run, id)
    };

    // `timeout` is a tag of the first memory and only a word in the second:
    // the pair joins on the exact `redis` tag alone.
    let (first_run, _first) = ingest("Changed redis timeout to 5s in config", "redis,timeout");
    assert!(
        !first_run.stdout.contains("Auto-connected"),
        "the first memory has no peer: {}",
        first_run.text()
    );
    assert_eq!(edge_count(dir.path()), 0);

    let (second_run, _second) = ingest("Redis dropping connections, timeout errors", "bug,redis");
    assert!(
        second_run
            .stdout
            .contains("Auto-connected: 1 edge(s) created on exact identities: tag:redis\n"),
        "{}",
        second_run.text()
    );
    assert_eq!(edge_count(dir.path()), 1);

    // The third memory shares `redis` with both earlier ones. The first two
    // are already joined, so this ingest writes its own two edges only.
    let (third_run, _third) = ingest("redis OOM killed the worker", "redis");
    assert!(
        third_run.stdout.contains("Auto-connected: 2 edge(s)"),
        "{}",
        third_run.text()
    );
    assert_eq!(edge_count(dir.path()), 3);
}

/// --min-shared gates pairs on how many distinct exact identities they share:
/// a pair sharing an exact tag and an exact path qualifies at 2 and not at 3,
/// and a memory sharing neither is never joined.
#[test]
fn connect_min_shared_gates_the_pairs() {
    let dir = TempDir::new().expect("temp dir");
    let storage = open(dir.path());
    let near = put(
        &storage,
        "refactor touched connection_pool in src/db.py",
        &["euler"],
    );
    let far = put(
        &storage,
        "bends deform under load, traceback ends at src/db.py:88",
        &["euler"],
    );
    let lone = put(&storage, "release notes for the dashboard", &[]);
    drop(storage);

    let strict = vestige(dir.path(), &["connect", "--min-shared", "3", "--dry-run"]);
    assert!(strict.ok, "{}", strict.text());
    // near/far share exactly two identities (the tag and the path).
    assert!(
        strict.stdout.contains("Candidate pairs: 0"),
        "{}",
        strict.text()
    );
    assert_eq!(edge_count(dir.path()), 0, "a dry run writes nothing");

    let loose = vestige(dir.path(), &["connect", "--min-shared", "2"]);
    assert!(loose.ok, "{}", loose.text());
    assert_eq!(edge_count(dir.path()), 1, "only the near/far pair connects");
    assert!(
        loose.stdout.contains(&format!(
            "{near} -[touched]-> {far}  joined on: tag:euler, path:src/db.py"
        )),
        "{}",
        loose.text()
    );

    let walk = vestige(
        dir.path(),
        &["causal-walk", "--logged-write", &far, "--json"],
    );
    assert!(walk.ok, "{}", walk.text());
    let value: Value = serde_json::from_str(&walk.stdout).unwrap();
    let causes: Vec<&str> = value["causes"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c["id"].as_str())
        .collect();
    assert_eq!(causes, vec![near.as_str()], "{value}");
    assert!(!causes.contains(&lone.as_str()), "{value}");
}

/// Shared words are not an identity: two memories with most of their words
/// in common, and a word that is the other memory's tag, are joined neither
/// by the ingest-time pass nor by the full scan.
#[test]
fn shared_words_never_connect() {
    let dir = TempDir::new().expect("temp dir");

    let first = vestige(
        dir.path(),
        &[
            "ingest",
            "euler refactor touched connection_pool, redis timeout raised",
            "--tags",
            "refactor",
        ],
    );
    assert!(first.ok, "{}", first.text());
    let second = vestige(
        dir.path(),
        &[
            "ingest",
            "Euler bends deform after the refactor, connection_pool exhausted, redis timeout",
            "--tags",
            "bug",
        ],
    );
    assert!(second.ok, "{}", second.text());
    assert!(
        !second.stdout.contains("Auto-connected"),
        "{}",
        second.text()
    );
    assert_eq!(edge_count(dir.path()), 0, "{}", second.text());

    let scan = vestige(dir.path(), &["connect"]);
    assert!(scan.ok, "{}", scan.text());
    assert!(
        scan.stdout.contains("Candidate pairs: 0"),
        "{}",
        scan.text()
    );
    assert!(scan.stdout.contains("No new edges"), "{}", scan.text());
    assert_eq!(edge_count(dir.path()), 0);
}

/// An exact file path joins two memories that share no tag: the full scan
/// finds a path that appears only in the two texts and names it. A memory
/// touching a different file with the same basename is not joined, and
/// neither is the unrelated commit.
#[test]
fn connect_joins_an_exact_file_path_and_names_it() {
    let dir = TempDir::new().expect("temp dir");
    let storage = open(dir.path());
    let commit = put(
        &storage,
        "Commit 6c231e84: validate dot components. Touched: worktree/checkout.go",
        &[],
    );
    let same_basename = put(
        &storage,
        "Commit 3795ab71: add protect config. Touched: config/checkout.go",
        &[],
    );
    let unrelated = put(
        &storage,
        "Commit 1f38e171: bound inflate size. Touched: plumbing/format/packfile/parser.go",
        &[],
    );
    let failure = put(
        &storage,
        "checkout rejects prn.sh: panic at worktree/checkout.go:412",
        &["failure"],
    );
    drop(storage);

    let run = vestige(dir.path(), &["connect"]);
    assert!(run.ok, "{}", run.text());
    assert!(run.stdout.contains("Candidate pairs: 1"), "{}", run.text());
    assert!(
        run.stdout.contains(&format!(
            "{commit} -[touched]-> {failure}  joined on: path:worktree/checkout.go"
        )),
        "{}",
        run.text()
    );
    assert_eq!(edge_count(dir.path()), 1);

    let walk = vestige(
        dir.path(),
        &["causal-walk", "--logged-write", &failure, "--json"],
    );
    assert!(walk.ok, "{}", walk.text());
    let value: Value = serde_json::from_str(&walk.stdout).unwrap();
    let causes: Vec<&str> = value["causes"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c["id"].as_str())
        .collect();
    assert_eq!(causes, vec![commit.as_str()], "{value}");
    assert!(!causes.contains(&same_basename.as_str()), "{value}");
    assert!(!causes.contains(&unrelated.as_str()), "{value}");
}

/// The hub rule: a tag carried by more than half the scope (a campaign tag,
/// here on every memory, one past the small group) joins nothing, in the
/// full scan and at ingest, whatever the edge budget, and is named with its
/// carriers out of the scope's memories. A selective tag on two of the same
/// memories still joins them.
#[test]
fn a_hub_tag_joins_nothing_and_is_named_with_its_carriers() {
    let limit = vestige_mcp::auto_connect::SMALL_TAG_GROUP;
    let dir = TempDir::new().expect("temp dir");
    let storage = open(dir.path());
    let mut ids = Vec::new();
    for i in 0..=limit {
        let tags: &[&str] = if i < 2 {
            &["campaign", "art-index"]
        } else {
            &["campaign"]
        };
        ids.push(put(&storage, &format!("batch memory {i}"), tags));
    }
    drop(storage);

    let run = vestige(dir.path(), &["connect", "--max-edges", "1000"]);
    assert!(run.ok, "{}", run.text());
    assert!(
        run.stdout.contains(&format!(
            "Tags skipped: campaign ({n} of {n}: more than half the scope carries it)\n",
            n = limit + 1
        )),
        "{}",
        run.text()
    );
    assert!(run.stdout.contains("Candidate pairs: 1"), "{}", run.text());
    assert!(
        run.stdout.contains(&format!(
            "{} -[touched]-> {}  joined on: tag:art-index",
            ids[0], ids[1]
        )),
        "{}",
        run.text()
    );
    assert_eq!(edge_count(dir.path()), 1, "{}", run.text());

    // One more carrier, through the ingest path: the tag is named as
    // skipped and nothing is written.
    let ingest = vestige(
        dir.path(),
        &["ingest", "one more batch memory", "--tags", "campaign"],
    );
    assert!(ingest.ok, "{}", ingest.text());
    assert!(
        !ingest.stdout.contains("Auto-connected"),
        "{}",
        ingest.text()
    );
    assert!(
        ingest.stdout.contains(&format!(
            "Auto-connect skipped tag campaign: carried by {n} of {n} (more than half the scope carries it)\n",
            n = limit + 2
        )),
        "{}",
        ingest.text()
    );
    assert_eq!(edge_count(dir.path()), 1, "{}", ingest.text());
}
