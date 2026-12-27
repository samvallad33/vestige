use super::*;

/// Build the shape of a commit window: `total` commit records all tagged
/// `chal-commit`, of which every `component_every`-th also carries the
/// component tag and touches `redis/connection.py`. Returns the ids of the
/// component's commits, oldest record first.
pub(super) fn commit_window(dir: &Path, total: usize, component_every: usize) -> Vec<String> {
    let storage = open(dir);
    let mut component = Vec::new();
    for i in 0..total {
        if i % component_every == 0 {
            component.push(put(
                &storage,
                &format!("Commit c0ffee{i:02}: change {i}. Touched: redis/connection.py"),
                &["chal-commit", "redis", "connection.py", "connection"],
            ));
        } else {
            put(
                &storage,
                &format!("Commit c0ffee{i:02}: change {i}. Touched: docs/page{i}.rst"),
                &["chal-commit", "docs"],
            );
        }
    }
    component
}

/// Reach on a full window. A failure report tagged with a component that 20
/// of 78 commit records carry used to reach none of them: the flat cap of 14
/// carriers skipped the tag. 21 of 79 is not a hub and 20 edges fit one
/// write, so the ingest itself joins the report to every one of them, the
/// walk lists all 20 at depth 1, and each candidate prints the identity it
/// was joined on. The two line shapes other tools parse are unchanged.
#[test]
fn a_component_tag_past_the_old_cap_reaches_its_commits_and_the_walk_explains_each() {
    let dir = TempDir::new().expect("temp dir");
    let component = commit_window(dir.path(), 78, 4);
    assert_eq!(component.len(), 20);

    let ingest = vestige(
        dir.path(),
        &[
            "ingest",
            "Challenge failure: connecting takes very long since the upgrade, retry and backoff were added",
            "--tags",
            "challenge,failure,connection,retry,backoff",
        ],
    );
    assert!(ingest.ok, "{}", ingest.text());
    assert!(
        ingest
            .stdout
            .contains("Auto-connected: 20 edge(s) created on exact identities: tag:connection\n"),
        "{}",
        ingest.text()
    );
    assert!(
        !ingest.stdout.contains("Auto-connect skipped"),
        "nothing the report carries is a hub: {}",
        ingest.text()
    );
    // The twenty edges are one write, and its receipt is named.
    assert!(
        ingest
            .stdout
            .lines()
            .any(|line| line.starts_with("Auto-connect receipt: eff-")
                && line.ends_with(" (one write for the 20 edge(s))")),
        "{}",
        ingest.text()
    );
    let failure = ingest
        .stdout
        .lines()
        .find_map(|line| line.strip_prefix("Node ID: "))
        .expect("node id")
        .trim()
        .to_string();
    assert_eq!(edge_count(dir.path()), 20, "{}", ingest.text());

    let walk = vestige(dir.path(), &["causal-walk", "--logged-write", &failure]);
    assert!(walk.ok, "{}", walk.text());
    let lines: Vec<&str> = walk.stdout.lines().collect();
    // `#<n> mem-<hex> depth <d>`, then two spaces and the content preview,
    // then the identities the candidate was joined on.
    for (rank, id) in component.iter().enumerate() {
        let at = lines
            .iter()
            .position(|line| *line == format!("#{} {id} depth 1", rank + 1))
            .unwrap_or_else(|| panic!("no line for rank {} ({id}):\n{}", rank + 1, walk.text()));
        assert!(
            lines[at + 1].starts_with("  Commit c0ffee"),
            "{}",
            lines[at + 1]
        );
        assert_eq!(lines[at + 2], "  joined on: tag:connection (21 of 79)");
        assert_eq!(lines[at + 3], format!("  -> {id} -[touched]-> {failure}"));
    }
    assert_eq!(
        lines.iter().filter(|line| line.starts_with('#')).count(),
        20,
        "{}",
        walk.text()
    );
    assert!(
        walk.stdout.contains(
            "Order: depth, then distinct exact identities shared with the start (more first), then rarer identities first (fewer carriers in the scope), then id; hub tags are not counted (scope: 79 memories)\n"
        ),
        "{}",
        walk.text()
    );

    // The full scan agrees with the ingest: with a budget that holds the
    // component's pairs, it has nothing left to add for the report, and it
    // names the hub with both counts.
    let scan = vestige(
        dir.path(),
        &["connect", "--dry-run", "--max-edges", "1000000"],
    );
    assert!(scan.ok, "{}", scan.text());
    assert!(
        scan.stdout
            .contains("chal-commit (78 of 79: more than half the scope carries it)"),
        "{}",
        scan.text()
    );
    assert!(
        !scan.stdout.contains(&failure),
        "the ingest left no pair of the report unlinked: {}",
        scan.text()
    );

    // The default budget says why the component tag is not joined by the
    // scan: its pairs, counted, against the budget.
    let default_scan = vestige(dir.path(), &["connect", "--dry-run"]);
    assert!(default_scan.ok, "{}", default_scan.text());
    assert!(
        default_scan.stdout.contains(
            "connection (21 of 79: its 210 pairs exceed the 100-edge budget of this pass)"
        ),
        "{}",
        default_scan.text()
    );
}

/// A walk is a narrowing: it follows one `touched` edge, not a chain of
/// them. The failure shares `connection` with ten commits. Four of those
/// also share `asyncio` with eight older commits the failure shares nothing
/// with, and `vestige connect` joins them. The walk ranks the ten, keeps the
/// eight out of the causes, and says so: how many edges it did not follow,
/// to how many memories, and the exact identity those edges rest on with its
/// carriers. The eight are then listed after the causes as held and
/// unfollowed, numbered on, so a tool that tests hypotheses can take them.
/// The hub tag every commit carries is not named as a reason.
#[test]
fn a_walk_follows_one_touched_edge_and_counts_the_ones_it_did_not() {
    let dir = TempDir::new().expect("temp dir");
    let storage = open(dir.path());
    let mut unrelated = Vec::new();
    for i in 0..8 {
        unrelated.push(put(
            &storage,
            &format!("Commit a51c{i:03}: async change {i}. Touched: redis/asyncio/client.py"),
            &["chal-commit", "asyncio"],
        ));
    }
    let mut component = Vec::new();
    for i in 0..10 {
        let tags: &[&str] = if i < 4 {
            &["chal-commit", "connection", "asyncio"]
        } else {
            &["chal-commit", "connection"]
        };
        component.push(put(
            &storage,
            &format!("Commit c0ffee{i:02}: connection change {i}. Touched: redis/connection.py"),
            tags,
        ));
    }
    drop(storage);

    let ingest = vestige(
        dir.path(),
        &[
            "ingest",
            "Challenge failure: connecting takes very long since the upgrade",
            "--tags",
            "challenge,failure,connection",
        ],
    );
    assert!(ingest.ok, "{}", ingest.text());
    assert!(
        ingest
            .stdout
            .contains("Auto-connected: 10 edge(s) created on exact identities: tag:connection\n"),
        "{}",
        ingest.text()
    );
    let failure = ingest
        .stdout
        .lines()
        .find_map(|line| line.strip_prefix("Node ID: "))
        .expect("node id")
        .trim()
        .to_string();

    // The full scan joins the commits among themselves: the 12 that carry
    // `asyncio`, and the 10 that touch redis/connection.py.
    let scan = vestige(dir.path(), &["connect", "--max-edges", "1000000"]);
    assert!(scan.ok, "{}", scan.text());
    assert!(
        scan.stdout.contains(
            "Tags skipped: chal-commit (18 of 19: more than half the scope carries it)\n"
        ),
        "{}",
        scan.text()
    );
    assert!(
        scan.stdout.contains("Candidate pairs: 105\n"),
        "{}",
        scan.text()
    );
    assert_eq!(edge_count(dir.path()), 115, "{}", scan.text());

    let walk = vestige(dir.path(), &["causal-walk", "--logged-write", &failure]);
    assert!(walk.ok, "{}", walk.text());
    // The causes come first and are the only ranked lines before the
    // summary; the held memories are listed after it, numbered on.
    let (causes_text, held_text) = walk
        .stdout
        .split_once("  not followed: ")
        .expect("the not-followed summary");
    let ranked: Vec<&str> = causes_text
        .lines()
        .filter(|line| line.starts_with('#'))
        .collect();
    let expected: Vec<String> = component
        .iter()
        .enumerate()
        .map(|(rank, id)| format!("#{} {id} depth 1", rank + 1))
        .collect();
    assert_eq!(ranked, expected, "{}", walk.text());
    for id in &unrelated {
        assert!(
            !causes_text.contains(id),
            "{id} is a cause: {}",
            walk.text()
        );
    }
    assert!(
        walk.stdout.contains(
            "  not followed: 32 touched edge(s) lead on from the memories above to 8 other memories. A path follows at most one touched edge: two memories naming the same thing is a lead, and it does not chain.\n    the two ends of those edges share: tag:asyncio (12 of 19) on 32 edge(s)\n"
        ),
        "{}",
        walk.text()
    );
    assert!(
        held_text.contains(
            "    held, not followed: the 8 memories behind those edges, one touched edge beyond a memory above; nothing is said about them until a test says it\n"
        ),
        "{}",
        walk.text()
    );
    let held: Vec<&str> = held_text
        .lines()
        .filter(|line| line.starts_with('#'))
        .collect();
    let expected_held: Vec<String> = unrelated
        .iter()
        .enumerate()
        .map(|(i, id)| format!("#{} {id} depth 2", component.len() + i + 1))
        .collect();
    assert_eq!(held, expected_held, "{}", walk.text());
    assert!(held_text.contains("  held behind "), "{}", walk.text());
    assert!(
        held_text.contains(": tag:asyncio (12 of 19)\n"),
        "{}",
        walk.text()
    );
    assert!(!walk.stdout.contains("truncated:"), "{}", walk.text());

    let json = vestige(
        dir.path(),
        &["causal-walk", "--logged-write", &failure, "--json"],
    );
    assert!(json.ok, "{}", json.text());
    let value: Value = serde_json::from_str(&json.stdout).unwrap();
    assert_eq!(value["causes"].as_array().unwrap().len(), 10, "{value}");
    assert_eq!(value["not_followed"]["touched_edges"], 32, "{value}");
    assert_eq!(value["not_followed"]["memories"], 8, "{value}");
    assert_eq!(value["not_followed"]["no_counted_identity"], 0, "{value}");
    let held = value["not_followed"]["held"].as_array().unwrap();
    assert_eq!(held.len(), 8, "{value}");
    for (lead, id) in held.iter().zip(&unrelated) {
        assert_eq!(lead["memory"], id.as_str(), "{value}");
        assert_eq!(lead["depth"], 2, "{value}");
        assert_eq!(lead["shared"][0]["identity"], "tag:asyncio", "{value}");
        assert!(
            component.contains(&lead["from"].as_str().unwrap().to_string()),
            "{value}"
        );
    }
    assert_eq!(value["truncated"], false, "{value}");
}

/// Ingest-time path joins. The failure names a file by its full path; no
/// memory carries that path as a tag (commits are tagged with folder
/// segments and file names). The ingest itself writes the joins, names the
/// path on each, and a full scan then finds nothing left for the failure.
#[test]
fn ingest_joins_a_full_path_named_only_in_the_texts() {
    let dir = TempDir::new().expect("temp dir");
    let storage = open(dir.path());
    let mut touching = Vec::new();
    for i in 0..15 {
        let own_tag = format!("only-{i}");
        touching.push(put(
            &storage,
            &format!("Commit ab12cd{i:02}: mono fix {i}. Touched: modules/mono/csharp_script.cpp"),
            &[own_tag.as_str()],
        ));
    }
    let elsewhere = put(
        &storage,
        "Commit ab12cdff: other module. Touched: modules/gdscript/csharp_script.cpp",
        &["only-x"],
    );
    drop(storage);

    let ingest = vestige(
        dir.path(),
        &[
            "ingest",
            "Challenge failure: crash on reload at modules/mono/csharp_script.cpp:2345",
            "--tags",
            "challenge,failure",
        ],
    );
    assert!(ingest.ok, "{}", ingest.text());
    assert!(
        ingest.stdout.contains(
            "Auto-connected: 15 edge(s) created on exact identities: path:modules/mono/csharp_script.cpp\n"
        ),
        "{}",
        ingest.text()
    );
    let failure = ingest
        .stdout
        .lines()
        .find_map(|line| line.strip_prefix("Node ID: "))
        .expect("node id")
        .trim()
        .to_string();
    // The response names the strongest 5 pairs and counts the rest (4.2.1);
    // the store holds all 15 joins.
    let shown: Vec<&str> = ingest
        .stdout
        .lines()
        .filter(|line| line.contains(" -[touched]-> "))
        .collect();
    assert_eq!(shown.len(), 5, "{}", ingest.text());
    for line in &shown {
        assert!(
            touching.iter().any(|commit| *line
                == format!(
                    "  {commit} -[touched]-> {failure}  joined on: path:modules/mono/csharp_script.cpp"
                )),
            "{}",
            ingest.text()
        );
    }
    assert!(
        ingest
            .stdout
            .contains("  ... and 10 more pair(s); the receipt lists every edge\n"),
        "{}",
        ingest.text()
    );
    assert!(!ingest.stdout.contains(&elsewhere), "{}", ingest.text());
    assert_eq!(edge_count(dir.path()), 15);
    let storage = open(dir.path());
    let mut joined: Vec<String> = storage
        .get_connections_for_memory(&failure)
        .expect("edges")
        .into_iter()
        .map(|edge| {
            if edge.source_id == failure {
                edge.target_id
            } else {
                edge.source_id
            }
        })
        .collect();
    drop(storage);
    joined.sort();
    let mut want = touching.clone();
    want.sort();
    assert_eq!(joined, want, "every touching commit is joined");

    let scan = vestige(
        dir.path(),
        &["connect", "--dry-run", "--max-edges", "1000000"],
    );
    assert!(scan.ok, "{}", scan.text());
    assert!(
        !scan.stdout.contains(&failure),
        "no pair of the failure is left for the scan: {}",
        scan.text()
    );
}
