use super::*;

#[test]
fn portable_and_sync_refuse_and_write_nothing() {
    let seeded = seed();
    let out = TempDir::new().unwrap();

    let archive = out.path().join("sub").join("p.json");
    let export = vestige(seeded.path(), &["portable-export", path_arg(&archive)]);
    assert!(!export.ok);
    assert!(
        export.stderr.contains("unavailable_in_4_0"),
        "{}",
        export.text()
    );
    assert!(
        export.stderr.contains("vestige export"),
        "{}",
        export.text()
    );
    assert!(
        !out.path().join("sub").exists(),
        "portable-export created files"
    );

    let sync_file = out.path().join("sync.json");
    let sync = vestige(seeded.path(), &["sync", path_arg(&sync_file)]);
    assert!(!sync.ok);
    assert!(
        sync.stderr.contains("unavailable_in_4_0"),
        "{}",
        sync.text()
    );
    assert!(sync.stderr.contains("vestige mesh sync"), "{}", sync.text());
    assert!(!sync_file.exists(), "sync created the archive");

    let portable = out.path().join("portable.json");
    std::fs::write(&portable, portable_archive()).unwrap();
    let import = vestige(seeded.path(), &["portable-import", path_arg(&portable)]);
    assert!(!import.ok);
    assert!(
        import.stderr.contains("unavailable_in_4_0"),
        "{}",
        import.text()
    );
    assert_eq!(node_count(seeded.path()), 3);
}

pub(super) fn portable_archive() -> String {
    serde_json::json!({
        "archiveFormat": vestige_core::PORTABLE_ARCHIVE_FORMAT,
        "vestigeVersion": "3.1.1",
        "schemaVersion": 20,
        "exportedAt": "2026-09-01T00:00:00Z",
        "mode": "exact",
        "tables": [],
    })
    .to_string()
}

#[test]
fn restore_reingests_exports_and_refuses_everything_else() {
    let seeded = seed();
    let out = TempDir::new().unwrap();

    // A Strata backup is restored by copying log/, not by this command.
    let backup = out.path().join("bk");
    assert!(vestige(seeded.path(), &["backup", path_arg(&backup)]).ok);
    let from_dir = vestige(seeded.path(), &["restore", path_arg(&backup)]);
    assert!(!from_dir.ok);
    assert!(
        from_dir.stderr.contains("unavailable_in_4_0"),
        "{}",
        from_dir.text()
    );
    assert!(from_dir.stderr.contains("log/"), "{}", from_dir.text());

    let portable = out.path().join("portable.json");
    std::fs::write(&portable, portable_archive()).unwrap();
    let from_portable = vestige(seeded.path(), &["restore", path_arg(&portable)]);
    assert!(!from_portable.ok);
    assert!(
        from_portable.stderr.contains("unavailable_in_4_0"),
        "{}",
        from_portable.text()
    );

    let sqlite = out.path().join("old.db");
    std::fs::write(&sqlite, b"SQLite format 3\0rest").unwrap();
    let from_sqlite = vestige(seeded.path(), &["restore", path_arg(&sqlite)]);
    assert!(!from_sqlite.ok);
    assert!(
        from_sqlite.stderr.contains("upgrade"),
        "{}",
        from_sqlite.text()
    );
    assert_eq!(node_count(seeded.path()), 3);

    // `vestige export` json re-ingests into another store as new records.
    let exported = out.path().join("export.json");
    assert!(vestige(seeded.path(), &["export", path_arg(&exported)]).ok);
    let target = TempDir::new().unwrap();
    let restored = vestige(target.path(), &["restore", path_arg(&exported)]);
    assert!(restored.ok, "{}", restored.text());
    assert!(
        restored.stdout.contains("new record"),
        "{}",
        restored.text()
    );
    assert!(
        !restored.stdout.contains("embeddings"),
        "{}",
        restored.text()
    );
    assert_eq!(node_count(target.path()), 3);
}

#[test]
fn ingest_backdating_ingest_git_and_gc_refuse_before_writing() {
    let seeded = seed();
    let dir = seeded.path();

    let backdated = vestige(dir, &["ingest", "CLI_STRATA_OLD", "--ago-days", "3"]);
    assert!(!backdated.ok);
    assert!(
        backdated.stderr.contains("unavailable_in_4_0"),
        "{}",
        backdated.text()
    );
    let stamped = vestige(
        dir,
        &[
            "ingest",
            "CLI_STRATA_OLD",
            "--created-at",
            "2026-01-01T00:00:00Z",
        ],
    );
    assert!(!stamped.ok);
    assert_eq!(node_count(dir), 3, "a refused ingest left a memory behind");

    let plain = vestige(dir, &["ingest", "CLI_STRATA_NOW"]);
    assert!(plain.ok, "{}", plain.text());
    assert_eq!(node_count(dir), 4);

    let git = vestige(dir, &["ingest-git", path_arg(dir)]);
    assert!(!git.ok);
    assert!(git.stderr.contains("unavailable_in_4_0"), "{}", git.text());

    let gc = vestige(dir, &["gc", "--yes", "--min-retention", "1.1"]);
    assert!(!gc.ok);
    assert!(gc.stderr.contains("withheld"), "{}", gc.text());
    let dry = vestige(dir, &["gc", "--dry-run", "--min-retention", "1.1"]);
    assert!(dry.ok, "{}", dry.text());
    assert!(
        dry.stdout.contains("Below threshold: 4 / 4"),
        "{}",
        dry.text()
    );
    assert!(!dry.stdout.contains("would be deleted"), "{}", dry.text());
    assert_eq!(node_count(dir), 4);
}

#[test]
fn compose_runs_both_ghostlink_lenses_with_proofs() {
    let seeded = seed();
    let sorted = |a: &str, b: &str| {
        let mut pair = [a.to_string(), b.to_string()];
        pair.sort();
        (pair[0].clone(), pair[1].clone())
    };
    // `--json` keeps the 4.0.0 contract: an array of pairs with a_id / b_id
    // and the legacy keys, each also carrying its lens, lane and proof.
    let pairs_of = |answer: &Value| -> Vec<(String, String)> {
        answer
            .as_array()
            .unwrap_or_else(|| panic!("--json must print an array: {answer}"))
            .iter()
            .map(|c| {
                for key in [
                    "score", "novelty", "bridge", "trust", "a", "b", "question", "reason",
                ] {
                    assert!(c.get(key).is_some(), "legacy key {key} missing: {c}");
                }
                assert_eq!(c["shared_tags"], serde_json::json!([]), "{c}");
                sorted(c["a_id"].as_str().unwrap(), c["b_id"].as_str().unwrap())
            })
            .collect()
    };

    // Bridge (default): alpha -derived_from-> beta is one typed hop and was
    // never woven, so it is the one pair, carried with its path.
    let bridge = vestige(seeded.path(), &["compose", "--limit", "10", "--json"]);
    assert!(bridge.ok, "{}", bridge.text());
    let bridge: Value = serde_json::from_str(&bridge.stdout).unwrap();
    assert_eq!(
        pairs_of(&bridge),
        vec![sorted(&seeded.alpha, &seeded.beta)],
        "{bridge}"
    );
    let only = &bridge[0];
    assert_eq!(only["lens"], "bridge", "{only}");
    assert_eq!(only["proof"]["hops"], 1, "{only}");
    assert!(
        only["reason"]
            .as_str()
            .unwrap()
            .contains("1 typed-edge hop"),
        "{only}"
    );

    // Divergent: the linked pair is never eligible; gamma, joined to nothing,
    // is paired once on the page as a forced juxtaposition with no score.
    let divergent = vestige(
        seeded.path(),
        &["compose", "--lens", "divergent", "--limit", "10", "--json"],
    );
    assert!(divergent.ok, "{}", divergent.text());
    let divergent: Value = serde_json::from_str(&divergent.stdout).unwrap();
    let pairs = pairs_of(&divergent);
    assert!(
        !pairs.contains(&sorted(&seeded.alpha, &seeded.beta)),
        "linked pair listed: {divergent}"
    );
    assert_eq!(pairs.len(), 1, "each memory once per page: {divergent}");
    assert!(
        pairs[0].0 == seeded.gamma || pairs[0].1 == seeded.gamma,
        "{divergent}"
    );
    assert!(divergent[0]["score"].is_null(), "{divergent}");
    assert_eq!(divergent[0]["lane"], "juxtaposition", "{divergent}");

    // Human output names the lens and the reason; an unknown lens fails.
    let human = vestige(seeded.path(), &["compose"]);
    assert!(human.ok, "{}", human.text());
    assert!(human.stdout.contains("bridge lens"), "{}", human.text());
    assert!(human.stdout.contains("typed-edge hop"), "{}", human.text());
    // Every pair prints its proof path.
    let path_line = human
        .stdout
        .lines()
        .find(|line| line.trim_start().starts_with("path: "))
        .unwrap_or_else(|| panic!("no proof path printed: {}", human.text()));
    assert!(
        path_line.contains("derived_from")
            && path_line.contains(&seeded.alpha)
            && path_line.contains(&seeded.beta),
        "{path_line}"
    );
    let bad = vestige(seeded.path(), &["compose", "--lens", "nearest"]);
    assert!(!bad.ok, "{}", bad.text());
    assert!(bad.text().contains("unknown lens"), "{}", bad.text());
}

#[test]
fn health_consolidate_and_upgrade_describe_the_strata_log() {
    let seeded = seed();
    let dir = seeded.path();

    let health = vestige(dir, &["health"]);
    assert!(health.ok, "{}", health.text());
    assert!(
        health.stdout.contains("exact handles only"),
        "{}",
        health.text()
    );
    assert!(
        !health.stdout.contains("Embedding Coverage"),
        "{}",
        health.text()
    );
    assert!(
        !health.stdout.contains("keyword search only"),
        "{}",
        health.text()
    );
    assert!(!health.stdout.contains("consolidat"), "{}", health.text());

    let consolidate = vestige(dir, &["consolidate"]);
    assert!(consolidate.ok, "{}", consolidate.text());
    assert!(
        consolidate.stdout.contains("no-op"),
        "{}",
        consolidate.text()
    );

    let v3 = dir.join("vestige.db");
    std::fs::write(&v3, b"SQLite format 3\0kept").unwrap();
    for args in [&["upgrade", "--dry-run"][..], &["upgrade"][..]] {
        let upgrade = vestige(dir, args);
        assert!(upgrade.ok, "{}", upgrade.text());
        assert!(
            upgrade.stdout.contains("Already upgraded"),
            "{}",
            upgrade.text()
        );
    }
    assert_eq!(std::fs::read(&v3).unwrap(), b"SQLite format 3\0kept");
}

pub(super) fn token(fill: &str) -> String {
    let prefix = ["gh", "p_"].concat();
    let suffix = match fill {
        "A" => "9kQ4mX7vP2nR8wL5cT1bZ6jH3yF0dS8uE4aM",
        "C" => "7wR3pN9kV5xM2cQ8jL4tB6hY1fD0sU9eK3nP",
        other => {
            return format!("{prefix}9kQ4mX7vP2nR8wL5cT1bZ6jH3yF0dS8u{other}E4aM")
                .chars()
                .take(40)
                .collect();
        }
    };
    format!("{prefix}{suffix}")
}

#[test]
fn ingest_and_restore_refuse_a_credential_in_tags_or_source_without_echo() {
    let seeded = seed();
    let dir = seeded.path();
    let secret = token("A");

    let tagged = vestige(
        dir,
        &[
            "ingest",
            "CLI_STRATA_GATE plain note",
            "--tags",
            &format!("safe,{secret}"),
        ],
    );
    assert!(!tagged.ok, "{}", tagged.text());
    assert!(!tagged.text().contains(&secret), "{}", tagged.text());

    let sourced = vestige(
        dir,
        &[
            "ingest",
            "CLI_STRATA_GATE plain note",
            "--source",
            &format!("https://example.invalid/?t={secret}"),
        ],
    );
    assert!(!sourced.ok, "{}", sourced.text());
    assert!(!sourced.text().contains(&secret), "{}", sourced.text());
    assert_eq!(node_count(dir), 3, "a refused ingest left a memory behind");

    let out = TempDir::new().unwrap();
    let file = out.path().join("backup.json");
    std::fs::write(
        &file,
        serde_json::json!([
            {"content": "CLI_STRATA_GATE tagged", "tags": [secret]},
            {"content": "CLI_STRATA_GATE sourced", "source": secret},
            {"content": "CLI_STRATA_GATE clean"}
        ])
        .to_string(),
    )
    .unwrap();
    let restored = vestige(dir, &["restore", path_arg(&file)]);
    assert!(!restored.text().contains(&secret), "{}", restored.text());
    assert_eq!(
        node_count(dir),
        4,
        "only the clean record may be restored: {}",
        restored.text()
    );
}

#[test]
fn scan_secrets_reaches_retired_memories_scopes_and_intentions() {
    let dir = TempDir::new().expect("temp dir");
    let secret = token("C");
    // Records written before the gate covered every field still sit in the
    // log. Seed them below the gate, as an older binary would have.
    let (retired, scoped) = {
        let mut raw = strata::store::StrataStore::open(dir.path()).expect("open raw");
        let node = |tags: Vec<String>| strata::store::IngestInput {
            content: "CLI_STRATA_AUDIT plain note".into(),
            source: None,
            source_updated_at_ms: None,
            node_type: "fact".into(),
            tags,
            created_at_ms: Some(1),
            valid_from_ms: None,
            valid_until_ms: None,
        };
        let retired = raw
            .ingest_in_scope(node(vec![secret.clone()]), "user")
            .expect("seed tagged");
        let scoped = raw
            .ingest_in_scope(node(Vec::new()), &secret)
            .expect("seed scoped");
        raw.upsert_intentions(vec![strata::store::IntentionRecord {
            id: "int-audit".into(),
            content: format!("rotate {secret}"),
            trigger_type: "manual".into(),
            trigger_data: "{}".into(),
            priority: 2,
            status: "active".into(),
            created_at_ms: 1,
            deadline_ms: None,
            fulfilled_at_ms: None,
            reminder_count: 0,
            last_reminded_at_ms: None,
            notes: None,
            tags: Vec::new(),
            related_memories: Vec::new(),
            snoozed_until_ms: None,
            source_type: "mcp".into(),
            source_data: None,
            scope: Some("user".into()),
        }])
        .expect("seed intention");
        (retired, scoped)
    };
    {
        let storage = open(dir.path());
        storage.suppress_memory(&retired).expect("suppress");
        assert!(storage.get_node(&retired).expect("get").is_none());
    }

    let scan = vestige(dir.path(), &["scan-secrets", "--json"]);
    assert!(scan.ok, "{}", scan.text());
    assert!(
        !scan.text().contains(&secret),
        "the audit must not print the credential: {}",
        scan.text()
    );
    let report: Value = serde_json::from_str(&scan.stdout).expect("json report");
    let hit_ids: Vec<&str> = report["hits"]
        .as_array()
        .expect("hits")
        .iter()
        .filter_map(|hit| hit["nodeId"].as_str())
        .collect();
    assert!(
        hit_ids.contains(&retired.as_str()),
        "a suppressed memory's tag must be reported: {report}"
    );
    assert!(
        hit_ids.contains(&scoped.as_str()),
        "a credential-shaped scope must be reported: {report}"
    );
    assert!(
        hit_ids.contains(&"int-audit"),
        "an intention must be reported: {report}"
    );
}
