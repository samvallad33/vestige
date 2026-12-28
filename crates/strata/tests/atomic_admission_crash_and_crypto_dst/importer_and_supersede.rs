use super::*;

pub(super) struct StaticImportConnector {
    pub(super) records: Vec<RawSourceRecord>,
}

impl SourceConnector for StaticImportConnector {
    fn slug(&self) -> &'static str {
        "jsonl"
    }

    fn family(&self) -> ConnectorFamily {
        ConnectorFamily::FileAndIndex
    }

    fn list_collections(&self) -> Result<Vec<String>, ConnectorReadError> {
        Ok(vec!["default".to_string()])
    }

    fn count(&self, _collection: &str) -> Result<Option<u64>, ConnectorReadError> {
        Ok(Some(self.records.len() as u64))
    }

    fn pull_page(
        &self,
        _collection: &str,
        cursor: Option<&str>,
    ) -> Result<PullPage, ConnectorReadError> {
        if cursor.is_some() {
            return Ok(PullPage {
                records: Vec::new(),
                next_cursor: None,
            });
        }
        Ok(PullPage {
            records: self.records.clone(),
            next_cursor: None,
        })
    }

    fn snapshot_digest(&self, _collection: &str) -> Result<String, ConnectorReadError> {
        Ok("gate7-static-snapshot".to_string())
    }
}

#[test]
fn fp64_importer_secret_filter_7char_sha_nextjs_paths_and_json_values() -> TestResult {
    let full_sha = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678".to_string();
    let mut tree_files = BTreeSet::new();
    tree_files.insert("app/[...slug]/page.tsx".to_string());
    tree_files.insert("crates/strata/src/foo..bar.rs".to_string());
    let mut commits = BTreeMap::new();
    commits.insert(full_sha.clone(), tree_files);
    let git_index = GitExactIndex { commits };

    let records = vec![
        RawSourceRecord {
            source_id: "rec-clean-nextjs".to_string(),
            text: Some(
                "Ticket task-123 fixed disk-space and risk-score in flask-cors for SLOVAKIA region (docs sample AKIAIOSFODNN7EXAMPLE)."
                    .to_string(),
            ),
            metadata: serde_json::json!({
                "env": "production",
                "values": ["prod", "staging"]
            }),
            embedding: None,
            commit_ref: Some("a1b2c3d".to_string()),
            file_paths: vec![
                "app/[...slug]/page.tsx".to_string(),
                "crates/strata/src/foo..bar.rs".to_string(),
            ],
            cites: Vec::new(),
        },
        RawSourceRecord {
            source_id: "rec-file-only".to_string(),
            text: Some("App router catch-all route notes without commit_ref".to_string()),
            metadata: serde_json::json!({"values": [1, 2, 3]}),
            embedding: None,
            commit_ref: None,
            file_paths: vec!["app/[...slug]/page.tsx".to_string()],
            cites: Vec::new(),
        },
        RawSourceRecord {
            source_id: "rec-vector-strip".to_string(),
            text: Some("Legacy vector payload record".to_string()),
            metadata: serde_json::json!({
                "label": "keep-me",
                "values": [0.12, -0.34, 0.56, 0.78, -0.91, 0.23, 0.45, -0.67]
            }),
            embedding: None,
            commit_ref: None,
            file_paths: vec!["crates/strata/src/lib.rs".to_string()],
            cites: Vec::new(),
        },
        RawSourceRecord {
            source_id: "rec-real-openai-key".to_string(),
            text: Some(
                "Investigating task-123 leaked token sk-proj-9QvK4mX8zLp2Wn7Rt5Yb3Jc6Hf1Dg0Sa8Eu4Vi2Mo"
                    .to_string(),
            ),
            metadata: serde_json::json!({}),
            embedding: None,
            commit_ref: Some("a1b2c3d".to_string()),
            file_paths: vec!["app/[...slug]/page.tsx".to_string()],
            cites: Vec::new(),
        },
        RawSourceRecord {
            source_id: "rec-real-aws-key".to_string(),
            text: Some("Rotated credential AKIA9X7Q2M4P8L6K3R5N in CI logs".to_string()),
            metadata: serde_json::json!({}),
            embedding: None,
            commit_ref: None,
            file_paths: vec!["app/[...slug]/page.tsx".to_string()],
            cites: Vec::new(),
        },
        RawSourceRecord {
            source_id: "rec-path-traversal".to_string(),
            text: Some("Attempted parent traversal path".to_string()),
            metadata: serde_json::json!({}),
            embedding: None,
            commit_ref: None,
            file_paths: vec!["../etc/passwd".to_string()],
            cites: Vec::new(),
        },
    ];

    let connector = StaticImportConnector { records };
    let out = run_import(
        &connector,
        "default",
        ImportOptions {
            git_index: Some(git_index),
            resume_checkpoint: None,
            stop_after_pages: None,
        },
    );

    let by_id: BTreeMap<&str, _> = out
        .frames
        .iter()
        .map(|f| (f.source_id.as_str(), f))
        .collect();

    let clean = by_id
        .get("rec-clean-nextjs")
        .ok_or("missing rec-clean-nextjs")?;
    assert_eq!(
        clean.quarantined, None,
        "zero-FP record must not be quarantined"
    );
    assert_eq!(clean.commit_anchor.as_deref(), Some(full_sha.as_str()));
    assert_eq!(
        clean.verified_files,
        vec![
            "app/[...slug]/page.tsx".to_string(),
            "crates/strata/src/foo..bar.rs".to_string(),
        ]
    );
    assert!(
        clean
            .metadata_json
            .contains("\"values\":[\"prod\",\"staging\"]"),
        "normal string config 'values' must NOT be stripped: {}",
        clean.metadata_json
    );

    let file_only = by_id.get("rec-file-only").ok_or("missing rec-file-only")?;
    assert_eq!(
        file_only.quarantined, None,
        "file-anchored import without commit_ref must pass cleanly"
    );
    assert_eq!(
        file_only.verified_files,
        vec!["app/[...slug]/page.tsx".to_string()]
    );
    assert!(
        file_only.metadata_json.contains("\"values\":[1,2,3]"),
        "short numeric array (< 8) must NOT be stripped as embedding vector"
    );

    let vec_stripped = by_id
        .get("rec-vector-strip")
        .ok_or("missing rec-vector-strip")?;
    assert_eq!(vec_stripped.quarantined, None);
    assert!(
        !vec_stripped.metadata_json.contains("\"values\""),
        "8-element numeric embedding array must be stripped from metadata"
    );
    assert!(vec_stripped.metadata_json.contains("\"label\":\"keep-me\""));
    assert_eq!(vec_stripped.vector_audit.as_ref().map(|v| v.dims), Some(8));

    let leaked_sk = by_id
        .get("rec-real-openai-key")
        .ok_or("missing rec-real-openai-key")?;
    assert_eq!(
        leaked_sk.quarantined,
        Some(HoldReason::SecretDetected),
        "multi-match scanner must catch real sk-proj-... key even after task-123"
    );

    let leaked_aws = by_id
        .get("rec-real-aws-key")
        .ok_or("missing rec-real-aws-key")?;
    assert_eq!(leaked_aws.quarantined, Some(HoldReason::SecretDetected));

    let traversal = by_id
        .get("rec-path-traversal")
        .ok_or("missing rec-path-traversal")?;
    assert_eq!(traversal.verified_files.len(), 0);
    assert_eq!(
        traversal.quarantined,
        Some(HoldReason::MissingProvenanceReceipt),
        "../etc/passwd must be rejected as a file anchor and quarantined"
    );
    assert!(
        out.receipt
            .unresolved_refs
            .iter()
            .any(|u| u == "rec-path-traversal:../etc/passwd")
    );
    Ok(())
}

#[test]
fn fp66_supersede_strict_provenance_engineering_tags_fork_checkpoints_and_pubkey_verify()
-> TestResult {
    // 1. Default policy blast cap must be u32::MAX on non-destructive rules.
    let pol = default_policy();
    for rule in &pol.rules {
        if rule.verdict == Verdict::Allow {
            assert_eq!(
                rule.max_blast_radius,
                u32::MAX,
                "Allow rule for kind {} must not lock out monorepos at 10,000 nodes",
                rule.match_kind
            );
        }
    }

    // 2. Gate 21 token-bounded handle matching in wave15_ceiling.
    let mut overruled = BTreeSet::new();
    overruled.insert("mem-4".to_string());
    assert!(
        !contains_token_bounded_handle("Refer to mem-42 and xmem-4 for current spec", "mem-4"),
        "mem-4 must not substring-match mem-42 or xmem-4"
    );
    assert_eq!(
        verify_post_generation("Refer to mem-42 for current spec.", true, &overruled),
        ReflexPostVerdict::Valid
    );
    assert_eq!(
        verify_post_generation("Refer to (mem-4) for current spec.", true, &overruled),
        ReflexPostVerdict::OverruledCitationRejected("mem-4".to_string())
    );

    // 3. Native strict_provenance auto-stamping, store.supersede(), and engineering backfill tags.
    let tmp = tempfile::tempdir()?;
    let store_dir = tmp.path().join("store");
    let mut store = StrataStore::open(&store_dir)?;
    store.enable_strict_provenance();

    let n1 = store.ingest(IngestInput {
        content: "Fix race in crates/strata/src/log.rs WAL flush".to_string(),
        source: None,
        tags: vec!["file:crates/strata/src/log.rs".to_string()],
        created_at_ms: Some(1_000),
        ..Default::default()
    })?;
    let n1_rec = store.get_node(&n1).ok_or("missing n1")?;
    assert_eq!(
        n1_rec.source.as_ref().map(|s| s.system.as_str()),
        Some("strata:first-party")
    );

    // Blank explicit SourceKey still fails closed!
    assert!(
        store
            .ingest(IngestInput {
                content: "Invalid blank source".to_string(),
                source: Some(SourceKey {
                    system: "   ".to_string(),
                    project: String::new(),
                    id: String::new(),
                }),
                created_at_ms: Some(1_500),
                ..Default::default()
            })
            .is_err()
    );

    let n2 = store.ingest(IngestInput {
        content:
            "Confirmed race condition fix in crates/strata/src/log.rs with pnpm workspace check"
                .to_string(),
        source: None,
        tags: vec![
            "file:crates/strata/src/log.rs".to_string(),
            "condition:race-condition".to_string(),
            "preference:pnpm".to_string(),
        ],
        created_at_ms: Some(2_000),
        ..Default::default()
    })?;

    // Backfill across engineering entity `file:crates/strata/src/log.rs` with `condition:race-condition`
    // and `preference:pnpm` MUST NOT be rejected as medical records!
    let old_stab = store.card_state(&n1).ok_or("missing n1 card")?.stability_q;
    let boosted = old_stab.saturating_add(old_stab / 4);
    let bf_receipt = store.apply_backfill(BackfillAdjustment {
        memory_id: n1.clone(),
        trigger_id: n2,
        shared_entity: "file:crates/strata/src/log.rs".to_string(),
        reason: "engineering race-condition confirmation".to_string(),
        new_stability_q: boosted,
        timestamp_ms: 2_500,
    })?;
    assert!(bf_receipt.is_some(), "backfill receipt must be emitted");

    // Genuine medical tag `allergy:peanut` on non-person entity `place:Bistro` MUST still be rejected!
    let p1 = store.ingest(IngestInput {
        content: "Dinner reservation at place:Bistro".to_string(),
        tags: vec!["place:Bistro".to_string()],
        created_at_ms: Some(3_000),
        ..Default::default()
    })?;
    let p2 = store.ingest(IngestInput {
        content: "Severe peanut allergy note at place:Bistro".to_string(),
        tags: vec!["place:Bistro".to_string(), "allergy:peanut".to_string()],
        created_at_ms: Some(4_000),
        ..Default::default()
    })?;
    let p1_stab = store.card_state(&p1).ok_or("missing p1 card")?.stability_q;
    assert!(
        store
            .apply_backfill(BackfillAdjustment {
                memory_id: p1,
                trigger_id: p2,
                shared_entity: "place:Bistro".to_string(),
                reason: "cross-person medical leak attempt".to_string(),
                new_stability_q: p1_stab.saturating_add(p1_stab / 5),
                timestamp_ms: 4_500,
            })
            .is_err(),
        "allergy:peanut without person: entity must remain blocked"
    );

    // 4. store.supersede() succeeds on default_policy() under RULE_SUPPRESS!
    let n3 = store.ingest(IngestInput {
        content: "Superseding WAL architecture v2".to_string(),
        created_at_ms: Some(5_000),
        ..Default::default()
    })?;
    store.supersede(&n1, &n3)?;
    assert_eq!(store.get_node(&n1).and_then(|r| r.superseded_by), Some(n3));

    // 5. Two-checkpoint pending recovery (`checkpoints.len() >= 2` with missing live `store.meta`
    // and valid `store.meta.pending`).
    let _cp1 = store.seal_checkpoint()?;
    let _n4 = store.ingest(IngestInput {
        content: "Post-checkpoint-1 fact".to_string(),
        created_at_ms: Some(6_000),
        ..Default::default()
    })?;
    let _cp2 = store.seal_checkpoint()?;
    assert_eq!(store.checkpoints().len(), 2);

    fs::copy(
        store_dir.join("store.meta"),
        store_dir.join("store.meta.pending"),
    )?;
    fs::remove_file(store_dir.join("store.meta"))?;
    drop(store);

    let mut reopened = StrataStore::open(&store_dir)?;
    reopened.enable_strict_provenance();
    reopened.verify_checkpoint_chain()?;
    assert!(store_dir.join("store.meta").is_file());
    assert!(!store_dir.join("store.meta.pending").exists());

    // 6. Replica `writer.pub`-only verification after deleting `strata.key`!
    reopened.log().seal()?;
    let replica_dir = tmp.path().join("readonly-replica-log");
    fs::create_dir_all(&replica_dir)?;
    for entry in fs::read_dir(reopened.log().directory())? {
        let entry = entry?;
        let name = entry.file_name();
        if name != "strata.key" && name != "strata.lock" {
            fs::copy(entry.path(), replica_dir.join(&name))?;
        }
    }
    assert!(
        !replica_dir.join("strata.key").exists(),
        "replica must NOT hold private strata.key"
    );
    assert!(
        replica_dir.join("writer.pub").is_file(),
        "replica must carry writer.pub"
    );

    let lib_verify = strata::verify::verify_path(&replica_dir);
    assert!(
        lib_verify.ok,
        "replica verify_path failed: {:?}",
        lib_verify.failures
    );
    assert!(
        lib_verify.json.contains("\"key_pin\": \"writer.pub\""),
        "verify report must record writer.pub key_pin_source: {}",
        lib_verify.json
    );

    let cli_out = Command::new(env!("CARGO_BIN_EXE_strata-verify"))
        .arg(&replica_dir)
        .output()?;
    let cli_stdout = String::from_utf8_lossy(&cli_out.stdout);
    assert!(
        cli_out.status.success(),
        "strata-verify CLI failed on writer.pub-only replica: {cli_stdout} / {}",
        String::from_utf8_lossy(&cli_out.stderr)
    );
    assert!(cli_stdout.contains("\"ok\": true"));

    // 7. fork_identity swaps the live store onto `mesh/fork-log` immediately!
    let old_did = reopened.writer_did();
    let new_did = reopened.fork_identity()?;
    assert_ne!(old_did, new_did);
    assert_eq!(
        reopened.writer_did(),
        new_did,
        "live store must swap to forked identity"
    );

    let post_fork_id = reopened.ingest(IngestInput {
        content: "Written immediately on live handle after fork_identity".to_string(),
        created_at_ms: Some(9_000),
        ..Default::default()
    })?;
    drop(reopened);

    let after_fork = StrataStore::open(&store_dir)?;
    assert_eq!(after_fork.writer_did(), new_did);
    assert!(
        after_fork.get_node(&post_fork_id).is_some(),
        "post-fork write on live store handle must persist on mesh/fork-log"
    );
    Ok(())
}
