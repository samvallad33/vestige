use super::*;

#[tokio::test]
async fn causal_dag_acyclicity_and_bounded_traversal_preserve_provenance() {
    let dir = tempdir().expect("causal DAG tempdir");
    let storage = vestige_mcp::strata_memory::open(dir.path()).expect("open Strata");
    let cognitive = Arc::new(Mutex::new(CognitiveEngine::new()));

    let id_a = save_fact(
        &storage,
        &cognitive,
        "Root architectural fact A establishing baseline invariant.",
        &["dag:node-a"],
    )
    .await
    .expect("save A");
    let id_b = save_fact(
        &storage,
        &cognitive,
        "Revision B deriving from and superseding root fact A.",
        &["dag:node-b"],
    )
    .await
    .expect("save B");
    let id_c = save_fact(
        &storage,
        &cognitive,
        "Revision C deriving from and superseding revision B.",
        &["dag:node-c"],
    )
    .await
    .expect("save C");
    let id_d = save_fact(
        &storage,
        &cognitive,
        "Incident symptom D deriving from and superseding revision C.",
        &["dag:node-d"],
    )
    .await
    .expect("save D");

    // Self-loop must always be rejected by `curate(action="link")`.
    let self_loop = curate_unified::execute(
        &storage,
        &cognitive,
        Some(json!({
            "action": "link",
            "source_id": id_a,
            "target_id": id_a,
            "link_type": "derived_from",
            "scope": "user"
        })),
    )
    .await;
    assert!(
        self_loop.is_err(),
        "curate must reject self-loop edges: {self_loop:?}"
    );

    // Build 4-node multi-hop `derived_from` AND `supersedes` chains (D -> C -> B -> A).
    for (src, tgt) in [(&id_b, &id_a), (&id_c, &id_b), (&id_d, &id_c)] {
        for link_type in ["derived_from", "supersedes"] {
            let linked = curate_unified::execute(
                &storage,
                &cognitive,
                Some(json!({
                    "action": "link",
                    "source_id": src,
                    "target_id": tgt,
                    "link_type": link_type,
                    "scope": "user"
                })),
            )
            .await
            .expect("chain link must succeed");
            assert_eq!(linked.get("success").and_then(Value::as_bool), Some(true));
        }
    }

    // Attempt cycle-closing back-edges (A -> D) via `curate`.
    // Regardless of whether the storage layer rejects or records the back-edge,
    // `causal_walk` must remain bounded, acyclic in visitation, and deterministic.
    let back_derived = curate_unified::execute(
        &storage,
        &cognitive,
        Some(json!({
            "action": "link",
            "source_id": id_a,
            "target_id": id_d,
            "link_type": "derived_from",
            "scope": "user"
        })),
    )
    .await;
    if let Ok(ref val) = back_derived {
        assert!(
            val.is_object(),
            "curate link result must be a structured object: {val}"
        );
    }
    let back_supersedes = curate_unified::execute(
        &storage,
        &cognitive,
        Some(json!({
            "action": "link",
            "source_id": id_a,
            "target_id": id_d,
            "link_type": "supersedes",
            "scope": "user"
        })),
    )
    .await;
    if let Ok(ref val) = back_supersedes {
        assert!(
            val.is_object(),
            "curate supersedes result must be a structured object: {val}"
        );
    }

    let walk_one = causal_walk::execute(
        &storage,
        Some(json!({
            "action": "walk",
            "from_handle": id_d,
            "scope": "user"
        })),
    )
    .await
    .expect("first causal_walk from D must terminate cleanly");

    let walk_two = causal_walk::execute(
        &storage,
        Some(json!({
            "action": "walk",
            "from_handle": id_d,
            "scope": "user"
        })),
    )
    .await
    .expect("second causal_walk from D must terminate cleanly");

    let nodes_one = walk_one
        .get("nodes")
        .and_then(Value::as_array)
        .expect("nodes array");
    let nodes_two = walk_two
        .get("nodes")
        .and_then(Value::as_array)
        .expect("second nodes array");

    assert_eq!(
        nodes_one, nodes_two,
        "repeated causal_walk over cyclic edge set must be deterministic"
    );
    assert!(
        nodes_one.len() <= 4,
        "visited set must stay bounded by the 4-node graph component, got {}",
        nodes_one.len()
    );

    let mut seen_node_ids = BTreeSet::new();
    for node in nodes_one {
        let nid = node
            .get("id")
            .and_then(Value::as_str)
            .expect("node id in walk");
        assert!(
            seen_node_ids.insert(nid.to_string()),
            "causal_walk revisited node {nid} (cycle visitation bug)"
        );
    }

    let causes = walk_one
        .get("causes")
        .and_then(Value::as_array)
        .expect("causes array");
    let mut depth_by_id: BTreeMap<String, u64> = BTreeMap::new();
    let mut path_lens: BTreeMap<String, usize> = BTreeMap::new();
    for cause in causes {
        let cid = cause
            .get("id")
            .and_then(Value::as_str)
            .expect("cause id")
            .to_string();
        let depth = cause
            .get("depth")
            .and_then(Value::as_u64)
            .expect("cause depth");
        let path = cause
            .get("path")
            .and_then(Value::as_array)
            .expect("cause provenance path");
        assert!(
            !path.is_empty(),
            "every reached cause must carry explicit provenance hops"
        );
        for hop in path {
            assert_eq!(
                hop.get("link_type").and_then(Value::as_str),
                Some("derived_from"),
                "provenance hop must preserve exact recorded link_type"
            );
        }
        depth_by_id.insert(cid.clone(), depth);
        path_lens.insert(cid, path.len());
    }

    assert_eq!(depth_by_id.get(&id_c), Some(&1));
    assert_eq!(depth_by_id.get(&id_b), Some(&2));
    assert_eq!(depth_by_id.get(&id_a), Some(&3));
    assert_eq!(path_lens.get(&id_c), Some(&1));
    assert_eq!(path_lens.get(&id_b), Some(&2));
    assert_eq!(path_lens.get(&id_a), Some(&3));
    assert!(
        !depth_by_id.contains_key(&id_d),
        "start node D must not appear as its own upstream cause even with a back-edge"
    );

    // Also walk from A to confirm bounded termination from the back-edge origin.
    let walk_from_a = causal_walk::execute(
        &storage,
        Some(json!({
            "action": "walk",
            "from_handle": id_a,
            "scope": "user"
        })),
    )
    .await
    .expect("causal_walk from A must terminate cleanly");
    let nodes_a = walk_from_a
        .get("nodes")
        .and_then(Value::as_array)
        .expect("nodes array from A");
    assert!(
        nodes_a.len() <= 4,
        "walk from A must remain bounded to <= 4 nodes, got {}",
        nodes_a.len()
    );
}

#[tokio::test]
async fn decision_why_lossless_roundtrip_and_projection_preserve_long_payloads() {
    struct CorpusCase {
        node_type: &'static str,
        file: &'static str,
        tag: &'static str,
        uuid: &'static str,
        win_path: &'static str,
        posix_path: &'static str,
        summary_body: String,
        dw: DecisionWhy,
    }

    let store_dir = tempdir().expect("DecisionWhy Strata tempdir");
    let repo_dir = tempdir().expect("DecisionWhy repo tempdir");
    let files = [
        "src/settlement.rs",
        "src/guard_chain.rs",
        "src/projection_engine.rs",
    ];
    let repo_path = write_decision_repo_files(repo_dir.path(), &files).expect("write fixture repo");

    let storage = vestige_mcp::strata_memory::open(store_dir.path()).expect("open Strata");
    let cognitive = Arc::new(Mutex::new(CognitiveEngine::new()));
    let output_config = OutputConfig::default();

    let seed_id = save_fact(
        &storage,
        &cognitive,
        "Baseline engineering audit seed linking Decision-Why roundtrip corpus.",
        &["meta:dw-seed"],
    )
    .await
    .expect("save seed");

    let corpus = [
        CorpusCase {
            node_type: "decision",
            file: "src/settlement.rs",
            tag: "meta:dw-settlement-v72",
            uuid: "550e8400-e29b-41d4-a716-446655440000",
            win_path: r"C:\Users\dev\workspace\vestige\crates\vestige-core\src\settlement.rs",
            posix_path: "/opt/vestige/runtime/strata/segments/000001.seg",
            summary_body: "Enforced strict lock ordering in `src/settlement.rs:2` across Windows host `C:\\Users\\dev\\workspace\\vestige\\crates\\vestige-core\\src\\settlement.rs` and POSIX container `/opt/vestige/runtime/strata/segments/000001.seg` for incident 550e8400-e29b-41d4-a716-446655440000 while keeping `VESTIGE_SEED_URL` and `CARGO_TARGET_DIR` completely untouched during offline verification.".to_string(),
            dw: DecisionWhy {
                root_cause: "Concurrent settlement workers inverted `account_lock` and `ledger_lock` during burst replays whenever `CARGO_TARGET_DIR` warm-cache builds ran alongside `VESTIGE_SEED_URL` probes under trace 550e8400-e29b-41d4-a716-446655440000.".to_string(),
                invariant: "Always acquire `account_lock` before `ledger_lock` on every code path touching `src/settlement.rs` and preserve full diagnostic bytes across Windows and POSIX hosts.".to_string(),
                rejected_alternatives: vec![
                    RejectedAlternative {
                        alternative: "Non-blocking `RwLock::try_write` retry loop".to_string(),
                        why_rejected: "Starves concurrent settlement writers under burst contention and drops deterministic replay order.".to_string(),
                    },
                    RejectedAlternative {
                        alternative: "Global `SpinWaitGuard::lock_unbounded` spinlock".to_string(),
                        why_rejected: "Burns 100% CPU on single-core CI runners and hides lock-order regressions until production.".to_string(),
                    },
                ],
                verification: "cargo test -p vestige-mcp metamorphic_retrieval_and_dag -- --nocapture (receipt 550e8400-e29b-41d4-a716-446655440000)".to_string(),
            },
        },
        CorpusCase {
            node_type: "pattern",
            file: "src/guard_chain.rs",
            tag: "meta:dw-guard-chain-v72",
            uuid: "7c9e6679-7425-40de-944b-e07fc1f90ae7",
            win_path: r"C:\Build\vestige\crates\vestige-mcp\src\native_gate.rs",
            posix_path: "/var/lib/vestige/operator/receipts/2026-12-09.jsonl",
            summary_body: "Standardized O(1) tail-seek receipt chaining in `src/guard_chain.rs:2` for Windows path `C:\\Build\\vestige\\crates\\vestige-mcp\\src\\native_gate.rs` and POSIX ledger `/var/lib/vestige/operator/receipts/2026-12-09.jsonl` tied to audit UUID 7c9e6679-7425-40de-944b-e07fc1f90ae7 with zero reliance on `VESTIGE_SEED_URL` and reproducible artifacts under `CARGO_TARGET_DIR`.".to_string(),
            dw: DecisionWhy {
                root_cause: "Full-file receipt scans degraded O(N) on long sessions and failed when `CARGO_TARGET_DIR` parallel test runners appended without closing Windows lock handles before unlinking.".to_string(),
                invariant: "Close the OS lockfile handle before removing `.jsonl.lock`, compute canonical sorted-key SHA-256 over the receipt without `digest`, and keep `VESTIGE_SEED_URL` optional.".to_string(),
                rejected_alternatives: vec![
                    RejectedAlternative {
                        alternative: "Unbuffered `fs::read_to_string` full ledger rescan per hook call".to_string(),
                        why_rejected: "Exceeds the 1ms pre-tool budget once day files surpass 5MB and breaks tail-seek O(1) guarantees.".to_string(),
                    },
                    RejectedAlternative {
                        alternative: "Skip lockfile via `OpenOptions::append` alone".to_string(),
                        why_rejected: "Interleaves `prev` hash reads across concurrent tasks and breaks the SHA-256 chain.".to_string(),
                    },
                ],
                verification: "cargo test -p vestige-mcp deterministic_concurrency_sim (witness 7c9e6679-7425-40de-944b-e07fc1f90ae7)".to_string(),
            },
        },
        CorpusCase {
            node_type: "decision",
            file: "src/projection_engine.rs",
            tag: "meta:dw-projection-v72",
            uuid: "f47ac10b-58cc-4372-a567-0e02b2c3d479",
            win_path: r"C:\Users\dev\vestige\crates\vestige-core\src\projection.rs",
            posix_path: "/etc/vestige/projected/CLAUDE.md",
            summary_body: "Raised projection line budget for Decision-Why records in `src/projection_engine.rs:2` covering Windows source `C:\\Users\\dev\\vestige\\crates\\vestige-core\\src\\projection.rs` and POSIX target `/etc/vestige/projected/CLAUDE.md` under ticket f47ac10b-58cc-4372-a567-0e02b2c3d479 while preserving `VESTIGE_SEED_URL` and `CARGO_TARGET_DIR` identifiers verbatim.".to_string(),
            dw: DecisionWhy {
                root_cause: "The 400-char default projection line cap truncated `Rejected Alternatives` and `Verification` fields on rich engineering decisions tracked by f47ac10b-58cc-4372-a567-0e02b2c3d479.".to_string(),
                invariant: "Any durable decision or pattern carrying `[DECISION-WHY]` or `has:decision-why` retains the 2400-char projection line budget so zero rationale clauses are truncated.".to_string(),
                rejected_alternatives: vec![
                    RejectedAlternative {
                        alternative: "Truncate via `summary_cap_400` with trailing ellipsis".to_string(),
                        why_rejected: "Drops the verification command and counterfactual rejected tokens before pre-edit guards inspect them.".to_string(),
                    },
                ],
                verification: "cargo test -p vestige-core decision_why_rationale_survives_above_400_chars_without_truncation".to_string(),
            },
        },
    ];

    let mut saved_ids = Vec::with_capacity(corpus.len());

    for case in &corpus {
        let resp = remember_unified::execute(
            &storage,
            &cognitive,
            Some(json!({
                "content": case.summary_body,
                "node_type": case.node_type,
                "repo_path": repo_path,
                "files": [case.file],
                "tags": [case.tag],
                "links": [{ "kind": "derived_from", "to": seed_id }],
                "decision_why": case.dw,
                "scope": "user"
            })),
        )
        .await
        .expect("structured DecisionWhy save must pass causal completeness");

        let node_id = extract_node_id(&resp).expect("saved DecisionWhy nodeId");
        saved_ids.push(node_id.clone());

        let recalled = recall_handle(&storage, &cognitive, &output_config, &node_id)
            .await
            .expect("recall(detail_level=full) must succeed");
        let full_content = first_recalled_content(&recalled).expect("full recalled content");

        assert!(
            full_content.chars().count() > 700,
            "DecisionWhy payload must exceed 700 chars, got {}",
            full_content.chars().count()
        );
        for required_token in [
            DECISION_WHY_HEADER,
            case.uuid,
            case.win_path,
            case.posix_path,
            "VESTIGE_SEED_URL",
            "CARGO_TARGET_DIR",
        ] {
            assert!(
                full_content.contains(required_token),
                "recall(detail_level=full) dropped token `{required_token}` from {node_id}"
            );
        }

        let parsed = DecisionWhy::parse_from_content(full_content)
            .expect("DecisionWhy::parse_from_content must parse recalled content losslessly");
        assert_eq!(
            parsed, case.dw,
            "DecisionWhy roundtrip mismatch for {node_id}"
        );
        assert_eq!(parsed.root_cause, case.dw.root_cause);
        assert_eq!(parsed.invariant, case.dw.invariant);
        assert_eq!(parsed.rejected_alternatives, case.dw.rejected_alternatives);
        assert_eq!(parsed.verification, case.dw.verification);
        assert_eq!(
            parsed.rejected_tokens(),
            case.dw.rejected_tokens(),
            "backticked rejected tokens must roundtrip identically"
        );
    }

    // Verify `vestige_core::projection` preserves EVERY DecisionWhy field verbatim
    // across both ClaudeMd and MemoryMd formats with zero truncation.
    for format in [ProjectionFormat::ClaudeMd, ProjectionFormat::MemoryMd] {
        let proj = project(
            &storage,
            &ProjectionOptions {
                scope: "user".to_string(),
                format,
                min_retention: 0.0,
                max_items: 20,
            },
        )
        .expect("projection must succeed");

        assert_eq!(
            proj.items.len(),
            corpus.len(),
            "projection ({}) must include all {} durable DecisionWhy items",
            format.label(),
            corpus.len()
        );
        assert!(
            !proj.region.contains('…'),
            "projection ({}) unexpectedly truncated a DecisionWhy payload:\n{}",
            format.label(),
            proj.region
        );

        for (case, saved_id) in corpus.iter().zip(&saved_ids) {
            assert!(
                proj.region.contains(saved_id),
                "projection missing provenance id {saved_id}"
            );
            for expected_fragment in [
                DECISION_WHY_HEADER,
                case.dw.root_cause.as_str(),
                case.dw.invariant.as_str(),
                case.dw.verification.as_str(),
                case.uuid,
                case.win_path,
                case.posix_path,
                "VESTIGE_SEED_URL",
                "CARGO_TARGET_DIR",
            ] {
                assert!(
                    proj.region.contains(expected_fragment),
                    "projection ({}) dropped fragment `{expected_fragment}` for {saved_id}",
                    format.label()
                );
            }
            for rejected in &case.dw.rejected_alternatives {
                assert!(
                    proj.region.contains(&rejected.alternative),
                    "projection ({}) dropped rejected alternative `{}`",
                    format.label(),
                    rejected.alternative
                );
                assert!(
                    proj.region.contains(&rejected.why_rejected),
                    "projection ({}) dropped rejection reason `{}`",
                    format.label(),
                    rejected.why_rejected
                );
            }
        }

        // Metamorphic splice idempotency check.
        let base_doc = "# Rules\n\nHuman-owned preamble.\n";
        let spliced_once = splice(base_doc, &proj.region);
        let spliced_twice = splice(&spliced_once, &proj.region);
        assert_eq!(
            spliced_once,
            spliced_twice,
            "projection splice must be idempotent for {}",
            format.label()
        );
    }
}
