//! Gate 7: Multi-Tab Lock-Free Reads, Single-Batch Atomic WAL Crash DST,
//! Token-Bounded Secret Filter, Gate Recovery & Hybrid PQ DSSE Proof Suite.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use ed25519_dalek::{Signer as _, SigningKey};
use fips204::ml_dsa_65;
use fips204::traits::{KeyGen as _, SerDes as _};
use strata::causal_math::wave15_ceiling::{
    ReflexPostVerdict, contains_token_bounded_handle, verify_post_generation,
};
use strata::gate::log::EventLog;
use strata::gate::policy::{ANY_KIND, Policy, Rule, WILDCARD_PREFIX};
use strata::gate::record::{
    GateEvent, LessonAlarmRecord, Propose, RecordKind, Verdict, action_kind,
};
use strata::gate::{FORGET_FLOOR_MILLI, GateRuntime, SeqAck};
use strata::import::{
    ConnectorFamily, ConnectorReadError, GitExactIndex, HoldReason, ImportOptions, PullPage,
    RawSourceRecord, SourceConnector, run_import,
};
use strata::proof::didkey::TrustedKey;
use strata::proof::pq::{ml_dsa_65_fingerprint, open_hybrid, seal_hybrid};
use strata::redaction_vault::{BFE_SLOT_COUNT, BloomFilterEncryption};
use strata::store::{
    AdmissionContext, AnchorRecord, BackfillAdjustment, IngestInput, RULE_EDIT, SourceKey,
    StoreError, StrataStore, default_policy,
};
use strata::{DirLock, StrataError, TRAILER_MAGIC};

type TestResult = Result<(), Box<dyn Error>>;

const ENV_WORKER_ID: &str = "STRATA_GATE7_WORKER_ID";
const ENV_STORE_DIR: &str = "STRATA_GATE7_STORE_DIR";
const ENV_OUT_FILE: &str = "STRATA_GATE7_OUT_FILE";
const WRITES_PER_WORKER: usize = 16;
const WORKER_COUNT: usize = 4;

fn run_child_worker_if_requested() -> Result<bool, Box<dyn Error>> {
    let Ok(worker_id_raw) = std::env::var(ENV_WORKER_ID) else {
        return Ok(false);
    };
    let worker_id: usize = worker_id_raw.parse()?;
    let store_dir = PathBuf::from(std::env::var(ENV_STORE_DIR)?);
    let out_file = PathBuf::from(std::env::var(ENV_OUT_FILE)?);

    let mut store = StrataStore::open(&store_dir)?;
    store.enable_strict_provenance();

    let mut admitted_ids = Vec::with_capacity(WRITES_PER_WORKER);
    for iter in 0..WRITES_PER_WORKER {
        let content = format!(
            "multi-tab worker={worker_id} iter={iter} lock-free snapshot & atomic WAL commit"
        );
        let ts_ms = i64::try_from(10_000 + worker_id * 100 + iter).unwrap_or(10_000);
        let res = store.ingest_in_scope_with_receipt(
            IngestInput {
                content,
                node_type: "decision".to_string(),
                tags: vec![
                    format!("worker:{worker_id}"),
                    "condition:race-condition".to_string(),
                ],
                created_at_ms: Some(ts_ms),
                ..Default::default()
            },
            "multi-tab",
        );
        if let Err(StoreError::Log(StrataError::Locked { .. })) = &res {
            return Err(format!("worker {worker_id} iter {iter} hit StrataError::Locked").into());
        }
        let (node_id, effect_seq) = res?;
        admitted_ids.push(node_id.clone());

        let shared_intent = format!("shared-intent-slot-{}", iter % 4);
        store.record_intent(
            "multi-tab",
            &shared_intent,
            &node_id,
            effect_seq,
            "digest-ok",
        )?;

        // Simulate a concurrent second IDE tab / read-only CLI snapshot opening mid-flight.
        if iter % 3 == 0 {
            let reader_tab = StrataStore::open(&store_dir)?;
            let visible = reader_tab.get_all_nodes_in_scope("multi-tab");
            assert!(
                !visible.is_empty(),
                "reader tab must observe committed records without locking out writers"
            );
        }

        store.refresh()?;
    }

    fs::write(&out_file, admitted_ids.join("\n"))?;
    Ok(true)
}

#[test]
fn fp63_four_os_processes_concurrent_read_write_zero_locked_errors() -> TestResult {
    if run_child_worker_if_requested()? {
        return Ok(());
    }

    // 1. Verify low-level DirLock::try_acquire still honors explicit short custom timeouts.
    let lock_tmp = tempfile::tempdir()?;
    let held_guard = DirLock::acquire(lock_tmp.path())?;
    let fast_timeout = DirLock::try_acquire(lock_tmp.path(), Duration::from_millis(15));
    assert!(
        matches!(fast_timeout, Err(StrataError::Locked { .. })),
        "explicit short timeout on held DirLock must return StrataError::Locked"
    );
    drop(held_guard);
    let reacquired = DirLock::try_acquire(lock_tmp.path(), Duration::from_millis(50));
    assert!(
        reacquired.is_ok(),
        "released DirLock must immediately reacquire"
    );
    drop(reacquired);

    // 2. Verify multiple in-process StrataStore instances open concurrently without StrataError::Locked
    // and catch up seamlessly across interleaved writes.
    let shared_tmp = tempfile::tempdir()?;
    {
        let mut tab_a = StrataStore::open(shared_tmp.path())?;
        let mut tab_b = StrataStore::open(shared_tmp.path())?;
        let id_a = tab_a.ingest_in_scope(
            IngestInput {
                content: "tab A initial note".to_string(),
                created_at_ms: Some(1_000),
                ..Default::default()
            },
            "tabs",
        )?;
        let id_b = tab_b.ingest_in_scope(
            IngestInput {
                content: "tab B concurrent write without reopen".to_string(),
                created_at_ms: Some(2_000),
                ..Default::default()
            },
            "tabs",
        )?;
        assert_ne!(
            id_a, id_b,
            "tab A and tab B must allocate distinct sequence IDs"
        );
        tab_a.refresh()?;
        assert!(
            tab_a.get_node(&id_b).is_some(),
            "tab A refresh sees tab B write"
        );
        assert!(
            tab_b.get_node(&id_a).is_some(),
            "tab B write tx caught up tab A write"
        );
    }

    // 3. Spawn 4 real OS child processes hammering the exact same store directory concurrently.
    let proc_tmp = tempfile::tempdir()?;
    let store_dir = proc_tmp.path().join("store");
    let exe = std::env::current_exe()?;

    let mut children = Vec::with_capacity(WORKER_COUNT);
    let mut out_files = Vec::with_capacity(WORKER_COUNT);
    for worker_id in 0..WORKER_COUNT {
        let out_file = proc_tmp.path().join(format!("worker-{worker_id}.ids"));
        let child = Command::new(&exe)
            .arg("--exact")
            .arg("fp63_four_os_processes_concurrent_read_write_zero_locked_errors")
            .arg("--nocapture")
            .env(ENV_WORKER_ID, worker_id.to_string())
            .env(ENV_STORE_DIR, &store_dir)
            .env(ENV_OUT_FILE, &out_file)
            .spawn()?;
        children.push((worker_id, child));
        out_files.push(out_file);
    }

    for (worker_id, mut child) in children {
        let status = child.wait()?;
        assert!(
            status.success(),
            "OS child worker {worker_id} exited with failure status {status}"
        );
    }

    let mut all_ids = BTreeSet::new();
    for out_file in &out_files {
        let body = fs::read_to_string(out_file)?;
        for line in body.lines().filter(|l| !l.trim().is_empty()) {
            let inserted = all_ids.insert(line.trim().to_string());
            assert!(
                inserted,
                "duplicate node_id allocated across concurrent OS processes: {line}"
            );
        }
    }
    assert_eq!(
        all_ids.len(),
        WORKER_COUNT * WRITES_PER_WORKER,
        "every write across all 4 OS processes must succeed with 0 lost writes"
    );

    let verified_store = StrataStore::open(&store_dir)?;
    assert_eq!(
        verified_store.node_count(),
        WORKER_COUNT * WRITES_PER_WORKER
    );
    assert_eq!(verified_store.orphan_write_count(), 0);
    assert_eq!(verified_store.sweep().len(), 0);
    for id in &all_ids {
        assert!(
            verified_store.get_node(id).is_some(),
            "admitted record {id} missing after 4-process concurrent workload"
        );
    }
    for slot in 0..4 {
        let intent =
            verified_store.find_intent("multi-tab", &format!("shared-intent-slot-{slot}"))?;
        assert!(
            intent.is_some(),
            "shared intent slot {slot} must be durably recorded"
        );
    }

    let refolded = verified_store.refold()?;
    assert_eq!(refolded.gate_mismatches.len(), 0);
    assert_eq!(refolded.gaps.len(), 0);
    assert_eq!(refolded.state_digest, verified_store.state_digest());

    let verify_report = strata::verify::verify_path(verified_store.log().directory());
    assert!(
        verify_report.ok,
        "verify_path failed: {:?}",
        verify_report.failures
    );
    Ok(())
}

#[test]
fn fp65_bloom_filter_encryption_survives_1200_punctures_and_epoch_rollover() -> TestResult {
    assert_eq!(BFE_SLOT_COUNT, 65_536);
    let mut bfe = BloomFilterEncryption::new()?;
    assert_eq!(bfe.current_epoch(), 0);
    assert_eq!(bfe.key_byte_size(), 65_536 * 32);

    // Seal a long-lived token in epoch 0 before heavy puncturing and manual epoch rollover.
    let survivor_tag = b"cap-epoch0-survivor";
    let survivor_secret = b"dek-material-survives-until-explicitly-punctured";
    let survivor_ct = bfe.encrypt_for_tag(survivor_tag, survivor_secret)?;

    // Mint, verify, and puncture 1,200 distinct capabilities without saturation or false revocation.
    for i in 0_u32..1_200 {
        let tag = format!("cap-token-{i:05}");
        let payload = format!("secret-dek-{i:05}");
        let sealed = bfe.encrypt_for_tag(tag.as_bytes(), payload.as_bytes())?;
        let recovered = bfe.decrypt_for_tag(tag.as_bytes(), &sealed)?;
        assert_eq!(recovered, payload.as_bytes());

        bfe.puncture(tag.as_bytes());
        assert!(
            bfe.decrypt_for_tag(tag.as_bytes(), &sealed).is_err(),
            "punctured capability {tag} must be cryptographically unrecoverable"
        );
    }
    assert_eq!(bfe.puncture_count(), 1_200);

    // Capability #1,201 still mints and decrypts cleanly in O(k) without bricking.
    let post_stress_ct = bfe.encrypt_for_tag(b"cap-after-1200", b"fresh-dek-1201")?;
    assert_eq!(
        bfe.decrypt_for_tag(b"cap-after-1200", &post_stress_ct)?,
        b"fresh-dek-1201"
    );

    // Explicit epoch rollover preserves unrevoked prior-epoch tokens while isolating new mints,
    // and puncturing across epochs permanently revokes retired-epoch tokens too.
    let new_epoch = bfe.rollover_epoch()?;
    assert_eq!(new_epoch, 1);
    assert_eq!(
        bfe.decrypt_for_tag(survivor_tag, &survivor_ct)?,
        survivor_secret
    );
    bfe.puncture(survivor_tag);
    assert!(
        bfe.decrypt_for_tag(survivor_tag, &survivor_ct).is_err(),
        "cross-epoch puncture must wipe retired epoch slots and deny decryption"
    );
    Ok(())
}

#[derive(Default)]
struct MemGateLog {
    events: Vec<GateEvent>,
}

impl EventLog for MemGateLog {
    fn events_before(&self, bound: u64) -> Vec<GateEvent> {
        self.events
            .iter()
            .take_while(|e| e.seq < bound)
            .cloned()
            .collect()
    }

    fn append(&mut self, kind: RecordKind, payload: Vec<u8>) -> SeqAck {
        let seq = self.events.len() as u64;
        let frame_hash = strata::payload_blake3(kind.to_u8(), &payload);
        self.events.push(GateEvent { seq, kind, payload });
        SeqAck { seq, frame_hash }
    }
}

#[test]
fn fp65_forget_floor_milli_700_and_lineage_scoped_canary_with_alert_ack() -> TestResult {
    assert_eq!(FORGET_FLOOR_MILLI, 700);

    let lesson_policy = Policy {
        rules: vec![Rule {
            match_kind: ANY_KIND,
            match_params_hash_prefix: WILDCARD_PREFIX,
            max_blast_radius: u32::MAX,
            forbid_forgotten_lessons: true,
            require_human: false,
            verdict: Verdict::Allow,
        }],
    };
    let mut rt = GateRuntime::new(MemGateLog::default(), lesson_policy);

    // 1. Lesson at 850 milli-retrievability (>= 700 floor) is remembered -> Allow!
    let _ = rt.commit_lesson_alarm(LessonAlarmRecord {
        propose_seq: 0,
        lesson_id: 101,
        retention_milli: 850,
    });
    let p_remembered = rt.commit_propose(Propose {
        action_hash: [0x11; 32],
        action_kind: action_kind::WRITE,
        params_hash: [0x11; 32],
        context: Vec::new(),
    });
    let g_remembered = rt.commit_gate(p_remembered.seq)?;
    assert_eq!(
        rt.latest_gate(p_remembered.seq),
        Some((g_remembered.seq, Verdict::Allow)),
        "850 >= FORGET_FLOOR_MILLI (700) must NOT be vetoed as forgotten"
    );

    // 2. Canary scoping + AlertAck recovery in GateRuntime:
    let _ = rt.commit_canary(9001);
    let p_taint = rt.commit_propose(Propose {
        action_hash: [0x22; 32],
        action_kind: action_kind::WRITE,
        params_hash: [0x22; 32],
        context: vec![9001],
    });
    let g_taint = rt.commit_gate(p_taint.seq)?;
    assert_eq!(
        rt.latest_gate(p_taint.seq),
        Some((g_taint.seq, Verdict::Hold))
    );

    // Unrelated proposal after an active canary alert MUST still be Allow!
    let p_clean = rt.commit_propose(Propose {
        action_hash: [0x33; 32],
        action_kind: action_kind::WRITE,
        params_hash: [0x33; 32],
        context: vec![p_remembered.seq],
    });
    let g_clean = rt.commit_gate(p_clean.seq)?;
    assert_eq!(
        rt.latest_gate(p_clean.seq),
        Some((g_clean.seq, Verdict::Allow)),
        "historical canary hit must NEVER brick unrelated writes into Hold"
    );

    // Causal descendant of `p_taint.seq` (alert.reader_seq) IS tainted and clamped to Hold.
    let p_desc = rt.commit_propose(Propose {
        action_hash: [0x44; 32],
        action_kind: action_kind::WRITE,
        params_hash: [0x44; 32],
        context: vec![p_taint.seq],
    });
    let g_desc = rt.commit_gate(p_desc.seq)?;
    assert_eq!(
        rt.latest_gate(p_desc.seq),
        Some((g_desc.seq, Verdict::Hold)),
        "unacknowledged causal descendant of alert.reader_seq must be Held"
    );

    // Operator acknowledges canary 9001 -> descendant of `p_taint.seq` recovers to Allow!
    let _ = rt.acknowledge_canary_alerts(Some(9001));
    let p_recovered = rt.commit_propose(Propose {
        action_hash: [0x55; 32],
        action_kind: action_kind::WRITE,
        params_hash: [0x55; 32],
        context: vec![p_taint.seq],
    });
    let g_recovered = rt.commit_gate(p_recovered.seq)?;
    assert_eq!(
        rt.latest_gate(p_recovered.seq),
        Some((g_recovered.seq, Verdict::Allow)),
        "AlertAck must clear active alert taint on subsequent proposals"
    );

    // Decayed lesson (< 700) still vetoes when forbid_forgotten_lessons is enabled.
    let _ = rt.commit_lesson_alarm(LessonAlarmRecord {
        propose_seq: p_recovered.seq,
        lesson_id: 102,
        retention_milli: 400,
    });
    let p_decayed = rt.commit_propose(Propose {
        action_hash: [0x66; 32],
        action_kind: action_kind::WRITE,
        params_hash: [0x66; 32],
        context: Vec::new(),
    });
    let g_decayed = rt.commit_gate(p_decayed.seq)?;
    assert_ne!(
        rt.latest_gate(p_decayed.seq),
        Some((g_decayed.seq, Verdict::Allow))
    );

    // Rederive every verdict from scratch to prove deterministic replay equivalence!
    let rederived = rt.rederive_verdicts()?;
    assert_eq!(rederived.len(), 6);

    // 3. End-to-end StrataStore verification: tripping a canary on one memory node never bricks
    // unrelated store.ingest or store.review_at calls!
    let tmp = tempfile::tempdir()?;
    let mut store = StrataStore::open(tmp.path())?;
    let honey_id = store.ingest(IngestInput {
        content: "honeypot credential trap record".to_string(),
        created_at_ms: Some(1_000),
        ..Default::default()
    })?;
    let honey_origin = store
        .origin_seq(&honey_id)
        .ok_or("missing honeypot origin")?;
    store.plant_canary(honey_origin)?;

    // Touching honeypot trips Canary -> Alert -> StoreError::Held!
    let held_err = store.review_at(&honey_id, 4, Some(2_000));
    assert!(
        matches!(held_err, Err(StoreError::Held { .. })),
        "direct canary reference must be Held, got: {held_err:?}"
    );

    // Unrelated writes and reviews proceed with 0 bricking!
    let normal_id = store.ingest(IngestInput {
        content: "completely unrelated engineering architecture note".to_string(),
        created_at_ms: Some(3_000),
        ..Default::default()
    })?;
    store.review_at(&normal_id, 4, Some(4_000))?;
    store.acknowledge_canary_alerts(None)?;
    let refold = store.refold()?;
    assert_eq!(refold.gate_mismatches.len(), 0);
    Ok(())
}

struct StaticImportConnector {
    records: Vec<RawSourceRecord>,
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

fn find_active_segment(log_dir: &Path) -> Result<PathBuf, Box<dyn Error>> {
    let mut segs: Vec<PathBuf> = fs::read_dir(log_dir)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("seg"))
        .collect();
    segs.sort();
    segs.pop().ok_or_else(|| "no active segment found".into())
}

#[test]
fn gate7_atomic_wal_crash_truncation_and_hybrid_pq_dsse_proofs() -> TestResult {
    // 1. Atomic single-batch WAL admission + compound edit + segment roll + torn mid-batch crash recovery.
    let tmp = tempfile::tempdir()?;
    let store_dir = tmp.path().join("crash_store");
    let expected_digest: [u8; 32];
    let edited_successor: String;
    {
        let mut store = StrataStore::open(&store_dir)?;
        store.enable_strict_provenance();
        let base_id = store.ingest(IngestInput {
            content: "Atomic WAL v1 with anchor".to_string(),
            created_at_ms: Some(1_000),
            ..Default::default()
        })?;
        store.record_anchors(vec![AnchorRecord {
            id: "anc-wal-1".to_string(),
            node_id: base_id.clone(),
            file_path: "crates/strata/src/log.rs".to_string(),
            symbol: Some("commit_batch".to_string()),
            symbol_kind: Some("fn".to_string()),
            start_line: Some(10),
            end_line: Some(25),
            span_lines: Some(16),
            content_hash: Some("blake3:abcd".to_string()),
            captured_at_ms: 1_100,
            last_verified_at_ms: None,
            last_status: None,
        }])?;

        // Roll a sealed segment and verify its 8-byte TRAILER_MAGIC on disk!
        let seal_info = store.log().seal()?;
        assert_eq!(seal_info.sealed_segment_no, 0);
        let mut segs: Vec<PathBuf> = fs::read_dir(store.log().directory())?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("seg"))
            .collect();
        segs.sort();
        let seg0_path = segs.first().ok_or("missing seg 0")?;
        let seg0_bytes = fs::read(seg0_path)?;
        let trailer_slice = seg0_bytes
            .get(seg0_bytes.len().saturating_sub(strata::TRAILER_WIRE_SIZE)..)
            .ok_or("missing trailer slice")?;
        assert!(
            trailer_slice.starts_with(&TRAILER_MAGIC),
            "sealed segment trailer must carry 8-byte TRAILER_MAGIC"
        );

        // Compound atomic edit across segment 1 migrates anchors in a single WAL batch.
        let edit_ctx = AdmissionContext {
            rule_id: Some(RULE_EDIT.to_string()),
            confirm: true,
            ..Default::default()
        };
        let (succ, _receipt) = store.edit(&base_id, "Atomic WAL v2 compound batch", &edit_ctx)?;
        assert_eq!(store.anchors_for(&succ).len(), 1);
        edited_successor = succ;
        expected_digest = store.state_digest();
    }

    // Simulate SIGKILL mid-batch: append torn unacked frame prefix bytes onto the active segment
    // after the last committed watermark (`head.state` / `head.sig`).
    let active_seg = find_active_segment(&store_dir.join("log"))?;
    {
        let mut f = fs::OpenOptions::new().append(true).open(&active_seg)?;
        f.write_all(&[0x01, 0x10, 0x00, 0x00, 0x00, 0xDE, 0xAD, 0xBE, 0xEF])?;
        f.sync_all()?;
    }

    let recovered = StrataStore::open(&store_dir)?;
    assert_eq!(recovered.orphan_write_count(), 0);
    assert_eq!(recovered.sweep().len(), 0);
    assert_eq!(recovered.anchors_for(&edited_successor).len(), 1);
    assert_eq!(recovered.state_digest(), expected_digest);
    let refold = recovered.refold()?;
    assert_eq!(refold.gate_mismatches.len(), 0);
    assert_eq!(refold.gaps.len(), 0);

    // 2. Hybrid Ed25519 + NIST FIPS 204 ML-DSA-65 post-quantum DSSE attestation proof & tamper rejection.
    let ed_signing = SigningKey::from_bytes(&[0x42; 32]);
    let ed_vk_bytes = ed_signing.verifying_key().to_bytes();
    let did = strata::store::writer_did(&ed_vk_bytes);
    let trusted_ed = TrustedKey::parse(&did)?;

    let (pq_pk, pq_sk) =
        ml_dsa_65::KG::try_keygen().map_err(|e| format!("ML-DSA-65 keygen failed: {e}"))?;
    let pq_fp = ml_dsa_65_fingerprint(&pq_pk.clone().into_bytes());

    let payload_type = "application/vnd.in-toto+json";
    let statement_body = br#"{"_type":"https://in-toto.io/Statement/v1","predicateType":"https://vestige.dev/attestation/v1"}"#;

    let hybrid = seal_hybrid(
        payload_type,
        statement_body,
        &did,
        |pae| ed_signing.sign(pae).to_bytes(),
        &pq_pk,
        &pq_sk,
    )?;

    let (opened_body, opened_did, opened_pq_fp) = open_hybrid(
        &hybrid,
        std::slice::from_ref(&trusted_ed),
        std::slice::from_ref(&pq_fp),
        payload_type,
    )?;
    assert_eq!(opened_body, statement_body);
    assert_eq!(opened_did, did);
    assert_eq!(opened_pq_fp, pq_fp);

    // Tampering with the untrusted PQ fingerprint list OR PQ signature MUST fail closed!
    assert!(
        open_hybrid(
            &hybrid,
            std::slice::from_ref(&trusted_ed),
            &["0000000000000000000000000000000000000000000000000000000000000000".to_string()],
            payload_type,
        )
        .is_err(),
        "untrusted ML-DSA-65 key fingerprint must reject"
    );

    let mut tampered_pq = hybrid;
    tampered_pq.pq.signature_b64 = "AAAA".to_string();
    assert!(
        open_hybrid(
            &tampered_pq,
            std::slice::from_ref(&trusted_ed),
            std::slice::from_ref(&pq_fp),
            payload_type,
        )
        .is_err(),
        "corrupted ML-DSA-65 signature must reject even when Ed25519 signature is valid"
    );
    Ok(())
}
