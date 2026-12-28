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

#[path = "atomic_admission_crash_and_crypto_dst/bloom_and_forget.rs"]
mod bloom_and_forget;
#[path = "atomic_admission_crash_and_crypto_dst/importer_and_supersede.rs"]
mod importer_and_supersede;
#[path = "atomic_admission_crash_and_crypto_dst/wal_truncation.rs"]
mod wal_truncation;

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
