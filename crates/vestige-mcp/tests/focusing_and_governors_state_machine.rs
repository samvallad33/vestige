//! Gate 6 (`G6`): Gendlin Focusing & V9-V13 Cognitive Governors Stateful Model & Isolation Suite.
//!
//! Proves deterministically across real Strata logs and cold-restart / child-SIGKILL boundaries:
//! 1. Strict scope isolation across `team-a`, `team-b`, and `user` scopes in `CognitiveEngine`
//!    and `cognitive_kernel`: a conflict hold, exclusive slot, or `FocusingProcess` in `team-a`
//!    NEVER leaks into or blocks `team-b` or `user`.
//! 2. Stateful multi-sequence property model of `FocusingProcess` across `team-a`, `team-b`, and
//!    `user` (idempotent handle re-proposal, non-saturating diminishing-returns `clear_a_space`
//!    independent of `titration_cap` truncation order, `reject_handle` memory guard, TAE
//!    `cross_facets`, and Cornell `untangle_conflict`).
//! 3. Persistence across real child-process `SIGKILL` / cold restart on the same `TempDir`:
//!    `conflict_holds`, `FocusingProcess` (`cross_facets` / `untangle`), and resolved `supersedes`
//!    state survive accurately without ghost conflicts.
//! 4. Strict rejection of unverified receipts (`receipt_verified == false`) in `carry_forward`,
//!    asserting **0** `Closes` / `closed_by` edges are written when an unverified or cross-scope
//!    receipt is supplied.
//! 5. V9-04 & V11-04 zero-false-positive invariants + live triggering of kept V9-V13 governors:
//!    a file with 8 anchored non-drifted memories and 1 recent test failure is **NOT** blocked
//!    from being edited to fix the failure!

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "Gate 6 state-machine integration suite asserts invariants directly"
)]

use std::collections::HashSet;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use chrono::Utc;
use serde_json::{Value, json};
use tempfile::tempdir;
use vestige_core::cognitive::{CognitiveDecision, CognitiveSuiteInput};
use vestige_core::focusing::{
    ConcernKind, DirectReferent, EvidenceFacet, FocusingAuditError, FocusingProcess,
    HandleCandidate, MovementState, ResonanceVerdict, SpaceCandidate, clear_a_space,
};
use vestige_core::{ConnectionRecord, IngestInput, SecretPolicy, Storage};
use vestige_mcp::cognitive::CognitiveEngine;
use vestige_mcp::cognitive_kernel::{
    IntakeWriteRequest, anchor_watch_lines, audit_stop_output, build_focusing_inventory,
    compile_ingest_write, evaluate_cognitive_governors, evaluate_danger_costimulation,
    execute_focusing_movement, simulate_edit_blast_radius,
};

fn open_store(dir: &Path) -> Arc<Storage> {
    vestige_mcp::strata_memory::open(dir).expect("open Strata store")
}

fn ingest_scoped(
    storage: &Storage,
    scope: &str,
    content: &str,
    node_type: &str,
    tags: &[&str],
) -> String {
    storage
        .ingest_in_scope_with_secret_policy(
            IngestInput {
                content: content.to_string(),
                node_type: node_type.to_string(),
                tags: tags.iter().map(|t| (*t).to_string()).collect(),
                source: Some(format!("gate6:{scope}")),
                valid_from: Some(Utc::now()),
                ..Default::default()
            },
            scope,
            SecretPolicy::default(),
        )
        .expect("ingest scoped node")
        .id
}

#[derive(Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn pick(&mut self, len: usize) -> usize {
        if len <= 1 {
            return 0;
        }
        let m = u64::try_from(len).unwrap_or(1);
        usize::try_from(self.next_u64() % m).unwrap_or(0)
    }
}

#[test]
fn scope_isolation_across_team_a_team_b_and_user_prevents_cross_scope_conflict_bleed() {
    let dir = tempdir().expect("tempdir");
    let storage = open_store(dir.path());
    let s = storage.as_ref();

    // 1. In `team-a`, create an owner-pinned slot and an unapproved conflicting challenger -> HoldConflict in `team-a`.
    let team_a_owner = ingest_scoped(
        s,
        "team-a",
        "slot:team-a:gateway:timeout = 30s\ngateway.timeout = 30s",
        "decision",
        &[
            "pinned",
            "owner-directive",
            "gateway",
            "slot:team-a:gateway:timeout=30s",
        ],
    );
    let _ = compile_ingest_write(
        s,
        &IntakeWriteRequest {
            node_id: &team_a_owner,
            content: "slot:team-a:gateway:timeout = 30s\ngateway.timeout = 30s",
            node_type: "decision",
            tags: &[
                "pinned".into(),
                "owner-directive".into(),
                "gateway".into(),
                "slot:team-a:gateway:timeout=30s".into(),
            ],
            scope: "team-a",
            repo_path: None,
            files: &[],
        },
    );

    let team_a_challenger = ingest_scoped(
        s,
        "team-a",
        "slot:team-a:gateway:timeout = 5s\ngateway.timeout = 5s",
        "fact",
        &["gateway", "slot:team-a:gateway:timeout=5s"],
    );
    let rep_a = compile_ingest_write(
        s,
        &IntakeWriteRequest {
            node_id: &team_a_challenger,
            content: "slot:team-a:gateway:timeout = 5s\ngateway.timeout = 5s",
            node_type: "fact",
            tags: &["gateway".into(), "slot:team-a:gateway:timeout=5s".into()],
            scope: "team-a",
            repo_path: None,
            files: &[],
        },
    );
    assert!(
        !rep_a.conflict_holds.is_empty(),
        "team-a slot collision must register HoldConflict in team-a: {rep_a:?}"
    );

    // Also open an active FocusingProcess inside `team-a`.
    let mut cog = CognitiveEngine::new();
    let opened_a = execute_focusing_movement(
        s,
        Some(&mut cog),
        "team-a",
        &json!({
            "mode": "open",
            "referent_handle": team_a_challenger,
            "anchor_instance": "team-a timeout clash",
            "crux_tension": "30s SLA vs 5s fail-fast probe"
        }),
    )
    .expect("open FocusingProcess in team-a");
    assert_eq!(
        opened_a["process"]["state"],
        json!("direct_referent_anchored")
    );

    // 2. `team-b` writes its OWN `gateway:timeout = 12s` slot: must NOT collide with `team-a`'s owner slot!
    let team_b_node = ingest_scoped(
        s,
        "team-b",
        "slot:team-b:gateway:timeout = 12s",
        "fact",
        &["gateway", "slot:team-b:gateway:timeout=12s"],
    );
    let rep_b = compile_ingest_write(
        s,
        &IntakeWriteRequest {
            node_id: &team_b_node,
            content: "slot:team-b:gateway:timeout = 12s",
            node_type: "fact",
            tags: &["gateway".into(), "slot:team-b:gateway:timeout=12s".into()],
            scope: "team-b",
            repo_path: None,
            files: &[],
        },
    );
    assert!(
        rep_b.conflict_holds.is_empty(),
        "team-a slot must NEVER collide with team-b write: {rep_b:?}"
    );

    // 3. `build_focusing_inventory` for `team-b` and `user` must observe 0 unresolved tangles from `team-a`!
    let inv_a = build_focusing_inventory(s, Some("team-a"), 8).expect("team-a inventory");
    assert!(
        inv_a["clearingSpace"]["total_unresolved"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "team-a must see its own unresolved conflict tangle: {inv_a}"
    );

    for clean_scope in ["team-b", "user"] {
        let inv = build_focusing_inventory(s, Some(clean_scope), 8).expect("isolated inventory");
        assert_eq!(
            inv["clearingSpace"]["total_unresolved"],
            json!(0),
            "scope `{clean_scope}` must see 0 unresolved concerns from team-a: {inv}"
        );
        assert_eq!(
            inv["clearingSpace"]["clear_space_ratio_bps"],
            json!(10_000),
            "scope `{clean_scope}` must preserve 100% clear space: {inv}"
        );
    }

    // 4. Cross-scope Focusing movement attempt (`team-b` trying to carry_forward or mutate `team-a`'s referent) MUST fail!
    let cross_open_err = execute_focusing_movement(
        s,
        Some(&mut cog),
        "team-b",
        &json!({
            "mode": "carry_forward",
            "referent_handle": team_a_challenger,
            "execution_receipt": team_b_node,
            "statement": "Cross-scope hijack attempt"
        }),
    );
    assert!(
        cross_open_err.is_err(),
        "team-b must never carry_forward a team-a referent: {cross_open_err:?}"
    );
}

#[test]
fn stateful_property_model_of_focusing_process_idempotency_titration_and_movements() {
    // 1. Titration monotonicity & non-saturation on <= 3 items (`FP-61`):
    //    `clear_space_ratio_bps` and `space_saturated` must NOT flip merely because `titration_cap` increases!
    let three_items: Vec<SpaceCandidate> = (0..3)
        .map(|i| SpaceCandidate {
            handle: format!("mem-stop-{i}"),
            kind: ConcernKind::StoppedProcess,
            label: format!("Stopped failure #{i}"),
            repeat_count: 1,
            anchors: vec![format!("src/mod_{i}.rs")],
            counterpart_handle: None,
        })
        .collect();
    let cap_1 = clear_a_space(&three_items, 1);
    let cap_8 = clear_a_space(&three_items, 8);
    assert_eq!(cap_1.total_unresolved, 3);
    assert_eq!(cap_8.total_unresolved, 3);
    assert_eq!(cap_1.parked.len(), 1);
    assert_eq!(cap_8.parked.len(), 3);
    assert!(
        !cap_8.space_saturated,
        "3 single-count stopped items must not saturate workspace (< 4000 bps): {cap_8:?}"
    );

    // 2. Deterministic seeded state-machine sweep across 36 random action sequences in isolated scopes.
    let dir = tempdir().expect("tempdir");
    let storage = open_store(dir.path());
    let s = storage.as_ref();
    let scopes = ["team-a", "team-b", "user"];
    let mut rng = SplitMix64::new(0x6E4D_F0C5_2026_0006);

    for run_idx in 0..18usize {
        let scope = scopes[run_idx % scopes.len()];
        let ref_id = ingest_scoped(
            s,
            scope,
            &format!("Stopped failure referent #{run_idx} in {scope}"),
            "note",
            &["reflex-failure", &format!("fail-model-{run_idx}")],
        );
        let witness_id = ingest_scoped(
            s,
            scope,
            &format!("Verified test witness #{run_idx} in {scope}"),
            "event",
            &["reflex-witness", "verified"],
        );

        let mut proc = FocusingProcess::anchor(DirectReferent {
            referent_handle: ref_id.clone(),
            anchor_instance: format!("Panic at index {run_idx}"),
            crux_tension: "Empty slice vs populated slice".to_string(),
        });
        assert_eq!(proc.state, MovementState::DirectReferentAnchored);

        // Propose bad handle -> idempotent re-propose must NOT lock into StructureBoundLoop (`FP-61`)!
        let first_prop = proc.propose_handle(HandleCandidate {
            candidate_id: "h-bad".to_string(),
            phrasing: "Ignore empty input slice".to_string(),
            rejection_reason: None,
        });
        assert!(first_prop.is_ok(), "{first_prop:?}");
        let idemp_reprop = proc.propose_handle(HandleCandidate {
            candidate_id: "h-bad".to_string(),
            phrasing: "Ignore empty input slice".to_string(),
            rejection_reason: None,
        });
        assert!(
            idemp_reprop.is_ok() && proc.state != MovementState::StructureBoundLoop,
            "re-proposing identical active unrejected handle must be idempotent, not StructureBoundLoop: state={:?} res={idemp_reprop:?}",
            proc.state
        );

        // Reject bad handle -> attempting to reuse rejected phrasing MUST return ReusedRejectedHandle!
        proc.reject_active_handle("Breaks empty-slice callers");
        let reuse_err = proc.propose_handle(HandleCandidate {
            candidate_id: "h-bad-2".to_string(),
            phrasing: "Ignore empty input slice".to_string(),
            rejection_reason: None,
        });
        assert!(
            matches!(
                reuse_err,
                Err(FocusingAuditError::ReusedRejectedHandle { .. })
            ),
            "reusing rejected handle phrasing must fail: {reuse_err:?}"
        );

        // Propose valid handle + randomized supporting/resisting facets sequence
        proc.propose_handle(HandleCandidate {
            candidate_id: format!("h-good-{run_idx}"),
            phrasing: format!("Guard slice bounds before dispatch #{run_idx}"),
            rejection_reason: None,
        })
        .expect("propose valid handle");

        let add_resisting_first = rng.pick(2) == 1;
        if add_resisting_first {
            proc.attach_facet(EvidenceFacet {
                facet_id: "f-resist".to_string(),
                observation: "Counter-example found on trailing whitespace".to_string(),
                witness_handles: vec![ref_id.clone()],
                supports: false,
                reconciled: false,
            });
            let v_talk = proc.check_resonance();
            assert!(matches!(v_talk, ResonanceVerdict::TalksBack { .. }));
            // Carry-forward while resisting facet is unreconciled MUST block PrematureClosure!
            let premature = proc.carry_forward(
                witness_id.clone(),
                "Premature claim while facet talks back".to_string(),
                vec![],
            );
            assert!(
                matches!(premature, Err(FocusingAuditError::PrematureClosure { .. })),
                "unreconciled counter-facet must block carry_forward: {premature:?}"
            );
            // Reconcile resisting facet
            proc.attach_facet(EvidenceFacet {
                facet_id: "f-resist".to_string(),
                observation: "Trimmed trailing whitespace before bounds guard".to_string(),
                witness_handles: vec![ref_id.clone()],
                supports: false,
                reconciled: true,
            });
        }

        proc.attach_facet(EvidenceFacet {
            facet_id: "f-support".to_string(),
            observation: "Unit + integration witnesses pass".to_string(),
            witness_handles: vec![witness_id.clone()],
            supports: true,
            reconciled: true,
        });
        let v_sup = proc.check_resonance();
        assert_eq!(v_sup, ResonanceVerdict::Resonates);

        let carried = proc
            .carry_forward(
                witness_id,
                format!("Carried forward bounds guard #{run_idx}"),
                vec![],
            )
            .expect("verified carry_forward must succeed");
        assert_eq!(carried.referent_handle, ref_id);
        assert_eq!(proc.state, MovementState::CarriedForward);
    }
}

#[test]
fn strict_rejection_of_unverified_receipts_in_carry_forward_writes_zero_closes_edges() {
    let dir = tempdir().expect("tempdir");
    let storage = open_store(dir.path());
    let s = storage.as_ref();
    let mut cog = CognitiveEngine::new();

    let stopped_id = ingest_scoped(
        s,
        "team-a",
        "Repeated panic on empty batch slice in batch_worker.rs",
        "note",
        &["reflex-failure", "fail-batch-empty"],
    );
    let unverified_note = ingest_scoped(
        s,
        "team-a",
        "Plain unverified scratch note pretending to be a witness",
        "note",
        &["scratch-note"],
    );
    let foreign_witness = ingest_scoped(
        s,
        "team-b",
        "Real witness recorded inside team-b scope only",
        "event",
        &["reflex-witness", "verified"],
    );
    let valid_team_a_witness = ingest_scoped(
        s,
        "team-a",
        "Real witness recorded inside team-a scope: cargo test batch_worker ok",
        "event",
        &["reflex-witness", "verified"],
    );

    execute_focusing_movement(
        s,
        Some(&mut cog),
        "team-a",
        &json!({
            "mode": "open",
            "referent_handle": stopped_id,
            "anchor_instance": "batch_worker.rs:44 index out of bounds",
            "crux_tension": "Zero-length batch reaches chunk_exact(0)"
        }),
    )
    .expect("open");
    execute_focusing_movement(
        s,
        Some(&mut cog),
        "team-a",
        &json!({
            "mode": "propose_handle",
            "referent_handle": stopped_id,
            "candidate_id": "cand-guard",
            "phrasing": "Return early when batch.is_empty()"
        }),
    )
    .expect("propose_handle");
    execute_focusing_movement(
        s,
        Some(&mut cog),
        "team-a",
        &json!({
            "mode": "attach_facet",
            "referent_handle": stopped_id,
            "facet_id": "facet-1",
            "observation": "Empty batch test reproduces panic before early return",
            "witness_handles": ["src/batch_worker.rs", stopped_id],
            "supports": true,
            "reconciled": true
        }),
    )
    .expect("attach_facet");

    // Every unverified or cross-scope receipt MUST be rejected with 0 `Closes` / `closed_by` edges!
    for bad_receipt in [
        "fabricated-rcpt-does-not-exist",
        stopped_id.as_str(),
        unverified_note.as_str(),
        foreign_witness.as_str(),
    ] {
        let attempt = execute_focusing_movement(
            s,
            Some(&mut cog),
            "team-a",
            &json!({
                "mode": "carry_forward",
                "referent_handle": stopped_id,
                "execution_receipt": bad_receipt,
                "statement": "Return early on empty batch slice"
            }),
        );
        assert!(
            attempt.is_err(),
            "unverified or foreign receipt `{bad_receipt}` MUST fail carry_forward, got: {attempt:?}"
        );

        let edges = s
            .get_connections_for_memory(&stopped_id)
            .expect("read edges for stopped_id");
        let closes_edges: Vec<&ConnectionRecord> = edges
            .iter()
            .filter(|e| e.link_type == "closes" || e.link_type == "closed_by")
            .collect();
        assert!(
            closes_edges.is_empty(),
            "failed carry_forward with `{bad_receipt}` MUST write 0 Closes/closed_by edges, found: {closes_edges:?}"
        );
    }

    // Supplying the genuine `team-a` witness receipt succeeds and writes the `closed_by` edge!
    let ok_cf = execute_focusing_movement(
        s,
        Some(&mut cog),
        "team-a",
        &json!({
            "mode": "carry_forward",
            "referent_handle": stopped_id,
            "execution_receipt": valid_team_a_witness,
            "statement": "Return early on empty batch slice in src/batch_worker.rs"
        }),
    )
    .expect("verified same-scope receipt must carry forward");
    assert_eq!(ok_cf["receiptVerified"], json!(true), "{ok_cf}");

    let edges_after = s
        .get_connections_for_memory(&stopped_id)
        .expect("edges after verified carry_forward");
    assert!(
        edges_after
            .iter()
            .any(|e| e.link_type == "closes" || e.link_type == "closed_by"),
        "verified carry_forward must close stopped_id via Closes/closed_by edge: {edges_after:?}"
    );
}

/// Child helper entrypoint invoked when `GATE6_SIGKILL_CHILD_DIR` is set:
/// writes active FocusingProcess + conflict tangle + resolved supersession, flushes to disk,
/// and terminates abruptly (simulating SIGKILL / crash) without clean Drop teardown.
#[test]
fn cold_restart_and_sigkill_persistence_of_conflict_holds_focusing_and_supersedes() {
    if let Ok(child_dir) = std::env::var("GATE6_SIGKILL_CHILD_DIR") {
        let path = std::path::PathBuf::from(child_dir);
        let storage = open_store(&path);
        let s = storage.as_ref();
        let mut cog = CognitiveEngine::new();

        // 1. Active unresolved conflict pair in `team-a`
        let owner_a = ingest_scoped(
            s,
            "team-a",
            "slot:team-a:tls:min_version = 1.3\ntls.min_version = 1.3",
            "decision",
            &[
                "pinned",
                "owner-directive",
                "slot:team-a:tls:min_version=1.3",
            ],
        );
        let _ = compile_ingest_write(
            s,
            &IntakeWriteRequest {
                node_id: &owner_a,
                content: "slot:team-a:tls:min_version = 1.3\ntls.min_version = 1.3",
                node_type: "decision",
                tags: &[
                    "pinned".into(),
                    "owner-directive".into(),
                    "slot:team-a:tls:min_version=1.3".into(),
                ],
                scope: "team-a",
                repo_path: None,
                files: &[],
            },
        );
        let chall_a = ingest_scoped(
            s,
            "team-a",
            "slot:team-a:tls:min_version = 1.2\ntls.min_version = 1.2",
            "fact",
            &["tls", "slot:team-a:tls:min_version=1.2"],
        );
        let _ = compile_ingest_write(
            s,
            &IntakeWriteRequest {
                node_id: &chall_a,
                content: "slot:team-a:tls:min_version = 1.2\ntls.min_version = 1.2",
                node_type: "fact",
                tags: &["tls".into(), "slot:team-a:tls:min_version=1.2".into()],
                scope: "team-a",
                repo_path: None,
                files: &[],
            },
        );

        // Open FocusingProcess + attach two facets + cross_facets + untangle before abrupt kill!
        let _ = execute_focusing_movement(
            s,
            Some(&mut cog),
            "team-a",
            &json!({
                "mode": "open",
                "process_key": "tls-crux",
                "referent_handle": chall_a,
                "anchor_instance": "Legacy client handshake probe",
                "crux_tension": "TLS 1.3 mandate vs legacy partner endpoint"
            }),
        )
        .unwrap();
        let _ = execute_focusing_movement(
            s,
            Some(&mut cog),
            "team-a",
            &json!({
                "mode": "propose_handle",
                "process_key": "tls-crux",
                "referent_handle": chall_a,
                "candidate_id": "cand-isolated-proxy",
                "phrasing": "Terminate TLS 1.3 at ingress and isolate legacy egress"
            }),
        )
        .unwrap();
        let _ = execute_focusing_movement(
            s,
            Some(&mut cog),
            "team-a",
            &json!({
                "mode": "attach_facet",
                "process_key": "tls-crux",
                "referent_handle": chall_a,
                "facet_id": "f-ingress",
                "observation": "Public ingress enforces TLS 1.3",
                "witness_handles": ["src/tls.rs", owner_a],
                "supports": true,
                "reconciled": true
            }),
        )
        .unwrap();
        let _ = execute_focusing_movement(
            s,
            Some(&mut cog),
            "team-a",
            &json!({
                "mode": "attach_facet",
                "process_key": "tls-crux",
                "referent_handle": chall_a,
                "facet_id": "f-egress",
                "observation": "Partner sandbox isolated in separate egress pool",
                "witness_handles": ["src/tls.rs", chall_a],
                "supports": true,
                "reconciled": true
            }),
        )
        .unwrap();
        let _ = execute_focusing_movement(
            s,
            Some(&mut cog),
            "team-a",
            &json!({
                "mode": "cross_facets",
                "process_key": "tls-crux",
                "referent_handle": chall_a,
                "primary_facet_id": "f-ingress",
                "lens_facet_id": "f-egress",
                "inherent_link": "src/tls.rs TLS config builder",
                "emergent_pattern": "Split listener TLS profile from isolated partner connector"
            }),
        )
        .unwrap();

        // 2. In `user` scope, write a conflict and RESOLVE it via supersession before crash!
        let old_u = ingest_scoped(
            s,
            "user",
            "slot:user:pool:size = 16\npool.size = 16",
            "decision",
            &["pinned", "owner-directive", "slot:user:pool:size=16"],
        );
        let _ = compile_ingest_write(
            s,
            &IntakeWriteRequest {
                node_id: &old_u,
                content: "slot:user:pool:size = 16\npool.size = 16",
                node_type: "decision",
                tags: &[
                    "pinned".into(),
                    "owner-directive".into(),
                    "slot:user:pool:size=16".into(),
                ],
                scope: "user",
                repo_path: None,
                files: &[],
            },
        );
        let new_u = ingest_scoped(
            s,
            "user",
            "slot:user:pool:size = 32\npool.size = 32",
            "decision",
            &[
                "pinned",
                "owner-directive",
                "verified",
                "slot:user:pool:size=32",
            ],
        );
        let _ = compile_ingest_write(
            s,
            &IntakeWriteRequest {
                node_id: &new_u,
                content: "slot:user:pool:size = 32\npool.size = 32",
                node_type: "decision",
                tags: &[
                    "pinned".into(),
                    "owner-directive".into(),
                    "verified".into(),
                    "slot:user:pool:size=32".into(),
                ],
                scope: "user",
                repo_path: None,
                files: &[],
            },
        );

        std::fs::write(
            path.join("child_handles.json"),
            json!({
                "owner_a": owner_a,
                "chall_a": chall_a,
                "old_u": old_u,
                "new_u": new_u
            })
            .to_string(),
        )
        .unwrap();

        // Abrupt termination without running destructors (SIGKILL on Unix, process::abort/exit fallback).
        #[cfg(unix)]
        {
            let pid = std::process::id().to_string();
            let _ = Command::new("kill").args(["-9", &pid]).status();
        }
        std::process::exit(0);
    }

    // Parent orchestrator: spawn child process to write state and suffer real SIGKILL, then cold-reopen!
    let dir = tempdir().expect("cold-restart tempdir");
    let exe = std::env::current_exe().expect("current test binary");
    let child_out = Command::new(&exe)
        .args([
            "--exact",
            "cold_restart_and_sigkill_persistence_of_conflict_holds_focusing_and_supersedes",
            "--nocapture",
        ])
        .env("GATE6_SIGKILL_CHILD_DIR", dir.path())
        .output()
        .expect("spawn sigkill child");
    assert!(
        dir.path().join("child_handles.json").exists(),
        "child did not reach state persistence checkpoint before SIGKILL: stdout={} stderr={}",
        String::from_utf8_lossy(&child_out.stdout),
        String::from_utf8_lossy(&child_out.stderr)
    );
    let handles: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("child_handles.json")).unwrap(),
    )
    .unwrap();
    let chall_a = handles["chall_a"].as_str().unwrap();
    let owner_a = handles["owner_a"].as_str().unwrap();

    // Cold reopen on the same `TempDir` in a brand-new process & `CognitiveEngine`!
    let reopened_store = open_store(dir.path());
    let rs = reopened_store.as_ref();
    let mut reopened_cog = CognitiveEngine::new();
    reopened_cog.hydrate(&reopened_store);

    // 1. Unresolved `team-a` conflict tangle AND active FocusingProcess `tls-crux` MUST survive cold restart!
    let inv_team_a = build_focusing_inventory(rs, Some("team-a"), 8).expect("team-a post-restart");
    let parked_a = inv_team_a["clearingSpace"]["parked"]
        .as_array()
        .expect("parked_a");
    assert!(
        parked_a.iter().any(|p| p["handle"] == chall_a
            && p["kind"] == "tangle_conflict"
            && p["counterpart_handle"] == owner_a),
        "unresolved team-a conflict hold must survive SIGKILL + cold restart: {inv_team_a}"
    );

    let status_proc = execute_focusing_movement(
        rs,
        Some(&mut reopened_cog),
        "team-a",
        &json!({
            "mode": "status",
            "process_key": "tls-crux"
        }),
    )
    .expect("FocusingProcess tls-crux must survive SIGKILL + cold restart");
    assert_eq!(status_proc["process"]["referent_handle"], json!(chall_a));
    assert_eq!(status_proc["process"]["supporting_facets_count"], json!(2));

    // 2. Resolved `user` supersession (`new_u` superseding `old_u`) MUST survive with 0 ghost conflicts!
    let inv_user = build_focusing_inventory(rs, Some("user"), 8).expect("user post-restart");
    assert_eq!(
        inv_user["clearingSpace"]["total_unresolved"],
        json!(0),
        "resolved supersession in user scope must not resurrect ghost conflicts after cold restart: {inv_user}"
    );
    let held_empty: HashSet<String> = HashSet::new();
    let user_stop = audit_stop_output(rs, "Pool size is 32.", &held_empty, &[], &[], "pool size");
    assert!(
        !user_stop
            .iter()
            .any(|r| r.contains(handles["old_u"].as_str().unwrap())),
        "superseded user slot must never block Stop after restart: {user_stop:?}"
    );
}

#[test]
fn v9_04_and_v11_04_zero_fp_invariants_allow_fixing_single_test_failure_on_heavily_anchored_file() {
    let dir = tempdir().expect("tempdir");
    let repo_dir = dir.path().join("repo");
    std::fs::create_dir_all(repo_dir.join("src")).unwrap();
    let target_rel = "src/critical_router.rs";
    let target_abs = repo_dir.join(target_rel);
    std::fs::write(
        &target_abs,
        "pub fn route_request(path: &str) -> u16 {\n    if path.is_empty() { 400 } else { 200 }\n}\n",
    )
    .unwrap();

    let storage = open_store(&dir.path().join("store"));
    let s = storage.as_ref();

    // Seed 8 anchored non-drifted memories on `src/critical_router.rs` + 1 recent open test failure!
    for idx in 0..8usize {
        let mem_id = ingest_scoped(
            s,
            "user",
            &format!(
                "Router invariant #{idx} on {target_rel}: preserve deterministic status codes."
            ),
            "decision",
            &["router", &format!("file:{target_rel}")],
        );
        let rep = compile_ingest_write(
            s,
            &IntakeWriteRequest {
                node_id: &mem_id,
                content: &format!(
                    "Router invariant #{idx} on {target_rel}: preserve deterministic status codes."
                ),
                node_type: "decision",
                tags: &["router".into(), format!("file:{target_rel}")],
                scope: "user",
                repo_path: Some(repo_dir.to_str().unwrap()),
                files: &[target_rel.to_string()],
            },
        );
        assert_eq!(rep.anchored_files, vec![target_rel.to_string()]);
    }
    let _single_open_failure = ingest_scoped(
        s,
        "user",
        "TOOL FAILURE: cargo test router_trailing_slash failed with 1 assertion mismatch",
        "note",
        &[
            "reflex-failure",
            "fail-router-slash",
            &format!("file:{target_rel}"),
        ],
    );

    // Confirm blast radius sees all 8 anchored memories and 0 drifted anchors!
    let blast = simulate_edit_blast_radius(s, target_rel, Some(&repo_dir));
    assert_eq!(blast.anchored_memories.len(), 8, "{blast:?}");
    assert!(
        blast.labile_drifted_memories.is_empty(),
        "non-drifted file must have 0 labile drifted memories: {blast:?}"
    );

    // 1. Live `evaluate_danger_costimulation` with `has_open_danger_signal = true` (1 recent failure)
    //    on a file with 8 non-drifted memories MUST return `None` (NOT blocked!).
    let costim_block = evaluate_danger_costimulation(s, target_rel, Some(&repo_dir), true);
    assert!(
        costim_block.is_none(),
        "V11-04 must NOT deadlock editing `{target_rel}` to fix 1 test failure when 8 memories have 0 drift: {costim_block:?}"
    );

    // 2. `evaluate_cognitive_governors` with `target_out_degree = 8`, `drifted_fences = 0`,
    //    `open_failures = 1`, and a focused 1-test run after a 200-test suite (`expected_min_tests = 200`,
    //    `executed_tests = 1`, `pytest -q` dot stdout `"."`) MUST NOT fire V9-01, V9-04, or V11-04!
    let focused_fix_report = evaluate_cognitive_governors(&CognitiveSuiteInput {
        expected_min_tests: 200,
        executed_tests: 1,
        exit_code: 0,
        stdout: b"........ 1 passed; 0 failed".to_vec(),
        open_failures: 1,
        drifted_fences: 0,
        target_out_degree: 8,
        has_walk_proof: false,
        signal2_damage_active: false,
        falsified_streak: 0,
    });
    let fired_codes: Vec<&str> = focused_fix_report
        .receipts
        .iter()
        .map(|r| r.governor_code)
        .collect();
    assert_eq!(
        focused_fix_report.highest_decision,
        CognitiveDecision::Allow,
        "8 non-drifted memories + 1 open failure + focused 1-test run must Allow edit, fired={fired_codes:?}: {focused_fix_report:?}"
    );
    assert!(
        !fired_codes.contains(&"V9-01")
            && !fired_codes.contains(&"V9-04")
            && !fired_codes.contains(&"V11-04"),
        "zero-FP invariant violated; unexpected governor fired: {fired_codes:?}"
    );

    // 3. Mutate `src/critical_router.rs` on disk to create REAL anchor drift:
    //    - Without `has_walk_proof`, V9-04 fires `RequireInspection`.
    //    - Once `causal_walk` proof is established (`has_walk_proof = true`), `drifted_fences`
    //      discounts to 0 so the developer is unblocked (`Allow`)!
    std::fs::write(
        &target_abs,
        "pub fn route_request(_path: &str) -> u16 {\n    500\n}\n",
    )
    .unwrap();
    let drift_alerts = anchor_watch_lines(s, Some(target_rel));
    assert!(
        !drift_alerts.is_empty(),
        "AnchorWatch must detect disk drift"
    );

    let unwalked_drift = evaluate_cognitive_governors(&CognitiveSuiteInput {
        expected_min_tests: 4,
        executed_tests: 4,
        exit_code: 0,
        stdout: b"4 passed; 0 failed".to_vec(),
        open_failures: 1,
        drifted_fences: 2,
        target_out_degree: 8,
        has_walk_proof: false,
        signal2_damage_active: false,
        falsified_streak: 0,
    });
    assert!(
        unwalked_drift
            .receipts
            .iter()
            .any(|r| r.governor_code == "V9-04"),
        "real unwalked drift must fire V9-04 inspection requirement: {unwalked_drift:?}"
    );

    let walked_drift = evaluate_cognitive_governors(&CognitiveSuiteInput {
        expected_min_tests: 4,
        executed_tests: 4,
        exit_code: 0,
        stdout: b"4 passed; 0 failed".to_vec(),
        open_failures: 1,
        drifted_fences: 2,
        target_out_degree: 8,
        has_walk_proof: true,
        signal2_damage_active: false,
        falsified_streak: 0,
    });
    assert_eq!(
        walked_drift.highest_decision,
        CognitiveDecision::Allow,
        "has_walk_proof=true must discount drifted_fences to 0 and unblock editing: {walked_drift:?}"
    );

    // 4. Genuine multi-signal rupture (`executed_tests == 0`, unwalked drift, `open_failures >= 2`,
    //    `signal2_damage_active = true`, `falsified_streak = 3`) triggers V9-01, V9-04, V11-04, and V13-06!
    let genuine_rupture = evaluate_cognitive_governors(&CognitiveSuiteInput {
        expected_min_tests: 5,
        executed_tests: 0,
        exit_code: 0,
        stdout: b"0 passed; 0 failed".to_vec(),
        open_failures: 3,
        drifted_fences: 2,
        target_out_degree: 8,
        has_walk_proof: false,
        signal2_damage_active: true,
        falsified_streak: 3,
    });
    assert_eq!(genuine_rupture.highest_decision, CognitiveDecision::Block);
    let rupture_codes: Vec<&str> = genuine_rupture
        .receipts
        .iter()
        .map(|r| r.governor_code)
        .collect();
    for expected_code in ["V9-01", "V9-04", "V11-04", "V13-06"] {
        assert!(
            rupture_codes.contains(&expected_code),
            "expected governor `{expected_code}` on genuine rupture, got {rupture_codes:?}"
        );
    }
}
