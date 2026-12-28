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

#[path = "focusing_and_governors_state_machine/receipts_and_zero_fp.rs"]
mod receipts_and_zero_fp;
#[path = "focusing_and_governors_state_machine/scope_and_model.rs"]
mod scope_and_model;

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
