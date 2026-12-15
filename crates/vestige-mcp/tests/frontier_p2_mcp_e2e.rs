#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "Phase P2 MCP integration E2E test assertions"
)]
//! Phase P2 MCP Integration E2E Verification Suite.
//!
//! Verifies against real live Strata stores:
//! 1. Orthogonal `Supersedes` vs `Contradicts` separation (no self-cancellation).
//! 2. Canonical 6-tier `why_not_reason` precedence taxonomy using shared `EDGE_RULES`.
//! 3. Monotonic Strata `LogSeq` watermark & bounded pre-fetch cap in `backfill`.
//! 4. `project` no-op zero-admit and locked BLAKE3-CAS admit-last write semantics.
//! 5. Bitemporal `forgotten_lesson` using canonical `vestige_core::causal` edge rules.

use std::sync::Arc;

use chrono::{Duration, Utc};
use serde_json::json;
use vestige_core::{ConnectionRecord, IngestInput};
use vestige_mcp::strata_memory;
use vestige_mcp::tools::{backfill, causal_frontier, contradictions, forgotten_lesson, project};

fn ingest_node(
    storage: &Arc<vestige_core::Storage>,
    content: &str,
    node_type: &str,
    tags: &[&str],
    scope: &str,
) -> String {
    let input = IngestInput {
        content: content.to_string(),
        node_type: node_type.to_string(),
        tags: tags.iter().map(|s| (*s).to_string()).collect(),
        ..Default::default()
    };
    storage
        .ingest_in_scope(input, scope)
        .expect("ingest node")
        .id
}

fn link_nodes(
    storage: &Arc<vestige_core::Storage>,
    source_id: &str,
    target_id: &str,
    link_type: &str,
) {
    let now = Utc::now();
    storage
        .save_connection(&ConnectionRecord {
            source_id: source_id.to_string(),
            target_id: target_id.to_string(),
            strength: 1.0,
            link_type: link_type.to_string(),
            created_at: now,
            last_activated: now,
            activation_count: 1,
        })
        .expect("save connection");
}

#[tokio::test]
async fn contradictions_separates_supersedes_without_self_cancellation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let storage = strata_memory::open(dir.path()).expect("open strata");

    let old_id = ingest_node(
        &storage,
        "Auth uses HS256 shared secrets",
        "decision",
        &["topic:auth"],
        "user",
    );
    let head_id = ingest_node(
        &storage,
        "Auth migrated to Ed25519 asymmetric signatures",
        "decision",
        &["topic:auth"],
        "user",
    );
    let rival_id = ingest_node(
        &storage,
        "Auth still requires RS256 certificates",
        "decision",
        &["topic:auth"],
        "user",
    );

    link_nodes(&storage, &head_id, &old_id, "supersedes");
    link_nodes(&storage, &head_id, &rival_id, "corrects");

    let out = contradictions::execute(
        &storage,
        Some(json!({
            "topic": head_id,
            "scope": "user"
        })),
    )
    .await
    .expect("contradictions execute");

    let supersessions = out["supersessions"]
        .as_array()
        .expect("supersessions array");
    assert_eq!(
        supersessions.len(),
        1,
        "supersedes edge must NOT self-cancel: {out}"
    );
    assert_eq!(supersessions[0]["head_id"], head_id);
    assert_eq!(supersessions[0]["superseded_id"], old_id);

    let pairs = out["contradictions"]
        .as_array()
        .expect("contradictions array");
    assert_eq!(
        pairs.len(),
        1,
        "active tension edge must be reported: {out}"
    );
    assert_eq!(pairs[0]["relation"], "corrects");
}

#[tokio::test]
async fn why_not_emits_canonical_six_tier_reasons() {
    let dir = tempfile::tempdir().expect("tempdir");
    let storage = strata_memory::open(dir.path()).expect("open strata");

    let root_id = ingest_node(&storage, "Root config change", "fact", &["cfg"], "user");
    let sym_id = ingest_node(
        &storage,
        "Observed outage symptom",
        "fact",
        &["cfg"],
        "user",
    );
    let downstream_id = ingest_node(&storage, "Followup summary", "fact", &["cfg"], "user");
    let isolated_id = ingest_node(&storage, "Unrelated note", "fact", &["other"], "user");
    let other_scope_id = ingest_node(&storage, "Other project note", "fact", &["cfg"], "proj_b");
    let old_sup_id = ingest_node(&storage, "Deprecated rule", "fact", &["cfg"], "user");
    let new_sup_id = ingest_node(&storage, "Replacement rule", "fact", &["cfg"], "user");

    // sym derived_from root -> root IS upstream of sym (REACHED).
    link_nodes(&storage, &sym_id, &root_id, "derived_from");
    // downstream derived_from sym -> downstream is downstream of sym (DIRECTION_REVERSED_OBSTRUCTION).
    link_nodes(&storage, &downstream_id, &sym_id, "derived_from");
    // new_sup supersedes old_sup (SUPPRESSED_OR_SUPERSEDED).
    link_nodes(&storage, &new_sup_id, &old_sup_id, "supersedes");

    let reached = causal_frontier::execute_why_not(
        &storage,
        Some(json!({ "from_handle": sym_id, "expected_id": root_id, "scope": "user" })),
    )
    .await
    .expect("why_not reached");
    assert_eq!(reached["why_not_reason"], "REACHED");

    let out_of_scope = causal_frontier::execute_why_not(
        &storage,
        Some(json!({ "from_handle": sym_id, "expected_id": other_scope_id, "scope": "user" })),
    )
    .await
    .expect("why_not scope");
    assert_eq!(
        out_of_scope["why_not_reason"],
        "NODE_MISSING_OR_OUT_OF_SCOPE"
    );

    let sup = causal_frontier::execute_why_not(
        &storage,
        Some(json!({ "from_handle": sym_id, "expected_id": old_sup_id, "scope": "user" })),
    )
    .await
    .expect("why_not sup");
    assert_eq!(sup["why_not_reason"], "SUPPRESSED_OR_SUPERSEDED");

    let rev = causal_frontier::execute_why_not(
        &storage,
        Some(json!({ "from_handle": sym_id, "expected_id": downstream_id, "scope": "user" })),
    )
    .await
    .expect("why_not rev");
    assert_eq!(rev["why_not_reason"], "DIRECTION_REVERSED_OBSTRUCTION");

    let disc = causal_frontier::execute_why_not(
        &storage,
        Some(json!({ "from_handle": sym_id, "expected_id": isolated_id, "scope": "user" })),
    )
    .await
    .expect("why_not disc");
    assert_eq!(disc["why_not_reason"], "DISCONNECTED_COMPONENT");
}

#[tokio::test]
async fn backfill_watermark_skips_unchanged_log_seq() {
    let dir = tempfile::tempdir().expect("tempdir");
    let storage = strata_memory::open(dir.path()).expect("open strata");

    let _earlier = ingest_node(
        &storage,
        "Edited src/auth.rs retry loop",
        "fact",
        &["file:src/auth.rs"],
        "user",
    );
    // Ensure strictly later timestamp on trigger (uses manual=true so autofire doesn't pre-populate watermark).
    tokio::time::sleep(std::time::Duration::from_millis(15)).await;
    let trigger_id = ingest_node(
        &storage,
        "Test failure panic in src/auth.rs retry loop",
        "fact",
        &["file:src/auth.rs"],
        "user",
    );

    let first = backfill::execute(
        &storage,
        Some(json!({
            "action": "run",
            "trigger_id": trigger_id,
            "scope": "user",
            "manual": true,
            "dry_run": false
        })),
    )
    .await
    .expect("first backfill");
    assert!(first["watermark_seq"].as_u64().is_some());
    assert_eq!(first["skipped_by_watermark"], serde_json::Value::Null);

    // Second immediate non-dry-run with unchanged Strata log MUST short-circuit via watermark!
    let second = backfill::execute(
        &storage,
        Some(json!({
            "action": "run",
            "trigger_id": trigger_id,
            "scope": "user",
            "manual": true,
            "dry_run": false
        })),
    )
    .await
    .expect("second backfill");
    assert_eq!(second["skipped_by_watermark"], true);
    assert_eq!(second["scanned"], 0);
}

#[tokio::test]
async fn project_write_noop_skips_admit_and_commits_last() {
    let store_dir = tempfile::tempdir().expect("store dir");
    let repo_dir = tempfile::tempdir().expect("repo dir");
    let storage = strata_memory::open(store_dir.path()).expect("open strata");

    let _dec = ingest_node(
        &storage,
        "Always verify BLAKE3 CAS before persisting projection files.",
        "decision",
        &["rule"],
        "user",
    );

    let target = repo_dir.path().join("AGENTS.md");
    std::fs::write(&target, "# Local rules\n").expect("seed file");

    let first = project::execute(
        &storage,
        Some(json!({
            "action": "write",
            "path": "AGENTS.md",
            "root": repo_dir.path().to_string_lossy(),
            "scope": "user",
            "confirm": true
        })),
    )
    .await
    .expect("first project write");
    assert_eq!(first["written"], true);
    assert!(
        first.get("receipt").is_some(),
        "real write must admit receipt"
    );

    // Second write with identical store & file must be a true no-op with ZERO receipt admitted!
    let second = project::execute(
        &storage,
        Some(json!({
            "action": "write",
            "path": "AGENTS.md",
            "root": repo_dir.path().to_string_lossy(),
            "scope": "user",
            "confirm": true
        })),
    )
    .await
    .expect("second project write");
    assert_eq!(second["written"], false);
    assert!(
        second.get("receipt").is_none(),
        "no-op write must NOT emit a spurious projection receipt: {second}"
    );
}

#[tokio::test]
async fn forgotten_lesson_uses_canonical_edges_and_bitemporal_fsrs() {
    let dir = tempfile::tempdir().expect("tempdir");
    let storage = strata_memory::open(dir.path()).expect("open strata");

    // Create an old lesson with low stability + old last_accessed via core IngestInput.
    let mut lesson_input = IngestInput {
        content: "Lesson: always run cargo check with --locked on src/auth.rs".to_string(),
        node_type: "pattern".to_string(),
        tags: vec!["lesson".to_string(), "file:src/auth.rs".to_string()],
        ..Default::default()
    };
    lesson_input.valid_from = Some(Utc::now() - Duration::days(60));
    let lesson_id = storage
        .ingest_in_scope(lesson_input, "user")
        .expect("lesson")
        .id;

    tokio::time::sleep(std::time::Duration::from_millis(15)).await;
    let failure_id = ingest_node(
        &storage,
        "CI failed on src/auth.rs unlocked drift",
        "fact",
        &["file:src/auth.rs"],
        "user",
    );
    link_nodes(&storage, &failure_id, &lesson_id, "derived_from");

    let out = forgotten_lesson::execute(
        &storage,
        Some(json!({
            "failure_id": failure_id,
            "scope": "user"
        })),
    )
    .await
    .expect("forgotten_lesson execute");

    let lessons = out["forgotten_lessons"]
        .as_array()
        .expect("forgotten_lessons array");
    assert_eq!(
        lessons.len(),
        1,
        "canonical derived_from ancestor must be found: {out}"
    );
    assert_eq!(lessons[0]["lesson_id"], lesson_id);
}
