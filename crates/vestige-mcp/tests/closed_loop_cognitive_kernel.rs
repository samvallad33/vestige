//! End-to-end verification of the Closed-Loop Deterministic Cognitive Kernel:
//! 1. Unified GhostCurrent Circuit Index (`circuit_index`) + SIMD + AC conflict + Back-EMF
//! 2. Write-Time Strata Intake Compiler (exclusive slots, owner conflict hold, 9h Synaptic Capture)
//! 3. Autonomous BLAKE3 Anchor Watch (`#524`) + GhostCurrent labile shunting
//! 4. Multi-Agent Swarm OS (`SubagentPassport`, `CognitiveBranchDag`, `correction_ripple`)
//! 5. Prefrontal Blast-Radius Simulator, Output Operator (`Stop` gate), Prospective Push,
//!    and Galois/Ochiai/Titration Sleep Law Inducer.

#![allow(
    clippy::pedantic,
    clippy::redundant_clone,
    clippy::nonminimal_bool,
    clippy::large_stack_arrays,
    clippy::format_collect,
    clippy::format_push_string,
    clippy::unused_async,
    clippy::unused_self,
    clippy::used_underscore_binding,
    clippy::case_sensitive_file_extension_comparisons,
    clippy::map_unwrap_or,
    clippy::redundant_closure,
    clippy::manual_assert,
    clippy::unnecessary_debug_formatting,
    clippy::unreadable_literal,
    clippy::needless_continue,
    clippy::overly_complex_bool_expr,
    dead_code,
    reason = "integration test suite style allowances"
)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::print_stderr,
    clippy::needless_pass_by_value,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "integration test harness helpers panic on assertion failure"
)]
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use chrono::Utc;
use serde_json::json;
use tempfile::tempdir;
use vestige_core::{ConnectionRecord, IngestInput, SecretPolicy, Storage};
use vestige_mcp::circuit_index::{CircuitQuery, query_circuit};
use vestige_mcp::cognitive_kernel::{
    IntakeWriteRequest, anchor_watch_lines, audit_stop_output, compile_ingest_write,
    compute_correction_ripple, drain_due_intention_lines, fold_subagent_stop, induce_standing_laws,
    issue_subagent_passport, labile_memory_ids, push_due_intentions, simulate_edit_blast_radius,
    stage_subagent_write, verify_subagent_tool,
};

#[path = "closed_loop_cognitive_kernel/intake_and_drift.rs"]
mod intake_and_drift;
#[path = "closed_loop_cognitive_kernel/ripple_and_focusing.rs"]
mod ripple_and_focusing;

fn open_test_store(dir: &std::path::Path) -> Arc<Storage> {
    vestige_mcp::strata_memory::open(dir).expect("open real Strata log")
}

fn save_raw(storage: &Storage, content: &str, node_type: &str, tags: &[&str]) -> String {
    let node = storage
        .ingest_in_scope_with_secret_policy(
            IngestInput {
                content: content.to_string(),
                node_type: node_type.to_string(),
                tags: tags.iter().map(|s| (*s).to_string()).collect(),
                source: Some("test".to_string()),
                sentiment_score: 0.0,
                sentiment_magnitude: 0.0,
                valid_from: Some(Utc::now()),
                valid_until: None,
                ..Default::default()
            },
            "user",
            SecretPolicy::default(),
        )
        .expect("ingest node");
    node.id
}
