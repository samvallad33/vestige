//! Gate #9a: Read-Only Black-Box Metamorphic Retrieval & Causal-DAG Invariants.
//!
//! Exercises `Storage` + MCP tool handlers (`remember_unified`, `recall`,
//! `causal_walk`, `curate_unified`) plus `DecisionWhy` and `vestige_core::projection`
//! with ZERO modifications to `crates/vestige-core/src/retrieval/`:
//!
//! 1. Exact-handle monotonicity across 0 / 10 / 30 distractors + strict case sensitivity
//! 2. Distractor permutation invariance across isolated stores
//! 3. Causal-DAG acyclicity, self-loop refusal, and bounded deterministic traversal
//! 4. Lossless `DecisionWhy` roundtrip across >600-char payloads through `remember` ->
//!    `recall(detail_level="full")` -> `DecisionWhy::parse_from_content` AND
//!    `vestige_core::projection` with zero truncation.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "integration test helpers panic on fixture setup failure"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use serde_json::{Value, json};
use tempfile::tempdir;
use tokio::sync::Mutex;
use vestige_core::codebase::{DECISION_WHY_HEADER, DecisionWhy, RejectedAlternative};
use vestige_core::projection::{ProjectionFormat, ProjectionOptions, project, splice};
use vestige_core::{OutputConfig, Storage};
use vestige_mcp::cognitive::CognitiveEngine;
use vestige_mcp::tools::{causal_walk, curate_unified, recall, remember_unified};

#[path = "metamorphic_retrieval_and_dag/dag_and_decision_why.rs"]
mod dag_and_decision_why;
#[path = "metamorphic_retrieval_and_dag/retrieval_invariants.rs"]
mod retrieval_invariants;

fn extract_node_id(payload: &Value) -> Result<String, String> {
    payload
        .get("nodeId")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .map(str::to_string)
        .ok_or_else(|| format!("missing nodeId in remember payload: {payload}"))
}

async fn save_fact(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    content: &str,
    tags: &[&str],
) -> Result<String, String> {
    let payload = remember_unified::execute(
        storage,
        cognitive,
        Some(json!({
            "content": content,
            "node_type": "fact",
            "tags": tags,
            "source": "metamorphic test fixture",
            "evidence": format!("Metamorphic test fixture recorded fact: {content}"),
            "implication": "Verifies exact-handle retrieval and DAG invariants under distractor load.",
            "scope": "user"
        })),
    )
    .await?;
    extract_node_id(&payload)
}

async fn recall_handle(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    output_config: &OutputConfig,
    handle: &str,
) -> Result<Value, String> {
    recall::execute(
        storage,
        cognitive,
        output_config,
        Some(json!({
            "handle": handle,
            "detail_level": "full"
        })),
    )
    .await
}

fn first_recalled_id(payload: &Value) -> Option<&str> {
    payload
        .get("nodes")
        .and_then(Value::as_array)
        .and_then(|nodes| nodes.first())
        .and_then(|node| node.get("id"))
        .and_then(Value::as_str)
}

fn first_recalled_content(payload: &Value) -> Option<&str> {
    payload
        .get("nodes")
        .and_then(Value::as_array)
        .and_then(|nodes| nodes.first())
        .and_then(|node| node.get("content"))
        .and_then(Value::as_str)
}

/// Shortest strict prefix of length >= 8 that uniquely identifies `target_id`
/// among `all_ids` (mirrors Strata's >=8-char unique prefix rule).
fn shortest_unique_prefix(target_id: &str, all_ids: &[String]) -> Option<String> {
    for len in 8..target_id.len() {
        let Some(prefix) = target_id.get(..len) else {
            break;
        };
        let count = all_ids.iter().filter(|id| id.starts_with(prefix)).count();
        if count == 1 {
            return Some(prefix.to_string());
        }
    }
    None
}

fn write_decision_repo_files(root: &Path, files: &[&str]) -> Result<String, String> {
    for rel in files {
        let full = root.join(rel);
        if let Some(parent) = full.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create dir for {rel}: {e}"))?;
        }
        let body = format!(
            "// Fixture source file {rel}\n\
             pub fn invariant_guard_anchor() -> &'static str {{\n\
                 \"{rel}\"\n\
             }}\n"
        );
        std::fs::write(&full, body).map_err(|e| format!("write fixture {rel}: {e}"))?;
    }
    let git_init = std::process::Command::new("git")
        .current_dir(root)
        .args(["init", "--quiet"])
        .status()
        .map_err(|e| format!("git init: {e}"))?;
    if !git_init.success() {
        return Err("git init failed".to_string());
    }
    let _ = std::process::Command::new("git")
        .current_dir(root)
        .args(["config", "user.name", "Meta"])
        .status();
    let _ = std::process::Command::new("git")
        .current_dir(root)
        .args(["config", "user.email", "meta@example.invalid"])
        .status();
    let _ = std::process::Command::new("git")
        .current_dir(root)
        .args(["add", "."])
        .status();
    let _ = std::process::Command::new("git")
        .current_dir(root)
        .args(["commit", "--quiet", "-m", "init"])
        .status();
    Ok(root.to_string_lossy().into_owned())
}
