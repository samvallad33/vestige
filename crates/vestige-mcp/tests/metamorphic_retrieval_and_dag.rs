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

#[tokio::test]
async fn exact_handle_monotonicity_survives_distractor_growth_and_rejects_wrong_case() {
    let dir = tempdir().expect("tempdir");
    let storage = vestige_mcp::strata_memory::open(dir.path()).expect("open Strata");
    let cognitive = Arc::new(Mutex::new(CognitiveEngine::new()));
    let output_config = OutputConfig::default();

    let target_tag = "meta:exact-anchor-v72";
    let wrong_case_tag = "META:EXACT-ANCHOR-V72";
    let target_content =
        "Target invariant record for exact-handle monotonicity verification under distractor load.";
    let id_t = save_fact(&storage, &cognitive, target_content, &[target_tag])
        .await
        .expect("save target memory T");
    let mut all_ids = vec![id_t.clone()];

    // Prefix of length 12 must resolve uniquely when 0 distractors are present.
    let prefix_12 = id_t
        .get(..12)
        .expect("Strata memory id has at least 12 ASCII chars")
        .to_string();

    let milestones: [usize; 3] = [0, 10, 30];
    let mut distractors_inserted = 0usize;

    for target_distractors in milestones {
        while distractors_inserted < target_distractors {
            let idx = distractors_inserted;
            let distractor_tag = format!("distractor:noise-{idx}");
            // Deliberately include overlapping prose words without the exact tag handle.
            let distractor_content = format!(
                "Distractor memory #{idx} discussing exact anchor v72 monotonicity noise token-{idx}."
            );
            let d_id = save_fact(
                &storage,
                &cognitive,
                &distractor_content,
                &[&distractor_tag],
            )
            .await
            .expect("save distractor");
            all_ids.push(d_id);
            distractors_inserted += 1;
        }

        // 1. Exact ID `id_t` ALWAYS resolves T as #1.
        let by_id = recall_handle(&storage, &cognitive, &output_config, &id_t)
            .await
            .expect("recall by exact ID");
        assert_eq!(
            by_id.get("exact").and_then(Value::as_bool),
            Some(true),
            "exact ID lookup must report exact=true at {target_distractors} distractors"
        );
        assert_eq!(
            first_recalled_id(&by_id),
            Some(id_t.as_str()),
            "exact ID must resolve T as #1 at {target_distractors} distractors"
        );
        assert!(
            first_recalled_content(&by_id).is_some_and(|c| c.starts_with(target_content)),
            "exact ID must preserve T content at {target_distractors} distractors"
        );

        // 2. Exact case-sensitive tag ALWAYS resolves T as #1.
        let by_tag = recall_handle(&storage, &cognitive, &output_config, target_tag)
            .await
            .expect("recall by exact tag");
        let tag_nodes = by_tag
            .get("nodes")
            .and_then(Value::as_array)
            .expect("nodes array for exact tag");
        assert_eq!(
            tag_nodes.len(),
            1,
            "exact tag must return solely T at {target_distractors} distractors"
        );
        assert_eq!(
            first_recalled_id(&by_tag),
            Some(id_t.as_str()),
            "exact tag must resolve T as #1 at {target_distractors} distractors"
        );

        // 3. Wrong-case tag MUST NOT fuzzy-match.
        let by_wrong_case = recall_handle(&storage, &cognitive, &output_config, wrong_case_tag)
            .await
            .expect("wrong-case recall returns structured refusal");
        assert_eq!(
            by_wrong_case.get("error").and_then(Value::as_str),
            Some("handle_required"),
            "wrong-case tag {wrong_case_tag} must not fuzzy-match at {target_distractors} distractors: {by_wrong_case}"
        );
        assert!(
            by_wrong_case.get("nodes").is_none(),
            "wrong-case tag must return zero nodes"
        );

        // 4. 8+ char unique prefix resolves T as #1 when unique, and fails closed as
        //    `ambiguous` (never silently picking a distractor) if sequential IDs share `&id_t[..12]`.
        if target_distractors == 0 {
            let by_prefix12 = recall_handle(&storage, &cognitive, &output_config, &prefix_12)
                .await
                .expect("recall by 12-char unique prefix at 0 distractors");
            assert_eq!(
                first_recalled_id(&by_prefix12),
                Some(id_t.as_str()),
                "12-char unique prefix `{prefix_12}` must resolve T as #1"
            );
        } else if let Some(unique_prefix) = shortest_unique_prefix(&id_t, &all_ids) {
            let by_unique = recall_handle(&storage, &cognitive, &output_config, &unique_prefix)
                .await
                .expect("recall by unique prefix");
            assert_eq!(
                first_recalled_id(&by_unique),
                Some(id_t.as_str()),
                "unique prefix `{unique_prefix}` must resolve T as #1"
            );
        } else {
            let by_shared = recall_handle(&storage, &cognitive, &output_config, &prefix_12)
                .await
                .expect("shared prefix recall returns structured ambiguity");
            assert_eq!(
                by_shared.get("error").and_then(Value::as_str),
                Some("ambiguous"),
                "shared 12-char prefix `{prefix_12}` must fail closed as ambiguous at {target_distractors} distractors: {by_shared}"
            );
        }
    }

    // Also prove a unique 8+ char strict prefix resolves #1 amidst 30+ distractors
    // by advancing into a fresh 16-seq hex bucket (at most 4 saves).
    let mut bucket_probe: Option<(String, String)> = None;
    for extra in 0..8usize {
        let probe_tag = format!("meta:prefix-probe-{extra}");
        let probe_id = save_fact(
            &storage,
            &cognitive,
            &format!("Prefix monotonicity probe #{extra} amidst 30+ distractors."),
            &[&probe_tag],
        )
        .await
        .expect("save prefix probe");
        all_ids.push(probe_id.clone());
        if let Some(pfx) = shortest_unique_prefix(&probe_id, &all_ids) {
            bucket_probe = Some((probe_id, pfx));
            break;
        }
    }
    let (probe_id, probe_prefix) =
        bucket_probe.expect("expected a unique >=8-char prefix amidst 30+ distractors");
    assert!(
        probe_prefix.len() >= 8 && probe_prefix.len() < probe_id.len(),
        "probe prefix `{probe_prefix}` must be a strict >=8-char prefix of `{probe_id}`"
    );
    let resolved_probe = recall_handle(&storage, &cognitive, &output_config, &probe_prefix)
        .await
        .expect("recall unique prefix amidst 30+ distractors");
    assert_eq!(
        first_recalled_id(&resolved_probe),
        Some(probe_id.as_str()),
        "unique prefix `{probe_prefix}` must resolve exact probe node as #1 amidst 30+ distractors"
    );
}

#[tokio::test]
async fn distractor_permutation_invariance_holds_across_isolated_stores() {
    let target_tag = "meta:perm-anchor-v72";
    let cohort_tag = "meta:perm-cohort-v72";
    let target_content =
        "Permutation-invariant target fact anchored to exact handle meta:perm-anchor-v72.";

    let mut records: Vec<(String, Vec<&'static str>)> = Vec::with_capacity(15);
    records.push((target_content.to_string(), vec![target_tag, cohort_tag]));
    records.push((
        "Cohort companion memory alpha carrying shared exact tag.".to_string(),
        vec![cohort_tag],
    ));
    records.push((
        "Cohort companion memory beta carrying shared exact tag.".to_string(),
        vec![cohort_tag],
    ));
    for idx in 0..12usize {
        records.push((
            format!("Unrelated distractor payload #{idx} for permutation invariance check."),
            vec!["distractor:perm-noise"],
        ));
    }

    let forward_order: Vec<usize> = (0..records.len()).collect();
    let reversed_order: Vec<usize> = (0..records.len()).rev().collect();
    // gcd(7, 15) == 1 guarantees a bijective permutation over all 15 records.
    let interleaved_order: Vec<usize> = (0..records.len())
        .map(|i| (i * 7 + 4) % records.len())
        .collect();
    assert_eq!(
        interleaved_order
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .len(),
        records.len(),
        "interleaved_order must be a bijection over all records"
    );

    let mut target_contents = Vec::with_capacity(3);
    let mut target_tag_sets = Vec::with_capacity(3);
    let mut cohort_content_sets = Vec::with_capacity(3);

    for order in [&forward_order, &reversed_order, &interleaved_order] {
        let dir = tempdir().expect("isolated permutation tempdir");
        let storage = vestige_mcp::strata_memory::open(dir.path()).expect("open isolated Strata");
        let cognitive = Arc::new(Mutex::new(CognitiveEngine::new()));
        let output_config = OutputConfig::default();

        let mut target_id = None;
        for &idx in order {
            let (content, tags) = records.get(idx).expect("valid record index");
            let id = save_fact(&storage, &cognitive, content, tags)
                .await
                .expect("save record in permuted order");
            if tags.contains(&target_tag) {
                target_id = Some(id);
            }
        }
        let id_t = target_id.expect("target record must be inserted");

        let by_tag = recall_handle(&storage, &cognitive, &output_config, target_tag)
            .await
            .expect("recall by exact tag");
        let by_id = recall_handle(&storage, &cognitive, &output_config, &id_t)
            .await
            .expect("recall by exact id");

        assert_eq!(
            first_recalled_id(&by_tag),
            Some(id_t.as_str()),
            "exact tag must resolve target id"
        );
        assert_eq!(
            first_recalled_content(&by_tag),
            first_recalled_content(&by_id),
            "exact tag and exact id must yield identical content"
        );

        let content_str = first_recalled_content(&by_tag)
            .expect("recalled target content")
            .to_string();
        let mut tags_vec: Vec<String> = by_tag
            .get("nodes")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|node| node.get("tags"))
            .and_then(Value::as_array)
            .map_or_default(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            });
        tags_vec.sort();
        target_contents.push(content_str);
        target_tag_sets.push(tags_vec);

        let cohort = recall_handle(&storage, &cognitive, &output_config, cohort_tag)
            .await
            .expect("recall shared exact cohort tag");
        let cohort_nodes = cohort
            .get("nodes")
            .and_then(Value::as_array)
            .expect("cohort nodes array");
        assert_eq!(
            cohort_nodes.len(),
            3,
            "shared exact tag must return exactly the 3 cohort members without distractors"
        );
        let cohort_set: BTreeSet<String> = cohort_nodes
            .iter()
            .filter_map(|n| n.get("content").and_then(Value::as_str).map(str::to_string))
            .collect();
        cohort_content_sets.push(cohort_set);
    }

    assert_eq!(target_contents.first(), target_contents.get(1));
    assert_eq!(target_contents.first(), target_contents.get(2));
    assert!(
        target_contents
            .first()
            .is_some_and(|c| c.starts_with(target_content))
    );
    assert_eq!(target_tag_sets.first(), target_tag_sets.get(1));
    assert_eq!(target_tag_sets.first(), target_tag_sets.get(2));
    assert_eq!(cohort_content_sets.first(), cohort_content_sets.get(1));
    assert_eq!(cohort_content_sets.first(), cohort_content_sets.get(2));
}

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
