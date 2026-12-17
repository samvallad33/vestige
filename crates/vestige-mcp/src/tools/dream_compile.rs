//! Dream compile — the review-gated 4-phase DreamEngine action.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use serde::Deserialize;
use serde_json::{Value, json};
use vestige_core::{
    ConnectionRecord, DreamCompileConfig, DreamCompilePhase, DreamCompileReport, KnowledgeNode,
    Storage,
};

const BOOST_MILLI: i64 = 100;
const CAP_MILLI: i64 = 1000;
const WEAK_MILLI: i64 = 500;

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "scope": {"type": "string", "default": "user", "description": "Namespace to dream over."},
            "memory_count": {"type": "integer", "minimum": 5, "maximum": 500, "default": 50, "description": "Top memories by FSRS retention entering the replay."},
            "max_prs": {"type": "integer", "minimum": 0, "maximum": 50, "default": 20, "description": "Legacy engine only: review-PR budget, contradictions first. Strata files no PRs. No memory is written autonomously either way."},
            "persist_proposals": {"type": "boolean", "default": false, "description": "When true, persist candidate law proposals to Strata. Defaults to false so dream_compile never silently activates standing rules."}
        }
    })
}

#[derive(Deserialize, Default)]
struct DreamCompileArgs {
    scope: Option<String>,
    memory_count: Option<usize>,
    max_prs: Option<usize>,
    #[serde(default)]
    persist_proposals: bool,
}

pub async fn execute(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let parsed: DreamCompileArgs =
        serde_json::from_value(args.unwrap_or_else(|| json!({}))).map_err(|e| e.to_string())?;
    let memory_count = parsed.memory_count.unwrap_or(50);
    let max_prs = parsed.max_prs.unwrap_or(20);
    let persist_proposals = parsed.persist_proposals;
    if !(5..=500).contains(&memory_count) || max_prs > 50 {
        return Err("invalid memory_count (5..=500) or max_prs (0..=50)".into());
    }
    let config = DreamCompileConfig {
        scope: parsed.scope.unwrap_or_else(|| "user".into()),
        memory_count,
        max_prs,
    };

    let storage = Arc::clone(storage);
    let strata = crate::strata_memory::is_strata_backend(storage.as_ref());
    let scope_for_laws = config.scope.clone();
    let storage_for_laws = Arc::clone(&storage);
    let report =
        tokio::task::spawn_blocking(move || run_strata_dream_compile(storage.as_ref(), &config))
            .await
            .map_err(|e| format!("dream compile task failed: {e}"))??;
    let induced_laws = tokio::task::spawn_blocking(move || {
        crate::cognitive_kernel::induce_standing_laws(
            storage_for_laws.as_ref(),
            &scope_for_laws,
            persist_proposals,
        )
    })
    .await
    .map_err(|e| format!("sleep law induction task failed: {e}"))??;

    let touched_edges = report.edges_strengthened
        + report.edges_downscaled
        + report.insights_generated
        + report.contradictions_found;
    let compiled = report.status == "compiled";
    let mut value = serde_json::to_value(report).map_err(|e| e.to_string())?;
    if let Some(obj) = value.as_object_mut() {
        obj.insert(
            "inducedLaws".to_string(),
            serde_json::to_value(&induced_laws).unwrap_or(Value::Null),
        );
        obj.insert("inducedLawCount".to_string(), json!(induced_laws.len()));
        if strata {
            obj.insert(
                "discovery".to_string(),
                super::unavailable::part(
                    super::unavailable::EMBEDDINGS_UNAVAILABLE,
                    "Contradictions and insights are counted from recorded edges; recurring failure laws are induced deterministically via Galois FCA + Ochiai without embeddings.",
                ),
            );
            if compiled && touched_edges == 0 && induced_laws.is_empty() {
                obj.insert(
                    "emptyBecause".to_string(),
                    json!("no recorded edge joins the replayed memories and fewer than 3 recurring failure signatures matched; record typed edges or episodes first"),
                );
            }
        }
    }
    Ok(value)
}

pub fn run_strata_dream_compile(
    storage: &Storage,
    config: &DreamCompileConfig,
) -> Result<DreamCompileReport, String> {
    let started = Instant::now();
    let mut nodes = live_nodes(storage, &config.scope)?;
    nodes.sort_by(|a, b| {
        b.retention_strength
            .total_cmp(&a.retention_strength)
            .then_with(|| a.id.cmp(&b.id))
    });
    nodes.truncate(config.memory_count);
    if nodes.len() < 5 {
        return Ok(DreamCompileReport {
            status: "insufficient_memories".to_string(),
            scope: config.scope.clone(),
            memories_selected: nodes.len(),
            memories_replayed: 0,
            phases: Vec::new(),
            edges_strengthened: 0,
            edges_downscaled: 0,
            contradictions_found: 0,
            insights_generated: 0,
            prs_filed: Vec::new(),
            dream_history_recorded: false,
            duration_ms: elapsed_ms(started),
        });
    }

    let replay: HashSet<&str> = nodes.iter().map(|node| node.id.as_str()).collect();
    let selected = nodes.len();
    let triage = phase(
        "NREM1_Triage",
        Instant::now(),
        selected,
        vec![format!("ranked {selected} by fsrs retrievability")],
    );

    let edges = latest_edges(storage, &replay)?;
    let mut edges_strengthened = 0usize;
    let mut edges_downscaled = 0usize;
    let mut contradictions_found = 0usize;
    let mut insights_generated = 0usize;
    let consolidate_at = Instant::now();
    for edge in &edges {
        if strata::store::EdgeKind::parse(&edge.link_type).is_none() {
            continue;
        }
        let both =
            replay.contains(edge.source_id.as_str()) && replay.contains(edge.target_id.as_str());
        if both {
            if edge.link_type == "corrects" {
                contradictions_found += 1;
            } else if edge.link_type == "derived_from" || edge.link_type == "evidence_of" {
                insights_generated += 1;
            }
            let current = strength_milli(edge.strength);
            let mut updated = edge.clone();
            updated.strength = i64_milli((current + BOOST_MILLI).min(CAP_MILLI));
            updated.activation_count = updated.activation_count.saturating_add(1);
            storage
                .save_connection(&updated)
                .map_err(|e| e.to_string())?;
            edges_strengthened += 1;
        } else {
            let current = strength_milli(edge.strength);
            if current < WEAK_MILLI {
                let next = current * 95 / 100;
                if next != current {
                    let mut updated = edge.clone();
                    updated.strength = i64_milli(next);
                    storage
                        .save_connection(&updated)
                        .map_err(|e| e.to_string())?;
                    edges_downscaled += 1;
                }
            }
        }
    }
    let consolidation = phase(
        "NREM3_Consolidation",
        consolidate_at,
        selected,
        vec![format!(
            "strengthened {edges_strengthened}; downscaled {edges_downscaled}"
        )],
    );
    let rem = phase(
        "REM_Creative",
        Instant::now(),
        edges.len(),
        vec![format!(
            "recorded edges: {insights_generated} derived_from/evidence_of, {contradictions_found} corrects"
        )],
    );
    let integration = phase(
        "Integration",
        Instant::now(),
        selected,
        vec!["no memory row rewritten".to_string()],
    );

    Ok(DreamCompileReport {
        status: "compiled".to_string(),
        scope: config.scope.clone(),
        memories_selected: selected,
        memories_replayed: selected,
        phases: vec![triage, consolidation, rem, integration],
        edges_strengthened,
        edges_downscaled,
        contradictions_found,
        insights_generated,
        prs_filed: Vec::new(),
        dream_history_recorded: false,
        duration_ms: elapsed_ms(started),
    })
}

fn live_nodes(storage: &Storage, scope: &str) -> Result<Vec<KnowledgeNode>, String> {
    let superseded = storage.superseded_node_ids().map_err(|e| e.to_string())?;
    let mut nodes = Vec::new();
    let mut offset = 0i32;
    loop {
        let page = storage
            .get_all_nodes_in_scope(scope, 1000, offset)
            .map_err(|e| e.to_string())?;
        if page.is_empty() {
            break;
        }
        let count = i32::try_from(page.len()).unwrap_or(i32::MAX);
        for node in page {
            if !superseded.contains(&node.id) && node.is_currently_valid() {
                nodes.push(node);
            }
        }
        offset = offset.saturating_add(count);
        if count < 1000 {
            break;
        }
    }
    Ok(nodes)
}

fn latest_edges(
    storage: &Storage,
    replay: &HashSet<&str>,
) -> Result<Vec<ConnectionRecord>, String> {
    let mut latest: BTreeMap<(String, String, String), ConnectionRecord> = BTreeMap::new();
    for edge in storage.get_all_connections().map_err(|e| e.to_string())? {
        if replay.contains(edge.source_id.as_str()) || replay.contains(edge.target_id.as_str()) {
            latest.insert(
                (
                    edge.source_id.clone(),
                    edge.target_id.clone(),
                    edge.link_type.clone(),
                ),
                edge,
            );
        }
    }
    Ok(latest.into_values().collect())
}

fn strength_milli(strength: f64) -> i64 {
    if !strength.is_finite() || strength <= 0.0 {
        return 0;
    }
    let cap_f64 = f64::from(i32::try_from(CAP_MILLI).unwrap_or(1000));
    let clamped = (strength * 1000.0).round().clamp(0.0, cap_f64);
    format!("{clamped:.0}").parse::<i64>().unwrap_or(0)
}

fn i64_milli(milli: i64) -> f64 {
    f64::from(i32::try_from(milli.clamp(0, CAP_MILLI)).unwrap_or(1000)) / 1000.0
}

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn phase(
    name: &str,
    started: Instant,
    processed: usize,
    actions: Vec<String>,
) -> DreamCompilePhase {
    DreamCompilePhase {
        phase: name.to_string(),
        duration_ms: elapsed_ms(started),
        memories_processed: processed,
        actions,
    }
}
