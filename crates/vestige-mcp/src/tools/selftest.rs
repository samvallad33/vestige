//! `selftest` MCP tool — recorded-edge walk on a throwaway Strata store.

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use serde_json::{Value, json};
use vestige_core::{ConnectionRecord, IngestInput, Storage};

const CAUSAL_LINK: &str = "derived_from";
const NON_CAUSAL_LINK: &str = "touched";
const HOP_BOUND: usize = 2;
const PLANT_SCOPE: &str = "selftest";

pub fn schema() -> Value {
    json!({
        "type": "object",
        "description": "Planted-cause selftest; read-only.",
        "properties": {}
    })
}

struct Planted {
    cause: String,
    intermediate: String,
    symptom: String,
    distractor: String,
    side_branch: String,
    decoy: String,
    loopback: String,
}

struct Hop {
    id: String,
    role: &'static str,
    depth: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct NodeFingerprint {
    id: String,
    content: String,
    node_type: String,
    tags: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct EdgeFingerprint {
    source_id: String,
    target_id: String,
    link_type: String,
    strength_bits: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StoreFingerprint {
    nodes: Vec<NodeFingerprint>,
    edges: Vec<EdgeFingerprint>,
}

fn fingerprint(storage: &Storage) -> Result<StoreFingerprint, String> {
    let mut nodes = Vec::new();
    let mut offset = 0i32;
    loop {
        let page = storage
            .get_all_nodes(500, offset)
            .map_err(|e| format!("reading the user store failed: {e}"))?;
        if page.is_empty() {
            break;
        }
        let count = i32::try_from(page.len()).unwrap_or(i32::MAX);
        for mut node in page {
            node.tags.sort();
            nodes.push(NodeFingerprint {
                id: node.id,
                content: node.content,
                node_type: node.node_type,
                tags: node.tags,
            });
        }
        offset = offset.saturating_add(count);
        if count < 500 {
            break;
        }
    }
    nodes.sort();

    let mut edges: Vec<EdgeFingerprint> = storage
        .get_all_connections()
        .map_err(|e| format!("reading user-store edges failed: {e}"))?
        .into_iter()
        .map(|edge| EdgeFingerprint {
            source_id: edge.source_id,
            target_id: edge.target_id,
            link_type: edge.link_type,
            strength_bits: if edge.strength.to_bits().trailing_zeros() >= 63 {
                0
            } else {
                edge.strength.to_bits()
            },
        })
        .collect();
    edges.sort();
    Ok(StoreFingerprint { nodes, edges })
}

fn plant_memory(storage: &Storage, content: &str) -> Result<String, String> {
    storage
        .ingest_in_scope(
            IngestInput {
                content: content.to_string(),
                node_type: "event".to_string(),
                ..Default::default()
            },
            PLANT_SCOPE,
        )
        .map(|n| n.id)
        .map_err(|e| format!("planting a selftest memory failed: {e}"))
}

fn stored_ends<'a>(earlier: &'a str, later: &'a str, link_type: &str) -> (&'a str, &'a str) {
    if link_type == CAUSAL_LINK {
        (later, earlier)
    } else {
        (earlier, later)
    }
}

fn record_edge(
    storage: &Storage,
    earlier: &str,
    later: &str,
    link_type: &str,
) -> Result<(), String> {
    let at = chrono::DateTime::UNIX_EPOCH;
    let (source, target) = stored_ends(earlier, later, link_type);
    storage
        .save_connection(&ConnectionRecord {
            source_id: source.to_string(),
            target_id: target.to_string(),
            strength: 1.0,
            link_type: link_type.to_string(),
            created_at: at,
            last_activated: at,
            activation_count: 0,
        })
        .map_err(|e| format!("recording a selftest edge failed: {e}"))
}

fn edge_present(
    storage: &Storage,
    earlier: &str,
    later: &str,
    link_type: &str,
) -> Result<bool, String> {
    let (source, target) = stored_ends(earlier, later, link_type);
    storage
        .get_connections_for_memory(target)
        .map(|edges| {
            edges
                .iter()
                .any(|e| e.source_id == source && e.target_id == target && e.link_type == link_type)
        })
        .map_err(|e| format!("reading recorded edges failed: {e}"))
}

fn plant(storage: &Storage) -> Result<Planted, String> {
    let symptom_text =
        "Selftest symptom record: observed failure at the end of the recorded chain.";
    let p = Planted {
        cause: plant_memory(
            storage,
            "Selftest cause record: upstream change recorded before the intermediate hop.",
        )?,
        intermediate: plant_memory(
            storage,
            "Selftest intermediate record: the recorded hop between cause and symptom.",
        )?,
        symptom: plant_memory(storage, symptom_text)?,
        distractor: plant_memory(
            storage,
            &format!("{symptom_text} Unlinked distractor sharing the symptom wording."),
        )?,
        side_branch: plant_memory(
            storage,
            "Selftest side branch: recorded downstream of the cause, not an ancestor of the symptom.",
        )?,
        decoy: plant_memory(
            storage,
            "Selftest decoy: touches the symptom through a non-causal edge and shares cause symptom words.",
        )?,
        loopback: plant_memory(
            storage,
            "Selftest loopback: causal cycle sitting one hop past the walk bound.",
        )?,
    };
    for (earlier, later, kind) in [
        (&p.cause, &p.intermediate, CAUSAL_LINK),
        (&p.intermediate, &p.symptom, CAUSAL_LINK),
        (&p.cause, &p.side_branch, CAUSAL_LINK),
        (&p.symptom, &p.side_branch, CAUSAL_LINK),
        (&p.decoy, &p.symptom, NON_CAUSAL_LINK),
        (&p.loopback, &p.cause, CAUSAL_LINK),
        (&p.cause, &p.loopback, CAUSAL_LINK),
    ] {
        record_edge(storage, earlier, later, kind)?;
    }
    Ok(p)
}

fn role_of(planted: &Planted, id: &str) -> &'static str {
    [
        (&planted.cause, "cause"),
        (&planted.intermediate, "intermediate"),
        (&planted.symptom, "symptom"),
        (&planted.distractor, "distractor"),
        (&planted.side_branch, "side_branch"),
        (&planted.decoy, "decoy"),
        (&planted.loopback, "loopback"),
    ]
    .into_iter()
    .find_map(|(k, role)| (k == id).then_some(role))
    .unwrap_or("unknown")
}

fn backward_walk(
    storage: &Storage,
    planted: &Planted,
    hop_bound: usize,
) -> Result<Vec<Hop>, String> {
    let mut visited = HashSet::from([planted.symptom.clone()]);
    let mut queue = VecDeque::from([(planted.symptom.clone(), 0usize)]);
    let mut reached = Vec::new();

    while let Some((id, depth)) = queue.pop_front() {
        if depth >= hop_bound {
            continue;
        }
        let mut predecessors: Vec<String> = storage
            .get_connections_for_memory(&id)
            .map_err(|e| format!("walking recorded edges failed: {e}"))?
            .into_iter()
            .filter(|e| e.link_type == CAUSAL_LINK && e.source_id == id && e.target_id != id)
            .map(|e| e.target_id)
            .collect();
        predecessors.sort();
        predecessors.dedup();
        for predecessor in predecessors {
            if visited.insert(predecessor.clone()) {
                reached.push(Hop {
                    role: role_of(planted, &predecessor),
                    depth: depth + 1,
                    id: predecessor.clone(),
                });
                queue.push_back((predecessor, depth + 1));
            }
        }
    }
    Ok(reached)
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute(storage: &Arc<Storage>, _args: Option<Value>) -> Result<Value, String> {
    let before = fingerprint(storage.as_ref())?;
    let dir = tempfile::TempDir::new().map_err(|e| format!("tempdir failed: {e}"))?;
    let temp = crate::strata_memory::open(dir.path())
        .map_err(|e| format!("opening the selftest store failed: {e}"))?;

    let planted = plant(temp.as_ref())?;
    let reached = backward_walk(temp.as_ref(), &planted, HOP_BOUND)?;

    let has = |role: &str, depth: usize| reached.iter().any(|h| h.role == role && h.depth == depth);
    let lacks = |role: &str| reached.iter().all(|h| h.role != role);

    let chain_edges_recorded = edge_present(
        temp.as_ref(),
        &planted.cause,
        &planted.intermediate,
        CAUSAL_LINK,
    )? && edge_present(
        temp.as_ref(),
        &planted.intermediate,
        &planted.symptom,
        CAUSAL_LINK,
    )?;
    let decoy_edge_recorded = edge_present(
        temp.as_ref(),
        &planted.decoy,
        &planted.symptom,
        NON_CAUSAL_LINK,
    )?;
    let forward_edge_recorded = edge_present(
        temp.as_ref(),
        &planted.symptom,
        &planted.side_branch,
        CAUSAL_LINK,
    )?;
    let cycle_edge_recorded = edge_present(
        temp.as_ref(),
        &planted.loopback,
        &planted.cause,
        CAUSAL_LINK,
    )?;

    let reached_ids_are_temp_chain = reached.iter().all(|hop| match hop.role {
        "cause" => hop.id == planted.cause,
        "intermediate" => hop.id == planted.intermediate,
        _ => false,
    });
    let predecessors_are_exact = reached.len() == 2
        && has("intermediate", 1)
        && has("cause", 2)
        && reached.iter().all(|hop| hop.depth <= HOP_BOUND);

    drop(temp);
    let temp_store_deleted = dir.close().is_ok();
    let user_store_unchanged = before == fingerprint(storage.as_ref())?;

    let mut checks = vec![
        ("cause_reached_at_bound", has("cause", HOP_BOUND)),
        ("chain_edges_recorded", chain_edges_recorded),
        (
            "cycle_cut_by_bound",
            cycle_edge_recorded && lacks("loopback"),
        ),
        ("decoy_edge_ignored", decoy_edge_recorded && lacks("decoy")),
        (
            "forward_edge_ignored",
            forward_edge_recorded && lacks("side_branch"),
        ),
        (
            "intermediate_reached_first",
            reached
                .first()
                .is_some_and(|hop| hop.role == "intermediate" && hop.depth == 1),
        ),
        ("keyword_distractor_excluded", lacks("distractor")),
        ("predecessors_are_exact", predecessors_are_exact),
        ("temp_store_deleted", temp_store_deleted),
        ("reached_ids_are_temp_chain", reached_ids_are_temp_chain),
        ("user_store_unchanged", user_store_unchanged),
    ];
    checks.sort_by_key(|check| check.0);

    let checks_passed = checks.iter().filter(|c| c.1).count();
    let all_passed = checks_passed == checks.len();

    Ok(json!({
        "tool": "selftest",
        "status": "completed",
        "kind": "recorded_edge_walk",
        "deterministic": true,
        "live_store_touched": !user_store_unchanged,
        "temp_store_deleted": temp_store_deleted,
        "hop_bound": HOP_BOUND,
        "walk": reached.iter().map(|h| json!({"role": h.role, "depth": h.depth})).collect::<Vec<_>>(),
        "checks": checks.iter().map(|(name, pass)| json!({"name": name, "pass": pass})).collect::<Vec<_>>(),
        "checks_passed": checks_passed,
        "checks_total": checks.len(),
        "all_passed": all_passed,
        "note": "Planted cause, intermediate, and symptom with recorded derived_from edges plus distractors in a temp Strata log, walked backward over recorded causal edges only, and deleted the temp store. The user store was only fingerprinted.",
    }))
}
