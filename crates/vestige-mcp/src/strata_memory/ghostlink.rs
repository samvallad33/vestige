//! GhostLink on a Strata log: the causal proof engine surface.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use chrono::{DateTime, SecondsFormat, Utc};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use strata::store::{
    BridgeCandidate, BridgeReport, COMPOSITION_NODE_TYPE, CompositionRecord, ConnectionRecord,
    DivergentEval, EdgeKind, GHOSTLINK_TAG, GhostSnapshot, HYPOTHESIS_NODE_TYPE,
    HYPOTHESIS_SOURCE_PREFIX, HYPOTHESIS_TAG, LEGACY_INFERRED, LENS_TAG_PREFIX, Lane,
    MEASURED_MEMBER_CAP, NodeRecord, OUTCOME_TAG_PREFIX, PathStep, PoolFilter, SourceKey,
    StrataStore, W_CLOSED_BY, W_DERIVED_FROM, W_TOUCHED_ARTIFACT, W_TOUCHED_ASSOCIATION, WEAVE_TAG,
    composition_pair, hypothesis_record, weave_source,
};
use vestige_core::Storage;
use vestige_core::composition::{
    OUTCOME_TYPES, composition_novelty, composition_trust, outcome_score_adjustment, outcome_signal,
};
use vestige_core::storage::NeverComposedCandidate;

use super::{
    StrataMemory, blocking_secrets_in, i64_to_f64, live_memory, map_store, receipt_id_for,
    retrievability_at_of, retrievability_of, retrievable, similarity,
};

pub const NEVER_USES: &[&str] = &[
    "embeddings",
    "text-vector cosine",
    "BM25/FTS",
    "keyword or shared-term overlap",
    "tag-name overlap",
    "free-text retrieval",
];
pub const HARDEN_SOURCE_PREFIX: &str = "ghostlink-harden:";
pub const MAX_WEAVE_EVIDENCE: usize = 8;
pub const EVIDENCE_TAG_PREFIX: &str = "evidence:";
pub const SPAN_TAG_PREFIX: &str = "span:";

const PREVIEW_CHARS: usize = 160;
const EXPLORE_MAX_HOPS: u32 = 6;
const CARD_MAX_CHARS: usize = 400;
const STRENGTH_WEIGHT: f64 = 3.0;
const CLAIM_BOUNDARY: &str = "Pairs have no recorded joint composition in this log. A bridge pair is connected by recorded typed edges; a divergent pair is joined by no recorded edge at all. Neither is proof of causality, correctness or worldwide novelty: weave the outcome once tested.";
const JUXTAPOSITION_NOTE: &str = "Juxtaposition pairs are forced, not found: no recorded relation joins them and at least one member has no typed profile, so nothing measured their divergence. Treat each as an experiment to run, then weave the outcome; weaving gives both members a typed profile.";

type PartnerTally = (usize, Vec<String>, String);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lens {
    Bridge,
    Divergent,
}

impl Lens {
    pub fn parse(value: Option<&str>) -> Result<Lens, String> {
        match value.map(str::trim) {
            None | Some("bridge") => Ok(Lens::Bridge),
            Some("divergent") => Ok(Lens::Divergent),
            Some(other) => Err(format!(
                "unknown lens '{other}'; use 'bridge' or 'divergent'"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Lens::Bridge => "bridge",
            Lens::Divergent => "divergent",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProposeRequest {
    pub lens: Lens,
    pub scope: Option<String>,
    pub tags: Vec<String>,
    pub limit: usize,
    pub cursor: Option<String>,
    pub per_memory: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardenSeed {
    pub law_id: String,
    pub name: String,
    pub content: String,
    pub tags: Vec<String>,
}

fn memory(storage: &Storage) -> Result<Arc<StrataMemory>, String> {
    live_memory(storage)
        .ok_or_else(|| "ghostlink: the Strata log is not open in this process".to_string())
}

pub fn short_id(id: &str) -> String {
    if let Some(rest) = id.strip_prefix("mem-") {
        let count = rest.chars().count();
        if count > 8 {
            return rest.chars().skip(count - 8).collect();
        }
    }
    id.chars().take(8).collect()
}

fn preview(content: &str) -> String {
    content
        .replace('\n', " ")
        .chars()
        .take(PREVIEW_CHARS)
        .collect()
}

fn node_type_of(store: &StrataStore, id: &str) -> String {
    store
        .node_record(id)
        .map_or_else(|| "artifact".to_string(), |r| r.node_type.clone())
}

fn path_json(path: &[PathStep]) -> Vec<Value> {
    path.iter()
        .map(|s| json!({ "from": s.from, "kind": s.kind, "to": s.to, "reversed": s.reversed }))
        .collect()
}

fn kinds_arrow(path: &[PathStep]) -> String {
    path.iter()
        .map(|s| s.kind.as_str())
        .collect::<Vec<_>>()
        .join(" -> ")
}

fn plural(count: u32, one: &str, many: &str) -> String {
    format!("{count} {}", if count == 1 { one } else { many })
}

fn record_json(store: &StrataStore, r: &CompositionRecord) -> Value {
    json!({
        "id": r.id,
        "firstId": r.first_id,
        "secondId": r.second_id,
        "outcomeType": r.outcome_type,
        "lens": r.lens,
        "scope": r.scope,
        "createdAtMs": r.created_at_ms,
        "receiptId": r.origin_seq.map(receipt_id_for),
        "memberEdges": r.member_edges,
        "complete": r.complete,
        "firstNodeType": node_type_of(store, &r.first_id),
        "secondNodeType": node_type_of(store, &r.second_id),
    })
}

fn newest_first(records: &mut [&CompositionRecord]) {
    records.sort_by(|a, b| {
        b.origin_seq
            .cmp(&a.origin_seq)
            .then_with(|| b.id.cmp(&a.id))
    });
}

fn filter_of(request: &ProposeRequest) -> PoolFilter {
    PoolFilter {
        scope: request.scope.clone(),
        tags: request.tags.clone(),
    }
}

pub fn strata_bridge_score(strength: f64, novelty: f64, trust: f64, adjustment: f64) -> f64 {
    1.5 + STRENGTH_WEIGHT * strength + 1.5 * novelty + trust + adjustment
}

struct ScoredBridge {
    candidate: BridgeCandidate,
    score: f64,
    strength: f64,
    novelty: f64,
    trust: f64,
    adjustment: f64,
    prior_outcomes: Vec<String>,
}

fn rank_bridges(
    store: &StrataStore,
    snapshot: &GhostSnapshot<'_>,
    limit: usize,
    per_memory: usize,
) -> (BridgeReport, usize, Vec<ScoredBridge>) {
    let clock = store.head_clock_ms();
    let retention_of = |id: &str| retrievability_at_of(store, id, clock);
    let mut retention: HashMap<String, f64> = HashMap::new();
    let mut outcomes: HashMap<String, Vec<String>> = HashMap::new();
    let (report, admitted) =
        snapshot.bridge_ranked(limit, per_memory, |first, second, _, strength| {
            let mut member = |id: &str| {
                if !retention.contains_key(id) {
                    retention.insert(id.to_string(), retention_of(id));
                    outcomes.insert(id.to_string(), snapshot.prior_outcomes(id, id));
                }
                retention.get(id).copied().unwrap_or(0.0)
            };
            let trust = composition_trust(member(first), member(second));
            let novelty =
                composition_novelty(snapshot.weave_degree(first), snapshot.weave_degree(second));
            let adjustment = if outcomes.get(first).is_none_or(Vec::is_empty)
                && outcomes.get(second).is_none_or(Vec::is_empty)
            {
                0.0
            } else {
                outcome_score_adjustment(&snapshot.prior_outcomes(first, second))
            };
            strata_bridge_score(strength, novelty, trust, adjustment)
        });
    let scored = report
        .candidates
        .iter()
        .cloned()
        .map(|candidate| {
            let novelty = composition_novelty(
                snapshot.weave_degree(&candidate.first_id),
                snapshot.weave_degree(&candidate.second_id),
            );
            let trust = composition_trust(
                retention_of(&candidate.first_id),
                retention_of(&candidate.second_id),
            );
            let prior_outcomes = snapshot.prior_outcomes(&candidate.first_id, &candidate.second_id);
            let adjustment = outcome_score_adjustment(&prior_outcomes);
            let strength = snapshot.path_evidence(&candidate.path);
            ScoredBridge {
                score: strata_bridge_score(strength, novelty, trust, adjustment),
                candidate,
                strength,
                novelty,
                trust,
                adjustment,
                prior_outcomes,
            }
        })
        .collect();
    (report, admitted, scored)
}

fn bridge_question(store: &StrataStore, c: &BridgeCandidate) -> String {
    format!(
        "{} {} reaches {} {} through {}, but they were never composed. What does the first establish about the second along this path? State one testable claim and the observation that would falsify it, then weave the outcome.",
        node_type_of(store, &c.first_id),
        short_id(&c.first_id),
        node_type_of(store, &c.second_id),
        short_id(&c.second_id),
        kinds_arrow(&c.path),
    )
}

fn bridge_reason(hops: u32) -> String {
    format!(
        "Connected by {} but never composed",
        plural(hops, "typed-edge hop", "typed-edge hops")
    )
}

fn content_preview(store: &StrataStore, id: &str) -> String {
    store
        .node_record(id)
        .map_or_else(String::new, |r| preview(&r.content))
}

pub(super) fn bridge_trait_candidates(
    memory: &StrataMemory,
    scope: Option<&str>,
    tags: Option<&[String]>,
    limit: usize,
) -> Vec<NeverComposedCandidate> {
    let store = memory.lock();
    let snapshot = store.ghost_snapshot(PoolFilter {
        scope: scope.map(str::to_string),
        tags: tags.map_or_default(<[String]>::to_vec),
    });
    let (_, _, scored) = rank_bridges(&store, &snapshot, limit, usize::MAX);
    scored
        .into_iter()
        .map(|item| {
            let first = store.node_record(&item.candidate.first_id);
            let second = store.node_record(&item.candidate.second_id);
            NeverComposedCandidate {
                first_id: item.candidate.first_id.clone(),
                second_id: item.candidate.second_id.clone(),
                score: item.score,
                novelty_score: item.novelty,
                bridge_score: item.strength,
                trust_score: item.trust,
                outcome_score_adjustment: item.adjustment,
                shared_tags: Vec::new(),
                boundary_tags: Vec::new(),
                shared_terms: Vec::new(),
                outcome_signal: outcome_signal(&item.prior_outcomes),
                prior_outcomes: item.prior_outcomes,
                first_node_type: first.as_ref().map_or_default(|r| r.node_type.clone()),
                second_node_type: second.as_ref().map_or_default(|r| r.node_type.clone()),
                first_preview: first.as_ref().map_or_default(|r| preview(&r.content)),
                second_preview: second.as_ref().map_or_default(|r| preview(&r.content)),
                reason: bridge_reason(item.candidate.hops),
                composition_question: bridge_question(&store, &item.candidate),
            }
        })
        .collect()
}

fn per_memory_json(per_memory: usize) -> Value {
    if per_memory == usize::MAX {
        json!({ "max": Value::Null, "rule": "uncapped" })
    } else {
        json!({
            "max": per_memory,
            "rule": "each memory takes at most this many pairs on a page, best first; bridge pairs over the cap only fill room the capped picks leave, divergent pairs over it wait for a later page",
        })
    }
}

fn pool_json(request: &ProposeRequest, size: usize) -> Value {
    json!({
        "size": size,
        "scope": request.scope,
        "includeCrossScope": request.scope.is_none(),
        "tags": request.tags,
        "excludes": "retired (suppressed, undone, superseded) memories and composition records",
    })
}

fn propose_bridge(memory: &StrataMemory, request: &ProposeRequest) -> Value {
    let store = memory.lock();
    let snapshot = store.ghost_snapshot(filter_of(request));
    let (report, admitted, scored) =
        rank_bridges(&store, &snapshot, request.limit, request.per_memory);
    let head = report.head_seq;
    let (pool_size, with_edges, touching, woven) = (
        report.pool_size,
        report.pool_nodes_with_admitting_edges,
        report.admitting_edges_touching_pool,
        report.woven_pairs_excluded,
    );
    let candidates: Vec<Value> = scored
        .iter()
        .map(|item| {
            let c = &item.candidate;
            json!({
                "firstId": c.first_id,
                "secondId": c.second_id,
                "lens": "bridge",
                "score": item.score,
                "noveltyScore": item.novelty,
                "bridgeScore": item.strength,
                "proofStrength": item.strength,
                "trustScore": item.trust,
                "outcomeScoreAdjustment": item.adjustment,
                "sharedTags": [],
                "boundaryTags": [],
                "sharedTerms": [],
                "priorOutcomes": item.prior_outcomes,
                "outcomeSignal": outcome_signal(&item.prior_outcomes),
                "firstNodeType": node_type_of(&store, &c.first_id),
                "secondNodeType": node_type_of(&store, &c.second_id),
                "firstPreview": content_preview(&store, &c.first_id),
                "secondPreview": content_preview(&store, &c.second_id),
                "hops": c.hops,
                "reason": bridge_reason(c.hops),
                "compositionQuestion": bridge_question(&store, c),
                "proof": {
                    "lens": "bridge",
                    "headSeq": head,
                    "hops": c.hops,
                    "path": path_json(&c.path),
                    "strength": item.strength,
                    "neverWoven": true,
                },
            })
        })
        .collect();
    let mut admission = json!({
        "lens": "bridge",
        "admits": "pool pairs that reach each other within 3 undirected hops over recorded touched / derived_from / closed_by edges and were never woven",
        "scoring": format!(
            "1.5 + 3*proofStrength + 1.5*novelty + trust + outcomeAdjustment; proofStrength = product of step weights (closed_by {W_CLOSED_BY}, derived_from {W_DERIVED_FROM}, touched with a file or symbol {W_TOUCHED_ARTIFACT}, touched between two memories (auto-connect) {W_TOUCHED_ASSOCIATION}) x 1/log2(2 + extra degree) at every intermediate node x the endpoints' geometric-mean hub damping / hops, read off the proof path (the strongest shortest path); novelty = mean(1/(1+weaveDegree)), trust = mean FSRS retention"
        ),
        "perMemoryCap": per_memory_json(request.per_memory),
        "pool": pool_json(request, pool_size),
        "poolNodesWithAdmittingEdges": with_edges,
        "admittingEdgesTouchingPool": touching,
        "admittedPairs": admitted,
        "wovenPairsExcluded": woven,
        "headSeq": head,
        "neverUses": NEVER_USES,
    });
    if candidates.is_empty()
        && let Some(obj) = admission.as_object_mut()
    {
        let why = if pool_size < 2 {
            "the pool has fewer than two live memories for this scope and tag filter"
        } else if with_edges == 0 {
            "no pool memory has a recorded touched, derived_from or closed_by edge; record typed edges or weave compositions, or ask lens='divergent' for pairs no recorded edge joins"
        } else if woven > 0 && admitted == 0 {
            "every pair within 3 typed hops is already woven"
        } else {
            "no two pool memories are within 3 recorded typed-edge hops"
        };
        obj.insert("emptyBecause".to_string(), json!(why));
    }
    json!({
        "mode": "propose",
        "lens": "bridge",
        "candidates": candidates,
        "scope": request.scope,
        "includeCrossScope": request.scope.is_none(),
        "headSeq": head,
        "admission": admission,
        "evidenceStatus": "hypothesis",
        "globalNoveltyVerified": false,
        "claimBoundary": CLAIM_BOUNDARY,
    })
}

fn path_min_json(eval: &DivergentEval) -> Value {
    eval.path_min
        .map_or_else(|| json!("beyond_6"), |hops| json!(hops))
}

fn nearest_path(eval: &DivergentEval) -> String {
    eval.path_min.map_or_else(
        || "none within 6 hops".to_string(),
        |hops| {
            format!(
                "{} via {}",
                plural(hops, "hop", "hops"),
                kinds_arrow(&eval.path)
            )
        },
    )
}

fn divergent_json(store: &StrataStore, head: u64, as_of_ms: i64, eval: &DivergentEval) -> Value {
    let (first, second) = (&eval.first_id, &eval.second_id);
    let first_record = store.node_record(first);
    let second_record = store.node_record(second);
    let (first_type, second_type) = (node_type_of(store, first), node_type_of(store, second));
    let reason = match (eval.lane, eval.divergence) {
        (Lane::Measured, Some(divergence)) => format!(
            "No recorded relation joins them; Path_min {} over every recorded edge, typed divergence {divergence:.2}",
            eval.path_min.map_or_else(|| "beyond 6".to_string(), |hops| hops.to_string())
        ),
        _ => "No recorded relation joins them and a member has no typed profile: a forced juxtaposition, not a finding".to_string(),
    };
    let question = format!(
        "No recorded relation connects {first_type} {} and {second_type} {} (verified at log seq {head}; nearest path: {}). Force a composition: name the mechanism that would connect them, one prediction it makes, and the observation that would kill it. If no mechanism survives, weave dead_end.",
        short_id(first),
        short_id(second),
        nearest_path(eval),
    );
    let mut proof = json!({
        "lens": "divergent",
        "headSeq": head,
        "noEdgeVerified": true,
        "neverWoven": true,
        "pathMin": path_min_json(eval),
        "pathVia": eval.path_via.as_str(),
        "divergenceMeasured": eval.lane == Lane::Measured,
        "typedNeighborCounts": eval.typed_neighbor_counts,
        "sharedTypedNeighbors": eval.shared_typed_neighbors,
    });
    if eval.path_min.is_some()
        && let Some(obj) = proof.as_object_mut()
    {
        obj.insert("path".to_string(), json!(path_json(&eval.path)));
    }
    json!({
        "firstId": first,
        "secondId": second,
        "lens": "divergent",
        "lane": eval.lane.as_str(),
        "score": eval.score,
        "scoreBasis": if eval.lane == Lane::Measured { "min(pathMin, 7) x (1 - typedOverlap)" } else { "unmeasured" },
        "pathMin": path_min_json(eval),
        "divergence": eval.divergence,
        "firstNodeType": first_type,
        "secondNodeType": second_type,
        "firstScope": first_record.as_ref().map_or_default(|r| r.scope.clone()),
        "secondScope": second_record.as_ref().map_or_default(|r| r.scope.clone()),
        "firstRetention": retrievability_at_of(store, first, as_of_ms),
        "secondRetention": retrievability_at_of(store, second, as_of_ms),
        "firstPreview": first_record.as_ref().map_or_default(|r| preview(&r.content)),
        "secondPreview": second_record.as_ref().map_or_default(|r| preview(&r.content)),
        "sharedTags": [],
        "boundaryTags": [],
        "sharedTerms": [],
        "reason": reason,
        "compositionQuestion": question,
        "proof": proof,
    })
}

fn propose_divergent(memory: &StrataMemory, request: &ProposeRequest) -> Result<Value, String> {
    let store = memory.lock();
    let snapshot = store
        .ghost_snapshot(filter_of(request))
        .with_rotating_window();
    let page = snapshot
        .divergent_page_with(request.cursor.as_deref(), request.limit, request.per_memory)
        .map_err(|err| err.to_string())?;
    let (head, as_of) = (page.head_seq, page.retention_as_of_ms);
    let candidates: Vec<Value> = page
        .measured
        .iter()
        .chain(page.juxtaposition.iter())
        .map(|eval| divergent_json(&store, head, as_of, eval))
        .collect();
    let s = &page.summary;
    let mut admission = json!({
        "lens": "divergent",
        "admits": "pool pairs joined by no recorded edge of any kind in either direction (typed, legacy_inferred, anchored_to, anything) and never woven",
        "pathMin": "shortest undirected path over every recorded edge, radius 6; beyond it counts as 7",
        "divergence": "1 - |Nt(a) & Nt(b)| / sqrt(|Nt(a)| * |Nt(b)|), Nt = neighbor ids over touched / derived_from / closed_by edges",
        "lanes": "measured (both typed profiles exist): score = min(pathMin, 7) x divergence, best first, ties to the pair whose weaker side has more typed neighbors (min(|Nt(a)|, |Nt(b)|)), then ids. juxtaposition (a profile is empty): no score; a deterministic spread sampler picks pairs, preferring pairs beyond the radius",
        "measuredWindow": format!(
            "every typed member is measured: up to {MEASURED_MEMBER_CAP} members per window, in blocks seeded by the log head; the lane walks every block pair across pages (window {} of {} on this page)",
            s.measured_window_index + 1,
            s.measured_windows
        ),
        "perMemoryCap": per_memory_json(request.per_memory),
        "legacyEdges": "legacy_inferred edges only shorten pathMin: they can dampen a score or remove the one pair they join, never add a candidate or raise a score",
        "pool": pool_json(request, s.pool_size),
        "eligiblePairs": s.eligible_pairs,
        "headSeq": head,
        "neverUses": NEVER_USES,
    });
    if candidates.is_empty()
        && let Some(obj) = admission.as_object_mut()
    {
        let why = if s.pool_size < 2 {
            "the pool has fewer than two live memories for this scope and tag filter"
        } else if s.eligible_pairs == 0 {
            "every pool pair is already joined by a recorded edge or woven"
        } else {
            "this cursor has walked the whole schedule; omit it to start again"
        };
        obj.insert("emptyBecause".to_string(), json!(why));
    }
    Ok(json!({
        "mode": "propose",
        "lens": "divergent",
        "candidates": candidates,
        "laneCounts": { "measured": page.measured.len(), "juxtaposition": page.juxtaposition.len() },
        "eligiblePairs": {
            "total": s.eligible_pairs,
            "measured": s.measured_eligible_pairs,
            "juxtaposition": s.juxtaposition_eligible_pairs,
        },
        "juxtapositionNote": JUXTAPOSITION_NOTE,
        "summary": {
            "poolSize": s.pool_size,
            "nodesWithTypedProfile": s.nodes_with_typed_profile,
            "isolatedNodes": s.isolated_nodes,
            "legacyEdgesInPool": s.legacy_edges_in_pool,
            "legacyOnlyPairsInPool": s.legacy_only_pairs_in_pool,
            "typedEdgesInPool": s.typed_edges_in_pool,
            "measuredMembersEvaluated": s.measured_members_evaluated,
            "measuredMembersBeyondCap": s.measured_members_beyond_cap,
            "measuredWindows": s.measured_windows,
            "measuredWindowIndex": s.measured_window_index,
            "positionsScanned": s.positions_scanned,
        },
        "nextCursor": page.next_cursor,
        "scope": request.scope,
        "includeCrossScope": request.scope.is_none(),
        "headSeq": head,
        "retentionAsOfMs": as_of,
        "admission": admission,
        "evidenceStatus": "hypothesis",
        "globalNoveltyVerified": false,
        "claimBoundary": CLAIM_BOUNDARY,
    }))
}

pub fn propose(storage: &Storage, request: &ProposeRequest) -> Result<Value, String> {
    propose_with(memory(storage)?.as_ref(), request)
}

pub fn propose_with(memory: &StrataMemory, request: &ProposeRequest) -> Result<Value, String> {
    match request.lens {
        Lens::Bridge => Ok(propose_bridge(memory, request)),
        Lens::Divergent => propose_divergent(memory, request),
    }
}

pub fn reflex_line(storage: &Storage, event: &str) -> Option<String> {
    type ReflexLineCacheMap = HashMap<(PathBuf, String), (u64, Option<String>)>;
    static REFLEX_LINE_CACHE: OnceLock<Mutex<ReflexLineCacheMap>> = OnceLock::new();
    live_memory(storage)?;
    if !matches!(event, "Stop" | "SubagentStop") {
        return None;
    }
    let dir = storage.data_dir().to_path_buf();
    let head = crate::strata_memory::head_seq(storage);
    if let Some(h) = head {
        let cache = REFLEX_LINE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(guard) = cache.lock()
            && let Some((cached_head, cached_line)) = guard.get(&(dir.clone(), event.to_string()))
            && *cached_head == h
        {
            return cached_line.clone();
        }
    }
    let line = unclosed_reflex_line(storage).filter(|text| !text.is_empty());
    if let Some(h) = head {
        let cache = REFLEX_LINE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(mut guard) = cache.lock() {
            guard.insert((dir, event.to_string()), (h, line.clone()));
        }
    }
    line
}

fn unclosed_reflex_line(storage: &Storage) -> Option<String> {
    let memory = live_memory(storage)?;
    let store = memory.lock();
    let nodes = store.get_all_nodes_in_scope(vestige_core::DEFAULT_MEMORY_SCOPE);
    let closed: HashSet<&str> = nodes
        .iter()
        .flat_map(|n| n.tags.iter())
        .filter_map(|t| t.strip_prefix("closes:"))
        .collect();
    let open = nodes
        .iter()
        .filter(|n| n.is_live() && hypothesis_record(n) && !closed.contains(n.id.as_str()))
        .max_by_key(|n| n.created_at_ms)?;
    let id = &open.id;
    Some(format!(
        "GhostLink: hypothesis {id} is sealed and not closed. After the discriminator runs, weave the outcome with hypothesis_id=\"{id}\". recall(handle=\"{id}\")."
    ))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HypothesisCard {
    pub claim: String,
    pub bridge: String,
    pub discriminator: String,
    pub predict_if_true: String,
    pub predict_if_false: String,
}

fn card_field(name: &str, value: &str) -> Result<String, String> {
    let value = value.trim();
    let chars = value.chars().count();
    if chars == 0 || chars > CARD_MAX_CHARS {
        return Err(format!("{name} must be 1 to {CARD_MAX_CHARS} characters"));
    }
    if value.chars().any(char::is_control) {
        return Err(format!("{name} must not contain control characters"));
    }
    Ok(value.to_string())
}

fn hypothesis_parents(record: &NodeRecord) -> Option<(String, String)> {
    let mut first = None;
    let mut second = None;
    for tag in &record.tags {
        if let Some(id) = tag.strip_prefix("hyp-a:") {
            first = Some(id.to_string());
        } else if let Some(id) = tag.strip_prefix("hyp-b:") {
            second = Some(id.to_string());
        }
    }
    Some((first?, second?))
}

fn commitment_hash(a: &str, b: &str, card: &HypothesisCard, path: Option<&[PathStep]>) -> String {
    let mut body = format!(
        "v1\n{a}\n{b}\n{}\n{}\n{}\n{}\n{}\n",
        card.claim, card.bridge, card.discriminator, card.predict_if_true, card.predict_if_false
    );
    if let Some(steps) = path {
        body.push_str("witness:path\n");
        for step in steps {
            let _ = writeln!(
                body,
                "{}\t{}\t{}\t{}",
                step.from,
                step.kind,
                step.to,
                u8::from(step.reversed)
            );
        }
    } else {
        body.push_str("witness:none\n");
    }
    let digest = Sha256::digest(body.as_bytes());
    digest
        .iter()
        .fold(String::with_capacity(64), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
}

fn canonical_pair<'a>(
    op: &str,
    first_id: &'a str,
    second_id: &'a str,
) -> Result<(&'a str, &'a str), String> {
    let (f, s) = (first_id.trim(), second_id.trim());
    if f.is_empty() || s.is_empty() {
        return Err(format!("{op} needs first_id and second_id"));
    }
    if f == s {
        return Err(format!("{op} needs two distinct memories"));
    }
    Ok(if f <= s { (f, s) } else { (s, f) })
}

fn verify_payload_clean(
    op: &str,
    secret_what: &str,
    content: &str,
    tags: &[String],
) -> Result<(), String> {
    if !crate::tools::bot_fleet::scan_concealed_unicode(content).is_empty()
        || tags
            .iter()
            .any(|t| !crate::tools::bot_fleet::scan_concealed_unicode(t).is_empty())
    {
        return Err(format!(
            "GhostLink {op} rejected: concealed Unicode TAG/Bidi characters are forbidden in Strata"
        ));
    }
    let texts = std::iter::once(content).chain(tags.iter().map(String::as_str));
    if !blocking_secrets_in(texts).is_empty() {
        return Err(format!(
            "GhostLink {op} rejected: high-confidence secret detected in {secret_what} payload"
        ));
    }
    Ok(())
}

pub fn open(
    storage: &Storage,
    first_id: &str,
    second_id: &str,
    card: &HypothesisCard,
) -> Result<Value, String> {
    let card = HypothesisCard {
        claim: card_field("claim", &card.claim)?,
        bridge: card_field("bridge", &card.bridge)?,
        discriminator: card_field("discriminator", &card.discriminator)?,
        predict_if_true: card_field("predict_if_true", &card.predict_if_true)?,
        predict_if_false: card_field("predict_if_false", &card.predict_if_false)?,
    };
    let (a, b) = canonical_pair("open", first_id, second_id)?;
    let memory = memory(storage)?;
    let mut store = memory.lock();
    for id in [a, b] {
        let record = store
            .get_node(id)
            .filter(retrievable)
            .ok_or_else(|| format!("memory not found or retired: {id}"))?;
        if composition_pair(&record).is_some() || hypothesis_record(&record) {
            return Err(format!(
                "{id} is a composition or a hypothesis; open seals two memories"
            ));
        }
    }
    let snapshot = store.ghost_snapshot(PoolFilter::default());
    if snapshot.is_woven(a, b) {
        return Err(
            "this pair is already woven; open seals a pair that has not been tested".into(),
        );
    }
    let path = snapshot.admitting_path(a, b);
    let hash = commitment_hash(a, b, &card, path.as_deref());
    let commit_tag = format!("commit:{hash}");
    let scope = store.node_record(a).map_or_else(
        || vestige_core::DEFAULT_MEMORY_SCOPE.to_string(),
        |r| r.scope.clone(),
    );
    let witness = if path.is_some() {
        "admitting_path"
    } else {
        "no_admitting_path"
    };
    let hops = path.as_ref().map(Vec::len);
    let path_val = path
        .as_ref()
        .map_or_else(|| json!([]), |s| Value::Array(path_json(s)));
    if let Some(existing) = store
        .get_all_nodes_in_scope(&scope)
        .into_iter()
        .find(|n| n.is_live() && hypothesis_record(n) && n.tags.iter().any(|t| t == &commit_tag))
    {
        return Ok(json!({
            "mode": "open",
            "decision": "already_open",
            "nodeId": existing.id,
            "commitment": hash,
            "firstId": a,
            "secondId": b,
            "witness": witness,
            "hops": hops,
            "path": path_val,
            "pairStillProposed": true,
            "note": "This card was already sealed at this log. The pair stays never-composed until weave closes it.",
        }));
    }
    drop(snapshot);
    let witness_line = path.as_ref().map_or_else(
        || "Witness: no admitting path within 3 hops.".to_string(),
        |steps| format!("Witness: admitting path of {} hop(s).", steps.len()),
    );
    let content = format!(
        "GhostLink hypothesis {a} {b} commitment {hash}.\n{witness_line}\nClaim: {}\nBridge: {}\nDiscriminator: {}\nPredict if true: {}\nPredict if false: {}",
        card.claim, card.bridge, card.discriminator, card.predict_if_true, card.predict_if_false
    );
    let tags = vec![
        GHOSTLINK_TAG.to_string(),
        HYPOTHESIS_TAG.to_string(),
        commit_tag,
        format!("hyp-a:{a}"),
        format!("hyp-b:{b}"),
    ];
    verify_payload_clean("open", "hypothesis", &content, &tags)?;
    let (record_id, effect) = store
        .ingest_in_scope_with_receipt(
            strata::store::IngestInput {
                content,
                source: Some(SourceKey {
                    system: format!("{HYPOTHESIS_SOURCE_PREFIX}{hash}"),
                    project: String::new(),
                    id: hash.clone(),
                }),
                source_updated_at_ms: None,
                node_type: HYPOTHESIS_NODE_TYPE.to_string(),
                tags,
                created_at_ms: Some(Utc::now().timestamp_millis()),
                valid_from_ms: None,
                valid_until_ms: None,
            },
            &scope,
        )
        .map_err(|err| map_store(err).to_string())?;
    Ok(json!({
        "mode": "open",
        "decision": "sealed",
        "nodeId": record_id,
        "commitment": hash,
        "firstId": a,
        "secondId": b,
        "witness": witness,
        "hops": hops,
        "path": path_val,
        "receipts": [{ "write": "hypothesis", "id": record_id, "receiptId": receipt_id_for(effect) }],
        "pairStillProposed": true,
        "globalNoveltyVerified": false,
        "note": "Sealed before the test. No admitting edge was written, so both lenses still propose the pair. weave with hypothesis_id closes it; the outcome enum is the tool's, not this card's.",
    }))
}

pub fn weave(
    storage: &Storage,
    first_id: &str,
    second_id: &str,
    outcome_type: &str,
    lens: Option<&str>,
) -> Result<Value, String> {
    weave_with_evidence(storage, first_id, second_id, outcome_type, lens, &[])
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalEvidence {
    pub url: String,
    pub sha256: String,
    pub retrieved_at_ms: i64,
    pub note: Option<String>,
    pub span_sha256: Option<String>,
    pub span_start: Option<u64>,
    pub span_end: Option<u64>,
}

pub fn parse_evidence(raw: Option<&Value>) -> Result<Vec<ExternalEvidence>, String> {
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    let entries = raw
        .as_array()
        .ok_or("evidence must be an array of {url, sha256, retrievedAt, note}")?;
    if entries.len() > MAX_WEAVE_EVIDENCE {
        return Err(format!(
            "at most {MAX_WEAVE_EVIDENCE} evidence entries per weave"
        ));
    }
    let now_ms = Utc::now().timestamp_millis();
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        let url = entry
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if !(url.starts_with("https://") || url.starts_with("http://"))
            || url.len() > 2048
            || url.chars().any(char::is_whitespace)
        {
            return Err(format!(
                "evidence url must be an http(s) URL of at most 2048 characters: {url:?}"
            ));
        }
        let sha256 = entry
            .get("sha256")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "evidence sha256 must be 64 hex characters (the hash of the fetched content) for {url}"
            ));
        }
        let retrieved = entry
            .get("retrievedAt")
            .and_then(Value::as_str)
            .unwrap_or("");
        let retrieved_at_ms = DateTime::parse_from_rfc3339(retrieved)
            .map_err(|_| format!("evidence retrievedAt must be an RFC 3339 time for {url}"))?
            .timestamp_millis();
        if retrieved_at_ms > now_ms + 300_000 {
            return Err(format!("evidence retrievedAt is in the future for {url}"));
        }
        let note = entry
            .get("note")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|n| !n.is_empty());
        if note.is_some_and(|n| n.chars().count() > 500) {
            return Err(format!(
                "evidence note must be at most 500 characters for {url}"
            ));
        }
        if out.iter().any(|e: &ExternalEvidence| e.sha256 == sha256) {
            return Err(format!("evidence sha256 {sha256} is listed twice"));
        }
        let span = parse_span(entry, url)?;
        out.push(ExternalEvidence {
            url: url.to_string(),
            sha256,
            retrieved_at_ms,
            note: note.map(str::to_owned),
            span_sha256: span.as_ref().map(|s| s.0.clone()),
            span_start: span.as_ref().map(|s| s.1),
            span_end: span.as_ref().map(|s| s.2),
        });
    }
    Ok(out)
}

pub fn weave_closing(
    storage: &Storage,
    first_id: &str,
    second_id: &str,
    outcome_type: &str,
    lens: Option<&str>,
    evidence: &[ExternalEvidence],
    hypothesis_id: Option<&str>,
) -> Result<Value, String> {
    weave_with(
        memory(storage)?.as_ref(),
        first_id,
        second_id,
        outcome_type,
        lens,
        evidence,
        hypothesis_id,
    )
}

pub fn weave_with_evidence(
    storage: &Storage,
    first_id: &str,
    second_id: &str,
    outcome_type: &str,
    lens: Option<&str>,
    evidence: &[ExternalEvidence],
) -> Result<Value, String> {
    weave_closing(
        storage,
        first_id,
        second_id,
        outcome_type,
        lens,
        evidence,
        None,
    )
}

fn parse_span(entry: &Value, url: &str) -> Result<Option<(String, u64, u64)>, String> {
    let sha = entry.get("spanSha256").and_then(Value::as_str);
    let start = entry.get("spanStart").and_then(Value::as_u64);
    let end = entry.get("spanEnd").and_then(Value::as_u64);
    if sha.is_none() && start.is_none() && end.is_none() {
        return Ok(None);
    }
    let sha = sha.unwrap_or("").trim().to_ascii_lowercase();
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "evidence spanSha256 must be 64 hex characters for {url}"
        ));
    }
    let (Some(start), Some(end)) = (start, end) else {
        return Err(format!(
            "evidence spanStart and spanEnd are required with spanSha256 for {url}"
        ));
    };
    if end <= start || end - start > 1_000_000 {
        return Err(format!(
            "evidence span must be a non-empty range of at most 1000000 bytes for {url}"
        ));
    }
    Ok(Some((sha, start, end)))
}

fn composition_content(
    a: &str,
    b: &str,
    outcome_type: &str,
    lens: &str,
    evidence: &[ExternalEvidence],
) -> String {
    let mut content =
        format!("GhostLink composition of {a} and {b}. Outcome: {outcome_type}. Lens: {lens}.");
    if !evidence.is_empty() {
        content.push_str("\nEvidence:");
        for e in evidence {
            let when = DateTime::from_timestamp_millis(e.retrieved_at_ms)
                .map_or_default(|t| t.to_rfc3339_opts(SecondsFormat::Secs, true));
            let _ = write!(
                content,
                "\n- {} sha256:{} retrieved {when}",
                e.url, e.sha256
            );
            if let (Some(span), Some(start), Some(end)) = (&e.span_sha256, e.span_start, e.span_end)
            {
                let _ = write!(content, " span:{span} [{start},{end})");
            }
            if let Some(note) = &e.note {
                let _ = write!(content, " ({note})");
            }
        }
    }
    content
}

fn evidence_json(evidence: &[ExternalEvidence]) -> Value {
    Value::Array(
        evidence
            .iter()
            .map(|e| {
                json!({
                    "url": e.url,
                    "sha256": e.sha256,
                    "retrievedAtMs": e.retrieved_at_ms,
                    "note": e.note,
                    "tag": format!("{EVIDENCE_TAG_PREFIX}{}", e.sha256),
                    "spanSha256": e.span_sha256,
                    "spanStart": e.span_start,
                    "spanEnd": e.span_end,
                })
            })
            .collect(),
    )
}

pub fn weave_with(
    memory: &StrataMemory,
    first_id: &str,
    second_id: &str,
    outcome_type: &str,
    lens: Option<&str>,
    evidence: &[ExternalEvidence],
    hypothesis_id: Option<&str>,
) -> Result<Value, String> {
    if !OUTCOME_TYPES.contains(&outcome_type) {
        return Err(format!("unsupported outcome_type: {outcome_type}"));
    }
    let lens = match lens.map(str::trim) {
        None | Some("") => "unknown",
        Some("bridge") => "bridge",
        Some("divergent") => "divergent",
        Some(other) => {
            return Err(format!(
                "unknown lens '{other}'; use 'bridge' or 'divergent'"
            ));
        }
    };
    let (a, b) = canonical_pair("weave", first_id, second_id)?;
    let mut store = memory.lock();
    for id in [a, b] {
        let record = store
            .get_node(id)
            .filter(retrievable)
            .ok_or_else(|| format!("memory not found or retired: {id}"))?;
        if composition_pair(&record).is_some() {
            return Err(format!(
                "{id} is a composition record; weave composes two memories"
            ));
        }
    }
    let scope = store.node_record(a).map_or_else(
        || vestige_core::DEFAULT_MEMORY_SCOPE.to_string(),
        |r| r.scope.clone(),
    );
    let hypothesis_id = hypothesis_id.map(str::trim).filter(|id| !id.is_empty());
    if let Some(id) = hypothesis_id {
        let record = store
            .get_node(id)
            .filter(retrievable)
            .ok_or_else(|| format!("hypothesis not found or retired: {id}"))?;
        if !hypothesis_record(&record) {
            return Err(format!("{id} is not a sealed GhostLink hypothesis"));
        }
        let parents = hypothesis_parents(&record)
            .ok_or_else(|| format!("{id} does not name the pair it was sealed for"))?;
        if parents != (a.to_string(), b.to_string()) {
            return Err(format!(
                "hypothesis {id} was sealed for {} and {}, not {a} and {b}",
                parents.0, parents.1
            ));
        }
        let closes = format!("closes:{id}");
        if store
            .get_all_nodes_in_scope(&scope)
            .iter()
            .any(|n| n.tags.iter().any(|t| t == &closes))
        {
            return Err(format!("hypothesis {id} is already closed"));
        }
    }
    let content = composition_content(a, b, outcome_type, lens, evidence);
    let tags: Vec<String> = [
        GHOSTLINK_TAG.to_string(),
        WEAVE_TAG.to_string(),
        format!("{OUTCOME_TAG_PREFIX}{outcome_type}"),
        format!("{LENS_TAG_PREFIX}{lens}"),
    ]
    .into_iter()
    .chain(
        evidence
            .iter()
            .map(|e| format!("{EVIDENCE_TAG_PREFIX}{}", e.sha256)),
    )
    .chain(evidence.iter().filter_map(|e| {
        e.span_sha256
            .as_ref()
            .map(|s| format!("{SPAN_TAG_PREFIX}{s}"))
    }))
    .chain(hypothesis_id.map(|id| format!("closes:{id}")))
    .collect();
    verify_payload_clean("weave", "composition/evidence", &content, &tags)?;
    let now = Utc::now().timestamp_millis();
    let (record_id, record_effect) = store
        .ingest_in_scope_with_receipt(
            strata::store::IngestInput {
                content,
                source: Some(SourceKey {
                    system: weave_source(a, b),
                    project: String::new(),
                    id: String::new(),
                }),
                source_updated_at_ms: None,
                node_type: COMPOSITION_NODE_TYPE.to_string(),
                tags,
                created_at_ms: Some(now),
                valid_from_ms: None,
                valid_until_ms: None,
            },
            &scope,
        )
        .map_err(|err| map_store(err).to_string())?;
    let mut receipts = vec![json!({
        "write": "composition_record",
        "id": record_id,
        "receiptId": receipt_id_for(record_effect),
    })];
    let make_edge = |target: &str, kind: EdgeKind| ConnectionRecord {
        source_id: record_id.clone(),
        target_id: target.to_string(),
        strength_milli: 1000,
        link_type: kind.as_str().to_string(),
        meta_sha: None,
        created_at_ms: now,
        activation_count: 0,
    };
    for member in [a, b] {
        match store.save_connection(&make_edge(member, EdgeKind::DerivedFrom)) {
            Ok(effect) => receipts.push(json!({
                "write": "derived_from",
                "source": record_id,
                "target": member,
                "receiptId": receipt_id_for(effect),
            })),
            Err(err) => {
                return Err(format!(
                    "weave recorded {record_id} ({}) but its derived_from edge to {member} was not admitted: {}; the record weaves nothing until the pair is woven again",
                    receipt_id_for(record_effect),
                    map_store(err)
                ));
            }
        }
    }
    if let Some(id) = hypothesis_id {
        let entry = match store.save_connection(&make_edge(id, EdgeKind::EvidenceOf)) {
            Ok(effect) => json!({
                "write": "evidence_of", "source": record_id, "target": id, "receiptId": receipt_id_for(effect),
            }),
            Err(err) => json!({
                "write": "evidence_of", "source": record_id, "target": id, "error": map_store(err).to_string(),
            }),
        };
        receipts.push(entry);
    }
    let snapshot = store.ghost_snapshot(PoolFilter::default());
    let mut pair_records: Vec<&CompositionRecord> = snapshot
        .records()
        .iter()
        .filter(|r| r.complete && r.first_id == a && r.second_id == b)
        .collect();
    newest_first(&mut pair_records);
    let mut pair_outcomes: Vec<String> = pair_records
        .iter()
        .filter_map(|r| r.outcome_type.clone())
        .collect();
    pair_outcomes.sort();
    pair_outcomes.dedup();
    let records_json: Vec<Value> = pair_records
        .iter()
        .map(|r| record_json(&store, r))
        .collect();
    Ok(json!({
        "mode": "weave",
        "decision": "woven",
        "evidence": evidence_json(evidence),
        "nodeId": record_id,
        "recordId": record_id,
        "firstId": a,
        "secondId": b,
        "outcomeType": outcome_type,
        "lens": lens,
        "hypothesisId": hypothesis_id,
        "scope": scope,
        "receipts": receipts,
        "pairRecords": records_json,
        "pairOutcomes": pair_outcomes,
        "outcomeSignal": outcome_signal(&pair_outcomes),
        "headSeq": snapshot.head_seq(),
        "note": "The pair is woven: both lenses now exclude it, and each member's typed profile gains this record through derived_from. Suppress or undo the record to unweave it.",
    }))
}

pub fn inspect(
    storage: &Storage,
    view: &str,
    event_id: Option<&str>,
    memory_id: Option<&str>,
    limit: usize,
) -> Result<Value, String> {
    let memory = memory(storage)?;
    let store = memory.lock();
    let snapshot = store.ghost_snapshot(PoolFilter::default());
    let records = snapshot.records();
    match view {
        "recent" => {
            let mut all: Vec<&CompositionRecord> = records.iter().collect();
            newest_first(&mut all);
            let events: Vec<Value> = all
                .iter()
                .take(limit)
                .map(|r| record_json(&store, r))
                .collect();
            Ok(json!({ "view": "recent", "events": events, "headSeq": snapshot.head_seq() }))
        }
        "get" => {
            let id = event_id
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .ok_or("event_id (a composition record id) is required for inspect view 'get'")?;
            let record = records
                .iter()
                .find(|r| r.id == id)
                .ok_or_else(|| format!("composition record not found: {id}"))?;
            let members: Vec<Value> = [&record.first_id, &record.second_id]
                .iter()
                .map(|member| {
                    let node = store.node_record(member).filter(|r| retrievable(r));
                    json!({
                        "memoryId": member,
                        "live": node.is_some(),
                        "nodeType": node.as_ref().map(|r| r.node_type.clone()),
                        "scope": node.as_ref().map(|r| r.scope.clone()),
                        "preview": node.as_ref().map(|r| preview(&r.content)),
                        "edge": "derived_from",
                    })
                })
                .collect();
            Ok(json!({
                "view": "get",
                "event": record_json(&store, record),
                "members": members,
                "outcomes": record.outcome_type.iter().map(|o| json!({ "outcomeType": o })).collect::<Vec<_>>(),
                "headSeq": snapshot.head_seq(),
            }))
        }
        "memory" | "neighbors" => {
            let id = memory_id
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .ok_or_else(|| format!("memory_id is required for inspect view '{view}'"))?;
            let mut involving: Vec<&CompositionRecord> = records
                .iter()
                .filter(|r| r.first_id == id || r.second_id == id)
                .collect();
            newest_first(&mut involving);
            if view == "memory" {
                let events: Vec<Value> = involving
                    .iter()
                    .take(limit)
                    .map(|r| record_json(&store, r))
                    .collect();
                return Ok(json!({
                    "view": "memory",
                    "memoryId": id,
                    "events": events,
                    "headSeq": snapshot.head_seq(),
                }));
            }
            let mut by_partner: BTreeMap<String, PartnerTally> = BTreeMap::new();
            for record in involving.iter().filter(|r| r.complete) {
                let partner = if record.first_id == id {
                    &record.second_id
                } else {
                    &record.first_id
                };
                let entry = by_partner
                    .entry(partner.clone())
                    .or_insert_with(|| (0, Vec::new(), record.id.clone()));
                entry.0 += 1;
                if let Some(outcome) = &record.outcome_type
                    && !entry.1.contains(outcome)
                {
                    entry.1.push(outcome.clone());
                }
            }
            let mut neighbors: Vec<(String, PartnerTally)> = by_partner.into_iter().collect();
            neighbors.sort_by(|a, b| b.1.0.cmp(&a.1.0).then_with(|| a.0.cmp(&b.0)));
            let neighbors: Vec<Value> = neighbors
                .into_iter()
                .take(limit)
                .map(|(partner, (count, mut outcomes, latest))| {
                    outcomes.sort();
                    json!({
                        "memoryId": partner,
                        "composedCount": count,
                        "outcomes": outcomes,
                        "latestRecordId": latest,
                        "nodeType": node_type_of(&store, &partner),
                    })
                })
                .collect();
            Ok(json!({
                "view": "neighbors",
                "memoryId": id,
                "neighbors": neighbors,
                "headSeq": snapshot.head_seq(),
            }))
        }
        other => Err(format!(
            "Invalid view '{other}' for mode 'inspect'. Allowed: recent, get, memory, neighbors."
        )),
    }
}

pub fn bounty(storage: &Storage, request: &ProposeRequest) -> Result<Value, String> {
    let memory = memory(storage)?;
    let (lanes, head) = {
        let store = memory.lock();
        let snapshot = store.ghost_snapshot(PoolFilter::default());
        let mut records: Vec<&CompositionRecord> = snapshot
            .records()
            .iter()
            .filter(|r| {
                r.complete
                    && request.scope.as_deref().is_none_or(|s| r.scope == s)
                    && (request.tags.is_empty()
                        || [&r.first_id, &r.second_id].iter().any(|m| {
                            store
                                .node_record(m)
                                .is_some_and(|n| n.tags.iter().any(|t| request.tags.contains(t)))
                        }))
            })
            .collect();
        newest_first(&mut records);
        let lane = |keep: fn(&str) -> bool| -> Vec<Value> {
            records
                .iter()
                .filter(|r| r.outcome_type.as_deref().is_some_and(keep))
                .take(request.limit)
                .map(|r| record_json(&store, r))
                .collect()
        };
        let already: Vec<Value> = records
            .iter()
            .take(request.limit)
            .map(|r| record_json(&store, r))
            .collect();
        let closed = lane(|o| {
            matches!(
                o,
                "dead_end"
                    | "rejected"
                    | "bad_severity"
                    | "closed_by_scope"
                    | "closed_by_duplicate"
                    | "closed_by_false_assumption"
                    | "closed_by_user"
                    | "expired_lane"
            )
        });
        let duplicate = lane(|o| matches!(o, "duplicate_risk" | "closed_by_duplicate"));
        let needs_poc = lane(|o| o == "needs_poc");
        ((already, closed, duplicate, needs_poc), snapshot.head_seq())
    };
    let never = propose_bridge(
        &memory,
        &ProposeRequest {
            lens: Lens::Bridge,
            ..request.clone()
        },
    );
    let never_lanes = never
        .get("candidates")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let top: Vec<Value> = never_lanes.iter().take(3).cloned().collect();
    let (already, closed, duplicate, needs_poc) = lanes;
    Ok(json!({
        "mode": "bounty",
        "alreadyComposedLanes": already,
        "neverComposedLanes": never_lanes,
        "closedDoors": closed,
        "duplicateRiskLanes": duplicate,
        "needsPocLanes": needs_poc,
        "topWeirdCombinations": top,
        "admission": never.get("admission").cloned().unwrap_or(Value::Null),
        "headSeq": head,
        "guardrails": [
            "never-composed lane is not a finding",
            "composition score is not severity",
            "submit/reportable still needs source refs, scope fit, and PoC evidence"
        ],
    }))
}

pub fn explore(
    storage: &Storage,
    kind: &str,
    from: &str,
    to: Option<&str>,
    limit: usize,
) -> Result<Value, String> {
    let memory = memory(storage)?;
    let store = memory.lock();
    let from = from.trim();
    let live = |id: &str| store.node_record(id).is_some_and(retrievable);
    let snapshot = store.ghost_snapshot(PoolFilter::default());
    let describe = |id: &str| -> Value {
        match store.node_record(id).filter(|r| retrievable(r)) {
            Some(r) => {
                json!({ "memory_id": id, "nodeType": &r.node_type, "memory_preview": preview(&r.content) })
            }
            None => json!({ "memory_id": id, "nodeType": Value::Null, "artifact": true }),
        }
    };
    let edge_strength = |src: &str, dst: &str, edge_kind: &str| -> f64 {
        let milli = snapshot
            .recorded_strengths(src)
            .get(&(dst.to_string(), edge_kind.to_string()))
            .copied()
            .unwrap_or(1000);
        i64_to_f64(milli) / 1000.0
    };
    let basis = "recorded typed vocabulary edges only (legacy_inferred excluded); shortest paths break ties by id";
    match kind {
        "chain" => {
            let to = to
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .ok_or("'to' is required for chain")?;
            let path = (live(from) && live(to))
                .then(|| snapshot.recorded_path(from, to, EXPLORE_MAX_HOPS))
                .flatten();
            if let Some(path) = path {
                let strengths: Vec<f64> = path
                    .iter()
                    .map(|s| edge_strength(&s.from, &s.to, &s.kind))
                    .collect();
                let confidence = if strengths.is_empty() {
                    1.0
                } else {
                    let count = u32::try_from(strengths.len()).unwrap_or(u32::MAX);
                    strengths
                        .iter()
                        .product::<f64>()
                        .powf(1.0 / f64::from(count))
                };
                let mut origin = describe(from);
                if let Some(obj) = origin.as_object_mut() {
                    obj.insert("connection_type".to_string(), json!("origin"));
                    obj.insert("reversed".to_string(), json!(false));
                    obj.insert("connection_strength".to_string(), json!(1.0));
                    obj.insert("reasoning".to_string(), json!("origin of the chain"));
                }
                let steps: Vec<Value> = std::iter::once(origin)
                    .chain(path.iter().zip(&strengths).map(|(step, strength)| {
                        let mut item = describe(&step.to);
                        if let Some(obj) = item.as_object_mut() {
                            obj.insert("connection_type".to_string(), json!(step.kind));
                            obj.insert("reversed".to_string(), json!(step.reversed));
                            obj.insert("connection_strength".to_string(), json!(strength));
                            let why = if step.reversed {
                                format!("recorded {} edge, walked from its target", step.kind)
                            } else {
                                format!("recorded {} edge", step.kind)
                            };
                            obj.insert("reasoning".to_string(), json!(why));
                        }
                        item
                    }))
                    .collect();
                Ok(json!({
                    "action": "chain",
                    "from": from,
                    "to": to,
                    "steps": steps,
                    "path": path_json(&path),
                    "total_hops": path.len(),
                    "confidence": confidence,
                    "basis": basis,
                    "headSeq": snapshot.head_seq(),
                }))
            } else {
                let reason = if !live(from) {
                    format!("'from' {from} is not a live memory")
                } else if live(to) {
                    format!(
                        "no recorded typed path within {EXPLORE_MAX_HOPS} hops between these memories"
                    )
                } else {
                    format!("'to' {to} is not a live memory")
                };
                Ok(json!({
                    "action": "chain",
                    "from": from,
                    "to": to,
                    "steps": [],
                    "message": "No chain found between these memories",
                    "reason": reason,
                    "basis": basis,
                    "headSeq": snapshot.head_seq(),
                }))
            }
        }
        "associations" => {
            let (typed, legacy) = if live(from) {
                let legacy = snapshot
                    .recorded_neighbors(from, true)
                    .iter()
                    .filter(|(_, k, _)| k == LEGACY_INFERRED)
                    .count();
                (snapshot.recorded_neighbors(from, false), legacy)
            } else {
                (Vec::new(), 0)
            };
            let associations: Vec<Value> = typed
                .iter()
                .take(limit)
                .map(|(neighbor, kind, forward)| {
                    let mut item = describe(neighbor);
                    if let Some(obj) = item.as_object_mut() {
                        obj.insert(
                            "strength".to_string(),
                            json!(edge_strength(from, neighbor, kind)),
                        );
                        obj.insert("link_type".to_string(), json!(kind));
                        obj.insert(
                            "direction".to_string(),
                            json!(if *forward { "outgoing" } else { "incoming" }),
                        );
                        obj.insert("source".to_string(), json!("recorded_edge"));
                    }
                    item
                })
                .collect();
            Ok(json!({
                "action": "associations",
                "from": from,
                "associations": associations,
                "count": associations.len(),
                "legacyInferredExcluded": legacy,
                "basis": basis,
                "headSeq": snapshot.head_seq(),
            }))
        }
        "bridges" => {
            let to = to
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .ok_or("'to' is required for bridges")?;
            let bridges = if live(from) && live(to) {
                snapshot.recorded_bridges(from, to, EXPLORE_MAX_HOPS)
            } else {
                Vec::new()
            };
            let details: Vec<Value> = bridges
                .iter()
                .take(limit)
                .map(|(id, hops)| {
                    let mut item = describe(id);
                    if let Some(obj) = item.as_object_mut() {
                        obj.insert("hopsFromSource".to_string(), json!(hops));
                    }
                    item
                })
                .collect();
            let ids: Vec<&str> = bridges
                .iter()
                .take(limit)
                .map(|(id, _)| id.as_str())
                .collect();
            Ok(json!({
                "action": "bridges",
                "from": from,
                "to": to,
                "bridges": ids,
                "bridgeDetails": details,
                "count": ids.len(),
                "basis": basis,
                "headSeq": snapshot.head_seq(),
            }))
        }
        other => Err(format!(
            "Invalid kind '{other}' for mode 'explore'. Allowed: chain, associations, bridges."
        )),
    }
}

pub fn predict(storage: &Storage, context: Option<&Value>) -> Result<Value, String> {
    let has_topics = context
        .and_then(|c| c.get("current_topics"))
        .and_then(Value::as_array)
        .is_some_and(|ts| {
            ts.iter()
                .any(|t| t.as_str().is_some_and(|s| !s.trim().is_empty()))
        });
    if has_topics {
        return Err(similarity("predict current_topics").to_string());
    }
    let memory = memory(storage)?;
    let store = memory.lock();
    let file = context
        .and_then(|c| c.get("current_file"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|f| !f.is_empty());
    let mut predictions: Vec<(f64, String, Value)> = Vec::new();
    if let Some(file) = file {
        for record in store.nodes().into_iter().filter(retrievable) {
            if let Some(anchor) = store
                .anchors_for(&record.id)
                .into_iter()
                .find(|a| a.file_path == file)
            {
                let retention = retrievability_of(&store, &record.id);
                predictions.push((
                    retention,
                    record.id.clone(),
                    json!({
                        "memory_id": record.id,
                        "content_preview": preview(&record.content),
                        "confidence": retention,
                        "reasoning": "code anchor on current_file (exact path)",
                        "anchorId": anchor.id,
                        "symbol": anchor.symbol,
                    }),
                ));
            }
        }
    }
    predictions.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let predictions: Vec<Value> = predictions
        .into_iter()
        .take(20)
        .map(|(_, _, v)| v)
        .collect();
    Ok(json!({
        "predictions": predictions,
        "suggestions": [],
        "speculative": [],
        "top_interests": [],
        "prediction_accuracy": Value::Null,
        "predict_degraded": false,
        "basis": "Strata: exact code anchors on context.current_file, ranked by FSRS retention. The learned interest model (query text) is not consulted, and current_topics returns similarity_disabled.",
    }))
}

pub fn harden(storage: &Storage, seeds: &[HardenSeed]) -> Result<Vec<Value>, String> {
    Ok(harden_with(memory(storage)?.as_ref(), seeds))
}

pub fn harden_with(memory: &StrataMemory, seeds: &[HardenSeed]) -> Vec<Value> {
    let mut store = memory.lock();
    let now = Utc::now().timestamp_millis();
    let mut present: HashMap<String, String> = HashMap::new();
    for record in store.nodes().into_iter().filter(retrievable) {
        if let Some(key) = &record.source
            && key.system.starts_with(HARDEN_SOURCE_PREFIX)
            && key.project.is_empty()
        {
            present
                .entry(key.system.clone())
                .or_insert_with(|| record.id.clone());
        }
    }
    seeds
        .iter()
        .map(|seed| {
            let source = format!("{HARDEN_SOURCE_PREFIX}{}", seed.law_id);
            if let Some(id) = present.get(&source) {
                return json!({
                    "lawId": seed.law_id,
                    "name": seed.name,
                    "decision": "already_present",
                    "id": id,
                    "receiptId": store.origin_seq(id).map(receipt_id_for),
                });
            }
            let mut all_texts = vec![seed.law_id.as_str(), seed.name.as_str(), seed.content.as_str()];
            all_texts.extend(seed.tags.iter().map(String::as_str));
            if let Some(bad_u) = all_texts.iter().find_map(|t| {
                crate::tools::bot_fleet::scan_concealed_unicode(t).into_iter().next()
            }) {
                return json!({
                    "lawId": seed.law_id,
                    "name": seed.name,
                    "decision": "failed",
                    "error": format!("UNICODE_CONCEALMENT_REJECTED: {} ({})", bad_u.kind, bad_u.codepoint),
                });
            }
            let secrets = blocking_secrets_in(all_texts);
            if !secrets.is_empty() {
                return json!({
                    "lawId": seed.law_id,
                    "name": seed.name,
                    "decision": "failed",
                    "error": format!("law text looks like a secret ({}); not written", secrets.join(", ")),
                });
            }
            match store.ingest_in_scope_with_receipt(
                strata::store::IngestInput {
                    content: seed.content.clone(),
                    source: Some(SourceKey {
                        system: source,
                        project: String::new(),
                        id: seed.law_id.clone(),
                    }),
                    source_updated_at_ms: None,
                    node_type: "pattern".to_string(),
                    tags: seed.tags.clone(),
                    created_at_ms: Some(now),
                    valid_from_ms: None,
                    valid_until_ms: None,
                },
                vestige_core::DEFAULT_MEMORY_SCOPE,
            ) {
                Ok((id, effect)) => json!({
                    "lawId": seed.law_id,
                    "name": seed.name,
                    "decision": "seeded",
                    "id": id,
                    "receiptId": receipt_id_for(effect),
                }),
                Err(err) => json!({
                    "lawId": seed.law_id,
                    "name": seed.name,
                    "decision": "failed",
                    "error": map_store(err).to_string(),
                }),
            }
        })
        .collect()
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    reason = "unit tests assert store setup and reflex_line guarantees directly"
)]
mod tests {
    use chrono::Utc;
    use tempfile::tempdir;
    use vestige_core::{ConnectionRecord, IngestInput};

    use super::{Lens, ProposeRequest, propose, reflex_line};

    #[test]
    fn reflex_line_never_emits_compose_prompts_on_preinvocation_or_session_start() {
        let dir = tempdir().expect("tempdir");
        let storage = crate::strata_memory::open(dir.path()).expect("open strata");
        let first = storage
            .ingest(IngestInput {
                content: "First causal invariant on settlement epoch verification.".to_string(),
                node_type: "decision".to_string(),
                tags: vec!["settlement-a".to_string()],
                ..Default::default()
            })
            .expect("ingest first")
            .id;
        let second = storage
            .ingest(IngestInput {
                content: "Second causal invariant linking retry closure back to epoch check."
                    .to_string(),
                node_type: "decision".to_string(),
                tags: vec!["settlement-b".to_string()],
                ..Default::default()
            })
            .expect("ingest second")
            .id;
        let now = Utc::now();
        storage
            .save_connection(&ConnectionRecord {
                source_id: first,
                target_id: second,
                strength: 0.9,
                link_type: "closed_by".to_string(),
                created_at: now,
                last_activated: now,
                activation_count: 1,
            })
            .expect("save closed_by edge");

        let proposed = propose(
            storage.as_ref(),
            &ProposeRequest {
                lens: Lens::Bridge,
                scope: Some(vestige_core::DEFAULT_MEMORY_SCOPE.to_string()),
                tags: Vec::new(),
                limit: 1,
                cursor: None,
                per_memory: 1,
            },
        )
        .expect("bridge propose");
        assert!(
            !proposed["candidates"]
                .as_array()
                .expect("candidates array")
                .is_empty(),
            "expected bridgeable pair so UserPromptSubmit/SessionStart suppression is non-vacuous: {proposed}"
        );

        assert!(
            reflex_line(storage.as_ref(), "UserPromptSubmit").is_none(),
            "UserPromptSubmit must not emit GhostLink: compose spam"
        );
        assert!(
            reflex_line(storage.as_ref(), "SessionStart").is_none(),
            "SessionStart must not emit GhostLink: compose spam"
        );
    }
}
