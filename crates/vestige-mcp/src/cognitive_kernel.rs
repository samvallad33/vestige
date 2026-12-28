//! Closed-Loop Deterministic Cognitive Kernel for Vestige.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strata::causal_math::wave15_ceiling::{ReflexPostVerdict, verify_post_generation};
use strata::causal_math::wave16_algebra::galois_attribute_closure;
use strata::episodic::wave8_physics::{
    ExclusiveSlotRegister, PacketAdmission, destructive_interference_admit,
};
use strata::episodic::wave9_chemistry::{ChiralRoleBinding, evaluate_titration_threshold};
use strata::runtime::analytics_w20_22::{ReconsolidationGate, ochiai_failure_spectrum};
use strata::runtime::distributed_w23::{
    CausalVectorClock, CognitiveBranchDag, correction_ripple_targets,
};
use vestige_core::{ConnectionRecord, KnowledgeNode, SecretPolicy, Storage};
use vestige_hook::passport::{
    AnchorWatchRegistry, CapabilityContext, Caveat, ChildTrailEdge, ProvenanceRecord,
    StaleAnchorAlert, SubagentPassport, VoiceRole, check_claim_against_memories, fold_child_trail,
    verify_completion_claim, verify_supersession,
};

#[path = "cognitive_kernel/blast.rs"]
mod blast;
#[path = "cognitive_kernel/focus_inventory.rs"]
mod focus_inventory;
#[path = "cognitive_kernel/hydrate.rs"]
mod hydrate;
#[path = "cognitive_kernel/ingest.rs"]
mod ingest;
#[path = "cognitive_kernel/laws.rs"]
mod laws;
#[path = "cognitive_kernel/persist.rs"]
mod persist;
#[path = "cognitive_kernel/stop_audit.rs"]
mod stop_audit;
#[path = "cognitive_kernel/subagent.rs"]
mod subagent;
pub use blast::*;
pub use focus_inventory::*;
pub use hydrate::*;
pub use ingest::*;
pub use laws::*;
use persist::{
    TypedSlotDecl, build_edge_index, edge_tension_partner, edges_of, has_episode_failure_tag,
    has_tangle_failure_tag, has_verified_receipt_tag, is_node_closed, is_non_tangle_node,
    is_owner_tagged, kernel_quarantine_path, kernel_registry, load_persisted_runtime_locked,
    paths_match_component_boundary, persist_runtime_locked, resolve_watch_file, with_kernel,
};
pub use stop_audit::*;
pub use subagent::*;

const SYNAPTIC_WINDOW_SECS: i64 = 9 * 3600;
const SYNAPTIC_MAX_CAPTURES: usize = 6;

fn make_edge(source_id: &str, target_id: &str, link_type: &str, strength: f64) -> ConnectionRecord {
    let now = Utc::now();
    ConnectionRecord {
        source_id: source_id.to_string(),
        target_id: target_id.to_string(),
        link_type: link_type.to_string(),
        strength,
        activation_count: 1,
        created_at: now,
        last_activated: now,
    }
}

fn jstr<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).map_or("", str::trim)
}

fn jstr_vec(v: &Value, key: &str) -> Vec<String> {
    v.get(key).and_then(Value::as_array).map_or_default(|arr| {
        arr.iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect()
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntakeCompileReport {
    pub extracted_slots: Vec<String>,
    pub chiral_bindings: Vec<String>,
    pub auto_superseded_ids: Vec<String>,
    pub conflict_holds: Vec<String>,
    pub anchored_files: Vec<String>,
    pub synaptic_captured_handles: Vec<String>,
    #[serde(default)]
    pub facet_crossings: Vec<vestige_core::focusing::FacetCrossing>,
    #[serde(default)]
    pub carried_forward: Vec<vestige_core::focusing::CarryingForwardOutcome>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlastRadiusReport {
    pub target: String,
    pub anchored_memories: Vec<String>,
    pub labile_drifted_memories: Vec<String>,
    pub ochiai_risk_score: f64,
    pub historical_failures: Vec<String>,
    pub required_witnesses: Vec<String>,
    pub summary_line: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InducedLawProposal {
    pub law_key: String,
    pub title: String,
    pub trigger_attributes: Vec<String>,
    pub witness_ids: Vec<String>,
    pub ochiai_score: f64,
    pub promoted_by_titration: bool,
    pub proof_blake3: String,
    pub saved_proposal_id: Option<String>,
    #[serde(default)]
    pub crystallized_rules_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentFoldReport {
    pub agent: String,
    pub passport_id: String,
    pub trail_edges: Vec<ChildTrailEdge>,
    pub branch_merged: bool,
    pub merged_count: usize,
    pub merge_error: Option<String>,
    #[serde(default)]
    pub quarantined_handles: Vec<String>,
    pub vector_clock: CausalVectorClock,
}

#[derive(Clone)]
struct SynapticTagEntry {
    id: String,
    scope: String,
    ts: DateTime<Utc>,
}

#[derive(Clone)]
struct LabileRecord {
    file_path: String,
    #[expect(
        dead_code,
        reason = "retained for diagnostic inspection of labile window sequence"
    )]
    observed_at_seq: u64,
    alerted: bool,
}

#[derive(Clone)]
struct WatchedAnchorEntry {
    repo_root: Option<PathBuf>,
    rel_path: String,
    full_path: PathBuf,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PersistedKernelRuntime {
    #[serde(default)]
    passports: HashMap<String, SubagentPassport>,
    #[serde(default)]
    subagent_produced: HashMap<String, Vec<String>>,
    #[serde(default)]
    focusing_processes: HashMap<String, vestige_core::focusing::FocusingProcess>,
    #[serde(default)]
    conflict_holds: HashMap<String, BTreeSet<String>>,
    #[serde(default)]
    untangled_pairs: BTreeSet<(String, String)>,
    #[serde(default)]
    slot_values: HashMap<String, String>,
    #[serde(default)]
    facet_crossings: HashMap<String, Vec<vestige_core::focusing::FacetCrossing>>,
    #[serde(default)]
    galperin_verifications: HashMap<String, BTreeSet<String>>,
}

struct KernelState {
    hydrated: bool,
    runtime_mtime: Option<std::time::SystemTime>,
    /// Why `kernel-runtime.json` is there but could not be read or set aside. It is then never
    /// written over.
    unread: Option<String>,
    seq: u64,
    slots: ExclusiveSlotRegister,
    slot_provenance: HashMap<String, ProvenanceRecord>,
    slot_values: HashMap<String, String>,
    anchor_watch: AnchorWatchRegistry,
    watched_paths: HashMap<String, WatchedAnchorEntry>,
    pending_edit_drifts: Vec<StaleAnchorAlert>,
    labile_anchors: HashMap<String, LabileRecord>,
    pending_anchor_alerts: Vec<StaleAnchorAlert>,
    synaptic_tags: Vec<SynapticTagEntry>,
    passports: HashMap<String, SubagentPassport>,
    subagent_produced: HashMap<String, Vec<String>>,
    branch_dag: CognitiveBranchDag,
    vector_clock: CausalVectorClock,
    due_intentions: Vec<(String, String)>,
    announced_due: HashSet<String>,
    conflict_holds: HashMap<String, BTreeSet<String>>,
    untangled_pairs: BTreeSet<(String, String)>,
    focusing_processes: HashMap<String, vestige_core::focusing::FocusingProcess>,
    facet_crossings: HashMap<String, Vec<vestige_core::focusing::FacetCrossing>>,
    galperin_verifications: HashMap<String, BTreeSet<String>>,
}

impl Default for KernelState {
    fn default() -> Self {
        let mut branch_dag = CognitiveBranchDag::default();
        branch_dag.init_main(Vec::new());
        Self {
            hydrated: false,
            runtime_mtime: None,
            unread: None,
            seq: 0,
            slots: ExclusiveSlotRegister::default(),
            slot_provenance: HashMap::new(),
            slot_values: HashMap::new(),
            anchor_watch: AnchorWatchRegistry::default(),
            watched_paths: HashMap::new(),
            pending_edit_drifts: Vec::new(),
            labile_anchors: HashMap::new(),
            pending_anchor_alerts: Vec::new(),
            synaptic_tags: Vec::new(),
            passports: HashMap::new(),
            subagent_produced: HashMap::new(),
            branch_dag,
            vector_clock: CausalVectorClock::default(),
            due_intentions: Vec::new(),
            announced_due: HashSet::new(),
            conflict_holds: HashMap::new(),
            untangled_pairs: BTreeSet::new(),
            focusing_processes: HashMap::new(),
            facet_crossings: HashMap::new(),
            galperin_verifications: HashMap::new(),
        }
    }
}

fn kernel_runtime_path(data_dir: &Path) -> PathBuf {
    data_dir.join("reflex").join("kernel-runtime.json")
}

fn canonical_pair(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

fn scoped_process_key(scope: &str, key: &str) -> String {
    let sc = if scope.trim().is_empty() {
        vestige_core::DEFAULT_MEMORY_SCOPE
    } else {
        scope.trim()
    };
    format!("{sc}::{key}")
}

fn unscope_process_key<'a>(scope: Option<&str>, stored_key: &'a str) -> Option<&'a str> {
    match scope.map(str::trim).filter(|s| !s.is_empty()) {
        Some(sc) => stored_key
            .split_once("::")
            .and_then(|(k_sc, rest)| (k_sc == sc).then_some(rest)),
        None => Some(
            stored_key
                .split_once("::")
                .map_or(stored_key, |(_, rest)| rest),
        ),
    }
}

/// Execute an explicit Gendlin Focusing 6-movement operation via `curate(action="focus", params={...})`.
pub fn execute_focusing_movement(
    storage: &Storage,
    cognitive: Option<&mut crate::cognitive::CognitiveEngine>,
    scope: &str,
    params: &Value,
) -> Result<Value, String> {
    use vestige_core::advanced::reconsolidation::{Modification, RelationshipType};
    use vestige_core::focusing::{
        ClearingSpaceReport, CornellTangle, DirectReferent, EvidenceFacet, FocusingProcess,
        HandleCandidate, cross_facets, untangle_conflict,
    };
    use vestige_core::{MemorySnapshot, StateTransitionReason};

    let mode = jstr(params, "mode");
    if mode.is_empty() {
        return Err(
            "focus requires params.mode in [open, propose_handle, reject_handle, attach_facet, cross_facets, untangle, carry_forward, status]"
                .to_string(),
        );
    }

    if mode == "untangle" {
        let pole_a = jstr(params, "pole_a_handle");
        let pole_b = jstr(params, "pole_b_handle");
        if pole_a.is_empty() || pole_b.is_empty() {
            return Err("focus mode='untangle' requires pole_a_handle and pole_b_handle".into());
        }
        for pole in [pole_a, pole_b] {
            if storage.get_node(pole).ok().flatten().is_some()
                && !storage.node_is_in_scope(pole, scope).unwrap_or(false)
            {
                return Err(format!(
                    "Focusing untangle blocked: pole '{pole}' is outside scope '{scope}'"
                ));
            }
        }
        let resolve_pole =
            |pole: &str, concern_key: &str, scope_key: &str, def_c: &str, def_s: &str| {
                let c_raw = jstr(params, concern_key);
                let concern = if c_raw.is_empty() {
                    storage.get_node(pole).ok().flatten().map_or_else(
                        || def_c.to_string(),
                        |n| n.content.chars().take(120).collect(),
                    )
                } else {
                    c_raw.to_string()
                };
                let s_raw = jstr(params, scope_key);
                let sc = if s_raw.is_empty() {
                    def_s.to_string()
                } else {
                    s_raw.to_string()
                };
                (concern, sc)
            };
        let (concern_a, scope_a) = resolve_pole(
            pole_a,
            "protective_concern_a",
            "scope_a",
            "protective invariant A",
            "scope A",
        );
        let (concern_b, scope_b) = resolve_pole(
            pole_b,
            "protective_concern_b",
            "scope_b",
            "protective invariant B",
            "scope B",
        );
        let stance = untangle_conflict(&CornellTangle {
            pole_a_handle: pole_a.to_string(),
            protective_concern_a: concern_a,
            scope_a,
            pole_b_handle: pole_b.to_string(),
            protective_concern_b: concern_b,
            scope_b,
        });
        with_kernel(storage, true, true, |_, k| {
            k.untangled_pairs.insert(canonical_pair(pole_a, pole_b));
            if let Some(partners) = k.conflict_holds.get_mut(pole_a) {
                partners.remove(pole_b);
                if partners.is_empty() {
                    k.conflict_holds.remove(pole_a);
                }
            }
            if let Some(partners) = k.conflict_holds.get_mut(pole_b) {
                partners.remove(pole_a);
                if partners.is_empty() {
                    k.conflict_holds.remove(pole_b);
                }
            }
            let scope_prefix = format!("{scope}::");
            k.focusing_processes.retain(|pkey, proc| {
                if !pkey.starts_with(&scope_prefix) {
                    return true;
                }
                let matches_tangle = (proc.referent.referent_handle == pole_a
                    || proc.referent.referent_handle == pole_b)
                    && proc
                        .active_handle
                        .as_ref()
                        .is_some_and(|h| h.candidate_id == pole_a || h.candidate_id == pole_b);
                !matches_tangle
            });
        });
        return Ok(json!({ "action": "focus", "mode": "untangle", "stance": stance }));
    }

    let referent_handle = jstr(params, "referent_handle").to_string();
    let raw_key = jstr(params, "process_key");
    let process_key = if raw_key.is_empty() {
        referent_handle.clone()
    } else {
        raw_key.to_string()
    };
    let scoped_key = scoped_process_key(scope, &process_key);

    if mode == "status" {
        return with_kernel(storage, false, false, |_, k| {
            if process_key.is_empty() {
                let all: BTreeMap<String, _> = k
                    .focusing_processes
                    .iter()
                    .filter_map(|(id, p)| {
                        unscope_process_key(Some(scope), id)
                            .map(|clean_id| (clean_id.to_string(), p.summary()))
                    })
                    .collect();
                return Ok(json!({ "action": "focus", "mode": "status", "processes": all }));
            }
            let proc = k.focusing_processes.get(&scoped_key).ok_or_else(|| {
                format!("No active FocusingProcess for key '{process_key}' in scope '{scope}'")
            })?;
            Ok(json!({
                "action": "focus",
                "mode": "status",
                "process_key": process_key,
                "process": proc.summary(),
            }))
        });
    }

    if process_key.is_empty() {
        return Err(format!(
            "focus mode='{mode}' requires 'process_key' or 'referent_handle'"
        ));
    }

    if mode == "open" {
        if referent_handle.is_empty() {
            return Err("focus mode='open' requires non-empty 'referent_handle'".into());
        }
        if storage.get_node(&referent_handle).ok().flatten().is_some()
            && !storage
                .node_is_in_scope(&referent_handle, scope)
                .unwrap_or(false)
        {
            return Err(format!(
                "focus mode='open' blocked: referent '{referent_handle}' is outside scope '{scope}'"
            ));
        }
        let inv = build_focusing_inventory(storage, Some(scope), 8)?;
        let report: ClearingSpaceReport =
            serde_json::from_value(inv.get("clearingSpace").cloned().unwrap_or(Value::Null))
                .map_err(|e| format!("ClearingSpaceReport decode error: {e}"))?;
        let anchor_instance = jstr(params, "anchor_instance").to_string();
        let crux_tension = jstr(params, "crux_tension").to_string();
        if anchor_instance.is_empty() || crux_tension.is_empty() {
            return Err(
                "focus mode='open' requires non-empty 'anchor_instance' and 'crux_tension'".into(),
            );
        }
        let mut proc = FocusingProcess::from_cleared_space(
            &report,
            DirectReferent {
                referent_handle,
                anchor_instance,
                crux_tension,
            },
        );
        proc.focus_referent();
        let summary = proc.summary();
        with_kernel(storage, false, true, |_, k| {
            k.focusing_processes.insert(scoped_key.clone(), proc);
        });
        return Ok(json!({
            "action": "focus",
            "mode": "open",
            "process_key": process_key,
            "process": summary,
        }));
    }

    match mode {
        "propose_handle" => with_kernel(storage, true, true, |_, k| {
            let proc = k.focusing_processes.get_mut(&scoped_key).ok_or_else(|| {
                format!("No active FocusingProcess for key '{process_key}' in scope '{scope}'")
            })?;
            let res = proc.propose_handle(HandleCandidate {
                candidate_id: params
                    .get("candidate_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                phrasing: params
                    .get("phrasing")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                rejection_reason: None,
            });
            let summary = proc.summary();
            res.map(|()| {
                json!({
                    "action": "focus",
                    "mode": "propose_handle",
                    "process_key": process_key,
                    "process": summary,
                })
            })
            .map_err(|err| format!("Focusing handle proposal rejected: {err:?}"))
        }),
        "reject_handle" => {
            let reason = jstr(params, "reason").to_string();
            if reason.is_empty() {
                return Err("focus mode='reject_handle' requires non-empty 'reason'".into());
            }
            let (ref_handle, rejected_phrasing, summary) =
                with_kernel(storage, true, false, |dir, k| {
                    let proc = k.focusing_processes.get_mut(&scoped_key).ok_or_else(|| {
                        format!(
                            "No active FocusingProcess for key '{process_key}' in scope '{scope}'"
                        )
                    })?;
                    let prev_phrasing = proc
                        .active_handle
                        .as_ref()
                        .map(|h| h.phrasing.clone())
                        .ok_or_else(|| {
                            format!(
                                "FocusingProcess '{process_key}' has no active handle to reject"
                            )
                        })?;
                    proc.reject_active_handle(reason.clone());
                    let ref_h = proc.referent.referent_handle.clone();
                    let sum = proc.summary();
                    persist_runtime_locked(dir, k);
                    Ok::<_, String>((ref_h, prev_phrasing, sum))
                })?;
            let mut note_id = None;
            if let Ok(created) = storage.ingest_in_scope_with_secret_policy(
                vestige_core::IngestInput {
                    content: format!(
                        "TAE Step 3 rejected handle for {ref_handle}: '{rejected_phrasing}' missed because: {reason}"
                    ),
                    node_type: "note".to_string(),
                    tags: vec![
                        "rejected-handle".to_string(),
                        format!("referent:{ref_handle}"),
                    ],
                    source: Some("curate:focus:reject_handle".to_string()),
                    valid_from: Some(Utc::now()),
                    ..Default::default()
                },
                scope,
                SecretPolicy::default(),
            ) {
                if storage.get_node(&ref_handle).ok().flatten().is_some() {
                    let _ = storage.save_connection(&make_edge(
                        &created.id,
                        &ref_handle,
                        "derived_from",
                        0.8,
                    ));
                }
                note_id = Some(created.id);
            }
            Ok(json!({
                "action": "focus",
                "mode": "reject_handle",
                "process_key": process_key,
                "nodeId": note_id,
                "process": summary,
            }))
        }
        "attach_facet" => with_kernel(storage, true, false, |dir, k| {
            let proc = k.focusing_processes.get_mut(&scoped_key).ok_or_else(|| {
                format!("No active FocusingProcess for key '{process_key}' in scope '{scope}'")
            })?;
            let facet_id = jstr(params, "facet_id").to_string();
            let observation = jstr(params, "observation").to_string();
            if facet_id.is_empty() || observation.is_empty() {
                return Err(
                    "focus mode='attach_facet' requires non-empty 'facet_id' and 'observation'"
                        .into(),
                );
            }
            let supports = params
                .get("supports")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let reconciled = params
                .get("reconciled")
                .and_then(Value::as_bool)
                .unwrap_or(supports);
            proc.attach_facet(EvidenceFacet {
                facet_id,
                observation,
                witness_handles: jstr_vec(params, "witness_handles"),
                supports,
                reconciled,
            });
            let verdict = proc.check_resonance();
            let summary = proc.summary();
            persist_runtime_locked(dir, k);
            Ok(json!({
                "action": "focus",
                "mode": "attach_facet",
                "process_key": process_key,
                "resonance": verdict,
                "process": summary,
            }))
        }),
        "cross_facets" => with_kernel(storage, true, true, |_, k| {
            let proc = k.focusing_processes.get(&scoped_key).ok_or_else(|| {
                format!("No active FocusingProcess for key '{process_key}' in scope '{scope}'")
            })?;
            let primary_id = jstr(params, "primary_facet_id");
            let lens_id = jstr(params, "lens_facet_id");
            let primary = proc
                .facets
                .iter()
                .find(|f| f.facet_id == primary_id)
                .ok_or_else(|| format!("Facet '{primary_id}' not found on '{process_key}'"))?;
            let lens = proc
                .facets
                .iter()
                .find(|f| f.facet_id == lens_id)
                .ok_or_else(|| format!("Facet '{lens_id}' not found on '{process_key}'"))?;
            let inherent_link = params
                .get("inherent_link")
                .and_then(Value::as_str)
                .unwrap_or("shared concrete witness structure");
            let emergent_pattern = params
                .get("emergent_pattern")
                .and_then(Value::as_str)
                .unwrap_or("crossed invariant boundary");
            let crossing = cross_facets(primary, lens, inherent_link, emergent_pattern);
            k.facet_crossings
                .entry(scoped_key.clone())
                .or_default()
                .push(crossing.clone());
            Ok(json!({
                "action": "focus",
                "mode": "cross_facets",
                "process_key": process_key,
                "crossing": crossing,
            }))
        }),
        "carry_forward" => {
            let receipt = jstr(params, "execution_receipt").to_string();
            let statement = params
                .get("statement")
                .or_else(|| params.get("carried_forward_statement"))
                .and_then(Value::as_str)
                .map_or("", str::trim)
                .to_string();
            let affected = jstr_vec(params, "retroactive_affected_handles");

            let (referent_node, receipt_verified, outcome, summary, has_rejected) = with_kernel(
                storage,
                true,
                false,
                |dir, k| {
                    let referent_for_scope = k
                        .focusing_processes
                        .get(&scoped_key)
                        .map(|p| p.referent.referent_handle.clone())
                        .ok_or_else(|| {
                            format!("No active FocusingProcess for key '{process_key}' in scope '{scope}'")
                        })?;
                    let referent_node = storage.get_node(&referent_for_scope).ok().flatten();
                    if referent_node.is_some()
                        && !storage
                            .node_is_in_scope(&referent_for_scope, scope)
                            .unwrap_or(false)
                    {
                        return Err(format!(
                            "Focusing carry_forward blocked: referent '{referent_for_scope}' is outside scope '{scope}'"
                        ));
                    }
                    let receipt_is_attested = match storage.get_node(&receipt).ok().flatten() {
                        Some(rnode) => {
                            !rnode
                                .tags
                                .iter()
                                .any(|t| t.starts_with("fail-") || t == "unverified-receipt")
                                && rnode.tags.iter().any(|t| {
                                    matches!(
                                        t.as_str(),
                                        "witness"
                                            | "vestige-witness"
                                            | "reflex-witness"
                                            | "commit-receipt"
                                            | "commit-receipt-auto"
                                            | "verified"
                                    ) || t.starts_with("tree-")
                                })
                        }
                        None => storage
                            .receipt_attestation_status(&receipt)
                            .ok()
                            .flatten()
                            .is_some(),
                    };
                    let receipt_verified = !receipt.is_empty()
                        && receipt != referent_for_scope
                        && storage.node_is_in_scope(&receipt, scope).unwrap_or(false)
                        && receipt_is_attested;
                    if !receipt_verified {
                        return Err(format!(
                            "Focusing carry_forward rejected: execution_receipt '{receipt}' is unverified or outside scope '{scope}'"
                        ));
                    }
                    let proc = k.focusing_processes.get_mut(&scoped_key).ok_or_else(|| {
                        format!(
                            "No active FocusingProcess for key '{process_key}' in scope '{scope}'"
                        )
                    })?;
                    let out = match proc.carry_forward(receipt, statement, affected) {
                        Ok(o) => o,
                        Err(err) => {
                            persist_runtime_locked(dir, k);
                            return Err(format!("Focusing carry_forward blocked: {err:?}"));
                        }
                    };
                    let sum = proc.summary();
                    let had_rej = !proc.rejected_handles.is_empty();
                    Ok((referent_node, receipt_verified, out, sum, had_rej))
                },
            )?;

            let mut explication_tags = vec![
                "focusing-explication".to_string(),
                if receipt_verified {
                    "verified".to_string()
                } else {
                    "unverified-receipt".to_string()
                },
            ];
            if receipt_verified {
                explication_tags.push(format!("execution-receipt:{}", outcome.execution_receipt));
            }
            if has_rejected {
                explication_tags.push("rejected-handle".to_string());
            }
            let created = storage
                .ingest_in_scope_with_secret_policy(
                    vestige_core::IngestInput {
                        content: outcome.carried_forward_statement.clone(),
                        node_type: "decision".to_string(),
                        tags: explication_tags,
                        source: Some("curate:focus:carry_forward".to_string()),
                        valid_from: Some(Utc::now()),
                        ..Default::default()
                    },
                    scope,
                    SecretPolicy::default(),
                )
                .map_err(|e| format!("Failed to persist carried-forward decision: {e}"))?;

            with_kernel(storage, false, true, |_, k| {
                let ref_id = &outcome.referent_handle;
                k.conflict_holds.retain(|held_id, partners| {
                    partners.remove(ref_id);
                    held_id != ref_id && !partners.is_empty()
                });
                k.focusing_processes.remove(&scoped_key);
                k.facet_crossings.remove(&scoped_key);
            });

            let mut closed_targets = Vec::new();
            if storage
                .node_is_in_scope(&outcome.referent_handle, scope)
                .unwrap_or(false)
            {
                let close_kind = crate::strata_memory::DeclaredLink::Closes;
                let mut targets = vec![outcome.referent_handle.clone()];
                if receipt_verified && let Some(ref rnode) = referent_node {
                    let fail_sigs: Vec<&String> = rnode
                        .tags
                        .iter()
                        .filter(|t| t.starts_with("fail-"))
                        .collect();
                    if !fail_sigs.is_empty()
                        && let Ok(scope_nodes) = storage.get_all_nodes_in_scope(scope, i32::MAX, 0)
                    {
                        for sib in scope_nodes {
                            if sib.id != outcome.referent_handle
                                && sib.id != created.id
                                && sib.tags.iter().any(|t| fail_sigs.contains(&t))
                                && !targets.contains(&sib.id)
                                && !storage
                                    .get_connections_for_memory(&sib.id)
                                    .is_ok_and(|edges| is_node_closed(&sib.id, &edges))
                            {
                                targets.push(sib.id);
                                if targets.len() >= 64 {
                                    break;
                                }
                            }
                        }
                    }
                }
                let mut check_vec = Vec::with_capacity(targets.len() + 1);
                check_vec.push((close_kind, created.id.clone()));
                let save_vec: Vec<_> = targets
                    .iter()
                    .map(|t| {
                        check_vec.push((close_kind, t.clone()));
                        (close_kind, t.clone())
                    })
                    .collect();
                if crate::strata_memory::check_links(storage, scope, &check_vec).is_ok()
                    && crate::strata_memory::save_links(storage, &created.id, &save_vec).is_ok()
                {
                    closed_targets = targets;
                }
            }

            let transition_desc = StateTransitionReason::FeltShift {
                resolved_handle: outcome.referent_handle.clone(),
                carried_forward_id: created.id.clone(),
            }
            .description();
            let mut reconsolidated = false;
            if let Some(cog) = cognitive {
                if !cog.reconsolidation.is_labile(&outcome.referent_handle) {
                    let snap = storage
                        .get_node(&outcome.referent_handle)
                        .ok()
                        .flatten()
                        .map_or_else(
                            || {
                                MemorySnapshot::capture(
                                    outcome.referent_handle.clone(),
                                    Vec::new(),
                                    1.0,
                                    1.0,
                                    1.0,
                                    Vec::new(),
                                )
                            },
                            |node| {
                                MemorySnapshot::capture(
                                    node.content,
                                    node.tags,
                                    node.retention_strength,
                                    node.storage_strength,
                                    node.retrieval_strength,
                                    Vec::new(),
                                )
                            },
                        );
                    cog.reconsolidation
                        .mark_labile(&outcome.referent_handle, snap);
                }
                let _ = cog.reconsolidation.apply_modifications(
                    &outcome.referent_handle,
                    vec![
                        Modification::Explicate {
                            referent_id: outcome.referent_handle.clone(),
                            crux: outcome.carried_forward_statement.clone(),
                        },
                        Modification::LinkMemory {
                            related_memory_id: created.id.clone(),
                            relationship: RelationshipType::Explicates,
                        },
                    ],
                );
                reconsolidated = cog
                    .reconsolidation
                    .reconsolidate(&outcome.referent_handle)
                    .is_some_and(|r| r.was_modified);
            }

            Ok(json!({
                "action": "focus",
                "mode": "carry_forward",
                "process_key": process_key,
                "nodeId": created.id,
                "receiptVerified": receipt_verified,
                "closedTargets": closed_targets,
                "outcome": outcome,
                "stateTransition": transition_desc,
                "reconsolidated": reconsolidated,
                "process": summary,
            }))
        }
        other => Err(format!(
            "unknown focus mode '{other}'; use open, propose_handle, reject_handle, attach_facet, cross_facets, untangle, carry_forward, or status"
        )),
    }
}

/// Inspect live kernel telemetry (for health/status/tests).
pub fn kernel_telemetry(storage: &Storage) -> Value {
    with_kernel(storage, false, false, |_, k| {
        json!({
            "active": true,
            "seq": k.seq,
            "watchedFiles": k.watched_paths.len(),
            "labileAnchors": k.labile_anchors.len(),
            "labileFiles": k
                .labile_anchors
                .values()
                .map(|r| r.file_path.as_str())
                .collect::<Vec<_>>(),
            "activePassports": k.passports.len(),
            "focusingProcesses": k.focusing_processes.len(),
            "synapticWindowEntries": k.synaptic_tags.len(),
            "pendingDueIntentions": k.due_intentions.len(),
            "vectorClock": k.vector_clock.entries,
        })
    })
}

pub use autopilot::spawn as spawn_autopilot;

/// Consolidated event-subscriber & prospective-memory poller.
#[path = "cognitive_kernel/autopilot.rs"]
pub mod autopilot;
