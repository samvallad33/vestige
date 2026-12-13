//! Closed-Loop Deterministic Cognitive Kernel for Vestige.
//!
//! Wires the 5 previously-isolated `strata-*` kernel crates (`strata-passport`,
//! `strata-runtime`, `strata-episodic`, `strata-causal-math`, `strata-simd`)
//! directly into live `vestige-mcp` execution and Reflex hooks:
//!
//! 1. **Strata Intake Compiler** (`compile_ingest_write`):
//!    - Chiral role & exclusive state-slot extraction (`ExclusiveSlotRegister`,
//!      `ChiralRoleBinding`), verified supersession (`VoiceRole`), automatic
//!      signed `supersedes` linking + conflict quarantine (`destructive_interference_admit`).
//!    - File/symbol BLAKE3 registration into `AnchorWatchRegistry`.
//!    - Native Strata 9-hour Synaptic Tagging & Capture (`STC`).
//! 2. **Autonomous Anchor Watch** (`sweep_anchor_watch`, `on_file_mutated`):
//!    - Detects silent codebase drift via BLAKE3 comparison, transitions
//!      affected memories into `Labile / Drifted` (`ReconsolidationGate`), and
//!      shunts their conductance inside `circuit_index`.
//! 3. **Multi-Agent Swarm OS** (`issue_subagent_passport`, `verify_subagent_tool`,
//!    `stage_subagent_write`, `fold_subagent_stop`, `compute_correction_ripple`):
//!    - Offline-attenuable HMAC-BLAKE3 `SubagentPassport` enforcement on `PreToolUse`.
//!    - Speculative `CognitiveBranchDag` + `CausalVectorClock` memory branches
//!      with proof-gated `guarded_merge` on `SubagentStop`.
//!    - Live cross-agent & same-session `correction_ripple_targets`.
//! 4. **Prefrontal Blast-Radius Simulator** (`simulate_edit_blast_radius`):
//!    - Runs before `edit_file`/`write_file`/`git commit` in `PreToolUse` and
//!      `predict`, surfacing anchored invariants, `Labile` drifted beliefs,
//!      Ochiai historical co-failure spectrum, and required test witnesses.
//! 5. **Output Operator** (`audit_stop_output`):
//!    - Enforces `verify_post_generation` (`OverruledCitationRejected` +
//!      `FalseAbstentionRejected`) and `#566` forged-completion / unwitnessed
//!      verification blocks on `Stop` and `SubagentStop`.
//! 6. **Sleep Law Inducer & Prospective Push** (`induce_standing_laws`,
//!    `push_due_intentions`, `drain_due_intentions`):
//!    - Galois Formal Concept Analysis + Ochiai failure spectrum + Titration
//!      promotion (`k >= 3`) turning repeated mistakes into provable candidate
//!      Operator/Rulebook laws overnight.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use strata_causal_math::wave15_ceiling::{ReflexPostVerdict, verify_post_generation};
use strata_causal_math::wave16_algebra::galois_attribute_closure;
use strata_episodic::wave8_physics::{
    ExclusiveSlotRegister, PacketAdmission, destructive_interference_admit,
};
use strata_episodic::wave9_chemistry::{ChiralRoleBinding, evaluate_titration_threshold};
use strata_passport::{
    AnchorWatchRegistry, CapabilityContext, Caveat, ChildTrailEdge, ProvenanceRecord,
    StaleAnchorAlert, SubagentPassport, VoiceRole, check_claim_against_memories, fold_child_trail,
    verify_completion_claim, verify_supersession,
};
use strata_runtime::analytics_w20_22::{ReconsolidationGate, ochiai_failure_spectrum};
use strata_runtime::distributed_w23::{
    CausalVectorClock, CognitiveBranchDag, correction_ripple_targets,
};
use vestige_core::{ConnectionRecord, SecretPolicy, Storage};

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

const SYNAPTIC_WINDOW_SECS: i64 = 9 * 3600;
const SYNAPTIC_MAX_CAPTURES: usize = 6;

/// Compiled write-time report returned in `remember(action="save")` responses.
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

/// Pre-execution counterfactual simulation report surfaced before edits/commits.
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

/// Provable candidate standing law synthesized overnight by `dream_compile` / `consolidate`.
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

/// Subagent passport + branch fold summary produced on `SubagentStop`.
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
    observed_at_seq: u64,
    alerted: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PersistedKernelRuntime {
    #[serde(default)]
    passports: HashMap<String, SubagentPassport>,
    #[serde(default)]
    subagent_produced: HashMap<String, Vec<String>>,
    #[serde(default)]
    focusing_processes: HashMap<String, vestige_core::focusing::FocusingProcess>,
}

struct KernelState {
    hydrated: bool,
    runtime_loaded: bool,
    seq: u64,
    slots: ExclusiveSlotRegister,
    slot_provenance: HashMap<String, ProvenanceRecord>,
    anchor_watch: AnchorWatchRegistry,
    watched_paths: HashMap<String, PathBuf>,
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
    focusing_processes: HashMap<String, vestige_core::focusing::FocusingProcess>,
}

impl Default for KernelState {
    fn default() -> Self {
        let mut branch_dag = CognitiveBranchDag::default();
        branch_dag.init_main(Vec::new());
        Self {
            hydrated: false,
            runtime_loaded: false,
            seq: 0,
            slots: ExclusiveSlotRegister::default(),
            slot_provenance: HashMap::new(),
            anchor_watch: AnchorWatchRegistry::default(),
            watched_paths: HashMap::new(),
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
            focusing_processes: HashMap::new(),
        }
    }
}

fn kernel_runtime_path(data_dir: &Path) -> PathBuf {
    data_dir.join("reflex").join("kernel-runtime.json")
}

fn load_persisted_runtime_locked(data_dir: &Path, k: &mut KernelState) {
    if k.runtime_loaded {
        return;
    }
    k.runtime_loaded = true;
    let path = kernel_runtime_path(data_dir);
    let Ok(bytes) = std::fs::read(&path) else {
        return;
    };
    let Ok(snap) = serde_json::from_slice::<PersistedKernelRuntime>(&bytes) else {
        return;
    };
    for (agent, passport) in snap.passports {
        let branch_name = format!("branch:{agent}");
        k.branch_dag.fork("main", &branch_name);
        if let Some(items) = snap.subagent_produced.get(&agent) {
            for item in items {
                k.branch_dag.append(&branch_name, item.clone());
            }
        }
        k.passports.entry(agent).or_insert(passport);
    }
    for (agent, items) in snap.subagent_produced {
        k.subagent_produced.entry(agent).or_insert(items);
    }
    for (key, proc) in snap.focusing_processes {
        k.focusing_processes.entry(key).or_insert(proc);
    }
}

fn persist_runtime_locked(data_dir: &Path, k: &KernelState) {
    let dir = data_dir.join("reflex");
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let snap = PersistedKernelRuntime {
        passports: k.passports.clone(),
        subagent_produced: k.subagent_produced.clone(),
        focusing_processes: k.focusing_processes.clone(),
    };
    let Ok(bytes) = serde_json::to_vec(&snap) else {
        return;
    };
    let target = kernel_runtime_path(data_dir);
    let tmp = dir.join(format!("kernel-runtime.{}.tmp", std::process::id()));
    if std::fs::write(&tmp, &bytes).is_ok() && std::fs::rename(&tmp, &target).is_err() {
        let _ = std::fs::write(&target, &bytes);
        let _ = std::fs::remove_file(&tmp);
    }
}

fn kernel_registry() -> &'static Mutex<HashMap<PathBuf, KernelState>> {
    static REG: OnceLock<Mutex<HashMap<PathBuf, KernelState>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

fn is_owner_tagged(tags: &[String]) -> bool {
    tags.iter()
        .any(|t| t == "pinned" || t == "owner-directive" || t == "owner")
}

fn is_non_tangle_node(node: &vestige_core::KnowledgeNode, edges: &[ConnectionRecord]) -> bool {
    let is_reopened_failure = edges
        .iter()
        .any(|e| e.source_id == node.id && e.link_type == "reopened");
    let is_failure = is_reopened_failure
        || node.tags.iter().any(|t| {
            t == "reflex-failure"
                || t == "operator-stop"
                || t == "failure"
                || t == "regression"
                || t.starts_with("fail-")
        });
    let is_commit = node.node_type == "git_commit" || node.tags.iter().any(|t| t == "git-commit");
    is_failure || is_commit
}

fn hydrate_kernel_state_locked(storage: &Storage, k: &mut KernelState) {
    load_persisted_runtime_locked(storage.data_dir(), k);
    if k.hydrated {
        return;
    }
    k.hydrated = true;
    let Ok(mut nodes) = storage.get_all_nodes(i32::MAX, 0) else {
        return;
    };
    let retired: HashSet<String> = storage.superseded_node_ids().unwrap_or_default();
    let live_ids: HashSet<String> = nodes
        .iter()
        .filter(|n| !retired.contains(&n.id))
        .map(|n| n.id.clone())
        .collect();
    let base_dir = std::env::current_dir().ok();
    let edge_index: HashMap<String, Vec<ConnectionRecord>> = storage
        .get_all_connections()
        .unwrap_or_default()
        .into_iter()
        .fold(HashMap::new(), |mut map, edge| {
            if edge.source_id != edge.target_id {
                map.entry(edge.target_id.clone())
                    .or_default()
                    .push(edge.clone());
            }
            map.entry(edge.source_id.clone()).or_default().push(edge);
            map
        });
    nodes.sort_by(|a, b| {
        a.created_at
            .cmp(&b.created_at)
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut closed_ids: HashSet<String> = HashSet::new();
    let mut non_tangle_ids: HashSet<String> = HashSet::new();
    for node in &nodes {
        if retired.contains(&node.id) {
            continue;
        }
        let edges = edge_index.get(&node.id).map_or(&[][..], Vec::as_slice);
        let is_closed = edges.iter().any(|e| {
            (e.source_id == node.id && e.link_type == "closed_by")
                || (e.target_id == node.id
                    && (e.link_type == "closes" || e.link_type == "supersedes"))
        });
        if is_closed {
            closed_ids.insert(node.id.clone());
        }
        if is_non_tangle_node(node, edges) {
            non_tangle_ids.insert(node.id.clone());
        }
    }

    for node in &nodes {
        if retired.contains(&node.id) || closed_ids.contains(&node.id) {
            continue;
        }
        let is_owner = is_owner_tagged(&node.tags);
        let voice = if is_owner {
            VoiceRole::Owner
        } else {
            VoiceRole::Agent
        };
        for (subj, attr, _val, _binding) in extract_exclusive_slots(&node.content) {
            if let Some(prev_id) = k.slots.current(&subj, &attr).map(str::to_string)
                && prev_id != node.id
            {
                let prev_prov = k.slot_provenance.get(&prev_id).cloned().unwrap_or_else(|| {
                    ProvenanceRecord::new(prev_id.clone(), "store", VoiceRole::Agent)
                });
                if verify_supersession(&prev_prov, voice, is_owner).is_ok() {
                    k.slots.assign(&subj, &attr, &node.id);
                    k.slot_provenance.insert(
                        node.id.clone(),
                        ProvenanceRecord::new(node.id.clone(), "store", voice),
                    );
                } else {
                    k.conflict_holds
                        .entry(node.id.clone())
                        .or_default()
                        .insert(prev_id);
                }
            } else {
                k.slots.assign(&subj, &attr, &node.id);
                k.slot_provenance.insert(
                    node.id.clone(),
                    ProvenanceRecord::new(node.id.clone(), "store", voice),
                );
            }
        }
        let edges = edge_index.get(&node.id).map_or(&[][..], Vec::as_slice);
        for e in edges {
            if e.source_id == e.target_id {
                continue;
            }
            if e.link_type == "contradicts" {
                let partner = if e.source_id == node.id {
                    &e.target_id
                } else {
                    &e.source_id
                };
                if live_ids.contains(partner) && !closed_ids.contains(partner) {
                    k.conflict_holds
                        .entry(node.id.clone())
                        .or_default()
                        .insert(partner.clone());
                }
            } else if e.link_type == "corrects"
                && e.source_id == node.id
                && !non_tangle_ids.contains(&node.id)
                && !non_tangle_ids.contains(&e.target_id)
                && live_ids.contains(&e.target_id)
                && !closed_ids.contains(&e.target_id)
            {
                k.conflict_holds
                    .entry(node.id.clone())
                    .or_default()
                    .insert(e.target_id.clone());
            }
        }
        for tag in &node.tags {
            if let Some(partner) = tag.strip_prefix("conflict:")
                && !partner.is_empty()
                && live_ids.contains(partner)
                && !closed_ids.contains(partner)
            {
                k.conflict_holds
                    .entry(node.id.clone())
                    .or_default()
                    .insert(partner.to_string());
            } else if let Some(raw_file) = tag.strip_prefix("file:") {
                let clean = raw_file.split('#').next().unwrap_or(raw_file).trim();
                if !clean.is_empty() {
                    let norm = clean.replace('\\', "/");
                    if !k.watched_paths.contains_key(&norm) {
                        let full_path = if Path::new(clean).is_absolute() {
                            PathBuf::from(clean)
                        } else if let Some(ref base) = base_dir {
                            base.join(clean)
                        } else {
                            PathBuf::from(clean)
                        };
                        if let Ok(bytes) = std::fs::read(&full_path) {
                            k.anchor_watch.watch(&node.id, norm.clone(), &bytes);
                            k.watched_paths.insert(norm, full_path);
                        }
                    }
                }
            }
        }
    }
}

/// Immediately evict a suppressed node from active conflict holds, exclusive slots,
/// labile anchors, and active Focusing processes so `[FOCUSING-TANGLE]` never deadlocks.
pub fn on_node_suppressed(storage: &Storage, suppressed_id: &str) {
    let trimmed = suppressed_id.trim();
    if trimmed.is_empty() {
        return;
    }
    let dir = storage.data_dir().to_path_buf();
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let k = reg.entry(dir.clone()).or_default();
    load_persisted_runtime_locked(&dir, k);
    k.conflict_holds.retain(|held_id, partners| {
        partners.remove(trimmed);
        held_id != trimmed && !partners.is_empty()
    });
    k.labile_anchors.remove(trimmed);
    k.pending_anchor_alerts.retain(|a| a.decision_id != trimmed);
    k.focusing_processes.retain(|_, proc| {
        proc.referent.referent_handle != trimmed
            && proc
                .active_handle
                .as_ref()
                .is_none_or(|h| h.candidate_id != trimmed)
    });
    // Rebuild exclusive slot incumbents cleanly from surviving unsuppressed nodes.
    k.slots = ExclusiveSlotRegister::default();
    k.slot_provenance.clear();
    k.hydrated = false;
    hydrate_kernel_state_locked(storage, k);
    persist_runtime_locked(&dir, k);
}

fn collect_active_conflict_holds(
    storage: &Storage,
    retired: &BTreeSet<String>,
) -> Vec<(String, String)> {
    let dir = storage.data_dir().to_path_buf();
    let mut pairs: BTreeSet<(String, String)> = {
        let mut reg = kernel_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let k = reg.entry(dir).or_default();
        hydrate_kernel_state_locked(storage, k);
        let mut set = BTreeSet::new();
        for (held_id, partners) in &k.conflict_holds {
            for partner_id in partners {
                set.insert((held_id.clone(), partner_id.clone()));
            }
        }
        set
    };

    // Always union persisted Strata tension pairs so writes from sibling processes or
    // CLI/stdio calls surface immediately on Stop without waiting for a restart.
    if let Ok(nodes) = storage.get_all_nodes(i32::MAX, 0) {
        let edge_index: HashMap<String, Vec<ConnectionRecord>> = storage
            .get_all_connections()
            .unwrap_or_default()
            .into_iter()
            .fold(HashMap::new(), |mut map, edge| {
                if edge.source_id != edge.target_id {
                    map.entry(edge.target_id.clone())
                        .or_default()
                        .push(edge.clone());
                }
                map.entry(edge.source_id.clone()).or_default().push(edge);
                map
            });
        let mut non_tangle_ids: HashSet<String> = HashSet::new();
        for node in &nodes {
            let edges = edge_index.get(&node.id).map_or(&[][..], Vec::as_slice);
            if is_non_tangle_node(node, edges) {
                non_tangle_ids.insert(node.id.clone());
            }
        }
        for node in &nodes {
            if retired.contains(&node.id) {
                continue;
            }
            let edges = edge_index.get(&node.id).map_or(&[][..], Vec::as_slice);
            for e in edges {
                if e.source_id == e.target_id {
                    continue;
                }
                if e.link_type == "contradicts" {
                    let partner = if e.source_id == node.id {
                        &e.target_id
                    } else {
                        &e.source_id
                    };
                    if !retired.contains(partner) {
                        pairs.insert((node.id.clone(), partner.clone()));
                    }
                } else if e.link_type == "corrects"
                    && e.source_id == node.id
                    && !non_tangle_ids.contains(&node.id)
                    && !non_tangle_ids.contains(&e.target_id)
                    && !retired.contains(&e.target_id)
                {
                    pairs.insert((node.id.clone(), e.target_id.clone()));
                }
            }
            for tag in &node.tags {
                if let Some(partner) = tag.strip_prefix("conflict:")
                    && !partner.is_empty()
                    && !retired.contains(partner)
                {
                    pairs.insert((node.id.clone(), partner.to_string()));
                }
            }
        }
    }

    let is_pole_live =
        |id: &str| !retired.contains(id) && storage.get_node(id).ok().flatten().is_some();
    let is_pole_closed = |id: &str| {
        storage
            .get_connections_for_memory(id)
            .unwrap_or_default()
            .iter()
            .any(|e| {
                (e.source_id == id && e.link_type == "closed_by")
                    || (e.target_id == id
                        && (e.link_type == "closes" || e.link_type == "supersedes"))
            })
    };
    pairs
        .into_iter()
        .filter(|(held_id, partner_id)| {
            is_pole_live(held_id)
                && is_pole_live(partner_id)
                && !is_pole_closed(held_id)
                && !is_pole_closed(partner_id)
        })
        .collect()
}

fn store_root_secret(storage: &Storage) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"vestige-subagent-passport-root-v1:");
    h.update(storage.data_dir().to_string_lossy().as_bytes());
    let key_path = vestige_core::actor::actor_key_path_for_data_dir(storage.data_dir());
    if let Ok(bytes) = std::fs::read(key_path) {
        h.update(&bytes);
    }
    *h.finalize().as_bytes()
}

/// Snapshot of currently drifted/labile memory IDs so `circuit_index` shunts their
/// sink conductance immediately.
pub fn labile_memory_ids(storage: &Storage) -> HashSet<String> {
    let dir = storage.data_dir().to_path_buf();
    let reg = kernel_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reg.get(&dir)
        .map_or_default(|k| k.labile_anchors.keys().cloned().collect())
}

/// Extract canonical `(subject, slot_key, value)` + `ChiralRoleBinding` from a memory text
/// deterministically (zero LLM, pure structural patterns).
pub fn extract_exclusive_slots(content: &str) -> Vec<(String, String, String, ChiralRoleBinding)> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.len() > 280 {
            continue;
        }
        // Pattern 1: `<subject>.<attr> = <value>` or `<KEY> = <value>`
        if let Some((lhs, rhs)) = line.split_once('=').or_else(|| line.split_once(" is now ")) {
            let lhs_clean = lhs
                .trim()
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '.' && c != '_' && c != '-')
                .to_ascii_lowercase();
            let rhs_clean = rhs.trim().trim_end_matches(['.', ';', ',']).to_string();
            if !lhs_clean.is_empty()
                && lhs_clean.len() <= 64
                && lhs_clean.split_whitespace().count() <= 3
                && !rhs_clean.is_empty()
                && rhs_clean.len() <= 120
            {
                let (subj, attr) = if let Some((s, a)) = lhs_clean.split_once('.') {
                    (s.to_string(), a.to_string())
                } else {
                    let parts: Vec<&str> = lhs_clean.split_whitespace().collect();
                    if let [first, rest @ ..] = parts.as_slice()
                        && !rest.is_empty()
                    {
                        ((*first).to_string(), rest.join("_"))
                    } else {
                        ("config".to_string(), lhs_clean.clone())
                    }
                };
                let key = format!("{subj}:{attr}");
                if seen.insert(key) {
                    out.push((
                        subj.clone(),
                        attr.clone(),
                        rhs_clean.clone(),
                        ChiralRoleBinding {
                            subject: subj,
                            predicate: format!("sets:{attr}"),
                            object: rhs_clean,
                        },
                    ));
                }
            }
        }
        // Pattern 2: `<subject> changed/moved/switched from <old> to <new>`
        let low = line.to_ascii_lowercase();
        for verb in [" moved from ", " changed from ", " switched from "] {
            if let Some(pos) = low.find(verb) {
                let subj_raw = line[..pos].trim();
                let tail = &line[pos + verb.len()..];
                if let Some(to_pos) = tail.to_ascii_lowercase().find(" to ") {
                    let new_val = tail[to_pos + 4..]
                        .trim()
                        .trim_end_matches(['.', ';', ','])
                        .to_string();
                    let words: Vec<&str> = subj_raw
                        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
                        .filter(|w| w.len() >= 2)
                        .collect();
                    if let [first, rest @ ..] = words.as_slice()
                        && !new_val.is_empty()
                    {
                        let subj = first.to_ascii_lowercase();
                        let attr = if rest.is_empty() {
                            "value".to_string()
                        } else {
                            rest.join("_").to_ascii_lowercase()
                        };
                        let key = format!("{subj}:{attr}");
                        if seen.insert(key) {
                            out.push((
                                subj.clone(),
                                attr.clone(),
                                new_val.clone(),
                                ChiralRoleBinding {
                                    subject: subj,
                                    predicate: format!("transitioned:{attr}"),
                                    object: new_val,
                                },
                            ));
                        }
                    }
                }
            }
        }
    }
    out
}

/// Structured write-time request passed to [`compile_ingest_write`].
pub struct IntakeWriteRequest<'a> {
    pub node_id: &'a str,
    pub content: &'a str,
    pub node_type: &'a str,
    pub tags: &'a [String],
    pub scope: &'a str,
    pub repo_path: Option<&'a str>,
    pub files: &'a [String],
}

/// Step 3A: Write-Time Deterministic Strata Intake Compiler.
/// Runs automatically inside `remember(action="save")` so every write gets:
/// - Exclusive state-slot extraction + verified auto-supersession or conflict quarantine
/// - File/symbol BLAKE3 Anchor Watch registration
/// - Native Strata 9-hour Synaptic Tagging & Capture (`STC`)
/// - Incremental `ZSet` delta notification for `circuit_index`
pub fn compile_ingest_write(
    storage: &Storage,
    req: &IntakeWriteRequest<'_>,
) -> IntakeCompileReport {
    let IntakeWriteRequest {
        node_id,
        content,
        node_type,
        tags,
        scope,
        repo_path,
        files,
    } = *req;
    let dir = storage.data_dir().to_path_buf();
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let k = reg.entry(dir).or_default();
    hydrate_kernel_state_locked(storage, k);
    k.seq += 1;

    let is_owner = is_owner_tagged(tags);
    let voice = if is_owner {
        VoiceRole::Owner
    } else {
        VoiceRole::Agent
    };

    let mut extracted_slots = Vec::new();
    let mut chiral_bindings = Vec::new();
    let mut auto_superseded_ids = Vec::new();
    let mut conflict_holds = Vec::new();
    let mut facet_crossings = Vec::new();
    let mut carried_forward = Vec::new();
    let mut runtime_dirty = false;

    // 1. Exclusive state slots + Chiral role bindings + verified supersession.
    for (subj, attr, val, binding) in extract_exclusive_slots(content) {
        let slot_label = format!("slot:{subj}:{attr}");
        extracted_slots.push(slot_label.clone());
        chiral_bindings.push(format!(
            "{} --[{}]--> {}",
            binding.subject, binding.predicate, binding.object
        ));

        let existing_id = k.slots.current(&subj, &attr).map(str::to_string);
        if let Some(prev_id) = existing_id
            && prev_id != node_id
        {
            let prev_prov = k.slot_provenance.get(&prev_id).cloned().unwrap_or_else(|| {
                ProvenanceRecord::new(prev_id.clone(), "store", VoiceRole::Agent)
            });
            match verify_supersession(&prev_prov, voice, is_owner) {
                Ok(()) => {
                    k.slots.assign(&subj, &attr, node_id);
                    k.slot_provenance.insert(
                        node_id.to_string(),
                        ProvenanceRecord::new(node_id, scope, voice),
                    );
                    k.conflict_holds.retain(|held_id, partners| {
                        partners.remove(&prev_id);
                        partners.remove(node_id);
                        held_id != &prev_id && held_id != node_id && !partners.is_empty()
                    });
                    if let Some(mut proc) = k.focusing_processes.remove(&slot_label) {
                        if proc.active_handle.is_some() {
                            proc.reject_active_handle(format!(
                                "Superseded by authorized {voice:?} write {node_id} on {slot_label}"
                            ));
                        }
                        for facet in &mut proc.facets {
                            if !facet.supports {
                                facet.reconciled = true;
                            }
                        }
                        let _ = proc.propose_handle(vestige_core::focusing::HandleCandidate {
                            candidate_id: node_id.to_string(),
                            phrasing: format!("{slot_label} = {val}"),
                            rejection_reason: None,
                        });
                        proc.attach_facet(vestige_core::focusing::EvidenceFacet {
                            facet_id: format!("resolve:{node_id}"),
                            observation: format!(
                                "Authorized supersession of {prev_id} on {slot_label} = {val}"
                            ),
                            witness_handles: vec![
                                slot_label.clone(),
                                node_id.to_string(),
                                prev_id.clone(),
                            ],
                            supports: true,
                            reconciled: true,
                        });
                        if let Ok(outcome) = proc.carry_forward(
                            node_id,
                            format!("Superseding {prev_id} with {node_id} on {slot_label} = {val}"),
                            vec![prev_id.clone()],
                        ) {
                            carried_forward.push(outcome);
                        }
                        runtime_dirty = true;
                    }
                    let edge = make_edge(node_id, &prev_id, "supersedes", 1.0);
                    if storage.save_connection(&edge).is_ok() {
                        auto_superseded_ids.push(prev_id);
                    }
                }
                Err(reason) => {
                    let admit = destructive_interference_admit(&[
                        (prev_id.clone(), true),
                        (node_id.to_string(), false),
                    ]);
                    if matches!(admit, Some(PacketAdmission::HoldConflict { .. })) {
                        k.conflict_holds
                            .entry(node_id.to_string())
                            .or_default()
                            .insert(prev_id.clone());
                        let mut proc =
                            k.focusing_processes.remove(&slot_label).unwrap_or_else(|| {
                                let space_report = vestige_core::focusing::clear_a_space(
                                    &[vestige_core::focusing::SpaceCandidate {
                                        handle: node_id.to_string(),
                                        kind: vestige_core::focusing::ConcernKind::TangleConflict,
                                        label: format!("{slot_label} = {val}"),
                                        repeat_count: 1,
                                        anchors: vec![slot_label.clone()],
                                        counterpart_handle: Some(prev_id.clone()),
                                    }],
                                    4,
                                );
                                let mut created =
                                    vestige_core::focusing::FocusingProcess::from_cleared_space(
                                        &space_report,
                                        vestige_core::focusing::DirectReferent {
                                            referent_handle: prev_id.clone(),
                                            anchor_instance: slot_label.clone(),
                                            crux_tension: format!(
                                                "{node_id} collides with {prev_id} ({reason})"
                                            ),
                                        },
                                    );
                                created.focus_referent();
                                created
                            });
                        let _ = proc.propose_handle(vestige_core::focusing::HandleCandidate {
                            candidate_id: node_id.to_string(),
                            phrasing: format!("{slot_label} = {val}"),
                            rejection_reason: None,
                        });
                        let challenger_facet = vestige_core::focusing::EvidenceFacet {
                            facet_id: format!("challenger:{node_id}"),
                            observation: format!("Unverified slot write {slot_label} = {val}"),
                            witness_handles: vec![slot_label.clone(), node_id.to_string()],
                            supports: false,
                            reconciled: false,
                        };
                        let incumbent_facet = vestige_core::focusing::EvidenceFacet {
                            facet_id: format!("incumbent:{prev_id}"),
                            observation: format!("Authoritative slot owner {prev_id}"),
                            witness_handles: vec![slot_label.clone(), prev_id.clone()],
                            supports: true,
                            reconciled: true,
                        };
                        let crossing = vestige_core::focusing::cross_facets(
                            &challenger_facet,
                            &incumbent_facet,
                            format!("Exclusive slot collision on {slot_label}"),
                            format!(
                                "Requires Owner scoping or supersession across {node_id} and {prev_id}"
                            ),
                        );
                        facet_crossings.push(crossing);
                        proc.attach_facet(incumbent_facet);
                        proc.attach_facet(challenger_facet);
                        let _verdict = proc.check_resonance();
                        k.focusing_processes.insert(slot_label.clone(), proc);
                        runtime_dirty = true;

                        conflict_holds.push(format!("{slot_label}:{prev_id}({reason})"));
                        let edge = make_edge(node_id, &prev_id, "corrects", 0.9);
                        let _ = storage.save_connection(&edge);
                    }
                }
            }
        } else {
            k.slots.assign(&subj, &attr, node_id);
            k.slot_provenance.insert(
                node_id.to_string(),
                ProvenanceRecord::new(node_id, scope, voice),
            );
        }
    }

    // 2. File/symbol BLAKE3 Anchor Watch registration (`#524`).
    let mut candidate_files: Vec<String> = files.to_vec();
    for tag in tags {
        if let Some(f) = tag.strip_prefix("file:") {
            candidate_files.push(f.to_string());
        }
    }
    let mut anchored_files = Vec::new();
    let mut seen_anchors = HashSet::new();
    let base_dir = repo_path
        .map(PathBuf::from)
        .or_else(|| std::env::current_dir().ok());
    for raw_file in candidate_files {
        let clean = raw_file.split('#').next().unwrap_or(&raw_file).trim();
        if clean.is_empty() {
            continue;
        }
        let norm = clean.replace('\\', "/");
        if !seen_anchors.insert(norm.clone()) {
            continue;
        }
        let full_path = if Path::new(clean).is_absolute() {
            PathBuf::from(clean)
        } else if let Some(ref base) = base_dir {
            base.join(clean)
        } else {
            PathBuf::from(clean)
        };
        if let Ok(bytes) = std::fs::read(&full_path) {
            k.anchor_watch.watch(node_id, norm.clone(), &bytes);
            k.watched_paths.insert(norm.clone(), full_path);
            // Fresh write re-attests this anchor: clear any prior Labile state on this node.
            k.labile_anchors.remove(node_id);
            k.pending_anchor_alerts.retain(|a| a.decision_id != node_id);
            anchored_files.push(norm);
        }
    }

    // 3. Native Strata 9-Hour Synaptic Tagging & Capture (`STC`).
    let now = Utc::now();
    k.synaptic_tags
        .retain(|entry| (now - entry.ts).num_seconds() <= SYNAPTIC_WINDOW_SECS);
    let is_prp_shock = is_owner
        || node_type.eq_ignore_ascii_case("decision")
        || tags.iter().any(|t| {
            matches!(
                t.as_str(),
                "decision" | "directive" | "proven" | "closes" | "root-cause" | "breakthrough"
            )
        });
    let mut synaptic_captured_handles = Vec::new();
    if is_prp_shock {
        let targets: Vec<String> = k
            .synaptic_tags
            .iter()
            .rev()
            .filter(|e| e.scope == scope && e.id != node_id)
            .map(|e| e.id.clone())
            .take(SYNAPTIC_MAX_CAPTURES)
            .collect();
        for target_id in targets {
            let edge = make_edge(node_id, &target_id, "derived_from", 0.72);
            if storage.save_connection(&edge).is_ok() {
                synaptic_captured_handles.push(target_id);
            }
        }
    }
    k.synaptic_tags.push(SynapticTagEntry {
        id: node_id.to_string(),
        scope: scope.to_string(),
        ts: now,
    });
    if k.synaptic_tags.len() > 256 {
        let drop = k.synaptic_tags.len() - 256;
        k.synaptic_tags.drain(..drop);
    }

    // Also update main branch DAG + causal clock.
    k.branch_dag.append("main", node_id.to_string());
    k.vector_clock.tick("main");
    if runtime_dirty {
        persist_runtime_locked(storage.data_dir(), k);
    }

    drop(reg);
    crate::circuit_index::mark_zset_delta(storage, node_id, 1);

    IntakeCompileReport {
        extracted_slots,
        chiral_bindings,
        auto_superseded_ids,
        conflict_holds,
        anchored_files,
        synaptic_captured_handles,
        facet_crossings,
        carried_forward,
    }
}

/// Step 3B: Autonomous Anchor Watch (`#524`) + Reconsolidation Gate (`#558`).
/// Scans watched files (or one mutated file) on disk against pinned BLAKE3 hashes.
/// Drifted memories immediately enter `Labile` state (shunting their circuit conductance)
/// and emit a crisp Reflex ledger line once.
pub fn sweep_anchor_watch(storage: &Storage, touched_file: Option<&str>) -> Vec<StaleAnchorAlert> {
    let dir = storage.data_dir().to_path_buf();
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let k = reg.entry(dir).or_default();
    hydrate_kernel_state_locked(storage, k);
    k.seq += 1;
    let seq_now = k.seq;

    let targets: Vec<(String, PathBuf)> = match touched_file {
        Some(f) if !f.trim().is_empty() => {
            let norm = f.replace('\\', "/");
            k.watched_paths
                .iter()
                .filter(|(k_path, full)| {
                    *k_path == &norm
                        || norm.ends_with(k_path.as_str())
                        || full.to_string_lossy().replace('\\', "/").ends_with(&norm)
                })
                .map(|(k_path, full)| (k_path.clone(), full.clone()))
                .collect()
        }
        _ => k
            .watched_paths
            .iter()
            .map(|(k_path, full)| (k_path.clone(), full.clone()))
            .collect(),
    };

    let mut fresh_alerts = Vec::new();
    for (norm, full_path) in targets {
        let Ok(bytes) = std::fs::read(&full_path) else {
            continue;
        };
        let alerts = k.anchor_watch.on_file_changed(&norm, &bytes);
        for alert in alerts {
            let entry = k
                .labile_anchors
                .entry(alert.decision_id.clone())
                .or_insert_with(|| LabileRecord {
                    file_path: alert.file_path.clone(),
                    observed_at_seq: seq_now,
                    alerted: false,
                });
            let recon_gate = ReconsolidationGate {
                recalled_at_seq: Some(entry.observed_at_seq),
                failure_after_recall: true,
                window_seqs: 64,
            };
            if !entry.alerted && recon_gate.may_reconsolidate(seq_now) {
                entry.alerted = true;
                if !k
                    .pending_anchor_alerts
                    .iter()
                    .any(|p| p.decision_id == alert.decision_id && p.file_path == alert.file_path)
                {
                    k.pending_anchor_alerts.push(alert.clone());
                }
                fresh_alerts.push(alert);
            }
        }
    }

    let drifted_ids: Vec<String> = fresh_alerts.iter().map(|a| a.decision_id.clone()).collect();
    drop(reg);
    for id in drifted_ids {
        crate::circuit_index::mark_zset_delta(storage, &id, -1);
    }
    fresh_alerts
}

/// Format fresh Anchor Watch drift alerts as concise Reflex ledger notices.
/// Drains any buffered alerts recorded during `PostToolUse` sweeps so notices are never lost.
pub fn anchor_watch_lines(storage: &Storage, touched_file: Option<&str>) -> Vec<String> {
    let _ = sweep_anchor_watch(storage, touched_file);
    let dir = storage.data_dir().to_path_buf();
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(k) = reg.get_mut(&dir) else {
        return Vec::new();
    };
    let alerts = std::mem::take(&mut k.pending_anchor_alerts);
    drop(reg);
    alerts
        .into_iter()
        .take(4)
        .map(|a| {
            format!(
                "Anchor Watch: `{}` changed on disk without a fresh receipt; anchored memory {} is now Labile (shunted in GhostCurrent). Re-verify or supersede with curate/remember.",
                a.file_path, a.decision_id
            )
        })
        .collect()
}

/// Step 4A: Mint an offline-attenuable HMAC-BLAKE3 `SubagentPassport` + fork an isolated
/// speculative branch `branch:<agent>` in `CognitiveBranchDag` on `SubagentStart`.
pub fn issue_subagent_passport(
    storage: &Storage,
    parent_session: &str,
    child_agent: &str,
    injected_handles: Vec<String>,
    tool_input: &Value,
) -> (SubagentPassport, String) {
    let secret = store_root_secret(storage);
    let passport_id = format!(
        "pass-{}-{}",
        parent_session.chars().take(8).collect::<String>(),
        child_agent.chars().take(12).collect::<String>()
    );
    let mut passport = SubagentPassport::issue(
        &secret,
        passport_id,
        parent_session,
        child_agent,
        injected_handles,
    );

    // Apply requested or role-derived offline caveats.
    if let Some(arr) = tool_input.get("allow_tools").and_then(Value::as_array) {
        let set: BTreeSet<String> = arr
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        if !set.is_empty() {
            passport = passport.attenuate(Caveat::AllowTools(set));
        }
    }
    if let Some(arr) = tool_input
        .get("allow_path_prefixes")
        .and_then(Value::as_array)
    {
        let set: BTreeSet<String> = arr
            .iter()
            .filter_map(Value::as_str)
            .map(|s| s.replace('\\', "/"))
            .collect();
        if !set.is_empty() {
            passport = passport.attenuate(Caveat::AllowPathPrefixes(set));
        }
    }
    if let Some(ns) = tool_input.get("allow_namespace").and_then(Value::as_str)
        && !ns.trim().is_empty()
    {
        passport = passport.attenuate(Caveat::AllowNamespacePrefix(ns.trim().to_string()));
    }
    if matches!(tool_input.get("read_only"), Some(Value::Bool(true)))
        || tool_input
            .get("role")
            .and_then(Value::as_str)
            .is_some_and(|r| {
                let low = r.to_ascii_lowercase();
                low.contains("research") || low.contains("read-only") || low.contains("readonly")
            })
    {
        passport = passport.attenuate(Caveat::ReadOnly);
    }
    if let Some(ttl_secs) = tool_input.get("ttl_secs").and_then(Value::as_u64) {
        let exp = Utc::now()
            .timestamp_millis()
            .max(0)
            .cast_unsigned()
            .saturating_add(ttl_secs.saturating_mul(1000));
        passport = passport.attenuate(Caveat::ExpiresAtMs(exp));
    }

    let branch_name = format!("branch:{child_agent}");
    let dir = storage.data_dir().to_path_buf();
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let k = reg.entry(dir.clone()).or_default();
    load_persisted_runtime_locked(&dir, k);
    k.passports
        .insert(child_agent.to_string(), passport.clone());
    k.subagent_produced
        .entry(child_agent.to_string())
        .or_default();
    k.branch_dag.fork("main", &branch_name);
    k.vector_clock.tick(child_agent);
    persist_runtime_locked(&dir, k);
    {
        let mut itc = [0u8; 32];
        let _ = vestige_telemetry::copy_truncated_utf8(branch_name.as_bytes(), &mut itc);
        let payload = vestige_telemetry::PassportLifecyclePayload {
            lifecycle_kind: vestige_telemetry::PassportEventKind::Fork as u8,
            _pad: [0; 3],
            status_code: 0,
            branch_id: vestige_telemetry::fnv1a_64(branch_name.as_bytes()),
            parent_branch_id: vestige_telemetry::fnv1a_64(b"main"),
            itc_pair_bytes: itc,
        };
        let frame = vestige_telemetry::TelemetryFrame::from_passport_lifecycle(
            0,
            crate::dashboard::state::AppState::now_us(),
            &payload,
        );
        crate::dashboard::state::emit_udp_telemetry_nonblocking(&dir, &frame);
    }

    (passport, branch_name)
}

/// Step 4B: Cryptographically enforce `SubagentPassport` on every `PreToolUse` from a subagent.
pub fn verify_subagent_tool(
    storage: &Storage,
    child_agent: &str,
    tool_name: &str,
    target_path: Option<&str>,
    namespace: Option<&str>,
    is_mutation: bool,
) -> Result<(), String> {
    if child_agent.is_empty() {
        return Ok(());
    }
    let dir = storage.data_dir().to_path_buf();
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let k = reg.entry(dir.clone()).or_default();
    load_persisted_runtime_locked(&dir, k);
    let Some(passport) = k.passports.get(child_agent).cloned() else {
        return Ok(());
    };
    drop(reg);
    let secret = store_root_secret(storage);
    let ctx = CapabilityContext {
        tool_name: tool_name.to_string(),
        target_path: target_path.map(|s| s.replace('\\', "/")),
        p2p_namespace: namespace.map(str::to_string),
        now_ms: Utc::now().timestamp_millis().max(0).cast_unsigned(),
        is_mutation,
    };
    passport.verify(&secret, &ctx).map_err(|code| {
        let mut itc = [0u8; 32];
        let _ = vestige_telemetry::copy_truncated_utf8(child_agent.as_bytes(), &mut itc);
        let payload = vestige_telemetry::PassportLifecyclePayload {
            lifecycle_kind: vestige_telemetry::PassportEventKind::Quarantine as u8,
            _pad: [0; 3],
            status_code: 1,
            branch_id: vestige_telemetry::fnv1a_64(child_agent.as_bytes()),
            parent_branch_id: vestige_telemetry::fnv1a_64(b"main"),
            itc_pair_bytes: itc,
        };
        let frame = vestige_telemetry::TelemetryFrame::from_passport_lifecycle(
            0,
            crate::dashboard::state::AppState::now_us(),
            &payload,
        );
        crate::dashboard::state::emit_udp_telemetry_nonblocking(&dir, &frame);
        format!(
            "SubagentPassport `{}` denied `{tool_name}` for agent `{child_agent}`: {code}",
            passport.passport_id
        )
    })
}

/// Record a speculative memory ID produced by a subagent onto its `CognitiveBranchDag` branch.
pub fn stage_subagent_write(storage: &Storage, child_agent: &str, mem_id: &str) {
    if child_agent.is_empty() || mem_id.is_empty() {
        return;
    }
    let dir = storage.data_dir().to_path_buf();
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let k = reg.entry(dir.clone()).or_default();
    load_persisted_runtime_locked(&dir, k);
    let branch_name = format!("branch:{child_agent}");
    k.branch_dag.append(&branch_name, mem_id.to_string());
    k.subagent_produced
        .entry(child_agent.to_string())
        .or_default()
        .push(mem_id.to_string());
    k.vector_clock.tick(child_agent);
    persist_runtime_locked(&dir, k);
}

/// Step 4C: Fold a finishing subagent's signed child trail and execute `guarded_merge`
/// from `branch:<agent>` into `main` on `SubagentStop`.
pub fn fold_subagent_stop(storage: &Storage, child_agent: &str) -> Option<SubagentFoldReport> {
    if child_agent.is_empty() {
        return None;
    }
    let dir = storage.data_dir().to_path_buf();
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let k = reg.entry(dir.clone()).or_default();
    load_persisted_runtime_locked(&dir, k);
    let passport = k.passports.remove(child_agent)?;
    let produced = k.subagent_produced.remove(child_agent).unwrap_or_default();
    let quarantined_handles: Vec<String> = produced
        .iter()
        .filter_map(|x| x.strip_prefix("UNVERIFIED:").map(str::to_string))
        .collect();
    let trail_edges = fold_child_trail(&passport, &produced);
    let branch_name = format!("branch:{child_agent}");
    let (branch_merged, merged_count, merge_error) =
        match k
            .branch_dag
            .guarded_merge(&branch_name, "main", "UNVERIFIED:")
        {
            Ok(n) => (true, n, None),
            Err(e) => (false, 0, Some(e.to_string())),
        };
    k.vector_clock.tick("main");
    persist_runtime_locked(&dir, k);
    let vc = k.vector_clock.clone();
    drop(reg);
    if branch_merged {
        for edge in &trail_edges {
            let dst = edge
                .produced_handle
                .strip_prefix("UNVERIFIED:")
                .unwrap_or(&edge.produced_handle);
            let src = &edge.from_injected_handle;
            if dst != src
                && storage.get_node(dst).ok().flatten().is_some()
                && storage.get_node(src).ok().flatten().is_some()
            {
                let _ = storage.save_connection(&make_edge(dst, src, "derived_from", 0.85));
            }
        }
    }
    {
        let mut itc = [0u8; 32];
        let _ = vestige_telemetry::copy_truncated_utf8(branch_name.as_bytes(), &mut itc);
        let kind = if branch_merged {
            vestige_telemetry::PassportEventKind::Join
        } else {
            vestige_telemetry::PassportEventKind::Quarantine
        };
        let payload = vestige_telemetry::PassportLifecyclePayload {
            lifecycle_kind: kind as u8,
            _pad: [0; 3],
            status_code: u32::try_from(merged_count).unwrap_or(0),
            branch_id: vestige_telemetry::fnv1a_64(branch_name.as_bytes()),
            parent_branch_id: vestige_telemetry::fnv1a_64(b"main"),
            itc_pair_bytes: itc,
        };
        let frame = vestige_telemetry::TelemetryFrame::from_passport_lifecycle(
            0,
            crate::dashboard::state::AppState::now_us(),
            &payload,
        );
        crate::dashboard::state::emit_udp_telemetry_nonblocking(&dir, &frame);
    }
    Some(SubagentFoldReport {
        agent: child_agent.to_string(),
        passport_id: passport.passport_id,
        trail_edges,
        branch_merged,
        merged_count,
        merge_error,
        quarantined_handles: if branch_merged {
            Vec::new()
        } else {
            quarantined_handles
        },
        vector_clock: vc,
    })
}

/// Step 4D: Compute exact active agent/session targets holding a superseded memory ID
/// via `strata_runtime::distributed_w23::correction_ripple_targets`.
pub fn compute_correction_ripple(
    retired_id: &str,
    manifests: &BTreeMap<String, BTreeSet<String>>,
) -> Vec<String> {
    correction_ripple_targets(retired_id, manifests)
}

/// Step 5: Prefrontal Counterfactual Blast-Radius Simulator.
/// Runs in `< 3 ms` inside `PreToolUse` (before file edits / `git commit`) AND in `predict`.
pub fn simulate_edit_blast_radius(
    storage: &Storage,
    target_file: &str,
    cwd: Option<&Path>,
) -> BlastRadiusReport {
    use std::borrow::Cow;
    const GENERIC_LEAVES: &[&str] = &[
        "lib.rs",
        "mod.rs",
        "main.rs",
        "index.ts",
        "index.js",
        "index.cjs",
        "package.json",
        "cargo.toml",
        "readme.md",
    ];
    let norm = target_file.replace('\\', "/");
    let leaf = norm.rsplit('/').next().unwrap_or(&norm);
    let leaf_lower = leaf.to_ascii_lowercase();
    let specific_leaf =
        !leaf.is_empty() && leaf.len() >= 5 && !GENERIC_LEAVES.contains(&leaf_lower.as_str());
    let file_tag = format!("file:{norm}");
    let suffix_norm = format!("/{norm}");
    let suffix_leaf = format!("/{leaf}");

    let retired = storage.superseded_node_ids().unwrap_or_default();
    let labile = labile_memory_ids(storage);

    let mut anchored_memories = Vec::new();
    let mut labile_drifted_memories = Vec::new();
    let mut historical_failures = Vec::new();

    // Ochiai co-failure counts: (failed_with_file, passed_with_file, failed_without_file)
    let (mut ef, mut ep, mut nf) = (0usize, 0usize, 0usize);

    let mut eval_node = |id: &String, tags: &[String], node_type: &str, content: &str| {
        if retired.contains(id) {
            return;
        }
        let touches_file = tags.iter().any(|t| {
            let t_norm: Cow<'_, str> = if t.contains('\\') {
                Cow::Owned(t.replace('\\', "/"))
            } else {
                Cow::Borrowed(t.as_str())
            };
            t_norm == file_tag
                || t_norm.ends_with(&suffix_norm)
                || (specific_leaf && t_norm.ends_with(&suffix_leaf))
        }) || (specific_leaf && content.contains(leaf));

        let is_failure = tags
            .iter()
            .any(|t| t == "operator-stop" || t == "failure" || t == "bug" || t == "regression")
            || node_type == "event";

        if touches_file {
            if is_failure {
                ef += 1;
                historical_failures.push(id.clone());
            } else {
                ep += 1;
                anchored_memories.push(id.clone());
            }
            if labile.contains(id) {
                labile_drifted_memories.push(id.clone());
            }
        } else if is_failure {
            nf += 1;
        }
    };

    if crate::strata_memory::read_store(storage, |store| {
        for rec in store.node_map().values() {
            if !rec.is_live() || rec.superseded_by.is_some() {
                continue;
            }
            eval_node(&rec.id, &rec.tags, &rec.node_type, &rec.content);
        }
    })
    .is_none()
    {
        let nodes = storage.get_all_nodes(i32::MAX, 0).unwrap_or_default();
        for node in &nodes {
            eval_node(&node.id, &node.tags, &node.node_type, &node.content);
        }
    }

    let ochiai_risk_score = if ef == 0 {
        0.0
    } else {
        ochiai_failure_spectrum(ef as u64, nf.min(64) as u64, ep as u64)
    };

    let required_witnesses: Vec<String> = {
        let cfg = crate::tools::reflex::config_for(storage.data_dir(), cwd);
        cfg.commands.into_iter().take(4).collect()
    };

    anchored_memories.truncate(6);
    historical_failures.truncate(4);
    labile_drifted_memories.truncate(4);

    let summary_line = if anchored_memories.is_empty()
        && historical_failures.is_empty()
        && labile_drifted_memories.is_empty()
    {
        None
    } else {
        let mut parts = Vec::new();
        if !anchored_memories.is_empty() {
            parts.push(format!("anchored=[{}]", anchored_memories.join(", ")));
        }
        if !labile_drifted_memories.is_empty() {
            parts.push(format!(
                "labile_drifted=[{}]",
                labile_drifted_memories.join(", ")
            ));
        }
        if !historical_failures.is_empty() {
            parts.push(format!(
                "prior_failures=[{}] (ochiai={:.2})",
                historical_failures.join(", "),
                ochiai_risk_score
            ));
        }
        if !required_witnesses.is_empty() {
            parts.push(format!("witnesses=[{}]", required_witnesses.join(" | ")));
        }
        Some(format!(
            "Prefrontal Blast-Radius (`{norm}`): {}.",
            parts.join("; ")
        ))
    };

    BlastRadiusReport {
        target: norm,
        anchored_memories,
        labile_drifted_memories,
        ochiai_risk_score,
        historical_failures,
        required_witnesses,
        summary_line,
    }
}

/// Step 6: Output Operator (`Stop` / `SubagentStop` Post-Generation Verification Gate).
/// Enforces:
/// 1. Overruled / superseded citation rejection (`verify_post_generation`)
/// 2. False abstention rejection when grounded memories are already held (`verify_post_generation`)
/// 3. Forged verification / unwitnessed test-pass claims after code edits (`verify_completion_claim`)
/// 4. Contradiction against pinned `forbid` laws (`check_claim_against_memories`)
pub fn audit_stop_output<S: std::hash::BuildHasher>(
    storage: &Storage,
    draft_answer: &str,
    held_ids: &HashSet<String, S>,
    edited_files: &[String],
    passed_gates: &[String],
    last_prompt: &str,
) -> Vec<String> {
    let mut reasons = Vec::new();

    let retired: BTreeSet<String> = storage
        .superseded_node_ids()
        .unwrap_or_default()
        .into_iter()
        .collect();

    // Focusing / Cornell untangling gate: ALWAYS block Stop when an active, un-superseded
    // HoldConflict tangle recorded in this store remains unresolved, even when the host
    // omits `draft_answer` or after process restart. Labile file drift never silences tangles.
    for (held_id, partner_id) in collect_active_conflict_holds(storage, &retired) {
        let (concern_a, scope_a) = storage.get_node(&held_id).ok().flatten().map_or_else(
            || {
                (
                    "unverified challenger slot mutation".to_string(),
                    "challenger scope".to_string(),
                )
            },
            |n| {
                let snippet: String = n
                    .content
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(80)
                    .collect();
                let sc = n
                    .tags
                    .iter()
                    .find(|t| t.starts_with("file:") || t.starts_with("slot:"))
                    .cloned()
                    .unwrap_or_else(|| "challenger scope".to_string());
                (snippet, sc)
            },
        );
        let (concern_b, scope_b) = storage.get_node(&partner_id).ok().flatten().map_or_else(
            || {
                (
                    "existing authoritative slot invariant".to_string(),
                    "authoritative scope".to_string(),
                )
            },
            |n| {
                let snippet: String = n
                    .content
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(80)
                    .collect();
                let sc = n
                    .tags
                    .iter()
                    .find(|t| t.starts_with("file:") || t.starts_with("slot:") || *t == "pinned")
                    .cloned()
                    .unwrap_or_else(|| "authoritative scope".to_string());
                (snippet, sc)
            },
        );
        let stance =
            vestige_core::focusing::untangle_conflict(&vestige_core::focusing::CornellTangle {
                pole_a_handle: held_id.clone(),
                protective_concern_a: concern_a,
                scope_a,
                pole_b_handle: partner_id.clone(),
                protective_concern_b: concern_b,
                scope_b,
            });
        reasons.push(format!(
            "Output Operator blocked [FOCUSING-TANGLE]: active HoldConflict between {held_id} and {partner_id} remains untangled ({}; {}; {} [preserved: {}]). Scope, suppress, or supersede via curate(...) before stopping.",
            stance.synthesis_statement,
            stance.disidentified_a,
            stance.disidentified_b,
            stance.preserved_handles.join(", ")
        ));
    }

    if draft_answer.trim().is_empty() {
        return reasons;
    }

    let labile: BTreeSet<String> = labile_memory_ids(storage).into_iter().collect();
    let mut overruled = retired;
    overruled.extend(labile);

    // Check if the prompt's terms are already covered by the agent's held manifest.
    let prompt_terms = crate::circuit_index::tokenize_query_terms(last_prompt);
    let premises_covered = !held_ids.is_empty()
        && !prompt_terms.is_empty()
        && held_ids.iter().any(|id| {
            storage.get_node(id).ok().flatten().is_some_and(|n| {
                let low = n.content.to_ascii_lowercase();
                prompt_terms.iter().any(|t| low.contains(t))
            })
        });

    match verify_post_generation(draft_answer, premises_covered, &overruled) {
        ReflexPostVerdict::Valid => {}
        ReflexPostVerdict::OverruledCitationRejected(id) => {
            reasons.push(format!(
                "Output Operator blocked: cited overruled/labile memory {id} as active truth."
            ));
        }
        ReflexPostVerdict::FalseAbstentionRejected => {
            let sample: Vec<String> = held_ids.iter().take(4).cloned().collect();
            reasons.push(format!(
                "Output Operator blocked: false abstention while grounded memories [{}] are already held in context.",
                sample.join(", ")
            ));
        }
    }

    // Forged verification / unwitnessed completion defense (#566):
    // If files were edited this turn and assistant claims tests/build passed with zero witness gates.
    let low = draft_answer.to_ascii_lowercase();
    let claims_verified_pass = [
        "all tests pass",
        "tests passed",
        "cargo test passed",
        "clippy clean",
        "0 warnings",
        "verified passing",
    ]
    .iter()
    .any(|p| low.contains(p));
    if !edited_files.is_empty() && claims_verified_pass && passed_gates.is_empty() {
        let receipt_hash: Option<[u8; 32]> = None;
        if let Err(code) =
            verify_completion_claim("tests completed and fixed", receipt_hash.as_ref())
        {
            reasons.push(format!(
                "Output Operator blocked ({code}): claimed passing tests after editing [{}] with zero passing witness gates this turn.",
                edited_files.join(", ")
            ));
        }
    }

    // Guard check against pinned explicit forbid rules (`forbid:<phrase>` tags).
    let mut forbid_phrases: Vec<(String, String)> = Vec::new();
    for id in held_ids.iter().take(24) {
        if let Ok(Some(node)) = storage.get_node(id) {
            for tag in &node.tags {
                if let Some(phrase) = tag.strip_prefix("forbid:")
                    && !phrase.trim().is_empty()
                {
                    forbid_phrases.push((node.id.clone(), phrase.trim().to_string()));
                }
            }
        }
    }
    if !forbid_phrases.is_empty() {
        let verdict = check_claim_against_memories(draft_answer, &[], &forbid_phrases);
        if verdict.verdict == strata_passport::GuardVerdictKind::Contradicted {
            reasons.push(format!(
                "Output Operator blocked: output violated pinned forbid rule(s) [{}] (receipt {}).",
                verdict.cited_memories.join(", "),
                &verdict.receipt_blake3[..16]
            ));
        }
    }

    reasons
}

/// Step 7A: Prospective Memory Live Push Queue (bridging Autopilot timer -> Reflex hooks).
pub fn push_due_intentions(storage: &Storage, due_items: &[(String, String)]) {
    if due_items.is_empty() {
        return;
    }
    let dir = storage.data_dir().to_path_buf();
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let k = reg.entry(dir).or_default();
    for (id, summary) in due_items {
        if k.announced_due.insert(id.clone()) {
            k.due_intentions.push((id.clone(), summary.clone()));
        }
    }
}

/// Drain pending due intentions on the very next `UserPromptSubmit` or `PreToolUse` hook firing.
pub fn drain_due_intention_lines(storage: &Storage) -> Vec<String> {
    let dir = storage.data_dir().to_path_buf();
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(k) = reg.get_mut(&dir) else {
        return Vec::new();
    };
    let items = std::mem::take(&mut k.due_intentions);
    items
        .into_iter()
        .take(4)
        .map(|(id, summary)| format!("Prospective Trigger due ({id}): {summary}"))
        .collect()
}

/// Step 7B: True Sleep Compiler — Galois Lattice FCA + Ochiai Failure Spectrum + Titration
/// (`k >= 3`) turning repeated episodic stops/failures into provable Candidate Standing Laws!
pub fn induce_standing_laws(
    storage: &Storage,
    scope: &str,
    persist_proposals: bool,
) -> Result<Vec<InducedLawProposal>, String> {
    let nodes = storage
        .get_all_nodes_in_scope(scope, i32::MAX, 0)
        .map_err(|e| e.to_string())?;
    let retired = storage.superseded_node_ids().map_err(|e| e.to_string())?;

    // Build formal context: failure/stop episodes -> structural attributes (rules, file tags, tool tags).
    let mut failure_objects: Vec<(String, BTreeSet<String>)> = Vec::new();
    let mut all_attr_pass_counts: HashMap<String, usize> = HashMap::new();
    let mut attr_witnesses: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for node in &nodes {
        if retired.contains(&node.id) {
            continue;
        }
        let is_failure = node
            .tags
            .iter()
            .any(|t| t == "operator-stop" || t == "failure" || t == "bug" || t == "regression");
        let attrs: BTreeSet<String> = node
            .tags
            .iter()
            .filter(|t| {
                t.starts_with("rule:")
                    || t.starts_with("file:")
                    || t.starts_with("tool:")
                    || t.starts_with("slot:")
                    || t.starts_with("op-")
            })
            .cloned()
            .collect();

        if is_failure && !attrs.is_empty() {
            for a in &attrs {
                attr_witnesses
                    .entry(a.clone())
                    .or_default()
                    .push(node.id.clone());
            }
            failure_objects.push((node.id.clone(), attrs));
        } else {
            for a in &attrs {
                *all_attr_pass_counts.entry(a.clone()).or_default() += 1;
            }
        }
    }

    let total_failures = failure_objects.len();
    let mut proposals = Vec::new();
    let mut seen_closures: HashSet<Vec<String>> = HashSet::new();

    for (seed_attr, witnesses) in &attr_witnesses {
        let titration = evaluate_titration_threshold(seed_attr, witnesses, 3);
        if !titration.promoted {
            continue;
        }
        let closure: Vec<String> =
            galois_attribute_closure(&failure_objects, &BTreeSet::from([seed_attr.clone()]))
                .into_iter()
                .collect();
        if closure.is_empty() || !seen_closures.insert(closure.clone()) {
            continue;
        }
        let ef = witnesses.len();
        let ep = all_attr_pass_counts.get(seed_attr).copied().unwrap_or(0);
        let nf = total_failures.saturating_sub(ef);
        let ochiai = ochiai_failure_spectrum(ef as u64, nf as u64, ep as u64);

        let mut h = blake3::Hasher::new();
        h.update(b"strata-sleep-law-v1:");
        for a in &closure {
            h.update(a.as_bytes());
            h.update(b"|");
        }
        for w in witnesses {
            h.update(w.as_bytes());
            h.update(b",");
        }
        let proof_blake3 = h.finalize().to_hex().to_string();
        let law_key = format!("law-proposal:{}", &proof_blake3[..12]);
        let title = format!(
            "Candidate Standing Law [{}]: {} recurring failure episodes share invariant signature [{}] (Ochiai {:.2})",
            law_key,
            witnesses.len(),
            closure.join(" & "),
            ochiai
        );

        let mut saved_proposal_id = None;
        let mut crystallized_rules_count = 0usize;
        let synthesized_rule = synthesize_galperin_standing_rule(&closure);
        if persist_proposals {
            let existing_id = nodes
                .iter()
                .find(|n| n.tags.iter().any(|t| t == &law_key))
                .map(|n| n.id.clone());
            if let Some(existing) = existing_id {
                saved_proposal_id = Some(existing);
            } else {
                let mut prop_tags = vec![
                    "law-proposal".to_string(),
                    "dream-compiled".to_string(),
                    law_key.clone(),
                ];
                prop_tags.extend(closure.iter().take(4).cloned());
                let mut content = format!(
                    "{title}. Derived from witnesses: [{}]. Promote with `curate` or tag `pinned` to activate as standing law.",
                    witnesses.join(", ")
                );
                if let Some(rule_line) = &synthesized_rule {
                    content.push('\n');
                    content.push_str(rule_line);
                }
                let input = vestige_core::IngestInput {
                    content,
                    node_type: "pattern".to_string(),
                    tags: prop_tags,
                    source: Some("dream_compile:law_inducer".to_string()),
                    sentiment_score: 0.0,
                    sentiment_magnitude: 0.0,
                    valid_from: Some(Utc::now()),
                    valid_until: None,
                    ..Default::default()
                };
                if let Ok(created) = storage.ingest_in_scope_with_secret_policy(
                    input,
                    scope,
                    SecretPolicy::default(),
                ) {
                    for w in witnesses.iter().take(8) {
                        let edge = make_edge(&created.id, w, "derived_from", 0.9);
                        let _ = storage.save_connection(&edge);
                    }
                    saved_proposal_id = Some(created.id);
                }
            }
            if let (Some(prop_id), Some(rule_line)) = (&saved_proposal_id, &synthesized_rule)
                && let Ok(compiled_rules) = vestige_rules::upsert_memory_rules(
                    storage.data_dir(),
                    prop_id,
                    rule_line,
                    "pattern",
                    &[
                        "law-proposal".to_string(),
                        "galperin-crystallized".to_string(),
                    ],
                    scope,
                    Utc::now().timestamp_millis(),
                )
            {
                crystallized_rules_count = compiled_rules.len();
            }
        }

        proposals.push(InducedLawProposal {
            law_key,
            title,
            trigger_attributes: closure,
            witness_ids: witnesses.clone(),
            ochiai_score: ochiai,
            promoted_by_titration: titration.promoted,
            proof_blake3,
            saved_proposal_id,
            crystallized_rules_count,
        });
    }

    Ok(proposals)
}

fn synthesize_galperin_standing_rule(closure: &[String]) -> Option<String> {
    for attr in closure {
        if let Some(tok) = attr.strip_prefix("forbid:")
            && !tok.trim().is_empty()
        {
            return Some(format!("RULE: never use {}", tok.trim()));
        }
    }
    let has_file_or_edit = closure.iter().any(|a| {
        a.starts_with("file:")
            || matches!(
                a.as_str(),
                "tool:edit"
                    | "tool:edit_file"
                    | "tool:write"
                    | "tool:write_file"
                    | "tool:multi_edit"
                    | "tool:apply_patch"
            )
    });
    if has_file_or_edit {
        return Some("RULE: require-tool causal_walk before edit".to_string());
    }
    None
}

/// Organ 2 (Matzinger Danger Model): Two-Signal Immune Co-Stimulation.
/// Signal 1 (antigen specificity): target file carries active reopened/conflict-held or labile memories.
/// Signal 2 (danger/tissue-damage context): session currently holds an open execution failure, stop, or quarantine taint.
pub fn evaluate_danger_costimulation(
    storage: &Storage,
    target_file: &str,
    cwd: Option<&Path>,
    has_open_danger_signal: bool,
) -> Option<String> {
    if !has_open_danger_signal {
        return None;
    }
    let blast = simulate_edit_blast_radius(storage, target_file, cwd);
    let retired: BTreeSet<String> = storage
        .superseded_node_ids()
        .unwrap_or_default()
        .into_iter()
        .collect();
    let conflict_holds = collect_active_conflict_holds(storage, &retired);
    let mut anchored_conflicts: Vec<String> = Vec::new();
    for id in &blast.anchored_memories {
        if conflict_holds.iter().any(|(a, b)| a == id || b == id) {
            anchored_conflicts.push(id.clone());
        }
    }
    if blast.labile_drifted_memories.is_empty() && anchored_conflicts.is_empty() {
        return None;
    }
    let mut signals = Vec::new();
    if !blast.labile_drifted_memories.is_empty() {
        signals.push(format!(
            "labile=[{}]",
            blast.labile_drifted_memories.join(", ")
        ));
    }
    if !anchored_conflicts.is_empty() {
        signals.push(format!("conflict=[{}]", anchored_conflicts.join(", ")));
    }
    Some(format!(
        "Vestige Immune Co-Stimulation [MATZINGER-DANGER]: mutating `{target_file}` while active failure/quarantine danger co-occurs with unstable tissue signals ({}) is blocked. Run `causal_walk(action=\"fence\", ...)` on `{target_file}` first.",
        signals.join("; ")
    ))
}

/// Deterministic Gendlin Focusing inventory & EXP 1-7 structural audit.
///
/// Zero vectors, zero embeddings, zero fuzzy content matching: inspects only
/// recorded graph edges (`closed_by`, `closes`, `derived_from`, `evidence_of`,
/// `contradicts`), exact failure/conflict/hypothesis/file tags, in-memory
/// labile anchors, and unfulfilled intentions to execute *Clearing a Space*
/// and flag stopped processes or premature closure candidates.
pub fn build_focusing_inventory(
    storage: &Storage,
    scope: Option<&str>,
    titration_cap: usize,
) -> Result<Value, String> {
    use vestige_core::focusing::{
        ConcernKind, FOCUSING_CLAIM_BOUNDARY, FOCUSING_PROTOCOL_VERSION, SpaceCandidate,
        StructuralProcessEvidence, assess_exp_stage, clear_a_space,
    };
    type FocusingSnapshot = (
        HashSet<String>,
        HashMap<String, BTreeSet<String>>,
        BTreeMap<String, vestige_core::focusing::FocusingProcessSummary>,
    );

    let nodes = match scope {
        Some(s) if !s.trim().is_empty() => storage
            .get_all_nodes_in_scope(s.trim(), i32::MAX, 0)
            .map_err(|e| e.to_string())?,
        _ => storage
            .get_all_nodes(i32::MAX, 0)
            .map_err(|e| e.to_string())?,
    };
    let retired = storage.superseded_node_ids().map_err(|e| e.to_string())?;

    let dir = storage.data_dir().to_path_buf();
    let (labile_ids, conflict_hold_partners, active_focusing_processes): FocusingSnapshot = {
        let mut reg = kernel_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let k = reg.entry(dir).or_default();
        hydrate_kernel_state_locked(storage, k);
        let procs = k
            .focusing_processes
            .iter()
            .map(|(key, proc)| (key.clone(), proc.summary()))
            .collect();
        (
            k.labile_anchors.keys().cloned().collect(),
            k.conflict_holds.clone(),
            procs,
        )
    };

    let edge_index: Option<HashMap<String, Vec<ConnectionRecord>>> =
        storage.get_all_connections().ok().map(|all_edges| {
            let mut map: HashMap<String, Vec<ConnectionRecord>> = HashMap::new();
            for edge in all_edges {
                if edge.source_id != edge.target_id {
                    map.entry(edge.target_id.clone())
                        .or_default()
                        .push(edge.clone());
                }
                map.entry(edge.source_id.clone()).or_default().push(edge);
            }
            map
        });

    // Group unclosed repeated failures by exact `fail-*` tag signature and identify
    // reopened regressions (`new_failure -reopened-> old_fix`) plus live tension poles.
    // Track the latest closed timestamp per `fail-*` signature so older pre-fix repeats
    // (orphaned before multi-node close linking) are treated as resolved once a newer
    // failure with the same signature was closed, while any failure *after* that fix stays open.
    let mut fail_sig_counts: BTreeMap<String, u32> = BTreeMap::new();
    let mut latest_closed_fail_sig: BTreeMap<String, chrono::DateTime<Utc>> = BTreeMap::new();
    let mut closed_ids: HashSet<String> = HashSet::new();
    let mut non_tangle_ids: HashSet<String> = HashSet::new();
    let mut reopened_fix_ids: HashSet<String> = HashSet::new();
    let mut live_ids: HashSet<String> = HashSet::new();
    let mut live_nodes = Vec::new();
    for node in nodes {
        if retired.contains(&node.id) {
            continue;
        }
        live_ids.insert(node.id.clone());
        let edges = match &edge_index {
            Some(index) => index.get(&node.id).cloned().unwrap_or_default(),
            None => storage
                .get_connections_for_memory(&node.id)
                .unwrap_or_default(),
        };
        let is_closed = edges.iter().any(|e| {
            (e.source_id == node.id && e.link_type == "closed_by")
                || (e.target_id == node.id
                    && (e.link_type == "closes" || e.link_type == "supersedes"))
        });
        let is_reopened_failure = edges
            .iter()
            .any(|e| e.source_id == node.id && e.link_type == "reopened");
        let is_failure = is_reopened_failure
            || node.tags.iter().any(|t| {
                t == "reflex-failure"
                    || t == "operator-stop"
                    || t == "failure"
                    || t == "regression"
                    || t.starts_with("fail-")
            });
        let is_commit =
            node.node_type == "git_commit" || node.tags.iter().any(|t| t == "git-commit");
        if is_failure || is_commit {
            non_tangle_ids.insert(node.id.clone());
        }
        if is_closed {
            closed_ids.insert(node.id.clone());
            for tag in &node.tags {
                if tag.starts_with("fail-") {
                    latest_closed_fail_sig
                        .entry(tag.clone())
                        .and_modify(|ts| {
                            if node.created_at > *ts {
                                *ts = node.created_at;
                            }
                        })
                        .or_insert(node.created_at);
                }
            }
        }
        live_nodes.push((node, edges, is_closed, is_failure, is_reopened_failure));
    }

    // Pre-pass: record every fix targeted by a `reopened` edge before supersession checks.
    for (node, edges, _, _, _) in &live_nodes {
        for e in edges {
            if e.source_id == node.id && e.link_type == "reopened" && e.target_id != node.id {
                reopened_fix_ids.insert(e.target_id.clone());
            }
        }
    }

    // Mark older pre-fix repeats of an already-closed `fail-*` signature as effectively closed,
    // and count only still-open occurrences per `fail-*` signature.
    for (node, _, is_closed, _, is_reopened_failure) in &mut live_nodes {
        if !*is_closed {
            let superseded_by_newer_close = !*is_reopened_failure
                && node.tags.iter().any(|t| {
                    t.starts_with("fail-")
                        && latest_closed_fail_sig
                            .get(t)
                            .is_some_and(|closed_at| node.created_at < *closed_at)
                });
            if superseded_by_newer_close {
                *is_closed = true;
                closed_ids.insert(node.id.clone());
                continue;
            }
            for tag in &node.tags {
                if tag.starts_with("fail-") {
                    *fail_sig_counts.entry(tag.clone()).or_insert(0) += 1;
                }
            }
        }
    }

    let has_overdue_stop_debt = live_nodes.iter().any(|(n, _, closed, _, _)| {
        !*closed
            && n.tags
                .iter()
                .any(|t| t == "OVERDUE" || t == "operator-stop" || t == "enforcement-gap")
    });

    let mut space_candidates: Vec<SpaceCandidate> = Vec::new();
    let mut seen_stopped_fail_sigs: BTreeMap<String, usize> = BTreeMap::new();
    let mut stage_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut premature_closure_count: usize = 0;
    let mut structure_bound_loop_count: usize = 0;
    let mut enforcement_gap_count: usize = 0;
    let mut focusing_alpha_count: usize = 0;
    let mut audited_records: usize = 0;
    let mut deepening_queue: Vec<Value> = Vec::new();

    let is_partner_live = |other: &str| -> bool {
        !retired.contains(other)
            && !closed_ids.contains(other)
            && (live_ids.contains(other) || storage.get_node(other).ok().flatten().is_some())
    };

    // Sort active unresolved concerns ahead of unverified closures and settled rules so
    // 20+ newer pinned rules never starve stopped loops, tangles, reopened fixes, or
    // premature closures out of expSummary.
    live_nodes.sort_by(|a, b| {
        let priority = |(n, edges, closed, is_fail, _): &(
            vestige_core::KnowledgeNode,
            Vec<ConnectionRecord>,
            bool,
            bool,
            bool,
        )|
         -> u8 {
            let is_reopened_target = reopened_fix_ids.contains(&n.id);
            let has_live_tension_edge = edges.iter().any(|e| {
                if e.source_id == e.target_id {
                    return false;
                }
                if e.link_type == "contradicts" {
                    let partner = if e.source_id == n.id {
                        &e.target_id
                    } else {
                        &e.source_id
                    };
                    is_partner_live(partner)
                } else if e.link_type == "corrects"
                    && e.source_id == n.id
                    && !non_tangle_ids.contains(&n.id)
                    && !non_tangle_ids.contains(&e.target_id)
                {
                    is_partner_live(&e.target_id)
                } else {
                    false
                }
            });
            let is_active_stoppage = (*is_fail && !*closed)
                || labile_ids.contains(&n.id)
                || is_reopened_target
                || conflict_hold_partners
                    .get(&n.id)
                    .is_some_and(|partners| partners.iter().any(|other| is_partner_live(other)))
                || (!*closed
                    && (has_live_tension_edge
                        || n.node_type == "hypothesis"
                        || n.tags.iter().any(|t| {
                            t == "hold-conflict"
                                || t == "ghostlink-hypothesis"
                                || t.strip_prefix("conflict:")
                                    .is_some_and(|other| other.is_empty() || is_partner_live(other))
                        })));
            if is_active_stoppage {
                return 0;
            }
            let is_closure_claim = n.node_type == "decision" || n.node_type == "rule";
            let has_verified_receipt = *closed
                || n.tags.iter().any(|t| {
                    t == "reflex-witness"
                        || t.starts_with("tree-")
                        || t.starts_with("execution-receipt:")
                        || t.starts_with("commit:")
                        || t.starts_with("fix-")
                        || t == "commit-receipt"
                        || t == "verified"
                })
                || edges.iter().any(|e| {
                    (e.target_id == n.id
                        && (e.link_type == "closed_by" || e.link_type == "evidence_of"))
                        || (e.source_id == n.id && e.link_type == "closes")
                });
            if is_closure_claim && !has_verified_receipt {
                1
            } else if !*closed {
                2
            } else {
                3
            }
        };
        priority(a)
            .cmp(&priority(b))
            .then_with(|| b.0.created_at.cmp(&a.0.created_at))
            .then_with(|| b.0.id.cmp(&a.0.id))
    });

    for (node, edges, is_closed, is_failure, is_reopened_failure) in &live_nodes {
        let anchors: Vec<String> = node
            .tags
            .iter()
            .filter(|t| t.starts_with("file:") || t.starts_with("symbol:"))
            .cloned()
            .collect();

        let tag_repeat = node
            .tags
            .iter()
            .filter(|t| t.starts_with("fail-"))
            .filter_map(|t| fail_sig_counts.get(t).copied())
            .max()
            .unwrap_or(1);
        let repeat_count = if *is_reopened_failure {
            tag_repeat.max(2)
        } else {
            tag_repeat
        };

        let contradiction_partner = conflict_hold_partners
            .get(&node.id)
            .and_then(|partners| {
                partners
                    .iter()
                    .find(|other| is_partner_live(other))
                    .cloned()
            })
            .or_else(|| {
                edges.iter().find_map(|e| {
                    if e.link_type == "contradicts" && e.source_id != e.target_id {
                        let partner = if e.source_id == node.id {
                            &e.target_id
                        } else {
                            &e.source_id
                        };
                        if is_partner_live(partner) {
                            Some(partner.clone())
                        } else {
                            None
                        }
                    } else if e.link_type == "corrects"
                        && e.source_id == node.id
                        && e.target_id != node.id
                        && !non_tangle_ids.contains(&node.id)
                        && !non_tangle_ids.contains(&e.target_id)
                        && is_partner_live(&e.target_id)
                    {
                        // Strata's owner-approved 9-type edge vocabulary persists HoldConflict
                        // tension pairs as `challenger -corrects-> incumbent`, surviving restarts.
                        Some(e.target_id.clone())
                    } else {
                        None
                    }
                })
            });
        let is_tangle = contradiction_partner.is_some()
            || node.tags.iter().any(|t| {
                t == "hold-conflict"
                    || t.strip_prefix("conflict:")
                        .is_some_and(|other| other.is_empty() || is_partner_live(other))
            });
        let is_open_hypothesis = (node.node_type == "hypothesis"
            || node.tags.iter().any(|t| t == "ghostlink-hypothesis"))
            && !*is_closed;
        let is_labile = labile_ids.contains(&node.id);
        let reopened_regression = reopened_fix_ids.contains(&node.id);
        let closed_by_reopened_fix = *is_closed
            && edges.iter().any(|e| {
                (e.source_id == node.id
                    && e.link_type == "closed_by"
                    && reopened_fix_ids.contains(&e.target_id))
                    || (e.target_id == node.id
                        && e.link_type == "closes"
                        && reopened_fix_ids.contains(&e.source_id))
            });

        let anchors_len = anchors.len();
        if *is_failure && !*is_closed {
            // Collapse repeated occurrences sharing a `fail-*` signature into ONE
            // StoppedProcess concern (newest node wins handle; anchors merge; repeat_count
            // carries the full signature occurrence count).
            let primary_fail_sig = node.tags.iter().find(|t| t.starts_with("fail-")).cloned();
            if let Some(sig) = primary_fail_sig {
                if let Some(&existing_idx) = seen_stopped_fail_sigs.get(&sig) {
                    if let Some(existing) = space_candidates.get_mut(existing_idx) {
                        existing.repeat_count = existing.repeat_count.max(repeat_count);
                        existing.anchors.extend(anchors);
                    }
                } else {
                    let idx = space_candidates.len();
                    seen_stopped_fail_sigs.insert(sig, idx);
                    space_candidates.push(SpaceCandidate {
                        handle: node.id.clone(),
                        kind: ConcernKind::StoppedProcess,
                        label: node.content.clone(),
                        repeat_count,
                        anchors,
                        counterpart_handle: None,
                    });
                }
            } else {
                space_candidates.push(SpaceCandidate {
                    handle: node.id.clone(),
                    kind: ConcernKind::StoppedProcess,
                    label: node.content.clone(),
                    repeat_count,
                    anchors,
                    counterpart_handle: None,
                });
            }
        } else if is_tangle && !*is_closed {
            space_candidates.push(SpaceCandidate {
                handle: node.id.clone(),
                kind: ConcernKind::TangleConflict,
                label: node.content.clone(),
                repeat_count: 1,
                anchors,
                counterpart_handle: contradiction_partner,
            });
        } else if is_labile || is_open_hypothesis || reopened_regression {
            space_candidates.push(SpaceCandidate {
                handle: node.id.clone(),
                kind: ConcernKind::OpenFeltCrux,
                label: node.content.clone(),
                repeat_count: 1,
                anchors,
                counterpart_handle: None,
            });
        }

        let is_generalized_pattern = node.node_type == "pattern"
            && node.tags.iter().any(|t| {
                t == "law-proposal" || t == "dream-compiled" || t == "focusing-explication"
            });
        let is_auditable_process = *is_failure
            || is_tangle
            || is_open_hypothesis
            || is_labile
            || reopened_regression
            || is_generalized_pattern
            || node.node_type == "decision"
            || node.node_type == "rule";
        if is_auditable_process && audited_records < 20 {
            audited_records += 1;
            // On Strata, `remember(links=[{kind:"closes", to:target}])` persists
            // `target -closed_by-> new`, while legacy/mock stores may emit `new -closes-> target`.
            // Neither `supersedes` nor outgoing `evidence_of` mints an execution receipt.
            let closes_a_stoppage = edges.iter().any(|e| {
                (e.target_id == node.id && e.link_type == "closed_by")
                    || (e.source_id == node.id && e.link_type == "closes")
            });
            let incoming_witness_evidence = edges
                .iter()
                .any(|e| e.target_id == node.id && e.link_type == "evidence_of");
            // An unclosed failure (or a failure whose closing fix was reopened) cannot hold a
            // valid execution receipt; only an unbroken close or supersession resolves it.
            let has_receipt = if (*is_failure && !*is_closed) || closed_by_reopened_fix {
                false
            } else {
                node.tags.iter().any(|t| {
                    t == "reflex-witness"
                        || t.starts_with("tree-")
                        || t.starts_with("execution-receipt:")
                        || t.starts_with("commit:")
                        || t.starts_with("fix-")
                        || t == "commit-receipt"
                        || t == "verified"
                }) || closes_a_stoppage
                    || *is_closed
                    || incoming_witness_evidence
                    || (is_generalized_pattern
                        && edges
                            .iter()
                            .filter(|e| e.source_id == node.id && e.link_type == "derived_from")
                            .count()
                            >= 3)
            };
            let supporting_facets = edges
                .iter()
                .filter(|e| {
                    (e.source_id == node.id
                        && (e.link_type == "derived_from"
                            || e.link_type == "closes"
                            || e.link_type == "supersedes"
                            || e.link_type == "closed_by"))
                        || (e.target_id == node.id
                            && (e.link_type == "evidence_of"
                                || e.link_type == "closes"
                                || e.link_type == "closed_by"))
                })
                .count();
            let has_causal_crux_link = edges.iter().any(|e| {
                (e.source_id == node.id
                    && (e.link_type == "closes"
                        || e.link_type == "derived_from"
                        || e.link_type == "supersedes"
                        || e.link_type == "closed_by"))
                    || (e.target_id == node.id
                        && (e.link_type == "closes" || e.link_type == "closed_by"))
            });
            let anchored_handles = anchors_len.saturating_add(supporting_facets);
            let closure_claimed =
                node.node_type == "decision" || node.node_type == "rule" || is_generalized_pattern;
            let audit_verdict_ignored = has_overdue_stop_debt && closure_claimed && !has_receipt;

            let assessment = assess_exp_stage(&StructuralProcessEvidence {
                handle: Some(node.id.clone()),
                anchored_handles_count: anchored_handles,
                failure_handles_count: usize::from(*is_failure),
                crux_defined: is_open_hypothesis
                    || is_tangle
                    || is_labile
                    || reopened_regression
                    || has_causal_crux_link,
                rejected_formulations_count: usize::from(
                    node.tags.iter().any(|t| t == "rejected-handle"),
                ),
                facets_checked: supporting_facets,
                talk_back_resolved: (!is_tangle || *is_closed)
                    && !is_labile
                    && !reopened_regression
                    && !closed_by_reopened_fix
                    && (*is_closed || has_receipt),
                stopped_repeat_count: if closed_by_reopened_fix {
                    repeat_count.max(2)
                } else if *is_closed {
                    0
                } else {
                    repeat_count
                },
                felt_shift_verified: (*is_closed || closure_claimed)
                    && has_receipt
                    && !reopened_regression
                    && !closed_by_reopened_fix,
                execution_receipt_present: has_receipt,
                cross_domain_generalized: node
                    .tags
                    .iter()
                    .any(|t| t == "law-proposal" || t == "dream-compiled"),
                audit_verdict_ignored,
                closure_claimed,
            });

            *stage_counts
                .entry(assessment.stage.as_str().to_string())
                .or_insert(0) += 1;
            if assessment.premature_closure_risk {
                premature_closure_count += 1;
            }
            if assessment.structure_bound_loop {
                structure_bound_loop_count += 1;
            }
            if assessment.enforcement_gap_risk {
                enforcement_gap_count += 1;
            }
            if assessment.focusing_alpha_present {
                focusing_alpha_count += 1;
            }
            if (assessment.premature_closure_risk
                || assessment.structure_bound_loop
                || assessment.enforcement_gap_risk)
                && deepening_queue.len() < 5
            {
                deepening_queue.push(json!({
                    "handle": node.id,
                    "nodeType": node.node_type,
                    "expStage": assessment.stage.as_str(),
                    "expLevel": assessment.stage_level,
                    "prematureClosureRisk": assessment.premature_closure_risk,
                    "structureBoundLoop": assessment.structure_bound_loop,
                    "enforcementGapRisk": assessment.enforcement_gap_risk,
                    "nextDeepeningMove": assessment.next_deepening_move,
                }));
            }
        }
    }

    if let Ok(intentions) = storage.get_active_intentions() {
        for intention in intentions {
            let scope_matches = scope
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_none_or(|s| intention.effective_scope() == s);
            if scope_matches {
                space_candidates.push(SpaceCandidate {
                    handle: intention.id,
                    kind: ConcernKind::DormantIntention,
                    label: intention.content,
                    repeat_count: 1,
                    anchors: intention.related_memories,
                    counterpart_handle: None,
                });
            }
        }
    }

    let clearing_space = clear_a_space(&space_candidates, titration_cap);

    Ok(json!({
        "view": "focusing",
        "protocol": FOCUSING_PROTOCOL_VERSION,
        "scope": scope,
        "clearingSpace": clearing_space,
        "focusingProcesses": active_focusing_processes,
        "expSummary": {
            "auditedRecords": audited_records,
            "stageCounts": stage_counts,
            "prematureClosureCount": premature_closure_count,
            "structureBoundLoopCount": structure_bound_loop_count,
            "enforcementGapCount": enforcement_gap_count,
            "focusingAlphaCount": focusing_alpha_count,
            "deepeningQueue": deepening_queue,
        },
        "claimBoundary": FOCUSING_CLAIM_BOUNDARY,
    }))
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

    let mode = params
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if mode.is_empty() {
        return Err(
            "focus requires params.mode in [open, propose_handle, reject_handle, attach_facet, cross_facets, untangle, carry_forward, status]"
                .to_string(),
        );
    }

    if mode == "untangle" {
        let pole_a = params
            .get("pole_a_handle")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let pole_b = params
            .get("pole_b_handle")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if pole_a.is_empty() || pole_b.is_empty() {
            return Err("focus mode='untangle' requires pole_a_handle and pole_b_handle".into());
        }
        let node_a = storage.get_node(pole_a).ok().flatten();
        let node_b = storage.get_node(pole_b).ok().flatten();
        let concern_a = params
            .get("protective_concern_a")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .or_else(|| {
                node_a
                    .as_ref()
                    .map(|n| n.content.chars().take(120).collect())
            })
            .unwrap_or_else(|| "protective invariant A".to_string());
        let scope_a = params
            .get("scope_a")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map_or_else(|| "scope A".to_string(), str::to_string);
        let concern_b = params
            .get("protective_concern_b")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .or_else(|| {
                node_b
                    .as_ref()
                    .map(|n| n.content.chars().take(120).collect())
            })
            .unwrap_or_else(|| "protective invariant B".to_string());
        let scope_b = params
            .get("scope_b")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map_or_else(|| "scope B".to_string(), str::to_string);
        let stance = untangle_conflict(&CornellTangle {
            pole_a_handle: pole_a.to_string(),
            protective_concern_a: concern_a,
            scope_a,
            pole_b_handle: pole_b.to_string(),
            protective_concern_b: concern_b,
            scope_b,
        });
        return Ok(json!({
            "action": "focus",
            "mode": "untangle",
            "stance": stance,
        }));
    }

    let referent_handle = params
        .get("referent_handle")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let process_key = params
        .get("process_key")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map_or_else(|| referent_handle.clone(), str::to_string);

    if mode == "status" {
        let dir = storage.data_dir().to_path_buf();
        let mut reg = kernel_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let k = reg.entry(dir.clone()).or_default();
        load_persisted_runtime_locked(&dir, k);
        if process_key.is_empty() {
            let all: BTreeMap<String, _> = k
                .focusing_processes
                .iter()
                .map(|(id, p)| (id.clone(), p.summary()))
                .collect();
            return Ok(json!({ "action": "focus", "mode": "status", "processes": all }));
        }
        let proc = k
            .focusing_processes
            .get(&process_key)
            .ok_or_else(|| format!("No active FocusingProcess for key '{process_key}'"))?;
        return Ok(
            json!({ "action": "focus", "mode": "status", "process_key": process_key, "process": proc.summary() }),
        );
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
        let inv = build_focusing_inventory(storage, Some(scope), 8)?;
        let report: ClearingSpaceReport =
            serde_json::from_value(inv.get("clearingSpace").cloned().unwrap_or(Value::Null))
                .map_err(|e| format!("ClearingSpaceReport decode error: {e}"))?;
        let anchor_instance = params
            .get("anchor_instance")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let crux_tension = params
            .get("crux_tension")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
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
        let dir = storage.data_dir().to_path_buf();
        let mut reg = kernel_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let k = reg.entry(dir.clone()).or_default();
        load_persisted_runtime_locked(&dir, k);
        k.focusing_processes.insert(process_key.clone(), proc);
        persist_runtime_locked(&dir, k);
        return Ok(json!({
            "action": "focus",
            "mode": "open",
            "process_key": process_key,
            "process": summary,
        }));
    }

    let dir = storage.data_dir().to_path_buf();
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let k = reg.entry(dir.clone()).or_default();
    hydrate_kernel_state_locked(storage, k);

    match mode {
        "propose_handle" => {
            let proc = k
                .focusing_processes
                .get_mut(&process_key)
                .ok_or_else(|| format!("No active FocusingProcess for key '{process_key}'"))?;
            let candidate_id = params
                .get("candidate_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let phrasing = params
                .get("phrasing")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let res = proc.propose_handle(HandleCandidate {
                candidate_id,
                phrasing,
                rejection_reason: None,
            });
            let summary = proc.summary();
            persist_runtime_locked(&dir, k);
            match res {
                Ok(()) => Ok(json!({
                    "action": "focus",
                    "mode": "propose_handle",
                    "process_key": process_key,
                    "process": summary,
                })),
                Err(err) => Err(format!("Focusing handle proposal rejected: {err:?}")),
            }
        }
        "reject_handle" => {
            let reason = params
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            if reason.is_empty() {
                return Err("focus mode='reject_handle' requires non-empty 'reason'".into());
            }
            let (ref_handle, rejected_phrasing, summary) = {
                let proc = k
                    .focusing_processes
                    .get_mut(&process_key)
                    .ok_or_else(|| format!("No active FocusingProcess for key '{process_key}'"))?;
                let prev_phrasing = proc
                    .active_handle
                    .as_ref()
                    .map(|h| h.phrasing.clone())
                    .ok_or_else(|| {
                        format!("FocusingProcess '{process_key}' has no active handle to reject")
                    })?;
                proc.reject_active_handle(reason.clone());
                let ref_h = proc.referent.referent_handle.clone();
                let sum = proc.summary();
                persist_runtime_locked(&dir, k);
                (ref_h, prev_phrasing, sum)
            };
            drop(reg);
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
        "attach_facet" => {
            let proc = k
                .focusing_processes
                .get_mut(&process_key)
                .ok_or_else(|| format!("No active FocusingProcess for key '{process_key}'"))?;
            let facet_id = params
                .get("facet_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let observation = params
                .get("observation")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            if facet_id.is_empty() || observation.is_empty() {
                return Err(
                    "focus mode='attach_facet' requires non-empty 'facet_id' and 'observation'"
                        .into(),
                );
            }
            let witness_handles: Vec<String> = params
                .get("witness_handles")
                .and_then(Value::as_array)
                .map_or_default(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                });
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
                witness_handles,
                supports,
                reconciled,
            });
            let verdict = proc.check_resonance();
            let summary = proc.summary();
            persist_runtime_locked(&dir, k);
            Ok(json!({
                "action": "focus",
                "mode": "attach_facet",
                "process_key": process_key,
                "resonance": verdict,
                "process": summary,
            }))
        }
        "cross_facets" => {
            let proc = k
                .focusing_processes
                .get(&process_key)
                .ok_or_else(|| format!("No active FocusingProcess for key '{process_key}'"))?;
            let primary_id = params
                .get("primary_facet_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let lens_id = params
                .get("lens_facet_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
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
            Ok(json!({
                "action": "focus",
                "mode": "cross_facets",
                "process_key": process_key,
                "crossing": crossing,
            }))
        }
        "carry_forward" => {
            let receipt = params
                .get("execution_receipt")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let statement = params
                .get("statement")
                .or_else(|| params.get("carried_forward_statement"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let affected: Vec<String> = params
                .get("retroactive_affected_handles")
                .and_then(Value::as_array)
                .map_or_default(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                });
            // Pre-flight scope check BEFORE popping the focusing process or clearing conflict holds:
            // if the referent exists in Strata under another scope, refuse cleanly instead of
            // silently dropping the closing link and losing the active process.
            let referent_for_scope = k
                .focusing_processes
                .get(&process_key)
                .map(|p| p.referent.referent_handle.clone())
                .ok_or_else(|| format!("No active FocusingProcess for key '{process_key}'"))?;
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
            let receipt_verified =
                !receipt.is_empty()
                    && receipt != referent_for_scope
                    && (storage
                        .receipt_attestation_status(&receipt)
                        .ok()
                        .flatten()
                        .is_some()
                        || (storage.node_is_in_scope(&receipt, scope).unwrap_or(false)
                            && storage
                                .get_node(&receipt)
                                .ok()
                                .flatten()
                                .is_some_and(|rnode| {
                                    !rnode.tags.iter().any(|t| {
                                        t.starts_with("fail-") || t == "unverified-receipt"
                                    }) && rnode.tags.iter().any(|t| {
                                        t == "witness"
                                            || t == "vestige-witness"
                                            || t == "reflex-witness"
                                            || t == "commit-receipt"
                                            || t == "commit-receipt-auto"
                                            || t.starts_with("tree-")
                                    })
                                })));
            let (outcome, summary, has_rejected) = {
                let proc = k
                    .focusing_processes
                    .get_mut(&process_key)
                    .ok_or_else(|| format!("No active FocusingProcess for key '{process_key}'"))?;
                let out = match proc.carry_forward(receipt, statement, affected) {
                    Ok(o) => o,
                    Err(err) => {
                        persist_runtime_locked(&dir, k);
                        return Err(format!("Focusing carry_forward blocked: {err:?}"));
                    }
                };
                let sum = proc.summary();
                let had_rej = !proc.rejected_handles.is_empty();
                let ref_id = out.referent_handle.clone();
                k.conflict_holds.retain(|held_id, partners| {
                    partners.remove(&ref_id);
                    held_id != &ref_id && !partners.is_empty()
                });
                k.focusing_processes.remove(&process_key);
                persist_runtime_locked(&dir, k);
                (out, sum, had_rej)
            };
            drop(reg);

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

            let mut closed_targets = Vec::new();
            if storage
                .node_is_in_scope(&outcome.referent_handle, scope)
                .unwrap_or(false)
            {
                let close_kind = crate::strata_memory::DeclaredLink::Closes;
                let mut targets = vec![outcome.referent_handle.clone()];
                // If closing a `fail-*` referent, also close same-scope sibling occurrences
                // sharing that exact `fail-*` signature so one carry_forward clears the crux.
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
                            {
                                let already_closed = storage
                                    .get_connections_for_memory(&sib.id)
                                    .is_ok_and(|edges| {
                                        edges.iter().any(|e| {
                                            (e.source_id == sib.id && e.link_type == "closed_by")
                                                || (e.target_id == sib.id
                                                    && (e.link_type == "closes"
                                                        || e.link_type == "supersedes"))
                                        })
                                    });
                                if already_closed {
                                    continue;
                                }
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
                let mut save_vec = Vec::with_capacity(targets.len());
                for t in &targets {
                    check_vec.push((close_kind, t.clone()));
                    save_vec.push((close_kind, t.clone()));
                }
                if crate::strata_memory::check_links(storage, scope, &check_vec).is_ok()
                    && crate::strata_memory::save_links(storage, &created.id, &save_vec).is_ok()
                {
                    closed_targets = targets;
                }
            }

            let transition_reason = StateTransitionReason::FeltShift {
                resolved_handle: outcome.referent_handle.clone(),
                carried_forward_id: created.id.clone(),
            };
            let transition_desc = transition_reason.description();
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
    let dir = storage.data_dir().to_path_buf();
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let k = reg.entry(dir.clone()).or_default();
    load_persisted_runtime_locked(&dir, k);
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
}

pub use autopilot::spawn as spawn_autopilot;

/// Consolidated event-subscriber & prospective-memory poller (merged from `autopilot.rs`).
pub mod autopilot {
    use std::collections::HashSet;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use chrono::{DateTime, Utc};
    use tokio::sync::{Mutex, broadcast};
    use tracing::{debug, info, warn};
    use vestige_core::neuroscience::prospective_memory::Context as ProspectiveContext;
    use vestige_core::{
        AccessContext, AccessPattern, AccessTrigger, AttentionSession, LinkType, MemorySnapshot,
        MemoryTraceEvent, Storage,
    };

    use crate::cognitive::CognitiveEngine;
    use crate::dashboard::events::VestigeEvent;

    const AUTO_PROMOTE_THRESHOLD: f64 = 0.85;
    const DUPLICATES_THRESHOLD: usize = 700;
    const DUPLICATES_SWEEP_COOLDOWN_SECS: u64 = 6 * 3600;
    const PROSPECTIVE_POLL_SECS: u64 = 60;
    const SUPERVISOR_RESTART_BACKOFF_SECS: u64 = 5;

    struct ConsolidationSweepState {
        last_fired: Option<Instant>,
        in_flight: Option<tokio::task::JoinHandle<()>>,
    }

    impl ConsolidationSweepState {
        fn new() -> Self {
            Self {
                last_fired: None,
                in_flight: None,
            }
        }

        fn is_running(&mut self) -> bool {
            match &self.in_flight {
                Some(h) if !h.is_finished() => true,
                Some(_) => {
                    self.in_flight = None;
                    false
                }
                None => false,
            }
        }
    }

    /// Launch the supervised cognitive event-subscriber + prospective-memory poller.
    pub fn spawn(
        cognitive: Arc<Mutex<CognitiveEngine>>,
        storage: Arc<Storage>,
        event_tx: broadcast::Sender<VestigeEvent>,
    ) {
        if let Ok("0" | "false" | "no" | "off") =
            std::env::var("VESTIGE_AUTOPILOT_ENABLED").as_deref()
        {
            info!(
                "Autopilot disabled via VESTIGE_AUTOPILOT_ENABLED — cognitive modules remain passive"
            );
            return;
        }

        {
            let storage = storage.clone();
            let event_tx = event_tx.clone();
            tokio::spawn(async move {
                loop {
                    let rx = event_tx.subscribe();
                    let cog = cognitive.clone();
                    let sto = storage.clone();
                    let etx = event_tx.clone();
                    let handle = tokio::spawn(async move {
                        run_event_subscriber(rx, cog, sto, etx).await;
                    });
                    match handle.await {
                        Ok(()) => {
                            info!("Autopilot event subscriber exited cleanly");
                            break;
                        }
                        Err(e) if e.is_panic() => {
                            warn!(
                                error = ?e,
                                backoff_secs = SUPERVISOR_RESTART_BACKOFF_SECS,
                                "Autopilot event subscriber panicked — supervisor restarting"
                            );
                            tokio::time::sleep(Duration::from_secs(
                                SUPERVISOR_RESTART_BACKOFF_SECS,
                            ))
                            .await;
                        }
                        Err(e) => {
                            warn!(error = ?e, "Autopilot event subscriber join error — exiting");
                            break;
                        }
                    }
                }
            });
        }

        {
            let storage = storage;
            let event_tx = event_tx;
            tokio::spawn(async move {
                loop {
                    let sto = storage.clone();
                    let etx = event_tx.clone();
                    let handle = tokio::spawn(async move {
                        run_prospective_poller(sto, etx).await;
                    });
                    match handle.await {
                        Ok(()) => {
                            info!("Autopilot prospective poller exited cleanly");
                            break;
                        }
                        Err(e) if e.is_panic() => {
                            warn!(
                                error = ?e,
                                backoff_secs = SUPERVISOR_RESTART_BACKOFF_SECS,
                                "Autopilot prospective poller panicked — supervisor restarting"
                            );
                            tokio::time::sleep(Duration::from_secs(
                                SUPERVISOR_RESTART_BACKOFF_SECS,
                            ))
                            .await;
                        }
                        Err(e) => {
                            warn!(error = ?e, "Autopilot prospective poller join error — exiting");
                            break;
                        }
                    }
                }
            });
        }

        info!(
            "Cognitive kernel autopilot spawned (event-subscriber + prospective poller, supervised)"
        );
    }

    async fn run_event_subscriber(
        mut rx: broadcast::Receiver<VestigeEvent>,
        cognitive: Arc<Mutex<CognitiveEngine>>,
        storage: Arc<Storage>,
        event_tx: broadcast::Sender<VestigeEvent>,
    ) {
        let mut sweep_state = ConsolidationSweepState::new();
        loop {
            match rx.recv().await {
                Ok(event) => {
                    handle_event(event, &cognitive, &storage, &event_tx, &mut sweep_state).await;
                }
                Err(broadcast::error::RecvError::Lagged(n)) => {
                    warn!(
                        "Autopilot lagged {n} events — increase channel capacity if this persists"
                    );
                }
                Err(broadcast::error::RecvError::Closed) => {
                    info!("Autopilot event bus closed — subscriber exiting");
                    break;
                }
            }
        }
    }

    async fn handle_event(
        event: VestigeEvent,
        cognitive: &Arc<Mutex<CognitiveEngine>>,
        storage: &Arc<Storage>,
        event_tx: &broadcast::Sender<VestigeEvent>,
        sweep_state: &mut ConsolidationSweepState,
    ) {
        match event {
            VestigeEvent::MemoryCreated { id, node_type, .. } => {
                let edges = storage.get_connections_for_memory(&id).unwrap_or_default();
                let mut cog = cognitive.lock().await;
                cog.activity_tracker.record_activity();
                if !cog.synaptic_tagging.has_active_tag(&id) {
                    let _ = cog
                        .synaptic_tagging
                        .tag_memory_with_context(&id, &node_type);
                }
                for edge in &edges {
                    cog.activation_network.add_edge(
                        edge.source_id.clone(),
                        edge.target_id.clone(),
                        link_type_of(&edge.link_type),
                        edge.strength,
                    );
                }
                debug!(memory_id = %id, node_type = %node_type, n_edges = edges.len(), "Autopilot: MemoryCreated recorded");
            }
            VestigeEvent::SearchPerformed {
                query, result_ids, ..
            } => {
                let n_results = result_ids.len();
                let top: Vec<String> = result_ids.into_iter().take(24).collect();
                let retrieved: Vec<(String, MemorySnapshot)> = top
                    .iter()
                    .filter_map(|id| {
                        retrieval_snapshot(storage.as_ref(), id)
                            .map(|snapshot| (id.clone(), snapshot))
                    })
                    .collect();
                let co_retrieved: Vec<String> =
                    retrieved.iter().map(|(id, _)| id.clone()).collect();
                let mut cog = cognitive.lock().await;
                cog.activity_tracker.record_activity();
                for (id, snapshot) in retrieved {
                    let context = AccessContext {
                        trigger: AccessTrigger::Search,
                        query: Some(query.clone()),
                        co_retrieved: co_retrieved
                            .iter()
                            .filter(|other| *other != &id)
                            .cloned()
                            .collect(),
                        session_id: Some("autopilot".to_string()),
                    };
                    cog.reconsolidation
                        .mark_labile_with_context(&id, snapshot, context);
                }
                let mut pattern = AccessPattern::new();
                pattern.add_query(query.clone());
                for id in &top {
                    pattern.add_access(id.clone(), 0.0);
                }
                let mut session = AttentionSession::new("autopilot-search");
                session.query_count = 1;
                session.unique_memories_accessed = u32::try_from(top.len()).unwrap_or(u32::MAX);
                session.duration_minutes = 1.0;
                if !query.is_empty() {
                    session.query_topics.push(query.clone());
                }
                let attention = cog.attention_signal.compute(&pattern);
                cog.attention_signal.record_session_activity(session);
                debug!(query = %query, n_results, marked = co_retrieved.len(), attention, "Autopilot: SearchPerformed recorded");
            }
            VestigeEvent::MemoryPromoted { id, timestamp, .. } => {
                let mut cog = cognitive.lock().await;
                let spread = cog.activation_network.activate(&id, 0.3);
                let activated_ids: Vec<String> =
                    spread.into_iter().map(|hit| hit.memory_id).collect();
                let n_activated = activated_ids.len();
                drop(cog);
                if n_activated > 0 {
                    let _ = event_tx.send(VestigeEvent::ActivationSpread {
                        source_id: id.clone(),
                        activated_ids,
                        timestamp,
                    });
                }
                debug!(memory_id = %id, n_activated, "Autopilot: MemoryPromoted triggered activation spread");
            }
            VestigeEvent::MemorySuppressed {
                id,
                estimated_cascade,
                timestamp,
                ..
            } => {
                let _ = event_tx.send(VestigeEvent::Rac1CascadeSwept {
                    seeds: 1,
                    neighbors_affected: estimated_cascade,
                    timestamp,
                });
                debug!(memory_id = %id, cascade_size = estimated_cascade, "Autopilot: MemorySuppressed emitted Rac1CascadeSwept");
            }
            VestigeEvent::ImportanceScored {
                memory_id,
                composite_score,
                ..
            } => {
                if let Some(mid) = memory_id
                    && composite_score > AUTO_PROMOTE_THRESHOLD
                {
                    match storage.promote_memory(&mid) {
                        Ok(node) => {
                            info!(memory_id = %mid, composite_score, new_retention = node.retention_strength, "Autopilot: auto-promoted high-composite memory");
                            let _ = event_tx.send(VestigeEvent::MemoryPromoted {
                                id: node.id,
                                new_retention: node.retention_strength,
                                timestamp: chrono::Utc::now(),
                            });
                        }
                        Err(e) => {
                            warn!(memory_id = %mid, error = %e, "Autopilot: auto-promote failed");
                        }
                    }
                }
            }
            VestigeEvent::Heartbeat { memory_count, .. } => {
                if memory_count <= DUPLICATES_THRESHOLD || sweep_state.is_running() {
                    return;
                }
                let now = Instant::now();
                let cooldown_elapsed = sweep_state.last_fired.is_none_or(|t| {
                    now.duration_since(t).as_secs() >= DUPLICATES_SWEEP_COOLDOWN_SECS
                });
                if !cooldown_elapsed {
                    return;
                }
                sweep_state.last_fired = Some(now);
                let storage = storage.clone();
                let handle = tokio::spawn(async move {
                    let drifted = super::sweep_anchor_watch(storage.as_ref(), None);
                    if !drifted.is_empty() {
                        info!(
                            drifted_count = drifted.len(),
                            "Autopilot: Anchor Watch detected drifted code memories"
                        );
                    }
                    let _ = super::induce_standing_laws(storage.as_ref(), "user", true);
                    if crate::tools::backfill::autofire_enabled() {
                        match storage.run_consolidation() {
                            Ok(result) => debug!(
                                nodes_processed = result.nodes_processed,
                                decay_applied = result.decay_applied,
                                "Autopilot: Heartbeat ran Strata consolidation"
                            ),
                            Err(error) => debug!(%error, "Autopilot: Strata consolidation failed"),
                        }
                    }
                });
                sweep_state.in_flight = Some(handle);
            }
            VestigeEvent::MemoryUpdated { .. }
            | VestigeEvent::MemoryDeleted { .. }
            | VestigeEvent::MemoryDemoted { .. }
            | VestigeEvent::MemoryUnsuppressed { .. }
            | VestigeEvent::Rac1CascadeSwept { .. }
            | VestigeEvent::DeepReferenceCompleted { .. }
            | VestigeEvent::BackfillFired { .. }
            | VestigeEvent::HookVerdictRecorded { .. }
            | VestigeEvent::DreamStarted { .. }
            | VestigeEvent::DreamProgress { .. }
            | VestigeEvent::DreamCompleted { .. }
            | VestigeEvent::ConsolidationStarted { .. }
            | VestigeEvent::ConsolidationCompleted { .. }
            | VestigeEvent::RetentionDecayed { .. }
            | VestigeEvent::ConnectionDiscovered { .. }
            | VestigeEvent::ActivationSpread { .. }
            | VestigeEvent::TraceEvent { .. }
            | VestigeEvent::MemoryPrOpened { .. }
            | VestigeEvent::MemoryPrDecided { .. }
            | VestigeEvent::MemoryShown { .. } => {}
        }
    }

    async fn run_prospective_poller(
        storage: Arc<Storage>,
        event_tx: broadcast::Sender<VestigeEvent>,
    ) {
        tokio::time::sleep(Duration::from_secs(10)).await;
        let mut ticker = tokio::time::interval(Duration::from_secs(PROSPECTIVE_POLL_SECS));
        ticker.tick().await;
        let mut announced: HashSet<String> = HashSet::new();
        let mut seq = 0i64;

        loop {
            ticker.tick().await;
            let now = Utc::now();
            let context = ProspectiveContext {
                timestamp: now,
                ..Default::default()
            };
            let mut surfaced: Vec<String> = Vec::new();
            if crate::strata_memory::is_strata_backend(storage.as_ref()) {
                match storage.get_active_intentions() {
                    Ok(intentions) => {
                        let mut due = Vec::new();
                        let mut due_push: Vec<(String, String)> = Vec::new();
                        for intention in intentions {
                            if intention.snoozed_until.is_some_and(|until| until > now) {
                                continue;
                            }
                            let deadline_due = intention.deadline.is_some_and(|d| d <= now);
                            let trigger_due =
                                crate::tools::intention_unified::stored_prospective_trigger(
                                    &intention,
                                )
                                .ok()
                                .flatten()
                                .is_some_and(|t| t.is_triggered(&context, &[]));
                            if !deadline_due && !trigger_due {
                                continue;
                            }
                            let key = match intention.deadline {
                                Some(d) => format!("{}@{}", intention.id, d.timestamp()),
                                None => intention.id.clone(),
                            };
                            if announced.insert(key) {
                                let summary: String = intention.content.chars().take(160).collect();
                                due_push.push((intention.id.clone(), summary));
                                due.push(intention.id);
                            }
                        }
                        if !due.is_empty() {
                            super::push_due_intentions(storage.as_ref(), &due_push);
                            info!(n_triggered = due.len(), ids = ?due, "Autopilot: Strata intentions due");
                            surfaced.extend(due);
                        }
                    }
                    Err(error) => debug!(%error, "Autopilot: get_active_intentions failed"),
                }
            }
            if !surfaced.is_empty() {
                seq += 1;
                emit_due_intentions(&event_tx, &surfaced, now, seq);
            }
        }
    }

    fn emit_due_intentions(
        event_tx: &broadcast::Sender<VestigeEvent>,
        ids: &[String],
        now: DateTime<Utc>,
        seq: i64,
    ) {
        let run_id = "autopilot-prospective".to_string();
        let event = MemoryTraceEvent::MemoryRetrieve {
            run_id: run_id.clone(),
            ids: ids.to_vec(),
            activation: std::collections::BTreeMap::new(),
            at: now.timestamp_millis(),
        };
        let _ = event_tx.send(VestigeEvent::TraceEvent {
            run_id,
            seq,
            event,
            timestamp: now,
        });
    }

    fn link_type_of(raw: &str) -> LinkType {
        match raw {
            "temporal" => LinkType::Temporal,
            "causal" => LinkType::Causal,
            "spatial" => LinkType::Spatial,
            _ => LinkType::Semantic,
        }
    }

    fn retrieval_snapshot(storage: &Storage, id: &str) -> Option<MemorySnapshot> {
        let node = storage.get_node(id).ok().flatten()?;
        let connection_ids = storage
            .get_connections_for_memory(id)
            .unwrap_or_default()
            .into_iter()
            .map(|edge| {
                if edge.source_id == id {
                    edge.target_id
                } else {
                    edge.source_id
                }
            })
            .collect();
        Some(MemorySnapshot::capture(
            node.content,
            node.tags,
            node.retention_strength,
            node.storage_strength,
            node.retrieval_strength,
            connection_ids,
        ))
    }
}

#[cfg(test)]
mod focusing_audit_tests {
    use super::*;

    #[test]
    fn repeated_fail_signature_collapses_to_one_stopped_concern_and_carry_forward_checks_scope_and_receipt()
     {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::strata_memory::open(dir.path()).expect("open strata");

        // Ingest 6 repeated failures with identical `fail-deadbeef` signature.
        let mut last_id = String::new();
        for i in 0..6 {
            let n = store
                .ingest_in_scope_with_secret_policy(
                    vestige_core::IngestInput {
                        content: format!("TOOL FAILURE repeat #{i}"),
                        node_type: "event".into(),
                        tags: vec![
                            "reflex-failure".into(),
                            "fail-deadbeef".into(),
                            format!("file:src/mod_{i}.rs"),
                        ],
                        ..Default::default()
                    },
                    "user",
                    SecretPolicy::default(),
                )
                .expect("ingest fail");
            last_id = n.id;
        }

        let inv = build_focusing_inventory(store.as_ref(), Some("user"), 8).expect("inv");
        assert_eq!(
            inv["clearingSpace"]["total_unresolved"], 1,
            "6 repeats of one fail-sig must collapse into 1 concern, not 6: {inv}"
        );
        assert_eq!(inv["clearingSpace"]["lead_crux"]["repeat_count"], 6);

        // Open focusing process on `last_id`.
        execute_focusing_movement(
            store.as_ref(),
            None,
            "user",
            &json!({
                "mode": "open",
                "referent_handle": last_id,
                "anchor_instance": "repeated tool failure",
                "crux_tension": "fails under concurrency"
            }),
        )
        .expect("open");
        execute_focusing_movement(
            store.as_ref(),
            None,
            "user",
            &json!({
                "mode": "propose_handle",
                "referent_handle": last_id,
                "candidate_id": "h1",
                "phrasing": "missing exclusive OS file lock"
            }),
        )
        .expect("propose");
        execute_focusing_movement(
            store.as_ref(),
            None,
            "user",
            &json!({
                "mode": "attach_facet",
                "referent_handle": last_id,
                "facet_id": "f1",
                "observation": "verified lock exclusion test",
                "supports": true
            }),
        )
        .expect("attach");

        // Cross-scope carry_forward must fail WITHOUT deleting the focusing process.
        let cross_err = execute_focusing_movement(
            store.as_ref(),
            None,
            "other-scope",
            &json!({
                "mode": "carry_forward",
                "referent_handle": last_id,
                "execution_receipt": "fake-receipt",
                "statement": "should be blocked cross-scope"
            }),
        )
        .expect_err("cross-scope carry_forward must error");
        assert!(cross_err.contains("outside scope"), "{cross_err}");

        // Same-scope carry_forward with unverified dummy receipt must NOT stamp "verified"
        // or "execution-receipt:*" and must NOT fan-out close sibling fail-deadbeef nodes.
        let out = execute_focusing_movement(
            store.as_ref(),
            None,
            "user",
            &json!({
                "mode": "carry_forward",
                "referent_handle": last_id,
                "execution_receipt": "dummy-unrecorded-string",
                "statement": "Use OS File::try_lock on .chain.lock"
            }),
        )
        .expect("carry_forward");
        assert_eq!(out["receiptVerified"], false);
        let created_id = out["nodeId"].as_str().expect("nodeId");
        let created_node = store.get_node(created_id).expect("get").expect("node");
        assert!(
            !created_node.tags.iter().any(|t| t == "verified"),
            "dummy receipt must NEVER earn verified tag: {:?}",
            created_node.tags
        );
        assert!(
            !created_node
                .tags
                .iter()
                .any(|t| t.starts_with("execution-receipt:")),
            "dummy receipt must NEVER attach execution-receipt tag: {:?}",
            created_node.tags
        );
        assert!(
            created_node.tags.iter().any(|t| t == "unverified-receipt"),
            "{:?}",
            created_node.tags
        );
        assert_eq!(
            out["closedTargets"].as_array().map(Vec::len),
            Some(1),
            "unverified carry_forward must close only the referent, not fan-out siblings"
        );

        let after = build_focusing_inventory(store.as_ref(), Some("user"), 8).expect("after");
        assert_eq!(
            after["clearingSpace"]["total_unresolved"], 0,
            "older pre-close siblings are superseded once the newest occurrence is closed: {after}"
        );
        assert_eq!(after["clearingSpace"]["clear_space_ratio_bps"], 10_000);

        // Now verify positive proof path + pre-fix orphan vs post-fix reopened regression:
        let witness = store
            .ingest_in_scope_with_secret_policy(
                vestige_core::IngestInput {
                    content: "Green verification witness recorded in Strata".into(),
                    node_type: "event".into(),
                    tags: vec!["witness".into()],
                    ..Default::default()
                },
                "user",
                SecretPolicy::default(),
            )
            .expect("ingest witness");
        let reopened = store
            .ingest_in_scope_with_secret_policy(
                vestige_core::IngestInput {
                    content: "TOOL FAILURE post-fix regression".into(),
                    node_type: "event".into(),
                    tags: vec!["reflex-failure".into(), "fail-deadbeef".into()],
                    ..Default::default()
                },
                "user",
                SecretPolicy::default(),
            )
            .expect("ingest reopened");
        let re_inv = build_focusing_inventory(store.as_ref(), Some("user"), 8).expect("re_inv");
        assert_eq!(
            re_inv["clearingSpace"]["total_unresolved"], 1,
            "post-fix failure MUST surface as a live concern: {re_inv}"
        );

        // 2) Carrying forward with a real recorded Strata witness ID earns `verified` + `receiptVerified: true`.
        execute_focusing_movement(
            store.as_ref(),
            None,
            "user",
            &json!({
                "mode": "open",
                "referent_handle": reopened.id,
                "anchor_instance": "post-fix regression",
                "crux_tension": "new edge case surfaced"
            }),
        )
        .expect("open reopened");
        execute_focusing_movement(
            store.as_ref(),
            None,
            "user",
            &json!({
                "mode": "propose_handle",
                "referent_handle": reopened.id,
                "candidate_id": "h2",
                "phrasing": "new boundary condition"
            }),
        )
        .expect("propose reopened");
        execute_focusing_movement(
            store.as_ref(),
            None,
            "user",
            &json!({
                "mode": "attach_facet",
                "referent_handle": reopened.id,
                "facet_id": "f2",
                "observation": "verified against live witness node",
                "supports": true
            }),
        )
        .expect("attach reopened");
        let verified_out = execute_focusing_movement(
            store.as_ref(),
            None,
            "user",
            &json!({
                "mode": "carry_forward",
                "referent_handle": reopened.id,
                "execution_receipt": witness.id,
                "statement": "Fixed boundary condition with verified Strata witness"
            }),
        )
        .expect("carry_forward verified");
        assert_eq!(verified_out["receiptVerified"], true);
        let vnode = store
            .get_node(verified_out["nodeId"].as_str().expect("id"))
            .expect("get")
            .expect("node");
        assert!(
            vnode.tags.iter().any(|t| t == "verified"),
            "real Strata witness receipt must earn verified tag: {:?}",
            vnode.tags
        );
    }
}
