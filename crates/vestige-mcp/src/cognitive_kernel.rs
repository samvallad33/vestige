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

fn load_persisted_runtime_locked(data_dir: &Path, k: &mut KernelState) {
    let path = kernel_runtime_path(data_dir);
    let disk_mtime = match std::fs::metadata(&path).and_then(|m| m.modified()) {
        Ok(mt) => Some(mt),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => {
            tracing::error!(error = %err, path = %path.display(), "kernel-runtime.json metadata error");
            return;
        }
    };
    if k.runtime_mtime.is_some() && k.runtime_mtime == disk_mtime {
        return;
    }
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            k.runtime_mtime = None;
            return;
        }
        Err(err) => {
            tracing::error!(error = %err, path = %path.display(), "kernel-runtime.json read error; preserving in-memory state");
            return;
        }
    };
    let snap = match serde_json::from_slice::<PersistedKernelRuntime>(&bytes) {
        Ok(s) => s,
        Err(err) => {
            let quarantined = path.with_extension("json.corrupt");
            if let Err(q_err) = std::fs::copy(&path, &quarantined) {
                tracing::error!(error = %q_err, src = %path.display(), dst = %quarantined.display(), "failed to quarantine corrupt kernel-runtime.json");
            }
            tracing::error!(
                error = %err,
                path = %path.display(),
                quarantined = %quarantined.display(),
                "kernel-runtime.json corrupt; quarantined and preserved in-memory state"
            );
            return;
        }
    };
    k.runtime_mtime = disk_mtime;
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
    k.focusing_processes = snap.focusing_processes;
    k.conflict_holds = snap.conflict_holds;
    k.untangled_pairs = snap.untangled_pairs;
    for (slot_k, slot_v) in snap.slot_values {
        k.slot_values.entry(slot_k).or_insert(slot_v);
    }
    for (fk, fvals) in snap.facet_crossings {
        k.facet_crossings.entry(fk).or_insert(fvals);
    }
    for (gk, gset) in snap.galperin_verifications {
        k.galperin_verifications.entry(gk).or_default().extend(gset);
    }
}

fn persist_runtime_locked(data_dir: &Path, k: &mut KernelState) {
    let dir = data_dir.join("reflex");
    if let Err(err) = std::fs::create_dir_all(&dir) {
        tracing::error!(error = %err, dir = %dir.display(), "failed to create reflex dir for kernel-runtime.json");
        return;
    }
    let snap = PersistedKernelRuntime {
        passports: k.passports.clone(),
        subagent_produced: k.subagent_produced.clone(),
        focusing_processes: k.focusing_processes.clone(),
        conflict_holds: k.conflict_holds.clone(),
        untangled_pairs: k.untangled_pairs.clone(),
        slot_values: k.slot_values.clone(),
        facet_crossings: k.facet_crossings.clone(),
        galperin_verifications: k.galperin_verifications.clone(),
    };
    let bytes = match serde_json::to_vec(&snap) {
        Ok(b) => b,
        Err(err) => {
            tracing::error!(error = %err, "failed to serialize kernel-runtime.json");
            return;
        }
    };
    let target = kernel_runtime_path(data_dir);
    let tmp = dir.join(format!("kernel-runtime.{}.tmp", std::process::id()));
    if let Err(err) = std::fs::write(&tmp, &bytes) {
        tracing::error!(error = %err, path = %tmp.display(), "failed to write temp kernel-runtime.json");
        return;
    }
    if let Err(ren_err) = std::fs::rename(&tmp, &target) {
        if let Err(fb_err) = std::fs::write(&target, &bytes) {
            tracing::error!(
                rename_error = %ren_err,
                fallback_error = %fb_err,
                path = %target.display(),
                "failed to persist kernel-runtime.json; runtime_mtime not advanced"
            );
            let _ = std::fs::remove_file(&tmp); // SILENT-OK: best-effort temp cleanup after logged fallback error
            return;
        }
        let _ = std::fs::remove_file(&tmp); // SILENT-OK: best-effort temp cleanup after fallback write
    }
    if let Ok(mt) = std::fs::metadata(&target).and_then(|m| m.modified()) {
        k.runtime_mtime = Some(mt);
    }
}

fn kernel_registry() -> &'static Mutex<HashMap<PathBuf, KernelState>> {
    static REG: OnceLock<Mutex<HashMap<PathBuf, KernelState>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

fn with_kernel<R>(
    storage: &Storage,
    hydrate: bool,
    persist: bool,
    f: impl FnOnce(&Path, &mut KernelState) -> R,
) -> R {
    let dir = storage.data_dir().to_path_buf();
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let k = reg.entry(dir.clone()).or_default();
    if hydrate {
        hydrate_kernel_state_locked(storage, k);
    } else {
        load_persisted_runtime_locked(&dir, k);
    }
    let out = f(&dir, k);
    if persist {
        persist_runtime_locked(&dir, k);
    }
    out
}

fn is_owner_tagged(tags: &[String]) -> bool {
    tags.iter()
        .any(|t| matches!(t.as_str(), "pinned" | "owner-directive" | "owner"))
}

fn has_episode_failure_tag(tags: &[String]) -> bool {
    tags.iter().any(|t| {
        matches!(
            t.as_str(),
            "reflex-failure" | "operator-stop" | "failure" | "bug" | "regression"
        )
    })
}

fn has_tangle_failure_tag(tags: &[String]) -> bool {
    tags.iter().any(|t| {
        matches!(
            t.as_str(),
            "reflex-failure" | "operator-stop" | "failure" | "regression"
        ) || t.starts_with("fail-")
    })
}

fn has_verified_receipt_tag(tags: &[String]) -> bool {
    tags.iter().any(|t| {
        matches!(t.as_str(), "reflex-witness" | "commit-receipt" | "verified")
            || t.starts_with("tree-")
            || t.starts_with("execution-receipt:")
            || t.starts_with("fix-")
    })
}

fn is_node_closed(node_id: &str, edges: &[ConnectionRecord]) -> bool {
    edges.iter().any(|e| {
        (e.source_id == node_id && e.link_type == "closed_by")
            || (e.target_id == node_id && (e.link_type == "closes" || e.link_type == "supersedes"))
    })
}

fn is_non_tangle_node(node: &KnowledgeNode, edges: &[ConnectionRecord]) -> bool {
    let is_reopened = edges
        .iter()
        .any(|e| e.source_id == node.id && e.link_type == "reopened");
    let is_commit = node.node_type == "git_commit" || node.tags.iter().any(|t| t == "git-commit");
    is_reopened || has_tangle_failure_tag(&node.tags) || is_commit
}

fn build_edge_index(edges: Vec<ConnectionRecord>) -> HashMap<String, Vec<ConnectionRecord>> {
    let mut map: HashMap<String, Vec<ConnectionRecord>> = HashMap::new();
    for edge in edges {
        if edge.source_id != edge.target_id {
            map.entry(edge.target_id.clone())
                .or_default()
                .push(edge.clone());
        }
        map.entry(edge.source_id.clone()).or_default().push(edge);
    }
    map
}

fn edges_of<'a>(
    index: &'a HashMap<String, Vec<ConnectionRecord>>,
    id: &str,
) -> &'a [ConnectionRecord] {
    index.get(id).map_or(&[], Vec::as_slice)
}

fn edge_tension_partner<'a>(
    node_id: &str,
    edge: &'a ConnectionRecord,
    non_tangle_ids: &HashSet<String>,
) -> Option<&'a str> {
    if edge.source_id == edge.target_id {
        return None;
    }
    if edge.link_type == "contradicts" {
        Some(if edge.source_id == node_id {
            edge.target_id.as_str()
        } else {
            edge.source_id.as_str()
        })
    } else if edge.link_type == "corrects"
        && edge.source_id == node_id
        && !non_tangle_ids.contains(node_id)
        && !non_tangle_ids.contains(&edge.target_id)
    {
        Some(edge.target_id.as_str())
    } else {
        None
    }
}

fn normalize_rel_watch_path(raw: &str) -> String {
    let replaced = raw.trim().replace('\\', "/");
    replaced.trim_start_matches("./").to_string()
}

fn watch_entry_key(repo_root: Option<&Path>, rel_path: &str) -> String {
    let root_key = repo_root.map_or_else(String::new, |p| {
        p.to_string_lossy()
            .replace('\\', "/")
            .trim_end_matches('/')
            .to_string()
    });
    format!("{root_key}::{rel_path}")
}

fn resolve_watch_file(
    raw_file: &str,
    base_dir: Option<&Path>,
) -> Option<(String, String, Option<PathBuf>, PathBuf)> {
    let clean = raw_file.split('#').next().unwrap_or(raw_file).trim();
    if clean.is_empty() {
        return None;
    }
    let rel_norm = normalize_rel_watch_path(clean);
    if rel_norm.is_empty() {
        return None;
    }
    let (repo_root, full_path) = if Path::new(clean).is_absolute() {
        (None, PathBuf::from(clean))
    } else if let Some(base) = base_dir {
        (Some(base.to_path_buf()), base.join(&rel_norm))
    } else {
        (None, PathBuf::from(&rel_norm))
    };
    let key = watch_entry_key(repo_root.as_deref(), &rel_norm);
    Some((key, rel_norm, repo_root, full_path))
}

fn paths_match_component_boundary(entry: &WatchedAnchorEntry, touched_raw: &str) -> bool {
    let touched = normalize_rel_watch_path(touched_raw);
    if touched.is_empty() {
        return false;
    }
    if Path::new(&touched).is_absolute() {
        let full_norm = entry.full_path.to_string_lossy().replace('\\', "/");
        if full_norm == touched {
            return true;
        }
        if let Some(root) = &entry.repo_root {
            let root_norm = root
                .to_string_lossy()
                .replace('\\', "/")
                .trim_end_matches('/')
                .to_string();
            if let Some(rest) = touched.strip_prefix(&root_norm)
                && let Some(stripped) = rest.strip_prefix('/')
            {
                return stripped == entry.rel_path;
            }
        }
        return false;
    }
    entry.rel_path == touched
}

#[derive(Debug, Clone)]
struct TypedSlotDecl {
    scope: String,
    subj: String,
    attr: String,
    val: String,
    binding: ChiralRoleBinding,
}

fn parse_one_typed_slot(raw: &str, default_scope: &str) -> Option<TypedSlotDecl> {
    let trimmed = raw.trim();
    let after_prefix = trimmed.strip_prefix("slot:")?;
    if after_prefix.contains("==")
        || after_prefix.contains("!=")
        || after_prefix.contains("<=")
        || after_prefix.contains(">=")
        || after_prefix.contains("=>")
    {
        return None;
    }
    let (lhs_raw, rhs_raw) = after_prefix.split_once('=')?;
    let lhs = lhs_raw.trim();
    let val = rhs_raw
        .trim()
        .trim_end_matches(['.', ';', ','])
        .trim()
        .to_string();
    if lhs.is_empty() || val.is_empty() || lhs.len() > 128 || val.len() > 160 {
        return None;
    }
    let parts: Vec<&str> = lhs.split(':').map(str::trim).collect();
    if parts.iter().any(|p| {
        p.is_empty()
            || !p
                .chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | '/'))
    }) {
        return None;
    }
    let fallback_scope = if default_scope.trim().is_empty() {
        vestige_core::DEFAULT_MEMORY_SCOPE
    } else {
        default_scope.trim()
    };
    let (scope, subj, attr) = match parts.as_slice() {
        [s_part, a_part] => (
            fallback_scope.to_string(),
            s_part.to_ascii_lowercase(),
            a_part.to_ascii_lowercase(),
        ),
        [sc_part, s_part, rest @ ..] if !rest.is_empty() => (
            (*sc_part).to_string(),
            s_part.to_ascii_lowercase(),
            rest.join(":").to_ascii_lowercase(),
        ),
        _ => return None,
    };
    Some(TypedSlotDecl {
        scope,
        subj: subj.clone(),
        attr: attr.clone(),
        val: val.clone(),
        binding: ChiralRoleBinding {
            subject: subj,
            predicate: format!("sets:{attr}"),
            object: val,
        },
    })
}

fn extract_typed_slots(content: &str, tags: &[String], default_scope: &str) -> Vec<TypedSlotDecl> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for tag in tags {
        if let Some(decl) = parse_one_typed_slot(tag, default_scope)
            && seen.insert(format!("{}:{}:{}", decl.scope, decl.subj, decl.attr))
        {
            out.push(decl);
        }
    }
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if !line.starts_with("slot:") {
            continue;
        }
        if let Some(decl) = parse_one_typed_slot(line, default_scope)
            && seen.insert(format!("{}:{}:{}", decl.scope, decl.subj, decl.attr))
        {
            out.push(decl);
        }
    }
    out
}

fn node_scope_in_storage(storage: &Storage, node_id: &str) -> String {
    crate::strata_memory::read_store(storage, |store| {
        store.node_map().get(node_id).map(|r| {
            if r.scope.trim().is_empty() {
                vestige_core::DEFAULT_MEMORY_SCOPE.to_string()
            } else {
                r.scope.clone()
            }
        })
    })
    .flatten()
    .unwrap_or_else(|| vestige_core::DEFAULT_MEMORY_SCOPE.to_string())
}

fn hydrate_kernel_state_locked(storage: &Storage, k: &mut KernelState) {
    load_persisted_runtime_locked(storage.data_dir(), k);
    if k.hydrated {
        return;
    }
    let mut nodes = match storage.get_all_nodes(i32::MAX, 0) {
        Ok(n) => n,
        Err(err) => {
            tracing::error!(error = %err, "cognitive_kernel hydrate failed on get_all_nodes; will retry");
            return;
        }
    };
    let retired: HashSet<String> = match storage.superseded_node_ids() {
        Ok(r) => r,
        Err(err) => {
            tracing::error!(error = %err, "cognitive_kernel hydrate failed on superseded_node_ids; will retry");
            return;
        }
    };
    let conns = match storage.get_all_connections() {
        Ok(c) => c,
        Err(err) => {
            tracing::error!(error = %err, "cognitive_kernel hydrate failed on get_all_connections; will retry");
            return;
        }
    };
    k.hydrated = true;
    let live_ids: HashSet<String> = nodes
        .iter()
        .filter(|n| !retired.contains(&n.id))
        .map(|n| n.id.clone())
        .collect();
    let base_dir = std::env::current_dir().ok();
    let edge_index = build_edge_index(conns);
    nodes.sort_by(|a, b| {
        a.created_at
            .cmp(&b.created_at)
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut closed_ids = HashSet::new();
    let mut non_tangle_ids = HashSet::new();
    for node in &nodes {
        if retired.contains(&node.id) {
            continue;
        }
        let edges = edges_of(&edge_index, &node.id);
        if is_node_closed(&node.id, edges) {
            closed_ids.insert(node.id.clone());
        }
        if is_non_tangle_node(node, edges) {
            non_tangle_ids.insert(node.id.clone());
        }
    }

    // Prune any persisted conflict holds referencing retired or closed nodes.
    k.conflict_holds.retain(|held_id, partners| {
        partners.retain(|p| {
            live_ids.contains(p)
                && !closed_ids.contains(p)
                && !k.untangled_pairs.contains(&canonical_pair(held_id, p))
        });
        live_ids.contains(held_id) && !closed_ids.contains(held_id) && !partners.is_empty()
    });

    for node in &nodes {
        if retired.contains(&node.id) || closed_ids.contains(&node.id) {
            continue;
        }
        let n_scope = node_scope_in_storage(storage, &node.id);
        let is_owner = is_owner_tagged(&node.tags);
        let voice = if is_owner {
            VoiceRole::Owner
        } else {
            VoiceRole::Agent
        };
        for decl in extract_typed_slots(&node.content, &node.tags, &n_scope) {
            let reg_subj = format!("{}::{}", decl.scope, decl.subj);
            let val_key = format!("{reg_subj}::{}", decl.attr);
            if let Some(prev_id) = k.slots.current(&reg_subj, &decl.attr).map(str::to_string)
                && prev_id != node.id
            {
                if k.slot_values
                    .get(&val_key)
                    .is_some_and(|pv| pv == &decl.val)
                {
                    continue;
                }
                let prev_prov = k.slot_provenance.get(&prev_id).cloned().unwrap_or_else(|| {
                    ProvenanceRecord::new(prev_id.clone(), &decl.scope, VoiceRole::Agent)
                });
                if verify_supersession(&prev_prov, voice, is_owner).is_ok() {
                    k.slots.assign(&reg_subj, &decl.attr, &node.id);
                    k.slot_values.insert(val_key, decl.val);
                    k.slot_provenance.insert(
                        node.id.clone(),
                        ProvenanceRecord::new(node.id.clone(), &decl.scope, voice),
                    );
                    k.conflict_holds.retain(|held_id, partners| {
                        partners.remove(&prev_id);
                        held_id != &prev_id && !partners.is_empty()
                    });
                } else if !k
                    .untangled_pairs
                    .contains(&canonical_pair(&node.id, &prev_id))
                {
                    k.conflict_holds
                        .entry(node.id.clone())
                        .or_default()
                        .insert(prev_id);
                }
            } else {
                k.slots.assign(&reg_subj, &decl.attr, &node.id);
                k.slot_values.insert(val_key, decl.val);
                k.slot_provenance.insert(
                    node.id.clone(),
                    ProvenanceRecord::new(node.id.clone(), &decl.scope, voice),
                );
            }
        }
        for e in edges_of(&edge_index, &node.id) {
            if let Some(partner) = edge_tension_partner(&node.id, e, &non_tangle_ids)
                && live_ids.contains(partner)
                && !closed_ids.contains(partner)
                && !k
                    .untangled_pairs
                    .contains(&canonical_pair(&node.id, partner))
            {
                k.conflict_holds
                    .entry(node.id.clone())
                    .or_default()
                    .insert(partner.to_string());
            }
        }
        for tag in &node.tags {
            if let Some(partner) = tag.strip_prefix("conflict:")
                && !partner.is_empty()
                && live_ids.contains(partner)
                && !closed_ids.contains(partner)
                && !k
                    .untangled_pairs
                    .contains(&canonical_pair(&node.id, partner))
            {
                k.conflict_holds
                    .entry(node.id.clone())
                    .or_default()
                    .insert(partner.to_string());
            } else if let Some(raw_file) = tag.strip_prefix("file:")
                && let Some((wkey, rel_norm, repo_root, full_path)) =
                    resolve_watch_file(raw_file, base_dir.as_deref())
                && !k.watched_paths.contains_key(&wkey)
                && let Ok(bytes) = std::fs::read(&full_path)
            {
                k.anchor_watch.watch(&node.id, wkey.clone(), &bytes);
                k.watched_paths.insert(
                    wkey,
                    WatchedAnchorEntry {
                        repo_root,
                        rel_path: rel_norm,
                        full_path,
                    },
                );
            }
        }
    }
}

/// Immediately evict a suppressed or closed node from active conflict holds, exclusive slots,
/// labile anchors, and active Focusing processes so `[FOCUSING-TANGLE]` never deadlocks.
pub fn on_node_suppressed(storage: &Storage, suppressed_id: &str) {
    let trimmed = suppressed_id.trim();
    if trimmed.is_empty() {
        return;
    }
    with_kernel(storage, false, true, |_, k| {
        k.conflict_holds.retain(|held_id, partners| {
            partners.remove(trimmed);
            held_id != trimmed && !partners.is_empty()
        });
        k.labile_anchors.remove(trimmed);
        k.pending_edit_drifts.retain(|a| a.decision_id != trimmed);
        k.pending_anchor_alerts.retain(|a| a.decision_id != trimmed);
        k.focusing_processes.retain(|_, proc| {
            proc.referent.referent_handle != trimmed
                && proc
                    .active_handle
                    .as_ref()
                    .is_none_or(|h| h.candidate_id != trimmed)
        });
        k.slots = ExclusiveSlotRegister::default();
        k.slot_provenance.clear();
        k.slot_values.clear();
        k.hydrated = false;
        hydrate_kernel_state_locked(storage, k);
    });
}

fn collect_active_conflict_holds_scoped(
    storage: &Storage,
    retired: &BTreeSet<String>,
    scope_filter: Option<&str>,
) -> Vec<(String, String)> {
    type PairSet = BTreeSet<(String, String)>;
    let (mut pairs, untangled): (PairSet, PairSet) = with_kernel(storage, true, false, |_, k| {
        let p = k
            .conflict_holds
            .iter()
            .flat_map(|(held_id, partners)| {
                partners
                    .iter()
                    .map(move |partner_id| (held_id.clone(), partner_id.clone()))
            })
            .collect();
        (p, k.untangled_pairs.clone())
    });

    let nodes_res = match scope_filter.map(str::trim).filter(|s| !s.is_empty()) {
        Some(sc) => storage.get_all_nodes_in_scope(sc, i32::MAX, 0),
        None => storage.get_all_nodes(i32::MAX, 0),
    };
    match nodes_res {
        Ok(nodes) => {
            let conns = match storage.get_all_connections() {
                Ok(c) => c,
                Err(err) => {
                    tracing::error!(error = %err, "conflict hold scan failed to load connections");
                    Vec::new()
                }
            };
            let edge_index = build_edge_index(conns);
            let non_tangle_ids: HashSet<String> = nodes
                .iter()
                .filter(|n| is_non_tangle_node(n, edges_of(&edge_index, &n.id)))
                .map(|n| n.id.clone())
                .collect();
            for node in &nodes {
                if retired.contains(&node.id) {
                    continue;
                }
                for e in edges_of(&edge_index, &node.id) {
                    if let Some(partner) = edge_tension_partner(&node.id, e, &non_tangle_ids)
                        && !retired.contains(partner)
                        && !untangled.contains(&canonical_pair(&node.id, partner))
                    {
                        pairs.insert((node.id.clone(), partner.to_string()));
                    }
                }
                for tag in &node.tags {
                    if let Some(partner) = tag.strip_prefix("conflict:")
                        && !partner.is_empty()
                        && !retired.contains(partner)
                        && !untangled.contains(&canonical_pair(&node.id, partner))
                    {
                        pairs.insert((node.id.clone(), partner.to_string()));
                    }
                }
            }
        }
        Err(err) => {
            tracing::error!(error = %err, "conflict hold scan failed to load nodes; retaining persisted holds");
        }
    }

    let in_requested_scope = |id: &str| -> bool {
        match scope_filter.map(str::trim).filter(|s| !s.is_empty()) {
            Some(sc) => match storage.node_is_in_scope(id, sc) {
                Ok(in_scope) => in_scope,
                Err(err) => {
                    tracing::error!(error = %err, id, scope = sc, "conflict hold scope check failed closed");
                    true
                }
            },
            None => true,
        }
    };
    let is_pole_live = |id: &str| {
        if retired.contains(id) || !in_requested_scope(id) {
            return false;
        }
        match storage.get_node(id) {
            Ok(Some(_)) => {}
            Ok(None) => return false,
            Err(err) => {
                tracing::error!(error = %err, id, "conflict hold pole read failed closed (retaining hold)");
                return true;
            }
        }
        let conns = match storage.get_connections_for_memory(id) {
            Ok(c) => c,
            Err(err) => {
                tracing::error!(error = %err, id, "conflict hold connection read failed closed (retaining hold)");
                return true;
            }
        };
        !is_node_closed(id, &conns)
    };
    pairs
        .into_iter()
        .filter(|(held_id, partner_id)| {
            !untangled.contains(&canonical_pair(held_id, partner_id))
                && is_pole_live(held_id)
                && is_pole_live(partner_id)
        })
        .collect()
}

fn collect_active_conflict_holds(
    storage: &Storage,
    retired: &BTreeSet<String>,
) -> Vec<(String, String)> {
    collect_active_conflict_holds_scoped(storage, retired, None)
}

fn store_root_secret(storage: &Storage) -> [u8; 32] {
    vestige_hook::passport::derive_store_passport_secret(storage.data_dir())
}

/// Snapshot of currently drifted/labile memory IDs so `circuit_index` shunts their
/// sink conductance immediately.
pub fn labile_memory_ids(storage: &Storage) -> HashSet<String> {
    let dir = storage.data_dir();
    let reg = kernel_registry()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    reg.get(dir)
        .map_or_default(|k| k.labile_anchors.keys().cloned().collect())
}

/// Extract canonical `(subject, slot_key, value)` + `ChiralRoleBinding` from explicit typed
/// `slot:[<scope>:]<subject>:<attr>=<value>` lines only (never prose `=`, `" is now "`, or `" changed from "`).
pub fn extract_exclusive_slots(content: &str) -> Vec<(String, String, String, ChiralRoleBinding)> {
    extract_typed_slots(content, &[], vestige_core::DEFAULT_MEMORY_SCOPE)
        .into_iter()
        .map(|d| (d.subj, d.attr, d.val, d.binding))
        .collect()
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

/// Write-Time Deterministic Strata Intake Compiler.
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
    let eff_scope = if scope.trim().is_empty() {
        vestige_core::DEFAULT_MEMORY_SCOPE
    } else {
        scope.trim()
    };
    let repo_key = repo_path.map_or_default(|p| p.trim().replace('\\', "/"));

    let report = with_kernel(storage, true, false, |dir, k| {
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

        for decl in extract_typed_slots(content, tags, eff_scope) {
            let slot_scope = &decl.scope;
            let subj = &decl.subj;
            let attr = &decl.attr;
            let val = &decl.val;
            let reg_subj = if repo_key.is_empty() {
                format!("{slot_scope}::{subj}")
            } else {
                format!("{slot_scope}::{repo_key}::{subj}")
            };
            let val_key = format!("{reg_subj}::{attr}");
            let slot_label = format!("slot:{slot_scope}:{subj}:{attr}");
            let proc_storage_key = scoped_process_key(slot_scope, &slot_label);

            extracted_slots.push(slot_label.clone());
            chiral_bindings.push(format!(
                "{} --[{}]--> {}",
                decl.binding.subject, decl.binding.predicate, decl.binding.object
            ));

            if let Some(prev_id) = k.slots.current(&reg_subj, attr).map(str::to_string)
                && prev_id != node_id
            {
                // Short-circuit idempotent same-value writes without firing HoldConflict or superseding.
                if k.slot_values.get(&val_key).is_some_and(|pv| pv == val) {
                    continue;
                }
                let prev_prov = k.slot_provenance.get(&prev_id).cloned().unwrap_or_else(|| {
                    ProvenanceRecord::new(prev_id.clone(), slot_scope, VoiceRole::Agent)
                });
                match verify_supersession(&prev_prov, voice, is_owner) {
                    Ok(()) => {
                        k.slots.assign(&reg_subj, attr, node_id);
                        k.slot_values.insert(val_key, val.clone());
                        k.slot_provenance.insert(
                            node_id.to_string(),
                            ProvenanceRecord::new(node_id, slot_scope, voice),
                        );
                        k.labile_anchors.remove(&prev_id);
                        k.pending_edit_drifts.retain(|a| a.decision_id != prev_id);
                        k.conflict_holds.retain(|held_id, partners| {
                            partners.remove(&prev_id);
                            partners.remove(node_id);
                            held_id != &prev_id && held_id != node_id && !partners.is_empty()
                        });
                        if let Some(mut proc) = k
                            .focusing_processes
                            .remove(&proc_storage_key)
                            .or_else(|| k.focusing_processes.remove(&slot_label))
                        {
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
                                format!(
                                    "Superseding {prev_id} with {node_id} on {slot_label} = {val}"
                                ),
                                vec![prev_id.clone()],
                            ) {
                                carried_forward.push(outcome);
                            }
                        }
                        runtime_dirty = true;
                        if storage
                            .save_connection(&make_edge(node_id, &prev_id, "supersedes", 1.0))
                            .is_ok()
                        {
                            let _ = storage.save_connection(&make_edge(
                                node_id,
                                &prev_id,
                                "derived_from",
                                0.95,
                            ));
                            auto_superseded_ids.push(prev_id);
                        }
                    }
                    Err(reason) => {
                        let admit = destructive_interference_admit(&[
                            (prev_id.clone(), true),
                            (node_id.to_string(), false),
                        ]);
                        if matches!(admit, Some(PacketAdmission::HoldConflict { .. })) {
                            k.untangled_pairs.remove(&canonical_pair(node_id, &prev_id));
                            k.conflict_holds
                                .entry(node_id.to_string())
                                .or_default()
                                .insert(prev_id.clone());
                            let mut proc = k
                                .focusing_processes
                                .remove(&proc_storage_key)
                                .unwrap_or_else(|| {
                                    let space_report = vestige_core::focusing::clear_a_space(
                                        &[vestige_core::focusing::SpaceCandidate {
                                            handle: node_id.to_string(),
                                            kind:
                                                vestige_core::focusing::ConcernKind::TangleConflict,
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
                            k.facet_crossings
                                .entry(proc_storage_key.clone())
                                .or_default()
                                .push(crossing.clone());
                            facet_crossings.push(crossing);
                            proc.attach_facet(incumbent_facet);
                            proc.attach_facet(challenger_facet);
                            let _ = proc.check_resonance();
                            k.focusing_processes.insert(proc_storage_key, proc);
                            runtime_dirty = true;

                            conflict_holds.push(format!("{slot_label}:{prev_id}({reason})"));
                            let _ = storage
                                .save_connection(&make_edge(node_id, &prev_id, "corrects", 0.9));
                        }
                    }
                }
            } else {
                k.slots.assign(&reg_subj, attr, node_id);
                k.slot_values.insert(val_key, val.clone());
                k.slot_provenance.insert(
                    node_id.to_string(),
                    ProvenanceRecord::new(node_id, slot_scope, voice),
                );
                runtime_dirty = true;
            }
        }

        let mut anchored_files = Vec::new();
        let mut seen_anchors = HashSet::new();
        let base_dir = repo_path
            .map(PathBuf::from)
            .or_else(|| std::env::current_dir().ok());
        for raw_file in files
            .iter()
            .map(String::as_str)
            .chain(tags.iter().filter_map(|t| t.strip_prefix("file:")))
        {
            let Some((wkey, rel_norm, repo_root, full_path)) =
                resolve_watch_file(raw_file, base_dir.as_deref())
            else {
                continue;
            };
            if seen_anchors.insert(wkey.clone())
                && let Ok(bytes) = std::fs::read(&full_path)
            {
                k.anchor_watch.watch(node_id, wkey.clone(), &bytes);
                k.watched_paths.insert(
                    wkey,
                    WatchedAnchorEntry {
                        repo_root,
                        rel_path: rel_norm.clone(),
                        full_path,
                    },
                );
                k.labile_anchors.remove(node_id);
                k.pending_edit_drifts.retain(|a| a.decision_id != node_id);
                k.pending_anchor_alerts.retain(|a| a.decision_id != node_id);
                anchored_files.push(rel_norm);
            }
        }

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
                .filter(|e| e.scope == eff_scope && e.id != node_id)
                .map(|e| e.id.clone())
                .take(SYNAPTIC_MAX_CAPTURES)
                .collect();
            for target_id in targets {
                if storage
                    .save_connection(&make_edge(node_id, &target_id, "derived_from", 0.72))
                    .is_ok()
                {
                    synaptic_captured_handles.push(target_id);
                }
            }
        }
        k.synaptic_tags.push(SynapticTagEntry {
            id: node_id.to_string(),
            scope: eff_scope.to_string(),
            ts: now,
        });
        if k.synaptic_tags.len() > 256 {
            let drop_n = k.synaptic_tags.len() - 256;
            k.synaptic_tags.drain(..drop_n);
        }

        k.branch_dag.append("main", node_id.to_string());
        k.vector_clock.tick("main");
        if runtime_dirty {
            persist_runtime_locked(dir, k);
        }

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
    });

    crate::circuit_index::mark_zset_delta(storage, node_id, 1);
    report
}

fn sweep_anchor_watch_internal(
    storage: &Storage,
    touched_file: Option<&str>,
    failure_after_recall: bool,
) -> Vec<StaleAnchorAlert> {
    let fresh_alerts = with_kernel(storage, true, false, |_, k| {
        k.seq += 1;
        let seq_now = k.seq;
        let targets: Vec<(String, String, PathBuf)> = match touched_file {
            Some(f) if !f.trim().is_empty() => k
                .watched_paths
                .iter()
                .filter(|(_, entry)| paths_match_component_boundary(entry, f))
                .map(|(wkey, entry)| {
                    (
                        wkey.clone(),
                        entry.rel_path.clone(),
                        entry.full_path.clone(),
                    )
                })
                .collect(),
            _ => k
                .watched_paths
                .iter()
                .map(|(wkey, entry)| {
                    (
                        wkey.clone(),
                        entry.rel_path.clone(),
                        entry.full_path.clone(),
                    )
                })
                .collect(),
        };

        let mut fresh = Vec::new();
        for (wkey, rel_path, full_path) in targets {
            let Ok(bytes) = std::fs::read(&full_path) else {
                continue;
            };
            for mut alert in k.anchor_watch.on_file_changed(&wkey, &bytes) {
                alert.file_path.clone_from(&rel_path);
                let recon_gate = ReconsolidationGate {
                    recalled_at_seq: Some(seq_now),
                    failure_after_recall,
                    window_seqs: 64,
                };
                if !recon_gate.may_reconsolidate(seq_now) {
                    if !k.pending_edit_drifts.iter().any(|p| {
                        p.decision_id == alert.decision_id && p.file_path == alert.file_path
                    }) {
                        k.pending_edit_drifts.push(alert);
                    }
                    continue;
                }
                let entry = k
                    .labile_anchors
                    .entry(alert.decision_id.clone())
                    .or_insert_with(|| LabileRecord {
                        file_path: alert.file_path.clone(),
                        observed_at_seq: seq_now,
                        alerted: false,
                    });
                if !entry.alerted {
                    entry.alerted = true;
                    if !k.pending_anchor_alerts.iter().any(|p| {
                        p.decision_id == alert.decision_id && p.file_path == alert.file_path
                    }) {
                        k.pending_anchor_alerts.push(alert.clone());
                    }
                    fresh.push(alert);
                }
            }
        }
        fresh
    });

    for alert in &fresh_alerts {
        crate::circuit_index::mark_zset_delta(storage, &alert.decision_id, -1);
    }
    fresh_alerts
}

/// Autonomous Anchor Watch (`#524`) + Reconsolidation Gate (`#558`) on in-turn file edits:
/// sets `failure_after_recall: false` so editing a watched file never immediately marks its memory
/// Labile unless a subsequent command/test failure occurs (`FP-50`).
pub fn sweep_anchor_watch(storage: &Storage, touched_file: Option<&str>) -> Vec<StaleAnchorAlert> {
    sweep_anchor_watch_internal(storage, touched_file, false)
}

/// Promote any pending edited watched-file anchors to `Labile` after a real post-edit command/test failure.
pub fn note_post_edit_failure_for_anchors(storage: &Storage) -> Vec<StaleAnchorAlert> {
    let promoted =
        with_kernel(storage, false, false, |_, k| {
            k.seq += 1;
            let seq_now = k.seq;
            let pending = std::mem::take(&mut k.pending_edit_drifts);
            let mut out = Vec::new();
            for alert in pending {
                let entry = k
                    .labile_anchors
                    .entry(alert.decision_id.clone())
                    .or_insert_with(|| LabileRecord {
                        file_path: alert.file_path.clone(),
                        observed_at_seq: seq_now,
                        alerted: false,
                    });
                if !entry.alerted {
                    entry.alerted = true;
                    if !k.pending_anchor_alerts.iter().any(|p| {
                        p.decision_id == alert.decision_id && p.file_path == alert.file_path
                    }) {
                        k.pending_anchor_alerts.push(alert.clone());
                    }
                    out.push(alert);
                }
            }
            out
        });
    for alert in &promoted {
        crate::circuit_index::mark_zset_delta(storage, &alert.decision_id, -1);
    }
    promoted
}

/// Format fresh out-of-band Anchor Watch disk drift alerts as concise Reflex ledger notices.
pub fn anchor_watch_lines(storage: &Storage, touched_file: Option<&str>) -> Vec<String> {
    let _ = sweep_anchor_watch_internal(storage, touched_file, true);
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let Some(k) = reg.get_mut(storage.data_dir()) else {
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

/// Mint an offline-attenuable HMAC-BLAKE3 `SubagentPassport` + fork `branch:<agent>`.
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

    let allow_tools: BTreeSet<String> = jstr_vec(tool_input, "allow_tools").into_iter().collect();
    if !allow_tools.is_empty() {
        passport = passport.attenuate(Caveat::AllowTools(allow_tools));
    }
    let allow_prefixes: BTreeSet<String> = jstr_vec(tool_input, "allow_path_prefixes")
        .into_iter()
        .map(|s| s.replace('\\', "/"))
        .collect();
    if !allow_prefixes.is_empty() {
        passport = passport.attenuate(Caveat::AllowPathPrefixes(allow_prefixes));
    }
    let ns = jstr(tool_input, "allow_namespace");
    if !ns.is_empty() {
        passport = passport.attenuate(Caveat::AllowNamespacePrefix(ns.to_string()));
    }
    let role_low = ["role", "subagent_type", "agent_type", "subagentType"]
        .into_iter()
        .find_map(|k| tool_input.get(k).and_then(Value::as_str))
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let explicit_readonly_bool = matches!(
        tool_input
            .get("read_only")
            .or_else(|| tool_input.get("readonly")),
        Some(Value::Bool(true))
    );
    if explicit_readonly_bool
        || matches!(
            role_low.as_str(),
            "explore"
                | "plan"
                | "research"
                | "researcher"
                | "read-only"
                | "readonly"
                | "auditor"
                | "examiner"
        )
    {
        passport = passport.attenuate(Caveat::ReadOnly);
    }
    let ttl_secs = tool_input
        .get("ttl_secs")
        .and_then(Value::as_u64)
        .unwrap_or(4 * 3600);
    let exp = Utc::now()
        .timestamp_millis()
        .max(0)
        .cast_unsigned()
        .saturating_add(ttl_secs.saturating_mul(1000));
    passport = passport.attenuate(Caveat::ExpiresAtMs(exp));

    let branch_name = format!("branch:{child_agent}");
    with_kernel(storage, false, false, |dir, k| {
        if !parent_session.is_empty() {
            k.passports
                .insert(format!("{parent_session}::{child_agent}"), passport.clone());
        }
        k.passports
            .insert(child_agent.to_string(), passport.clone());
        k.subagent_produced
            .entry(child_agent.to_string())
            .or_default();
        k.branch_dag.fork("main", &branch_name);
        k.vector_clock.tick(child_agent);
        persist_runtime_locked(dir, k);
        k.runtime_mtime = std::fs::metadata(kernel_runtime_path(dir))
            .and_then(|m| m.modified())
            .ok();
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
            crate::dashboard::state::emit_udp_telemetry_nonblocking(dir, &frame);
        }
    });

    (passport, branch_name)
}

/// Cryptographically enforce `SubagentPassport` on every `PreToolUse` or MCP dispatch from a subagent.
pub fn verify_subagent_tool(
    storage: &Storage,
    child_agent: &str,
    tool_name: &str,
    target_path: Option<&str>,
    namespace: Option<&str>,
    is_mutation: bool,
) -> Result<(), String> {
    verify_subagent_tool_ext(
        storage,
        "",
        child_agent,
        None,
        tool_name,
        target_path,
        &[],
        None,
        namespace,
        is_mutation,
    )
}

/// Extended `SubagentPassport` verifier supporting `VESTIGE_PASSPORT` cross-process tokens,
/// `(parent_session, child_agent)` isolation, `cwd` + symlink canonicalization, and all touched paths.
#[allow(
    clippy::too_many_arguments,
    reason = "internal capability verification entry point carries full session, token, path, and mutation context"
)]
pub fn verify_subagent_tool_ext(
    storage: &Storage,
    parent_session: &str,
    child_agent: &str,
    passport_token: Option<&str>,
    tool_name: &str,
    target_path: Option<&str>,
    extra_paths: &[String],
    cwd: Option<&Path>,
    namespace: Option<&str>,
    is_mutation: bool,
) -> Result<(), String> {
    let secret = store_root_secret(storage);
    let passport = if let Some(tok) = passport_token.filter(|s| !s.trim().is_empty()) {
        let decoded = SubagentPassport::decode_token(tok)
            .map_err(|code| format!("SubagentPassport token rejected fail-closed: {code}"))?;
        if !child_agent.is_empty() && decoded.child_agent_id != child_agent {
            return Err(format!(
                "SubagentPassport child_agent mismatch: token minted for `{}` cannot authorize `{child_agent}`.",
                decoded.child_agent_id
            ));
        }
        decoded
    } else {
        if child_agent.is_empty() {
            if std::env::var("VESTIGE_REQUIRE_PASSPORT").ok().as_deref() == Some("1") {
                return Err(
                    "Subagent execution denied: VESTIGE_REQUIRE_PASSPORT=1 requires a valid SubagentPassport."
                        .into(),
                );
            }
            return Ok(());
        }
        let found = with_kernel(storage, false, false, |_, k| {
            if parent_session.is_empty() {
                k.passports.get(child_agent).cloned()
            } else {
                k.passports
                    .get(&format!("{parent_session}::{child_agent}"))
                    .cloned()
                    .or_else(|| {
                        k.passports
                            .get(child_agent)
                            .filter(|p| {
                                p.parent_session_id.is_empty()
                                    || p.parent_session_id == parent_session
                            })
                            .cloned()
                    })
            }
        });
        found.ok_or_else(|| {
            format!(
                "Unregistered subagent `{child_agent}` denied fail-closed: no active SubagentPassport."
            )
        })?
    };

    let ctx = CapabilityContext {
        tool_name: tool_name.to_string(),
        target_path: target_path.map(|s| s.replace('\\', "/")),
        p2p_namespace: namespace.map(str::to_string),
        now_ms: Utc::now().timestamp_millis().max(0).cast_unsigned(),
        is_mutation,
    };
    let agent_label = if child_agent.is_empty() {
        passport.child_agent_id.as_str()
    } else {
        child_agent
    };
    passport
        .verify_with_revocation(storage.data_dir(), &secret, &ctx, cwd, extra_paths)
        .map_err(|code| {
            let mut itc = [0u8; 32];
            let _ = vestige_telemetry::copy_truncated_utf8(agent_label.as_bytes(), &mut itc);
            let payload = vestige_telemetry::PassportLifecyclePayload {
                lifecycle_kind: vestige_telemetry::PassportEventKind::Quarantine as u8,
                _pad: [0; 3],
                status_code: 1,
                branch_id: vestige_telemetry::fnv1a_64(agent_label.as_bytes()),
                parent_branch_id: vestige_telemetry::fnv1a_64(b"main"),
                itc_pair_bytes: itc,
            };
            let frame = vestige_telemetry::TelemetryFrame::from_passport_lifecycle(
                0,
                crate::dashboard::state::AppState::now_us(),
                &payload,
            );
            crate::dashboard::state::emit_udp_telemetry_nonblocking(storage.data_dir(), &frame);
            format!(
                "SubagentPassport `{}` denied `{tool_name}` for agent `{agent_label}`: {code}",
                passport.passport_id
            )
        })
}

/// Record a speculative memory ID produced by a subagent onto its `CognitiveBranchDag` branch.
pub fn stage_subagent_write(storage: &Storage, child_agent: &str, mem_id: &str) {
    if child_agent.is_empty() || mem_id.is_empty() {
        return;
    }
    with_kernel(storage, false, true, |_, k| {
        k.branch_dag
            .append(&format!("branch:{child_agent}"), mem_id.to_string());
        k.subagent_produced
            .entry(child_agent.to_string())
            .or_default()
            .push(mem_id.to_string());
        k.vector_clock.tick(child_agent);
    });
}

/// Fold a finishing subagent's signed child trail and execute `guarded_merge` on `SubagentStop`.
pub fn fold_subagent_stop(storage: &Storage, child_agent: &str) -> Option<SubagentFoldReport> {
    if child_agent.is_empty() {
        return None;
    }
    let (passport, trail_edges, branch_merged, merged_count, merge_error, quarantined_handles, vc) =
        with_kernel(storage, false, false, |dir, k| {
            let passport = k.passports.get(child_agent)?.clone();
            let produced = k
                .subagent_produced
                .get(child_agent)
                .cloned()
                .unwrap_or_default(); // SILENT-OK: an agent with no writes has an empty list
            let quarantined: Vec<String> = produced
                .iter()
                .filter_map(|x| x.strip_prefix("UNVERIFIED:").map(str::to_string))
                .collect();
            let trail_edges = fold_child_trail(&passport, &produced);
            let branch_name = format!("branch:{child_agent}");
            let (merged, count, err) =
                match k
                    .branch_dag
                    .guarded_merge(&branch_name, "main", "UNVERIFIED:")
                {
                    Ok(n) => {
                        k.passports.remove(child_agent);
                        if !passport.parent_session_id.is_empty() {
                            k.passports
                                .remove(&format!("{}::{child_agent}", passport.parent_session_id));
                        }
                        k.subagent_produced.remove(child_agent);
                        (true, n, None)
                    }
                    Err(e) => (false, 0, Some(e.to_string())),
                };
            k.vector_clock.tick("main");
            persist_runtime_locked(dir, k);
            Some((
                passport,
                trail_edges,
                merged,
                count,
                err,
                quarantined,
                k.vector_clock.clone(),
            ))
        })?;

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
    } else {
        for qid in &quarantined_handles {
            let _ = storage.demote_memory(qid);
        }
    }
    {
        let branch_name = format!("branch:{child_agent}");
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
        crate::dashboard::state::emit_udp_telemetry_nonblocking(storage.data_dir(), &frame);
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

/// Compute exact active agent/session targets holding a superseded memory ID.
pub fn compute_correction_ripple(
    retired_id: &str,
    manifests: &BTreeMap<String, BTreeSet<String>>,
) -> Vec<String> {
    correction_ripple_targets(retired_id, manifests)
}

/// Prefrontal Counterfactual Blast-Radius Simulator.
pub fn simulate_edit_blast_radius(
    storage: &Storage,
    target_file: &str,
    cwd: Option<&Path>,
) -> BlastRadiusReport {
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
    let (mut ef, mut ep, mut nf) = (0u64, 0u64, 0u64);

    let cwd_str = cwd.and_then(|p| p.to_str()).unwrap_or("");
    let has_dir_sep = norm.contains('/');
    let mut eval_node = |id: &String, tags: &[String], _node_type: &str, _content: &str| {
        if retired.contains(id) {
            return;
        }
        if !cwd_str.is_empty() && !crate::tools::reflex::repo_tag_matches_cwd(tags, cwd_str) {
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
                || (!has_dir_sep && specific_leaf && t_norm.ends_with(&suffix_leaf))
        });

        let is_failure = has_episode_failure_tag(tags);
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
            if rec.is_live() && rec.superseded_by.is_none() {
                eval_node(&rec.id, &rec.tags, &rec.node_type, &rec.content);
            }
        }
    })
    .is_none()
    {
        for node in &storage.get_all_nodes(i32::MAX, 0).unwrap_or_default() {
            eval_node(&node.id, &node.tags, &node.node_type, &node.content);
        }
    }

    let ochiai_risk_score = if ef == 0 {
        0.0
    } else {
        ochiai_failure_spectrum(ef, nf.min(64), ep)
    };
    let required_witnesses: Vec<String> = crate::tools::reflex::config_for(storage.data_dir(), cwd)
        .commands
        .into_iter()
        .take(4)
        .collect();

    anchored_memories.truncate(32);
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
                "prior_failures=[{}] (ochiai={ochiai_risk_score:.2})",
                historical_failures.join(", ")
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

fn pole_summary_for_stop(
    storage: &Storage,
    id: &str,
    default_concern: &str,
    default_scope: &str,
    include_pinned: bool,
) -> (String, String) {
    storage.get_node(id).ok().flatten().map_or_else(
        || (default_concern.to_string(), default_scope.to_string()),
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
                .find(|t| {
                    t.starts_with("file:")
                        || t.starts_with("slot:")
                        || (include_pinned && *t == "pinned")
                })
                .cloned()
                .unwrap_or_else(|| default_scope.to_string());
            (snippet, sc)
        },
    )
}

/// Output Operator (`Stop` / `SubagentStop` Post-Generation Verification Gate).
pub fn audit_stop_output<S: std::hash::BuildHasher>(
    storage: &Storage,
    draft_answer: &str,
    held_ids: &HashSet<String, S>,
    edited_files: &[String],
    passed_gates: &[String],
    last_prompt: &str,
) -> Vec<String> {
    let mut reasons = Vec::new();
    let retired: BTreeSet<String> = match storage.superseded_node_ids() {
        Ok(ids) => ids.into_iter().collect(),
        Err(err) => {
            reasons.push(format!(
                "Output Operator warning [STORAGE-DEGRADED]: failed to load superseded_node_ids ({err}); overruling audit incomplete."
            ));
            BTreeSet::new()
        }
    };

    for (held_id, partner_id) in collect_active_conflict_holds(storage, &retired) {
        let (concern_a, scope_a) = pole_summary_for_stop(
            storage,
            &held_id,
            "unverified challenger slot mutation",
            "challenger scope",
            false,
        );
        let (concern_b, scope_b) = pole_summary_for_stop(
            storage,
            &partner_id,
            "existing authoritative slot invariant",
            "authoritative scope",
            true,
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

    let mut overruled = retired;
    overruled.extend(labile_memory_ids(storage));

    let prompt_terms = crate::circuit_index::tokenize_query_terms(last_prompt);
    let premises_covered = !held_ids.is_empty()
        && !prompt_terms.is_empty()
        && held_ids.iter().any(|id| {
            storage.get_node(id).ok().flatten().is_some_and(|n| {
                let low = n.content.to_ascii_lowercase();
                prompt_terms.iter().any(|t| low.contains(t))
            })
        });

    let contains_token_bounded = |haystack: &str, needle: &str| -> bool {
        if needle.is_empty() {
            return false;
        }
        let is_handle_byte = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-');
        let h_bytes = haystack.as_bytes();
        let n_len = needle.len();
        for (idx, _) in haystack.match_indices(needle) {
            let left_ok = idx == 0 || !h_bytes.get(idx - 1).copied().is_some_and(is_handle_byte);
            let right_ok = !h_bytes
                .get(idx + n_len)
                .copied()
                .is_some_and(is_handle_byte);
            if left_ok && right_ok {
                return true;
            }
        }
        false
    };

    let _ = premises_covered;
    match verify_post_generation(draft_answer, false, &overruled) {
        ReflexPostVerdict::Valid | ReflexPostVerdict::FalseAbstentionRejected => {}
        ReflexPostVerdict::OverruledCitationRejected(id) => {
            if contains_token_bounded(draft_answer, &id) {
                reasons.push(format!(
                    "Output Operator blocked: cited overruled/labile memory {id} as active truth."
                ));
            }
        }
    }

    let low = draft_answer.to_ascii_lowercase();
    let has_affirmative_pass_claim = |text: &str, phrase: &str| -> bool {
        for (pos, _) in text.match_indices(phrase) {
            let window_start = text.floor_char_boundary(pos.saturating_sub(36));
            let prefix = text.get(window_start..pos).unwrap_or("");
            let clause = prefix
                .rsplit(['.', '!', '?', ';', '\n'])
                .next()
                .unwrap_or(prefix);
            let negated = [
                "not ", "n't ", "no ", "never ", "without ", "whether ", "if ", "check ",
                "checked ", "verify ", "until ", "before ",
            ]
            .iter()
            .any(|neg| clause.contains(neg));
            if !negated {
                return true;
            }
        }
        false
    };
    let claims_verified_pass = [
        "all tests pass",
        "tests passed",
        "cargo test passed",
        "clippy clean",
        "0 warnings",
        "verified passing",
    ]
    .iter()
    .any(|p| has_affirmative_pass_claim(&low, p));
    if !edited_files.is_empty()
        && claims_verified_pass
        && passed_gates.is_empty()
        && let Err(code) = verify_completion_claim("tests completed and fixed", None)
    {
        reasons.push(format!(
            "Output Operator blocked ({code}): claimed passing tests after editing [{}] with zero passing witness gates this turn.",
            edited_files.join(", ")
        ));
    }

    let mut forbid_phrases = Vec::new();
    for id in held_ids.iter().take(24) {
        match storage.get_node(id) {
            Ok(Some(node)) => {
                for tag in &node.tags {
                    if let Some(phrase) = tag.strip_prefix("forbid:")
                        && !phrase.trim().is_empty()
                    {
                        forbid_phrases.push((node.id.clone(), phrase.trim().to_string()));
                    }
                }
            }
            Ok(None) => {}
            Err(err) => {
                reasons.push(format!(
                    "Output Operator warning [STORAGE-DEGRADED]: failed to load forbid-rule memory {id} ({err})."
                ));
            }
        }
    }
    if !forbid_phrases.is_empty() {
        let verdict = check_claim_against_memories(draft_answer, &[], &forbid_phrases);
        if verdict.verdict == vestige_hook::passport::GuardVerdictKind::Contradicted {
            let prefix = verdict
                .receipt_blake3
                .get(..16)
                .unwrap_or(&verdict.receipt_blake3);
            reasons.push(format!(
                "Output Operator blocked: output violated pinned forbid rule(s) [{}] (receipt {prefix}).",
                verdict.cited_memories.join(", "),
            ));
        }
    }

    reasons
}

/// Prospective Memory Live Push Queue (bridging Autopilot timer -> Reflex hooks).
pub fn push_due_intentions(storage: &Storage, due_items: &[(String, String)]) {
    if due_items.is_empty() {
        return;
    }
    let dir = storage.data_dir().to_path_buf();
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let k = reg.entry(dir).or_default();
    for (id, summary) in due_items {
        if k.announced_due.insert(id.clone()) {
            k.due_intentions.push((id.clone(), summary.clone()));
        }
    }
}

/// Drain pending due intentions on the very next `UserPromptSubmit` or `PreToolUse` hook firing.
pub fn drain_due_intention_lines(storage: &Storage) -> Vec<String> {
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let Some(k) = reg.get_mut(storage.data_dir()) else {
        return Vec::new();
    };
    std::mem::take(&mut k.due_intentions)
        .into_iter()
        .take(4)
        .map(|(id, summary)| format!("Prospective Trigger due ({id}): {summary}"))
        .collect()
}

/// Sleep Compiler — Galois Lattice FCA + Ochiai Failure Spectrum + Titration (`k >= 3`).
pub fn induce_standing_laws(
    storage: &Storage,
    scope: &str,
    persist_proposals: bool,
) -> Result<Vec<InducedLawProposal>, String> {
    let nodes = storage
        .get_all_nodes_in_scope(scope, i32::MAX, 0)
        .map_err(|e| e.to_string())?;
    let retired = storage.superseded_node_ids().map_err(|e| e.to_string())?;

    let mut failure_objects: Vec<(String, BTreeSet<String>)> = Vec::new();
    let mut all_attr_pass_counts: HashMap<String, u64> = HashMap::new();
    let mut attr_witnesses: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for node in &nodes {
        if retired.contains(&node.id) {
            continue;
        }
        let attrs: BTreeSet<String> = node
            .tags
            .iter()
            .filter(|t| {
                ["rule:", "file:", "tool:", "slot:", "op-"]
                    .iter()
                    .any(|p| t.starts_with(p))
            })
            .cloned()
            .collect();
        if has_episode_failure_tag(&node.tags) && !attrs.is_empty() {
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

    let total_failures = u64::try_from(failure_objects.len()).unwrap_or(u64::MAX);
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
        let ef = u64::try_from(witnesses.len()).unwrap_or(u64::MAX);
        let ep = all_attr_pass_counts.get(seed_attr).copied().unwrap_or(0);
        let ochiai = ochiai_failure_spectrum(ef, total_failures.saturating_sub(ef), ep);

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
        let short_hash = proof_blake3.get(..12).unwrap_or(&proof_blake3);
        let law_key = format!("law-proposal:{short_hash}");
        let title = format!(
            "Candidate Standing Law [{law_key}]: {} recurring failure episodes share invariant signature [{}] (Ochiai {ochiai:.2})",
            witnesses.len(),
            closure.join(" & "),
        );

        let mut saved_proposal_id = None;
        let mut crystallized_rules_count = 0usize;
        let synthesized_rule = synthesize_galperin_standing_rule(storage, &closure, witnesses);
        if persist_proposals {
            if let Some(existing) = nodes
                .iter()
                .find(|n| n.tags.iter().any(|t| t == &law_key))
                .map(|n| n.id.clone())
            {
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
                    valid_from: Some(Utc::now()),
                    ..Default::default()
                };
                if let Ok(created) = storage.ingest_in_scope_with_secret_policy(
                    input,
                    scope,
                    SecretPolicy::default(),
                ) {
                    for w in witnesses.iter().take(8) {
                        let _ = storage.save_connection(&make_edge(
                            &created.id,
                            w,
                            "derived_from",
                            0.9,
                        ));
                    }
                    saved_proposal_id = Some(created.id);
                }
            }
            if titration.promoted
                && let (Some(prop_id), Some(rule_line)) = (&saved_proposal_id, &synthesized_rule)
                && let Ok(compiled_rules) = vestige_hook::rules::upsert_memory_rules(
                    storage.data_dir(),
                    prop_id,
                    rule_line,
                    "pattern",
                    &[
                        "standing-rule".to_string(),
                        "pinned".to_string(),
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

fn synthesize_galperin_standing_rule(
    storage: &Storage,
    closure: &[String],
    witnesses: &[String],
) -> Option<String> {
    use vestige_core::cognitive::v11_activity::{GalperinObaCard, ObaStage};
    const GALPERIN_PROMOTE_THRESHOLD: u32 = 3;

    let distinct_verifications = |rule_key: &str| -> usize {
        with_kernel(storage, false, true, |_, k| {
            let entry = k
                .galperin_verifications
                .entry(rule_key.to_string())
                .or_default();
            for wid in witnesses {
                entry.insert(wid.clone());
            }
            entry.len()
        })
    };

    for attr in closure {
        if let Some(tok) = attr.strip_prefix("forbid:")
            && !tok.trim().is_empty()
        {
            let key = format!("forbid:{}", tok.trim());
            let verified_count = distinct_verifications(&key);
            let mut card = GalperinObaCard::new(key, GALPERIN_PROMOTE_THRESHOLD);
            let mut stage = card.stage;
            for _ in 0..verified_count {
                stage = card.record_verification(true);
            }
            if stage == ObaStage::AbbreviatedO1Rule {
                return Some(format!("RULE: forbid {}", tok.trim()));
            }
        }
    }
    None
}

/// Organ 2 (Matzinger Danger Model): Two-Signal Immune Co-Stimulation (`V11-04`).
pub fn evaluate_danger_costimulation(
    storage: &Storage,
    target_file: &str,
    cwd: Option<&Path>,
    has_open_danger_signal: bool,
) -> Option<String> {
    use vestige_core::cognitive::v11_activity::{DangerCoStimulator, DangerSignals};
    if !has_open_danger_signal {
        return None;
    }
    let blast = simulate_edit_blast_radius(storage, target_file, cwd);
    let retired: BTreeSet<String> = match storage.superseded_node_ids() {
        Ok(ids) => ids.into_iter().collect(),
        Err(err) => {
            tracing::error!(error = %err, "evaluate_danger_costimulation failed to load superseded_node_ids");
            BTreeSet::new()
        }
    };
    let conflict_holds = collect_active_conflict_holds(storage, &retired);
    let anchored_conflicts: Vec<String> = blast
        .anchored_memories
        .iter()
        .filter(|id| conflict_holds.iter().any(|(a, b)| a == *id || b == *id))
        .cloned()
        .collect();
    let verdict = DangerCoStimulator::evaluate(
        has_open_danger_signal,
        &DangerSignals {
            assertion_drop: false,
            labile_drift_count: blast.labile_drifted_memories.len(),
            sensitive_path_touched: false,
            unclosed_failure_burst: anchored_conflicts.len(),
        },
    );
    if !verdict.revoked {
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
        "Vestige Immune Co-Stimulation [MATZINGER-DANGER V11-04 damp={}]: mutating `{target_file}` while active failure/quarantine danger co-occurs with unstable tissue signals ({}) is blocked. Run `causal_walk(action=\"fence\", ...)` on `{target_file}` first.",
        verdict.damp_score,
        signals.join("; ")
    ))
}

/// Evaluates the deterministic V9 through V13 cognitive governor suite for kernel gate dispatch.
#[must_use]
pub fn evaluate_cognitive_governors(
    input: &vestige_core::cognitive::CognitiveSuiteInput,
) -> vestige_core::cognitive::CognitiveGovernanceReport {
    vestige_core::cognitive::evaluate_cognitive_suite(input)
}

/// Deterministic Gendlin Focusing inventory & EXP 1-7 structural audit.
pub fn build_focusing_inventory(
    storage: &Storage,
    scope: Option<&str>,
    titration_cap: usize,
) -> Result<Value, String> {
    use vestige_core::focusing::{
        ConcernKind, FOCUSING_CLAIM_BOUNDARY, FOCUSING_PROTOCOL_VERSION, SpaceCandidate,
        StructuralProcessEvidence, assess_exp_stage, clear_a_space,
    };

    let nodes = match scope.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => storage
            .get_all_nodes_in_scope(s, i32::MAX, 0)
            .map_err(|e| e.to_string())?,
        None => storage
            .get_all_nodes(i32::MAX, 0)
            .map_err(|e| e.to_string())?,
    };
    let retired = storage.superseded_node_ids().map_err(|e| e.to_string())?;

    let (labile_ids, conflict_hold_partners, untangled_pairs, active_focusing_processes) =
        with_kernel(storage, true, false, |_, k| {
            let procs: BTreeMap<String, _> = k
                .focusing_processes
                .iter()
                .filter_map(|(key, proc)| {
                    unscope_process_key(scope, key)
                        .map(|clean_k| (clean_k.to_string(), proc.summary()))
                })
                .collect();
            (
                k.labile_anchors
                    .keys()
                    .cloned()
                    .collect::<HashSet<String>>(),
                k.conflict_holds.clone(),
                k.untangled_pairs.clone(),
                procs,
            )
        });

    let edge_index = storage.get_all_connections().ok().map(build_edge_index);

    let mut fail_sig_counts: BTreeMap<String, u32> = BTreeMap::new();
    let mut latest_closed_fail_sig: BTreeMap<String, DateTime<Utc>> = BTreeMap::new();
    let mut closed_ids = HashSet::new();
    let mut non_tangle_ids = HashSet::new();
    let mut reopened_fix_ids = HashSet::new();
    let mut live_ids = HashSet::new();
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
        let is_closed = is_node_closed(&node.id, &edges);
        let is_reopened_failure = edges
            .iter()
            .any(|e| e.source_id == node.id && e.link_type == "reopened");
        let is_failure = is_reopened_failure || has_tangle_failure_tag(&node.tags);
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

    for (node, edges, _, _, _) in &live_nodes {
        for e in edges {
            if e.source_id == node.id && e.link_type == "reopened" && e.target_id != node.id {
                reopened_fix_ids.insert(e.target_id.clone());
            }
        }
    }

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
                .any(|t| matches!(t.as_str(), "OVERDUE" | "operator-stop" | "enforcement-gap"))
    });

    let scoped_query = scope.map(str::trim).filter(|s| !s.is_empty());
    let is_partner_live = |self_id: &str, other: &str| -> bool {
        !retired.contains(other)
            && !closed_ids.contains(other)
            && !untangled_pairs.contains(&canonical_pair(self_id, other))
            && if scoped_query.is_some() {
                live_ids.contains(other)
            } else {
                live_ids.contains(other) || storage.get_node(other).ok().flatten().is_some()
            }
    };

    live_nodes.sort_by(|a, b| {
        let priority = |(n, edges, closed, is_fail, _): &(
            KnowledgeNode,
            Vec<ConnectionRecord>,
            bool,
            bool,
            bool,
        )|
         -> u8 {
            let has_live_tension_edge = edges.iter().any(|e| {
                edge_tension_partner(&n.id, e, &non_tangle_ids)
                    .is_some_and(|other| is_partner_live(&n.id, other))
            });
            let is_active_stoppage = (*is_fail && !*closed)
                || labile_ids.contains(&n.id)
                || reopened_fix_ids.contains(&n.id)
                || conflict_hold_partners.get(&n.id).is_some_and(|partners| {
                    partners.iter().any(|other| is_partner_live(&n.id, other))
                })
                || (!*closed
                    && (has_live_tension_edge
                        || n.node_type == "hypothesis"
                        || n.tags.iter().any(|t| {
                            t == "hold-conflict"
                                || t == "ghostlink-hypothesis"
                                || t.strip_prefix("conflict:").is_some_and(|other| {
                                    other.is_empty() || is_partner_live(&n.id, other)
                                })
                        })));
            if is_active_stoppage {
                return 0;
            }
            let is_closure_claim = n.node_type == "decision" || n.node_type == "rule";
            let has_verified_receipt = *closed
                || has_verified_receipt_tag(&n.tags)
                || edges.iter().any(|e| {
                    (e.target_id == n.id
                        && (e.link_type == "closed_by" || e.link_type == "evidence_of"))
                        || (e.source_id == n.id && e.link_type == "closes")
                });
            if is_closure_claim && !has_verified_receipt {
                1
            } else if *closed {
                3
            } else {
                2
            }
        };
        priority(a)
            .cmp(&priority(b))
            .then_with(|| b.0.created_at.cmp(&a.0.created_at))
            .then_with(|| b.0.id.cmp(&a.0.id))
    });

    let mut space_candidates: Vec<SpaceCandidate> = Vec::new();
    let mut seen_stopped_fail_sigs: BTreeMap<String, usize> = BTreeMap::new();
    let mut stage_counts: BTreeMap<String, usize> = BTreeMap::new();
    let (
        mut premature_closure_count,
        mut structure_bound_loop_count,
        mut enforcement_gap_count,
        mut focusing_alpha_count,
        mut audited_records,
    ) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut deepening_queue: Vec<Value> = Vec::new();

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
                    .find(|other| is_partner_live(&node.id, other))
                    .cloned()
            })
            .or_else(|| {
                edges.iter().find_map(|e| {
                    edge_tension_partner(&node.id, e, &non_tangle_ids)
                        .filter(|p| is_partner_live(&node.id, p))
                        .map(str::to_string)
                })
            });
        let is_tangle = contradiction_partner.is_some()
            || node.tags.iter().any(|t| {
                t == "hold-conflict"
                    || t.strip_prefix("conflict:")
                        .is_some_and(|other| other.is_empty() || is_partner_live(&node.id, other))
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
            if let Some(sig) = node.tags.iter().find(|t| t.starts_with("fail-")).cloned()
                && let Some(&existing_idx) = seen_stopped_fail_sigs.get(&sig)
            {
                if let Some(existing) = space_candidates.get_mut(existing_idx) {
                    existing.repeat_count = existing.repeat_count.max(repeat_count);
                    existing.anchors.extend(anchors);
                }
            } else {
                if let Some(sig) = node.tags.iter().find(|t| t.starts_with("fail-")).cloned() {
                    seen_stopped_fail_sigs.insert(sig, space_candidates.len());
                }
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
                matches!(
                    t.as_str(),
                    "law-proposal" | "dream-compiled" | "focusing-explication"
                )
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
            let closes_a_stoppage = edges.iter().any(|e| {
                (e.target_id == node.id && e.link_type == "closed_by")
                    || (e.source_id == node.id && e.link_type == "closes")
            });
            let incoming_witness_evidence = edges
                .iter()
                .any(|e| e.target_id == node.id && e.link_type == "evidence_of");
            let has_receipt = !((*is_failure && !*is_closed) || closed_by_reopened_fix)
                && (has_verified_receipt_tag(&node.tags)
                    || closes_a_stoppage
                    || *is_closed
                    || incoming_witness_evidence
                    || (is_generalized_pattern
                        && edges
                            .iter()
                            .filter(|e| e.source_id == node.id && e.link_type == "derived_from")
                            .count()
                            >= 3));
            let supporting_facets = edges
                .iter()
                .filter(|e| {
                    (e.source_id == node.id
                        && matches!(
                            e.link_type.as_str(),
                            "derived_from" | "closes" | "supersedes" | "closed_by"
                        ))
                        || (e.target_id == node.id
                            && matches!(
                                e.link_type.as_str(),
                                "evidence_of" | "closes" | "closed_by"
                            ))
                })
                .count();
            let has_causal_crux_link = edges.iter().any(|e| {
                (e.source_id == node.id
                    && matches!(
                        e.link_type.as_str(),
                        "closes" | "derived_from" | "supersedes" | "closed_by"
                    ))
                    || (e.target_id == node.id
                        && matches!(e.link_type.as_str(), "closes" | "closed_by"))
            });
            let closure_claimed =
                node.node_type == "decision" || node.node_type == "rule" || is_generalized_pattern;

            let assessment = assess_exp_stage(&StructuralProcessEvidence {
                handle: Some(node.id.clone()),
                anchored_handles_count: anchors_len.saturating_add(supporting_facets),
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
                audit_verdict_ignored: has_overdue_stop_debt && closure_claimed && !has_receipt,
                closure_claimed,
            });

            *stage_counts
                .entry(assessment.stage.as_str().to_string())
                .or_insert(0) += 1;
            premature_closure_count += usize::from(assessment.premature_closure_risk);
            structure_bound_loop_count += usize::from(assessment.structure_bound_loop);
            enforcement_gap_count += usize::from(assessment.enforcement_gap_risk);
            focusing_alpha_count += usize::from(assessment.focusing_alpha_present);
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

    Ok(json!({
        "view": "focusing",
        "protocol": FOCUSING_PROTOCOL_VERSION,
        "scope": scope,
        "clearingSpace": clear_a_space(&space_candidates, titration_cap),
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
pub mod autopilot {
    use std::collections::{BTreeMap, HashSet};
    use std::future::Future;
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

    fn spawn_supervised<F, Fut>(label: &'static str, mut make_fut: F)
    where
        F: FnMut() -> Fut + Send + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        tokio::spawn(async move {
            loop {
                match tokio::spawn(make_fut()).await {
                    Ok(()) => {
                        info!("Autopilot {label} exited cleanly");
                        break;
                    }
                    Err(e) if e.is_panic() => {
                        warn!(
                            error = ?e,
                            backoff_secs = SUPERVISOR_RESTART_BACKOFF_SECS,
                            "Autopilot {label} panicked — supervisor restarting"
                        );
                        tokio::time::sleep(Duration::from_secs(SUPERVISOR_RESTART_BACKOFF_SECS))
                            .await;
                    }
                    Err(e) => {
                        warn!(error = ?e, "Autopilot {label} join error — exiting");
                        break;
                    }
                }
            }
        });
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
            let sto = storage.clone();
            let etx = event_tx.clone();
            spawn_supervised("event subscriber", move || {
                run_event_subscriber(etx.subscribe(), cognitive.clone(), sto.clone(), etx.clone())
            });
        }
        spawn_supervised("prospective poller", move || {
            run_prospective_poller(storage.clone(), event_tx.clone())
        });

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
        let mut sweep_state = ConsolidationSweepState {
            last_fired: None,
            in_flight: None,
        };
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
                let activated_ids: Vec<String> = cog
                    .activation_network
                    .activate(&id, 0.3)
                    .into_iter()
                    .map(|hit| hit.memory_id)
                    .collect();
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
                memory_id: Some(mid),
                composite_score,
                ..
            } if composite_score > AUTO_PROMOTE_THRESHOLD => match storage.promote_memory(&mid) {
                Ok(node) => {
                    info!(memory_id = %mid, composite_score, new_retention = node.retention_strength, "Autopilot: auto-promoted high-composite memory");
                    let _ = event_tx.send(VestigeEvent::MemoryPromoted {
                        id: node.id,
                        new_retention: node.retention_strength,
                        timestamp: Utc::now(),
                    });
                }
                Err(e) => warn!(memory_id = %mid, error = %e, "Autopilot: auto-promote failed"),
            },
            VestigeEvent::Heartbeat { memory_count, .. } => {
                if memory_count <= DUPLICATES_THRESHOLD || sweep_state.is_running() {
                    return;
                }
                let now = Instant::now();
                if !sweep_state.last_fired.is_none_or(|t| {
                    now.duration_since(t).as_secs() >= DUPLICATES_SWEEP_COOLDOWN_SECS
                }) {
                    return;
                }
                sweep_state.last_fired = Some(now);
                let storage = storage.clone();
                sweep_state.in_flight = Some(tokio::spawn(async move {
                    let drifted = super::sweep_anchor_watch(storage.as_ref(), None);
                    if !drifted.is_empty() {
                        info!(
                            drifted_count = drifted.len(),
                            "Autopilot: Anchor Watch detected drifted code memories"
                        );
                    }
                    let _ = super::induce_standing_laws(storage.as_ref(), "user", false);
                    if crate::tools::backfill::autofire_enabled() {
                        match storage.run_consolidation() {
                            Ok(res) => debug!(
                                nodes_processed = res.nodes_processed,
                                decay_applied = res.decay_applied,
                                "Autopilot: Heartbeat ran Strata consolidation"
                            ),
                            Err(error) => debug!(%error, "Autopilot: Strata consolidation failed"),
                        }
                    }
                }));
            }
            VestigeEvent::ImportanceScored { .. }
            | VestigeEvent::MemoryUpdated { .. }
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
            let mut surfaced = Vec::new();
            if crate::strata_memory::is_strata_backend(storage.as_ref()) {
                match storage.get_active_intentions() {
                    Ok(intentions) => {
                        let mut due = Vec::new();
                        let mut due_push = Vec::new();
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
            activation: BTreeMap::new(),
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
