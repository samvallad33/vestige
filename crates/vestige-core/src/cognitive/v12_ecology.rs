//! Track 4 Neuro-Milieu, Biosemiotics & Differentiation (`V12-01` through `V12-07`):
//! Goldstein Milieu Shrinkage, Barker Behavior Setting Synomorphy, Uexkull Umwelt Sign
//! Extinguishment, Eleanor Gibson Distinctive Feature Differentiator, Werner Orthogenetic
//! Diff Auditor, Duncker Role Unfixer, and Bartlett Anomaly Pin.

use std::collections::{BTreeMap, BTreeSet};

/// Dynamic milieu shrinkage state under Catastrophic Reaction (`V12-01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MilieuState {
    /// True when cross-target error dispersion triggered Catastrophic Reaction.
    pub catastrophic_reaction: bool,
    /// When shrunk, strictly restricts editable paths to the causal root file.
    pub permitted_root_file: Option<String>,
    /// Distinct failing target count inside recent window.
    pub distinct_fail_targets: usize,
}

/// Kurt Goldstein Milieu Governor containing thrashing cascades (`V12-01`).
#[derive(Clone, Debug, Default)]
pub struct GoldsteinMilieuGovernor {
    recent_failed_targets: Vec<String>,
    shrunk_root: Option<String>,
}

impl GoldsteinMilieuGovernor {
    /// Creates an unconstrained nominal governor.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a failed target mutation; shrinks permitted milieu to `causal_root` once `>= 3` targets fail.
    pub fn record_failure(&mut self, failed_target: &str, causal_root: &str) -> MilieuState {
        self.recent_failed_targets.push(failed_target.to_string());
        if self.recent_failed_targets.len() > 8 {
            self.recent_failed_targets.remove(0);
        }
        let distinct: BTreeSet<&str> = self
            .recent_failed_targets
            .iter()
            .map(String::as_str)
            .collect();
        if distinct.len() >= 3 {
            self.shrunk_root = Some(causal_root.to_string());
        }
        self.status()
    }

    /// Restores full milieu scope only on verified clean passing witness.
    pub fn record_green_recovery(&mut self) -> MilieuState {
        self.recent_failed_targets.clear();
        self.shrunk_root = None;
        self.status()
    }

    /// Checks whether editing `target` is permitted inside the active milieu.
    #[must_use]
    pub fn permits_edit(&self, target: &str) -> bool {
        match &self.shrunk_root {
            None => true,
            Some(root) => root == target,
        }
    }

    /// Returns current milieu state summary.
    #[must_use]
    pub fn status(&self) -> MilieuState {
        let distinct: BTreeSet<&str> = self
            .recent_failed_targets
            .iter()
            .map(String::as_str)
            .collect();
        MilieuState {
            catastrophic_reaction: self.shrunk_root.is_some(),
            permitted_root_file: self.shrunk_root.clone(),
            distinct_fail_targets: distinct.len(),
        }
    }
}

/// Typed standing ecological behavior setting for canonical repo zones (`V12-02`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BehaviorZone {
    /// Enforcement hook binary / OP rules gate zone.
    SecurityGate,
    /// Retrieval benchmarks / frozen scoring zone.
    RetrievalBaseline,
    /// Schema / Strata log migrations.
    Migrations,
    /// Continuous integration workflows.
    CiWorkflows,
    /// General library / feature workspace code.
    GeneralCode,
}

/// Roger Barker Behavior Setting Synomorph enforcing zone programs and deviation vetoes (`V12-02`).
pub struct BehaviorSettingSynomorph;

impl BehaviorSettingSynomorph {
    /// Classifies canonical repo path prefix deterministically into its Behavior Zone.
    #[must_use]
    pub fn classify_path(path: &str) -> BehaviorZone {
        let replaced = path.replace('\\', "/");
        let mut norm = replaced.as_str();
        while let Some(rest) = norm.strip_prefix("./").or_else(|| norm.strip_prefix('/')) {
            norm = rest;
        }
        if norm.starts_with("crates/vestige-hook/") || norm.contains("native_gate.rs") {
            BehaviorZone::SecurityGate
        } else if norm.starts_with("crates/vestige-core/src/retrieval/")
            || norm.starts_with("benches/")
        {
            BehaviorZone::RetrievalBaseline
        } else if norm.contains("migrations/") || norm.contains("crates/strata/src/migrate/") {
            BehaviorZone::Migrations
        } else if norm.starts_with(".github/workflows/") {
            BehaviorZone::CiWorkflows
        } else {
            BehaviorZone::GeneralCode
        }
    }

    /// Returns `Err(veto_reason)` if proposed action deviates from zone standing program.
    pub fn verify_program(
        path: &str,
        had_pre_read: bool,
        has_harness_witness: bool,
    ) -> Result<BehaviorZone, &'static str> {
        let zone = Self::classify_path(path);
        match zone {
            BehaviorZone::SecurityGate | BehaviorZone::Migrations => {
                if !had_pre_read || !has_harness_witness {
                    return Err("synomorph_veto_missing_pre_read_or_witness");
                }
            }
            BehaviorZone::RetrievalBaseline => {
                if !has_harness_witness {
                    return Err("synomorph_veto_missing_benchmark_witness");
                }
            }
            BehaviorZone::CiWorkflows => {
                if !had_pre_read {
                    return Err("synomorph_veto_missing_workflow_inspection");
                }
            }
            BehaviorZone::GeneralCode => {}
        }
        Ok(zone)
    }
}

/// Jakob von Uexkull Functional-Cycle Sign Extinguisher (`V12-03`).
#[derive(Clone, Debug, Default)]
pub struct UmweltSignExtinguisher {
    extinguished_cues: BTreeSet<String>,
}

impl UmweltSignExtinguisher {
    /// Creates an empty session packet cue filter.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Extinguishes `merkwelt_cue` immediately upon verified `wirkwelt_receipt` landing.
    pub fn extinguish(&mut self, merkwelt_cue: &str, wirkwelt_receipt: [u8; 32]) {
        if wirkwelt_receipt != [0_u8; 32] {
            self.extinguished_cues.insert(merkwelt_cue.to_string());
        }
    }

    /// Re-opens a cue if a later failing regression invalidates prior extinction.
    pub fn reopen(&mut self, merkwelt_cue: &str) {
        self.extinguished_cues.remove(merkwelt_cue);
    }

    /// Filters turn injection packets to omit extinguished cues without mutating Strata storage.
    #[must_use]
    pub fn filter_packet(&self, candidate_cues: &[String]) -> Vec<String> {
        candidate_cues
            .iter()
            .filter(|c| !self.extinguished_cues.contains(c.as_str()))
            .cloned()
            .collect()
    }
}

/// Contrastive disambiguation output between two colliding Strata records (`V12-04`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContrastiveSeparation {
    /// Highest-IC features unique to handle A (`only_in_a`).
    pub only_in_a: Vec<String>,
    /// Highest-IC features unique to handle B (`only_in_b`).
    pub only_in_b: Vec<String>,
}

/// Eleanor Jack Gibson Distinctive Feature Differentiator (`V12-04`).
pub struct DistinctiveFeatureDifferentiator;

impl DistinctiveFeatureDifferentiator {
    /// Computes minimal symmetric-difference discriminator sets ranked descending by corpus IC.
    #[must_use]
    pub fn differentiate(
        features_a: &BTreeMap<String, u64>,
        features_b: &BTreeMap<String, u64>,
        top_k: usize,
    ) -> ContrastiveSeparation {
        let mut a_only: Vec<(String, u64)> = features_a
            .iter()
            .filter(|(k, _)| !features_b.contains_key(k.as_str()))
            .map(|(k, &ic)| (k.clone(), ic))
            .collect();
        let mut b_only: Vec<(String, u64)> = features_b
            .iter()
            .filter(|(k, _)| !features_a.contains_key(k.as_str()))
            .map(|(k, &ic)| (k.clone(), ic))
            .collect();

        a_only.sort_by(|x, y| y.1.cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
        b_only.sort_by(|x, y| y.1.cmp(&x.1).then_with(|| x.0.cmp(&y.0)));

        ContrastiveSeparation {
            only_in_a: a_only.into_iter().take(top_k).map(|(k, _)| k).collect(),
            only_in_b: b_only.into_iter().take(top_k).map(|(k, _)| k).collect(),
        }
    }
}

/// Connected-component articulation audit of staged diffs (`V12-05`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrthogeneticAuditReport {
    /// Disconnected component count across staged files over recorded co-touch links.
    pub component_count: usize,
    /// True if high-risk control-plane edits are syncretically mixed with disjoint subsystems.
    pub syncretic_fusion_detected: bool,
}

/// Heinz Werner Orthogenetic Diff Auditor rejecting syncretic multi-concern mega-diffs (`V12-05`).
pub struct OrthogeneticDiffAuditor;

impl OrthogeneticDiffAuditor {
    /// Partitions `staged_files` using undirected `co_touch_edges` and flags syncretic fusion.
    #[must_use]
    pub fn audit(
        staged_files: &[String],
        co_touch_edges: &[(String, String)],
        max_components: usize,
    ) -> OrthogeneticAuditReport {
        let staged_set: BTreeSet<&str> = staged_files.iter().map(String::as_str).collect();
        let mut adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for &f in &staged_set {
            adj.entry(f).or_default();
        }
        for (a, b) in co_touch_edges {
            if staged_set.contains(a.as_str()) && staged_set.contains(b.as_str()) {
                adj.entry(a.as_str()).or_default().push(b.as_str());
                adj.entry(b.as_str()).or_default().push(a.as_str());
            }
        }
        let mut visited: BTreeSet<&str> = BTreeSet::new();
        let mut components = 0_usize;
        for &start in &staged_set {
            if visited.insert(start) {
                components = components.saturating_add(1);
                let mut stack = vec![start];
                while let Some(cur) = stack.pop() {
                    if let Some(nbrs) = adj.get(cur) {
                        for &n in nbrs {
                            if visited.insert(n) {
                                stack.push(n);
                            }
                        }
                    }
                }
            }
        }
        let touches_control_plane = staged_files.iter().any(|f| {
            let norm = f.replace('\\', "/");
            norm.contains("vestige-hook/") || norm.contains("native_gate")
        });
        let syncretic = components > max_components && (touches_control_plane || components >= 3);
        OrthogeneticAuditReport {
            component_count: components,
            syncretic_fusion_detected: syncretic,
        }
    }
}

/// Verified sibling-crate structural analogue discovered via Galois intersection (`V12-06`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnalogueCandidate {
    /// Target sibling path / memory handle.
    pub handle: String,
    /// Exact formal structural attributes shared with the stalled node.
    pub shared_attributes: Vec<String>,
}

/// Karl Duncker Functional-Fixedness Role Unfixer (`V12-06`).
pub struct DunckerRoleUnfixer;

impl DunckerRoleUnfixer {
    /// Finds sibling-crate structural analogues sharing `>= min_shared` formal attributes.
    #[must_use]
    pub fn find_analogues(
        stalled_attrs: &BTreeSet<String>,
        candidates: &[(String, BTreeSet<String>)],
        min_shared: usize,
    ) -> Vec<AnalogueCandidate> {
        let mut out = Vec::new();
        for (handle, attrs) in candidates {
            let shared: Vec<String> = stalled_attrs.intersection(attrs).cloned().collect();
            if shared.len() >= min_shared {
                out.push(AnalogueCandidate {
                    handle: handle.clone(),
                    shared_attributes: shared,
                });
            }
        }
        out.sort_by(|a, b| {
            b.shared_attributes
                .len()
                .cmp(&a.shared_attributes.len())
                .then_with(|| a.handle.cmp(&b.handle))
        });
        out
    }
}

/// Sir Frederic Bartlett Non-Compressible Anomaly Pin extractor & guard (`V12-07`).
pub struct BartlettAnomalyPin;

fn is_hex_like(tok: &str) -> bool {
    tok.len() >= 8 && tok.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_error_or_op_code(tok: &str) -> bool {
    (tok.starts_with("OP-") || tok.starts_with('E'))
        && tok.len() >= 4
        && tok.bytes().skip(1).any(|b| b.is_ascii_digit())
}

impl BartlettAnomalyPin {
    /// Deterministically extracts non-compressible verbatim witness tokens (hex SHAs, OP/error codes, path handles).
    #[must_use]
    pub fn extract_pins(text: &str) -> Vec<String> {
        let mut pins = BTreeSet::new();
        for raw in text
            .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '[' | ']'))
        {
            let tok = raw.trim_matches(|c: char| matches!(c, '.' | ':' | '\'' | '"'));
            if tok.is_empty() {
                continue;
            }
            if is_hex_like(tok)
                || is_error_or_op_code(tok)
                || tok.contains('/')
                || tok.contains("::")
            {
                pins.insert(tok.to_string());
            }
        }
        pins.into_iter().collect()
    }

    /// Blocks compaction or branch fold if any pinned witness token was altered or omitted.
    pub fn verify_conservation(
        original_pins: &[String],
        compacted_summary: &str,
    ) -> Result<(), Vec<String>> {
        let missing: Vec<String> = original_pins
            .iter()
            .filter(|pin| !compacted_summary.contains(pin.as_str()))
            .cloned()
            .collect();
        if missing.is_empty() {
            Ok(())
        } else {
            Err(missing)
        }
    }
}
