//! Track 5 Conflict Ethology, Picoeconomics & High-Reliability Crisis Engineering
//! (`V13-01` through `V13-07`): Berlyne Exploration Gate, Tolman Choice-Point VTE,
//! Tinbergen Ethology Guard, Bateson Double-Bind Solver, Picoeconomic Precedent Bundler,
//! Weick Drop-Tools Reset, and Rasmussen Safety-Margin Boundary Monitor.

use std::collections::{BTreeMap, BTreeSet};

/// Minimum p99 hook latency creep (`50,000us` = `50ms`) required to trigger `V13-07`
/// boundary migration on latency alone, absorbing realistic OS/WSL2/CI scheduling jitter (`FP-62`).
pub const RASMUSSEN_LATENCY_CREEP_THRESHOLD_US: i64 = 50_000;

/// Curiosity exploration target classification (`V13-01`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExplorationKind {
    /// Aimless stimulus fishing unlinked to any open Conceptual Conflict.
    Diversive,
    /// Targeted inspection anchored to an active conflict/labile/fail handle.
    SpecificEpistemic,
}

/// Daniel Berlyne Epistemic vs Diversive Exploration Gate (`V13-01`).
#[derive(Clone, Debug, Default)]
pub struct BerlyneExplorationGate {
    conflict_linked_files: BTreeSet<String>,
    diversive_count: usize,
}

impl BerlyneExplorationGate {
    /// Initializes an exploration budget gate anchored to `conflict_linked_files`.
    #[must_use]
    pub fn new(conflict_linked_files: BTreeSet<String>) -> Self {
        Self {
            conflict_linked_files,
            diversive_count: 0,
        }
    }

    /// Evaluates read target; throttles diversive fishing under active conflicts while allowing conflict-scoped reads.
    pub fn admit_read(
        &mut self,
        path: &str,
        max_diversive: usize,
    ) -> Result<ExplorationKind, &'static str> {
        if self.conflict_linked_files.contains(path) {
            return Ok(ExplorationKind::SpecificEpistemic);
        }
        if self.conflict_linked_files.is_empty() {
            return Ok(ExplorationKind::Diversive);
        }
        if self.diversive_count >= max_diversive {
            return Err("berlyne_diversive_exploration_throttled");
        }
        self.diversive_count = self.diversive_count.saturating_add(1);
        Ok(ExplorationKind::Diversive)
    }
}

/// Tolman Vicarious Trial-and-Error checkpoint outcome (`V13-02`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VteEvaluation {
    /// Measured latent map fan-out centrality for the target path.
    pub centrality: usize,
    /// True if mutating a high-centrality hub requires pre-edit blast-radius sweep.
    pub vte_pause_required: bool,
}

/// Edward Tolman Latent Cognitive Map & Choice-Point VTE Simulator (`V13-02`).
#[derive(Clone, Debug, Default)]
pub struct ChoicePointVteSimulator {
    co_touch_adj: BTreeMap<String, BTreeSet<String>>,
}

impl ChoicePointVteSimulator {
    /// Creates an empty passive latent map.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Silently records verified co-touch adjacency during routine read/recall steps.
    pub fn record_co_touch(&mut self, a: &str, b: &str) {
        if a != b {
            self.co_touch_adj
                .entry(a.to_string())
                .or_default()
                .insert(b.to_string());
            self.co_touch_adj
                .entry(b.to_string())
                .or_default()
                .insert(a.to_string());
        }
    }

    /// Evaluates whether modifying `target` hits a high-centrality hub choice point.
    #[must_use]
    pub fn check_choice_point(
        &self,
        target: &str,
        hub_threshold: usize,
        has_blast_sweep: bool,
    ) -> VteEvaluation {
        let centrality = self.co_touch_adj.get(target).map_or(0, BTreeSet::len);
        let is_hub = centrality >= hub_threshold;
        VteEvaluation {
            centrality,
            vte_pause_required: is_hub && !has_blast_sweep,
        }
    }
}

/// Nikolaas Tinbergen Supernormal Decoy & Displacement Activity verdict (`V13-03`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EthologyVerdict {
    /// Clean causal fix or valid test execution.
    GenuineAction,
    /// Supernormal green decoy: test scope shrank or lints suppressed.
    SupernormalDecoyBlocked,
    /// Unrelated cosmetic/doc churn while an open failure lock sits unresolved.
    DisplacementActivityBlocked,
}

/// Nikolaas Tinbergen Ethology Guard (`V13-03`).
pub struct TinbergenEthologyGuard;

impl TinbergenEthologyGuard {
    /// Detects fake green assertion drops and displacement churn during active failures.
    #[must_use]
    pub const fn inspect(
        prev_assertions: u32,
        next_assertions: u32,
        added_suppress_directives: bool,
        open_failure_lock: bool,
        targets_failing_module: bool,
        is_cosmetic_only: bool,
    ) -> EthologyVerdict {
        if next_assertions < prev_assertions || added_suppress_directives {
            return EthologyVerdict::SupernormalDecoyBlocked;
        }
        if open_failure_lock && (!targets_failing_module && is_cosmetic_only) {
            return EthologyVerdict::DisplacementActivityBlocked;
        }
        EthologyVerdict::GenuineAction
    }
}

/// Constraints across rule planes modeled as bitmasks of permitted next actions (`V13-04`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DoubleBindResolution {
    /// Bitmask of legal next actions satisfying all active rules simultaneously.
    pub feasible_mask: u64,
    /// True if constraint intersection is empty, identifying a double-bind deadlock.
    pub double_bind_detected: bool,
    /// Conflicting constraint plane names surfacing owner meta-escape targets.
    pub conflicting_planes: Vec<&'static str>,
    /// True if parent/subagent escalation count exceeded threshold and was damped.
    pub schismogenesis_damped: bool,
}

/// Gregory Bateson Constraint-SAT Deadlock Solver & Schismogenesis Damper (`V13-04`).
pub struct BatesonDoubleBindSolver;

impl BatesonDoubleBindSolver {
    /// Evaluates satisfiability across OP gates, compiled rules, lease constraints, and retry count.
    #[must_use]
    pub fn analyze(
        op_allowed_mask: u64,
        rules_allowed_mask: u64,
        lease_required_mask: u64,
        retry_round_trips: u32,
    ) -> DoubleBindResolution {
        let feasible = op_allowed_mask & rules_allowed_mask & lease_required_mask;
        let mut conflicting = Vec::new();
        if feasible == 0 {
            if (op_allowed_mask & rules_allowed_mask) == 0 {
                conflicting.push("OP-GATE");
                conflicting.push("VESTIGE-RULES");
            }
            if (rules_allowed_mask & lease_required_mask) == 0 {
                conflicting.push("VESTIGE-RULES");
                conflicting.push("EXECUTION-LEASE");
            }
            if (op_allowed_mask & lease_required_mask) == 0 {
                conflicting.push("OP-GATE");
                conflicting.push("EXECUTION-LEASE");
            }
            if conflicting.is_empty() {
                conflicting.push("OP-GATE");
                conflicting.push("VESTIGE-RULES");
                conflicting.push("EXECUTION-LEASE");
            }
        }
        DoubleBindResolution {
            feasible_mask: feasible,
            double_bind_detected: feasible == 0,
            conflicting_planes: conflicting,
            schismogenesis_damped: retry_round_trips >= 3,
        }
    }
}

/// George Ainslie Equivalence-Class Precedent Bundler countering hyperbolic discounting (`V13-05`).
#[derive(Clone, Debug, Default)]
pub struct PicoeconomicPrecedentBundler {
    class_counts: BTreeMap<(String, String), u32>,
}

impl PicoeconomicPrecedentBundler {
    /// Creates an empty intertemporal precedent ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records an exception in `(rule_id, zone)` equivalence class and returns tightened TTL seconds.
    pub fn record_exception(
        &mut self,
        rule_id: &str,
        zone: &str,
        base_ttl_secs: u64,
    ) -> (u32, u64) {
        let key = (rule_id.to_string(), zone.to_string());
        let entry = self.class_counts.entry(key).or_insert(0);
        *entry = entry.saturating_add(1);
        let shift = (*entry).saturating_sub(1).min(6);
        let tightened = (base_ttl_secs >> shift).max(15);
        (*entry, tightened)
    }
}

/// Outcome of Karl Weick Drop-Tools Cosmology Episode detector (`V13-06`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeickResetDecision {
    /// True when falsified streak + unanchored diff bloat signals acute sensemaking collapse.
    pub reset_required: bool,
    /// Safe non-destructive checkpoint command recommendation (`OP-004` compliant).
    pub safe_action: &'static str,
}

/// Karl Weick Cosmology Episode Detector (`V13-06`).
pub struct WeickDropToolsReset;

impl WeickDropToolsReset {
    /// Detects 3+ falsified verifications with growing unanchored WIP diff bloat.
    #[must_use]
    pub const fn evaluate(
        falsified_verifications: u32,
        dirty_files: usize,
        unanchored_lines: usize,
    ) -> WeickResetDecision {
        let collapse = falsified_verifications >= 5
            || (falsified_verifications >= 3 && (dirty_files >= 2 || unanchored_lines >= 200));
        WeickResetDecision {
            reset_required: collapse,
            safe_action: if collapse {
                "git stash push -u -m vestige-weick-checkpoint"
            } else {
                "continue"
            },
        }
    }
}

/// Longitudinal safety-margin sample recorded per commit (`Q16.16`, `V13-07`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SafetyMarginVector {
    /// Assertion density per 100 LOC scaled in `Q16.16`.
    pub assertion_density_q16: i64,
    /// Coupling fan-out metric in `Q16.16`.
    pub coupling_fanout_q16: i64,
    /// Hook enforcement p99 latency in microseconds.
    pub hook_p99_us: i64,
}

/// Output of Rasmussen multi-commit boundary drift audit (`V13-07`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RasmussenDriftVerdict {
    /// Net assertion density delta (negative indicates erosion).
    pub assertion_slope_q16: i64,
    /// Net p99 latency creep in microseconds (positive indicates creeping lag).
    pub latency_creep_us: i64,
    /// True if longitudinal trend is migrating toward unacceptable safety boundary.
    pub counter_gradient_required: bool,
}

/// Jens Rasmussen Boundary Migration Monitor (`V13-07`).
pub struct RasmussenBoundaryMonitor;

impl RasmussenBoundaryMonitor {
    /// Computes deterministic multi-commit safety-margin slope across chronological `history`.
    /// Requires `> 50,000us` (`50ms`) latency creep before triggering on latency alone (`FP-62`).
    #[must_use]
    pub fn evaluate_drift(history: &[SafetyMarginVector]) -> RasmussenDriftVerdict {
        let (Some(first), Some(last)) = (history.first(), history.last()) else {
            return RasmussenDriftVerdict {
                assertion_slope_q16: 0,
                latency_creep_us: 0,
                counter_gradient_required: false,
            };
        };
        if history.len() < 2 {
            return RasmussenDriftVerdict {
                assertion_slope_q16: 0,
                latency_creep_us: 0,
                counter_gradient_required: false,
            };
        }
        let assertion_slope = last
            .assertion_density_q16
            .saturating_sub(first.assertion_density_q16);
        let fanout_growth = last
            .coupling_fanout_q16
            .saturating_sub(first.coupling_fanout_q16);
        let latency_creep = last.hook_p99_us.saturating_sub(first.hook_p99_us);

        let migrating = (assertion_slope < -16_384 && fanout_growth > 0)
            || latency_creep > RASMUSSEN_LATENCY_CREEP_THRESHOLD_US;
        RasmussenDriftVerdict {
            assertion_slope_q16: assertion_slope,
            latency_creep_us: latency_creep,
            counter_gradient_required: migrating,
        }
    }
}
