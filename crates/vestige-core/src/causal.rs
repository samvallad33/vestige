//! Canonical Strata causal graph engine (Phase P2 / Module 3B).
//!
//! Single source of truth for:
//! - Edge orientation (`EDGE_RULES`, `upstream_end`, `downstream_end`) shared across
//!   `causal_walk`, `forgotten_lesson`, `why_not`, and forward `fence`.
//! - Deterministic `BTreeMap`/`BTreeSet` + `BinaryHeap` best-first frontier with
//!   connected-backbone rank-preserving cap and typed `CompletenessWatermark`.
//! - 6-tier `WhyNotReason` precedence taxonomy sharing `EDGE_RULES`.
//! - Bitemporal `evaluate_forgotten_at` computing pre-`t_fail` FSRS retrievability
//!   against `FORGOTTEN_THRESHOLD_Q16` (`32_768` = `0.5`).

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::fsrs::retrievability;

#[path = "causal/forgotten.rs"]
mod forgotten;
#[path = "causal/graph.rs"]
mod graph;
#[path = "causal/model.rs"]
mod model;
pub use forgotten::*;
pub use model::*;

/// Q16.16 threshold `0.5` (`32_768 / 65_536`) below which a recorded lesson was
/// forgotten at failure time `t_fail`.
pub const FORGOTTEN_THRESHOLD_Q16: i32 = 32_768;

/// Default maximum hop depth for bounded causal walks.
pub const DEFAULT_MAX_DEPTH: u32 = 8;

/// Direction of traversal over recorded Strata edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WalkDirection {
    /// Follow causes upstream (symptom -> root cause).
    Backward,
    /// Follow effects downstream (commit/file -> guarded decisions/fixes).
    Forward,
}

/// Canonical edge orientation rule in `EDGE_RULES`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeOrientation {
    /// Backward walks follow `source -> target`; forward follows `target -> source`.
    SourceToTarget,
    /// Backward walks follow `target -> source`; forward follows `source -> target`.
    TargetToSource,
    /// Either endpoint may lead upstream/downstream (`corrects` covers both reverts and lessons).
    Bidirectional,
    /// Backward walks follow `target -> source` ONLY when `target` is a `pkg:` anchor.
    TargetToSourceIfPkgAnchor,
    /// Non-causal link (tension or file anchor metadata only).
    NonCausal,
}

/// One row of the single canonical edge vocabulary table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdgeRule {
    pub link_type: &'static str,
    pub orientation: EdgeOrientation,
    pub is_causal: bool,
    pub consumes_touch_budget: bool,
    /// Lower value = higher priority in best-first frontier tie-breaking.
    pub priority: u8,
}

/// Single canonical edge orientation table shared by all Vestige causal tools.
pub const EDGE_RULES: &[EdgeRule] = &[
    EdgeRule {
        link_type: "corrects",
        orientation: EdgeOrientation::Bidirectional,
        is_causal: true,
        consumes_touch_budget: false,
        priority: 0,
    },
    EdgeRule {
        link_type: "derived_from",
        orientation: EdgeOrientation::SourceToTarget,
        is_causal: true,
        consumes_touch_budget: false,
        priority: 1,
    },
    EdgeRule {
        link_type: "evidence_of",
        orientation: EdgeOrientation::TargetToSource,
        is_causal: true,
        consumes_touch_budget: false,
        priority: 1,
    },
    EdgeRule {
        link_type: "closed_by",
        orientation: EdgeOrientation::TargetToSource,
        is_causal: true,
        consumes_touch_budget: false,
        priority: 1,
    },
    EdgeRule {
        link_type: "closes",
        orientation: EdgeOrientation::TargetToSource,
        is_causal: true,
        consumes_touch_budget: false,
        priority: 1,
    },
    EdgeRule {
        link_type: "touched",
        orientation: EdgeOrientation::TargetToSource,
        is_causal: true,
        consumes_touch_budget: true,
        priority: 2,
    },
    EdgeRule {
        link_type: "supersedes",
        orientation: EdgeOrientation::TargetToSourceIfPkgAnchor,
        is_causal: false,
        consumes_touch_budget: false,
        priority: 3,
    },
    EdgeRule {
        link_type: "contradicts",
        orientation: EdgeOrientation::NonCausal,
        is_causal: false,
        consumes_touch_budget: false,
        priority: 4,
    },
    EdgeRule {
        link_type: "anchored_to",
        orientation: EdgeOrientation::NonCausal,
        is_causal: false,
        consumes_touch_budget: false,
        priority: 4,
    },
];

/// Deterministic in-memory view over Strata causal nodes and edges (`BTreeMap`/`BTreeSet`).
#[derive(Debug, Clone, Default)]
pub struct CausalGraph {
    nodes: BTreeMap<String, CausalNode>,
    incident: BTreeMap<String, Vec<CausalEdge>>,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct FrontierEntry {
    salience_q16: i32,
    depth: u32,
    edge_priority: u8,
    id: String,
    touched_used: bool,
    path: Vec<CausalEdge>,
}

impl Ord for FrontierEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap: higher salience first, then shallower depth, then higher-priority edge, then lex-smaller id.
        self.salience_q16
            .cmp(&other.salience_q16)
            .then_with(|| other.depth.cmp(&self.depth))
            .then_with(|| other.edge_priority.cmp(&self.edge_priority))
            .then_with(|| other.id.cmp(&self.id))
            .then_with(|| other.touched_used.cmp(&self.touched_used))
    }
}

impl PartialOrd for FrontierEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
