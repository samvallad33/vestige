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

/// Look up the canonical rule for `link_type`.
#[must_use]
pub fn edge_rule(link_type: &str) -> Option<&'static EdgeRule> {
    EDGE_RULES.iter().find(|r| r.link_type == link_type)
}

/// Whether `link_type` is a causal edge in the canonical vocabulary.
#[must_use]
pub fn is_causal_link(link_type: &str) -> bool {
    edge_rule(link_type).is_some_and(|r| r.is_causal)
}

/// Determine the next node along `(source_id, target_id, link_type)` starting at `from_node`
/// in `direction`, strictly obeying `EDGE_RULES`.
#[must_use]
pub fn orient_edge<'a>(
    link_type: &str,
    source_id: &'a str,
    target_id: &'a str,
    from_node: &str,
    direction: WalkDirection,
) -> Option<&'a str> {
    if source_id == target_id {
        return None;
    }
    let rule = edge_rule(link_type)?;
    match (direction, rule.orientation) {
        (WalkDirection::Backward, EdgeOrientation::SourceToTarget)
        | (WalkDirection::Forward, EdgeOrientation::TargetToSource) => {
            (source_id == from_node).then_some(target_id)
        }
        (WalkDirection::Backward, EdgeOrientation::TargetToSource)
        | (WalkDirection::Forward, EdgeOrientation::SourceToTarget) => {
            (target_id == from_node).then_some(source_id)
        }
        (_, EdgeOrientation::Bidirectional) => {
            if source_id == from_node {
                Some(target_id)
            } else if target_id == from_node {
                Some(source_id)
            } else {
                None
            }
        }
        (WalkDirection::Backward, EdgeOrientation::TargetToSourceIfPkgAnchor) => {
            (target_id == from_node && from_node.starts_with("pkg:")).then_some(source_id)
        }
        (WalkDirection::Forward, EdgeOrientation::TargetToSourceIfPkgAnchor) => {
            (source_id == from_node && target_id.starts_with("pkg:")).then_some(target_id)
        }
        (_, EdgeOrientation::NonCausal) => None,
    }
}

/// Canonical upstream endpoint for backward causal walks (`causal_walk`, `forgotten_lesson`, `why_not`).
#[must_use]
pub fn upstream_end<'a>(
    link_type: &str,
    source_id: &'a str,
    target_id: &'a str,
    from_node: &str,
) -> Option<&'a str> {
    orient_edge(
        link_type,
        source_id,
        target_id,
        from_node,
        WalkDirection::Backward,
    )
}

/// Canonical downstream endpoint for forward fence / blast-radius walks.
#[must_use]
pub fn downstream_end<'a>(
    link_type: &str,
    source_id: &'a str,
    target_id: &'a str,
    from_node: &str,
) -> Option<&'a str> {
    orient_edge(
        link_type,
        source_id,
        target_id,
        from_node,
        WalkDirection::Forward,
    )
}

// ============================================================================
// CANONICAL CAUSAL GRAPH, RANK-PRESERVING FRONTIER & COMPLETENESS WATERMARK
// ============================================================================

/// Typed completeness indicator emitted by every bounded walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompletenessWatermark {
    /// Every admissible node within `max_depth` was explored without hitting `node_cap`.
    Exact,
    /// `node_cap` was reached, but the `BinaryHeap` frontier prioritized highest-salience
    /// ancestors and preserved every accepted node's connected path to the start.
    PartialRankPreserved,
    /// Stopped early due to hard depth or global edge scan budget.
    BudgetCapped,
}

/// A single directed edge recorded in Strata.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CausalEdge {
    pub source_id: String,
    pub target_id: String,
    pub link_type: String,
}

/// Bitemporal node metadata used by canonical walks, `why_not`, and `evaluate_forgotten_at`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CausalNode {
    pub id: String,
    pub scope: String,
    pub created_at_ms: i64,
    pub tx_time_ms: i64,
    pub valid_from_ms: Option<i64>,
    pub valid_until_ms: Option<i64>,
    pub superseded_by: Option<String>,
    pub suppressed: bool,
    /// Salience / importance weight in Q16.16 (`0..=65536` or higher for pinned/human guards).
    pub salience_q16: i32,
    /// FSRS stability in days at snapshot time.
    pub stability_days: f64,
    /// Last access timestamp in milliseconds at snapshot time.
    pub last_accessed_ms: i64,
    pub tags: Vec<String>,
    pub anchors: Vec<String>,
}

impl CausalNode {
    /// Whether this node is valid at bitemporal query instant `at_ms`.
    #[must_use]
    pub fn is_valid_at(&self, at_ms: i64) -> bool {
        if self.tx_time_ms > at_ms {
            return false;
        }
        if let Some(vf) = self.valid_from_ms
            && at_ms < vf
        {
            return false;
        }
        if let Some(vu) = self.valid_until_ms
            && at_ms >= vu
        {
            return false;
        }
        true
    }
}

/// One node reached by `CausalGraph::walk_best_first`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WalkNode {
    pub id: String,
    pub depth: u32,
    pub salience_q16: i32,
    pub path: Vec<CausalEdge>,
}

/// Output of `CausalGraph::walk_best_first`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalWalkOutput {
    pub reached: Vec<WalkNode>,
    pub watermark: CompletenessWatermark,
    pub visited_count: usize,
    pub pruned_count: usize,
}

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

impl CausalGraph {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_node(&mut self, node: CausalNode) {
        self.nodes.insert(node.id.clone(), node);
    }

    pub fn add_edge(&mut self, edge: CausalEdge) {
        if edge.source_id == edge.target_id {
            return;
        }
        let src_list = self.incident.entry(edge.source_id.clone()).or_default();
        if !src_list.contains(&edge) {
            src_list.push(edge.clone());
            src_list.sort();
        }
        let tgt_list = self.incident.entry(edge.target_id.clone()).or_default();
        if !tgt_list.contains(&edge) {
            tgt_list.push(edge);
            tgt_list.sort();
        }
    }

    #[must_use]
    pub fn node(&self, id: &str) -> Option<&CausalNode> {
        self.nodes.get(id)
    }

    /// Best-first bounded walk using `EDGE_RULES`, `BinaryHeap` salience ordering,
    /// connected-backbone preservation (parents are always admitted before children),
    /// and a 1-`touched`-edge budget per path.
    #[must_use]
    pub fn walk_best_first(
        &self,
        start_ids: &[String],
        scope: &str,
        direction: WalkDirection,
        max_depth: u32,
        node_cap: usize,
        at_ms: Option<i64>,
    ) -> CausalWalkOutput {
        let mut heap: BinaryHeap<FrontierEntry> = BinaryHeap::new();
        let mut admitted: BTreeSet<String> = BTreeSet::new();
        let mut seen_state: BTreeSet<(String, bool)> = BTreeSet::new();
        let mut reached: Vec<WalkNode> = Vec::new();
        let mut depth_capped = false;
        let mut cap_evicted = false;
        let mut pruned_count: usize = 0;

        let mut sorted_starts: Vec<&String> = start_ids.iter().collect();
        sorted_starts.sort();
        sorted_starts.dedup();

        for start in sorted_starts {
            if let Some(node) = self.nodes.get(start) {
                if node.scope != scope {
                    continue;
                }
                if let Some(t) = at_ms
                    && !node.is_valid_at(t)
                {
                    continue;
                }
                if node.superseded_by.is_some() || node.suppressed {
                    continue;
                }
                if seen_state.insert((start.clone(), false)) {
                    heap.push(FrontierEntry {
                        salience_q16: node.salience_q16,
                        depth: 0,
                        edge_priority: 0,
                        id: start.clone(),
                        touched_used: false,
                        path: Vec::new(),
                    });
                }
            }
        }

        while let Some(entry) = heap.pop() {
            if !admitted.insert(entry.id.clone()) {
                continue;
            }
            if entry.depth > 0 {
                if reached.len() >= node_cap {
                    cap_evicted = true;
                    pruned_count += 1;
                    break;
                }
                reached.push(WalkNode {
                    id: entry.id.clone(),
                    depth: entry.depth,
                    salience_q16: entry.salience_q16,
                    path: entry.path.clone(),
                });
            }

            if entry.depth >= max_depth {
                if self.incident.get(&entry.id).is_some_and(|edges| {
                    edges.iter().any(|e| {
                        orient_edge(
                            &e.link_type,
                            &e.source_id,
                            &e.target_id,
                            &entry.id,
                            direction,
                        )
                        .is_some()
                    })
                }) {
                    depth_capped = true;
                }
                continue;
            }

            let Some(edges) = self.incident.get(&entry.id) else {
                continue;
            };
            for edge in edges {
                let Some(next_id) = orient_edge(
                    &edge.link_type,
                    &edge.source_id,
                    &edge.target_id,
                    &entry.id,
                    direction,
                ) else {
                    continue;
                };
                let Some(rule) = edge_rule(&edge.link_type) else {
                    continue;
                };
                if rule.consumes_touch_budget && entry.touched_used {
                    continue;
                }
                let Some(next_node) = self.nodes.get(next_id) else {
                    continue;
                };
                if next_node.scope != scope {
                    continue;
                }
                if let Some(t) = at_ms
                    && !next_node.is_valid_at(t)
                {
                    continue;
                }
                if next_node.superseded_by.is_some() || next_node.suppressed {
                    continue;
                }
                let next_touched = entry.touched_used || rule.consumes_touch_budget;
                if seen_state.insert((next_id.to_string(), next_touched)) {
                    let mut next_path = entry.path.clone();
                    next_path.push(edge.clone());
                    heap.push(FrontierEntry {
                        salience_q16: next_node.salience_q16,
                        depth: entry.depth + 1,
                        edge_priority: rule.priority,
                        id: next_id.to_string(),
                        touched_used: next_touched,
                        path: next_path,
                    });
                }
            }
        }

        // Count remaining unexpanded eligible nodes in the heap if we stopped on cap.
        if cap_evicted {
            pruned_count = pruned_count.saturating_add(heap.len());
        }

        let watermark = if cap_evicted {
            CompletenessWatermark::PartialRankPreserved
        } else if depth_capped {
            CompletenessWatermark::BudgetCapped
        } else {
            CompletenessWatermark::Exact
        };

        CausalWalkOutput {
            visited_count: admitted.len(),
            reached,
            watermark,
            pruned_count,
        }
    }

    /// 6-tier `WhyNotReason` precedence taxonomy sharing the exact `EDGE_RULES` table.
    #[must_use]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors all explicit walk parameters (start, expected, scope, direction, max_depth, node_cap, at_ms)"
    )]
    pub fn diagnose_why_not(
        &self,
        start_id: &str,
        expected_id: &str,
        scope: &str,
        direction: WalkDirection,
        max_depth: u32,
        node_cap: usize,
        at_ms: Option<i64>,
    ) -> WhyNotDiagnosis {
        // Tier 1: NodeMissingOrOutOfScope
        let Some(start_node) = self.nodes.get(start_id) else {
            return WhyNotDiagnosis {
                reason: WhyNotReason::NodeMissingOrOutOfScope,
                detail: format!("start node `{start_id}` is missing from Strata"),
                diagnostic_path: Vec::new(),
            };
        };
        let Some(expected_node) = self.nodes.get(expected_id) else {
            return WhyNotDiagnosis {
                reason: WhyNotReason::NodeMissingOrOutOfScope,
                detail: format!("expected node `{expected_id}` is missing from Strata"),
                diagnostic_path: Vec::new(),
            };
        };
        if start_node.scope != scope || expected_node.scope != scope {
            return WhyNotDiagnosis {
                reason: WhyNotReason::NodeMissingOrOutOfScope,
                detail: format!(
                    "scope mismatch: start in `{}`, expected in `{}`, walk scope `{scope}`",
                    start_node.scope, expected_node.scope
                ),
                diagnostic_path: Vec::new(),
            };
        }

        // Tier 2: TemporallyInvalidAtT
        if let Some(t) = at_ms
            && (!start_node.is_valid_at(t) || !expected_node.is_valid_at(t))
        {
            return WhyNotDiagnosis {
                reason: WhyNotReason::TemporallyInvalidAtT,
                detail: format!(
                    "node `{expected_id}` (or start `{start_id}`) is outside valid/tx window at t={t}"
                ),
                diagnostic_path: Vec::new(),
            };
        }

        // Tier 3: SuppressedOrSuperseded
        if expected_node.superseded_by.is_some() || expected_node.suppressed {
            return WhyNotDiagnosis {
                reason: WhyNotReason::SuppressedOrSuperseded,
                detail: format!(
                    "expected node `{expected_id}` is suppressed={} superseded_by={:?}",
                    expected_node.suppressed, expected_node.superseded_by
                ),
                diagnostic_path: Vec::new(),
            };
        }

        // Check actual constrained walk first.
        let bounded = self.walk_best_first(
            &[start_id.to_string()],
            scope,
            direction,
            max_depth,
            node_cap,
            at_ms,
        );
        if let Some(hit) = bounded.reached.iter().find(|n| n.id == expected_id) {
            return WhyNotDiagnosis {
                reason: WhyNotReason::Reached,
                detail: format!("node `{expected_id}` is reachable at depth {}", hit.depth),
                diagnostic_path: hit.path.clone(),
            };
        }

        // Check unconstrained cap/depth walk under exact EDGE_RULES (Tier 5: CutByRankCap).
        let unbounded = self.walk_best_first(
            &[start_id.to_string()],
            scope,
            direction,
            u32::MAX,
            usize::MAX,
            at_ms,
        );
        if let Some(hit) = unbounded.reached.iter().find(|n| n.id == expected_id) {
            return WhyNotDiagnosis {
                reason: WhyNotReason::CutByRankCap,
                detail: format!(
                    "node `{expected_id}` is causally reachable at depth {} but evicted by node_cap={node_cap} / max_depth={max_depth}",
                    hit.depth
                ),
                diagnostic_path: hit.path.clone(),
            };
        }

        // Check undirected/relaxed-touch BFS to distinguish Tier 4 (DirectionReversedObstruction)
        // from Tier 6 (DisconnectedComponent).
        if let Some(undirected_path) = self.undirected_shortest_path(start_id, expected_id, scope) {
            return WhyNotDiagnosis {
                reason: WhyNotReason::DirectionReversedObstruction,
                detail: format!(
                    "undirected path of {} hop(s) exists between `{start_id}` and `{expected_id}`, blocked by edge orientation, non-causal link kind, or the 1-touched-edge cap",
                    undirected_path.len()
                ),
                diagnostic_path: undirected_path,
            };
        }

        // Tier 6: DisconnectedComponent
        WhyNotDiagnosis {
            reason: WhyNotReason::DisconnectedComponent,
            detail: format!(
                "no edge path exists between `{start_id}` and `{expected_id}` in scope `{scope}`"
            ),
            diagnostic_path: Vec::new(),
        }
    }

    fn undirected_shortest_path(
        &self,
        start_id: &str,
        expected_id: &str,
        scope: &str,
    ) -> Option<Vec<CausalEdge>> {
        let mut visited: BTreeSet<String> = BTreeSet::new();
        let mut queue: VecDeque<(String, Vec<CausalEdge>)> = VecDeque::new();
        visited.insert(start_id.to_string());
        queue.push_back((start_id.to_string(), Vec::new()));

        while let Some((curr, path)) = queue.pop_front() {
            if curr == expected_id {
                return Some(path);
            }
            if path.len() >= 16 {
                continue;
            }
            let Some(edges) = self.incident.get(&curr) else {
                continue;
            };
            for edge in edges {
                let next = if edge.source_id == curr {
                    edge.target_id.as_str()
                } else {
                    edge.source_id.as_str()
                };
                if let Some(n) = self.nodes.get(next)
                    && n.scope == scope
                    && visited.insert(next.to_string())
                {
                    let mut next_path = path.clone();
                    next_path.push(edge.clone());
                    queue.push_back((next.to_string(), next_path));
                }
            }
        }
        None
    }
}

/// 6-tier deterministic `why_not` precedence taxonomy (plus `Reached`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum WhyNotReason {
    Reached,
    /// Tier 1: Start or expected node missing or outside requested scope.
    NodeMissingOrOutOfScope,
    /// Tier 2: Outside bitemporal `[valid_from, valid_until)` or `tx_time > t`.
    TemporallyInvalidAtT,
    /// Tier 3: Node is suppressed or superseded.
    SuppressedOrSuperseded,
    /// Tier 4: Path exists only by reversing edge orientation, crossing non-causal edge, or exceeding 1-`touched` budget.
    DirectionReversedObstruction,
    /// Tier 5: Valid causal path exists under `EDGE_RULES` but was pruned by `node_cap` or `max_depth`.
    CutByRankCap,
    /// Tier 6: Disconnected graph component.
    DisconnectedComponent,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhyNotDiagnosis {
    pub reason: WhyNotReason,
    pub detail: String,
    pub diagnostic_path: Vec<CausalEdge>,
}

// ============================================================================
// BITEMPORAL FORGOTTEN-LESSON EVALUATION (AT PRE-T_FAIL SNAPSHOT)
// ============================================================================

/// Result of evaluating whether a pre-`t_fail` lesson was forgotten at `t_fail_ms`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BitemporalForgottenLesson {
    pub node_id: String,
    pub recorded_at_ms: i64,
    /// FSRS retrievability at `t_fail_ms` scaled to Q16.16 (`< FORGOTTEN_THRESHOLD_Q16`).
    pub retrievability_q16: i32,
    pub shared_anchors: Vec<String>,
}

/// Compute FSRS retrievability at `t_fail_ms` in deterministic Q16.16 (`0..=65_536`).
#[must_use]
pub fn retrievability_at_ms_q16(stability_days: f64, last_accessed_ms: i64, t_fail_ms: i64) -> i32 {
    if t_fail_ms <= last_accessed_ms {
        return 65_536;
    }
    let elapsed_ms = t_fail_ms.saturating_sub(last_accessed_ms);
    #[allow(
        clippy::cast_precision_loss,
        reason = "millisecond deltas under 100 years fit well within 52-bit f64 mantissa"
    )]
    let elapsed_days = (elapsed_ms as f64) / 86_400_000.0;
    let r = retrievability(stability_days, elapsed_days).clamp(0.0, 1.0);
    #[allow(
        clippy::cast_possible_truncation,
        reason = "clamped to [0.0, 1.0] * 65536.0 which fits in i32 [0, 65536]"
    )]
    let q16 = (r * 65_536.0).round() as i32;
    q16.clamp(0, 65_536)
}

/// Evaluate forgotten lessons strictly from the bitemporal pre-`t_fail` snapshot
/// (`node.tx_time_ms <= t_fail_ms` and `node.created_at_ms < t_fail_ms`),
/// comparing each candidate's pre-`t_fail` FSRS retrievability against
/// `FORGOTTEN_THRESHOLD_Q16` (`32_768` = `0.5`).
///
/// If `failure_anchors` is non-empty, requires at least one exact shared anchor;
/// if `failure_anchors` is empty, evaluates all supplied pre-`t_fail` causal-walk
/// ancestors directly.
#[must_use]
pub fn evaluate_forgotten_at(
    nodes_at_t_fail: &[CausalNode],
    t_fail_ms: i64,
    failure_anchors: &BTreeSet<String>,
    require_lesson_tag: bool,
) -> Vec<BitemporalForgottenLesson> {
    let mut out = Vec::new();
    for node in nodes_at_t_fail {
        // Strict bitemporal boundary: never leak post-failure writes or reviews!
        if node.tx_time_ms > t_fail_ms || node.created_at_ms >= t_fail_ms {
            continue;
        }
        if !node.is_valid_at(t_fail_ms) || node.superseded_by.is_some() {
            continue;
        }
        if require_lesson_tag {
            let is_lesson = node.tags.iter().any(|t| {
                let t = t.trim();
                t.eq_ignore_ascii_case("lesson")
                    || t.get(..7)
                        .is_some_and(|p| p.eq_ignore_ascii_case("lesson:"))
            });
            if !is_lesson {
                continue;
            }
        }

        let shared: Vec<String> = if failure_anchors.is_empty() {
            Vec::new()
        } else {
            let mut s: Vec<String> = node
                .anchors
                .iter()
                .filter(|a| failure_anchors.contains(a.as_str()))
                .cloned()
                .collect();
            s.sort();
            s.dedup();
            if s.is_empty() {
                continue;
            }
            s
        };

        let ret_q16 =
            retrievability_at_ms_q16(node.stability_days, node.last_accessed_ms, t_fail_ms);
        if ret_q16 < FORGOTTEN_THRESHOLD_Q16 {
            out.push(BitemporalForgottenLesson {
                node_id: node.id.clone(),
                recorded_at_ms: node.created_at_ms,
                retrievability_q16: ret_q16,
                shared_anchors: shared,
            });
        }
    }

    out.sort_by(|a, b| {
        a.retrievability_q16
            .cmp(&b.retrievability_q16)
            .then_with(|| a.node_id.cmp(&b.node_id))
    });
    out
}

/// Rank-preserving merge helper for sorting `WalkNode` lists deterministically.
pub fn sort_walk_nodes_deterministic(nodes: &mut [WalkNode]) {
    nodes.sort_by_key(|n| (Reverse(n.salience_q16), n.depth, n.id.clone()));
}
