use super::{Deserialize, EDGE_RULES, EdgeOrientation, EdgeRule, Serialize, WalkDirection};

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
