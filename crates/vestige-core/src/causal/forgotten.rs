use super::{
    BTreeSet, CausalEdge, CausalNode, Deserialize, FORGOTTEN_THRESHOLD_Q16, Reverse, Serialize,
    WalkNode, retrievability,
};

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
