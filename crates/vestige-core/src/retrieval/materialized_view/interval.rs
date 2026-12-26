use super::*;

// ============================================================================
// 4. STRATA-NATIVE REVERSIBLE SIF (SUPPRESSION-INDUCED FORGETTING)
// ============================================================================

/// Append-only suppression record (replaces destructive FSRS mutation).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuppressionEvent {
    pub node_id: String,
    pub timestamp_ms: i64,
    /// Penalty magnitude in Q16.16 (`0..=SIF_PENALTY_CAP_Q16`).
    pub penalty_q16: i32,
    pub reason: String,
}

/// Append-only restore/re-activation record that reverses earlier suppressions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RestoreEvent {
    pub node_id: String,
    pub timestamp_ms: i64,
    /// Recovery magnitude in Q16.16 (`Q16_ONE` fully cancels all prior suppressions).
    pub recovery_q16: i32,
}

/// Rac1-inspired reversible attenuation applied to co-retrieved neighbor nodes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rac1NeighborFade {
    pub neighbor_id: String,
    pub source_suppression_ms: i64,
    /// Attenuation magnitude in Q16.16 (e.g. `0.15` = `9_830`).
    pub fade_q16: i32,
}

/// Compute the deterministic reversible SIF retrieval multiplier in Q16.16
/// (`[Q16_ONE - SIF_PENALTY_CAP_Q16 ..= Q16_ONE]`, i.e. `[13_107 ..= 65_536]`).
///
/// - Any `RestoreEvent` at `t_restore >= t_suppress` cancels or reduces prior suppressions.
/// - Suppressions within the 24h labile window apply at 75% weight so fresh suppressions
///   can settle or be undone without cliff drops; after 24h they apply at 100% weight.
/// - Total penalty (direct + Rac1 neighbor fade) is strictly capped at `SIF_PENALTY_CAP_Q16` (0.80).
#[must_use]
pub fn reversible_sif_factor_q16(
    suppressions: &[SuppressionEvent],
    restores: &[RestoreEvent],
    neighbor_fades: &[Rac1NeighborFade],
    now_ms: i64,
) -> i32 {
    let latest_full_restore_ms = restores
        .iter()
        .filter(|r| r.recovery_q16 >= Q16_ONE)
        .map(|r| r.timestamp_ms)
        .max();

    let mut total_penalty: i32 = 0;

    for ev in suppressions {
        if latest_full_restore_ms.is_some_and(|rt| rt >= ev.timestamp_ms) {
            continue;
        }
        let raw = ev.penalty_q16.clamp(0, SIF_PENALTY_CAP_Q16);
        let age_ms = now_ms.saturating_sub(ev.timestamp_ms).max(0);
        let effective = if age_ms < SIF_LABILE_WINDOW_MS {
            // Labile 24h window: 75% strength (`raw * 3 / 4`).
            (i64::from(raw) * 3 / 4) as i32
        } else {
            raw
        };
        total_penalty = total_penalty.saturating_add(effective);
    }

    for fade in neighbor_fades {
        if latest_full_restore_ms.is_some_and(|rt| rt >= fade.source_suppression_ms) {
            continue;
        }
        let raw = fade.fade_q16.clamp(0, SIF_PENALTY_CAP_Q16 / 2);
        total_penalty = total_penalty.saturating_add(raw);
    }

    for restore in restores {
        if restore.recovery_q16 > 0 && restore.recovery_q16 < Q16_ONE {
            total_penalty = total_penalty.saturating_sub(restore.recovery_q16);
        }
    }

    let clamped_penalty = total_penalty.clamp(0, SIF_PENALTY_CAP_Q16);
    Q16_ONE.saturating_sub(clamped_penalty)
}

// ============================================================================
// 5. ORTHOGONAL BITEMPORAL ALLEN INTERVAL INDEX
// ============================================================================

/// Orthogonal tension classification between two memories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensionKind {
    /// Ordered replacement: `old.valid_until` clamped to `effective_at`, not a contradiction.
    Supersedes,
    /// Genuine overlap: two live, non-superseded intervals overlap in valid time.
    Contradicts,
}

/// Half-open bitemporal validity interval `[valid_from_ms, valid_until_ms)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidityInterval {
    pub node_id: String,
    pub scope: String,
    pub valid_from_ms: i64,
    /// `None` represents `+infinity` (`i64::MAX`).
    pub valid_until_ms: Option<i64>,
    pub tx_time_ms: i64,
    pub superseded_by: Option<String>,
}

impl ValidityInterval {
    #[must_use]
    pub fn end_ms(&self) -> i64 {
        self.valid_until_ms.unwrap_or(i64::MAX)
    }

    /// Allen interval overlap check for half-open intervals `[a0, a1)` and `[b0, b1)`.
    #[must_use]
    pub fn overlaps(&self, other: &Self) -> bool {
        self.valid_from_ms < other.end_ms() && other.valid_from_ms < self.end_ms()
    }
}

/// Minimal delta pointer emitted alongside a `HeadFull` superseded chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaPointer {
    pub superseded_id: String,
    pub replaced_at_ms: i64,
}

/// Minimal-diff payload: full head record ID + pointers to superseded predecessors.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeadWithDelta {
    pub head_id: String,
    pub deltas: Vec<DeltaPointer>,
}

/// Augmented interval-tree node for $O(\log k + m)$ overlap queries.
#[derive(Debug, Clone)]
pub(super) struct IntervalTreeNode {
    pub(super) entry: ValidityInterval,
    pub(super) max_end_ms: i64,
    pub(super) left: Option<usize>,
    pub(super) right: Option<usize>,
}

/// Scope-partitioned augmented interval tree separating `Supersedes` from `Contradicts`.
#[derive(Debug, Clone, Default)]
pub struct BitemporalIntervalIndex {
    pub(super) entries: BTreeMap<(String, String), ValidityInterval>,
    pub(super) supersedes_chain: BTreeMap<String, Vec<DeltaPointer>>,
    pub(super) explicit_contradictions: BTreeSet<(String, String)>,
    /// Lazily rebuilt augmented trees per scope (`dirty` marks rebuild needed).
    pub(super) trees: BTreeMap<String, (Vec<IntervalTreeNode>, Option<usize>)>,
    pub(super) dirty_scopes: BTreeSet<String>,
}

impl BitemporalIntervalIndex {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn upsert(&mut self, interval: ValidityInterval) {
        let scope = interval.scope.clone();
        let key = (scope.clone(), interval.node_id.clone());
        self.entries.insert(key, interval);
        self.dirty_scopes.insert(scope);
    }

    /// Record an orthogonal `Supersedes` edge: atomically clamps `old.valid_until_ms`
    /// to `effective_at_ms`, marks `old.superseded_by = Some(new_id)`, and appends a
    /// `DeltaPointer` to `new_id`. Never self-cancels and never masquerades as `Contradicts`.
    pub fn record_supersedes(
        &mut self,
        scope: &str,
        new_id: &str,
        old_id: &str,
        effective_at_ms: i64,
    ) -> bool {
        if new_id == old_id {
            return false;
        }
        let key = (scope.to_string(), old_id.to_string());
        let Some(old_entry) = self.entries.get_mut(&key) else {
            return false;
        };
        let clamped_end = effective_at_ms.max(old_entry.valid_from_ms);
        old_entry.valid_until_ms = Some(clamped_end);
        old_entry.superseded_by = Some(new_id.to_string());
        self.dirty_scopes.insert(scope.to_string());

        let chain = self.supersedes_chain.entry(new_id.to_string()).or_default();
        if !chain.iter().any(|d| d.superseded_id == old_id) {
            chain.push(DeltaPointer {
                superseded_id: old_id.to_string(),
                replaced_at_ms: clamped_end,
            });
            chain.sort_by(|a, b| {
                b.replaced_at_ms
                    .cmp(&a.replaced_at_ms)
                    .then_with(|| a.superseded_id.cmp(&b.superseded_id))
            });
        }
        true
    }

    /// Record an explicit `Contradicts` relation between two nodes.
    pub fn record_contradiction(&mut self, a: &str, b: &str) {
        if a == b {
            return;
        }
        let pair = if a < b {
            (a.to_string(), b.to_string())
        } else {
            (b.to_string(), a.to_string())
        };
        self.explicit_contradictions.insert(pair);
    }

    pub(super) fn ensure_tree(&mut self, scope: &str) {
        if !self.dirty_scopes.remove(scope) && self.trees.contains_key(scope) {
            return;
        }
        let mut scope_entries: Vec<ValidityInterval> = self
            .entries
            .iter()
            .filter(|((s, _), _)| s == scope)
            .map(|(_, v)| v.clone())
            .collect();
        scope_entries.sort_by(|a, b| {
            a.valid_from_ms
                .cmp(&b.valid_from_ms)
                .then_with(|| a.node_id.cmp(&b.node_id))
        });

        let mut nodes: Vec<IntervalTreeNode> = Vec::with_capacity(scope_entries.len());
        let root = Self::build_balanced(&scope_entries, &mut nodes);
        self.trees.insert(scope.to_string(), (nodes, root));
    }

    pub(super) fn build_balanced(
        sorted: &[ValidityInterval],
        out: &mut Vec<IntervalTreeNode>,
    ) -> Option<usize> {
        if sorted.is_empty() {
            return None;
        }
        let mid = sorted.len() / 2;
        let entry = sorted.get(mid)?.clone();
        let left_slice = sorted.get(..mid).unwrap_or(&[]);
        let right_slice = sorted.get(mid + 1..).unwrap_or(&[]);
        let left = Self::build_balanced(left_slice, out);
        let right = Self::build_balanced(right_slice, out);

        let mut max_end = entry.end_ms();
        if let Some(li) = left
            && let Some(ln) = out.get(li)
        {
            max_end = max_end.max(ln.max_end_ms);
        }
        if let Some(ri) = right
            && let Some(rn) = out.get(ri)
        {
            max_end = max_end.max(rn.max_end_ms);
        }

        let idx = out.len();
        out.push(IntervalTreeNode {
            entry,
            max_end_ms: max_end,
            left,
            right,
        });
        Some(idx)
    }

    /// $O(\log k + m)$ overlap query for all intervals in `scope` overlapping `[start_ms, end_ms)`.
    pub fn query_overlaps(
        &mut self,
        scope: &str,
        start_ms: i64,
        end_ms: i64,
        include_superseded: bool,
    ) -> Vec<ValidityInterval> {
        if start_ms >= end_ms {
            return Vec::new();
        }
        self.ensure_tree(scope);
        let Some((nodes, root)) = self.trees.get(scope) else {
            return Vec::new();
        };
        let mut results = Vec::new();
        let mut stack: Vec<usize> = root.into_iter().copied().collect();
        while let Some(idx) = stack.pop() {
            let Some(node) = nodes.get(idx) else {
                continue;
            };
            // Prune entire subtree if its max_end <= query start.
            if node.max_end_ms <= start_ms {
                continue;
            }
            if let Some(left) = node.left
                && nodes.get(left).is_some_and(|l| l.max_end_ms > start_ms)
            {
                stack.push(left);
            }
            if node.entry.valid_from_ms < end_ms
                && start_ms < node.entry.end_ms()
                && (include_superseded || node.entry.superseded_by.is_none())
            {
                results.push(node.entry.clone());
            }
            if node.entry.valid_from_ms < end_ms
                && let Some(right) = node.right
            {
                stack.push(right);
            }
        }
        results.sort_by(|a, b| {
            a.valid_from_ms
                .cmp(&b.valid_from_ms)
                .then_with(|| a.node_id.cmp(&b.node_id))
        });
        results
    }

    /// Classify genuine contradictions overlapping `node_id` in `scope`:
    /// only active, non-superseded intervals overlapping `node_id` qualify.
    pub fn query_live_contradictions(
        &mut self,
        scope: &str,
        node_id: &str,
    ) -> Vec<(ValidityInterval, TensionKind)> {
        let Some(target) = self
            .entries
            .get(&(scope.to_string(), node_id.to_string()))
            .cloned()
        else {
            return Vec::new();
        };
        if target.superseded_by.is_some() {
            return Vec::new();
        }
        let overlaps = self.query_overlaps(scope, target.valid_from_ms, target.end_ms(), false);
        overlaps
            .into_iter()
            .filter(|cand| cand.node_id != node_id)
            .map(|cand| (cand, TensionKind::Contradicts))
            .collect()
    }

    /// Emit `HeadFull + DeltaPointer` minimal-diff payload for a superseding head node.
    #[must_use]
    pub fn emit_head_delta(&self, head_id: &str) -> HeadWithDelta {
        HeadWithDelta {
            head_id: head_id.to_string(),
            deltas: self
                .supersedes_chain
                .get(head_id)
                .cloned()
                .unwrap_or_default(),
        }
    }

    #[must_use]
    pub fn get(&self, scope: &str, node_id: &str) -> Option<&ValidityInterval> {
        self.entries.get(&(scope.to_string(), node_id.to_string()))
    }
}
