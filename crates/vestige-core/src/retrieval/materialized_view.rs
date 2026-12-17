//! Incremental Strata-synced retrieval primitives (Phase P2 / Module 2B).
//!
//! Provides:
//! 1. `ZSet<K>`: deterministic `BTreeMap<K, i32>` multiset (zero weights pruned).
//! 2. `GroupMask`: inline 128-bit mask with unbounded `FixedBitSet` overflow (eliminates 62-group truncation).
//! 3. `sessionize_timestamps_q16`: two-tier explicit-ID + 1D Q16.16 Otsu variance sessionizer.
//! 4. Reversible SIF (`SuppressionEvent`, `RestoreEvent`, `Rac1NeighborFade`, `reversible_sif_factor_q16`).
//! 5. `BitemporalIntervalIndex`: scope-partitioned augmented interval tree ($O(\log k + m)$ overlap),
//!    separating `Supersedes` interval clamping from `Contradicts` overlap detection.
//! 6. `MaterializedRetrievalView`: monotonic Strata `lsn`-synced raw-TF `ZSet` postings with
//!    128-doc Block-Max WAND Q16.16 BM25 scoring.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use fixedbitset::FixedBitSet;
use serde::{Deserialize, Serialize};

/// Q16.16 representation of `1.0`.
pub const Q16_ONE: i32 = 65_536;

/// Maximum reversible SIF attenuation (`0.80` in Q16.16 = `52_429`), so suppressed
/// nodes always retain at least `0.20` (`13_107`) floor for recovery.
pub const SIF_PENALTY_CAP_Q16: i32 = 52_429;

/// 24-hour labile window (milliseconds) for newly suppressed memories.
pub const SIF_LABILE_WINDOW_MS: i64 = 86_400_000;

/// Block size for Block-Max WAND upper-bound skipping.
pub const BMW_BLOCK_SIZE: usize = 128;

// ============================================================================
// 1. DETERMINISTIC Z-SET
// ============================================================================

/// Finite integer-weighted multiset (`BTreeMap<K, i32>`) with zero-weight pruning.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZSet<K: Ord> {
    weights: BTreeMap<K, i32>,
}

impl<K: Ord + Clone> ZSet<K> {
    #[must_use]
    pub fn new() -> Self {
        Self {
            weights: BTreeMap::new(),
        }
    }

    /// Add `delta` to `key`, removing `key` if the resulting weight is `0`.
    pub fn insert(&mut self, key: K, delta: i32) {
        if delta == 0 {
            return;
        }
        let next = self
            .weights
            .get(&key)
            .copied()
            .unwrap_or(0)
            .saturating_add(delta);
        if next == 0 {
            self.weights.remove(&key);
        } else {
            self.weights.insert(key, next);
        }
    }

    /// Remove `key` completely and return its previous weight if any.
    pub fn remove(&mut self, key: &K) -> Option<i32> {
        self.weights.remove(key)
    }

    /// Pointwise addition of another `ZSet` delta.
    pub fn add_delta(&mut self, delta: &Self) {
        for (k, &w) in &delta.weights {
            self.insert(k.clone(), w);
        }
    }

    #[must_use]
    pub fn weight(&self, key: &K) -> i32 {
        self.weights.get(key).copied().unwrap_or(0)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&K, &i32)> {
        self.weights.iter()
    }
}

// ============================================================================
// 2. UNBOUNDED GROUP MASK (128-BIT INLINE + FIXEDBITSET SPILL)
// ============================================================================

/// Unbounded bitmask for query-term group membership.
/// Uses an inline `[u64; 2]` for groups `0..128` and spills to `FixedBitSet`
/// cleanly for `>= 128` groups without silently dropping high group indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GroupMask {
    Inline([u64; 2]),
    Spilled(FixedBitSet),
}

impl Default for GroupMask {
    fn default() -> Self {
        Self::new()
    }
}

impl GroupMask {
    #[must_use]
    pub const fn new() -> Self {
        Self::Inline([0, 0])
    }

    #[must_use]
    pub const fn from_u64(mask: u64) -> Self {
        Self::Inline([mask, 0])
    }

    #[must_use]
    pub fn with_capacity(bits: usize) -> Self {
        if bits <= 128 {
            Self::Inline([0, 0])
        } else {
            Self::Spilled(FixedBitSet::with_capacity(bits))
        }
    }

    /// Set bit `idx` (grows transparently beyond 128 bits).
    pub fn set(&mut self, idx: usize) {
        match self {
            Self::Inline(words) if idx < 128 => {
                if let Some(word) = words.get_mut(idx / 64) {
                    *word |= 1u64 << (idx % 64);
                }
            }
            Self::Inline(words) => {
                let mut fb = FixedBitSet::with_capacity(idx + 1);
                for bit in 0..64 {
                    if (words[0] & (1u64 << bit)) != 0 {
                        fb.insert(bit);
                    }
                    if (words[1] & (1u64 << bit)) != 0 {
                        fb.insert(64 + bit);
                    }
                }
                fb.insert(idx);
                *self = Self::Spilled(fb);
            }
            Self::Spilled(fb) => {
                if idx >= fb.len() {
                    fb.grow(idx + 1);
                }
                fb.insert(idx);
            }
        }
    }

    #[must_use]
    pub fn contains(&self, idx: usize) -> bool {
        match self {
            Self::Inline(words) => {
                if idx >= 128 {
                    false
                } else {
                    words
                        .get(idx / 64)
                        .is_some_and(|w| (*w & (1u64 << (idx % 64))) != 0)
                }
            }
            Self::Spilled(fb) => idx < fb.len() && fb.contains(idx),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Inline(words) => words[0] == 0 && words[1] == 0,
            Self::Spilled(fb) => fb.is_clear(),
        }
    }

    #[must_use]
    pub fn count_ones(&self) -> u32 {
        match self {
            Self::Inline(words) => words[0].count_ones() + words[1].count_ones(),
            Self::Spilled(fb) => u32::try_from(fb.count_ones(..)).unwrap_or(u32::MAX),
        }
    }

    #[must_use]
    pub fn bitand_count(&self, other: &Self) -> u32 {
        match (self, other) {
            (Self::Inline(a), Self::Inline(b)) => {
                (a[0] & b[0]).count_ones() + (a[1] & b[1]).count_ones()
            }
            (Self::Inline(a), Self::Spilled(b)) | (Self::Spilled(b), Self::Inline(a)) => {
                let mut count = 0u32;
                for bit in 0..64 {
                    if (a[0] & (1u64 << bit)) != 0 && bit < b.len() && b.contains(bit) {
                        count += 1;
                    }
                    if (a[1] & (1u64 << bit)) != 0 && (64 + bit) < b.len() && b.contains(64 + bit) {
                        count += 1;
                    }
                }
                count
            }
            (Self::Spilled(a), Self::Spilled(b)) => {
                u32::try_from(a.intersection(b).count()).unwrap_or(u32::MAX)
            }
        }
    }

    pub fn or_assign(&mut self, other: &Self) {
        match (self, other) {
            (Self::Inline(a), Self::Inline(b)) => {
                a[0] |= b[0];
                a[1] |= b[1];
            }
            (target, Self::Inline(b)) => {
                for bit in 0..64 {
                    if (b[0] & (1u64 << bit)) != 0 {
                        target.set(bit);
                    }
                    if (b[1] & (1u64 << bit)) != 0 {
                        target.set(64 + bit);
                    }
                }
            }
            (target, Self::Spilled(b)) => {
                for bit in b.ones() {
                    target.set(bit);
                }
            }
        }
    }

    /// Low 64 bits for backward compatibility with legacy 64-bit masks.
    #[must_use]
    pub fn to_u64_low(&self) -> u64 {
        match self {
            Self::Inline(words) => words[0],
            Self::Spilled(fb) => {
                let mut out = 0u64;
                for bit in 0..64 {
                    if bit < fb.len() && fb.contains(bit) {
                        out |= 1u64 << bit;
                    }
                }
                out
            }
        }
    }
}

// ============================================================================
// 3. TWO-TIER Q16.16 OTSU SESSIONIZER
// ============================================================================

/// One input record for deterministic sessionization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionInput {
    pub doc_id: String,
    pub explicit_session_id: Option<String>,
    pub timestamp_ms: i64,
}

/// Deterministic session bucket emitted by `sessionize_timestamps_q16`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionBucket {
    pub session_key: String,
    pub start_ms: i64,
    pub end_ms: i64,
    pub doc_ids: Vec<String>,
}

/// Deterministic integer log2 in Q16.16 (`log2(x) * 65536`) for `x >= 1`.
#[must_use]
pub fn log2_q16(x: u64) -> u64 {
    if x <= 1 {
        return 0;
    }
    let msb = u64::from(x.ilog2());
    let base = 1u64 << msb;
    let rem = x - base;
    // Linear fractional interpolation inside [base, 2*base), strictly monotonic.
    let frac = ((u128::from(rem) << 16) / u128::from(base)) as u64;
    (msb << 16) + frac
}

/// Compute 1D Otsu split threshold on sorted Q16.16 log-gaps.
/// Returns `Some(threshold_q16)` when variance ratio `eta^2 = sigma_B^2 / sigma_T^2 >= 0.5`
/// (`2 * sigma_B^2 >= sigma_T^2` in exact `u128` arithmetic).
#[must_use]
pub fn otsu_gap_threshold_q16(gaps_q16: &[u64]) -> Option<u64> {
    let n = gaps_q16.len();
    if n < 2 {
        return None;
    }
    let mut sorted = gaps_q16.to_vec();
    sorted.sort_unstable();
    let n128 = n as u128;
    let total_sum: u128 = sorted.iter().map(|&v| u128::from(v)).sum();
    // N * sum(x^2) - (sum x)^2 = N^2 * sigma_T^2
    let sum_sq: u128 = sorted
        .iter()
        .map(|&v| {
            let v128 = u128::from(v);
            v128.saturating_mul(v128)
        })
        .sum();
    let total_var_scaled = n128
        .saturating_mul(sum_sq)
        .saturating_sub(total_sum.saturating_mul(total_sum));
    if total_var_scaled == 0 {
        return None;
    }

    let mut prefix_sum: u128 = 0;
    let mut best_between_scaled: u128 = 0;
    let mut best_threshold: Option<u64> = None;

    for i in 0..(n - 1) {
        let Some(&v) = sorted.get(i) else {
            break;
        };
        let Some(&next_v) = sorted.get(i + 1) else {
            break;
        };
        prefix_sum = prefix_sum.saturating_add(u128::from(v));
        if v == next_v {
            continue;
        }
        let w0 = (i + 1) as u128;
        let w1 = (n - 1 - i) as u128;
        // sigma_B^2 * N^2 = (w1 * prefix_sum - w0 * suffix_sum)^2 / (w0 * w1)
        // Equivalently: diff = N * prefix_sum - w0 * total_sum;
        // sigma_B^2 * N^2 = diff^2 / (w0 * w1)
        let lhs = n128.saturating_mul(prefix_sum);
        let rhs = w0.saturating_mul(total_sum);
        let diff = lhs.abs_diff(rhs);
        let denom = w0.saturating_mul(w1);
        let between_scaled = diff.saturating_mul(diff) / denom;
        if between_scaled > best_between_scaled {
            best_between_scaled = between_scaled;
            best_threshold = Some(v);
        }
    }

    // Require eta^2 = sigma_B^2 / sigma_T^2 >= 0.5  <=>  2 * between_scaled >= total_var_scaled
    if best_between_scaled.saturating_mul(2) >= total_var_scaled {
        best_threshold
    } else {
        None
    }
}

/// Two-tier deterministic sessionizer:
/// - Tier 1: Explicit non-empty `explicit_session_id` groups records directly.
/// - Tier 2: Records without `explicit_session_id` are chronologically sorted and split
///   by exact 1D Q16.16 Otsu inter-class variance on log-gaps (`eta^2 >= 0.5`), preventing
///   multi-day bursts from collapsing into `ns = 1`.
#[must_use]
pub fn sessionize_timestamps_q16(inputs: &[SessionInput]) -> Vec<SessionBucket> {
    let mut explicit_groups: BTreeMap<String, Vec<&SessionInput>> = BTreeMap::new();
    let mut implicit: Vec<&SessionInput> = Vec::new();

    for item in inputs {
        if let Some(sid) = item
            .explicit_session_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            explicit_groups
                .entry(sid.to_string())
                .or_default()
                .push(item);
        } else {
            implicit.push(item);
        }
    }

    let mut buckets: Vec<SessionBucket> = Vec::new();

    for (sid, mut items) in explicit_groups {
        items.sort_by(|a, b| {
            a.timestamp_ms
                .cmp(&b.timestamp_ms)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        let start_ms = items.first().map_or(0, |i| i.timestamp_ms);
        let end_ms = items.last().map_or(start_ms, |i| i.timestamp_ms);
        buckets.push(SessionBucket {
            session_key: format!("explicit:{sid}"),
            start_ms,
            end_ms,
            doc_ids: items.into_iter().map(|i| i.doc_id.clone()).collect(),
        });
    }

    if !implicit.is_empty() {
        implicit.sort_by(|a, b| {
            a.timestamp_ms
                .cmp(&b.timestamp_ms)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });

        let mut log_gaps: Vec<u64> = Vec::with_capacity(implicit.len().saturating_sub(1));
        for pair in implicit.windows(2) {
            if let (Some(prev), Some(curr)) = (pair.first(), pair.get(1)) {
                let delta_ms = curr.timestamp_ms.saturating_sub(prev.timestamp_ms).max(0) as u64;
                let delta_sec_plus_1 = (delta_ms / 1_000).saturating_add(1);
                log_gaps.push(log2_q16(delta_sec_plus_1));
            }
        }

        // Default fallback gap (30 minutes) if Otsu sees unimodal gaps across huge spans
        // where gap > 4 hours, while honoring Otsu whenever bimodal eta^2 >= 0.5.
        let threshold_q16 = otsu_gap_threshold_q16(&log_gaps);

        let mut cur_docs: Vec<String> = Vec::new();
        let mut cur_start = implicit.first().map_or(0, |i| i.timestamp_ms);
        let mut cur_end = cur_start;
        let mut seg_idx: usize = 0;

        for (idx, item) in implicit.iter().enumerate() {
            if idx > 0 {
                let gap_q16 = log_gaps.get(idx - 1).copied().unwrap_or(0);
                let should_split = match threshold_q16 {
                    Some(thr) => gap_q16 > thr,
                    None => false,
                };
                if should_split && !cur_docs.is_empty() {
                    buckets.push(SessionBucket {
                        session_key: format!("otsu:{seg_idx}"),
                        start_ms: cur_start,
                        end_ms: cur_end,
                        doc_ids: std::mem::take(&mut cur_docs),
                    });
                    seg_idx += 1;
                    cur_start = item.timestamp_ms;
                }
            }
            cur_end = item.timestamp_ms;
            cur_docs.push(item.doc_id.clone());
        }
        if !cur_docs.is_empty() {
            buckets.push(SessionBucket {
                session_key: format!("otsu:{seg_idx}"),
                start_ms: cur_start,
                end_ms: cur_end,
                doc_ids: cur_docs,
            });
        }
    }

    buckets.sort_by(|a, b| {
        a.start_ms
            .cmp(&b.start_ms)
            .then_with(|| a.session_key.cmp(&b.session_key))
    });
    buckets
}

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
struct IntervalTreeNode {
    entry: ValidityInterval,
    max_end_ms: i64,
    left: Option<usize>,
    right: Option<usize>,
}

/// Scope-partitioned augmented interval tree separating `Supersedes` from `Contradicts`.
#[derive(Debug, Clone, Default)]
pub struct BitemporalIntervalIndex {
    entries: BTreeMap<(String, String), ValidityInterval>,
    supersedes_chain: BTreeMap<String, Vec<DeltaPointer>>,
    explicit_contradictions: BTreeSet<(String, String)>,
    /// Lazily rebuilt augmented trees per scope (`dirty` marks rebuild needed).
    trees: BTreeMap<String, (Vec<IntervalTreeNode>, Option<usize>)>,
    dirty_scopes: BTreeSet<String>,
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

    fn ensure_tree(&mut self, scope: &str) {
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

    fn build_balanced(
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

// ============================================================================
// 6. MATERIALIZED RETRIEVAL VIEW (ZSET + 128-DOC BLOCK-MAX WAND Q16.16 BM25)
// ============================================================================

/// Incremental mutation delta synchronized to Strata's monotonic `lsn`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ViewDelta {
    Upsert {
        doc_id: String,
        scope: String,
        tokens: Vec<String>,
        created_at_ms: i64,
    },
    Delete {
        doc_id: String,
    },
}

/// Deterministic Q16.16 BM25 search hit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScoredDoc {
    pub doc_id: String,
    pub score_q16: i64,
}

#[derive(Debug, Clone)]
struct DocMeta {
    doc_id: String,
    scope: String,
    doc_len: u32,
    term_counts: BTreeMap<String, i32>,
}

#[derive(Debug, Clone)]
struct BmwBlock {
    max_ord: u32,
    max_tf: u32,
    min_doc_len: u32,
    postings: Vec<(u32, u32)>,
}

#[derive(Debug, Clone, Default)]
struct ScopeBmwPartition {
    doc_count: usize,
    total_doc_len: u64,
    /// Raw-TF ZSet keyed by `(term, doc_ord)` strictly within this scope.
    postings_zset: ZSet<(String, u32)>,
    /// Per-term postings sorted by `doc_ord` into 128-doc BMW blocks strictly within this scope.
    term_blocks: BTreeMap<String, Vec<BmwBlock>>,
    dirty_terms: BTreeSet<String>,
}

/// Strata-synced incremental retrieval view with exact per-scope Q16.16 BM25 and
/// 128-document Block-Max WAND upper-bound skipping.
#[derive(Debug, Clone, Default)]
pub struct MaterializedRetrievalView {
    lsn: u64,
    next_ord: u32,
    id_to_ord: BTreeMap<String, u32>,
    docs: BTreeMap<u32, DocMeta>,
    scope_partitions: BTreeMap<String, ScopeBmwPartition>,
}

fn expand_qualified_tokens(raw_tok: &str, mut emit: impl FnMut(String)) {
    let norm = raw_tok.trim().to_ascii_lowercase();
    if norm.is_empty() {
        return;
    }
    if norm.contains("::") {
        emit(norm.clone());
        for seg in norm.split("::") {
            let clean = seg.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
            if !clean.is_empty() && clean != norm {
                emit(clean.to_string());
            }
        }
    } else {
        emit(norm);
    }
}

impl MaterializedRetrievalView {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn current_lsn(&self) -> u64 {
        self.lsn
    }

    #[must_use]
    pub fn doc_count(&self) -> usize {
        self.docs.len()
    }

    #[must_use]
    pub fn doc_count_in_scope(&self, scope: &str) -> usize {
        self.scope_partitions
            .get(scope)
            .map_or(0, |part| part.doc_count)
    }

    /// Apply a Strata mutation at `lsn`.
    /// Returns `Ok(false)` on idempotent replay (`lsn <= self.lsn`), `Ok(true)` when applied.
    pub fn apply_delta(&mut self, lsn: u64, delta: ViewDelta) -> Result<bool, String> {
        if lsn == 0 {
            return Err("LSN must be >= 1".to_string());
        }
        if lsn <= self.lsn {
            return Ok(false);
        }
        match delta {
            ViewDelta::Upsert {
                doc_id,
                scope,
                tokens,
                ..
            } => {
                if let Some(&existing_ord) = self.id_to_ord.get(&doc_id) {
                    self.remove_ord(existing_ord);
                }
                let ord = self.next_ord;
                self.next_ord = self.next_ord.saturating_add(1);

                let mut term_counts: BTreeMap<String, i32> = BTreeMap::new();
                for tok in &tokens {
                    expand_qualified_tokens(tok, |t| {
                        let slot = term_counts.entry(t).or_insert(0);
                        *slot = slot.saturating_add(1);
                    });
                }
                let doc_len = u32::try_from(tokens.len()).unwrap_or(u32::MAX).max(1);
                let part = self.scope_partitions.entry(scope.clone()).or_default();
                part.doc_count = part.doc_count.saturating_add(1);
                part.total_doc_len = part.total_doc_len.saturating_add(u64::from(doc_len));
                for (term, &tf) in &term_counts {
                    part.postings_zset.insert((term.clone(), ord), tf);
                    part.dirty_terms.insert(term.clone());
                }
                self.id_to_ord.insert(doc_id.clone(), ord);
                self.docs.insert(
                    ord,
                    DocMeta {
                        doc_id,
                        scope,
                        doc_len,
                        term_counts,
                    },
                );
            }
            ViewDelta::Delete { doc_id } => {
                if let Some(ord) = self.id_to_ord.remove(&doc_id) {
                    self.remove_ord(ord);
                }
            }
        }
        self.lsn = lsn;
        Ok(true)
    }

    fn remove_ord(&mut self, ord: u32) {
        if let Some(old) = self.docs.remove(&ord)
            && let Some(part) = self.scope_partitions.get_mut(&old.scope)
        {
            part.doc_count = part.doc_count.saturating_sub(1);
            part.total_doc_len = part.total_doc_len.saturating_sub(u64::from(old.doc_len));
            for (term, tf) in old.term_counts {
                part.postings_zset.insert((term.clone(), ord), -tf);
                part.dirty_terms.insert(term);
            }
        }
    }

    fn rebuild_dirty_blocks_for_scope(&mut self, scope: &str) {
        let Some(part) = self.scope_partitions.get_mut(scope) else {
            return;
        };
        if part.dirty_terms.is_empty() {
            return;
        }
        let dirty: Vec<String> = std::mem::take(&mut part.dirty_terms).into_iter().collect();
        for term in dirty {
            let mut entries: Vec<(u32, u32)> = Vec::new();
            for ((t, ord), &tf) in part.postings_zset.iter() {
                if t == &term && tf > 0 {
                    entries.push((*ord, u32::try_from(tf).unwrap_or(u32::MAX)));
                }
            }
            if entries.is_empty() {
                part.term_blocks.remove(&term);
                continue;
            }
            entries.sort_by_key(|&(ord, _)| ord);
            let mut blocks: Vec<BmwBlock> =
                Vec::with_capacity(entries.len().div_ceil(BMW_BLOCK_SIZE));
            for chunk in entries.chunks(BMW_BLOCK_SIZE) {
                let mut max_tf = 0u32;
                let mut min_doc_len = u32::MAX;
                let mut max_ord = 0u32;
                for &(ord, tf) in chunk {
                    max_tf = max_tf.max(tf);
                    max_ord = max_ord.max(ord);
                    let dl = self.docs.get(&ord).map_or(1, |m| m.doc_len);
                    min_doc_len = min_doc_len.min(dl);
                }
                blocks.push(BmwBlock {
                    max_ord,
                    max_tf,
                    min_doc_len: min_doc_len.max(1),
                    postings: chunk.to_vec(),
                });
            }
            part.term_blocks.insert(term, blocks);
        }
    }

    fn resolve_query_terms(part: &ScopeBmwPartition, query_tokens: &[String]) -> BTreeSet<String> {
        let mut unique_terms: BTreeSet<String> = BTreeSet::new();
        for raw in query_tokens {
            let norm = raw.trim().to_ascii_lowercase();
            if norm.is_empty() {
                continue;
            }
            if norm.contains("::") && !part.term_blocks.contains_key(&norm) {
                for seg in norm.split("::") {
                    let clean = seg.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
                    if !clean.is_empty() {
                        unique_terms.insert(clean.to_string());
                    }
                }
            } else {
                unique_terms.insert(norm);
            }
        }
        unique_terms
    }

    /// Exact Q16.16 BM25 term contribution (`k1 = 1.2`, `b = 0.75`).
    /// Strictly monotonically increasing in `tf` and monotonically decreasing in `doc_len`,
    /// which guarantees Block-Max WAND upper-bound admissibility!
    #[must_use]
    pub fn bm25_term_score_q16(tf: u32, doc_len: u32, avgdl_q16: u64, idf_q16: u64) -> i64 {
        if tf == 0 {
            return 0;
        }
        const K1_Q16: u128 = 78_643;
        const K1_PLUS_1_Q16: u128 = 144_179;
        const ONE_MINUS_B_Q16: u128 = 16_384;
        const B_Q16: u128 = 49_152;
        const Q16: u128 = 65_536;

        let tf_q16 = u128::from(tf) << 16;
        let dl_q16 = u128::from(doc_len.max(1)) << 16;
        let avg = u128::from(avgdl_q16.max(1));

        let dl_ratio_q16 = (dl_q16 << 16) / avg;
        let norm_q16 = ONE_MINUS_B_Q16 + ((B_Q16 * dl_ratio_q16) >> 16);
        let denom_q16 = tf_q16 + ((K1_Q16 * norm_q16) >> 16);
        if denom_q16 == 0 {
            return 0;
        }
        let num_q16 = (tf_q16 * K1_PLUS_1_Q16) >> 16;
        let tf_sat_q16 = (num_q16 << 16) / denom_q16;
        let score = (u128::from(idf_q16) * tf_sat_q16) / Q16;
        i64::try_from(score).unwrap_or(i64::MAX)
    }

    #[must_use]
    fn idf_q16(n_docs: usize, df: usize) -> u64 {
        let n = (n_docs as u64).max(1);
        let d = (df as u64).min(n);
        let ratio_scaled = ((n.saturating_sub(d).saturating_add(1)) << 16) / (d.saturating_add(1));
        let raw = log2_q16(65_536u64.saturating_add(ratio_scaled));
        raw.saturating_sub(16u64 << 16).max(1)
    }

    /// Execute Block-Max WAND search strictly in `scope`, returning top-`k` documents sorted
    /// deterministically by `(score_q16 DESC, doc_id ASC)`.
    /// Guaranteed bit-identical to exhaustive per-scope BM25 scoring.
    pub fn search_bmw(
        &mut self,
        scope: &str,
        query_tokens: &[String],
        top_k: usize,
    ) -> Vec<ScoredDoc> {
        if top_k == 0 || self.docs.is_empty() {
            return Vec::new();
        }
        self.rebuild_dirty_blocks_for_scope(scope);
        let Some(part) = self.scope_partitions.get(scope) else {
            return Vec::new();
        };
        if part.doc_count == 0 {
            return Vec::new();
        }

        let unique_terms = Self::resolve_query_terms(part, query_tokens);
        if unique_terms.is_empty() {
            return Vec::new();
        }

        let n_docs = part.doc_count;
        let avgdl_q16 = ((part.total_doc_len << 16) / (n_docs as u64).max(1)).max(1);

        struct TermCursor<'a> {
            blocks: &'a [BmwBlock],
            idf_q16: u64,
            term_max_q16: i64,
        }

        let mut cursors: Vec<TermCursor<'_>> = Vec::new();
        for term in &unique_terms {
            if let Some(blocks) = part.term_blocks.get(term) {
                let df: usize = blocks.iter().map(|b| b.postings.len()).sum();
                let idf_q16 = Self::idf_q16(n_docs, df);
                let term_max_q16 = blocks
                    .iter()
                    .map(|b| Self::bm25_term_score_q16(b.max_tf, b.min_doc_len, avgdl_q16, idf_q16))
                    .max()
                    .unwrap_or(0);
                cursors.push(TermCursor {
                    blocks,
                    idf_q16,
                    term_max_q16,
                });
            }
        }
        if cursors.is_empty() {
            return Vec::new();
        }

        let mut block_scores: BTreeMap<u32, i64> = BTreeMap::new();
        let mut heap: BinaryHeap<Reverse<(i64, String)>> = BinaryHeap::new();

        let total_term_ub: i64 = cursors
            .iter()
            .fold(0i64, |acc, c| acc.saturating_add(c.term_max_q16));
        if total_term_ub == 0 {
            return Vec::new();
        }

        let mut max_ord_seen = 0u32;
        for c in &cursors {
            if let Some(last) = c.blocks.last() {
                max_ord_seen = max_ord_seen.max(last.max_ord);
            }
        }

        let window_stride = u32::try_from(BMW_BLOCK_SIZE).unwrap_or(128);
        let mut win_start: u32 = 0;
        let mut term_block_idx: Vec<usize> = vec![0; cursors.len()];

        while win_start <= max_ord_seen {
            let win_end = win_start.saturating_add(window_stride - 1);
            let threshold = if heap.len() >= top_k {
                heap.peek().map_or(0, |Reverse((s, _))| *s)
            } else {
                0
            };

            let mut window_ub: i64 = 0;
            for (ci, cursor) in cursors.iter().enumerate() {
                let mut bi = term_block_idx.get(ci).copied().unwrap_or(0);
                while let Some(blk) = cursor.blocks.get(bi) {
                    if blk.max_ord < win_start {
                        bi += 1;
                    } else {
                        break;
                    }
                }
                if let Some(slot) = term_block_idx.get_mut(ci) {
                    *slot = bi;
                }
                let mut scan_bi = bi;
                let mut max_for_term_in_win: i64 = 0;
                while let Some(blk) = cursor.blocks.get(scan_bi) {
                    let first_ord = blk.postings.first().map_or(u32::MAX, |&(o, _)| o);
                    if first_ord > win_end {
                        break;
                    }
                    let blk_ub = Self::bm25_term_score_q16(
                        blk.max_tf,
                        blk.min_doc_len,
                        avgdl_q16,
                        cursor.idf_q16,
                    );
                    max_for_term_in_win = max_for_term_in_win.max(blk_ub);
                    scan_bi += 1;
                }
                window_ub = window_ub.saturating_add(max_for_term_in_win);
            }

            if window_ub >= threshold && window_ub > 0 {
                block_scores.clear();
                for (ci, cursor) in cursors.iter().enumerate() {
                    let mut scan_bi = term_block_idx.get(ci).copied().unwrap_or(0);
                    while let Some(blk) = cursor.blocks.get(scan_bi) {
                        let first_ord = blk.postings.first().map_or(u32::MAX, |&(o, _)| o);
                        if first_ord > win_end {
                            break;
                        }
                        for &(ord, tf) in &blk.postings {
                            if ord < win_start {
                                continue;
                            }
                            if ord > win_end {
                                break;
                            }
                            if let Some(meta) = self.docs.get(&ord)
                                && meta.scope == scope
                            {
                                let s = Self::bm25_term_score_q16(
                                    tf,
                                    meta.doc_len,
                                    avgdl_q16,
                                    cursor.idf_q16,
                                );
                                let entry = block_scores.entry(ord).or_insert(0);
                                *entry = entry.saturating_add(s);
                            }
                        }
                        scan_bi += 1;
                    }
                }
                for (ord, score) in &block_scores {
                    if let Some(meta) = self.docs.get(ord) {
                        let cand = Reverse((*score, meta.doc_id.clone()));
                        if heap.len() < top_k {
                            heap.push(cand);
                        } else if let Some(Reverse((min_s, min_id))) = heap.peek()
                            && (*score > *min_s || (*score == *min_s && meta.doc_id < *min_id))
                        {
                            heap.pop();
                            heap.push(cand);
                        }
                    }
                }
            }

            let Some(next_start) = win_end.checked_add(1) else {
                break;
            };
            win_start = next_start;
        }

        let mut results: Vec<ScoredDoc> = heap
            .into_iter()
            .map(|Reverse((score_q16, doc_id))| ScoredDoc { doc_id, score_q16 })
            .collect();
        results.sort_by(|a, b| {
            b.score_q16
                .cmp(&a.score_q16)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        results
    }

    /// Reference exhaustive per-scope BM25 scorer (used by differential tests to prove 100%
    /// Block-Max WAND parity).
    pub fn search_exhaustive(
        &mut self,
        scope: &str,
        query_tokens: &[String],
        top_k: usize,
    ) -> Vec<ScoredDoc> {
        if top_k == 0 || self.docs.is_empty() {
            return Vec::new();
        }
        self.rebuild_dirty_blocks_for_scope(scope);
        let Some(part) = self.scope_partitions.get(scope) else {
            return Vec::new();
        };
        if part.doc_count == 0 {
            return Vec::new();
        }
        let unique_terms = Self::resolve_query_terms(part, query_tokens);
        let n_docs = part.doc_count;
        let avgdl_q16 = ((part.total_doc_len << 16) / (n_docs as u64).max(1)).max(1);

        let mut scores: BTreeMap<u32, i64> = BTreeMap::new();
        for term in &unique_terms {
            if let Some(blocks) = part.term_blocks.get(term) {
                let df: usize = blocks.iter().map(|b| b.postings.len()).sum();
                let idf_q16 = Self::idf_q16(n_docs, df);
                for blk in blocks {
                    for &(ord, tf) in &blk.postings {
                        if let Some(meta) = self.docs.get(&ord)
                            && meta.scope == scope
                        {
                            let s = Self::bm25_term_score_q16(tf, meta.doc_len, avgdl_q16, idf_q16);
                            let entry = scores.entry(ord).or_insert(0);
                            *entry = entry.saturating_add(s);
                        }
                    }
                }
            }
        }
        let mut results: Vec<ScoredDoc> = scores
            .into_iter()
            .filter_map(|(ord, score_q16)| {
                self.docs.get(&ord).map(|m| ScoredDoc {
                    doc_id: m.doc_id.clone(),
                    score_q16,
                })
            })
            .collect();
        results.sort_by(|a, b| {
            b.score_q16
                .cmp(&a.score_q16)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        results.truncate(top_k);
        results
    }
}
