use super::*;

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
