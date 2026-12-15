//! Shiryaev-Roberts / Page-CUSUM Optimal-Stopping Onset Detector (`Q16.16`).
//!
//! Reference: Shiryaev (1963) On Optimum Methods in Quickest Detection Problems;
//! Roberts (1966) A Comparison of Some Control Chart Procedures;
//! Page (1954) Continuous Inspection Schemes.
//!
//! Runs exact `Q16.16` Page-CUSUM over chronologically ordered candidate turns (`M <= 32`)
//! to find the last-zero-crossing maximum-likelihood onset index `nu_hat`, separating true
//! deictic onset anchors from later-session retrospective recap frames (`"since I"`,
//! `"ever since"`, `"remember"`). Fires upstream in `stage06_turn_cover_and_quota.rs` on
//! temporal queries (non-knowledge-update) right before `stage08`.

use crate::retrieval::fusion::aspect_coverage_q16::Q16_ONE;
use crate::retrieval::index::Index;
use crate::retrieval::query::QueryPlan;
use crate::retrieval::raw_tokens;

const MAX_CHRONO: usize = 32;

/// Pure-math exact `Q16.16` Page-CUSUM last-zero-crossing onset MLE `nu_hat`.
///
/// Given a chronological sequence of log-likelihood ratio increments `llr_q16[0..m]`
/// (positive when a turn strongly evidences the queried event, negative/low for background),
/// computes `S_t = max(0, S_{t-1} + llr_q16[t])` and returns the index `nu_hat` of the
/// onset immediately following the last zero-reset before the global CUSUM maximum.
pub(in crate::retrieval) fn page_cusum_onset_mle_q16(llr_q16: &[i64]) -> Option<usize> {
    let m = llr_q16.len();
    if m == 0 {
        return None;
    }
    let mut s = 0i64;
    let mut last_reset = 0usize;
    let mut best_s = 0i64;
    let mut best_onset: Option<usize> = None;

    for (t, &inc) in llr_q16.iter().enumerate() {
        let next_s = s.saturating_add(inc);
        if next_s <= 0 {
            s = 0;
            last_reset = t + 1;
        } else {
            if s == 0 {
                last_reset = t;
            }
            s = next_s;
            if s > best_s {
                best_s = s;
                best_onset = Some(last_reset);
            }
        }
    }
    best_onset
}

/// Detects closed-class retrospective recap framing in a turn body
/// (e.g., `"since I"`, `"ever since"`, `"remember when"`, `"back when"`).
fn has_retrospective_recap_frame(body: &str) -> bool {
    let toks = raw_tokens(body);
    // hardcode-scan: closed-class (retrospective temporal subordinators and deictic back-references)
    toks.windows(2).any(|w| {
        (w[0] == "ever" && w[1] == "since")
            || (w[0] == "since"
                && matches!(w[1].as_str(), "i" | "we" | "my" | "our" | "then" | "that"))
            || (w[0] == "back" && w[1] == "when")
            || (w[0] == "remember" && matches!(w[1].as_str(), "when" | "our" | "my" | "that"))
    })
}

/// Upstream `stage06` temporal onset guard: when Slot 0 on a temporal query is a later-session
/// retrospective recap frame, promotes the Page-CUSUM onset anchor `nu_hat` from Top-5 into Slot 0.
pub(in crate::retrieval) fn apply_stage06_sr_cusum_onset_seat(
    ix: &Index,
    plan: &QueryPlan,
    t_exact_mask: &[u64],
    t_scene: &[f32],
    final_turn_indices: &mut Vec<usize>,
) {
    let n = final_turn_indices.len().min(MAX_CHRONO);
    if n < 2 || ix.has_tool_calls {
        return;
    }

    let head_ti = final_turn_indices[0];
    let head_tr = &ix.turns[head_ti];
    // Fire strictly when Slot 0 carries a retrospective recap frame (never disturb direct onset anchors).
    if !has_retrospective_recap_frame(&head_tr.body_for_headers) {
        return;
    }

    let head_scene = t_scene.get(head_ti).copied().unwrap_or(0.0);
    if head_scene <= 1e-6 {
        return;
    }

    // Build chronological ordering of top candidates `(turn_idx, original_rank)`.
    let mut chrono: Vec<(usize, usize)> = final_turn_indices[..n]
        .iter()
        .copied()
        .enumerate()
        .map(|(rank, ti)| (ti, rank))
        .collect();
    chrono.sort_by_key(|&(ti, _)| (ix.session_ts[ix.turns[ti].session], ti));

    let q_mask = if plan.groups.len() >= 64 {
        u64::MAX
    } else {
        (1u64 << plan.groups.len()) - 1
    };

    // Build LLR increments around mean evidence (penalizing retrospective recap turns,
    // rewarding direct temporal/deictic onset anchors).
    let mut llr = Vec::with_capacity(chrono.len());
    for &(ti, _) in &chrono {
        let tr = &ix.turns[ti];
        let cov = (t_exact_mask.get(ti).copied().unwrap_or(0) & q_mask).count_ones() as i64;
        let sc_q = ((t_scene.get(ti).copied().unwrap_or(0.0).max(0.0) / head_scene).min(1.5)
            * (Q16_ONE as f32)) as i64;
        let mut inc = (cov * (Q16_ONE as i64 / 2))
            .saturating_add(sc_q)
            .saturating_sub(Q16_ONE as i64);
        if tr.has_temporal || !tr.resolved_timex.is_empty() {
            inc = inc.saturating_add(Q16_ONE as i64 / 3);
        }
        if has_retrospective_recap_frame(&tr.body_for_headers) || tr.is_question {
            inc = inc.saturating_sub((Q16_ONE as i64 * 3) / 4);
        }
        llr.push(inc);
    }

    let Some(onset_cidx) = page_cusum_onset_mle_q16(&llr) else {
        return;
    };
    let (onset_ti, onset_rank) = chrono[onset_cidx];
    if onset_rank == 0 || onset_rank >= 5 || onset_ti >= head_ti {
        return;
    }

    let onset_tr = &ix.turns[onset_ti];
    if onset_tr.is_question
        || onset_tr.is_backchannel
        || has_retrospective_recap_frame(&onset_tr.body_for_headers)
    {
        return;
    }
    let onset_cov = (t_exact_mask.get(onset_ti).copied().unwrap_or(0) & q_mask).count_ones();
    let onset_sc = t_scene.get(onset_ti).copied().unwrap_or(0.0);
    if onset_cov >= 1 && onset_sc >= head_scene * 0.68 {
        let winner = final_turn_indices.remove(onset_rank);
        final_turn_indices.insert(0, winner);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_cusum_pinpoints_exact_onset_after_background() {
        // Background negative LLR at 0, 1; onset eruption at index 2; continuation at 3.
        let llr = vec![
            -(Q16_ONE as i64),
            -(Q16_ONE as i64),
            Q16_ONE as i64,
            Q16_ONE as i64 / 2,
        ];
        assert_eq!(page_cusum_onset_mle_q16(&llr), Some(2));
    }

    #[test]
    fn retro_frame_detector_matches_closed_class_recaps() {
        assert!(has_retrospective_recap_frame(
            "Ever since I started painting last year, I love it."
        ));
        assert!(has_retrospective_recap_frame(
            "Remember when we went hiking at the lake?"
        ));
        assert!(!has_retrospective_recap_frame(
            "I went hiking at the lake on June 4."
        ));
    }
}
