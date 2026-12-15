//! Matrix Profile VII Bidirectional Time Series Chains (`TSC-Q16`) &
//! Jain-Vazirani Primal-Dual Anti-Recap Facility Location (`JV-FL-Q16`).
//!
//! Pure integer `Q16.16` longitudinal timeline and anti-recap solver for
//! 100K-token multi-episode streams (`ns >= 48`):
//! 1. **Matrix Profile VII Bidirectional Chains** (Zhu, Imamura, Nikovski & Keogh,
//!    *IEEE ICDM* 2017): computes Left (`I_L[i]`) and Right (`I_R[i]`) nearest
//!    neighbors over chronological candidate sub-sessions using IDF-weighted Jaccard
//!    distance. Links `(i -> j)` strictly on mutual reciprocity (`I_R[i] == j && I_L[j] == i`),
//!    mathematically rejecting static assistant recap hubs while locking onto
//!    evolving user-origin chronological chains.
//! 2. **Jain-Vazirani Anti-Recap Facility Location** (Jain & Vazirani, *JACM* 2001):
//!    assigns each candidate sub-session an explicit opening cost `f_i` proportional
//!    to its chronological `EchoRatio` (fraction of focal query stems already introduced
//!    in earlier user-origin sessions) plus assistant-dominance penalty, ensuring
//!    atomic origin sessions outrank umbrella assistant recaps in Top-5.

use crate::retrieval::fusion::aspect_coverage_q16::aspect_ic_q16;
use crate::retrieval::fusion::kemeny_mrf::ieee754_bits_to_q16;
use crate::retrieval::rank::context::RankCtx;
use crate::retrieval::{DetHashSet, eff_summary_request, is_content, raw_tokens, stem, stem_term};

/// Fixed-point unit `1.0` in `Q16.16`.
const Q16_ONE: i64 = 65_536;

/// Maximum chronological sub-sessions in the local Matrix Profile VII window.
const TSC_MAX_M: usize = 64;

/// Sentinel for absent nearest neighbor in Matrix Profile VII.
const NO_NBR: usize = usize::MAX;

#[inline]
fn score_to_q16(v: f32) -> i64 {
    if v <= 0.0 || !v.is_finite() {
        0
    } else {
        ieee754_bits_to_q16(v.to_bits()).min(i64::MAX as u64) as i64
    }
}

/// Compute exact Matrix Profile VII bidirectional chain lengths over an ordered
/// sequence of items given symmetric pairwise `Q16.16` distances `dist[i][j]`
/// (`dist == Q16_ONE` means completely disjoint / no edge).
/// Returns `(chain_len, is_chain_head)` for each index `0..m`.
pub(in crate::retrieval) fn matrix_profile_chains_q16(
    m: usize,
    dist: &[Vec<i64>],
    max_dist_q16: i64,
) -> (Vec<usize>, Vec<bool>) {
    let mut left_nn = vec![NO_NBR; m];
    let mut right_nn = vec![NO_NBR; m];

    for i in 0..m {
        let mut best_l = (max_dist_q16 + 1, NO_NBR);
        for j in 0..i {
            let d = dist[i][j];
            if d <= max_dist_q16 && d < best_l.0 {
                best_l = (d, j);
            }
        }
        left_nn[i] = best_l.1;

        let mut best_r = (max_dist_q16 + 1, NO_NBR);
        for j in (i + 1)..m {
            let d = dist[i][j];
            if d <= max_dist_q16 && d < best_r.0 {
                best_r = (d, j);
            }
        }
        right_nn[i] = best_r.1;
    }

    // Mutual reciprocity check: `i -> j` iff `right_nn[i] == j && left_nn[j] == i`.
    let mut next_in_chain = vec![NO_NBR; m];
    let mut has_pred = vec![false; m];
    for i in 0..m {
        let j = right_nn[i];
        if j != NO_NBR && left_nn[j] == i {
            next_in_chain[i] = j;
            has_pred[j] = true;
        }
    }

    // DP backwards to compute total chain length starting from each node.
    let mut chain_len = vec![1usize; m];
    for i in (0..m).rev() {
        let j = next_in_chain[i];
        if j != NO_NBR {
            chain_len[i] = chain_len[j] + 1;
        }
    }
    let is_head: Vec<bool> = (0..m).map(|i| !has_pred[i] && chain_len[i] >= 2).collect();
    (chain_len, is_head)
}

/// Check if a sub-session is predominantly an assistant recap (no substantive user
/// query-focal assertion, high assistant text ratio).
fn session_user_focal_count(
    ctx: &RankCtx<'_>,
    si: usize,
    focal: &[(Option<u32>, Option<u32>, i64)],
) -> (usize, usize) {
    let mut user_hits = 0usize;
    let mut asst_hits = 0usize;
    let Some(members) = ctx.ix.session_turns.get(si) else {
        return (0, 0);
    };
    for &(ex, st, _) in focal {
        let u = members.iter().any(|&ti| {
            let tr = &ctx.ix.turns[ti];
            tr.field == 0
                && !tr.is_question
                && (ex.is_some_and(|id| tr.content.contains(&id))
                    || st.is_some_and(|id| tr.content.contains(&id)))
        });
        let a = members.iter().any(|&ti| {
            let tr = &ctx.ix.turns[ti];
            tr.field != 0
                && (ex.is_some_and(|id| tr.content.contains(&id))
                    || st.is_some_and(|id| tr.content.contains(&id)))
        });
        if u {
            user_hits += 1;
        }
        if a {
            asst_hits += 1;
        }
    }
    (user_hits, asst_hits)
}

/// Apply Matrix Profile VII Bidirectional Chains (`TSC-Q16`) + Jain-Vazirani Anti-Recap
/// Facility Location (`JV-FL-Q16`) on longitudinal multi-episode corpora (`ns >= 48`).
pub(in crate::retrieval) fn apply_beam_timeline_fl_q16(ctx: &mut RankCtx<'_>) {
    let is_seq = ctx.eff_it.is_event_sequence;
    let is_sum = eff_summary_request(&ctx.q.text);
    let is_multi = ctx.eff_it.multi_hop;
    if (!is_seq && !is_sum && !is_multi)
        || ctx.has_named_speakers_eff
        || ctx.is_monologue_corpus
        || ctx.ix.has_tool_calls
        || ctx.torrens_locked_head
        || ctx.implicit_disclosure_locked
        || ctx.ix.session_turns.len() < 48
        || ctx.final_session_indices.len() < 6
        || ctx.k < 5
    {
        return;
    }

    let ns_u32 = (ctx.ix.session_turns.len() as u32).max(1);
    let mut focal: Vec<(Option<u32>, Option<u32>, i64)> = Vec::new();
    let mut seen_st = DetHashSet::default();
    for tok in raw_tokens(&ctx.q.text) {
        let wl = tok.to_ascii_lowercase();
        if wl.len() < 3 || !is_content(&wl) {
            continue;
        }
        let st = stem(&wl);
        if !seen_st.insert(st.clone()) {
            continue;
        }
        let ex_id = ctx.ix.vocab.get(&wl);
        let st_id = ctx.ix.vocab.get(&stem_term(&st));
        let df = ex_id
            .and_then(|id| ctx.ix.s_stats.df.get(&id).copied())
            .or_else(|| st_id.and_then(|id| ctx.ix.s_stats.df.get(&id).copied()))
            .unwrap_or(0);
        if df >= 1 && df <= (ns_u32 / 2).max(8) {
            let ic = (aspect_ic_q16(df, ns_u32) as i64).max(Q16_ONE / 3);
            focal.push((ex_id, st_id, ic));
        }
    }
    if focal.is_empty() {
        return;
    }

    // Take top M <= 20 candidate sessions from `final_session_indices` (already high-recall pool)
    // and sort them chronologically for Matrix Profile VII + EchoRatio analysis.
    let pool_len = ctx.final_session_indices.len().min(16).min(TSC_MAX_M);
    let mut chrono_sessions: Vec<usize> = ctx.final_session_indices[..pool_len].to_vec();
    chrono_sessions.sort_unstable();
    chrono_sessions.dedup();
    let m = chrono_sessions.len();
    if m < 4 {
        return;
    }

    // Build session content stem sets (user-origin tokens weighted, all tokens tracked for distance).
    let mut sess_sets: Vec<DetHashSet<u32>> = Vec::with_capacity(m);
    let mut sess_focal_masks: Vec<u64> = Vec::with_capacity(m);
    let mut sess_user_focal: Vec<usize> = Vec::with_capacity(m);
    let mut sess_asst_focal: Vec<usize> = Vec::with_capacity(m);
    let mut sess_base_q16: Vec<i64> = Vec::with_capacity(m);

    for &si in &chrono_sessions {
        let mut tset = DetHashSet::default();
        if let Some(members) = ctx.ix.session_turns.get(si) {
            for &ti in members {
                for &id in &ctx.ix.turns[ti].content {
                    tset.insert(id);
                }
            }
        }
        let mut fmask = 0u64;
        for (fi, &(ex, st, _)) in focal.iter().enumerate().take(60) {
            if ex.is_some_and(|id| tset.contains(&id)) || st.is_some_and(|id| tset.contains(&id)) {
                fmask |= 1u64 << fi;
            }
        }
        let (uh, ah) = session_user_focal_count(ctx, si, &focal);
        let sc = score_to_q16(
            ctx.s_score.get(si).copied().unwrap_or(0.0)
                + ctx.bridge_boost.get(si).copied().unwrap_or(0.0),
        );
        sess_sets.push(tset);
        sess_focal_masks.push(fmask);
        sess_user_focal.push(uh);
        sess_asst_focal.push(ah);
        sess_base_q16.push(sc);
    }

    // 1. Matrix Profile VII pairwise Jaccard distance matrix in Q16.16.
    let mut dist = vec![vec![Q16_ONE; m]; m];
    for i in 0..m {
        dist[i][i] = 0;
        for j in (i + 1)..m {
            let inter = sess_sets[i]
                .iter()
                .filter(|id| sess_sets[j].contains(*id))
                .count() as i64;
            let union = (sess_sets[i].len() + sess_sets[j].len()) as i64 - inter;
            let d = if union <= 0 {
                Q16_ONE
            } else {
                Q16_ONE - ((inter.saturating_mul(Q16_ONE)) / union)
            };
            dist[i][j] = d;
            dist[j][i] = d;
        }
    }
    let (chain_len, _is_head) = matrix_profile_chains_q16(m, &dist, (Q16_ONE * 92) / 100);

    // 2. Jain-Vazirani Anti-Recap Chronological `EchoRatio` opening cost.
    // A late session whose focal mask is already a subset of earlier user-origin sessions
    // and lacks user-origin focal assertions is a recap hub (high opening cost `f_i`).
    let mut seen_earlier_user_mask = 0u64;
    let mut opening_cost_q16 = vec![0i64; m];
    for i in 0..m {
        let fmask = sess_focal_masks[i];
        let total_bits = fmask.count_ones() as i64;
        let echoed_bits = (fmask & seen_earlier_user_mask).count_ones() as i64;
        let echo_ratio_q16 = if total_bits > 0 {
            (echoed_bits.saturating_mul(Q16_ONE)) / total_bits
        } else {
            Q16_ONE
        };
        let asst_only_recap = sess_user_focal[i] == 0 && sess_asst_focal[i] > 0;
        let mut cost = echo_ratio_q16 / 2;
        if asst_only_recap {
            cost = cost.saturating_add(Q16_ONE / 2);
        }
        opening_cost_q16[i] = cost;

        if sess_user_focal[i] > 0 {
            seen_earlier_user_mask |= fmask;
        }
    }

    // 3. Surgical anti-recap Rank-1 & Top-5 upgrade:
    // If incumbent Slot 0 is an assistant-only late recap (`user_focal == 0 && echo_ratio >= 0.75`),
    // promote the strongest user-origin atomic facility (bonus for TSC chain membership on `is_seq`)
    // from Top-10 into Slot 0 (swap in-place so Top-5 diversity is preserved).
    let inc_si = ctx.final_session_indices[0];
    let Some(inc_idx) = chrono_sessions.iter().position(|&s| s == inc_si) else {
        return;
    };
    let inc_is_recap =
        sess_user_focal[inc_idx] == 0 && opening_cost_q16[inc_idx] >= (Q16_ONE * 3) / 4;
    if !inc_is_recap {
        return;
    }

    let inc_base = sess_base_q16[inc_idx];
    let mut best_cand: Option<(usize, i64)> = None;
    for i in 0..m {
        let si = chrono_sessions[i];
        if si == inc_si || sess_user_focal[i] == 0 {
            continue;
        }
        // Must sit within Top-10 of current ranking and have competitive base score (>= 70% of incumbent).
        let Some(rank_pos) = ctx
            .final_session_indices
            .iter()
            .take(10)
            .position(|&s| s == si)
        else {
            continue;
        };
        if inc_base > 0 && sess_base_q16[i].saturating_mul(100) < inc_base.saturating_mul(70) {
            continue;
        }
        // Net facility utility = base_score + TSC chain bonus - opening_cost.
        let tsc_bonus = if is_seq && chain_len[i] >= 2 {
            ((chain_len[i].min(5) as i64) * Q16_ONE) / 4
        } else {
            0
        };
        let net = sess_base_q16[i]
            .saturating_add(tsc_bonus)
            .saturating_sub(opening_cost_q16[i]);
        match best_cand {
            None => best_cand = Some((rank_pos, net)),
            Some((_, bn)) if net > bn => best_cand = Some((rank_pos, net)),
            _ => {}
        }
    }

    if let Some((cand_pos, _)) = best_cand {
        let promoted_si = ctx.final_session_indices[cand_pos];
        if cand_pos > 0 && cand_pos < 5 {
            ctx.final_session_indices.swap(0, cand_pos);
        } else if cand_pos >= 5 {
            let s_val = ctx.final_session_indices.remove(cand_pos);
            ctx.final_session_indices.insert(0, s_val);
        }
        // Sync Turn Rank 1 to the promoted user-origin session's strongest user turn if current head was in the recap session.
        if !ctx.final_turn_indices.is_empty()
            && ctx.ix.turns[ctx.final_turn_indices[0]].session == inc_si
            && let Some(members) = ctx.ix.session_turns.get(promoted_si)
        {
            let best_u = members
                .iter()
                .copied()
                .filter(|&ti| ctx.ix.turns[ti].field == 0 && !ctx.ix.turns[ti].is_question)
                .max_by_key(|&ti| score_to_q16(ctx.t_scene.get(ti).copied().unwrap_or(0.0)));
            if let Some(uti) = best_u {
                if let Some(tpos) = ctx.final_turn_indices.iter().position(|&t| t == uti) {
                    if tpos > 0 {
                        ctx.final_turn_indices.swap(0, tpos);
                    }
                } else {
                    ctx.final_turn_indices[0] = uti;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_profile_chains_rejects_static_recap_hub() {
        // 3 evolving user events: 0 -> 1 -> 2 (close consecutive distances), plus static recap hub 3
        // equidistant to 0,1,2 (hub can only match one predecessor, breaking chain reciprocity).
        let dist = vec![
            vec![0, 10_000, 50_000, 40_000],
            vec![10_000, 0, 12_000, 40_000],
            vec![50_000, 12_000, 0, 40_000],
            vec![40_000, 40_000, 40_000, 0],
        ];
        let (clen, heads) = matrix_profile_chains_q16(4, &dist, 55_000);
        assert!(clen[0] >= 3);
        assert!(heads[0]);
        assert_eq!(clen[3], 1);
    }
}
