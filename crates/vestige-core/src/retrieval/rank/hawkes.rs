//! Hawkes exogenous genesis scoring, burst onset detection, and temporally sensitive submodular chronological spine selection in fixed-point Q16.16.

use crate::retrieval::fusion::aspect_coverage_q16::aspect_ic_q16;
use crate::retrieval::rank::context::RankCtx;
use crate::retrieval::rank::event_ordering::is_closed_class_sequence_order_query;
use crate::retrieval::seating::habitus_energy_q16::is_discourse_closure_or_meta_echo;
use crate::retrieval::{DetHashMap, DetHashSet, Index, eff_summary_request};

#[path = "hawkes/bursts.rs"]
mod bursts;
#[path = "hawkes/spine.rs"]
mod spine;
pub(in crate::retrieval) use bursts::*;
pub(in crate::retrieval) use spine::*;

/// Fixed-point unit `1.0` in Q16.16.
pub(in crate::retrieval) const ONE: i64 = 65_536;

/// Hawkes baseline exogenous arrival intensity `lambda_0 = 1.0`.
const LAMBDA0: i64 = ONE;
/// Hawkes self-excitation branching ratio `alpha = 0.55`.
const ALPHA: i64 = 36_045;

#[inline]
pub(in crate::retrieval) fn qmul(a: i64, b: i64) -> i64 {
    ((a as i128).saturating_mul(b as i128) >> 16) as i64
}

#[inline]
pub(in crate::retrieval) fn qdiv(a: i64, b: i64) -> i64 {
    if b <= 0 {
        return 0;
    }
    (((a as i128) << 16) / (b as i128)) as i64
}

/// Deterministic integer `exp(-0.08 * dt)` in Q16.16 (zero floating-point calls).
#[inline]
pub(in crate::retrieval) fn exp_neg_delta(dt: usize) -> i64 {
    // Precomputed round(65536 * exp(-0.08 * k)) for k = 0..64.
    const LUT: [i64; 64] = [
        65536, 60497, 55846, 51552, 47589, 43930, 40552, 37434, 34556, 31899, 29447, 27183, 25093,
        23163, 21382, 19738, 18221, 16820, 15527, 14333, 13231, 12214, 11275, 10408, 9608, 8869,
        8187, 7557, 6976, 6440, 5945, 5488, 5066, 4676, 4317, 3985, 3679, 3396, 3135, 2894, 2671,
        2466, 2276, 2101, 1940, 1791, 1653, 1526, 1409, 1300, 1200, 1108, 1023, 944, 872, 805, 743,
        686, 633, 584, 539, 498, 460, 424,
    ];
    if dt < LUT.len() {
        LUT[dt]
    } else {
        // Every +8 turns halves again; clamps smoothly to 0.
        let shift = ((dt - 63) / 9).min(12);
        LUT[63] >> shift
    }
}

/// Deterministic natural log `ln(x)` in Q16.16 for `x >= 1`.
#[inline]
pub(in crate::retrieval) fn ln_u32(x: u32) -> i64 {
    if x <= 1 {
        return 0;
    }
    let exp = (31 - x.leading_zeros()) as i64;
    let frac = if exp >= 4 {
        ((x >> (exp - 4)) & 0xF) as usize
    } else {
        ((x << (4 - exp)) & 0xF) as usize
    };
    const MANT_LOG2: [i64; 16] = [
        0, 5731, 11136, 16248, 21098, 25709, 30105, 34305, 38326, 42182, 45887, 49452, 52887,
        56201, 59403, 62500,
    ];
    let log2_q16 = (exp << 16) + MANT_LOG2[frac];
    qmul(log2_q16, 45_426)
}

/// Integer floor square root (deterministic Newton-Raphson).
#[inline]
pub(in crate::retrieval) fn isqrt_u64(n: u64) -> u64 {
    if n <= 1 {
        return n;
    }
    let mut x = 1u64 << ((64 - n.leading_zeros()).div_ceil(2));
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// Per-turn genesis decomposition output in Q16.16.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(in crate::retrieval) struct HawkesTurnProfile {
    pub(in crate::retrieval) turn_idx: usize,
    pub(in crate::retrieval) session_idx: usize,
    pub(in crate::retrieval) relevance: i64,
    pub(in crate::retrieval) p_root: i64,
    pub(in crate::retrieval) cascade: i64,
    pub(in crate::retrieval) query_novelty: i64,
    pub(in crate::retrieval) valley_depth: i64,
    pub(in crate::retrieval) burst_onset: bool,
    pub(in crate::retrieval) pm_persist: i64,
    pub(in crate::retrieval) genesis_score: i64,
}

/// O(N) Hawkes exogenous root probability (`P_root`) and backward adjoint `CascadeImpact` over chronologically sorted `(pos, weight_q16)` events.
pub(in crate::retrieval) fn compute_hawkes_root_cascade(
    events: &[(usize, i64)],
) -> Vec<(i64, i64, i64)> {
    let n = events.len();
    if n == 0 {
        return Vec::new();
    }
    let mut lambda = vec![LAMBDA0; n];
    let mut p_root = vec![ONE; n];
    let mut r: i64 = 0;

    // Forward pass: O(N) running excitation.
    for i in 0..n {
        if i > 0 {
            let dt = events[i].0.saturating_sub(events[i - 1].0);
            let prev_w = events[i - 1].1.clamp(0, ONE * 8);
            r = qmul(r.saturating_add(qmul(ALPHA, prev_w)), exp_neg_delta(dt));
        }
        let lam = LAMBDA0.saturating_add(r).max(1);
        lambda[i] = lam;
        p_root[i] = qdiv(LAMBDA0, lam).clamp(0, ONE);
    }

    // Backward adjoint pass: O(N) downstream cascade triggered by event i.
    let mut cascade = vec![0i64; n];
    let mut adj: i64 = 0;
    for i in (0..n).rev() {
        let wi = events[i].1.clamp(0, ONE * 8);
        cascade[i] = qmul(wi, adj).clamp(0, ONE * 6);
        let term = qdiv(qmul(wi, ALPHA), lambda[i]);
        let dt = if i > 0 {
            events[i].0.saturating_sub(events[i - 1].0)
        } else {
            0
        };
        adj = qmul(adj.saturating_add(term), exp_neg_delta(dt));
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let wi = events[i].1.clamp(0, ONE * 8);
        let base = qmul(wi, p_root[i]);
        let score = qmul(base, ONE.saturating_add(cascade[i]));
        out.push((p_root[i], cascade[i], score));
    }
    out
}

/// Stage-12 entry point for longitudinal summary and event-ordering queries on long anonymous multi-session dialogues (`ns >= 16`).
pub(in crate::retrieval) fn apply_hawkes_genesis_spine(ctx: &mut RankCtx<'_>) -> bool {
    let ns = ctx.ix.session_turns.len();
    if ctx.has_named_speakers_eff
        || ctx.is_monologue_corpus
        || ctx.ix.has_tool_calls
        || ctx.torrens_locked_head
        || ctx.implicit_disclosure_locked
        || ns < 16
        || ctx.final_session_indices.len() < 5
        || ctx.final_turn_indices.len() < 5
    {
        return false;
    }

    let is_seq = ctx.eff_it.is_event_sequence || is_closed_class_sequence_order_query(&ctx.q.text);
    let is_sum = !is_seq && eff_summary_request(&ctx.q.text);
    if !is_seq && !is_sum {
        return false;
    }

    // Summarization allows substantive assistant explanations (`field == 1`); event ordering requires user initiative turns (`field == 0`).
    let allow_assistant = is_sum;
    let spine = select_hawkes_genesis_spine(
        ctx.ix,
        &ctx.q.text,
        &ctx.plan,
        &ctx.s_score,
        &ctx.t_scene,
        allow_assistant,
        is_seq,
        5,
    );
    if spine.is_empty() {
        return false;
    }

    // On summarization queries, protect Slots 0..=3 (preserving calibrated Bysani/silhouette Top-4) and only inject at most 1 Hawkes genesis root into Slot 4 when Slot 4's session score is weak.
    let protect_n = if is_sum { 4usize } else { 3usize };
    let max_add = if is_sum { 1usize } else { 2usize };
    if is_sum {
        let max_s_sc = ctx.s_score.iter().copied().fold(0.0f32, f32::max);
        let s4_sc = ctx
            .final_session_indices
            .get(4)
            .and_then(|&si| ctx.s_score.get(si).copied())
            .unwrap_or(0.0);
        if max_s_sc > 0.0 && s4_sc >= 0.35 * max_s_sc {
            return false;
        }
    }
    let mut top5_sessions: Vec<usize> = ctx
        .final_session_indices
        .iter()
        .take(protect_n)
        .copied()
        .collect();
    let mut top5_turns: Vec<usize> = ctx
        .final_turn_indices
        .iter()
        .take(protect_n)
        .copied()
        .collect();
    let max_top3_sess = top5_sessions.iter().copied().max().unwrap_or(0);

    let mut added = 0usize;
    for cand in &spine {
        if top5_sessions.len() >= 5 || added >= max_add {
            break;
        }
        if top5_sessions.contains(&cand.session_idx) || top5_turns.contains(&cand.turn_idx) {
            continue;
        }
        // Require either a genuinely earlier session than the protected Top-3 ceiling OR strong left-directed QueryNovelty / Kleinberg onset so late noise never evicts calibrated Slots 3..4.
        if cand.session_idx >= max_top3_sess && !cand.burst_onset && cand.query_novelty < (ONE >> 1)
        {
            continue;
        }
        top5_sessions.push(cand.session_idx);
        top5_turns.push(cand.turn_idx);
        added += 1;
    }

    if added == 0 {
        return false;
    }

    // Preserve any existing Slot 3/4 incumbents when fewer than max_add Hawkes roots were injected.
    for &old_ti in ctx.final_turn_indices.iter().skip(protect_n) {
        if top5_turns.len() >= 5 {
            break;
        }
        if !top5_turns.contains(&old_ti) {
            top5_turns.push(old_ti);
        }
    }
    for &old_si in ctx.final_session_indices.iter().skip(protect_n) {
        if top5_sessions.len() >= 5 {
            break;
        }
        if !top5_sessions.contains(&old_si) {
            top5_sessions.push(old_si);
        }
    }

    let target_t = ctx.k.max(ctx.final_turn_indices.len()).max(5);
    let mut new_turns = Vec::with_capacity(target_t);
    for ti in top5_turns {
        if !new_turns.contains(&ti) {
            new_turns.push(ti);
        }
    }
    for &old_ti in &ctx.final_turn_indices {
        if new_turns.len() >= target_t {
            break;
        }
        if !new_turns.contains(&old_ti) {
            new_turns.push(old_ti);
        }
    }
    new_turns.truncate(target_t);
    ctx.final_turn_indices = new_turns;

    let target_s = ctx.k.max(ctx.final_session_indices.len()).max(5);
    let mut new_sessions = Vec::with_capacity(target_s);
    for si in top5_sessions {
        if !new_sessions.contains(&si) {
            new_sessions.push(si);
        }
    }
    for &old_si in &ctx.final_session_indices {
        if new_sessions.len() >= target_s {
            break;
        }
        if !new_sessions.contains(&old_si) {
            new_sessions.push(old_si);
        }
    }
    new_sessions.truncate(target_s);
    ctx.final_session_indices = new_sessions;

    true
}
