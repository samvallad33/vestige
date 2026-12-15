//! 1D Elder-Rule Persistent Homology Timeline Spine (`Morse-Barcode Q16.16`).
//!
//! Pure integer `Q16.16` 0D superlevel persistent-homology solver (Edelsbrunner & Harer 2010)
//! over longitudinal multi-episode session streams (`ns >= 64`) for chronological event-ordering
//! and multi-era progression summarization queries.
//!
//! ## Surgical Elder-Rule Burst De-Duplication (`Zero Unique-Episode Eviction`)
//! 1. Constructs a 1D discrete Morse salience field `f[s]` (`Q16.16`) combining non-framing
//!    focal query Shannon IC coverage with calibrated session retrieval strength.
//! 2. Runs a 0D superlevel-set Union-Find filtration merging adjacent active sub-sessions within
//!    a tight conversational batch radius `r_burst = 2`. Under the **Elder Rule**, when two
//!    sub-sessions merge at saddle height `f[s]`, the higher-salience elder peak survives while
//!    the younger sibling records topological persistence `pers = f[younger] - f[s]`.
//! 3. Preserves **100% of unique macro-episodes** already seated in `final_session_indices[0..5]`!
//!    Only when two Top-5 slots collide inside the same adjacent sub-session burst
//!    (`abs_diff <= r_burst`) does it swap **strictly the lower-ranked redundant duplicate slot**
//!    in-place for the highest-persistence unrepresented Elder peak from the Top-10 near-miss pool.

use std::collections::BTreeSet;

use crate::retrieval::fusion::aspect_coverage_q16::aspect_ic_q16;
use crate::retrieval::fusion::kemeny_mrf::ieee754_bits_to_q16;
use crate::retrieval::rank::context::RankCtx;
use crate::retrieval::{
    DetHashSet, eff_summary_request, is_content, raw_tokens, stem, stem_term, turn_is_superseded,
};

/// Fixed-point unit `1.0` in `Q16.16`.
const Q16_ONE: i64 = 65_536;

/// Closed-class meta-ordering and summary framing words excluded from focal Morse salience.
/// hardcode-scan: closed-class (chronological sequence, summary, and interrogative framing words).
fn is_timeline_framing_word(w: &str) -> bool {
    matches!(
        w,
        "order"
            | "chronological"
            | "sequence"
            | "timeline"
            | "progression"
            | "progressed"
            | "developed"
            | "evolved"
            | "summary"
            | "summarize"
            | "comprehensive"
            | "overview"
            | "everything"
            | "covered"
            | "first"
            | "last"
            | "initial"
            | "final"
            | "events"
            | "event"
            | "steps"
            | "stages"
            | "phases"
            | "history"
            | "time"
            | "over"
            | "across"
            | "from"
            | "through"
            | "give"
            | "provide"
            | "list"
            | "tell"
            | "explain"
            | "describe"
            | "what"
            | "which"
            | "when"
            | "how"
    )
}

/// Union-Find with Elder-Rule peak tracking for 1D superlevel persistent homology.
struct ElderUnionFind {
    parent: Vec<usize>,
    elder_peak: Vec<usize>,
}

impl ElderUnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            elder_peak: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    /// Merge two active components at saddle height `saddle_h`, recording persistence of the
    /// younger peak under the Elder Rule (`(height[p], Reverse(p))` total order).
    fn unite(
        &mut self,
        a: usize,
        b: usize,
        saddle_h: i64,
        heights: &[i64],
        persistence: &mut [i64],
    ) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        let pa = self.elder_peak[ra];
        let pb = self.elder_peak[rb];
        let a_is_elder = heights[pa] > heights[pb] || (heights[pa] == heights[pb] && pa < pb);
        let (elder_root, younger_root, elder_p, younger_p) = if a_is_elder {
            (ra, rb, pa, pb)
        } else {
            (rb, ra, pb, pa)
        };
        let died_pers = heights[younger_p].saturating_sub(saddle_h).max(0);
        if died_pers > persistence[younger_p] {
            persistence[younger_p] = died_pers;
        }
        self.parent[younger_root] = elder_root;
        self.elder_peak[elder_root] = elder_p;
    }
}

/// Compute 0D Elder-Rule persistence barcodes over a 1D salience signal `heights` with burst radius `radius`.
pub(in crate::retrieval) fn compute_elder_persistence_q16(
    heights: &[i64],
    radius: usize,
) -> Vec<i64> {
    let n = heights.len();
    if n == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| heights[b].cmp(&heights[a]).then_with(|| a.cmp(&b)));

    let mut active = vec![false; n];
    let mut uf = ElderUnionFind::new(n);
    let mut persistence = vec![0i64; n];
    let eff_r = radius.max(1);

    for &idx in &order {
        let h = heights[idx];
        if h <= 0 {
            continue;
        }
        active[idx] = true;
        let lo = idx.saturating_sub(eff_r);
        let hi = (idx + eff_r).min(n - 1);
        for nbr in lo..=hi {
            if nbr != idx && active[nbr] {
                uf.unite(idx, nbr, h, heights, &mut persistence);
            }
        }
    }

    let mut seen_roots: BTreeSet<usize> = BTreeSet::new();
    for i in 0..n {
        if active[i] {
            let r = uf.find(i);
            if seen_roots.insert(r) {
                let ep = uf.elder_peak[r];
                persistence[ep] = heights[ep];
            }
        }
    }
    persistence
}

/// Apply surgical 1D Elder-Rule Persistent Homology burst de-duplication on long streams (`ns >= 64`).
pub(in crate::retrieval) fn apply_morse_barcode_timeline_q16(ctx: &mut RankCtx<'_>) {
    let is_sum = eff_summary_request(&ctx.q.text);
    let is_seq = ctx.eff_it.is_event_sequence;
    if (!is_seq && !is_sum)
        || ctx.has_named_speakers_eff
        || ctx.is_monologue_corpus
        || ctx.ix.has_tool_calls
        || ctx.torrens_locked_head
        || ctx.implicit_disclosure_locked
        || ctx.ix.session_turns.len() < 64
        || ctx.final_session_indices.len() < 6
        || ctx.k < 5
    {
        return;
    }

    // Tight adjacent sub-session burst radius (`r_burst = 1`: immediately consecutive sub-sessions
    // sharing the same batch date!) so independent episodes in the same week are NEVER deleted!
    let burst_radius: usize = 1;
    let cur_top5 = &ctx.final_session_indices[..5];
    let mut dup_slots: Vec<usize> = Vec::new();
    for slot in 2..5 {
        let s_cur = cur_top5[slot];
        let ts_cur = ctx.ix.session_ts.get(s_cur).copied().unwrap_or(0);
        let is_same_burst_dup = (0..slot).any(|prev| {
            let s_prev = cur_top5[prev];
            let ts_prev = ctx.ix.session_ts.get(s_prev).copied().unwrap_or(0);
            s_prev.abs_diff(s_cur) <= burst_radius && ts_prev == ts_cur
        });
        if is_same_burst_dup {
            dup_slots.push(slot);
        }
    }
    if dup_slots.is_empty() {
        return;
    }

    let ns = ctx.ix.session_turns.len();
    let ns_u32 = ns as u32;
    let max_focal_df = ((ns_u32 * 2) / 5).max(6);

    let mut focal_terms: Vec<(Option<u32>, Option<u32>, i64)> = Vec::new();
    let mut seen_st: DetHashSet<String> = DetHashSet::default();
    for tok in raw_tokens(&ctx.q.text) {
        let wl = tok.to_ascii_lowercase();
        if wl.len() < 3 || !is_content(&wl) || is_timeline_framing_word(&wl) {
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
        if (1..=max_focal_df).contains(&df) {
            let ic = (aspect_ic_q16(df, ns_u32) as i64).max(Q16_ONE >> 2);
            focal_terms.push((ex_id, st_id, ic));
        }
    }
    if focal_terms.is_empty() {
        return;
    }

    let smax = ctx
        .s_score
        .iter()
        .zip(ctx.bridge_boost.iter())
        .map(|(&s, &b)| (s + b).max(0.0))
        .fold(1e-6f32, f32::max);

    let mut heights = vec![0i64; ns];
    for si in 0..ns {
        let is_rule_only = ctx.ix.session_turns[si]
            .iter()
            .copied()
            .filter(|&ti| !ctx.ix.turns[ti].is_backchannel)
            .all(|ti| ctx.ix.turns[ti].is_standing_policy);
        if is_rule_only {
            continue;
        }
        let raw_s = (ctx.s_score[si] + ctx.bridge_boost[si]).max(0.0);
        if raw_s < 0.45 * smax {
            continue;
        }
        let s_norm_q16 = ieee754_bits_to_q16((raw_s / smax).clamp(0.0, 1.5).to_bits()) as i64;
        let mut focal_ic_q16: i64 = 0;
        let sb = &ctx.ix.session_bags[si];
        let sc_set = &ctx.ix.session_content[si];
        for &(ex_id, st_id, ic) in &focal_terms {
            let user_hit = ex_id.is_some_and(|id| sb.tf[0].contains_key(&id))
                || st_id.is_some_and(|id| sb.tf[0].contains_key(&id));
            let any_hit = user_hit
                || ex_id.is_some_and(|id| sc_set.contains(&id) || sb.tf[1].contains_key(&id))
                || st_id.is_some_and(|id| sb.tf[1].contains_key(&id));
            if user_hit {
                focal_ic_q16 = focal_ic_q16.saturating_add(ic);
            } else if any_hit {
                focal_ic_q16 = focal_ic_q16.saturating_add((ic.saturating_mul(5)) >> 3);
            }
        }
        if focal_ic_q16 == 0 {
            continue;
        }
        let nov_q16 = ctx.ix.session_novelty_q16.get(si).copied().unwrap_or(0) as i64;
        heights[si] = focal_ic_q16
            .saturating_add(s_norm_q16)
            .saturating_add(nov_q16 >> 3);
    }

    let persistence = compute_elder_persistence_q16(&heights, 2);

    // Candidate pool is strictly the near-miss Top-10 (`final_session_indices[5..10]`) so we only
    // promote genuinely strong near-miss Elder peaks into redundant burst-duplicate slots!
    let near_end = ctx.final_session_indices.len().min(10);
    let mut near_peaks: Vec<(i64, usize)> = ctx.final_session_indices[5..near_end]
        .iter()
        .copied()
        .filter(|&si| {
            let raw_s = (ctx.s_score[si] + ctx.bridge_boost[si]).max(0.0);
            raw_s >= 0.58 * smax && heights[si] > 0 && persistence[si] > 0
        })
        .map(|si| (persistence[si].saturating_add(heights[si] >> 1), si))
        .collect();
    if near_peaks.is_empty() {
        return;
    }
    near_peaks.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut working_top5: Vec<usize> = cur_top5.to_vec();
    let mut swapped_pairs: Vec<(usize, usize)> = Vec::new(); // (evicted_si, promoted_si)

    for &d_slot in &dup_slots {
        let dup_si = working_top5[d_slot];
        let dup_h = heights[dup_si];
        if let Some(&(_, cand_si)) = near_peaks.iter().find(|&&(_, c_si)| {
            !working_top5.contains(&c_si)
                && heights[c_si] >= (dup_h.saturating_mul(19)) / 20
                && working_top5.iter().all(|&w_si| w_si.abs_diff(c_si) > 2)
        }) {
            working_top5[d_slot] = cand_si;
            swapped_pairs.push((dup_si, cand_si));
        }
    }

    if swapped_pairs.is_empty() {
        return;
    }

    let orig_slen = ctx.final_session_indices.len();
    let mut rebuilt_s: Vec<usize> = Vec::with_capacity(orig_slen);
    rebuilt_s.extend_from_slice(&working_top5);
    for &si in &ctx.final_session_indices {
        if !rebuilt_s.contains(&si) {
            rebuilt_s.push(si);
        }
    }
    rebuilt_s.truncate(orig_slen);
    ctx.final_session_indices = rebuilt_s;

    // In-place turn replacement ONLY for evicted duplicate sessions that occupied a Top-5 turn slot.
    if ctx.final_turn_indices.len() >= 5 {
        let orig_tlen = ctx.final_turn_indices.len();
        for (ev_si, prom_si) in swapped_pairs {
            let Some(t_slot) = (1..5)
                .rev()
                .find(|&ts| ctx.ix.turns[ctx.final_turn_indices[ts]].session == ev_si)
            else {
                continue;
            };
            let best_ti = ctx.ix.session_turns[prom_si]
                .iter()
                .copied()
                .filter(|&ti| {
                    let tr = &ctx.ix.turns[ti];
                    !tr.is_backchannel
                        && !tr.is_standing_policy
                        && !turn_is_superseded(ctx.ix, ti)
                        && (is_sum || tr.field == 0)
                })
                .max_by(|&a, &b| {
                    let ea = (ctx.t_exact_mask.get(a).copied().unwrap_or(0) & ctx.q_group_mask)
                        .count_ones();
                    let eb = (ctx.t_exact_mask.get(b).copied().unwrap_or(0) & ctx.q_group_mask)
                        .count_ones();
                    ea.cmp(&eb)
                        .then_with(|| {
                            ctx.t_scene[a]
                                .partial_cmp(&ctx.t_scene[b])
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .then_with(|| b.cmp(&a))
                });
            if let Some(w_ti) = best_ti
                && !ctx.final_turn_indices[..5].contains(&w_ti)
            {
                let ev_ti = ctx.final_turn_indices[t_slot];
                if let Some(old_pos) = ctx.final_turn_indices.iter().position(|&t| t == w_ti)
                    && old_pos >= 5
                {
                    ctx.final_turn_indices.remove(old_pos);
                }
                ctx.final_turn_indices[t_slot] = w_ti;
                if !ctx.final_turn_indices.contains(&ev_ti) {
                    let ins5 = 5.min(ctx.final_turn_indices.len());
                    ctx.final_turn_indices.insert(ins5, ev_ti);
                }
                ctx.final_turn_indices.truncate(orig_tlen);
            }
        }
    }
}
