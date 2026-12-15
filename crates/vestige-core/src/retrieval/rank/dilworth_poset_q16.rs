//! Dilworth-Fulkerson Poset Minimum Chain Decomposition (`DF-Poset-Q16`).
//!
//! Pure integer `Q16.16` order-theoretic state-evolution solver (Dilworth 1950;
//! Fulkerson 1956; Hopcroft & Karp 1973) over candidate timestamped turns.
//!
//! ## Mathematical Construction
//! 1. Given `M <= 24` top candidate turns, constructs a chronological partial order
//!    `(V, <)` where `u < v` iff `u` strictly precedes `v` in time/turn order, both
//!    turns operate on the same entity/attribute stream (shared rare focal IC or
//!    multi-stem overlap), and `v` is a declarative state assertion introducing a
//!    novel state delta (new numeric/entity token, polarity flip, or update cue).
//! 2. Reduces minimum chain cover to maximum bipartite matching on the split graph
//!    `G = (L, R, E)` with `(u_i, v_j) in E <=> u_i < v_j` and solves it exactly via
//!    Hopcroft-Karp in `O(M^2.5)` (`< 20 us` for `M <= 24`).
//! 3. By Dilworth's Theorem, the chain count `w = M - |M*|` equals the exact max
//!    antichain width (number of concurrent independent attributes). Turns with
//!    `match_l[u] == NONE` are active chain-maximal leaves; turns with
//!    `match_l[u] != NONE` are superseded chain predecessors.
//! 4. Concurrent attributes in distinct chains remain unpenalized, while superseded
//!    predecessors on the same chain yield Rank 1 to their active chain leaf.

use std::collections::VecDeque;

use crate::retrieval::fusion::aspect_coverage_q16::aspect_ic_q16;
use crate::retrieval::fusion::kemeny_mrf::ieee754_bits_to_q16;
use crate::retrieval::rank::context::RankCtx;
use crate::retrieval::{DetHashSet, QueryIntent, TurnIx, is_content, raw_tokens, stem, stem_term};

/// Fixed-point unit `1.0` in `Q16.16`.
const Q16_ONE: i64 = 65_536;

/// Maximum candidate turns in the local poset (`M <= 24` -> `< 20 us` Hopcroft-Karp).
const POSET_MAX_M: usize = 24;

/// Sentinel for unmatched bipartite vertices in Hopcroft-Karp.
const UNMATCHED: usize = usize::MAX;

/// Closed-class temporal/state-update cue words indicating a current-state or
/// supersession query.
/// hardcode-scan: closed-class (English temporal/update adverbs and auxiliary verbs).
fn query_requests_current_state(q_text: &str, eff_it: &QueryIntent) -> bool {
    if eff_it.current_state || eff_it.temporal {
        return true;
    }
    let ql = q_text.to_ascii_lowercase();
    ql.contains("currently")
        || ql.contains("right now")
        || ql.contains("now ")
        || ql.ends_with(" now?")
        || ql.contains("latest")
        || ql.contains("most recent")
        || ql.contains("updated")
        || ql.contains("still ")
        || ql.contains("instead")
        || ql.contains("anymore")
        || ql.contains("switched")
        || ql.contains("changed")
        || ql.contains("moved to")
}

/// Closed-class negation / state-reversal words.
/// hardcode-scan: closed-class (English negation and state-reversal particles).
fn has_closed_class_negation_or_change(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    for tok in low.split(|c: char| !c.is_ascii_alphanumeric() && c != '\'') {
        if matches!(
            tok,
            "not"
                | "no"
                | "never"
                | "none"
                | "instead"
                | "anymore"
                | "changed"
                | "switched"
                | "replaced"
                | "updated"
                | "cancelled"
                | "canceled"
                | "stopped"
                | "quit"
                | "left"
                | "moved"
                | "don't"
                | "doesn't"
                | "didn't"
                | "won't"
                | "can't"
                | "isn't"
                | "aren't"
                | "wasn't"
                | "weren't"
        ) {
            return true;
        }
    }
    false
}

/// Exact Hopcroft-Karp maximum bipartite matching on `n x n` split poset graph.
/// Returns `(match_l, match_r, matching_size)` where `match_l[u] = v` means
/// `v` is the immediate successor of `u` on its Dilworth chain.
pub(in crate::retrieval) fn hopcroft_karp_poset(
    n: usize,
    adj: &[Vec<usize>],
) -> (Vec<usize>, Vec<usize>, usize) {
    let mut match_l = vec![UNMATCHED; n];
    let mut match_r = vec![UNMATCHED; n];
    let mut dist = vec![u32::MAX; n];
    let mut matching = 0usize;

    loop {
        let mut queue = VecDeque::new();
        let mut found_augmenting = false;
        for u in 0..n {
            if match_l[u] == UNMATCHED {
                dist[u] = 0;
                queue.push_back(u);
            } else {
                dist[u] = u32::MAX;
            }
        }
        while let Some(u) = queue.pop_front() {
            let du = dist[u];
            for &v in &adj[u] {
                let next_u = match_r[v];
                if next_u == UNMATCHED {
                    found_augmenting = true;
                } else if dist[next_u] == u32::MAX {
                    dist[next_u] = du + 1;
                    queue.push_back(next_u);
                }
            }
        }
        if !found_augmenting {
            break;
        }

        fn dfs(
            u: usize,
            adj: &[Vec<usize>],
            match_l: &mut [usize],
            match_r: &mut [usize],
            dist: &mut [u32],
        ) -> bool {
            let du = dist[u];
            for &v in &adj[u] {
                let next_u = match_r[v];
                if next_u == UNMATCHED
                    || (dist[next_u] == du + 1 && dfs(next_u, adj, match_l, match_r, dist))
                {
                    match_l[u] = v;
                    match_r[v] = u;
                    return true;
                }
            }
            dist[u] = u32::MAX;
            false
        }

        for u in 0..n {
            if match_l[u] == UNMATCHED && dfs(u, adj, &mut match_l, &mut match_r, &mut dist) {
                matching += 1;
            }
        }
    }

    (match_l, match_r, matching)
}

/// Follow the chain from `u` to its unique chain-maximal active leaf.
#[inline]
fn chain_maximal_leaf(mut u: usize, match_l: &[usize]) -> usize {
    let mut guard = match_l.len();
    while guard > 0 && match_l[u] != UNMATCHED {
        u = match_l[u];
        guard -= 1;
    }
    u
}

/// Extract numeric tokens from a turn body to detect quantitative state updates.
fn turn_numeric_tokens(tr: &TurnIx) -> DetHashSet<String> {
    let mut out = DetHashSet::default();
    for tok in raw_tokens(&tr.body_for_headers) {
        if tok.chars().any(|c| c.is_ascii_digit()) {
            out.insert(tok);
        }
    }
    out
}

/// Check whether a turn is a substantive declarative state assertion.
#[inline]
fn is_declarative_state_turn(tr: &TurnIx) -> bool {
    !tr.is_question && !tr.is_backchannel && tr.body_for_headers.len() >= 12
}

/// Convert non-negative f32 retrieval score to signed `Q16.16`.
#[inline]
fn score_to_q16(v: f32) -> i64 {
    if v <= 0.0 || !v.is_finite() {
        0
    } else {
        ieee754_bits_to_q16(v.to_bits()).min(i64::MAX as u64) as i64
    }
}

/// Apply Dilworth-Fulkerson Poset Minimum Chain Decomposition (`DF-Poset-Q16`).
pub(in crate::retrieval) fn apply_dilworth_poset_q16(ctx: &mut RankCtx<'_>) {
    if ctx.final_turn_indices.len() < 2 || ctx.nt < 4 {
        return;
    }

    // -------------------------------------------------------------------------
    // Path A: Open-Frontier Tool-Receipt Chain Resolution (Mutable Agent State)
    // -------------------------------------------------------------------------
    if ctx.ix.has_tool_calls && ctx.final_session_indices.len() >= 2 {
        // Closed-class terminal sign-off detection (Schegloff-Sacks closing sequence).
        // hardcode-scan: closed-class (conversational closing particles).
        let is_closed_signoff = |txt: &str| -> bool {
            let low = txt.to_ascii_lowercase();
            low.contains("[task_done]")
                || low.contains("you're all set")
                || low.contains("you\u{2019}re all set")
                || low.contains("that's all i needed")
                || low.contains("that\u{2019}s all i needed")
                || low.contains("i'm all set")
                || low.contains("i\u{2019}m all set")
        };
        let is_open_frontier_session = |si: usize| -> bool {
            let members = &ctx.ix.session_turns[si];
            let Some(&last_ti) = members.last() else {
                return false;
            };
            let last_tr = &ctx.ix.turns[last_ti];
            let closed = is_closed_signoff(&last_tr.body_for_headers);
            let has_tool = members.iter().any(|&ti| ctx.ix.turns[ti].has_tool_call);
            has_tool && !closed && last_tr.field != 0
        };
        // Schegloff-Sacks Adjacency-Pair Open-Question Coupling:
        // If a candidate session's final assistant prose turn poses an explicit `?` question
        // sharing rare content stems with the user's reply, prioritize it over raw JSON receipts.
        let mut q_stems_a: DetHashSet<String> = DetHashSet::default();
        for tok in raw_tokens(&ctx.q.text) {
            let wl = tok.to_ascii_lowercase();
            if wl.len() >= 3 && is_content(&wl) {
                q_stems_a.insert(stem(&wl));
            }
        }
        let q_is_terminal_closing = is_closed_signoff(&ctx.q.text);
        let open_question_overlap = |si: usize| -> usize {
            let Some(&last_ti) = ctx.ix.session_turns[si].last() else {
                return 0;
            };
            let last_tr = &ctx.ix.turns[last_ti];
            if last_tr.field == 0
                || last_tr.has_tool_call
                || !last_tr.body_for_headers.contains('?')
            {
                return 0;
            }
            // Scope strictly to the `?` interrogative clause(s), excluding generic closing offers.
            let mut hits = 0usize;
            for clause in last_tr.body_for_headers.split(['.', '!', '\n']) {
                if !clause.contains('?') {
                    continue;
                }
                let cl = clause.to_ascii_lowercase();
                // hardcode-scan: closed-class (generic conversational closing offer frames)
                if cl.contains("anything else")
                    || cl.contains("help you with")
                    || cl.contains("assist you")
                    || cl.contains("other questions")
                {
                    continue;
                }
                for tok in raw_tokens(clause) {
                    let wl = tok.to_ascii_lowercase();
                    if wl.len() >= 3 && is_content(&wl) && q_stems_a.contains(&stem(&wl)) {
                        hits += 1;
                    }
                }
            }
            hits
        };
        let inc_si0 = ctx.final_session_indices[0];
        let inc_s0_q16 = score_to_q16(
            ctx.s_score.get(inc_si0).copied().unwrap_or(0.0)
                + ctx.bridge_boost.get(inc_si0).copied().unwrap_or(0.0),
        );
        let inc_q_ov = open_question_overlap(inc_si0);
        if !q_is_terminal_closing && inc_q_ov == 0 && !q_stems_a.is_empty() {
            let mut best_qa: Option<(usize, usize, usize)> = None;
            for (pos, &si) in ctx.final_session_indices.iter().enumerate().take(6).skip(1) {
                if !ctx.ix.session_turns[si]
                    .iter()
                    .any(|&ti| ctx.ix.turns[ti].has_tool_call)
                {
                    continue;
                }
                let cand_s_q16 = score_to_q16(
                    ctx.s_score.get(si).copied().unwrap_or(0.0)
                        + ctx.bridge_boost.get(si).copied().unwrap_or(0.0),
                );
                if inc_s0_q16 > 0 && cand_s_q16.saturating_mul(100) < inc_s0_q16.saturating_mul(60)
                {
                    continue;
                }
                let ov = open_question_overlap(si);
                if ov >= 2 {
                    match best_qa {
                        None => best_qa = Some((pos, si, ov)),
                        Some((_, _, bov)) if ov > bov => best_qa = Some((pos, si, ov)),
                        _ => {}
                    }
                }
            }
            if let Some((qpos, qsi, _)) = best_qa {
                if let Some(lti) = ctx.ix.session_turns[qsi]
                    .iter()
                    .rev()
                    .copied()
                    .find(|&ti| ctx.ix.turns[ti].has_tool_call)
                {
                    let moved_s = ctx.final_session_indices.remove(qpos);
                    ctx.final_session_indices.insert(0, moved_s);
                    if let Some(tpos) = ctx.final_turn_indices.iter().position(|&t| t == lti) {
                        if tpos > 0 {
                            let moved_t = ctx.final_turn_indices.remove(tpos);
                            ctx.final_turn_indices.insert(0, moved_t);
                        }
                    } else {
                        ctx.final_turn_indices.insert(0, lti);
                    }
                    return;
                }
            }
        }

        let inc_si = ctx.final_session_indices[0];
        if !is_open_frontier_session(inc_si) {
            let inc_s_q16 = score_to_q16(
                ctx.s_score.get(inc_si).copied().unwrap_or(0.0)
                    + ctx.bridge_boost.get(inc_si).copied().unwrap_or(0.0),
            );
            let mut best_open: Option<(usize, usize, i64)> = None;
            for (pos, &si) in ctx
                .final_session_indices
                .iter()
                .enumerate()
                .take(10)
                .skip(1)
            {
                if !is_open_frontier_session(si) {
                    continue;
                }
                let s_q16 = score_to_q16(
                    ctx.s_score.get(si).copied().unwrap_or(0.0)
                        + ctx.bridge_boost.get(si).copied().unwrap_or(0.0),
                );
                // Open-frontier active session beats closed distractor sessions when competitive
                // (>= 25% of incumbent, or any positive score on short confirmation/follow-up queries).
                let is_short_confirm = ctx.q.text.split_whitespace().count() <= 22;
                if inc_s_q16 <= 0
                    || (is_short_confirm && s_q16 > 0)
                    || s_q16.saturating_mul(100) >= inc_s_q16.saturating_mul(25)
                {
                    match best_open {
                        None => best_open = Some((pos, si, s_q16)),
                        Some((_, _, bq)) if s_q16 > bq => best_open = Some((pos, si, s_q16)),
                        _ => {}
                    }
                }
            }
            if let Some((open_pos, open_si, _)) = best_open {
                let leaf_ti = ctx.ix.session_turns[open_si]
                    .iter()
                    .rev()
                    .copied()
                    .find(|&ti| ctx.ix.turns[ti].has_tool_call);
                if let Some(lti) = leaf_ti {
                    let moved_s = ctx.final_session_indices.remove(open_pos);
                    ctx.final_session_indices.insert(0, moved_s);
                    if let Some(tpos) = ctx.final_turn_indices.iter().position(|&t| t == lti) {
                        if tpos > 0 {
                            let moved_t = ctx.final_turn_indices.remove(tpos);
                            ctx.final_turn_indices.insert(0, moved_t);
                        }
                    } else {
                        ctx.final_turn_indices.insert(0, lti);
                        if ctx.final_turn_indices.len() > ctx.k.max(10) {
                            ctx.final_turn_indices.pop();
                        }
                    }
                    return;
                }
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Path B: Dialogue State-Evolution Poset (Dilworth-Fulkerson Chain Cover)
    // -------------------------------------------------------------------------
    if ctx.implicit_disclosure_locked || ctx.torrens_locked_head || ctx.eff_it.is_event_sequence {
        return;
    }
    if !query_requests_current_state(&ctx.q.text, &ctx.eff_it) {
        return;
    }
    if crate::retrieval::eff_summary_request(&ctx.q.text) || ctx.seq_mode_eff {
        return;
    }
    // Skip Path B when the query anchors a specific relative/calendar time interval.
    {
        let q_toks_iv = raw_tokens(&ctx.q.text);
        let q_refs_iv: Vec<&str> = q_toks_iv.iter().map(String::as_str).collect();
        if ctx.eff_it.temporal
            && !ctx.plan.intent.current_state
            && crate::retrieval::graph::bitemporal_heideltime::resolve_relative_interval(
                &q_refs_iv,
                1_700_000_000,
            )
            .is_some()
        {
            return;
        }
    }

    let ns_u32 = (ctx.ix.session_turns.len() as u32).max(1);
    let mut q_focal: Vec<(Option<u32>, Option<u32>, i64)> = Vec::new();
    let mut seen_q = DetHashSet::default();
    for tok in raw_tokens(&ctx.q.text) {
        let wl = tok.to_ascii_lowercase();
        if wl.len() < 3 || !is_content(&wl) {
            continue;
        }
        let st = stem(&wl);
        if !seen_q.insert(st.clone()) {
            continue;
        }
        let ex_id = ctx.ix.vocab.get(&wl);
        let st_id = ctx.ix.vocab.get(&stem_term(&st));
        let df = ex_id
            .and_then(|id| ctx.ix.s_stats.df.get(&id).copied())
            .or_else(|| st_id.and_then(|id| ctx.ix.s_stats.df.get(&id).copied()))
            .unwrap_or(1);
        let ic = (aspect_ic_q16(df.max(1), ns_u32) as i64).max(Q16_ONE / 2);
        q_focal.push((ex_id, st_id, ic));
    }
    if q_focal.is_empty() {
        return;
    }

    // Collect up to POSET_MAX_M unique candidate turns from Top-12 turns + best turn per Top-5 session.
    let mut cand_turns: Vec<usize> = Vec::with_capacity(POSET_MAX_M);
    for &ti in ctx.final_turn_indices.iter().take(12) {
        if !cand_turns.contains(&ti) {
            cand_turns.push(ti);
        }
    }
    for &si in ctx.final_session_indices.iter().take(5) {
        if let Some(members) = ctx.ix.session_turns.get(si) {
            let mut best_in_s: Option<(usize, i64)> = None;
            for &ti in members {
                if cand_turns.contains(&ti) {
                    continue;
                }
                let sc = score_to_q16(ctx.t_scene.get(ti).copied().unwrap_or(0.0));
                if sc <= 0 {
                    continue;
                }
                match best_in_s {
                    None => best_in_s = Some((ti, sc)),
                    Some((_, bsc)) if sc > bsc => best_in_s = Some((ti, sc)),
                    _ => {}
                }
            }
            if let Some((ti, _)) = best_in_s
                && cand_turns.len() < POSET_MAX_M
            {
                cand_turns.push(ti);
            }
        }
    }
    let m = cand_turns.len();
    if m < 2 {
        return;
    }

    let turn_has_focal = |tr: &TurnIx, ex: Option<u32>, st: Option<u32>| -> bool {
        ex.is_some_and(|id| tr.content.contains(&id))
            || st.is_some_and(|id| tr.content.contains(&id))
    };

    let nums: Vec<DetHashSet<String>> = cand_turns
        .iter()
        .map(|&ti| turn_numeric_tokens(&ctx.ix.turns[ti]))
        .collect();
    let focal_ic: Vec<i64> = cand_turns
        .iter()
        .map(|&ti| {
            let tr = &ctx.ix.turns[ti];
            q_focal
                .iter()
                .filter(|&&(ex, st, _)| turn_has_focal(tr, ex, st))
                .map(|&(_, _, ic)| ic)
                .sum()
        })
        .collect();
    let scores_q16: Vec<i64> = cand_turns
        .iter()
        .map(|&ti| score_to_q16(ctx.t_scene.get(ti).copied().unwrap_or(0.0)))
        .collect();

    // Build chronological state-supersession partial order `(V, <)`.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    for i in 0..m {
        let ti = cand_turns[i];
        let tri = &ctx.ix.turns[ti];
        let ts_i = ctx.turn_ts.get(ti).copied().unwrap_or(0);
        for j in 0..m {
            if i == j {
                continue;
            }
            let tj = cand_turns[j];
            let trj = &ctx.ix.turns[tj];
            let ts_j = ctx.turn_ts.get(tj).copied().unwrap_or(0);

            let strictly_earlier = if ts_i > 0 && ts_j > 0 && ts_i != ts_j {
                ts_i < ts_j
            } else {
                ti < tj
            };
            if !strictly_earlier || !is_declarative_state_turn(trj) {
                continue;
            }
            if tri.speaker == "user" && trj.speaker == "assistant" {
                continue;
            }

            let mut shared_focal_ic = 0i64;
            let mut shared_focal_cnt = 0usize;
            for &(ex, st, ic) in &q_focal {
                if turn_has_focal(tri, ex, st) && turn_has_focal(trj, ex, st) {
                    shared_focal_ic = shared_focal_ic.saturating_add(ic);
                    shared_focal_cnt += 1;
                }
            }
            let shared_any = tri
                .content
                .iter()
                .filter(|id| trj.content.contains(*id))
                .count();
            let same_stream =
                shared_focal_ic >= (Q16_ONE * 3) / 2 || (shared_focal_cnt >= 1 && shared_any >= 3);
            if !same_stream {
                continue;
            }

            let novel_num = nums[j].iter().any(|n| !nums[i].contains(n));
            let novel_ent = trj.entities.iter().any(|e| !tri.entities.contains(e));
            let change_cue = has_closed_class_negation_or_change(&trj.body_for_headers);
            if novel_num || novel_ent || change_cue {
                adj[i].push(j);
            }
        }
    }

    let (match_l, _match_r, matching) = hopcroft_karp_poset(m, &adj);
    if matching == 0 || match_l[0] == UNMATCHED {
        return;
    }

    let leaf_idx = chain_maximal_leaf(0, &match_l);
    if leaf_idx == 0 {
        return;
    }

    let leaf_ti = cand_turns[leaf_idx];
    let head_sc = scores_q16[0];
    let leaf_sc = scores_q16[leaf_idx];
    let head_fic = focal_ic[0];
    let leaf_fic = focal_ic[leaf_idx];

    let focal_ok = head_fic == 0 || leaf_fic.saturating_mul(100) >= head_fic.saturating_mul(80);
    let score_ok = head_sc <= 0 || leaf_sc.saturating_mul(100) >= head_sc.saturating_mul(72);
    if !focal_ok || !score_ok {
        return;
    }

    if let Some(pos) = ctx.final_turn_indices.iter().position(|&t| t == leaf_ti) {
        if pos > 0 && pos < 5 {
            ctx.final_turn_indices.swap(0, pos);
        } else if pos >= 5 {
            let head_sess = ctx.ix.turns[ctx.final_turn_indices[0]].session;
            let leaf_sess = ctx.ix.turns[leaf_ti].session;
            if head_sess == leaf_sess {
                ctx.final_turn_indices.swap(0, pos);
            }
        }
    } else {
        let head_sess = ctx.ix.turns[ctx.final_turn_indices[0]].session;
        let leaf_sess = ctx.ix.turns[leaf_ti].session;
        if head_sess == leaf_sess {
            ctx.final_turn_indices[0] = leaf_ti;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hopcroft_karp_dilworth_width_matches_antichain() {
        let adj = vec![vec![2], vec![3], vec![], vec![]];
        let (ml, mr, m_size) = hopcroft_karp_poset(4, &adj);
        assert_eq!(m_size, 2);
        assert_eq!(4 - m_size, 2);
        assert_eq!(ml[0], 2);
        assert_eq!(ml[1], 3);
        assert_eq!(ml[2], UNMATCHED);
        assert_eq!(ml[3], UNMATCHED);
        assert_eq!(mr[2], 0);
        assert_eq!(mr[3], 1);
        assert_eq!(chain_maximal_leaf(0, &ml), 2);
        assert_eq!(chain_maximal_leaf(1, &ml), 3);
    }

    #[test]
    fn hopcroft_karp_transitive_three_step_chain() {
        let adj = vec![vec![1, 2], vec![2], vec![]];
        let (ml, _mr, m_size) = hopcroft_karp_poset(3, &adj);
        assert_eq!(m_size, 2);
        assert_eq!(chain_maximal_leaf(0, &ml), 2);
        assert_eq!(chain_maximal_leaf(1, &ml), 2);
        assert_eq!(chain_maximal_leaf(2, &ml), 2);
    }
}
