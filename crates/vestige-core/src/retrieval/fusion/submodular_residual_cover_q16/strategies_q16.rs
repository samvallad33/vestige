use super::*;

/// Mode A: `#855` Open-Circuit Residual Peeling + Bridge-Entity Submodular Marginal-Gain Seating.
pub(super) fn run_open_circuit_bridge_peeling(
    inp: &SubmodularCoverInput<'_>,
    final_turn_indices: &mut Vec<usize>,
    final_session_indices: &mut Vec<usize>,
) {
    let Some(&h0) = final_turn_indices.first() else {
        return;
    };
    let h0_sess = inp.ix.turns[h0].session;
    let mut covered_mask = inp.t_exact_mask.get(h0).copied().unwrap_or(0) & inp.q_group_mask;
    let mut covered_sessions: DetHashSet<usize> = DetHashSet::default();
    covered_sessions.insert(h0_sess);

    // Collect query token IDs so bridge extraction picks strictly non-query entities from Slot 0.
    let mut q_tok_ids: DetHashSet<u32> = DetHashSet::default();
    for tok in crate::retrieval::raw_tokens(inp.query) {
        if let Some(id) = inp.ix.vocab.get(&tok) {
            q_tok_ids.insert(id);
        }
        if let Some(id) = inp.ix.vocab.get(&crate::retrieval::stem(&tok)) {
            q_tok_ids.insert(id);
        }
    }
    let bridge_ids = extract_slot0_bridge_ids(inp.ix, h0, &q_tok_ids, 4);

    // Build bounded candidate pool: current Top-32 turns + `#855` witness spine + frontier + bridge postings.
    let mut pool: Vec<usize> = Vec::new();
    let mut seen_pool: DetHashSet<usize> = DetHashSet::default();
    seen_pool.insert(h0);
    for &ti in final_turn_indices.iter().take(32) {
        if seen_pool.insert(ti) {
            pool.push(ti);
        }
    }
    for &ti in &inp.ghostcurrent.witness_spine {
        if ti < inp.ix.turns.len() && seen_pool.insert(ti) {
            pool.push(ti);
        }
    }
    if let Some(ft) = inp.ghostcurrent.frontier_turn_idx
        && ft < inp.ix.turns.len()
        && seen_pool.insert(ft)
    {
        pool.push(ft);
    }
    for &(bid, _) in &bridge_ids {
        if let Some(post) = inp.ix.t_postings.get(bid as usize) {
            for &ti_u32 in post.iter().take(24) {
                let ti = ti_u32 as usize;
                if ti < inp.ix.turns.len()
                    && inp.ix.turns[ti].session != h0_sess
                    && seen_pool.insert(ti)
                {
                    pool.push(ti);
                }
            }
        }
    }

    let spine_set: DetHashSet<usize> = inp.ghostcurrent.witness_spine.iter().copied().collect();
    // Preserve Slot 0 and any distinct-session exact-matching turns already seated in Slots 1..3; only replace redundant same-session clones or Slot 4 with at most 1 genuine `newly_covered > 0` residual/bridge turn so calibrated Top-4 multi-session evidence is never evicted.
    let target_k = inp.k.min(5).min(final_turn_indices.len().max(1));
    let mut selected: Vec<usize> = vec![h0];
    let preserve_cap = target_k.saturating_sub(1).min(3);
    // Inspect strictly Slots 1..=2 so distinct-session incumbents stay locked while same-session clones or empty slots yield cleanly to a residual `newly_covered > 0` bridge turn.
    for &ti in final_turn_indices.iter().skip(1).take(2) {
        if selected.len() >= preserve_cap {
            break;
        }
        let tr = &inp.ix.turns[ti];
        let t_m = inp.t_exact_mask.get(ti).copied().unwrap_or(0) & inp.q_group_mask;
        if t_m != 0
            && !covered_sessions.contains(&tr.session)
            && !tr.is_backchannel
            && !turn_is_superseded(inp.ix, ti)
            && !is_discourse_closure_or_meta_echo(inp.ix, ti, inp.query)
        {
            selected.push(ti);
            covered_mask |= t_m;
            covered_sessions.insert(tr.session);
        }
    }
    let preserved_len = selected.len();

    // Greedy submodular marginal gain for at most 1 residual slot (strictly requiring newly_covered > 0).
    let max_total = (preserved_len + 1).min(target_k);
    while selected.len() < max_total {
        let uncovered_mask = inp.q_group_mask & !covered_mask;
        if uncovered_mask == 0 {
            break;
        }
        let mut best_pick: Option<(usize, i64)> = None;

        for &ti in &pool {
            if selected.contains(&ti) {
                continue;
            }
            let tr = &inp.ix.turns[ti];
            if tr.is_backchannel
                || turn_is_superseded(inp.ix, ti)
                || is_discourse_closure_or_meta_echo(inp.ix, ti, inp.query)
            {
                continue;
            }

            let t_mask = inp.t_exact_mask.get(ti).copied().unwrap_or(0);
            let newly_covered = (t_mask & uncovered_mask).count_ones() as i64;
            if newly_covered == 0 {
                continue;
            }
            let is_new_sess = !covered_sessions.contains(&tr.session);

            // Bridge resonance with Slot 0's highest-IDF non-query entities across sessions.
            let mut bridge_q16: i64 = 0;
            if is_new_sess && tr.session != h0_sess {
                for &(bid, ic) in &bridge_ids {
                    if tr.content.contains(&bid) || tr.entities.contains(&bid) {
                        bridge_q16 = bridge_q16.saturating_add((ic * 5) >> 2);
                    }
                }
            }
            let bridge_capped = bridge_q16.min(Q16_ONE.saturating_mul(2));

            let spine_bonus =
                if spine_set.contains(&ti) || inp.ghostcurrent.frontier_turn_idx == Some(ti) {
                    Q16_ONE
                } else {
                    0
                };

            let base_rel = (inp.t_scene.at_i64(ti) >> 2).min(Q16_ONE);

            let sess_delta = if is_new_sess { Q16_ONE >> 1 } else { 0 };

            let gain_q16 = newly_covered
                .saturating_mul(Q16_ONE.saturating_mul(2))
                .saturating_add(bridge_capped)
                .saturating_add(spine_bonus)
                .saturating_add(base_rel)
                .saturating_add(sess_delta);

            let better = match best_pick {
                None => true,
                Some((prev_ti, prev_g)) => {
                    gain_q16 > prev_g || (gain_q16 == prev_g && ti < prev_ti)
                }
            };
            if better {
                best_pick = Some((ti, gain_q16));
            }
        }

        let Some((win_ti, win_gain)) = best_pick else {
            break;
        };
        if win_gain <= 0 {
            break;
        }
        selected.push(win_ti);
        covered_mask |= inp.t_exact_mask.get(win_ti).copied().unwrap_or(0) & inp.q_group_mask;
        covered_sessions.insert(inp.ix.turns[win_ti].session);
    }

    if selected.len() <= preserved_len {
        return;
    }

    // Splice `selected` to the front of `final_turn_indices`.
    let orig_tlen = final_turn_indices.len();
    let sel_set: DetHashSet<usize> = selected.iter().copied().collect();
    let mut merged = selected.clone();
    for &ti in final_turn_indices.iter() {
        if !sel_set.contains(&ti) {
            merged.push(ti);
        }
    }
    merged.truncate(orig_tlen.max(inp.k));
    *final_turn_indices = merged;

    // Only sync the newly peeled residual turn's session at `preserved_len` (Slot 1 when Slots 1..
    if let Some(&new_ti) = selected.last() {
        let new_si = inp.ix.turns[new_ti].session;
        let orig_slen = final_session_indices.len();
        let target_s_slot = preserved_len.min(inp.k.saturating_sub(1));
        if orig_slen > target_s_slot
            && !final_session_indices
                .iter()
                .take(target_s_slot)
                .any(|&s| s == new_si)
        {
            if let Some(pos) = final_session_indices.iter().position(|&s| s == new_si) {
                if pos > target_s_slot {
                    final_session_indices.remove(pos);
                    final_session_indices.insert(target_s_slot, new_si);
                }
            } else {
                final_session_indices.insert(target_s_slot, new_si);
                final_session_indices.truncate(orig_slen);
            }
        }
    }
}

/// Mode B: Multi-Session Instance Cover — guarantees up to `k` distinct matching sessions land inside Top-5 turns on counting/aggregation queries while preserving globally-ranked `final_session_indices` untouched.
pub(super) fn run_multi_session_instance_cover(
    inp: &SubmodularCoverInput<'_>,
    final_turn_indices: &mut Vec<usize>,
    final_session_indices: &mut Vec<usize>,
) {
    let Some(&raw_h0) = final_turn_indices.first() else {
        return;
    };
    let target_k = inp.k.min(5);
    let user_preferred = !inp.eff_it.assistant_attribution;
    // If Slot 0 is an assistant echo on a user-attributed temporal/multi-session query and its own session has a stronger substantive user turn, promote that user turn to Slot 0.
    let h0 = if user_preferred && inp.ix.turns[raw_h0].field == 1 {
        let h0_sess = inp.ix.turns[raw_h0].session;
        best_substantive_turn_in_session(inp, h0_sess)
            .filter(|&cand| inp.ix.turns[cand].field == 0)
            .unwrap_or(raw_h0)
    } else {
        raw_h0
    };
    let mut selected: Vec<usize> = vec![h0];
    let mut used_sessions: DetHashSet<usize> = DetHashSet::default();
    used_sessions.insert(inp.ix.turns[h0].session);

    // Pass 1: align turns with the globally-optimized Top-`target_k` distinct sessions first, preferring Berberich TIMEX + user-attributed substantive turns over assistant echoes.
    for &si in final_session_indices.iter().take(target_k) {
        if selected.len() >= target_k {
            break;
        }
        if used_sessions.contains(&si) {
            continue;
        }
        let best_in_s = if inp.s_score.at_i64(si) > 0 {
            best_substantive_turn_in_session(inp, si)
        } else {
            None
        };
        if let Some(best_ti) = best_in_s {
            selected.push(best_ti);
            used_sessions.insert(si);
        } else if let Some(&ti) = final_turn_indices.iter().find(|&&ti| {
            let tr = &inp.ix.turns[ti];
            tr.session == si
                && !tr.is_backchannel
                && !turn_is_superseded(inp.ix, ti)
                && ((inp.t_exact_mask.get(ti).copied().unwrap_or(0) & inp.q_group_mask) != 0
                    || inp.t_scene.at_i64(ti) > 0)
        }) {
            selected.push(ti);
            used_sessions.insert(si);
        }
    }

    // Pass 2: fill any remaining distinct-session turn slots from `final_turn_indices`.
    for &ti in final_turn_indices.iter().skip(1) {
        if selected.len() >= target_k {
            break;
        }
        let tr = &inp.ix.turns[ti];
        if used_sessions.contains(&tr.session)
            || tr.is_backchannel
            || turn_is_superseded(inp.ix, ti)
        {
            continue;
        }
        let has_cov = (inp.t_exact_mask.get(ti).copied().unwrap_or(0) & inp.q_group_mask) != 0
            || inp.t_scene.at_i64(ti) > 0;
        if has_cov {
            selected.push(ti);
            used_sessions.insert(tr.session);
        }
    }

    if selected.len() <= 1 {
        return;
    }

    let orig_tlen = final_turn_indices.len();
    let sel_set: DetHashSet<usize> = selected.iter().copied().collect();
    let mut merged = selected.clone();
    for &ti in final_turn_indices.iter() {
        if !sel_set.contains(&ti) {
            merged.push(ti);
        }
    }
    merged.truncate(orig_tlen.max(inp.k));
    *final_turn_indices = merged;
}

/// Mode C: Maximum-Entropy Chronological Spine Stratifier — partitions all qualified matching sessions into `k` evenly spaced chronological quantiles `[genesis, mid..., tail]` with strict 1-turn-per-session diversity.
pub(super) fn run_chronological_stratified_spine(
    inp: &SubmodularCoverInput<'_>,
    final_turn_indices: &mut Vec<usize>,
    final_session_indices: &mut Vec<usize>,
) {
    let target_k = inp.k.min(5);
    if target_k < 2 || inp.ix.session_turns.len() < 2 {
        return;
    }

    // Collect qualified sessions (top 24 by lexical/graph score with positive signal).
    let mut qualified_sessions: Vec<(usize, i64)> = final_session_indices
        .iter()
        .copied()
        .filter(|&si| {
            let sc = inp.s_score.at_i64(si);
            sc > 0
                || inp.ix.session_turns.get(si).is_some_and(|ts| {
                    ts.iter().any(|&ti| {
                        (inp.t_exact_mask.get(ti).copied().unwrap_or(0) & inp.q_group_mask) != 0
                    })
                })
        })
        .map(|si| (si, inp.s_score.at_i64(si)))
        .collect();

    if qualified_sessions.len() < 2 {
        return;
    }

    // Retain sessions within 25% of top score (capped at 16) so irrelevant noise sessions don't dilute the spine.
    let top_sc = qualified_sessions.iter().map(|x| x.1).max().unwrap_or(0);
    let floor_sc = top_sc >> 2;
    qualified_sessions.retain(|&(_, sc)| sc >= floor_sc || top_sc <= 0);
    qualified_sessions.truncate(16);

    if qualified_sessions.len() < 2 {
        return;
    }

    // Sort qualified sessions chronologically by `(session_ts, si)`.
    qualified_sessions.sort_by(|a, b| {
        let ta = inp.ix.session_ts.get(a.0).copied().unwrap_or(0);
        let tb = inp.ix.session_ts.get(b.0).copied().unwrap_or(0);
        ta.cmp(&tb).then_with(|| a.0.cmp(&b.0))
    });

    let m = qualified_sessions.len();
    let pick_n = target_k.min(m);
    let mut chosen_sessions: Vec<usize> = Vec::with_capacity(pick_n);
    let mut chosen_turns: Vec<usize> = Vec::with_capacity(pick_n);

    for j in 0..pick_n {
        let pos = if pick_n == 1 {
            0
        } else {
            (j * (m - 1)) / (pick_n - 1)
        };
        let si = qualified_sessions[pos].0;
        if chosen_sessions.contains(&si) {
            continue;
        }
        if let Some(best_ti) = best_substantive_turn_in_session(inp, si) {
            chosen_sessions.push(si);
            chosen_turns.push(best_ti);
        }
    }

    if chosen_turns.len() < 2 {
        return;
    }

    let sel_t: DetHashSet<usize> = chosen_turns.iter().copied().collect();
    let mut merged_t = chosen_turns.clone();
    for &ti in final_turn_indices.iter() {
        if !sel_t.contains(&ti) {
            merged_t.push(ti);
        }
    }
    *final_turn_indices = merged_t;

    let sel_s: DetHashSet<usize> = chosen_sessions.iter().copied().collect();
    let mut merged_s = chosen_sessions;
    for &si in final_session_indices.iter() {
        if !sel_s.contains(&si) {
            merged_s.push(si);
        }
    }
    *final_session_indices = merged_s;
}

/// Pick the strongest non-backchannel, non-superseded substantive turn inside session `si`, incorporating Berberich TIMEX × event-coverage weighting on temporal queries and role preference for user assertions on non-assistant-attributed queries.
pub(super) fn best_substantive_turn_in_session(
    inp: &SubmodularCoverInput<'_>,
    si: usize,
) -> Option<usize> {
    let turn_list = inp.ix.session_turns.get(si)?;
    let is_temp_q = inp.eff_it.temporal || inp.eff_it.sniper_when;
    let prefer_user = !inp.eff_it.assistant_attribution;
    let allow_hist_sup = inp.eff_it.temporal
        || inp.eff_it.sniper_when
        || inp.eff_it.sniper_how_many
        || inp.eff_it.multi_hop;
    let mut best: Option<(usize, i64)> = None;
    for &ti in turn_list {
        let tr = &inp.ix.turns[ti];
        if tr.is_backchannel
            || (!allow_hist_sup && turn_is_superseded(inp.ix, ti))
            || is_discourse_closure_or_meta_echo(inp.ix, ti, inp.query)
        {
            continue;
        }
        let cov =
            (inp.t_exact_mask.get(ti).copied().unwrap_or(0) & inp.q_group_mask).count_ones() as i64;
        let rel = inp.t_scene.at_i64(ti) >> 2;
        let is_substantive_user = tr.field == 0 && tr.content.len() >= 10;
        let user_bonus = if prefer_user && tr.field == 0 {
            if is_substantive_user && (cov > 0 || tr.has_temporal || tr.has_numeric) {
                Q16_ONE.saturating_mul(2)
            } else {
                49_152
            }
        } else if !prefer_user && tr.field == 1 {
            32_768
        } else {
            0
        };
        let timex_bonus = if is_temp_q && (tr.has_temporal || !tr.resolved_timex.is_empty()) {
            if cov > 0 { Q16_ONE } else { Q16_ONE >> 1 }
        } else {
            0
        };
        // Never penalize substantive multi-clause user context turns that end with a trailing help request (`"I'm working on sprint 2... can you help me?"`).
        let decl_penalty = if tr.is_pure_info_question && tr.content.len() < 10 {
            -24_576
        } else {
            0
        };
        let sc = cov
            .saturating_mul(Q16_ONE)
            .saturating_add(rel)
            .saturating_add(user_bonus)
            .saturating_add(timex_bonus)
            .saturating_add(decl_penalty);
        let better = match best {
            None => true,
            Some((prev_ti, prev_sc)) => sc > prev_sc || (sc == prev_sc && ti < prev_ti),
        };
        if better {
            best = Some((ti, sc));
        }
    }
    best.map(|(ti, _)| ti)
}
