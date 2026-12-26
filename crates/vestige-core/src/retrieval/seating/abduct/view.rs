use super::*;

pub(super) fn apply_abductive_pragmatic_seating_view(
    view: &AbductSeatView<'_>,
    final_turn_indices: &mut Vec<usize>,
) {
    if final_turn_indices.len() < 2
        || view.final_session_indices.is_empty()
        || view.k < 2
        || view.ix.has_tool_calls
        || view.is_monologue_corpus
        || view.implicit_disclosure_locked
        || view.torrens_locked_head
        || view.ns > 24
        || (3..=12).contains(&view.ns)
        || c2_named_session(view.ix, final_turn_indices[0])
    {
        return;
    }

    if view.eff_it.assistant_attribution
        || view.eff_it.is_event_sequence
        || view.eff_it.sniper_how_many
        || eff_summary_request(view.query)
        || is_factual_past_lookup_query(view.query)
    {
        return;
    }

    let h0 = final_turn_indices[0];
    let h0_exact = view.t_exact_mask.get(h0).copied().unwrap_or(0) & view.q_group_mask;
    let low_exact_overlap =
        view.q_group_cnt > 0 && (h0_exact.count_ones() as usize) * 2 < view.q_group_cnt;
    let is_imp_adv = is_imperative_or_advisory_frame(view.query)
        || view.pref_on
        || is_implicit_constraint_planning_query(view.query, view.eff_it, view.pref_on);

    if !is_imp_adv && !low_exact_overlap {
        return;
    }

    let top_sessions: &[usize] =
        &view.final_session_indices[..view.final_session_indices.len().min(5)];
    let q_specs = build_query_abduct_specs(view.ix, view.ns, view.query);
    let q_atoms: Vec<String> = q_specs.iter().map(|s| s.word.clone()).collect();
    let q_stream = build_canonical_synset_stream(&q_atoms);

    let mut rev_cache: DetHashMap<String, BTreeMap<String, i64>> = DetHashMap::default();
    let mut score_by_turn: DetHashMap<usize, AbductiveTurnScore> = DetHashMap::default();
    let mut per_session_best: Vec<AbductiveTurnScore> = Vec::with_capacity(top_sessions.len() + 1);
    let mut s0_second_best: Option<AbductiveTurnScore> = None;

    for (rank_pos, &si) in top_sessions.iter().enumerate() {
        let Some(s_turns) = view.ix.session_turns.get(si) else {
            continue;
        };
        if s_turns.is_empty() {
            continue;
        }
        let session_units: Vec<TurnLexUnits> = s_turns
            .iter()
            .map(|&ti| extract_turn_lex_units(&view.ix.turns[ti].body_for_headers))
            .collect();
        let peyrard_model = build_session_peyrard_model(view.ix, &session_units);
        let entity_roles = build_session_entity_roles(view.ix, s_turns);

        // Mild session-rank prior so top-ranked sessions win close ties.
        let sess_prior_q16 = match rank_pos {
            0 => ONE / 2,
            1 => ONE / 4,
            2 => ONE / 8,
            _ => 0,
        };

        let mut sess_cands: Vec<AbductiveTurnScore> = Vec::new();

        for (local_idx, &ti) in s_turns.iter().enumerate() {
            let tr = &view.ix.turns[ti];
            let tu = &session_units[local_idx];
            let peyrard_q16 = peyrard_kl_salience_q16(tu, &peyrard_model);

            // Only declarative, non-backchannel, non-superseded user turns may be promoted.
            if tr.field != 0
                || tr.is_backchannel
                || tr.is_question
                || turn_is_superseded(view.ix, ti)
            {
                score_by_turn.insert(
                    ti,
                    AbductiveTurnScore {
                        turn_idx: ti,
                        session_idx: si,
                        abd_gain_q16: 0,
                        peyrard_q16,
                        coherence_rst_q16: 0,
                        ncs_q16: 0,
                        sw_rel_q16: 0,
                        total_q16: peyrard_q16.saturating_sub(2 * ONE),
                    },
                );
                continue;
            }

            let t_atoms = extract_substantive_atoms(&tr.body_for_headers);
            let abd_gain_q16 =
                score_abductive_gain_q16(view.ix, view.ns, &q_specs, &t_atoms, &mut rev_cache);
            let rst_mult_q16 = rst_nucleus_multiplier_q16(&tr.body_for_headers);
            let coherence_rst_q16 = coherence_rst_score_q16(local_idx, &entity_roles, rst_mult_q16);
            let mean_surp_q16 = mean_content_surprisal_q16(view.ix, &tu.content_tokens);
            let stop_ratio_q16 = if tu.raw_len == 0 {
                ONE
            } else {
                q16_div(tu.stop_or_wrapper_len as i64, tu.raw_len as i64)
            };
            let t_stream = build_canonical_synset_stream(&t_atoms);
            let ncs_q16 = ncd_similarity_q16(&q_stream, &t_stream);
            let sw_rel_q16 = sperber_wilson_relevance_q16(
                abd_gain_q16,
                mean_surp_q16,
                ncs_q16,
                tu.raw_len,
                stop_ratio_q16,
            );

            let closure_pen = if is_discourse_closure_or_meta_echo(view.ix, ti, "") {
                3 * ONE
            } else {
                0
            };

            let total_q16 = q16_mul(FUSE_W_SW_Q16, sw_rel_q16)
                .saturating_add(q16_mul(FUSE_W_PEYRARD_Q16, peyrard_q16))
                .saturating_add(q16_mul(FUSE_W_COH_Q16, coherence_rst_q16))
                .saturating_add(q16_mul(FUSE_W_ABD_Q16, abd_gain_q16))
                .saturating_add(sess_prior_q16)
                .saturating_sub(closure_pen);

            let rec = AbductiveTurnScore {
                turn_idx: ti,
                session_idx: si,
                abd_gain_q16,
                peyrard_q16,
                coherence_rst_q16,
                ncs_q16,
                sw_rel_q16,
                total_q16,
            };
            score_by_turn.insert(ti, rec);

            // Require genuine abductive/NCD or dense salient coherence evidence before nominating.
            let has_evidence = rec.abd_gain_q16 >= (ONE / 2)
                || rec.ncs_q16 >= (ONE / 4)
                || (rec.coherence_rst_q16 >= (ONE / 2)
                    && rec.peyrard_q16 >= PEYRARD_PROTECT_FLOOR_Q16);
            if has_evidence && !is_discourse_closure_or_meta_echo(view.ix, ti, "") {
                sess_cands.push(rec);
            }
        }

        sess_cands.sort_by(|a, b| {
            b.total_q16
                .cmp(&a.total_q16)
                .then_with(|| b.sw_rel_q16.cmp(&a.sw_rel_q16))
                .then_with(|| b.abd_gain_q16.cmp(&a.abd_gain_q16))
                .then_with(|| b.peyrard_q16.cmp(&a.peyrard_q16))
                .then_with(|| a.turn_idx.cmp(&b.turn_idx))
        });

        if let Some(&first) = sess_cands.first() {
            per_session_best.push(first);
            if rank_pos == 0
                && let Some(&second) = sess_cands.get(1)
                && second.abd_gain_q16 >= ONE
            {
                s0_second_best = Some(second);
            }
        }
    }

    if per_session_best.is_empty() {
        return;
    }
    if let Some(sec) = s0_second_best {
        per_session_best.push(sec);
    }
    per_session_best.sort_by(|a, b| {
        b.total_q16
            .cmp(&a.total_q16)
            .then_with(|| b.sw_rel_q16.cmp(&a.sw_rel_q16))
            .then_with(|| b.abd_gain_q16.cmp(&a.abd_gain_q16))
            .then_with(|| b.peyrard_q16.cmp(&a.peyrard_q16))
            .then_with(|| a.turn_idx.cmp(&b.turn_idx))
    });

    // Protect Slot 0 if it already carries a standing policy OR any substantive declarative user turn with solid Peyrard salience (never evict Gricean/Tropical or `star_bit` heads!).
    let star_bit = compute_star_bit(view.ix, view.plan);
    let h0_tr = &view.ix.turns[h0];
    let h0_has_star =
        star_bit != 0 && (view.t_exact_mask.get(h0).copied().unwrap_or(0) & star_bit) != 0;
    let h0_is_decl = h0_tr.field == 0
        && !h0_tr.is_question
        && !h0_tr.is_backchannel
        && !turn_is_superseded(view.ix, h0)
        && !is_discourse_closure_or_meta_echo(view.ix, h0, "");
    let h0_score = score_by_turn.get(&h0).copied();
    let h0_peyrard_ok = h0_score.is_none_or(|s| s.peyrard_q16 >= PEYRARD_PROTECT_FLOOR_Q16);
    let protect_slot0 = h0_tr.is_standing_policy
        || (!h0_tr.is_backchannel
            && !turn_is_superseded(view.ix, h0)
            && !is_discourse_closure_or_meta_echo(view.ix, h0, "")
            && (h0_has_star || (h0_is_decl && h0_peyrard_ok)));

    // Track declarative Top-10 turns carrying `star_bit` so no non-star candidate ever jumps ahead of a declarative `star_bit` winner on non-advisory queries.
    let top10_star_turns: DetHashSet<usize> = if star_bit == 0 {
        DetHashSet::default()
    } else {
        final_turn_indices
            .iter()
            .take(10)
            .copied()
            .filter(|&ti| {
                let tr = &view.ix.turns[ti];
                tr.field == 0
                    && !tr.is_question
                    && !tr.is_backchannel
                    && !turn_is_superseded(view.ix, ti)
                    && (view.t_exact_mask.get(ti).copied().unwrap_or(0) & star_bit) != 0
            })
            .collect()
    };

    let orig_tlen = final_turn_indices.len();
    let top_cap = 5usize.min(view.k).min(orig_tlen);
    let s0_top = top_sessions[0];
    // Protect calibrated Slots 0..=3 (preserving Gricean + Tropical Min-Plus self-disclosure seats); only touch Slot 0 when `h0` is a short zero-IC filler/backchannel/closure, otherwise Slot 4.
    let mut next_slot = if protect_slot0 {
        4usize.min(top_cap)
    } else {
        0usize
    };
    let mut seated: DetHashSet<usize> = DetHashSet::default();
    let mut seated_per_sess: DetHashMap<usize, usize> = DetHashMap::default();
    if protect_slot0 {
        seated.insert(h0);
        *seated_per_sess.entry(h0_tr.session).or_insert(0) += 1;
    }

    for cand in per_session_best {
        if next_slot >= top_cap {
            break;
        }
        if !seated.insert(cand.turn_idx) {
            continue;
        }
        let sess_cap = if cand.session_idx == s0_top { 2 } else { 1 };
        let used_in_sess = seated_per_sess.get(&cand.session_idx).copied().unwrap_or(0);
        if used_in_sess >= sess_cap {
            continue;
        }
        let cand_has_star = star_bit != 0
            && (view.t_exact_mask.get(cand.turn_idx).copied().unwrap_or(0) & star_bit) != 0;
        if !is_imp_adv && !top10_star_turns.is_empty() && !cand_has_star {
            continue;
        }

        // Check incumbent at `next_slot`: only replace if incumbent is a weaker turn / filler / question / assistant echo, OR candidate strictly dominates on pragmatic total score.
        let incumbent = final_turn_indices[next_slot];
        if incumbent == cand.turn_idx {
            *seated_per_sess.entry(cand.session_idx).or_insert(0) += 1;
            next_slot += 1;
            continue;
        }
        if top10_star_turns.contains(&incumbent) && !cand_has_star {
            next_slot += 1;
            continue;
        }
        let inc_tr = &view.ix.turns[incumbent];
        let inc_is_zero_filler = (next_slot == 0 || inc_tr.content.len() < 4)
            && score_by_turn
                .get(&incumbent)
                .is_some_and(|s| s.peyrard_q16 < PEYRARD_PROTECT_FLOOR_Q16);
        let inc_is_struct_weak = inc_tr.field != 0
            || inc_tr.is_question
            || inc_tr.is_backchannel
            || turn_is_superseded(view.ix, incumbent)
            || is_discourse_closure_or_meta_echo(view.ix, incumbent, "")
            || inc_is_zero_filler;
        let inc_has_exact = view.q_group_mask != 0
            && (view.t_exact_mask.get(incumbent).copied().unwrap_or(0) & view.q_group_mask) != 0;
        // Protect substantive declarative user turns in Slots 0..=3 (preserves Gricean/Tropical self-disclosure & factual seats).
        let inc_is_weak = inc_is_struct_weak
            || (next_slot >= 4
                && !inc_has_exact
                && cand.abd_gain_q16 >= 2 * ONE
                && score_by_turn
                    .get(&incumbent)
                    .is_none_or(|s| cand.total_q16 > s.total_q16.saturating_add(ONE / 2)));

        if !inc_is_weak {
            next_slot += 1;
            continue;
        }

        if let Some(pos) = final_turn_indices.iter().position(|&t| t == cand.turn_idx) {
            if pos < next_slot {
                continue;
            }
            final_turn_indices.remove(pos);
        }
        let ins = next_slot.min(final_turn_indices.len());
        final_turn_indices.insert(ins, cand.turn_idx);
        *seated_per_sess.entry(cand.session_idx).or_insert(0) += 1;
        next_slot = if next_slot == 0 {
            4usize.min(top_cap)
        } else {
            next_slot + 1
        };
    }

    final_turn_indices.truncate(orig_tlen);
}
