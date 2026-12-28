use super::*;

/// Score a turn's `content` + `\u{1}stem:...` `feats` against `FstConceptMaps`, deduplicating exact and stemmed forms per canonical group key.
pub(super) fn score_turn_concepts_full(
    tr: &TurnIx,
    maps: &FstConceptMaps,
    allow_siblings: bool,
    skip_other_speaker: bool,
) -> (f32, f32, f32, u32, u32, u32) {
    let mut best_d: DetHashMap<u32, f32> = DetHashMap::default();
    let mut best_f: DetHashMap<u32, f32> = DetHashMap::default();
    let mut best_s: DetHashMap<u32, f32> = DetHashMap::default();

    let mut visit_id = |cid: u32| {
        if skip_other_speaker && tr.other_speaker_terms.contains(&cid) {
            return;
        }
        if let Some(&(w, grp)) = maps.direct_weights.get(&cid) {
            best_d
                .entry(grp)
                .and_modify(|cur| {
                    if w > *cur {
                        *cur = w;
                    }
                })
                .or_insert(w);
        } else if let Some(&(w, grp)) = maps.fst_weights.get(&cid) {
            best_f
                .entry(grp)
                .and_modify(|cur| {
                    if w > *cur {
                        *cur = w;
                    }
                })
                .or_insert(w);
        }
        if allow_siblings
            && !maps.direct_weights.contains_key(&cid)
            && !maps.fst_weights.contains_key(&cid)
            && let Some(&(w, grp)) = maps.sibling_weights.get(&cid)
        {
            best_s
                .entry(grp)
                .and_modify(|cur| {
                    if w > *cur {
                        *cur = w;
                    }
                })
                .or_insert(w);
        }
    };

    for &cid in &tr.content {
        visit_id(cid);
    }
    for f in &tr.feats {
        if maps.direct_weights.contains_key(&f.id)
            || maps.fst_weights.contains_key(&f.id)
            || (allow_siblings && maps.sibling_weights.contains_key(&f.id))
        {
            visit_id(f.id);
        }
    }

    let direct: f32 = best_d.values().sum();
    let fst: f32 = best_f.values().sum();
    let sib: f32 = best_s.values().sum();
    (
        direct,
        fst,
        sib,
        best_d.len() as u32,
        best_f.len() as u32,
        best_s.len() as u32,
    )
}

/// Convenience wrapper for advice/disclosure regimes without B4 sibling expansion.
pub(super) fn score_turn_concepts(tr: &TurnIx, maps: &FstConceptMaps) -> (f32, f32, u32, u32) {
    let (d, f, _, dh, fh, _) = score_turn_concepts_full(tr, maps, false, false);
    (d, f, dh, fh)
}

/// Check whether turn is a concise declarative 1st-person disclosure paired with a concise non-question assistant reply in the same session.
pub(super) fn find_sparse_personal_disclosure_pairs(ix: &Index) -> Vec<(usize, usize, bool)> {
    let mut pairs = Vec::new();
    let nt = ix.turns.len();
    for i in 0..nt.saturating_sub(1) {
        let u = &ix.turns[i];
        let a = &ix.turns[i + 1];
        if u.session != a.session || u.field != 0 || a.field != 1 {
            continue;
        }
        if u.is_question || a.is_question || u.is_backchannel {
            continue;
        }
        let ut = &u.body_for_headers;
        let at = &a.body_for_headers;
        if ut.contains('?') || at.contains('?') {
            continue;
        }
        let uw = ut.split_whitespace().count();
        let aw = at.split_whitespace().count();
        if !(3..=42).contains(&uw) || !(3..=50).contains(&aw) {
            continue;
        }
        if is_request_or_gratitude_wrapper(ut) || is_assistant_task_or_closing_reply(at) {
            continue;
        }
        let u_toks = raw_tokens(ut);
        // Require a 1st-person subject in the opening clause (first 7 tokens) so quoted or embedded pronouns inside creative-writing prompts are excluded.
        let has_leading_1sg = u_toks.iter().take(7).any(|w| {
            matches!(
                w.as_str(),
                "i" | "i'm"
                    | "i've"
                    | "i'd"
                    | "i'll"
                    | "my"
                    | "me"
                    | "mine"
                    | "we"
                    | "we're"
                    | "we've"
                    | "our"
                    | "ours"
            )
        });
        if !has_leading_1sg {
            continue;
        }
        let mem_ack = is_explicit_memory_ack(at);
        pairs.push((i, i + 1, mem_ack));
    }
    pairs
}

/// Regime A: Sparse personal-disclosure elevation (elevates corpus-rare declarative user disclosure + assistant acknowledgment pairs on implicit advice and direct personal-profile recall queries).
pub(super) fn apply_sparse_personal_disclosure_regime(ctx: &mut RankCtx<'_>) -> bool {
    if ctx.ix.has_tool_calls
        || ctx.has_named_speakers_eff
        || ctx
            .final_turn_indices
            .first()
            .is_some_and(|&t0| ctx.ix.turns[t0].is_standing_policy)
        || ctx.eff_it.is_event_sequence
        || ctx.eff_it.assistant_attribution
        || ctx.torrens_locked_head
    {
        return false;
    }

    let raw_pairs = find_sparse_personal_disclosure_pairs(ctx.ix);
    // Preserve synthetic sparse haystack behavior (`1..=6` pairs & `< 1.8%` density); on denser real chats (ConvoMem / LME), retain explicit memory-ack pairs if `1..=8` exist, otherwise fall through cleanly to Regime C without locking out dense rescue.
    let is_sparse_haystack =
        !raw_pairs.is_empty() && raw_pairs.len() <= 6 && raw_pairs.len() * 55 <= ctx.nt;
    let pairs: Vec<(usize, usize, bool)> = if is_sparse_haystack {
        raw_pairs
    } else {
        let ack_only: Vec<(usize, usize, bool)> =
            raw_pairs.into_iter().filter(|&(_, _, ack)| ack).collect();
        if (1..=8).contains(&ack_only.len()) && ack_only.len() * 20 <= ctx.nt {
            ack_only
        } else {
            return false;
        }
    };
    let ql_sp = ctx.q.text.trim().to_ascii_lowercase();
    let has_past_recall_sp = has_closed_phrase_8(&ql_sp);
    let is_sparse_wh_advice = ql_sp.starts_with("what are the best ")
        || ql_sp.starts_with("what are some ")
        || ql_sp.starts_with("what could be ")
        || ql_sp.starts_with("what might be ");
    let is_wh_fact_sp = !is_sparse_wh_advice
        && (ql_sp.starts_with("who ")
            || ql_sp.starts_with("which ")
            || ql_sp.starts_with("where ")
            || ql_sp.starts_with("when ")
            || ql_sp.starts_with("what was ")
            || ql_sp.starts_with("what were ")
            || ql_sp.starts_with("what is the ")
            || raw_tokens(&ql_sp)
                .iter()
                .any(|w| matches!(w.as_str(), "first" | "last" | "ago" | "yesterday")));
    let has_any_ack = pairs.iter().any(|&(_, _, ack)| ack);
    let advice_q = is_implicit_advice_frame(&ctx.q.text)
        || (is_sparse_haystack
            && has_any_ack
            && ql_sp.ends_with('?')
            && !has_past_recall_sp
            && !is_wh_fact_sp
            && !ctx.eff_it.temporal
            && !ctx.plan.intent.current_state
            && !ctx.eff_it.multi_hop
            && !ctx.eff_it.sniper_when
            && !ctx.eff_it.sniper_how_many
            && !is_personal_profile_recall_query(&ctx.q.text));
    // Sparse 1SG schedule/location frames ("when is my ...", "when am i ...", "where am i ...")
    // excluding past-tense and counting queries.
    let is_sparse_1sg_schedule = is_sparse_haystack
        && pairs.len() == 1
        && !ctx.plan.intent.current_state
        && !has_past_recall_sp
        && !ctx.eff_it.sniper_how_many
        && (ql_sp.starts_with("when is my ")
            || ql_sp.starts_with("when am i ")
            || ql_sp.starts_with("where am i "));
    // On sparse haystacks (`is_sparse_haystack == true`), 1st-person profile recall queries
    // ("Have I told you ... before?", "Have I told you about any recent changes...?") remain
    // eligible when an explicit memory-ack pair exists in the haystack (still excluding "when did").
    let profile_q = !advice_q
        && ((is_sparse_haystack && has_any_ack) || is_sparse_1sg_schedule || !ctx.eff_it.temporal)
        && (!ctx.eff_it.sniper_when || is_sparse_1sg_schedule)
        && !ctx.eff_it.sniper_how_many
        && (is_personal_profile_recall_query(&ctx.q.text) || is_sparse_1sg_schedule);
    if !advice_q && !profile_q {
        return false;
    }
    // On dense multi-session chats (`!is_sparse_haystack`), open-ended advice queries are handled by Regime C (`apply_dense_advice_user_rescue`) and downstream Gricean seating — never let an ambient `"I'll make a note"` pair hijack Slots 0..1 here.
    if !is_sparse_haystack && advice_q {
        return false;
    }

    let empty_sp = DetHashSet::default();
    let maps = build_fst_concept_map(ctx, &empty_sp);
    let mut pair_turns: Vec<usize> = Vec::with_capacity(pairs.len() * 2);
    for &(u_idx, a_idx, _) in &pairs {
        pair_turns.push(u_idx);
        pair_turns.push(a_idx);
    }
    let galois_scores =
        score_signed_galois_candidates_q16(ctx.ix, &ctx.q.text, &pair_turns, &BTreeSet::new());

    let mut scored_pairs: Vec<(usize, usize, f32, bool, bool, f32, bool)> =
        Vec::with_capacity(pairs.len());
    for &(u_idx, a_idx, mem_ack) in &pairs {
        let (ud, uf, _, _) = score_turn_concepts(&ctx.ix.turns[u_idx], &maps);
        let (ad, af, _, _) = score_turn_concepts(&ctx.ix.turns[a_idx], &maps);
        let ug = galois_scores.get(&u_idx).copied().unwrap_or_default();
        let ag = galois_scores.get(&a_idx).copied().unwrap_or_default();
        let haz = ((ug.hazard_resonance_q16.max(ag.hazard_resonance_q16) as f32) / 65_536.0)
            .min(4.0)
            * 4.5;
        let g_meet = ((ug.galois_meet_q16.saturating_add(ag.galois_meet_q16) as f32) / 65_536.0)
            .min(6.0)
            * 1.4;
        // Strong conceptual / hazard / Galois / Adhikari taxonomic-subsumption alignment.
        let mut tax_sub_score: f32 = 0.0;
        if is_sparse_haystack && profile_q {
            let q_cw: Vec<String> = raw_tokens(&ctx.q.text)
                .into_iter()
                .filter(|w| w.len() >= 4 && crate::retrieval::is_content(w))
                .collect();
            for &cid in &ctx.ix.turns[u_idx].content {
                if let Some(u_name) = ctx.ix.vocab.names.get(cid as usize)
                    && !u_name.starts_with('\u{1}')
                    && u_name.len() >= 4
                {
                    let mut best_u = 0u16;
                    for qw in &q_cw {
                        let h = crate::wordnet::heyting_implication_ic_q16(u_name, qw);
                        if h > best_u {
                            best_u = h;
                        }
                        if best_u < 72
                            && (crate::wordnet::upward_hypernyms(u_name, 3)
                                .iter()
                                .any(|&p| p == qw || p.split('_').any(|sp| sp == qw))
                                || crate::wordnet::gloss_tokens_of(u_name)
                                    .iter()
                                    .any(|&gt| gt == qw)
                                || crate::wikidata::upward_containers(u_name, 2).iter().any(
                                    |&cont| {
                                        cont == qw
                                            || cont.split_ascii_whitespace().any(|sp| sp == qw)
                                    },
                                )
                                || crate::conceptnet::two_hop_neighbors(u_name, 10).iter().any(
                                    |&(cn, _)| {
                                        cn == qw || cn.split_ascii_whitespace().any(|sp| sp == qw)
                                    },
                                ))
                        {
                            best_u = 72;
                        }
                    }
                    if best_u >= 72 {
                        tax_sub_score += (best_u as f32) / 36.0;
                    }
                }
            }
        }
        let pair_in_top5_sess = ctx
            .final_session_indices
            .iter()
            .take(5)
            .any(|&s| s == ctx.ix.turns[u_idx].session);
        let has_strong_concept_link = if is_sparse_haystack {
            (ud + ad) >= 1.0 || haz > 0.0 || g_meet > 0.0 || tax_sub_score >= 1.5
        } else {
            (ud + ad) >= 2.2
                || haz >= 2.5
                || (pair_in_top5_sess && ((ud + ad) >= 1.1 || g_meet >= 1.4))
        };
        let ack_bonus = if mem_ack { 18.0 } else { 1.5 };
        let has_any_bridge =
            (ud + ad) > 0.0 || (uf + af) > 0.0 || haz > 0.0 || g_meet > 0.0 || tax_sub_score > 0.0;
        let sc = (ud + ad) * 2.0
            + (uf + af) * 1.15
            + haz
            + g_meet
            + tax_sub_score * 2.5
            + ack_bonus
            + 0.10 * ctx.t_scene[u_idx].max(0.0);
        scored_pairs.push((
            u_idx,
            a_idx,
            sc,
            mem_ack,
            has_strong_concept_link,
            ud + ad,
            has_any_bridge,
        ));
    }
    scored_pairs.sort_by(|a, b| {
        b.2.partial_cmp(&a.2)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    // On dense real chats (`!is_sparse_haystack`) for open-ended advice queries (`advice_q`), require genuine direct concept/hazard/Galois alignment on the winning `ack_only` pair so unrelated scheduling `"make a note"` distractors never hijack Slots 0..1 or lock out Regime C / Revealed-Preference / Gricean rescue.
    if !is_sparse_haystack && advice_q && !scored_pairs[0].4 {
        return false;
    }

    if profile_q {
        let (u_star, a_star, _, best_ack, best_link, best_direct, _) = scored_pairs[0];
        let t0_is_winner = ctx
            .final_turn_indices
            .first()
            .is_some_and(|&t0| t0 == u_star || t0 == a_star);
        let u_ex =
            (ctx.t_exact_mask.get(u_star).copied().unwrap_or(0) & ctx.q_group_mask).count_ones();
        // Zero-Steal Guard for multi-pair / dense haystacks (prevents ShareGPT memory-ack hijacks
        // when the current top session already has an exact topical match and the candidate pair
        // has zero lexical or conceptual link).
        if !t0_is_winner && u_ex == 0 && best_direct == 0.0 {
            let s0_opt = ctx.final_session_indices.first().copied();
            let sw = ctx.ix.turns[u_star].session;
            if let Some(s0) = s0_opt
                && s0 != sw
            {
                let s0_sc = ctx.s_score.get(s0).copied().unwrap_or(0.0);
                let sw_sc = ctx.s_score.get(sw).copied().unwrap_or(0.0);
                let s0_has_exact = ctx.ix.session_turns[s0].iter().any(|&ti| {
                    let tr = &ctx.ix.turns[ti];
                    tr.field == 0
                        && !tr.is_question
                        && !tr.is_backchannel
                        && (ctx.t_exact_mask.get(ti).copied().unwrap_or(0) & ctx.q_group_mask) != 0
                });
                // Compute Q16.16 Shannon surprisal of sparse pair set: I = log2(N_t) - log2(2*P).
                let nt_f = (ctx.nt.max(1) as f32).log2();
                let p_f = ((2 * pairs.len()).max(1) as f32).log2();
                let i_sparse_q16 = (((nt_f - p_f).max(0.0)) * 65_536.0) as u64;
                // On genuine 1-pair extreme-sparsity haystacks (`I_sparse >= 4.5 bits = 294_912`),
                // check whether Top-3 turns cover any rare query content stem.
                let q_rare_stems: Vec<String> = raw_tokens(&ctx.q.text)
                    .into_iter()
                    .map(|w| w.to_ascii_lowercase())
                    .filter(|w| w.len() >= 4 && is_content(w) && !is_wrapper_or_scaffold(w))
                    .map(|w| stem(&w))
                    .collect();
                let top3_rare_cov = ctx.final_turn_indices.iter().take(3).any(|&ti| {
                    let tr = &ctx.ix.turns[ti];
                    tr.field == 0
                        && !tr.is_question
                        && q_rare_stems.iter().any(|qs| {
                            raw_tokens(&tr.body_for_headers).iter().any(|tw| {
                                let tl = tw.to_ascii_lowercase();
                                tl.len() >= 4 && stem(&tl) == *qs
                            })
                        })
                });
                if (!is_sparse_haystack || i_sparse_q16 < 294_912 || top3_rare_cov)
                    && s0_has_exact
                    && sw_sc < 0.60 * s0_sc
                {
                    return false;
                }
            }
        }
        let t0_user_multi_exact = !t0_is_winner
            && ctx.final_turn_indices.first().is_some_and(|&t0| {
                let tr0 = &ctx.ix.turns[t0];
                tr0.field == 0
                    && !tr0.is_pure_info_question
                    && !tr0.is_backchannel
                    && (ctx.t_exact_mask.get(t0).copied().unwrap_or(0) & ctx.q_group_mask)
                        .count_ones()
                        >= 2
            });
        let t0_has_user_exact = !t0_is_winner
            && ctx.final_turn_indices.first().is_some_and(|&t0| {
                let tr0 = &ctx.ix.turns[t0];
                tr0.field == 0
                    && !tr0.is_question
                    && !tr0.is_backchannel
                    && !tr0.body_for_headers.contains('?')
                    && !is_request_or_gratitude_wrapper(&tr0.body_for_headers)
                    && (ctx.t_exact_mask.get(t0).copied().unwrap_or(0) & ctx.q_group_mask) != 0
            });
        // On extreme-sparsity haystacks (`I_sparse >= 294_912`, `pairs.len() == 1`), allow
        // non-ack single disclosure pair when it carries either 6-char prefix rare-stem evidence
        // or Top-3 exhibits an epistemic deficit (`top3_rare_cov == 0`).
        let sparse_surprisal_pass = if is_sparse_haystack && !best_ack && pairs.len() == 1 {
            let nt_f = (ctx.nt.max(1) as f32).log2();
            let p_f = ((2 * pairs.len()).max(1) as f32).log2();
            let i_sparse_q16 = (((nt_f - p_f).max(0.0)) * 65_536.0) as u64;
            if i_sparse_q16 >= 294_912 {
                let q_rare: Vec<String> = raw_tokens(&ctx.q.text)
                    .into_iter()
                    .map(|w| w.to_ascii_lowercase())
                    .filter(|w| w.len() >= 4 && is_content(w) && !is_wrapper_or_scaffold(w))
                    .collect();
                let u_toks: Vec<String> = raw_tokens(&ctx.ix.turns[u_star].body_for_headers)
                    .into_iter()
                    .map(|w| w.to_ascii_lowercase())
                    .filter(|w| w.len() >= 4 && is_content(w))
                    .collect();
                let pair_prefix_hit = q_rare.iter().any(|qw| {
                    let q6 = &qw[..qw.len().min(6)];
                    u_toks.iter().any(|uw| {
                        let u6 = &uw[..uw.len().min(6)];
                        q6.len() >= 5 && (u6 == q6 || stem(uw) == stem(qw))
                    })
                });
                let top3_rare_cov = ctx.final_turn_indices.iter().take(3).any(|&ti| {
                    let tr = &ctx.ix.turns[ti];
                    tr.field == 0
                        && !tr.is_question
                        && q_rare.iter().any(|qw| {
                            raw_tokens(&tr.body_for_headers).iter().any(|tw| {
                                let tl = tw.to_ascii_lowercase();
                                tl.len() >= 4 && stem(&tl) == stem(qw)
                            })
                        })
                });
                !ctx.plan.intent.current_state
                    && (t0_is_winner || pair_prefix_hit || !top3_rare_cov)
            } else {
                false
            }
        } else {
            false
        };
        if !best_ack
            && !t0_is_winner
            && t0_user_multi_exact
            && best_direct == 0.0
            && !sparse_surprisal_pass
        {
            return false;
        }
        if !best_ack
            && !t0_is_winner
            && !(is_sparse_haystack && ((best_link && !t0_has_user_exact) || sparse_surprisal_pass))
        {
            return false;
        }
    }

    if is_sparse_haystack
        && (pairs.iter().any(|&(_, _, ack)| ack)
            || (!ctx.final_turn_indices.is_empty()
                && pairs.iter().any(|&(u, a, _)| {
                    u == ctx.final_turn_indices[0] || a == ctx.final_turn_indices[0]
                })))
    {
        ctx.implicit_disclosure_locked = true;
    }

    // Seat winning disclosure pair(s) cleanly at the front of `final_turn_indices` while demoting questions/wrappers within Top-10 and syncing `final_session_indices[0]`.
    let mut front: Vec<usize> = Vec::with_capacity(pairs.len() * 2);
    for &(u_idx, a_idx, _, _, _, _, _) in &scored_pairs {
        front.push(u_idx);
        front.push(a_idx);
    }

    let mut reordered: Vec<usize> = Vec::with_capacity(ctx.final_turn_indices.len() + front.len());
    let mut seen: DetHashSet<usize> = DetHashSet::default();
    for &ti in &front {
        if seen.insert(ti) {
            reordered.push(ti);
        }
    }
    // Keep non-question declarative turns next, then remaining turns.
    for &ti in &ctx.final_turn_indices {
        let tr = &ctx.ix.turns[ti];
        let noisy = tr.is_question
            || tr.is_backchannel
            || tr.body_for_headers.contains('?')
            || is_request_or_gratitude_wrapper(&tr.body_for_headers);
        if !noisy && seen.insert(ti) {
            reordered.push(ti);
        }
    }
    for &ti in &ctx.final_turn_indices {
        if seen.insert(ti) {
            reordered.push(ti);
        }
    }
    ctx.final_turn_indices = reordered;

    // Sync winning disclosure session to `final_session_indices[0]`.
    let win_sess = ctx.ix.turns[scored_pairs[0].0].session;
    if let Some(pos) = ctx
        .final_session_indices
        .iter()
        .position(|&s| s == win_sess)
    {
        ctx.final_session_indices.remove(pos);
    }
    ctx.final_session_indices.insert(0, win_sess);
    if is_sparse_haystack || profile_q {
        ctx.implicit_disclosure_locked = true;
    }
    is_sparse_haystack || profile_q
}
