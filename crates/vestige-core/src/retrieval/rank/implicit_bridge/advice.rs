use super::*;

/// Regime C: Non-sparse advice-frame user assertion rescue (demotes assistant essays and pure user questions below declarative `field == 0` user turns carrying stronger wrapper-stripped exact + FST concept + personal constraint/habit evidence).
pub(super) fn apply_dense_advice_user_rescue(ctx: &mut RankCtx<'_>) {
    if ctx.has_named_speakers_eff
        || ctx.ix.has_tool_calls
        || ctx.implicit_disclosure_locked
        || ctx.eff_it.is_event_sequence
        || ctx.eff_it.assistant_attribution
        || ctx.eff_it.multi_hop
        || ctx.eff_it.sniper_when
        || ctx.eff_it.temporal
        || eff_summary_request(&ctx.q.text)
        || ctx.torrens_locked_head
    {
        return;
    }
    if !is_implicit_advice_frame(&ctx.q.text) {
        return;
    }
    if ctx.final_turn_indices.len() < 2 {
        return;
    }

    let t0 = ctx.final_turn_indices[0];
    let tr0 = &ctx.ix.turns[t0];
    let slot0_locked = tr0.is_standing_policy
        || (tr0.field == 0 && tr0.is_personal_constraint && !tr0.is_pure_info_question);

    let empty_sp = DetHashSet::default();
    let maps = build_fst_concept_map(ctx, &empty_sp);
    if maps.direct_weights.is_empty() && maps.fst_weights.is_empty() {
        return;
    }

    let (d0, f0, dh0_c, fh0_c) = score_turn_concepts(tr0, &maps);
    let t0_exact_bits =
        (ctx.t_exact_mask.get(t0).copied().unwrap_or(0) & ctx.q_group_mask).count_ones();
    let t0_weak = !slot0_locked
        && (tr0.field == 1
            || tr0.is_question
            || tr0.body_for_headers.contains('?')
            || is_request_or_gratitude_wrapper(&tr0.body_for_headers)
            || (dh0_c == 0 && fh0_c <= 1 && t0_exact_bits <= 1));

    let window = ctx.final_turn_indices.len().min(20);
    let mut pool: Vec<usize> = ctx.final_turn_indices[1..window].to_vec();
    let mut seen_pool: DetHashSet<usize> = pool.iter().copied().collect();
    seen_pool.insert(t0);
    for &si in ctx.final_session_indices.iter().take(5) {
        for &ti in &ctx.ix.session_turns[si] {
            if ctx.ix.turns[ti].field == 0 && seen_pool.insert(ti) {
                pool.push(ti);
            }
        }
    }
    // O(q_terms) KITE upward-cone + WordNet bridge posting lookup for zero-literal-overlap disclosures:
    let kite = ctx.ix.kite_index();
    for qw in raw_tokens(&ctx.q.text) {
        if qw.len() < 3 || !is_content(&qw) {
            continue;
        }
        if let Some(post) = kite.concept_postings.get(qw.as_str()) {
            for &(ti, _) in post.iter().take(48) {
                if ti < ctx.nt && ctx.ix.turns[ti].field == 0 && seen_pool.insert(ti) {
                    pool.push(ti);
                }
            }
        }
        for &syn in crate::wordnet::senses(&qw).iter().take(3) {
            if let Some(post) = kite.synset_postings.get(&syn) {
                for &(ti, _) in post.iter().take(48) {
                    if ti < ctx.nt && ctx.ix.turns[ti].field == 0 && seen_pool.insert(ti) {
                        pool.push(ti);
                    }
                }
            }
        }
    }
    for (ti, tr) in ctx.ix.turns.iter().enumerate() {
        if tr.field == 0
            && !tr.is_backchannel
            && !tr.is_standing_policy
            && !tr.is_meta_format_rule
            && (tr.has_pref_clause
                || (!tr.is_question
                    && (tr.is_personal_constraint || (tr.has_prose_disclosure && ctx.nt <= 2_500))))
            && seen_pool.insert(ti)
        {
            pool.push(ti);
        }
    }

    let mut galois_pool = pool.clone();
    galois_pool.push(t0);
    // Include adjacent same-session assistant replies (`ti + 1`) for Top-5 session user turns so anaphoric validation & mirrored-concept signals back-project cleanly onto `ti`.
    let mut galois_seen: DetHashSet<usize> = galois_pool.iter().copied().collect();
    for &ti in &pool {
        if ti + 1 < ctx.nt
            && ctx.ix.turns[ti + 1].session == ctx.ix.turns[ti].session
            && ctx.ix.turns[ti + 1].field == 1
            && ctx
                .final_session_indices
                .iter()
                .take(5)
                .any(|&s| s == ctx.ix.turns[ti].session)
            && galois_seen.insert(ti + 1)
        {
            galois_pool.push(ti + 1);
        }
    }
    let galois_scores =
        score_signed_galois_candidates_q16(ctx.ix, &ctx.q.text, &galois_pool, &BTreeSet::new());
    let sheaf_scores = crate::retrieval::graph::sheaf_mobius_q16::evaluate_sheaf_mobius_pool_q16(
        ctx.ix,
        &ctx.q.text,
        &galois_pool,
        &BTreeSet::new(),
    );

    // Closed-class helper: detects anaphoric assistant epistemic validation openings pointing directly back to the immediately preceding user turn (`ti`) as a core disclosure/constraint.
    let is_anaphoric_asst_validation = |text: &str| -> bool {
        let head_len = text
            .char_indices()
            .nth(96)
            .map(|(i, _)| i)
            .unwrap_or(text.len());
        let h = text[..head_len].trim_start().to_ascii_lowercase();
        has_anaphoric_validation_cue(&h)
    };

    // LCSeg-style local aside-surprisal (Galley et al. ACL 2003 / Barzilay & Lapata CL 2008): measures how orthogonal user turn `ti` is to the preceding 4 same-session user turns.
    let compute_aside_surprisal = |ti: usize| -> f32 {
        let tr = &ctx.ix.turns[ti];
        if tr.content.len() < 4 {
            return 0.0;
        }
        let s_turns = &ctx.ix.session_turns[tr.session];
        let Some(pos) = s_turns.iter().position(|&x| x == ti) else {
            return 0.0;
        };
        if pos < 2 {
            return 0.0;
        }
        let mut max_ov = 0.0f32;
        let mut checked = 0usize;
        for &prev_ti in s_turns[..pos].iter().rev() {
            if ctx.ix.turns[prev_ti].field != 0 {
                continue;
            }
            let prev_c = &ctx.ix.turns[prev_ti].content;
            if prev_c.len() >= 3 {
                let mut inter = 0usize;
                for &cid in &tr.content {
                    if prev_c.contains(&cid) {
                        inter += 1;
                    }
                }
                let denom = tr.content.len().min(prev_c.len()).max(1) as f32;
                let ov = (inter as f32) / denom;
                if ov > max_ov {
                    max_ov = ov;
                }
            }
            checked += 1;
            if checked >= 4 {
                break;
            }
        }
        if checked == 0 {
            0.0
        } else {
            (1.0 - max_ov).clamp(0.0, 1.0)
        }
    };

    let base_t0_sc = if tr0.field == 1 {
        0.45 * d0 + 0.50 * f0
    } else {
        (d0 * 1.45 + f0 * 1.15 + 0.10 * ctx.t_scene[t0].max(0.0)).max(2.2)
    };
    let trop_q_toks = raw_tokens(&ctx.q.text);
    let q_concepts_dih =
        crate::retrieval::lexical::directional_entailment_q16::ConceptListQ16::from_words(
            &trop_q_toks,
        );
    let tropical_field =
        crate::retrieval::graph::tropical_concept_router_q16::build_tropical_query_field(
            ctx.ix,
            &trop_q_toks,
            &empty_sp,
        );
    let mut ranked_cands: Vec<(f32, usize, usize)> = Vec::new();

    for ti in pool {
        let tr = &ctx.ix.turns[ti];
        let blocked_q =
            !tr.has_pref_clause && (tr.is_question || tr.body_for_headers.contains('?'));
        if tr.field != 0
            || blocked_q
            || tr.is_backchannel
            || tr.is_standing_policy
            || tr.is_meta_format_rule
            || (!tr.has_pref_clause && is_request_or_gratitude_wrapper(&tr.body_for_headers))
        {
            continue;
        }
        let low = tr.body_for_headers.to_ascii_lowercase();
        let toks = raw_tokens(&low);
        if !(3..=110).contains(&toks.len()) {
            continue;
        }
        let s_rank = ctx
            .final_session_indices
            .iter()
            .take(5)
            .position(|&s| s == tr.session);
        let (d, f, dh, fh) = score_turn_concepts(tr, &maps);
        let g_sc = galois_scores.get(&ti).copied().unwrap_or_default();
        let sh_sc = sheaf_scores.get(&ti).copied().unwrap_or_default();
        // NOTE: Never discard a negated user constraint ("4th bedroom won't work", "didn't enjoy", "non-transparent leadership") — negative user preferences/constraints are primary advice evidence in conversational memory! Only apply a mild penalty if zero direct/tropical link.
        let sheaf_pos = if sh_sc.sheaf_harmony_q16 > 0 {
            ((sh_sc.sheaf_harmony_q16 as f32) / 65_536.0).min(3.5) * 1.05
        } else {
            0.0
        };
        let heyting_pos = if sh_sc.heyting_entail_q16 > 0 {
            ((sh_sc.heyting_entail_q16 as f32) / 65_536.0).min(3.0) * 1.15
        } else {
            0.0
        };
        let neg_pos = if sh_sc.heyting_neg_compat_q16 > 0 {
            ((sh_sc.heyting_neg_compat_q16 as f32) / 65_536.0).min(2.5) * 1.10
        } else {
            0.0
        };
        let has_sheaf_proof = sh_sc.heyting_entail_q16 >= 16_384
            || sh_sc.sheaf_harmony_q16 >= 16_384
            || sh_sc.heyting_neg_compat_q16 >= 16_384;
        let g_meet =
            ((g_sc.galois_meet_q16 as f32) / 65_536.0).min(4.0) * 0.85 + heyting_pos + sheaf_pos;
        let haz_res = ((g_sc.hazard_resonance_q16 as f32) / 65_536.0).min(3.5) * 1.15 + neg_pos;

        // Anaphoric assistant-validation back-projection (`ti + 1` -> `ti`):
        let (next_d, next_f, next_dh, next_fh, next_g, next_haz, anaphoric_val) = if ti + 1 < ctx.nt
            && ctx.ix.turns[ti + 1].session == tr.session
            && ctx.ix.turns[ti + 1].field == 1
        {
            let next_tr = &ctx.ix.turns[ti + 1];
            let (nd, nf, ndh, nfh) = score_turn_concepts(next_tr, &maps);
            let ng_sc = galois_scores.get(&(ti + 1)).copied().unwrap_or_default();
            let ng = ((ng_sc.galois_meet_q16 as f32) / 65_536.0).min(3.5) * 0.65;
            let nhaz = ((ng_sc.hazard_resonance_q16 as f32) / 65_536.0).min(3.5) * 0.85;
            let aval = is_anaphoric_asst_validation(&next_tr.body_for_headers);
            (nd, nf, ndh, nfh, ng, nhaz, aval)
        } else {
            (0.0, 0.0, 0, 0, 0.0, 0.0, false)
        };

        let has_leading_1sg = toks.iter().take(8).any(|w| {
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
        let has_any_1sg = has_leading_1sg
            || toks.iter().any(|w| {
                matches!(
                    w.as_str(),
                    "i" | "i'm" | "i've" | "i'd" | "my" | "me" | "we" | "we're" | "we've" | "our"
                )
            });
        // RST Nucleus-Satellite Salience (Louis et al. SIGDIAL 2010): closed-class prioritization, main-point, and lesson emphasis frames mark the rhetorical nucleus of a user assertion.
        let has_rst_nucleus = has_closed_phrase_9(&low);
        if !tr.is_personal_constraint
            && !tr.has_prose_disclosure
            && !has_leading_1sg
            && !(s_rank.is_some()
                && (has_any_1sg
                    || has_rst_nucleus
                    || (dh > 0 && toks.len() >= 10)
                    || (anaphoric_val && (dh > 0 || next_dh > 0))))
        {
            continue;
        }
        let (trop_q16, trop_hits, gloss_q16) =
            crate::retrieval::graph::tropical_concept_router_q16::score_turn_tropical_q16(
                ctx.ix,
                tr,
                &tropical_field,
            );
        let trop_bonus = ((trop_q16 as f32) / 65_536.0).min(4.0) * 1.05
            + ((gloss_q16 as f32) / 65_536.0).min(3.0) * 0.85;
        let has_stance =
            tr.is_personal_constraint || tr.has_prose_disclosure || has_closed_phrase_10(&low);
        let in_top3_sess = s_rank.is_some_and(|r| r < 3);
        let aside_surprisal = if s_rank.is_some() && toks.len() >= 12 {
            compute_aside_surprisal(ti)
        } else {
            0.0
        };
        let (dih_q16, dih_cnt) = if tr.has_pref_clause || tr.is_personal_constraint {
            let t_concepts =
                crate::retrieval::lexical::directional_entailment_q16::ConceptListQ16::from_words(
                    &toks,
                );
            crate::retrieval::lexical::directional_entailment_q16::bidirectional_bal_apinc_q16(
                &q_concepts_dih,
                &t_concepts,
            )
        } else {
            (0, 0)
        };
        let dih_bonus = ((dih_q16 as f32) / 65_536.0) * 2.4;
        let has_real_concept = dh > 0
            || next_dh > 0
            || fh >= 1
            || next_fh >= 1
            || trop_q16 >= 16_384
            || gloss_q16 >= 16_384
            || g_sc.galois_meet_q16 > 0
            || g_sc.hazard_resonance_q16 > 0
            || next_g > 0.0
            || next_haz > 0.0
            || has_sheaf_proof
            || dih_cnt >= 2;
        let has_concept_link = dh > 0
            || next_dh > 0
            || fh >= 2
            || (fh + next_fh) >= 2
            || g_sc.galois_meet_q16 > 0
            || g_sc.hazard_resonance_q16 > 0
            || next_g > 0.0
            || next_haz > 0.0
            || has_sheaf_proof
            || dih_cnt >= 2
            || (s_rank.is_some() && (trop_q16 >= 20_480 || gloss_q16 >= 20_480 || trop_hits >= 2))
            || (s_rank == Some(0) && has_rst_nucleus)
            || (in_top3_sess
                && (fh >= 1 || next_fh >= 1 || (anaphoric_val && aside_surprisal >= 0.72))
                && (has_stance || tr.has_prose_disclosure));
        if !has_concept_link {
            continue;
        }
        let sess_prior = match s_rank {
            Some(0) => 1.85,
            Some(1) | Some(2) => 0.75,
            Some(3) | Some(4) => 0.45,
            _ => 0.0,
        };
        // Gate discourse/stance/RST bonuses on real concept alignment (or Rank-1 session nucleus) so unrelated high-stance distractor turns never outrank genuine topical/tropical matches.
        let bonus_gate = has_real_concept || s_rank == Some(0);
        let rst_bonus = if has_rst_nucleus && bonus_gate {
            1.55
        } else {
            0.0
        };
        let deontic_bonus = if tr.has_pref_clause && bonus_gate {
            1.65
        } else if has_stance && bonus_gate {
            0.95
        } else {
            0.0
        };
        let anaphoric_bonus = if anaphoric_val && toks.len() >= 7 && has_real_concept {
            1.15
        } else {
            0.0
        };
        let aside_bonus =
            if aside_surprisal >= 0.72 && (has_stance || anaphoric_val) && has_real_concept {
                0.85 * aside_surprisal
            } else {
                0.0
            };
        let sc = d * 2.15
            + f * 1.15
            + next_d * 0.90
            + next_f * 0.60
            + trop_bonus * 1.40
            + dih_bonus
            + g_meet
            + haz_res
            + next_g
            + next_haz
            + rst_bonus
            + deontic_bonus
            + anaphoric_bonus
            + aside_bonus
            + sess_prior
            + 0.10 * ctx.t_scene[ti].max(0.0);
        ranked_cands.push((sc, ti, tr.session));
    }

    if ranked_cands.is_empty() {
        return;
    }
    ranked_cands.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });

    // 1. Slot-0 promotion ONLY when `t0_weak` and top disclosure decisively beats `base_t0_sc`.
    let mut seated_slot0 = false;
    let slot0_cand = if ctx.final_session_indices.len() >= 5 {
        ranked_cands
            .iter()
            .copied()
            .find(|&(_, _, cs)| ctx.final_session_indices.iter().take(5).any(|&s| s == cs))
    } else {
        ranked_cands.first().copied()
    };
    if t0_weak
        && let Some((win_sc, win_ti, win_s)) = slot0_cand
        && win_sc > base_t0_sc + 0.25
    {
        if let Some(pos) = ctx.final_turn_indices.iter().position(|&x| x == win_ti) {
            ctx.final_turn_indices.remove(pos);
        }
        ctx.final_turn_indices.insert(0, win_ti);
        if !ctx.final_session_indices.is_empty() && ctx.final_session_indices[0] != win_s {
            if let Some(sp) = ctx.final_session_indices.iter().position(|&s| s == win_s) {
                ctx.final_session_indices.remove(sp);
            }
            ctx.final_session_indices.insert(0, win_s);
        }
        seated_slot0 = true;
    }

    // 2. Non-destructive Top-5 disclosure packing: protect Slots 0..2 on preference/temporal/ current-state queries (Slots 3..4 only); on advice queries pack up to 3 distinct-session personal disclosures from `final_session_indices[0..5]` into Slots 2..4.
    let protect_slot2 = ctx.eff_it.preference || ctx.eff_it.temporal || ctx.eff_it.current_state;
    let base_slot = if protect_slot2 { 3usize } else { 2usize };
    let max_pack = if protect_slot2 { 2usize } else { 3usize };
    let start_idx = usize::from(seated_slot0);
    let mut packed = 0usize;
    let mut sess_counts: DetHashMap<usize, usize> = DetHashMap::default();
    let s0_win = ctx.final_session_indices.first().copied();
    if let Some(&h0) = ctx.final_turn_indices.first() {
        *sess_counts.entry(ctx.ix.turns[h0].session).or_insert(0) += 1;
    }
    let orig_len = ctx.final_turn_indices.len();
    for &(sc, cti, csess) in ranked_cands.iter().skip(start_idx) {
        if packed >= max_pack || sc < 2.1 {
            break;
        }
        if ctx.final_turn_indices.iter().take(5).any(|&x| x == cti) {
            *sess_counts.entry(csess).or_insert(0) += 1;
            continue;
        }
        let in_top5_sess = ctx
            .final_session_indices
            .iter()
            .take(5)
            .any(|&s| s == csess);
        if !in_top5_sess {
            continue;
        }
        let cur_cnt = sess_counts.get(&csess).copied().unwrap_or(0);
        let cap = if Some(csess) == s0_win { 2 } else { 1 };
        if cur_cnt >= cap {
            continue;
        }
        if let Some(pos) = ctx.final_turn_indices.iter().position(|&x| x == cti) {
            ctx.final_turn_indices.remove(pos);
        }
        let ins_slot = (base_slot + packed)
            .min(4)
            .min(ctx.final_turn_indices.len());
        ctx.final_turn_indices.insert(ins_slot, cti);
        ctx.final_turn_indices.truncate(orig_len);
        *sess_counts.entry(csess).or_insert(0) += 1;
        packed += 1;
    }
}
