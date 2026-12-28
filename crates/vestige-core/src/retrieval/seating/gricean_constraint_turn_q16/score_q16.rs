use super::*;

/// QASA (`arXiv:2606.30133v1`, 2026) — deterministic Query-Aware Spreading Activation over pinned Princeton WordNet 3.1, ConceptNet 5.7, and Roget 1911 conceptual neighbors.
pub(super) fn build_qasa_concept_ids(ix: &Index, query: &str) -> DetHashSet<u32> {
    let mut out: DetHashSet<u32> = DetHashSet::default();
    let sw = stopwords();
    let nt = ix.turns.len().max(1) as u32;
    let max_qasa_df = ((nt as usize * 20) / 100).max(6) as u32;
    // Closed-class advice/request wrapper tokens excluded from QASA expansion to prevent hub noise.
    let is_qasa_wrapper = |w: &str| -> bool { in_closed_set_1(w) };
    let mut seeds: Vec<String> = Vec::new();
    for tok in raw_tokens(query) {
        if tok.len() < 4 || sw.contains(tok.as_str()) || is_qasa_wrapper(&tok) {
            continue;
        }
        if !seeds.contains(&tok) {
            seeds.push(tok);
        }
        if seeds.len() >= 14 {
            break;
        }
    }
    let mut insert_word = |w: &str| {
        if w.len() < 3 || sw.contains(w) || is_qasa_wrapper(w) {
            return;
        }
        if let Some(id) = ix.vocab.get(w) {
            let df = ix.t_own_stats.df.get(&id).copied().unwrap_or(0);
            if (1..=max_qasa_df).contains(&df) {
                out.insert(id);
            }
        }
        let st = stem(w);
        if st.len() >= 4
            && let Some(id) = ix.vocab.get(&crate::retrieval::stem_term(&st))
        {
            let df = ix.t_own_stats.df.get(&id).copied().unwrap_or(0);
            if (1..=max_qasa_df).contains(&df) {
                out.insert(id);
            }
        }
    };
    for s in &seeds {
        for deriv in crate::retrieval::index::normalize::derivational_base_stems(s) {
            insert_word(&deriv);
        }
        let base = stem(s);
        for probe in [s.as_str(), base.as_str()] {
            if probe.len() < 3 {
                continue;
            }
            for &(nbr, w) in crate::conceptnet::two_hop_neighbors(probe, 16).iter() {
                if w >= 80 {
                    insert_word(nbr);
                }
            }
            for &(nbr, w) in crate::roget::conceptual_neighbors(probe, 24).iter() {
                if w >= 58 {
                    insert_word(nbr);
                }
            }
            for &lem in crate::wordnet::expansion_lemmas(probe).iter().take(16) {
                insert_word(lem);
            }
            for &lem in crate::wordnet::gloss_and_compound_concepts(probe)
                .iter()
                .take(16)
            {
                insert_word(lem);
            }
            for &(lem, w) in crate::wordnet::dual_gloss_hypernym_bridge(probe, 16).iter() {
                if w >= 55 {
                    insert_word(lem);
                }
            }
            for &lem in crate::wordnet::upward_hypernyms(probe, 2).iter().take(12) {
                insert_word(lem);
            }
            for &lem in crate::wordnet::strict_co_hyponym_siblings(probe)
                .iter()
                .take(12)
            {
                insert_word(lem);
            }
        }
    }
    out
}

/// Score every eligible user turn inside `target_sessions` using Gricean Maxim-of-Quantity Conditional Information Gain (`EntityBind * NovelPredicateIC * ConstraintFrame`), boosted by Anaphoric Assistant-Validation Back-Projection (`ti + 1 -> ti`), QASA Conceptual Spreading Activation (`Algo 1`), and LCSeg Aside-Surprisal (`Algo 3`).
pub(in crate::retrieval) fn score_gricean_constraint_turns_q16(
    ix: &Index,
    plan: &QueryPlan,
    eff_it: &QueryIntent,
    query: &str,
    pref_on: bool,
    target_sessions: &[usize],
) -> Vec<GriceanTurnScore> {
    if target_sessions.is_empty() || !is_implicit_constraint_planning_query(query, eff_it, pref_on)
    {
        return Vec::new();
    }

    let (q_ids, focal_ids) = extract_query_sets(ix, plan, query);
    let qasa_ids = build_qasa_concept_ids(ix, query);
    let trop_q_toks = raw_tokens(query);
    let trop_skip: DetHashSet<String> = [
        "some",
        "any",
        "more",
        "most",
        "many",
        "much",
        "very",
        "just",
        "really",
        "actually",
        "finally",
        "lately",
        "recently",
        "currently",
        "soon",
        "good",
        "great",
        "best",
        "better",
        "nice",
        "little",
        "short",
        "long",
        "first",
        "last",
        "next",
        "other",
        "another",
        "sure",
        "want",
        "need",
        "like",
        "love",
        "feel",
        "feeling",
        "think",
        "thinking",
        "looking",
        "going",
        "coming",
        "getting",
        "make",
        "take",
        "give",
        "help",
        "know",
        "tell",
        "asked",
        "suggest",
        "suggestions",
        "recommend",
        "recommendations",
        "ideas",
        "advice",
        "tips",
        "options",
        "thing",
        "things",
        "ways",
        "time",
        "start",
        "mood",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let tropical_field =
        crate::retrieval::graph::tropical_concept_router_q16::build_tropical_query_field(
            ix,
            &trop_q_toks,
            &trop_skip,
        );
    let nt_total = ix.turns.len().max(1);
    let mut scores: Vec<GriceanTurnScore> = Vec::new();

    for (rank_pos, &si) in target_sessions.iter().take(5).enumerate() {
        let Some(turn_list) = ix.session_turns.get(si) else {
            continue;
        };
        // Smooth decay across Top-5 retrieved sessions (keeps Sessions 2..5 competitive).
        let sess_prior_q16: u64 = match rank_pos {
            0 => Q16_ONE,
            1 => (Q16_ONE * 7) >> 3,
            2 => (Q16_ONE * 3) >> 2,
            3 => (Q16_ONE * 11) >> 4,
            _ => (Q16_ONE * 5) >> 3,
        };
        let mut sess_scores: Vec<GriceanTurnScore> = Vec::new();

        for &ti in turn_list {
            let tr = &ix.turns[ti];
            if tr.field != 0 || tr.is_backchannel || tr.is_pure_info_question {
                continue;
            }
            let low_body = tr.body_for_headers.to_ascii_lowercase();
            // On planning/advice/filtering queries (non-knowledge-update), never drop an explicit standing requirement or priority constraint turn ("top priority", "won't work", "non-negotiable") due to an ambient same-entity follow-up note.
            let is_hard_req_note = low_body.contains("top priority")
                || low_body.contains("non-negotiable")
                || low_body.contains("dealbreaker")
                || low_body.contains("won't work")
                || low_body.contains("will not work");
            if turn_is_superseded(ix, ti) && !is_hard_req_note {
                continue;
            }
            let constraint_frame_q16 = constraint_frame_strength_q16(ix, ti);

            // Anaphoric Assistant-Validation Back-Projection (`ti + 1 -> ti`) + QASA + Tropical Min-Plus hits:
            let (trop_u_q16, trop_u_hits, gloss_u_q16) =
                crate::retrieval::graph::tropical_concept_router_q16::score_turn_tropical_q16(
                    ix,
                    tr,
                    &tropical_field,
                );
            let (anaphoric_val, next_focal_hits, next_qasa_hits, next_trop_q16, next_gloss_q16) =
                if ti + 1 < ix.turns.len()
                    && ix.turns[ti + 1].session == si
                    && ix.turns[ti + 1].field == 1
                {
                    let next_tr = &ix.turns[ti + 1];
                    let aval = next_tr.body_for_headers.len() <= 700
                        && is_anaphoric_asst_validation_grice(&next_tr.body_for_headers);
                    let nfh = focal_ids
                        .iter()
                        .filter(|id| next_tr.content.contains(id) || next_tr.entities.contains(id))
                        .count();
                    let nqh = next_tr
                        .content
                        .iter()
                        .filter(|id| qasa_ids.contains(id) && !q_ids.contains(id))
                        .count()
                        + next_tr
                            .feats
                            .iter()
                            .filter(|f| qasa_ids.contains(&f.id) && !q_ids.contains(&f.id))
                            .count();
                    let (nt_q16, _, ng_q16) =
                        crate::retrieval::graph::tropical_concept_router_q16::score_turn_tropical_q16(
                            ix,
                            next_tr,
                            &tropical_field,
                        );
                    (aval, nfh, nqh, nt_q16, ng_q16)
                } else {
                    (false, 0, 0, 0, 0)
                };

            let eff_cf_q16 = if anaphoric_val && tr.content.len() >= 5 {
                constraint_frame_q16.saturating_add(Q16_ONE)
            } else {
                constraint_frame_q16
            };
            if eff_cf_q16 < (Q16_ONE >> 1) {
                continue;
            }

            // 1. Entity Binding: direct focal hit (on `ti` or `ti + 1`), Tropical Min-Plus concept bridge (`ti` + `0.5 * ti+1`), QASA conceptual hit, coref hit, or validated aside.
            let direct_focal_hits = focal_ids
                .iter()
                .filter(|id| tr.content.contains(id) || tr.entities.contains(id))
                .count()
                + next_focal_hits;
            let qasa_hits = tr
                .content
                .iter()
                .filter(|id| qasa_ids.contains(id) && !q_ids.contains(id))
                .count()
                + tr.feats
                    .iter()
                    .filter(|f| qasa_ids.contains(&f.id) && !q_ids.contains(&f.id))
                    .count()
                + next_qasa_hits;
            let trop_total_q16: u64 = (trop_u_q16 as u64)
                .saturating_add((next_trop_q16 as u64) >> 1)
                .saturating_add(gloss_u_q16 as u64)
                .saturating_add((next_gloss_q16 as u64) >> 1);
            let coref_focal_hits = focal_ids
                .iter()
                .filter(|id| tr.coref_entities.contains(id))
                .count();

            let has_first_person = low_body.contains(" i ")
                || low_body.starts_with("i ")
                || low_body.contains("i'm ")
                || low_body.contains("i\u{2019}m ")
                || low_body.contains("i've ")
                || low_body.contains("i\u{2019}ve ")
                || low_body.contains("since i ")
                || low_body.contains(" my ")
                || low_body.starts_with("my ")
                || low_body.contains(" we ")
                || low_body.starts_with("we ");

            let entity_bind_q16 = if direct_focal_hits > 0 {
                (Q16_ONE << 1)
                    .saturating_add(((direct_focal_hits - 1).min(2) as u64) * (Q16_ONE >> 1))
                    .saturating_add((trop_total_q16.min(Q16_ONE * 2)) >> 2)
                    .saturating_add((qasa_hits.min(2) as u64) * (Q16_ONE >> 2))
            } else if (trop_total_q16 >= 20_480 || trop_u_hits >= 2)
                && (anaphoric_val || has_first_person || tr.is_personal_constraint)
            {
                // Degree-penalized Maslov Tropical Min-Plus bridge (`baking -> bakery`, `autumn -> seasons`, `medical/vendor -> health-tech/sales`, `courses -> skills`).
                ((Q16_ONE * 7) >> 2)
                    .saturating_add((trop_total_q16.min(Q16_ONE * 3)) >> 1)
                    .saturating_add((qasa_hits.min(2) as u64) * (Q16_ONE >> 3))
            } else if qasa_hits > 0
                && (anaphoric_val || has_first_person || tr.is_personal_constraint)
            {
                let base_qasa = if qasa_hits >= 2 {
                    (Q16_ONE * 7) >> 2 // 1.75x
                } else {
                    (Q16_ONE * 5) >> 2 // 1.25x
                };
                base_qasa.saturating_add(((qasa_hits - 1).min(2) as u64) * (Q16_ONE >> 3))
            } else if coref_focal_hits > 0 {
                Q16_ONE
            } else if (rank_pos <= 4
                && anaphoric_val
                && (has_first_person || tr.is_personal_constraint || tr.has_prose_disclosure)
                && tr.content.len() >= 5)
                || (rank_pos == 0
                    && (tr.is_personal_constraint || tr.is_habitual)
                    && eff_cf_q16 >= Q16_ONE)
            {
                // Validated zero-overlap personal aside inside Top-5 sessions: strictly lower prior (`0.35x`) than direct-focal (`2.0x+`) or Tropical (`1.75x–3.25x`) turns.
                (Q16_ONE * 7) / 20
            } else {
                continue;
            };

            // 2. Gricean Novel Predicate Information Content: IC(t \ Q) normalized by sqrt(len).
            let mut raw_novel_ic: u64 = 0;
            let mut novel_count: u64 = 0;
            for &cid in &tr.content {
                if q_ids.contains(&cid) {
                    continue;
                }
                let df = ix.t_stats.df.get(&cid).copied().unwrap_or(1);
                let ic = aspect_ic_q16(df, nt_total as u32);
                raw_novel_ic = raw_novel_ic.saturating_add(ic);
                novel_count += 1;
            }
            if novel_count == 0 {
                continue;
            }
            let len_norm = isqrt_u64((tr.content.len() as u64).max(4));
            let novel_ic_q16 = (raw_novel_ic / len_norm.max(1)).min(Q16_ONE.saturating_mul(4));
            if novel_ic_q16 < (Q16_ONE >> 2) {
                continue;
            }

            // Product in Q16.16: (((entity_bind * novel_ic) >> 16) * eff_cf) >> 16 * sess_prior >> 16.
            let p1 = ((entity_bind_q16 as u128).saturating_mul(novel_ic_q16 as u128) >> 16) as u64;
            let p2 = ((p1 as u128).saturating_mul(eff_cf_q16 as u128) >> 16) as u64;
            let mut total_q16 = ((p2 as u128).saturating_mul(sess_prior_q16 as u128) >> 16) as u64;

            // 3. Anaphoric Assistant-Validation + Grosz-Sidner 3-Turn Discourse Push + LCSeg Aside-Surprisal.
            if anaphoric_val && tr.content.len() >= 5 {
                total_q16 = (total_q16.saturating_mul(7)) >> 2; // 1.75x
            }
            let push_q16 = discourse_push_multiplier_q16(ix, si, ti);
            total_q16 = ((total_q16 as u128).saturating_mul(push_q16 as u128) >> 16) as u64;

            let aside_q16 = aside_surprisal_q16(ix, si, ti);
            if aside_q16 >= 47_186 && (anaphoric_val || eff_cf_q16 >= Q16_ONE) {
                let aside_mult = Q16_ONE.saturating_add(aside_q16 >> 1);
                total_q16 = ((total_q16 as u128).saturating_mul(aside_mult as u128) >> 16) as u64;
            }

            if total_q16 > 0 {
                sess_scores.push(GriceanTurnScore {
                    turn_idx: ti,
                    session_idx: si,
                    entity_bind_q16,
                    novel_ic_q16,
                    constraint_frame_q16: eff_cf_q16,
                    total_q16,
                });
            }
        }
        // Keep Top-3 intra-session winners per session so `s_0` can NEVER truncate away `s_2..s_4`.
        sess_scores.sort_by(GriceanTurnScore::cmp_desc);
        sess_scores.truncate(3);
        scores.extend(sess_scores);
    }

    scores.sort_by(GriceanTurnScore::cmp_desc);
    scores.truncate(15);
    scores
}
