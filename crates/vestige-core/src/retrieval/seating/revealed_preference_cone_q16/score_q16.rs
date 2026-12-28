use super::*;

/// Score all eligible user turns in `ix` for revealed-preference self-disclosure + multi-lexicon hypernym cone alignment in pure `Q16.16`.
pub(in crate::retrieval) fn score_revealed_preference_turns_q16(
    ix: &Index,
    _plan: &QueryPlan,
    eff_it: &QueryIntent,
    query: &str,
    pref_on: bool,
) -> Vec<RevealedPrefCandidate> {
    if !is_recommendation_request_query(query, pref_on)
        || eff_it.assistant_attribution
        || eff_it.sniper_when
        || eff_it.is_event_sequence
        || eff_it.sniper_how_many
        || eff_summary_request(query)
        || ix.session_turns.len() < 2
    {
        return Vec::new();
    }

    let (heads, cone) = build_query_preference_cone_q16(ix, query);
    if heads.is_empty() {
        return Vec::new();
    }

    let ns_total = (ix.session_turns.len() as usize).max(1);
    let sw = stopwords();
    // Pass 1: fast O(N) forward cone overlap over all eligible self-disclosure user turns.
    let mut pre_scored: Vec<(usize, u64, u64, usize)> = Vec::new();
    for (ti, tr) in ix.turns.iter().enumerate() {
        if tr.field != 0 || tr.is_backchannel || turn_is_superseded(ix, ti) {
            continue;
        }
        let disc_q16 = self_disclosure_strength_q16(ix, ti);
        if disc_q16 == 0 {
            continue;
        }
        let mut cone_ic_q16: u64 = 0;
        let mut matched_ids: usize = 0;
        for &cid in &tr.content {
            if let Some(&w) = cone.get(&cid) {
                cone_ic_q16 = cone_ic_q16.saturating_add(w);
                matched_ids += 1;
            }
        }
        pre_scored.push((ti, disc_q16, cone_ic_q16, matched_ids));
    }

    // Select at most 24 highest-disclosure turns needing reverse 4-lexicon upward meet, preventing O(N * 5 * 4) lexicon expansion spikes on 500-turn haystacks.
    let mut rev_indices: Vec<usize> = pre_scored
        .iter()
        .enumerate()
        .filter_map(|(idx, &(_, disc_q16, cone_ic_q16, _))| {
            if cone_ic_q16 < Q16_ONE && disc_q16 >= Q16_ONE && !heads.is_empty() {
                Some(idx)
            } else {
                None
            }
        })
        .collect();
    rev_indices.sort_by(|&a, &b| {
        pre_scored[b]
            .1
            .cmp(&pre_scored[a].1)
            .then_with(|| pre_scored[b].2.cmp(&pre_scored[a].2))
            .then_with(|| pre_scored[a].0.cmp(&pre_scored[b].0))
    });
    rev_indices.truncate(24);
    let rev_set: DetHashSet<usize> = rev_indices.into_iter().collect();

    // Build `q_meet_set` lazily once per query only if at least one high-disclosure turn needs it.
    let mut q_meet_set: DetHashSet<&'static str> = DetHashSet::default();
    if !rev_set.is_empty() {
        for h_word in heads.iter().take(4) {
            for (lem, _) in crate::roget::conceptual_neighbors(h_word, 32) {
                q_meet_set.insert(lem);
            }
            for (lem, _) in crate::conceptnet::two_hop_neighbors(h_word, 20) {
                q_meet_set.insert(lem);
            }
            for lem in crate::wordnet::gloss_and_compound_concepts(h_word)
                .into_iter()
                .take(28)
            {
                q_meet_set.insert(lem);
            }
            for (lem, _) in crate::wordnet::full_lexicon_neighbors(h_word)
                .into_iter()
                .take(28)
            {
                q_meet_set.insert(lem);
            }
        }
    }

    let mut candidates: Vec<RevealedPrefCandidate> = Vec::new();
    for (idx, &(ti, disc_q16, mut cone_ic_q16, mut matched_ids)) in pre_scored.iter().enumerate() {
        let tr = &ix.turns[ti];
        // Reverse upward WordNet Heyting + cross-POS gloss/Roget/ConceptNet meet on the bounded Top-24 high-disclosure turns whose forward cone resonance is below 1.0 Q16.
        if rev_set.contains(&idx) {
            let mut rare_words: Vec<(u32, &str)> = tr
                .content
                .iter()
                .filter_map(|&cid| {
                    let name = ix.vocab.names.get(cid as usize)?.as_str();
                    if name.len() < 4
                        || !name.bytes().all(|b| b.is_ascii_alphabetic())
                        || sw.contains(name)
                        || is_pref_framing_word(name)
                    {
                        return None;
                    }
                    let df = ix.s_stats.df.get(&cid).copied().unwrap_or(1);
                    Some((df, name))
                })
                .collect();
            rare_words.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
            rare_words.truncate(5);

            let mut best_up_q16: u64 = 0;
            let mut total_meet_hits: u64 = 0;
            let mut max_rare_ic_q16: u64 = Q16_ONE >> 1;
            for (df, t_word) in rare_words {
                let ic_q16 = aspect_ic_q16(df, ns_total as u32).max(Q16_ONE >> 1);
                if ic_q16 > max_rare_ic_q16 {
                    max_rare_ic_q16 = ic_q16;
                }
                for h_word in heads.iter().take(4) {
                    let imp = crate::wordnet::heyting_implication_ic_q16(t_word, h_word) as u64;
                    if imp > 0 {
                        let lift = (imp.saturating_mul(ic_q16)) >> 14;
                        if lift > best_up_q16 {
                            best_up_q16 = lift;
                        }
                    }
                }
                // Cross-POS lexical meet: turn word's WordNet gloss / full lexicon / ConceptNet / Roget neighbors hitting either a query head directly or the query head's conceptual neighborhood.
                for lem in crate::wordnet::gloss_and_compound_concepts(t_word)
                    .into_iter()
                    .take(24)
                {
                    if heads.iter().any(|h| h == lem) {
                        total_meet_hits = total_meet_hits.saturating_add(2);
                    } else if q_meet_set.contains(lem) {
                        total_meet_hits = total_meet_hits.saturating_add(1);
                    }
                }
                for (lem, _) in crate::wordnet::full_lexicon_neighbors(t_word)
                    .into_iter()
                    .take(24)
                {
                    if heads.iter().any(|h| h == lem) {
                        total_meet_hits = total_meet_hits.saturating_add(2);
                    } else if q_meet_set.contains(lem) {
                        total_meet_hits = total_meet_hits.saturating_add(1);
                    }
                }
                for (lem, _) in crate::roget::conceptual_neighbors(t_word, 28) {
                    if heads.iter().any(|h| h == lem) {
                        total_meet_hits = total_meet_hits.saturating_add(2);
                    } else if q_meet_set.contains(lem) {
                        total_meet_hits = total_meet_hits.saturating_add(1);
                    }
                }
                for (lem, _) in crate::conceptnet::two_hop_neighbors(t_word, 16) {
                    if heads.iter().any(|h| h == lem) {
                        total_meet_hits = total_meet_hits.saturating_add(2);
                    } else if q_meet_set.contains(lem) {
                        total_meet_hits = total_meet_hits.saturating_add(1);
                    }
                }
            }
            if total_meet_hits >= 2 {
                let meet_lift = (((total_meet_hits.min(8) * Q16_ONE) / 4)
                    .saturating_mul(max_rare_ic_q16))
                    >> 16;
                if meet_lift > best_up_q16 {
                    best_up_q16 = meet_lift;
                }
            }
            if best_up_q16 > 0 {
                cone_ic_q16 =
                    cone_ic_q16.saturating_add(best_up_q16.min(Q16_ONE.saturating_mul(2)));
                matched_ids += 1;
            }
        }

        // Require genuine conceptual or exact resonance with the recommendation head so unrelated hobbies never flood the top-5 slate.
        if matched_ids == 0 || cone_ic_q16 < (Q16_ONE >> 2) {
            continue;
        }

        // Exact/stemmed direct query-head hits weighted by Shannon Information Content (IC) dominate loose 2-hop conceptual neighbors and ambient high-DF query words so concrete revealed preferences ("slow cooker", "meal prep", "cocktail", "kitchen") rank first.
        let mut exact_head_bonus: u64 = 0;
        let max_rare_df = ((ns_total / 4) as u32).max(4);
        for h in heads.iter().take(8) {
            let mut best_h_ic: u64 = 0;
            for cand_id in [ix.vocab.get(h), ix.vocab.get(&stem(h))]
                .into_iter()
                .flatten()
            {
                if tr.content.contains(&cand_id) {
                    let df = ix.s_stats.df.get(&cand_id).copied().unwrap_or(1);
                    if df <= max_rare_df {
                        let ic = aspect_ic_q16(df, ns_total as u32).max(Q16_ONE >> 1);
                        best_h_ic = best_h_ic.max(ic);
                    }
                }
            }
            exact_head_bonus = exact_head_bonus.saturating_add(best_h_ic);
        }
        let exact_head_bonus = exact_head_bonus.min(Q16_ONE.saturating_mul(6));

        // Combine exact head bonus + cone resonance + self-disclosure strength + question-immunity badge.
        let is_q_immune = tr.is_question && disc_q16 >= Q16_ONE;
        let immune_bonus = if is_q_immune { Q16_ONE >> 2 } else { 0 };
        let total_q16 = cone_ic_q16
            .saturating_mul(2)
            .saturating_add(exact_head_bonus)
            .saturating_add(disc_q16)
            .saturating_add(immune_bonus);

        candidates.push(RevealedPrefCandidate {
            turn_idx: ti,
            session_idx: tr.session,
            total_q16,
            cone_ic_q16,
            disclosure_q16: disc_q16,
            is_question_immune: is_q_immune,
        });
    }

    candidates.sort_by(|a, b| {
        b.total_q16
            .cmp(&a.total_q16)
            .then_with(|| b.cone_ic_q16.cmp(&a.cone_ic_q16))
            .then_with(|| a.turn_idx.cmp(&b.turn_idx))
    });

    // Keep at most 1 highest-scoring turn per session so diverse preference sessions compete cleanly.
    let mut seen_sessions: DetHashSet<usize> = DetHashSet::default();
    candidates.retain(|c| seen_sessions.insert(c.session_idx));
    candidates.truncate(8);
    candidates
}
