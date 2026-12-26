use super::*;

/// Stratified Governing Channel (Satchel SCR 2026; Laird SOAR 2012; Forgy Rete 1982): Ranks active standing imperative policies into `RankResult.standing_rules` without consuming or distorting episodic `sessions` / `turns` slots.
pub(in crate::retrieval) fn rank_standing_rules(
    ix: &Index,
    q: &Query,
    plan: &QueryPlan,
    eff_it: &QueryIntent,
    episodic_user_quote: bool,
    t_mask: &[u64],
    top_k: usize,
) -> Vec<RankedItem> {
    let q_text = q.text.as_str();
    let q_scope = q.scope();
    let is_code_q = is_technical_code_query(q_text, q_scope);
    if ix.standing_rules.is_empty() || episodic_user_quote {
        return Vec::new();
    }
    let it = eff_it;
    let multi_evidence = it.multi_hop || it.sniper_how_many || it.temporal || it.is_event_sequence;

    // Precompute query words (combining `plan.groups` AND raw query content tokens so high-DF conversation-domain nouns stripped by `corpus_frame` still activate their conditioned standing rules!) + human-knowledge lexicon (WordNet 3.1 + Roget + ConceptNet) once per query.
    let mut q_words_owned: Vec<String> = Vec::with_capacity(plan.groups.len() + 8);
    let mut q_seen: DetHashSet<String> = DetHashSet::default();
    for w in &plan.groups {
        if !w.starts_with('\u{1}') && is_content(w) && q_seen.insert(w.clone()) {
            q_words_owned.push(w.clone());
        }
    }
    for rw in raw_tokens(q_text) {
        if is_content(&rw) && q_seen.insert(rw.clone()) {
            q_words_owned.push(rw);
        }
    }
    let q_words_stems: Vec<(&str, String)> = q_words_owned
        .iter()
        .map(|qw| (qw.as_str(), stem(qw)))
        .collect();
    let q_words: Vec<&str> = q_words_owned.iter().map(String::as_str).collect();
    let mut q_lex_words: DetHashSet<String> = DetHashSet::default();
    if !is_code_q {
        for &qw in &q_words {
            if crate::wordnet::is_computing_lexicon_term(qw) {
                continue;
            }
            let qw_df = ix
                .vocab
                .get(qw)
                .and_then(|id| ix.t_own_stats.df.get(&id).copied())
                .unwrap_or(0);
            if qw_df > 0 {
                continue;
            }
            for (lem, _) in crate::wordnet::full_lexicon_neighbors(qw)
                .into_iter()
                .take(24)
            {
                q_lex_words.insert(lem.to_string());
                q_lex_words.insert(stem(lem));
            }
        }
    }
    let morph_word_hit = |rw: &str| -> bool {
        let rst = stem(rw);
        q_words_stems.iter().any(|&(qw, ref qst)| {
            qw == rw
                || (rst.len() >= 4 && qst == &rst)
                || damerau_levenshtein_le_1(rw, qw)
                || (rw.len() >= 4
                    && qw.len() >= 4
                    && (rw.starts_with(qw) || qw.starts_with(rw))
                    && rw.len().abs_diff(qw.len()) <= 2)
                || (rw.len() >= 5
                    && qw.len() >= 5
                    && rw.as_bytes()[..5] == qw.as_bytes()[..5]
                    && rw.len().abs_diff(qw.len()) <= 6)
        })
    };
    let lex_word_hit = |rw: &str| -> bool {
        q_lex_words.contains(rw) || {
            let rst = stem(rw);
            rst.len() >= 4 && q_lex_words.contains(&rst)
        }
    };
    // Closed-class temporal WH / calendar-date query trigger ("When is/was...", "date of..."): asks for a calendar date/time, so standing rules carrying >= 2 closed-class calendar-unit tokens ("month", "day", "year") govern its formatting.
    let q_is_temporal_when = it.sniper_when
        || it.temporal
        || (!multi_evidence && q_words.iter().any(|&w| w == "date" || w == "dates"));

    let mut latest_by_key: DetHashMap<(&str, &[String]), (usize, i32, i32, i64, bool, i32)> =
        DetHashMap::default();
    for (ri, r) in ix.standing_rules.iter().enumerate() {
        let rule_scope = ix.turns.get(r.turn).map_or("", |t| t.scope.as_str());
        if (!q_scope.is_empty() || !rule_scope.is_empty()) && rule_scope != q_scope {
            continue;
        }
        let mut scope_hits = r
            .scope
            .iter()
            .filter(|id| plan.focal_ids.contains(id))
            .count() as i32;
        if scope_hits == 0 && crate::retrieval::seating::c2_policy_inflects_query(ix, r.turn, plan)
        {
            scope_hits = 1;
        }
        let cond_exact_hits = r
            .condition
            .iter()
            .filter(|id| plan.focal_ids.contains(id))
            .count() as i32;
        let cond_morph_hits = r
            .condition_words
            .iter()
            .filter(|cw| morph_word_hit(cw))
            .count() as i32;
        let cond_lex_hits = r
            .condition_words
            .iter()
            .filter(|cw| {
                !morph_word_hit(cw)
                    && (lex_word_hit(cw)
                        || (!is_code_q
                            && ix.turns.len() >= 24
                            && q_words.iter().any(|&qw| {
                                crate::wordnet::heyting_implication_ic_q16(qw, cw) > 0
                                    || crate::wordnet::heyting_implication_ic_q16(cw, qw) > 0
                            })))
            })
            .count() as i32;
        let cond_total = r.condition_words.len() as i32;
        let cond_matched = (cond_morph_hits + cond_lex_hits)
            .max(cond_exact_hits)
            .min(cond_total);
        let all_cond_matched = cond_total > 0 && cond_matched >= cond_total;
        let unmatched_cond = (cond_total - cond_matched).max(0);
        let cal_unit_hits: i32 = if q_is_temporal_when {
            ix.turns
                .get(r.turn)
                .map(|tr| {
                    let body_l = tr.body_for_headers.to_ascii_lowercase();
                    let mut cnt = 0i32;
                    for u in ["month", "day", "year"] {
                        if body_l.contains(u) {
                            cnt += 1;
                        }
                    }
                    let iso_fmt = ((body_l.contains("mm/")
                        || body_l.contains("/mm")
                        || body_l.contains("mm-"))
                        && (body_l.contains("dd") || body_l.contains("yyyy")))
                        || body_l.contains("exact date")
                        || body_l.contains("format date")
                        || body_l.contains("date format");
                    if cnt >= 2 || iso_fmt { 1 } else { 0 }
                })
                .unwrap_or(0)
        } else {
            0
        };
        let own_lex_hits = ix
            .turns
            .get(r.turn)
            .map(|tr| {
                tr.content
                    .iter()
                    .filter_map(|&id| ix.vocab.names.get(id as usize).map(String::as_str))
                    .filter(|w| {
                        !w.starts_with('\u{1}')
                            && is_content(w)
                            && (morph_word_hit(w) || lex_word_hit(w))
                    })
                    .count()
                    .min(3) as i32
            })
            .unwrap_or(0);
        let action_morph_hits = ix
            .turns
            .get(r.turn)
            .map(|tr| {
                tr.content
                    .iter()
                    .filter_map(|&id| ix.vocab.names.get(id as usize).map(String::as_str))
                    .filter(|w| {
                        !w.starts_with('\u{1}')
                            && is_content(w)
                            && !r.condition_words.iter().any(|cw| cw == w)
                            && morph_word_hit(w)
                    })
                    .count() as i32
            })
            .unwrap_or(0);
        let asst_hits = r
            .assistant_nouns
            .iter()
            .filter(|id| plan.focal_ids.contains(id))
            .count() as i32;
        let cond_best = cond_exact_hits.max(cond_morph_hits);
        if is_code_q && !r.condition_words.is_empty() && cond_matched == 0 && cal_unit_hits == 0 {
            continue;
        }
        let eff_scope = if !r.condition_words.is_empty()
            && cond_best == 0
            && cond_lex_hits == 0
            && action_morph_hits == 0
        {
            0
        } else {
            scope_hits.min(3)
        };
        // Condition-clause specificity strictly outranks broad session scope hits and weak lexical bridges.
        let spec = 16 * cond_best
            + 10 * action_morph_hits.min(2)
            + 14 * cal_unit_hits
            + 7 * cond_lex_hits
            + if all_cond_matched && cond_total >= 2 {
                10
            } else {
                0
            }
            + 2 * own_lex_hits
            + 2 * eff_scope
            + asst_hits.min(2);
        let fires = if r.has_explicit_scope {
            spec > 0
        } else {
            (it.task_under_rules && spec > 0)
                || spec >= 2
                || asst_hits >= 2
                || (multi_evidence && spec > 0)
        };
        if !fires {
            continue;
        }
        let scope_neg_len = -(r.scope.len() as i32);
        let cand = (
            ri,
            spec,
            scope_neg_len,
            r.ts,
            all_cond_matched,
            unmatched_cond,
        );
        let r_key = (r.policy_key.as_str(), r.condition_words.as_slice());
        match latest_by_key.get(&r_key) {
            Some(&cur) if (cur.3, cur.1, cur.2) >= (cand.3, cand.1, cand.2) => {}
            _ => {
                latest_by_key.insert(r_key, cand);
            }
        }
    }
    let any_full_cond = latest_by_key.values().any(|c| c.4 && c.1 > 0);
    let max_spec = latest_by_key.values().map(|c| c.1).max().unwrap_or(0);
    let mut cands: Vec<(usize, i32, i32, i64)> = latest_by_key
        .into_values()
        .filter(|c| if max_spec > 0 { c.1 > 0 } else { true })
        .map(|(ri, mut spec, scope_neg_len, ts, all_cond, unmatched)| {
            if any_full_cond && !all_cond && unmatched > 0 {
                spec = (spec - 5 * unmatched).max(1);
            } else if unmatched > 0 {
                spec = (spec - 3 * unmatched).max(1);
            }
            (ri, spec, scope_neg_len, ts)
        })
        .collect();
    cands.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then(b.3.cmp(&a.3))
            .then(b.0.cmp(&a.0))
            .then(b.2.cmp(&a.2))
    });
    cands
        .into_iter()
        .take(top_k.max(1))
        .map(|(ri, spec, _, _)| {
            let r = &ix.standing_rules[ri];
            RankedItem {
                id: ix.turns[r.turn].id.clone(),
                session_id: ix.session_ids[r.session].clone(),
                score: 1.0 + spec.max(0) as f32,
                matched: matched_words(plan, t_mask[r.turn]),
            }
        })
        .collect()
}
