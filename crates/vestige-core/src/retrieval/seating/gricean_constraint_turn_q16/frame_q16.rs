use super::*;

/// Closed-class syntactic classifier for planning, optimization, filtering, timing, or open-ended advice queries that depend on latent constraints inside an already-found session.
pub(in crate::retrieval) fn is_implicit_constraint_planning_query(
    query: &str,
    eff_it: &QueryIntent,
    pref_on: bool,
) -> bool {
    if eff_it.assistant_attribution
        || eff_it.is_event_sequence
        || eff_it.sniper_how_many
        || eff_summary_request(query)
        || is_factual_past_lookup_query(query)
    {
        return false;
    }
    if pref_on {
        return true;
    }
    let ql = query.trim().to_ascii_lowercase();
    // Explicitly guard factual state-lookup WH / temporal queries from implicit-advice re-seating unless the query carries an unambiguous planning/optimization cue.
    let explicit_opt = match_closed_chain_2(&ql);
    if !explicit_opt
        && (ql.starts_with("what is ")
            || ql.starts_with("what's ")
            || ql.starts_with("where is ")
            || ql.starts_with("who is ")
            || ql.starts_with("what time ")
            || ql.starts_with("when did ")
            || ql.starts_with("when does ")
            || ql.starts_with("how many ")
            || ql.starts_with("how much ")
            || ql.starts_with("what was ")
            || ql.starts_with("what were ")
            || ql.contains(" where is ")
            || ql.contains(" what's the password")
            || ql.contains(" who is the "))
    {
        return false;
    }
    const PLANNING_CUES: &[&str] = &[
        "optimal time",
        "best time",
        "when should",
        "what should",
        "how should",
        "how can i ",
        "help me ",
        "can you help me",
        "pros and cons",
        "what roles ",
        "tend to be",
        "tends to be",
        "what approach ",
        "what are some ways",
        "any ideas for",
        "any suggestions",
        "pull up ",
        "filter for ",
        "search for ",
        "ways to ",
        "mapping out",
        "recommend",
        "suggest",
        "should i ",
        "should we ",
        "draft a ",
        "prepare a ",
        "put together ",
        "schedule ",
        "plan for ",
        "planning ",
        "prioritize",
        "best way to ",
        "any ideas",
        "do you have any",
        "what's a good",
        "what is a good",
        "looking to ",
    ];
    PLANNING_CUES.iter().any(|&c| ql.contains(c))
}

/// Score closed-class latent constraint, temporal-boundary, numeric-threshold, priority, and personal-habit disclosure frames on user turn `ti` in `Q16.16`.
pub(in crate::retrieval) fn constraint_frame_strength_q16(ix: &Index, ti: usize) -> u64 {
    let Some(tr) = ix.turns.get(ti) else {
        return 0;
    };
    if tr.field != 0 || tr.is_backchannel || tr.is_pure_info_question || turn_is_superseded(ix, ti)
    {
        return 0;
    }
    let low = tr.body_for_headers.to_ascii_lowercase();
    // Skip short conversational sign-offs / polar acknowledgements and meta-framing echoes, while NEVER suppressing genuine 1st-person causal/habitual disclosures.
    if tr.content.len() <= 8 && is_discourse_closure_or_meta_echo(ix, ti, "") {
        return 0;
    }
    let trimmed = low.trim_start();
    if trimmed.starts_with("good point")
        || trimmed.starts_with("i see what you did")
        || trimmed.starts_with("that's a great idea")
        || trimmed.starts_with("that\u{2019}s a great idea")
        || trimmed.starts_with("let's pin that")
        || trimmed.starts_with("let\u{2019}s pin that")
        || trimmed.starts_with("will do.")
        || trimmed.starts_with("no, that should cover")
        || trimmed.starts_with("no, just need to make sure")
    {
        return 0;
    }

    let mut frame_q16: u64 = 0;

    // 1. Structural ingest-time constraint/temporal/numeric/habitual flags.
    if tr.is_personal_constraint {
        frame_q16 = frame_q16.saturating_add(Q16_ONE);
    }
    if tr.is_habitual || tr.has_prose_disclosure {
        frame_q16 = frame_q16.saturating_add(Q16_ONE >> 1);
    }
    if tr.has_temporal || !tr.resolved_timex.is_empty() {
        frame_q16 = frame_q16.saturating_add(Q16_ONE >> 1);
    }
    if tr.has_numeric || tr.form_digit {
        frame_q16 = frame_q16.saturating_add(Q16_ONE >> 2);
    }
    if tr.has_causal {
        frame_q16 = frame_q16.saturating_add(Q16_ONE >> 2);
    }

    // 2. Closed-class deontic, priority, boundary, deadline, and habitual constraint markers.
    const CONSTRAINT_MARKERS: &[&str] = &[
        "ends in ",
        "ending in ",
        "starts in ",
        "closes in ",
        "expires ",
        "deadline",
        "must have",
        "must be",
        "need to have",
        "needs to ",
        "priority",
        "dealbreaker",
        "non-negotiable",
        "requirement",
        "required ",
        "only want",
        "only if",
        "at least ",
        "at most ",
        "no more than ",
        "under ",
        "before ",
        "until ",
        "since i ",
        "because i ",
        "i always ",
        "i never ",
        "i tend to ",
        "i prefer ",
        "avoid ",
        "important that",
        "make sure",
        "find it hard",
        "takes a hit",
        "much more effective",
        "not work",
        "won't work",
        "will not work",
        "don't have",
        "didn't enjoy",
        "wasn't my style",
        "challenging to",
        "worried about",
        "determined to",
        "making a real effort",
        "never trust",
        "learned ",
        "really want to",
        "need to get better",
        "gets bored",
        "cannot ",
        "can't ",
    ];
    let hits = CONSTRAINT_MARKERS
        .iter()
        .filter(|&&m| low.contains(m))
        .count();
    if hits > 0 {
        frame_q16 = frame_q16
            .saturating_add(Q16_ONE.saturating_add(((hits - 1).min(2) as u64) * (Q16_ONE >> 2)));
    }

    frame_q16.min(Q16_ONE.saturating_mul(3))
}

/// Extract exact query token IDs and query focal entity IDs (rare high-IDF or capitalized tokens).
pub(super) fn extract_query_sets(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
) -> (DetHashSet<u32>, DetHashSet<u32>) {
    let mut q_ids: DetHashSet<u32> = DetHashSet::default();
    let mut focal_ids: DetHashSet<u32> = DetHashSet::default();
    let sw = stopwords();
    let ns_total = (ix.session_turns.len() as u32).max(1);

    for qt in &plan.terms {
        q_ids.insert(qt.id);
    }
    for tok in raw_tokens(query) {
        if tok.len() < 3 || sw.contains(tok.as_str()) {
            continue;
        }
        for key in [tok.clone(), stem(&tok)] {
            if let Some(id) = ix.vocab.get(&key) {
                q_ids.insert(id);
                let df = ix.s_stats.df.get(&id).copied().unwrap_or(0);
                // Focal anchors: non-hub tokens appearing in <= 35% of sessions (or rare corpus terms).
                if df > 0 && (ns_total <= 3 || df.saturating_mul(20) <= ns_total.saturating_mul(7))
                {
                    focal_ids.insert(id);
                }
            }
        }
    }
    // Also include capitalized proper nouns from the raw query string as high-priority focal entities.
    for raw_w in query.split(|c: char| !c.is_ascii_alphanumeric()) {
        if raw_w.len() >= 3 && raw_w.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
            let low = raw_w.to_ascii_lowercase();
            if !sw.contains(low.as_str()) {
                if let Some(id) = ix.vocab.get(&low) {
                    focal_ids.insert(id);
                }
                if let Some(id) = ix.vocab.get(&stem(&low)) {
                    focal_ids.insert(id);
                }
            }
        }
    }

    (q_ids, focal_ids)
}

/// Closed-class anaphoric assistant-validation opener pointing directly back to `ti` as an epistemic self-disclosure or personal constraint turn.
pub(super) fn is_anaphoric_asst_validation_grice(text: &str) -> bool {
    let head_len = text
        .char_indices()
        .nth(96)
        .map(|(i, _)| i)
        .unwrap_or(text.len());
    let h = text[..head_len].trim_start().to_ascii_lowercase();
    [
        "that's a ",
        "that\u{2019}s a ",
        "that is a ",
        "that's an ",
        "that\u{2019}s an ",
        "that is an ",
        "that's very ",
        "that\u{2019}s very ",
        "that's such a",
        "that\u{2019}s such a",
        "that's really ",
        "that\u{2019}s really ",
        "that sounds ",
        "that does sound",
        "that makes sense",
        "that makes perfect sense",
        "that preference",
        "it's great that",
        "it\u{2019}s great that",
        "it's understandable",
        "it\u{2019}s understandable",
        "it sounds like",
        "note added",
        "thank you for sharing",
        "thanks for sharing",
        "i've flagged this",
        "i\u{2019}ve flagged this",
        "we will definitely avoid",
    ]
    .iter()
    .any(|p| h.starts_with(p) || h.contains(p))
}

/// Grosz-Sidner (1986) closed-class dialogue-continuation opener check.
pub(super) fn is_dialogue_continuation_opener(text: &str) -> bool {
    let h = text.trim_start().to_ascii_lowercase();
    has_closed_cue_1(&h)
}

/// Compute Grosz-Sidner 3-turn Discourse Push score in `Q16.16`: `(backward_surprisal vs ti - 1) * (forward_cohesion with ti + 1)` scaled by non-continuation.
pub(super) fn discourse_push_multiplier_q16(ix: &Index, si: usize, ti: usize) -> u64 {
    let tr = &ix.turns[ti];
    if tr.content.len() < 4 {
        return Q16_ONE >> 1;
    }
    let is_cont = is_dialogue_continuation_opener(&tr.body_for_headers);
    let cont_factor_q16: u64 = if is_cont { Q16_ONE >> 2 } else { Q16_ONE };

    // Backward boundary surprisal against immediately preceding turn `ti - 1` (assistant prompt).
    let back_surp_q16: u64 = if ti > 0 && ix.turns[ti - 1].session == si {
        let prev_c = &ix.turns[ti - 1].content;
        if prev_c.is_empty() {
            Q16_ONE
        } else {
            let inter = tr.content.iter().filter(|id| prev_c.contains(id)).count() as u64;
            let denom = (tr.content.len().min(prev_c.len()).max(1)) as u64;
            let ov_q16 = (inter.saturating_mul(Q16_ONE)) / denom;
            Q16_ONE.saturating_sub(ov_q16.min(Q16_ONE))
        }
    } else {
        (Q16_ONE * 3) >> 2
    };

    // Forward validation cohesion with immediately following assistant turn `ti + 1`.
    let fwd_coh_q16: u64 =
        if ti + 1 < ix.turns.len() && ix.turns[ti + 1].session == si && ix.turns[ti + 1].field == 1
        {
            let next_c = &ix.turns[ti + 1].content;
            if next_c.is_empty() {
                0
            } else {
                let inter = tr.content.iter().filter(|id| next_c.contains(id)).count() as u64;
                let denom = (tr.content.len().min(next_c.len()).max(1)) as u64;
                ((inter.saturating_mul(Q16_ONE)) / denom).min(Q16_ONE)
            }
        } else {
            0
        };

    // `(0.40 + 0.60 * back_surp) * (0.75 + 0.50 * fwd_coh) * cont_factor` in Q16.16.
    let b_term = ((Q16_ONE * 2) / 5).saturating_add((back_surp_q16.saturating_mul(3)) / 5);
    let f_term = ((Q16_ONE * 3) >> 2).saturating_add(fwd_coh_q16 >> 1);
    let bf = ((b_term as u128).saturating_mul(f_term as u128) >> 16) as u64;
    ((bf as u128).saturating_mul(cont_factor_q16 as u128) >> 16) as u64
}

/// LCSeg-style local aside-surprisal in `Q16.16` (Galley et al. ACL 2003 / Barzilay & Lapata CL 2008): `Q16_ONE - max_overlap_q16(ti, prev 4 user turns in same session)`.
pub(super) fn aside_surprisal_q16(ix: &Index, si: usize, ti: usize) -> u64 {
    let tr = &ix.turns[ti];
    if tr.content.len() < 8 {
        return 0;
    }
    let Some(s_turns) = ix.session_turns.get(si) else {
        return 0;
    };
    let Some(pos) = s_turns.iter().position(|&x| x == ti) else {
        return 0;
    };
    if pos < 2 {
        return 0;
    }
    let mut max_ov_q16: u64 = 0;
    let mut checked = 0usize;
    for &prev_ti in s_turns[..pos].iter().rev() {
        if ix.turns[prev_ti].field != 0 {
            continue;
        }
        let prev_c = &ix.turns[prev_ti].content;
        if prev_c.len() >= 3 {
            let mut inter = 0u64;
            for &cid in &tr.content {
                if prev_c.contains(&cid) {
                    inter += 1;
                }
            }
            let denom = (tr.content.len().min(prev_c.len()).max(1)) as u64;
            let ov_q16 = (inter.saturating_mul(Q16_ONE)) / denom;
            if ov_q16 > max_ov_q16 {
                max_ov_q16 = ov_q16;
            }
        }
        checked += 1;
        if checked >= 4 {
            break;
        }
    }
    if checked == 0 {
        0
    } else {
        Q16_ONE.saturating_sub(max_ov_q16.min(Q16_ONE))
    }
}
