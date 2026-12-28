use super::*;

/// Closed-class detector for 1st-person self-disclosure / ownership / learning / aspiration frames on a user turn — fires EVEN WHEN the turn ends with a question (`tr.is_question == true`).
pub(in crate::retrieval) fn self_disclosure_strength_q16(ix: &Index, ti: usize) -> u64 {
    let Some(tr) = ix.turns.get(ti) else {
        return 0;
    };
    if tr.field != 0 || tr.is_backchannel || turn_is_superseded(ix, ti) {
        return 0;
    }
    if is_discourse_closure_or_meta_echo(ix, ti, "") {
        return 0;
    }
    let low = tr.body_for_headers.to_ascii_lowercase();

    let mut score: u64 = 0;

    // 1. Existing ingest-time personal constraint / habitual / prose disclosure signals.
    if tr.is_personal_constraint {
        score = score.saturating_add(Q16_ONE);
    }
    if tr.is_habitual {
        score = score.saturating_add(Q16_ONE >> 1);
    }
    if tr.has_prose_disclosure {
        score = score.saturating_add(Q16_ONE >> 1);
    }
    if is_explicit_stance_directive(&low, tr.is_personal_constraint) {
        score = score.saturating_add(Q16_ONE);
    }

    // 2. Closed-class 1st-person learning, upgrade, aspiration, ownership, and bouletic frames that routinely appear inside user questions (revealed preference evidence!).
    const REVEALED_PREF_FRAMES: &[&str] = &[
        "i'm trying to ",
        "i\u{2019}m trying to ",
        "i am trying to ",
        "i'm looking to ",
        "i\u{2019}m looking to ",
        "i am looking to ",
        "i've been learning",
        "i\u{2019}ve been learning",
        "i've been working on",
        "i\u{2019}ve been working on",
        "i'm working on ",
        "i\u{2019}m working on ",
        "as an aspiring ",
        "as a beginner ",
        "compatible with my ",
        "upgrade my ",
        "improve my ",
        "for my current ",
        "in my area ",
        "i'd like to ",
        "i\u{2019}d like to ",
        "i would like to ",
        "i'm interested in ",
        "i\u{2019}m interested in ",
        "i am interested in ",
        "i'm studying ",
        "i\u{2019}m studying ",
        "i'm considering ",
        "i\u{2019}m considering ",
        "i'm having some issues",
        "i\u{2019}m having some issues",
        "i recently figured out",
        "i was thinking of ",
        "i need some new ideas",
        "i still remember ",
        "i've been wanting ",
        "i\u{2019}ve been wanting ",
        "i collect ",
        "i also like ",
        "i usually ",
        "i prefer ",
        "i'd prefer ",
        "i\u{2019}d prefer ",
        "rather than ",
    ];
    let frame_hits = REVEALED_PREF_FRAMES
        .iter()
        .filter(|&&pat| low.contains(pat))
        .count();
    if frame_hits > 0 {
        score = score.saturating_add(
            Q16_ONE.saturating_add(((frame_hits - 1).min(2) as u64) * (Q16_ONE >> 2)),
        );
    }

    // Closed-class "without <gerund>" negative preference constraint (e.g. "without losing ...").
    let has_without_gerund = low.contains(" without ")
        && low
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|w| w.len() >= 5 && w.ends_with("ing"));
    if has_without_gerund {
        score = score.saturating_add(Q16_ONE >> 1);
    }

    // Possessive `"my "` + at least one concrete substantive token (or named proper noun/entity).
    let has_my_possessive = low.contains(" my ") || low.starts_with("my ");
    if has_my_possessive && (!tr.entities.is_empty() || tr.content.len() >= 4) {
        score = score.saturating_add(Q16_ONE >> 1);
    }

    // Require concrete substantive payload (at least 3 content tokens) so thin chatter never fires.
    if tr.content.len() < 3 {
        return 0;
    }

    score.min(Q16_ONE.saturating_mul(3))
}

/// Returns true when user turn `ti` is a revealed-preference self-disclosure that MUST be immune to question-echo demotion under recommendation/personalization queries.
pub(in crate::retrieval) fn is_revealed_preference_question_immune(
    ix: &Index,
    ti: usize,
    pref_on: bool,
) -> bool {
    if !pref_on {
        return false;
    }
    let Some(tr) = ix.turns.get(ti) else {
        return false;
    };
    tr.field == 0 && tr.is_question && self_disclosure_strength_q16(ix, ti) >= Q16_ONE
}

/// Extract the query's substantive recommendation head words (excluding stopwords and closed-class preference framing words like `"recommend"`, `"suggest"`, `"tips"`, `"tonight"`).
pub(in crate::retrieval) fn extract_pref_head_words(query: &str) -> Vec<String> {
    let sw = stopwords();
    let mut out = Vec::new();
    for tok in raw_tokens(query) {
        if tok.len() < 3 || sw.contains(tok.as_str()) || is_pref_framing_word(&tok) {
            continue;
        }
        if !out.contains(&tok) {
            out.push(tok);
        }
    }
    out
}

/// Build a bounded `Q16.16` conceptual cone (`vocab_term_id -> weight_q16`) projecting the query's substantive recommendation head nouns across WordNet 3.1, Roget 1911, and ConceptNet 5.7.
pub(in crate::retrieval) fn build_query_preference_cone_q16(
    ix: &Index,
    query: &str,
) -> (Vec<String>, DetHashMap<u32, u64>) {
    let heads = extract_pref_head_words(query);
    let mut cone: DetHashMap<u32, u64> = DetHashMap::default();
    let ns_total = (ix.session_turns.len() as u64).max(1);
    let sw = stopwords();

    let mut insert_lemma = |lem: &str, base_w_q16: u64| {
        if lem.len() < 3 || sw.contains(lem) || is_pref_framing_word(lem) {
            return;
        }
        for key in [lem.to_string(), stem(lem)] {
            if let Some(id) = ix.vocab.get(&key) {
                let df = ix.s_stats.df.get(&id).copied().unwrap_or(1) as u64;
                // Attenuate promiscuous corpus hubs (> 45% of sessions).
                if ns_total >= 4 && df.saturating_mul(20) > ns_total.saturating_mul(9) {
                    continue;
                }
                let ic_q16 = aspect_ic_q16(df as u32, ns_total as u32).max(Q16_ONE >> 2);
                let scaled = (base_w_q16.saturating_mul(ic_q16)) >> 16;
                let entry = cone.entry(id).or_insert(0);
                if scaled > *entry {
                    *entry = scaled;
                }
            }
        }
    };

    for head in heads.iter().take(6) {
        // 1. Exact head term gets full weight (`1.5 * Q16`).
        insert_lemma(head, Q16_ONE + (Q16_ONE >> 1));

        // Shannon sense-ambiguity attenuation: monosemous heads (`movie`, `hotel`, `photography`) expand at full weight, while ultra-polysemous heads (`show`, `watch`) attenuate noisy fanout by `1 / (1 + senses / 3)` so unrelated senses never drown specific hobbies!
        let sense_cnt = crate::wordnet::senses(head).len() as u64;
        let poly_div = 1 + (sense_cnt / 3);

        // 2. WordNet 3.1: direct instances/hyponyms + dual-gloss hypernym bridge + LCS siblings + upward hypernyms.
        for lem in crate::wordnet::class_to_instances(head, 2)
            .into_iter()
            .take(24)
        {
            insert_lemma(lem, ((Q16_ONE * 3) >> 2) / poly_div);
        }
        for (lem, w) in crate::wordnet::dual_gloss_hypernym_bridge(head, 20) {
            let scaled = (((w as u64).min(100) * Q16_ONE) / 140) / poly_div;
            insert_lemma(lem, scaled.max(Q16_ONE >> 3));
        }
        for (lem, w) in crate::wordnet::lcs_sibling_resonance(head, 16) {
            let scaled = (((w as u64).min(100) * Q16_ONE) / 160) / poly_div;
            insert_lemma(lem, scaled.max(Q16_ONE >> 3));
        }
        for lem in crate::wordnet::upward_hypernyms(head, 2)
            .into_iter()
            .take(8)
        {
            insert_lemma(lem, (Q16_ONE >> 1) / poly_div);
        }

        // 3. Roget 1911 cached conceptual neighbors.
        for (lem, w) in crate::roget::conceptual_neighbors(head, 20) {
            let scaled = (((w as u64).min(100) * Q16_ONE) / 150) / poly_div;
            insert_lemma(lem, scaled.max(Q16_ONE >> 3));
        }

        // 4. ConceptNet 5.7 bounded 2-hop neighbors (single call per head word, zero nesting).
        for (lem, w) in crate::conceptnet::two_hop_neighbors(head, 14) {
            let scaled = (((w as u64).min(200) * Q16_ONE) / 260) / poly_div;
            insert_lemma(lem, scaled.max(Q16_ONE >> 3));
        }
    }

    (heads, cone)
}
