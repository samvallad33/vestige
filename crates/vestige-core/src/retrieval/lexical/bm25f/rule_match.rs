use super::*;

/// Closed-class universal spelling-typo check (restricted Damerau-Levenshtein <= 1 for len >= 5).
pub(in crate::retrieval) fn damerau_levenshtein_le_1(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() < 5 || bb.len() < 5 || ab.len().abs_diff(bb.len()) > 1 {
        return false;
    }
    if ab == bb {
        return true;
    }
    if ab[0] != bb[0] {
        return false;
    }
    if !crate::wordnet::senses(a).is_empty() && !crate::wordnet::senses(b).is_empty() {
        return false;
    }
    if ab.len() == bb.len() {
        let mut diffs = [0usize; 3];
        let mut dc = 0usize;
        for i in 0..ab.len() {
            if ab[i] != bb[i] {
                if dc >= 2 {
                    return false;
                }
                diffs[dc] = i;
                dc += 1;
            }
        }
        let is_transposition = dc == 2
            && diffs[0] + 1 == diffs[1]
            && ab[diffs[0]] == bb[diffs[1]]
            && ab[diffs[1]] == bb[diffs[0]];
        return is_transposition || (dc == 1 && ab.len() >= 8);
    }
    if ab.len().min(bb.len()) < 8 {
        return false;
    }
    let (short, long) = if ab.len() < bb.len() {
        (ab, bb)
    } else {
        (bb, ab)
    };
    let (mut i, mut j, mut skipped) = (0usize, 0usize, false);
    while i < short.len() && j < long.len() {
        if short[i] == long[j] {
            i += 1;
            j += 1;
        } else if !skipped {
            skipped = true;
            j += 1;
        } else {
            return false;
        }
    }
    true
}

/// Does a single rule condition word `cw` match a query/context content word `qw` via exact equality, stem, derivational morphology, edit-distance <= 1, WordNet 1-hop / 2-hop hypernym, or ConceptNet 2-hop?.
pub(in crate::retrieval) fn rule_condition_word_matches(cw: &str, qw: &str) -> bool {
    fn derives(a: &str, b: &str) -> bool {
        let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
        if short.len() < 5 {
            return false;
        }
        long.strip_prefix(short)
            .is_some_and(|rest| in_closed_set_1(rest))
    }
    let morph_eq = |a: &str, b: &str| {
        if a == b || derives(a, b) || damerau_levenshtein_le_1(a, b) {
            return true;
        }
        let shared = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
        shared >= 7 && shared + 3 >= a.len().min(b.len())
    };
    let lemma_hits = |lemmas: &[&str], w: &str| {
        lemmas.iter().any(|l| {
            morph_eq(l, w)
                || (l.contains('_') && l.rsplit('_').next().is_some_and(|head| morph_eq(head, w)))
        })
    };
    let cst = stem(cw);
    if qw == cw || (cst.len() >= 4 && stem(qw) == cst) || morph_eq(qw, cw) {
        return true;
    }
    thread_local! {
        static COND_PAIR_CACHE: std::cell::RefCell<DetHashMap<(String, String), bool>> =
            std::cell::RefCell::new(DetHashMap::default());
    }
    if crate::wordnet::is_computing_lexicon_term(qw)
        || crate::wordnet::is_computing_lexicon_term(cw)
    {
        return false;
    }
    let key = (cw.to_string(), qw.to_string());
    if let Some(hit) = COND_PAIR_CACHE.with(|c| c.borrow().get(&key).copied()) {
        return hit;
    }
    let c_lemmas = crate::wordnet::expansion_lemmas(cw);
    let matched = lemma_hits(&c_lemmas, qw)
        || lemma_hits(&crate::wordnet::expansion_lemmas(qw), cw)
        || lemma_hits(&crate::wordnet::upward_hypernyms(qw, 2), cw)
        || lemma_hits(&crate::wordnet::upward_hypernyms(cw, 2), qw)
        || ((1..=4).contains(&crate::wordnet::senses(cw).len())
            && lemma_hits(&crate::wordnet::class_to_instances(cw, 1), qw))
        || lemma_hits(&crate::wordnet::gloss_and_compound_concepts(cw), qw)
        || ((1..=5).contains(&crate::wordnet::senses(cw).len())
            && crate::wordnet::gloss_tokens_of(cw)
                .into_iter()
                .take(16)
                .any(|gt| gt.len() >= 4 && morph_eq(gt, qw)))
        || ((1..=5).contains(&crate::wordnet::senses(qw).len())
            && crate::wordnet::gloss_tokens_of(qw)
                .into_iter()
                .take(16)
                .any(|gt| gt.len() >= 4 && morph_eq(gt, cw)))
        || crate::wordnet::full_lexicon_neighbors(qw)
            .into_iter()
            .take(24)
            .any(|(lem, _)| morph_eq(lem, cw));
    COND_PAIR_CACHE.with(|c| {
        let mut m = c.borrow_mut();
        if m.len() >= 65_536 {
            m.clear();
        }
        m.insert(key, matched);
    });
    matched
}

/// Rule-condition gate: does this standing rule's own "when I ask about X" condition match the query? Exact/stem id overlap with the query focal ids, a shared stem, edit-distance <= 1, WordNet/ConceptNet relation, or strict high-IC rule-turn binding (`>= 2` matched rare terms or single ultra-rare `df <= 3`, IC >= 5 bits).
pub(in crate::retrieval) fn rule_condition_matches(
    ix: &Index,
    r: &StandingRule,
    plan: &QueryPlan,
    q_toks: &[String],
) -> bool {
    use crate::retrieval::fusion::aspect_coverage_q16::{Q16_ONE, aspect_ic_q16};
    use crate::retrieval::seating::standing_constraint_q16::score_standing_constraint_q16;
    use std::collections::{BTreeMap, BTreeSet};

    // Two or more distinct surface rare elicitation-context hits (never double-counting a word + its stem,
    // and only when the rule has no explicit `when/if` condition clause of its own).
    if r.condition_words.is_empty()
        && r.scope
            .iter()
            .filter(|&&id| {
                ix.vocab
                    .names
                    .get(id as usize)
                    .is_some_and(|n| !n.starts_with('\u{1}'))
                    && plan.focal_ids.contains(&id)
            })
            .count()
            >= 2
    {
        return true;
    }

    // Strict Domain F high-IC binding on an unconditioned rule turn's OWN content (including `<alpha><digit>` splits like `HTML5 -> html`), NEVER bypassing an explicit `when/if` condition clause.
    let ns = (ix.session_turns.len() as u32).max(1);
    let hi_df_cap = (ns / 8).clamp(2, 8);
    let mut q_hi_ic: BTreeMap<u32, u64> = BTreeMap::new();
    for qt in &plan.terms {
        if !qt.exact_hit {
            continue;
        }
        let df = ix.s_stats.df.get(&qt.id).copied().unwrap_or(0);
        if df > 0 && df <= hi_df_cap {
            q_hi_ic.insert(qt.id, aspect_ic_q16(df, ns));
        }
    }
    if r.condition_words.is_empty() && !q_hi_ic.is_empty() {
        let mut rule_own_ents: BTreeSet<u32> = BTreeSet::new();
        if let Some(tr) = ix.turns.get(r.turn) {
            for &cid in &tr.content {
                rule_own_ents.insert(cid);
            }
        }
        let matched_rare_cnt = q_hi_ic
            .keys()
            .filter(|id| rule_own_ents.contains(id))
            .count();
        let is_active = !turn_is_superseded(ix, r.turn);
        let min_ic = if matched_rare_cnt >= 2 {
            Q16_ONE * 3
        } else {
            Q16_ONE * 5
        };
        if score_standing_constraint_q16(true, is_active, &rule_own_ents, &q_hi_ic, min_ic) > 0 {
            return true;
        }
    }

    if r.condition_words.is_empty() {
        return false;
    }
    if r.condition.iter().any(|id| plan.focal_ids.contains(id)) {
        return true;
    }
    let q_content: Vec<&str> = q_toks
        .iter()
        .map(String::as_str)
        .filter(|w| is_content(w))
        .collect();
    let allow_onto_cond = ix.turns.len() >= 24;
    r.condition_words.iter().any(|cw| {
        q_content.iter().any(|&qw| {
            rule_condition_word_matches(cw, qw)
                || (cw.is_ascii()
                    && qw.is_ascii()
                    && cw.len() >= 5
                    && qw.len() >= 5
                    && cw.as_bytes()[..5] == qw.as_bytes()[..5]
                    && cw.len().abs_diff(qw.len()) <= 6)
                || (allow_onto_cond
                    && !crate::wordnet::is_computing_lexicon_term(qw)
                    && !crate::wordnet::is_computing_lexicon_term(cw)
                    && crate::wordnet::heyting_implication_ic_q16(qw, cw) >= 72)
        })
    })
}
