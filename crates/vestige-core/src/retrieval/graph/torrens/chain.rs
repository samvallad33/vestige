use super::*;

/// Deduce a multi-hop functional chain (`k = 2..=5` live Torrens hops) for relational WH-queries via bounded beam lookahead (`<= 24` states per hop), returning `([ti_terminus, ..., ti_anchor], matched_cues)` so the final answer turn seats at Slot 0 even across unlexicalized intermediate bridges.
pub(in crate::retrieval) fn resolve_torrens_chain_q16(
    ix: &Index,
    q_text: &str,
) -> (Vec<usize>, u32) {
    if ix.torrens_records.len() < 3 {
        return (Vec::new(), 0);
    }
    let norm_q = normalize_quote_possessive(q_text);
    let cased = cased_word_tokens(&norm_q);
    if cased.len() < 4 {
        return (Vec::new(), 0);
    }
    let lowers: Vec<String> = cased.iter().map(|t| norm_lower(t)).collect();

    // Collect live records grouped by `subj_phrase` and inverse `val_phrase`
    let mut by_subj: BTreeMap<&str, Vec<&TorrensRecord>> = BTreeMap::new();
    let mut by_val: BTreeMap<&str, Vec<&TorrensRecord>> = BTreeMap::new();
    for rec in &ix.torrens_records {
        if ix
            .torrens_superseded
            .get(rec.turn)
            .copied()
            .unwrap_or(false)
        {
            continue;
        }
        by_subj
            .entry(rec.subj_phrase.as_str())
            .or_default()
            .push(rec);
        by_val.entry(rec.val_phrase.as_str()).or_default().push(rec);
    }
    if by_subj.is_empty() {
        return (Vec::new(), 0);
    }

    // Collect capitalized proper spans in `q_text` (excluding sentence-initial WH/preposition word)
    let mut q_proper_spans: Vec<String> = Vec::new();
    let mut cur_span: Vec<String> = Vec::new();
    for (idx, tok) in cased.iter().enumerate() {
        let is_q_lead = idx == 0
            && matches!(
                lowers[0].as_str(),
                "what"
                    | "which"
                    | "who"
                    | "where"
                    | "when"
                    | "how"
                    | "whose"
                    | "whom"
                    | "in"
                    | "on"
                    | "to"
                    | "by"
                    | "for"
                    | "from"
                    | "of"
                    | "the"
            );
        if !is_q_lead && starts_upper(tok) {
            let mut clean_lw = lowers[idx].clone();
            if let Some(b) = clean_lw.strip_suffix("'s") {
                clean_lw = b.to_string();
            }
            cur_span.push(clean_lw);
        } else if !cur_span.is_empty() && matches!(lowers[idx].as_str(), "of" | "the" | "al") {
            cur_span.push(lowers[idx].clone());
        } else if !cur_span.is_empty() {
            while cur_span
                .last()
                .is_some_and(|w| matches!(w.as_str(), "of" | "the" | "al"))
            {
                cur_span.pop();
            }
            if !cur_span.is_empty() {
                q_proper_spans.push(cur_span.join(" "));
                cur_span.clear();
            }
        }
    }
    while cur_span
        .last()
        .is_some_and(|w| matches!(w.as_str(), "of" | "the" | "al"))
    {
        cur_span.pop();
    }
    if !cur_span.is_empty() {
        q_proper_spans.push(cur_span.join(" "));
    }

    let lowers_deposs: Vec<String> = lowers
        .iter()
        .map(|w| w.strip_suffix("'s").unwrap_or(w.as_str()).to_string())
        .collect();

    // O(1) query n-gram probes (`1..=7` tokens) into `by_subj` and `by_val`
    let mut seed_subjs: Vec<&str> = Vec::new();
    let qn = lowers.len();
    for start in 0..qn {
        for len in 1..=7usize {
            if start + len > qn {
                break;
            }
            let cand1 = lowers[start..start + len].join(" ");
            let cand2 = lowers_deposs[start..start + len].join(" ");
            for cand in [cand1.as_str(), cand2.as_str()] {
                if cand.len() < 3 {
                    continue;
                }
                if let Some((&k, _)) = by_subj
                    .get_key_value(cand)
                    .or_else(|| by_val.get_key_value(cand))
                    && !seed_subjs.contains(&k)
                {
                    seed_subjs.push(k);
                }
            }
        }
    }
    if seed_subjs.is_empty() {
        return (Vec::new(), 0);
    }
    let is_proper_seed = |s: &str| -> bool {
        q_proper_spans
            .iter()
            .any(|p| p == s || p.contains(s) || s.contains(p.as_str()))
    };
    if !q_proper_spans.is_empty() {
        seed_subjs.retain(|s| is_proper_seed(s));
        if seed_subjs.is_empty() {
            return (Vec::new(), 0);
        }
    }
    seed_subjs.sort_by(|a, b| {
        is_proper_seed(b)
            .cmp(&is_proper_seed(a))
            .then_with(|| {
                b.split_whitespace()
                    .count()
                    .cmp(&a.split_whitespace().count())
            })
            .then_with(|| b.len().cmp(&a.len()))
            .then_with(|| a.cmp(b))
    });

    let seed_primary = seed_subjs[0];
    let seed_toks: Vec<&str> = if is_proper_seed(seed_primary) {
        seed_primary.split_whitespace().collect()
    } else {
        Vec::new()
    };
    let mut q_stems: Vec<String> = Vec::new();
    let mut raw_stem_positions: Vec<(usize, usize)> = Vec::new();
    for (pos, w_raw) in lowers_deposs.iter().enumerate() {
        let w = w_raw.as_str();
        if w.len() < 3 || seed_toks.contains(&w) {
            continue;
        }
        if in_closed_set_2(w) {
            continue;
        }
        let st = deriv_root(w);
        if st.len() >= 3 {
            let s_idx = if let Some(p) = q_stems.iter().position(|x| x == &st) {
                p
            } else {
                let p = q_stems.len();
                q_stems.push(st);
                p
            };
            if s_idx < 64 {
                raw_stem_positions.push((pos, s_idx));
            }
        }
    }
    let mut q_phrase_links: Vec<(String, u64)> = Vec::new();
    let mut q_expanded: Vec<(String, u64)> = Vec::new();
    let push_pair = |dst: &mut Vec<(String, u64)>, term: &str, bits: u64| {
        if let Some(entry) = dst.iter_mut().find(|(s, _)| s == term) {
            entry.1 |= bits;
        } else {
            dst.push((term.to_string(), bits));
        }
    };
    for start in 0..lowers_deposs.len() {
        for len in 2..=3usize {
            if start + len > lowers_deposs.len() {
                break;
            }
            let ph = lowers_deposs[start..start + len].join(" ");
            if !crate::wordnet::senses(&ph).is_empty() {
                let mut ph_bits = 0u64;
                for &(p, s_idx) in &raw_stem_positions {
                    if p >= start && p < start + len {
                        ph_bits |= 1u64 << s_idx;
                    }
                }
                for cl in crate::wordnet::phrase_and_lemma_closure(&ph, 1) {
                    push_pair(&mut q_phrase_links, cl, ph_bits);
                    push_pair(&mut q_expanded, cl, ph_bits);
                }
            }
        }
    }
    for (pos, s_idx) in raw_stem_positions {
        let w = lowers_deposs[pos].as_str();
        let bit = 1u64 << s_idx;
        for cl in crate::wordnet::phrase_and_lemma_closure(w, 1) {
            push_pair(&mut q_phrase_links, cl, bit);
        }
        for hyp in crate::wordnet::expansion_lemmas(w)
            .into_iter()
            .chain(crate::wordnet::phrase_and_lemma_closure(w, 1))
            .chain(crate::wordnet::gloss_and_compound_concepts(w))
        {
            push_pair(&mut q_expanded, hyp, bit);
        }
        for (cn, _) in crate::conceptnet::two_hop_neighbors(w, 24) {
            push_pair(&mut q_expanded, cn, bit);
        }
    }

    let prep_hops = lowers
        .iter()
        .filter(|w| {
            matches!(
                w.as_str(),
                "of" | "for" | "where" | "which" | "whom" | "whose" | "by" | "to"
            ) || w.ends_with("'s")
        })
        .count();
    let max_hops = (prep_hops + 2).clamp(4, 5);

    #[derive(Clone)]
    struct BeamState {
        cur_subj: String,
        turns: Vec<usize>,
        visited: Vec<String>,
        used_mask: u64,
        score_q16: u64,
        seed_was_proper: bool,
        first_hop_matched: bool,
    }

    let mut beam: Vec<BeamState> = seed_subjs
        .iter()
        .take(3)
        .map(|&s| BeamState {
            cur_subj: s.to_string(),
            turns: Vec::new(),
            visited: vec![s.to_string()],
            used_mask: 0,
            score_q16: 0,
            seed_was_proper: is_proper_seed(s),
            first_hop_matched: false,
        })
        .collect();

    let mut best_chain: Option<(Vec<usize>, u64, u32)> = None;

    for hop in 0..max_hops {
        let mut next_beam: Vec<BeamState> = Vec::new();
        for st in &beam {
            let mut candidates: Vec<(&TorrensRecord, &str, bool)> = Vec::new();
            let stripped_subj = st
                .cur_subj
                .strip_prefix("the ")
                .unwrap_or(st.cur_subj.as_str())
                .rsplit_once(" of ")
                .map(|(_, tail)| tail);
            let mut fwd_degree = by_subj.get(st.cur_subj.as_str()).map_or(0, Vec::len);
            if let Some(edges) = by_subj.get(st.cur_subj.as_str()) {
                for &rec in edges {
                    candidates.push((rec, rec.val_phrase.as_str(), false));
                }
            }
            if let Some(tail_s) = stripped_subj
                && tail_s != st.cur_subj
                && let Some(edges) = by_subj.get(tail_s)
            {
                fwd_degree += edges.len();
                for &rec in edges {
                    candidates.push((rec, rec.val_phrase.as_str(), false));
                }
            }
            let inv_edges = by_val.get(st.cur_subj.as_str());
            let allow_inv = (hop == 0 && fwd_degree == 0)
                || (!st.turns.is_empty()
                    && fwd_degree == 0
                    && inv_edges.is_some_and(|v| v.len() <= 2));
            if allow_inv && let Some(inv_list) = inv_edges {
                for &rec in inv_list {
                    candidates.push((rec, rec.subj_phrase.as_str(), true));
                }
            }
            for (rec, next_ent, is_inv) in candidates {
                if st.turns.contains(&rec.turn) || st.visited.iter().any(|v| v == next_ent) {
                    continue;
                }
                let (raw_hop_sc, next_mask) = score_predicate_match_masked_q16(
                    rec,
                    &q_stems,
                    st.used_mask,
                    &q_phrase_links,
                    &q_expanded,
                );
                let hop_sc = if is_inv {
                    if raw_hop_sc == 0 {
                        0
                    } else {
                        raw_hop_sc.saturating_sub(Q16 >> 2).max(Q16 >> 1)
                    }
                } else if raw_hop_sc == 0
                    && hop == 1
                    && st.turns.len() == 1
                    && st.seed_was_proper
                    && st.first_hop_matched
                    && fwd_degree == 1
                {
                    // Idiomatic terminal relation (`"breathe his last"`, `"pass away"`) where Hop 0 locked a proper entity + explicit cue and the intermediate entity has a unique live fact.
                    Q16 >> 1
                } else {
                    raw_hop_sc
                };
                let edge_gain = if hop_sc > 0 {
                    hop_sc
                } else if !is_inv && hop + 1 < max_hops && fwd_degree <= 24 {
                    // Unlexicalized intermediate forward bridge (`spouse -> married`, `origin -> born`)
                    Q16 >> 3
                } else {
                    0
                };
                if edge_gain == 0 {
                    continue;
                }
                let mut next_turns = st.turns.clone();
                next_turns.push(rec.turn);
                let next_score = st.score_q16.saturating_add(edge_gain);
                let cues = next_mask.count_ones();
                let prev_cues = st.used_mask.count_ones();
                let next_first_matched = if hop == 0 {
                    raw_hop_sc >= Q16
                } else {
                    st.first_hop_matched
                };

                // A multi-hop candidate (`len >= 2`) is admissible as a terminal answer ONLY when its final hop matched an explicit query/ontology target (`hop_sc >= (Q16 >> 1)`) and consumed a new query cue (`cues > prev_cues`, preventing overshoot past an already-solved target) or is the unique 2-hop idiomatic target (`hop == 1 && fwd_degree == 1`).
                let solved_new_cue =
                    cues > prev_cues || (hop == 1 && next_first_matched && fwd_degree == 1);
                if next_turns.len() >= 2
                    && hop_sc >= (Q16 >> 1)
                    && solved_new_cue
                    && (cues >= 2
                        || hop_sc >= Q16
                        || (hop == 1 && next_first_matched && fwd_degree == 1))
                {
                    let term_total = next_score.saturating_add((cues as u64) * Q16);
                    if best_chain
                        .as_ref()
                        .map_or(true, |(_, bs, _)| term_total > *bs)
                    {
                        best_chain = Some((next_turns.clone(), term_total, cues.max(2)));
                    }
                }

                let next_stripped = next_ent
                    .strip_prefix("the ")
                    .unwrap_or(next_ent)
                    .rsplit_once(" of ")
                    .map(|(_, tl)| tl);
                if by_subj.contains_key(next_ent)
                    || by_val.contains_key(next_ent)
                    || next_stripped.is_some_and(|tl| by_subj.contains_key(tl))
                {
                    let mut next_vis = st.visited.clone();
                    next_vis.push(next_ent.to_string());
                    next_beam.push(BeamState {
                        cur_subj: next_ent.to_string(),
                        turns: next_turns,
                        visited: next_vis,
                        used_mask: next_mask,
                        score_q16: next_score,
                        seed_was_proper: st.seed_was_proper,
                        first_hop_matched: next_first_matched,
                    });
                }
            }
        }
        if next_beam.is_empty() {
            break;
        }
        next_beam.sort_by(|a, b| {
            b.score_q16
                .cmp(&a.score_q16)
                .then_with(|| a.turns.cmp(&b.turns))
        });
        next_beam.truncate(64);
        beam = next_beam;
    }

    let Some((mut chain_turns, _, best_cues)) = best_chain else {
        return (Vec::new(), 0);
    };
    // Reverse so `[Terminus, ..., Hop1]` places the final answer turn at Slot 0!
    chain_turns.reverse();
    (chain_turns, best_cues)
}
