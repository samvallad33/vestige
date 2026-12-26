use super::*;

/// Run `HARMONIC_ITERS` (`16`) integer Gauss-Seidel Dirichlet relaxation updates: `u(v) = (sum_{z in N(v)} w_{vz} * u(z)) / (gamma + sum_{z in N(v)} w_{vz})` with pinned boundary sources `q_sources` (`u(q) = 65_536`) and ground leakage `gamma_q16`.
pub(super) fn harmonic_affinity_q16(
    sub: &HarmonicSubgraph,
    q_sources: &[(usize, i64)],
    d_targets: &[usize],
    gamma_q16: i64,
) -> i64 {
    let n = sub.adj.len();
    if n == 0 || q_sources.is_empty() || d_targets.is_empty() {
        return 0;
    }
    let mut u = vec![0i64; n];
    let mut pinned = vec![false; n];
    for &(q, val) in q_sources {
        if q < n {
            u[q] = val.clamp(0, ONE);
            pinned[q] = true;
        }
    }
    let gamma = gamma_q16.max(1) as i128;
    for _ in 0..HARMONIC_ITERS {
        for v in 0..n {
            if pinned[v] {
                continue;
            }
            let mut num: i128 = 0;
            let mut den: i128 = gamma;
            for &(nbr, w_q16) in &sub.adj[v] {
                num += (w_q16 as i128) * (u[nbr] as i128);
                den += w_q16 as i128;
            }
            u[v] = if den > 0 {
                ((num / den) as i64).clamp(0, ONE)
            } else {
                0
            };
        }
    }
    let mut sum: i128 = 0;
    let mut cnt: i128 = 0;
    for &d in d_targets {
        if d < n {
            sum += u[d] as i128;
            cnt += 1;
        }
    }
    if cnt == 0 {
        0
    } else {
        ((sum / cnt) as i64).clamp(0, ONE)
    }
}

// 4 & 6. SECO/SANCHEZ INTRINSIC IC, LIN LCS, SPARSE TOP-24 ESA, 4-HOP UPWARD WORDNET/WIKIDATA CLOSURE & DERIVATIONAL MORPHOLOGY

/// Seco, Veale & Hayes (2004) Intrinsic IC in `Q16.16`: `IC_Seco(c) = 1 - ln(desc + 1) / ln(max_nodes)`.
#[inline]
pub(super) fn seco_ic_q16(desc_count: u32) -> i64 {
    if (desc_count as u64) >= WN_MAX_NODES {
        return 0;
    }
    let num = ln_q16((desc_count as u64).saturating_add(1));
    (ONE - q16_div(num, LN_WN_MAX_NODES_Q16)).clamp(0, ONE)
}

/// Sanchez, Batet & Isern (2011) DAG-safe Intrinsic IC in `Q16.16` normalized to `[0, ONE]`: `IC_Sanchez(c) = -ln(((leaves / subsumers) + 1) / (max_leaves + 1)) / ln(max_leaves + 1)`.
#[inline]
pub(super) fn sanchez_ic_q16(leaves: u32, subsumers: u32) -> i64 {
    let eff_leaves = (leaves as u64) / (subsumers.max(1) as u64);
    let num = eff_leaves.saturating_add(1);
    let den = WN_MAX_LEAVES + 1;
    if num >= den {
        return 0;
    }
    let neg_ln = ln_ratio_q16(den, num);
    q16_div(neg_ln, LN_WN_MAX_LEAVES_Q16).clamp(0, ONE)
}

/// Combined Seco/Sanchez intrinsic IC for a word given its WordNet `specific_ancestor_synsets`.
pub(super) fn word_intrinsic_ic_q16(ancestors: &[(u32, u32)]) -> i64 {
    if ancestors.is_empty() {
        return HALF;
    }
    let min_desc = ancestors[0].1;
    let seco = seco_ic_q16(min_desc);
    let subsumers = ancestors.len() as u32;
    let sanchez = sanchez_ic_q16(min_desc, subsumers);
    ((seco + sanchez) >> 1).clamp(ONE >> 3, ONE)
}

/// Lin (1998) taxonomic similarity in `Q16.16` over precomputed specific ancestor synsets: `sim_Lin(c1, c2) = 2 * IC(LCS) / (IC(c1) + IC(c2))`, automatically `0` at root hubs.
pub(super) fn lin_similarity_q16(
    anc1: &[(u32, u32)],
    ic1: i64,
    anc2: &[(u32, u32)],
    ic2: i64,
) -> i64 {
    if anc1.is_empty() || anc2.is_empty() || ic1 + ic2 <= 0 {
        return 0;
    }
    let mut best_ic_lcs: i64 = 0;
    for &(s1, d1) in anc1 {
        if anc2.iter().any(|&(s2, _)| s2 == s1) {
            let ic_s = seco_ic_q16(d1);
            if ic_s > best_ic_lcs {
                best_ic_lcs = ic_s;
            }
        }
    }
    if best_ic_lcs <= HUB_IC_FLOOR_Q16 {
        return 0;
    }
    q16_div(2 * best_ic_lcs, ic1 + ic2).clamp(0, ONE)
}

/// Deterministic derivational morphology variants (closed-class suffixes via `derivational_base_stems` + closed-class prefixes verified against `wordnet::senses` + WordNet `+` derivationally related forms).
pub(super) fn derivational_variants(word: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push_uniq = |cand: String| {
        if cand.chars().count() >= 3 && cand != word && !out.contains(&cand) {
            out.push(cand);
        }
    };

    // 1. Suffix-based derivational base stems (WordNet-verified).
    if word.is_ascii() {
        for base in derivational_base_stems(word) {
            push_uniq(base);
        }
        // 2. Closed-class prefix stripping strictly verified against WordNet noun senses.
        for &pref in DERIV_PREFIXES {
            if let Some(rest) = word.strip_prefix(pref)
                && rest.len() >= 4
                && !crate::wordnet::senses(rest).is_empty()
            {
                push_uniq(rest.to_string());
            }
        }
    }

    // 3. Snowball/Porter deterministic stem.
    let st = stem(word);
    if st.chars().count() >= 4 {
        push_uniq(st);
    }

    // 4. Cross-POS WordNet `+` derivationally related forms / pertainyms (`rel_w >= 95`).
    for (nbr, rel_w) in crate::wordnet::full_lexicon_neighbors(word)
        .into_iter()
        .take(8)
    {
        if rel_w >= 95 {
            push_uniq(nbr.to_string());
        }
    }

    out
}

/// Build a cached [`WordSymbolicProfile`] for `word` strictly from offline lexicons.
pub(super) fn build_word_profile(word: &str) -> WordSymbolicProfile {
    let ancestors = crate::wordnet::specific_ancestor_synsets(word, 4, 1_200);
    let ic_q16 = word_intrinsic_ic_q16(&ancestors);
    let supersense = crate::wordnet::supersense_mask(word);
    let derivs = derivational_variants(word);

    // Build 4-hop upward WordNet + Wikidata closure with `gamma = 0.75` decay per hop.
    let mut upward_4hop: BTreeMap<String, i64> = BTreeMap::new();
    upward_4hop.insert(word.to_string(), UPWARD_HOP_DECAY_Q16[0]);
    for d in &derivs {
        upward_4hop
            .entry(d.clone())
            .and_modify(|cur| *cur = (*cur).max(UPWARD_HOP_DECAY_Q16[1]))
            .or_insert(UPWARD_HOP_DECAY_Q16[1]);
    }
    for hop in 1..=4usize {
        let decay = UPWARD_HOP_DECAY_Q16[hop];
        for hyp in crate::wordnet::upward_hypernyms(word, hop)
            .into_iter()
            .take(12)
        {
            if hyp.len() >= 3 {
                upward_4hop
                    .entry(hyp.to_string())
                    .and_modify(|cur| *cur = (*cur).max(decay))
                    .or_insert(decay);
            }
        }
        if hop <= 3 {
            for hol in crate::wordnet::holonyms_and_upward(word, hop)
                .into_iter()
                .take(10)
            {
                if hol.len() >= 3 {
                    upward_4hop
                        .entry(hol.to_string())
                        .and_modify(|cur| *cur = (*cur).max(decay))
                        .or_insert(decay);
                }
            }
            for cont in crate::wikidata::upward_containers(word, hop)
                .into_iter()
                .take(8)
            {
                for part in cont.split_ascii_whitespace() {
                    if part.len() >= 3 && is_content(part) {
                        upward_4hop
                            .entry(part.to_string())
                            .and_modify(|cur| *cur = (*cur).max(decay))
                            .or_insert(decay);
                    }
                }
            }
        }
    }
    for ph in crate::wordnet::phrase_and_lemma_closure(word, 2)
        .into_iter()
        .take(8)
    {
        for part in ph.split_ascii_whitespace() {
            if part.len() >= 3 && is_content(part) {
                upward_4hop
                    .entry(part.to_string())
                    .and_modify(|cur| *cur = (*cur).max(UPWARD_HOP_DECAY_Q16[2]))
                    .or_insert(UPWARD_HOP_DECAY_Q16[2]);
            }
        }
    }

    // Build sparse top-24 high-IC 2nd-order gloss / ESA vector (`Patwardhan & Pedersen 2006`).
    let mut raw_esa: BTreeMap<String, i64> = BTreeMap::new();
    let mut add_esa = |tok: &str, scale_q16: i64| {
        if tok.len() < 3 || tok == word || !is_content(tok) {
            return;
        }
        let scnt = crate::wordnet::senses(tok).len();
        if scnt > 6 {
            return;
        }
        let tok_ic = (ONE / (scnt.max(1) as i64)).max(ONE >> 3);
        let w = q16_mul(tok_ic, scale_q16);
        if w > 0 {
            raw_esa
                .entry(tok.to_string())
                .and_modify(|cur| *cur = (*cur).max(w))
                .or_insert(w);
        }
    };

    // Direct WordNet gloss tokens (`scale = 1.0`).
    for gt in crate::wordnet::gloss_tokens_of(word).into_iter().take(16) {
        add_esa(gt, ONE);
    }
    // 2nd-order gloss tokens from immediate hypernyms (`scale = 0.75`, capped at 2 parents).
    for hyp in crate::wordnet::upward_hypernyms(word, 1)
        .into_iter()
        .take(2)
    {
        add_esa(hyp, UPWARD_HOP_DECAY_Q16[1]);
        for hgt in crate::wordnet::gloss_tokens_of(hyp).into_iter().take(8) {
            add_esa(hgt, UPWARD_HOP_DECAY_Q16[1]);
        }
    }
    // ConceptNet reciprocal 2-hop explicit concepts (`scale = 0.75`).
    for (cn, sc) in crate::conceptnet::reciprocal_two_hop_neighbors(word, 8) {
        let scale = ((i64::from(sc) * UPWARD_HOP_DECAY_Q16[1]) / 150).clamp(16_384, ONE);
        add_esa(cn, scale);
    }
    // Wikidata CC0 upward container concepts (`scale = 0.75`).
    for cont in crate::wikidata::upward_containers(word, 2)
        .into_iter()
        .take(6)
    {
        for part in cont.split_ascii_whitespace() {
            add_esa(part, UPWARD_HOP_DECAY_Q16[1]);
        }
    }

    // Keep top `ESA_TOP_K` (`24`) highest-weight terms, L1-normalize to `ONE`, sort by key.
    let mut top_esa: Vec<(String, i64)> = raw_esa.into_iter().collect();
    top_esa.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top_esa.truncate(ESA_TOP_K);
    let l1_sum: i64 = top_esa
        .iter()
        .map(|(_, w)| *w)
        .fold(0i64, i64::saturating_add);
    if l1_sum > 0 {
        for (_, w) in &mut top_esa {
            *w = q16_div(*w, l1_sum).max(1);
        }
    }
    top_esa.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    WordSymbolicProfile {
        word: word.to_string(),
        ancestors,
        ic_q16,
        supersense,
        sparse_esa: top_esa,
        upward_4hop,
        derivs,
    }
}

/// `O(K)` sorted merge-join dot-product / overlap over sparse top-24 L1-normalized ESA lists.
pub(super) fn sparse_esa_overlap_q16(a: &[(String, i64)], b: &[(String, i64)]) -> i64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let (mut i, mut j) = (0usize, 0usize);
    let mut shared_mass: i64 = 0;
    let mut shared_cnt: i64 = 0;
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            std::cmp::Ordering::Equal => {
                shared_mass = shared_mass.saturating_add(a[i].1.min(b[j].1));
                shared_cnt += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    if shared_cnt == 0 {
        return 0;
    }
    // Histogram-intersection similarity in `[0, ONE]` with multi-facet reinforcement.
    let mult = if shared_cnt >= 2 {
        ONE + (ONE >> 2)
    } else {
        ONE
    };
    q16_mul(shared_mass.saturating_mul(2), mult).clamp(0, ONE)
}
