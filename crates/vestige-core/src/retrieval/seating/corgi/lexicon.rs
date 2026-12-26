use super::*;

/// Generate candidate base lemmas (UTF-8 safe) for offline WordNet/Roget/ConceptNet lookup.
pub(super) fn lemma_variants(word: &str) -> Vec<String> {
    let low = word.to_lowercase();
    let mut out = Vec::with_capacity(4);
    if low.is_empty() {
        return out;
    }
    out.push(low.clone());
    // Strip trailing ASCII digits from versioned stems (e.g. `html5` -> `html`).
    let alpha_base = low.trim_end_matches(|c: char| c.is_ascii_digit());
    if alpha_base.len() >= 3 && alpha_base.len() < low.len() && !out.iter().any(|x| x == alpha_base)
    {
        out.push(alpha_base.to_string());
    }
    for &(suf, rep) in MORPH_SUFFIXES {
        if let Some(base) = low.strip_suffix(suf)
            && base.chars().count() >= 3
        {
            let cand = if rep.is_empty() {
                base.to_string()
            } else {
                format!("{base}{rep}")
            };
            if !out.contains(&cand) {
                out.push(cand);
            }
        }
    }
    let st = stem(&low);
    if st.chars().count() >= 3 && !out.contains(&st) {
        out.push(st);
    }
    out
}

/// Corpus-free intrinsic WordNet 3.1 Information Content from synset descendant count: `IC_int(c) = (1 - log2(h(c)) / log2(N_max)) * ONE` in `[0, ONE]`.
#[inline]
pub(super) fn intrinsic_ic_from_desc(desc_count: u32) -> i64 {
    let max_log = log2_u64_q16(WN_MAX_NOUN_SYNSETS) as i64;
    if max_log <= 0 {
        return ONE;
    }
    let d_log = log2_u64_q16((desc_count.max(1)) as u64) as i64;
    ONE.saturating_sub(qdiv(d_log, max_log)).clamp(0, ONE)
}

/// Corpus-free intrinsic IC of a surface word in `Q16.16`, derived purely from WordNet descendant counts (zero domain lists).
pub(super) fn word_intrinsic_ic_q16(word: &str) -> i64 {
    for cand in lemma_variants(word) {
        let own = crate::wordnet::specific_ancestor_synsets(&cand, 0, u32::MAX);
        if !own.is_empty() {
            let med_dc = own[own.len() / 2].1 as u64;
            let max_dc = own[own.len() - 1].1 as u64;
            let eff_dc = ((med_dc + max_dc.saturating_mul(2)) / 3)
                .max(1)
                .min(u32::MAX as u64) as u32;
            let mut ic = intrinsic_ic_from_desc(eff_dc);
            if is_pref_framing_word(&cand) {
                ic = ic.min(20_480);
            }
            return ic;
        }
    }
    if is_pref_framing_word(word) {
        16_384
    } else {
        52_428
    }
}

/// True when `word` belongs to a WordNet hypernym lineage containing any of `targets`.
pub(super) fn has_wn_hypernym_in(word: &str, targets: &[&str], max_hops: usize) -> bool {
    for cand in lemma_variants(word).into_iter().take(3) {
        if targets.contains(&cand.as_str()) {
            return true;
        }
        let up = crate::wordnet::upward_hypernyms(&cand, max_hops);
        if up.iter().any(|h| targets.contains(h)) {
            return true;
        }
    }
    false
}

/// UTF-8 safe exact / morphological / typo bridge score between two tokens in `Q16.16`.
pub(super) fn exact_or_morph_alpha_q16(a: &str, b: &str) -> i64 {
    if a == b {
        return ONE;
    }
    let a_base = a.trim_end_matches(|c: char| c.is_ascii_digit());
    let b_base = b.trim_end_matches(|c: char| c.is_ascii_digit());
    if a_base.len() >= 3 && b_base.len() >= 3 && a_base == b_base {
        return 62_259; // 0.95
    }
    let sa = stem(a);
    let sb = stem(b);
    if sa.chars().count() >= 4 && sa == sb {
        return 60_620; // 0.925
    }
    if a.is_ascii() && b.is_ascii() && damerau_levenshtein_le_1(a, b) {
        return 57_344; // 0.875
    }
    if a.is_ascii()
        && b.is_ascii()
        && a.len() >= 5
        && b.len() >= 5
        && a.as_bytes()[..5] == b.as_bytes()[..5]
        && a.len().abs_diff(b.len()) <= 6
    {
        return 55_705; // 0.85
    }
    0
}

impl QueryBridgeCache {
    pub(super) fn build(query_text: &str, extra_focus_words: &[&str]) -> Self {
        let low = query_text.to_lowercase();
        let raw = raw_tokens(&low);
        let q_has_exclusion = raw.iter().any(|w| {
            matches!(
                w.as_str(),
                "without" | "never" | "not" | "no" | "except" | "excluding" | "neither"
            )
        });
        let mut q_words: Vec<String> = Vec::new();
        for w in raw {
            if is_content(&w) && !q_words.contains(&w) {
                q_words.push(w);
                if q_words.len() >= 28 {
                    break;
                }
            }
        }
        for &fw in extra_focus_words {
            if !q_words.iter().any(|w| w == fw) && q_words.len() < 32 {
                q_words.push(fw.to_string());
            }
        }
        Self::from_words(q_words, q_has_exclusion)
    }

    pub(super) fn from_words(q_words: Vec<String>, q_has_exclusion: bool) -> Self {
        let n = q_words.len().min(32);
        let q_words: Vec<String> = q_words.into_iter().take(n).collect();
        let mut q_wn_anc = Vec::with_capacity(n);
        let mut q_wn_nbrs = Vec::with_capacity(n);
        let mut q_wn_up = Vec::with_capacity(n);
        let mut q_roget = Vec::with_capacity(n);
        let mut q_cn = Vec::with_capacity(n);
        let mut q_wd = Vec::with_capacity(n);
        let mut gloss_synset_qmask: BTreeMap<u32, u64> = BTreeMap::new();
        let mut dual_gloss_lemma_qmask: BTreeMap<&'static str, u64> = BTreeMap::new();

        for (qi, qw) in q_words.iter().enumerate() {
            let bit = 1u64 << qi;
            let variants = lemma_variants(qw);

            let mut anc: Vec<(u32, u32)> = Vec::new();
            for v in variants.iter().take(2) {
                for pair in crate::wordnet::specific_ancestor_synsets(v, 4, 2_000) {
                    if !anc.iter().any(|&(s, _)| s == pair.0) {
                        anc.push(pair);
                    }
                }
            }
            anc.sort_unstable_by_key(|&(s, dc)| (dc, s));
            q_wn_anc.push(anc);

            let mut nbrs: Vec<(&'static str, u16)> = Vec::new();
            for v in variants.iter().take(2) {
                for (lem, w) in crate::wordnet::full_lexicon_neighbors(v)
                    .into_iter()
                    .take(24)
                {
                    if let Some(cur) = nbrs.iter_mut().find(|(l, _)| *l == lem) {
                        cur.1 = cur.1.max(w);
                    } else {
                        nbrs.push((lem, w));
                    }
                }
            }
            q_wn_nbrs.push(nbrs);

            let mut up: Vec<&'static str> = Vec::new();
            for v in variants.iter().take(2) {
                for u in crate::wordnet::upward_hypernyms(v, 2) {
                    if !up.contains(&u) {
                        up.push(u);
                    }
                }
                for p in crate::wordnet::typed_part_and_isa_parents(v) {
                    if !up.contains(&p) {
                        up.push(p);
                    }
                }
            }
            q_wn_up.push(up);

            q_roget.push(Vec::new());
            q_cn.push(Vec::new());
            q_wd.push(Vec::new());

            for v in variants.iter().take(3) {
                for &syn in crate::wordnet::synsets_with_gloss(v) {
                    *gloss_synset_qmask.entry(syn).or_insert(0) |= bit;
                }
            }
            for (lem, _) in crate::wordnet::dual_gloss_hypernym_bridge(qw, 16) {
                *dual_gloss_lemma_qmask.entry(lem).or_insert(0) |= bit;
            }
        }

        Self {
            q_words,
            q_has_exclusion,
            q_wn_anc,
            q_wn_nbrs,
            q_wn_up,
            q_roget,
            q_cn,
            q_wd,
            gloss_synset_qmask,
            dual_gloss_lemma_qmask,
        }
    }

    /// Channels 1–3 pairwise bridge score `alpha(q_idx, slot)` in `[0, ONE]`.
    pub(super) fn pair_alpha_q16(
        &self,
        q_idx: usize,
        slot: &str,
        require_specific_target: bool,
    ) -> i64 {
        let qw = &self.q_words[q_idx];
        // Channel 1: Exact / Morphological / Typo.
        let ch1 = exact_or_morph_alpha_q16(qw, slot);
        if ch1 >= ONE {
            return ONE;
        }
        if require_specific_target && ch1 == 0 && word_intrinsic_ic_q16(slot) < GENERIC_IC_FLOOR {
            return 0;
        }

        let slot_vars = lemma_variants(slot);
        let mut best = ch1;

        // Channel 2: WordNet 3.1 Heyting implication + Lin-LCS intrinsic IC + 4-POS derivation/hypernym.
        for sv in slot_vars.iter().take(3) {
            let h_fwd = crate::wordnet::heyting_implication_ic_q16(qw, sv);
            if h_fwd >= 68 {
                let sc = ((h_fwd as i64) * ONE) / 100;
                if sc > best {
                    best = sc;
                }
            }
            let h_rev = crate::wordnet::heyting_implication_ic_q16(sv, qw);
            if h_rev >= 96 {
                let sc = ((h_rev as i64) * ONE) / 100;
                if sc > best {
                    best = sc;
                }
            } else if h_rev >= 68 && !require_specific_target {
                let sc = qmul(((h_rev as i64) * ONE) / 100, KG_HOP_DECAY);
                if sc > best {
                    best = sc;
                }
            }
        }

        // Lin (1998) LCS similarity over intrinsic WordNet IC (`dc <= 1_200` guards against generic roots).
        let q_anc = &self.q_wn_anc[q_idx];
        if !q_anc.is_empty() {
            let mut s_anc: Vec<(u32, u32)> = Vec::new();
            for sv in slot_vars.iter().take(2) {
                for pair in crate::wordnet::specific_ancestor_synsets(sv, 4, 2_000) {
                    if !s_anc.iter().any(|&(s, _)| s == pair.0) {
                        s_anc.push(pair);
                    }
                }
            }
            s_anc.sort_unstable_by_key(|&(s, dc)| (dc, s));
            if !s_anc.is_empty() {
                let ic_q = intrinsic_ic_from_desc(q_anc[0].1);
                let ic_s = intrinsic_ic_from_desc(s_anc[0].1);
                let mut best_lcs_dc: Option<u32> = None;
                for &(qs, qdc) in q_anc {
                    if qdc > 1_200 {
                        continue;
                    }
                    if s_anc.iter().any(|&(ss, _)| ss == qs)
                        && best_lcs_dc.is_none_or(|cur| qdc < cur)
                    {
                        best_lcs_dc = Some(qdc);
                    }
                }
                if let Some(lcs_dc) = best_lcs_dc {
                    let ic_lcs = intrinsic_ic_from_desc(lcs_dc);
                    if ic_lcs >= GENERIC_IC_FLOOR {
                        let denom = ic_q.saturating_add(ic_s).max(1);
                        let lin = qdiv(ic_lcs.saturating_mul(2), denom).clamp(0, ONE);
                        if lin >= 29_491 && lin > best {
                            best = lin;
                        }
                    }
                }
            }
        }

        // WordNet 4-POS full neighbors (synonyms, derivations, pertainyms, hypernyms).
        for &(nb, w) in &self.q_wn_nbrs[q_idx] {
            if w < 72 {
                continue;
            }
            if slot_vars
                .iter()
                .any(|sv| exact_or_morph_alpha_q16(nb, sv) >= 57_344)
            {
                let sc = qmul(((w as i64) * ONE) / 100, 57_344);
                if sc > best {
                    best = sc;
                }
            }
        }

        // Typed upward hypernyms & part/is-a parents (including multi-word constituents).
        for &up in &self.q_wn_up[q_idx] {
            let hit = slot_vars.iter().any(|sv| {
                exact_or_morph_alpha_q16(up, sv) >= 57_344
                    || (up.contains(' ')
                        && up
                            .split_ascii_whitespace()
                            .any(|p| p.len() >= 3 && exact_or_morph_alpha_q16(p, sv) >= 57_344))
            });
            if hit && 52_428 > best {
                best = 52_428;
            }
        }

        // Channel 3: Roget narrow category + ConceptNet reciprocal + Wikidata upward containers.
        for &(rn, rw) in &self.q_roget[q_idx] {
            if rw < 52 {
                continue;
            }
            if slot_vars
                .iter()
                .any(|sv| exact_or_morph_alpha_q16(rn, sv) >= 57_344)
            {
                let sc = if rw >= 66 {
                    (((rw as i64).min(92) * 49_152) / 92).max(42_598)
                } else {
                    42_598
                };
                if sc > best {
                    best = sc;
                }
            }
        }
        for &(cn, cw) in &self.q_cn[q_idx] {
            if slot_vars
                .iter()
                .any(|sv| exact_or_morph_alpha_q16(cn, sv) >= 57_344)
            {
                let sc = if cw >= 100 { 45_875 } else { 39_321 };
                if sc > best {
                    best = sc;
                }
            }
        }
        for &wd in &self.q_wd[q_idx] {
            let hit = slot_vars.iter().any(|sv| {
                exact_or_morph_alpha_q16(wd, sv) >= 57_344
                    || (wd.contains(' ')
                        && wd
                            .split_ascii_whitespace()
                            .any(|p| p.len() >= 3 && exact_or_morph_alpha_q16(p, sv) >= 57_344))
            });
            if hit {
                let sc = qmul(ONE, KG_HOP_DECAY);
                if sc > best {
                    best = sc;
                }
            }
        }

        best.clamp(0, ONE)
    }

    /// Channel 4: Dual-Witness WordNet Gloss Bridge.
    pub(super) fn dual_witness_gloss_q16(&self, slot: &str) -> (i64, u64) {
        if self.q_words.len() < 2 {
            return (0, 0);
        }
        let slot_vars = lemma_variants(slot);
        let mut best: i64 = 0;
        let mut best_mask: u64 = 0;

        // Path A: Direct gloss tokens of `slot` (unioning top 2 inflectional variants).
        let mut slot_gloss_toks: Vec<&'static str> = Vec::new();
        for sv in slot_vars.iter().take(2) {
            for gt in crate::wordnet::gloss_tokens_of(sv) {
                if !slot_gloss_toks.contains(&gt) {
                    slot_gloss_toks.push(gt);
                }
            }
        }
        if !slot_gloss_toks.is_empty() {
            let mut own_mask: u64 = 0;
            for (qi, qw) in self.q_words.iter().enumerate() {
                if slot_gloss_toks
                    .iter()
                    .any(|&gt| exact_or_morph_alpha_q16(qw, gt) >= 57_344)
                {
                    own_mask |= 1u64 << qi;
                }
            }
            if own_mask.count_ones() >= 2 {
                best = ALPHA_GLOSS_DIRECT;
                best_mask = own_mask;
            }
        }

        // Path B: Shared synset dual-witness via `synsets_with_gloss`.
        for sv in slot_vars.iter().take(2) {
            for &syn in crate::wordnet::senses(sv) {
                if let Some(&qmask) = self.gloss_synset_qmask.get(&syn)
                    && qmask.count_ones() >= 2
                    && ALPHA_GLOSS_DIRECT > best
                {
                    best = ALPHA_GLOSS_DIRECT;
                    best_mask = qmask;
                }
            }
            for (syn, _) in crate::wordnet::specific_ancestor_synsets(sv, 2, 1_500) {
                if let Some(&qmask) = self.gloss_synset_qmask.get(&syn)
                    && qmask.count_ones() >= 2
                    && ALPHA_GLOSS_ANCESTOR > best
                {
                    best = ALPHA_GLOSS_ANCESTOR;
                    best_mask = qmask;
                }
            }
        }

        // Path C: Dual-gloss hypernym bridge consensus across `>= 2` distinct query words.
        for (&lem, &qmask) in &self.dual_gloss_lemma_qmask {
            if qmask.count_ones() >= 2
                && slot_vars
                    .iter()
                    .any(|sv| exact_or_morph_alpha_q16(lem, sv) >= 57_344)
                && ALPHA_GLOSS_ANCESTOR > best
            {
                best = ALPHA_GLOSS_ANCESTOR;
                best_mask = qmask;
            }
        }

        if best > 0 && self.q_has_exclusion {
            best = (best + ALPHA_GLOSS_NEG_BONUS).min(ALPHA_GLOSS_CAP);
        }
        (best, best_mask)
    }
}
