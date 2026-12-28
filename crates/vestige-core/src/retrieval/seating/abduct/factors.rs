use super::*;

/// Build a compact deterministic canonical lemma + top-synset byte stream (`<= 512` bytes) for LZ77 NCD matching over WordNet + ConceptNet + Roget.
pub(super) fn build_canonical_synset_stream(atoms: &[String]) -> Vec<u8> {
    let mut bag: BTreeSet<String> = BTreeSet::new();
    for atom in atoms.iter().take(12) {
        bag.insert(atom.clone());
        let st = stem(atom);
        if st.len() >= 3 && !is_closed_wrapper(&st) {
            bag.insert(st);
        }
        for &lem in upward_hypernyms(atom, 1).iter().take(4) {
            if !is_closed_wrapper(lem) {
                bag.insert(lem.to_string());
            }
        }
        for &(lem, w) in full_lexicon_neighbors(atom).iter().take(6) {
            if w >= 85 && !is_closed_wrapper(lem) {
                bag.insert(lem.to_string());
            }
        }
        for &(nbr, w) in reciprocal_two_hop_neighbors(atom, 4).iter() {
            if w >= 90 && !is_closed_wrapper(nbr) {
                bag.insert(nbr.to_string());
            }
        }
        for &(nbr, w) in conceptual_neighbors(atom, 4).iter() {
            if w >= 80 && !is_closed_wrapper(nbr) {
                bag.insert(nbr.to_string());
            }
        }
    }
    let mut out = Vec::with_capacity(MAX_CANON_STREAM_BYTES);
    for w in bag {
        let wb = w.as_bytes();
        if !out.is_empty() {
            if out.len() + 1 + wb.len() > MAX_CANON_STREAM_BYTES {
                break;
            }
            out.push(b' ');
        } else if wb.len() > MAX_CANON_STREAM_BYTES {
            break;
        }
        out.extend_from_slice(wb);
    }
    out
}

#[inline]
pub(super) fn degree_penalized_factor(base_w_q16: i64, degree: usize) -> i64 {
    let deg_pen = ONE + q16_mul(ALPHA_DEG_Q16, log2_q16(degree.max(1) as u32));
    q16_mul(base_w_q16, deg_pen).clamp(ONE / 4, (15 * ONE) / 10)
}

pub(super) fn word_ic_q16(ix: &Index, word: &str) -> i64 {
    let n_turns = (ix.turns.len() as u32).max(2);
    if let Some(id) = ix.vocab.get(word) {
        let df = ix.t_own_stats.df.get(&id).copied().unwrap_or(0);
        return (aspect_ic_q16(df, n_turns) as i64).clamp(ONE / 2, 8 * ONE);
    }
    let st = stem(word);
    if let Some(id) = ix.vocab.get(&crate::retrieval::stem_term(&st)) {
        let df = ix.t_own_stats.df.get(&id).copied().unwrap_or(0);
        return (aspect_ic_q16(df, n_turns) as i64).clamp(ONE / 2, 8 * ONE);
    }
    // Unseen/OOV term has high intrinsic specificity.
    4 * ONE
}

/// `C12-1079` Conditional Unification (`CU`) generic-predicate detector: returns `true` when `word` is a closed wrapper OR has high session DF (`> max(3, ns/2)`) and low corpus IC (`< 2 * ONE`), blocking spurious overmerged proofs without specific support.
pub(super) fn is_cu_generic_predicate(ix: &Index, ns: usize, word: &str, ic_q16: i64) -> bool {
    if is_closed_wrapper(word) {
        return true;
    }
    let s_df_limit = (ns / 2).max(3) as u32;
    if let Some(id) = ix.vocab.get(word) {
        let s_df = ix.s_stats.df.get(&id).copied().unwrap_or(0);
        if s_df > s_df_limit && ic_q16 < 2 * ONE {
            return true;
        }
    }
    let st = stem(word);
    if let Some(id) = ix.vocab.get(&crate::retrieval::stem_term(&st)) {
        let s_df = ix.s_stats.df.get(&id).copied().unwrap_or(0);
        if s_df > s_df_limit && ic_q16 < 2 * ONE {
            return true;
        }
    }
    false
}

/// Expand a word 1 hop over bundled WordNet + ConceptNet + Roget + Wikidata, returning `concept -> degree-penalized backchain factor` in `Q16.16`.
pub(super) fn expand_one_hop_factors(word: &str) -> BTreeMap<String, i64> {
    let mut map: BTreeMap<String, i64> = BTreeMap::new();
    let mut insert_min = |k: &str, fac: i64| {
        if k.len() < 3 || k == word || is_closed_wrapper(k) {
            return;
        }
        let entry = map.entry(k.to_string()).or_insert(i64::MAX);
        if fac < *entry {
            *entry = fac;
        }
    };

    for deriv in derivational_base_stems(word) {
        insert_min(&deriv, W_SYN_DERIV_Q16);
    }

    let wn_nbrs = full_lexicon_neighbors(word);
    let wn_deg = wn_nbrs.len().max(1);
    for &(lem, w) in wn_nbrs.iter().take(20) {
        let base_w = if w >= 95 {
            W_SYN_DERIV_Q16
        } else if w >= 72 {
            W_WN_CORE_Q16
        } else {
            W_RELATED_Q16
        };
        insert_min(lem, degree_penalized_factor(base_w, wn_deg));
    }

    let up_hyp = upward_hypernyms(word, 2);
    let up_deg = up_hyp.len().max(1);
    for &lem in up_hyp.iter().take(12) {
        insert_min(lem, degree_penalized_factor(W_WN_CORE_Q16, up_deg));
    }

    let cn_nbrs = reciprocal_two_hop_neighbors(word, 16);
    let cn_deg = cn_nbrs.len().max(1);
    for &(nbr, w) in &cn_nbrs {
        if w < 70 {
            continue;
        }
        let base_w = if w >= 100 {
            W_CN_DIRECT_Q16
        } else {
            W_RELATED_Q16
        };
        insert_min(nbr, degree_penalized_factor(base_w, cn_deg));
    }

    let rg_nbrs = conceptual_neighbors(word, 20);
    let rg_deg = rg_nbrs.len().max(1);
    for &(nbr, w) in &rg_nbrs {
        if w < 58 {
            continue;
        }
        let base_w = if w >= 80 {
            W_CN_DIRECT_Q16
        } else {
            W_RELATED_Q16
        };
        insert_min(nbr, degree_penalized_factor(base_w, rg_deg));
    }

    let wd_up = upward_containers(word, 2);
    let wd_deg = wd_up.len().max(1);
    for &cont in wd_up.iter().take(6) {
        insert_min(cont, degree_penalized_factor(W_WN_CORE_Q16, wd_deg));
    }

    map
}

pub(super) fn build_query_abduct_specs(ix: &Index, ns: usize, query: &str) -> Vec<QueryAtomSpec> {
    let atoms = extract_substantive_atoms(query);
    let mut specs = Vec::with_capacity(atoms.len().min(12));
    for word in atoms.into_iter().take(12) {
        let ic_q16 = word_ic_q16(ix, &word);
        let cost0_q16 = ic_q16.clamp(ONE, 8 * ONE);
        let cu_generic = is_cu_generic_predicate(ix, ns, &word, ic_q16);
        let fwd_factors = expand_one_hop_factors(&word);

        let mut ip_siblings: BTreeSet<String> = BTreeSet::new();
        for &sib in strict_co_hyponym_siblings(&word).iter().take(24) {
            if !is_closed_wrapper(sib) {
                ip_siblings.insert(sib.to_string());
            }
        }
        for &(sib, w) in lcs_sibling_resonance(&word, 16).iter() {
            if w >= 66 && !is_closed_wrapper(sib) {
                ip_siblings.insert(sib.to_string());
            }
        }

        let stem_word = stem(&word);
        specs.push(QueryAtomSpec {
            word,
            stem_word,
            ic_q16,
            cost0_q16,
            cu_generic,
            fwd_factors,
            ip_siblings,
        });
    }
    specs
}

/// Compute Hobbs Weighted Abduction gain + `C12-1079` `IP` sibling constraint-revision proofs + asymmetric Heyting hypernym/DR implication in `Q16.16`, reusing a per-word reverse cache.
pub(super) fn score_abductive_gain_q16(
    ix: &Index,
    ns: usize,
    q_specs: &[QueryAtomSpec],
    turn_atoms: &[String],
    rev_cache: &mut DetHashMap<String, BTreeMap<String, i64>>,
) -> i64 {
    if q_specs.is_empty() || turn_atoms.is_empty() {
        return 0;
    }

    // Precompute per-turn atom metadata and check whether turn carries any specific support (required to unblock `CU`-generic predicates per C12-1079 Sec.
    let mut t_meta: Vec<(&str, String, i64, bool)> = Vec::with_capacity(turn_atoms.len().min(28));
    for tw in turn_atoms.iter().take(28) {
        let ic = word_ic_q16(ix, tw);
        let generic = is_cu_generic_predicate(ix, ns, tw, ic);
        t_meta.push((tw.as_str(), stem(tw), ic, generic));
    }

    let has_specific_support = q_specs.iter().any(|qs| {
        !qs.cu_generic
            && t_meta.iter().any(|&(tw, ref ts, _, t_gen)| {
                !t_gen
                    && (tw == qs.word
                        || *ts == qs.stem_word
                        || qs.fwd_factors.contains_key(tw)
                        || qs.ip_siblings.contains(tw))
            })
    });

    // Ensure 1-hop reverse expansions for non-generic turn atoms are populated in cache.
    for &(tw, _, _, t_gen) in &t_meta {
        if !t_gen && !rev_cache.contains_key(tw) {
            rev_cache.insert(tw.to_string(), expand_one_hop_factors(tw));
        }
    }

    let mut total_gain: i64 = 0;

    for qs in q_specs {
        let c0 = qs.cost0_q16;
        let mut best_cost = c0;
        let mut best_sib_bonus: i64 = 0;

        for &(tw, ref ts, t_ic, t_gen) in &t_meta {
            // C12-1079 Conditional Unification (CU) guard: generic predicates cannot unify without specific modifier/entity support.
            if (qs.cu_generic || t_gen) && !has_specific_support {
                continue;
            }

            // 1. Exact or stem match: zero proof cost (full c0 gain).
            if tw == qs.word || (ts.len() >= 4 && *ts == qs.stem_word) {
                best_cost = 0;
                continue;
            }

            // 2. Asymmetric Heyting specific=>general hypernym implication (`cello => instrument`).
            if !t_gen && !qs.cu_generic {
                let heyt = heyting_implication_ic_q16(tw, &qs.word);
                if heyt >= 72 {
                    let h_cost = q16_mul(c0, HEYTING_SPEC_FACTOR_Q16);
                    if h_cost < best_cost {
                        best_cost = h_cost;
                    }
                }
            }

            // 3. Direct 1-hop backchain proof `q -> t`.
            if let Some(&fac) = qs.fwd_factors.get(tw) {
                let p_cost = q16_mul(c0, fac);
                if p_cost < best_cost {
                    best_cost = p_cost;
                }
            }

            // 4. Bounded 2-hop meet-in-the-middle proof `q -> m <- t`.
            if !t_gen
                && !qs.fwd_factors.is_empty()
                && let Some(t_rev) = rev_cache.get(tw)
            {
                for (mid, &f_tm) in t_rev {
                    if let Some(&f_qm) = qs.fwd_factors.get(mid) {
                        // Combined multiplicative factor with mild 2-hop attenuation (+0.15).
                        let comb = q16_mul(f_qm, f_tm).saturating_add(0x0000_2666);
                        if comb < ONE {
                            let p_cost = q16_mul(c0, comb);
                            if p_cost < best_cost {
                                best_cost = p_cost;
                            }
                        }
                    }
                }
            }

            // 5. C12-1079 Incompatible Property (IP) WordNet sibling/antonym constraint proof.
            if !t_gen && qs.ic_q16 >= 2 * ONE && qs.ip_siblings.contains(tw) {
                let bonus = q16_mul(GAMMA_SIB_Q16, qs.ic_q16.min(t_ic));
                if bonus > best_sib_bonus {
                    best_sib_bonus = bonus;
                }
            }
        }

        total_gain = total_gain
            .saturating_add((c0 - best_cost).max(0))
            .saturating_add(best_sib_bonus);
    }

    total_gain.min(24 * ONE)
}
