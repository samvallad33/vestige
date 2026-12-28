use super::*;

// DETERMINISTIC FIXED-POINT Q16.16 INTEGER ARITHMETIC

/// Deterministic `Q16.16` multiply using `i128` intermediate precision.
#[inline]
pub(super) fn q16_mul(a: i64, b: i64) -> i64 {
    (((a as i128) * (b as i128)) >> 16) as i64
}

/// Deterministic `Q16.16` divide using `i128` intermediate precision.
#[inline]
pub(super) fn q16_div(a: i64, b: i64) -> i64 {
    if b == 0 {
        return 0;
    }
    (((a as i128) << 16) / (b as i128)) as i64
}

/// Deterministic `log2(x)` in `Q16.16` for `x >= 1` using bit-length + 4-bit mantissa LUT.
#[inline]
pub(super) fn log2_q16(x: u64) -> i64 {
    if x <= 1 {
        return 0;
    }
    let exp = 63 - x.leading_zeros();
    let frac_idx = if exp >= 4 {
        ((x >> (exp - 4)) & 0xF) as usize
    } else {
        ((x << (4 - exp)) & 0xF) as usize
    };
    const MANT_Q16: [i64; 16] = [
        0, 5_731, 11_136, 16_248, 21_098, 25_709, 30_105, 34_305, 38_326, 42_182, 45_887, 49_452,
        52_887, 56_201, 59_403, 62_500,
    ];
    ((exp as i64) << 16) + MANT_Q16[frac_idx]
}

/// Deterministic `ln(x)` in `Q16.16` for `x >= 1`.
#[inline]
pub(super) fn ln_q16(x: u64) -> i64 {
    q16_mul(log2_q16(x), LN2_Q16)
}

/// Deterministic `ln(num / den)` in `Q16.16` for `num >= den > 0` with 8-bit sub-integer shift.
#[inline]
pub(super) fn ln_ratio_q16(num: u64, den: u64) -> i64 {
    if den == 0 || num <= den {
        return 0;
    }
    let diff_log2 = if num < (1u64 << 55) && den < (1u64 << 55) {
        log2_q16(num << 8) - log2_q16(den << 8)
    } else {
        log2_q16(num) - log2_q16(den)
    };
    q16_mul(diff_log2.max(0), LN2_Q16)
}

/// Robertson-Sparck Jones BM25 IDF `ln(1 + (N - df + 0.5) / (df + 0.5))` in `Q16.16`.
#[inline]
pub(super) fn idf_q16(n_docs: u64, df: u32) -> i64 {
    if df == 0 {
        return 0;
    }
    let n = n_docs.max(1);
    let d = df as u64;
    ln_ratio_q16(2 * n + 2, 2 * d + 1).max(0)
}

/// Normalize a query/document surface word into clean lowercase without ever slicing mid-UTF-8.
pub(super) fn clean_word_lower(w: &str) -> String {
    let trimmed = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_');
    trimmed.to_lowercase()
}

/// Normalize and filter a slice of surface words to unique content tokens (order-preserving).
pub(super) fn collect_content_words(words: &[&str], cap: usize) -> Vec<String> {
    let mut out = Vec::with_capacity(words.len().min(cap));
    let mut seen: DetHashSet<String> = DetHashSet::default();
    let stop = stopwords();
    for &raw in words {
        let low = clean_word_lower(raw);
        if low.chars().count() < 3 || stop.contains(low.as_str()) || !is_content(&low) {
            continue;
        }
        if seen.insert(low.clone()) {
            out.push(low);
            if out.len() >= cap {
                break;
            }
        }
    }
    out
}

// 1. HUB-PRUNED BIDIRECTIONAL DISTANCE-DECAY REVERSE DICTIONARY (C16-1263)

/// Estimated reverse-definition back-link fanout for a WordNet token.
pub(super) fn wordnet_rev_backlink_count(tok: &str) -> usize {
    let syn_hits = crate::wordnet::synsets_with_gloss(tok).len();
    let sense_cnt = crate::wordnet::senses(tok).len();
    if syn_hits == 0 && sense_cnt >= 10 {
        return RD_HUB_BACKLINK_CAP + sense_cnt * 16;
    }
    let comp_hits = crate::wordnet::gloss_and_compound_concepts(tok).len();
    let full_hits = crate::wordnet::full_lexicon_neighbors(tok).len();
    syn_hits.saturating_add(comp_hits).saturating_add(full_hits)
}

/// Definition-side Information Content `IC_def(tok)` in `Q16.16` derived from back-link fanout and optional corpus IDF.
pub(super) fn def_ic_q16(ix: &Index, tok: &str, backlinks: usize) -> i64 {
    let lex_ic = (ONE
        - q16_div(
            ln_q16((backlinks as u64).saturating_add(1)),
            LN_WN_MAX_NODES_Q16,
        ))
    .clamp(ONE >> 3, ONE);
    if let Some(vid) = ix.vocab.get(tok) {
        let df = ix.t_own_stats.df.get(&vid).copied().unwrap_or(0);
        if df > 0 {
            let n_docs = (ix.t_own_stats.n as u64).max(ix.turns.len() as u64).max(1);
            let corpus_ic = idf_q16(n_docs, df).clamp(ONE >> 3, ONE * 3);
            return ((lex_ic + corpus_ic) >> 1).clamp(ONE >> 3, ONE * 2);
        }
    }
    lex_ic
}

/// Core Thorat & Choudhari (COLING 2016) hub-pruned bidirectional reverse-dictionary scorer operating on an explicit reverse-gloss map (`query_tok -> defined_headword_ids`), 1-hop forward neighbors (`query_tok -> neighbor_toks`), and per-token back-link counts.
pub(super) fn reverse_dict_expand_core(
    q_tokens: &[u32],
    backlink_counts: &BTreeMap<u32, usize>,
    rev_gloss: &BTreeMap<u32, Vec<u32>>,
    fwd_hop1: &BTreeMap<u32, Vec<u32>>,
    ic_map: &BTreeMap<u32, i64>,
    cfg: RevDictExpandCfg,
) -> Vec<(u32, i64, u32)> {
    let mut acc: BTreeMap<u32, (i64, u32)> = BTreeMap::new();
    let mut hub_tokens: Vec<(usize, u32, i64)> = Vec::new();
    let mut rare_seed_count = 0usize;

    for (qi, &tok) in q_tokens.iter().take(16).enumerate() {
        let bl = backlink_counts
            .get(&tok)
            .copied()
            .unwrap_or_else(|| rev_gloss.get(&tok).map_or(0, Vec::len));
        let ic = ic_map.get(&tok).copied().unwrap_or(ONE).max(ONE >> 3);
        if bl > RD_HUB_BACKLINK_CAP {
            hub_tokens.push((qi, tok, ic));
            continue;
        }
        rare_seed_count += 1;
        let bit = 1u32 << qi;
        if let Some(direct) = rev_gloss.get(&tok) {
            for &hw in direct {
                let e = acc.entry(hw).or_insert((0, 0));
                e.0 = e.0.saturating_add(ic);
                e.1 |= bit;
            }
        }
        if let Some(nbrs) = fwd_hop1.get(&tok) {
            let decay_ic = q16_mul(ic, RD_ALPHA_Q16);
            for &nbr in nbrs {
                let nbl = backlink_counts
                    .get(&nbr)
                    .copied()
                    .unwrap_or_else(|| rev_gloss.get(&nbr).map_or(0, Vec::len));
                if nbl > RD_HUB_BACKLINK_CAP {
                    continue;
                }
                if let Some(rev_n) = rev_gloss.get(&nbr) {
                    for &hw in rev_n {
                        let e = acc.entry(hw).or_insert((0, 0));
                        e.0 = e.0.saturating_add(decay_ic);
                        e.1 |= bit;
                    }
                }
            }
        }
    }

    let eff_min_hits: u32 = cfg
        .min_hits
        .min(if rare_seed_count >= 2 { 2 } else { 1 })
        .max(1);

    // Dual-tier hub verifier bonus: >256-backlink hubs never seed candidates, they only verify candidates already conjunctively reached by >= eff_min_hits rare seeds.
    for &(qi, hub_tok, ic_hub) in &hub_tokens {
        let Some(rev_h) = rev_gloss.get(&hub_tok) else {
            continue;
        };
        let bonus = (ic_hub >> 2).max(1);
        let bit = 1u32 << qi;
        for &hw in rev_h {
            if let Some(entry) = acc.get_mut(&hw)
                && entry.1.count_ones() >= eff_min_hits
            {
                entry.0 = entry.0.saturating_add(bonus);
                entry.1 |= bit;
            }
        }
    }

    let mut out: Vec<(u32, i64, u32)> = acc
        .into_iter()
        .filter_map(|(hw, (sc, mask))| {
            let hits = mask.count_ones();
            if hits < eff_min_hits {
                return None;
            }
            let mult_q16 = ONE + RD_LAMBDA_Q16 * i64::from((hits - 1).min(4));
            let sim_rd = q16_mul(sc, mult_q16);
            (sim_rd > 0).then_some((hw, sim_rd, mask))
        })
        .collect();
    out.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.truncate(cfg.top_k);
    out
}

/// Resolve top-8 canonical corpus-attested headwords `(vocab_id, Sim_RD_q16)` for a definitional or circumlocution query via hub-pruned bidirectional reverse-dictionary expansion over WordNet 3.1 (`synsets_with_gloss`, `gloss_tokens_of`, `upward_hypernyms`, `full_lexicon_neighbors`, `gloss_and_compound_concepts`).
pub(in crate::retrieval) fn reverse_dict_headwords(
    ix: &Index,
    q_words: &[&str],
) -> Vec<(u32, i64)> {
    let clean_q = collect_content_words(q_words, 16);
    if clean_q.is_empty() || ix.turns.is_empty() {
        return Vec::new();
    }
    let q_set: DetHashSet<&str> = clean_q.iter().map(String::as_str).collect();
    let max_head_df = ((ix.turns.len() * 25) / 100).max(8) as u32;

    let mut vid_acc: BTreeMap<u32, (i64, u32)> = BTreeMap::new();
    let mut hub_words: Vec<(usize, &str, i64)> = Vec::new();
    let mut rare_seed_count = 0usize;

    // Build explicit query-local reverse-gloss tables for `reverse_dict_expand_core`.
    let mut tok_ids: BTreeMap<String, u32> = BTreeMap::new();
    let mut q_tok_ids: Vec<u32> = Vec::with_capacity(clean_q.len());
    let mut backlink_counts: BTreeMap<u32, usize> = BTreeMap::new();
    let mut rev_gloss: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut fwd_hop1: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut ic_map: BTreeMap<u32, i64> = BTreeMap::new();

    let intern_rd_tok = |word: &str, map: &mut BTreeMap<String, u32>| -> u32 {
        if let Some(&id) = map.get(word) {
            return id;
        }
        let id = map.len() as u32;
        map.insert(word.to_string(), id);
        id
    };

    let add_vid = |word: &str, weight_q16: i64, bit: u32, acc: &mut BTreeMap<u32, (i64, u32)>| {
        if weight_q16 <= 0 || word.len() < 3 || q_set.contains(word) || !is_content(word) {
            return;
        }
        if let Some(vid) = ix.vocab.get(word) {
            let df = ix.t_own_stats.df.get(&vid).copied().unwrap_or(0);
            if (1..=max_head_df).contains(&df) {
                let e = acc.entry(vid).or_insert((0, 0));
                e.0 = e.0.saturating_add(weight_q16);
                e.1 |= bit;
            }
        }
    };

    for (qi, qw) in clean_q.iter().enumerate() {
        let tid = intern_rd_tok(qw, &mut tok_ids);
        q_tok_ids.push(tid);
        let bl = wordnet_rev_backlink_count(qw);
        let ic = def_ic_q16(ix, qw, bl);
        backlink_counts.insert(tid, bl);
        ic_map.insert(tid, ic);
        let direct_syns = crate::wordnet::synsets_with_gloss(qw);
        if !direct_syns.is_empty() {
            rev_gloss.insert(tid, direct_syns.to_vec());
        }

        if bl > RD_HUB_BACKLINK_CAP {
            hub_words.push((qi, qw.as_str(), ic));
            continue;
        }
        rare_seed_count += 1;
        let bit = 1u32 << qi;

        // 1. Direct reverse-gloss mono-headwords & compound concepts, verified by `gloss_tokens_of`.
        for cand in crate::wordnet::gloss_and_compound_concepts(qw)
            .into_iter()
            .take(40)
        {
            if q_set.contains(cand) || cand.len() < 3 {
                continue;
            }
            let direct_def = crate::wordnet::gloss_tokens_of(cand).contains(&qw.as_str());
            let w = if direct_def {
                ic
            } else {
                q16_mul(ic, RD_ALPHA_Q16)
            };
            add_vid(cand, w, bit, &mut vid_acc);
        }

        // 2. Bipartite gloss-hypernym & LCS sibling bridge (1-hop decayed).
        let hop1_w = q16_mul(ic, RD_ALPHA_Q16);
        for (cand, _) in crate::wordnet::dual_gloss_hypernym_bridge(qw, 10) {
            add_vid(cand, hop1_w, bit, &mut vid_acc);
        }
        for (cand, _) in crate::wordnet::lcs_sibling_resonance(qw, 10) {
            add_vid(cand, hop1_w, bit, &mut vid_acc);
        }

        // 3. 1-hop forward neighbors (`upward_hypernyms` + `full_lexicon_neighbors`) -> reverse gloss.
        let mut hop1_nbrs: Vec<&'static str> = Vec::with_capacity(14);
        for hyp in crate::wordnet::upward_hypernyms(qw, 1).into_iter().take(6) {
            if !hop1_nbrs.contains(&hyp) {
                hop1_nbrs.push(hyp);
            }
        }
        for (nbr, rel_w) in crate::wordnet::full_lexicon_neighbors(qw)
            .into_iter()
            .take(10)
        {
            if rel_w >= 72 && !hop1_nbrs.contains(&nbr) {
                hop1_nbrs.push(nbr);
            }
        }
        let mut nbr_ids: Vec<u32> = Vec::with_capacity(hop1_nbrs.len());
        for nbr in hop1_nbrs {
            add_vid(nbr, hop1_w, bit, &mut vid_acc);
            let nid = intern_rd_tok(nbr, &mut tok_ids);
            nbr_ids.push(nid);
            backlink_counts
                .entry(nid)
                .or_insert_with(|| wordnet_rev_backlink_count(nbr));
            rev_gloss.entry(nid).or_insert_with(|| {
                crate::wordnet::synsets_with_gloss(nbr)
                    .iter()
                    .take(24)
                    .copied()
                    .collect()
            });
        }
        fwd_hop1.insert(tid, nbr_ids);
    }

    // Run hub-pruned bidirectional synset expansion and resolve synsets to corpus headwords via KITE.
    let ranked_syns = reverse_dict_expand_core(
        &q_tok_ids,
        &backlink_counts,
        &rev_gloss,
        &fwd_hop1,
        &ic_map,
        RevDictExpandCfg {
            min_hits: 1,
            top_k: 28,
        },
    );
    let min_hits: u32 = if rare_seed_count >= 2 { 2 } else { 1 };

    if !ranked_syns.is_empty() {
        let kite = ix.kite_index();
        for &(w_syn, syn_sc, syn_mask) in &ranked_syns {
            let Some(postings) = kite.synset_postings.get(&w_syn) else {
                continue;
            };
            let mut resolved_for_syn: DetHashSet<u32> = DetHashSet::default();
            for &(ti, _) in postings.iter().take(10) {
                let tr = &ix.turns[ti];
                for &cid in &tr.content {
                    if !resolved_for_syn.insert(cid) {
                        continue;
                    }
                    let df = ix.t_own_stats.df.get(&cid).copied().unwrap_or(0);
                    if !(1..=max_head_df).contains(&df) {
                        continue;
                    }
                    let Some(name) = ix.vocab.names.get(cid as usize) else {
                        continue;
                    };
                    if name.starts_with('\u{1}') || name.len() < 3 || q_set.contains(name.as_str())
                    {
                        continue;
                    }
                    if crate::wordnet::senses(name).contains(&w_syn) {
                        let e = vid_acc.entry(cid).or_insert((0, 0));
                        e.0 = e.0.saturating_add(syn_sc);
                        e.1 |= syn_mask;
                    }
                }
            }
        }
    }

    // Dual-tier hub verifier bonus (Thorat & Choudhari 2016): Hubs (>256 backlinks) NEVER create candidates, only verify conjunctively reached ones.
    if !hub_words.is_empty() {
        for (&vid, entry) in &mut vid_acc {
            if entry.1.count_ones() < min_hits {
                continue;
            }
            let Some(cand_word) = ix.vocab.names.get(vid as usize) else {
                continue;
            };
            let cand_gloss = crate::wordnet::gloss_tokens_of(cand_word);
            let cand_senses = crate::wordnet::senses(cand_word);
            for &(qi, h_tok, ic_h) in &hub_words {
                let verified = cand_gloss.contains(&h_tok)
                    || crate::wordnet::synsets_with_gloss(h_tok)
                        .iter()
                        .any(|s| cand_senses.contains(s));
                if verified {
                    entry.0 = entry.0.saturating_add((ic_h >> 2).max(1));
                    entry.1 |= 1u32 << qi;
                }
            }
        }
    }

    // Clause-conjunction filter & `Sim_RD(Q, w)` multiplier.
    let mut out: Vec<(u32, i64)> = vid_acc
        .into_iter()
        .filter_map(|(vid, (sc, mask))| {
            let hits = mask.count_ones();
            if hits < min_hits {
                return None;
            }
            let mult_q16 = ONE + RD_LAMBDA_Q16 * i64::from((hits - 1).min(4));
            let sim_rd = q16_mul(sc, mult_q16);
            (sim_rd > 0).then_some((vid, sim_rd))
        })
        .collect();
    out.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.truncate(RD_TOP_K);
    out
}
