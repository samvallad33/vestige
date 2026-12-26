use super::*;

/// Pairwise taxonomic + derivational + 4-hop upward + `supersense_mask` compatibility score.
pub(super) fn pair_symbolic_similarity_q16(
    q_prof: &WordSymbolicProfile,
    d_prof: &WordSymbolicProfile,
) -> i64 {
    if q_prof.word == d_prof.word {
        return ONE;
    }

    // 1. Lin taxonomic similarity via Seco/Sanchez intrinsic IC (automatically 0 at root hubs).
    let lin = lin_similarity_q16(
        &q_prof.ancestors,
        q_prof.ic_q16,
        &d_prof.ancestors,
        d_prof.ic_q16,
    );

    // 2. Sparse top-24 2nd-order gloss/ESA intersection.
    let esa = sparse_esa_overlap_q16(&q_prof.sparse_esa, &d_prof.sparse_esa);

    // 3. Asymmetric 4-hop upward closure (`turn_word => query_word` concrete->abstract!) + Heyting implication + derivational morphology bridge.
    let mut upward_sim: i64 = 0;
    if let Some(&w_up) = d_prof.upward_4hop.get(&q_prof.word) {
        upward_sim = upward_sim.max(w_up);
    }
    if let Some(&w_down) = q_prof.upward_4hop.get(&d_prof.word) {
        // Inverse direction (query more specific than turn) is attenuated by 0.625.
        upward_sim = upward_sim.max(q16_mul(w_down, 40_960));
    }
    // Check shared specific upward concept (`Vivaldi -> composer <- Bach/Mozart`).
    if upward_sim < UPWARD_HOP_DECAY_Q16[2] {
        for (c, &wq) in &q_prof.upward_4hop {
            if let Some(&wd) = d_prof.upward_4hop.get(c)
                && crate::wordnet::senses(c).len() <= 5
            {
                let meet = q16_mul(wq.min(wd), 49_152);
                upward_sim = upward_sim.max(meet);
            }
        }
    }
    let heyt = crate::wordnet::heyting_implication_ic_q16(&d_prof.word, &q_prof.word);
    if heyt >= 68 {
        let heyt_q16 = (i64::from(heyt) * ONE) / 100;
        upward_sim = upward_sim.max(heyt_q16);
    }
    // Derivational morphology match (`bake <-> bakery`, `educate <-> educational`, `unhappy <-> happy`).
    let deriv_match = q_prof
        .derivs
        .iter()
        .any(|dq| dq == &d_prof.word || d_prof.derivs.iter().any(|dd| dd == dq))
        || d_prof.derivs.iter().any(|dd| dd == &q_prof.word);
    if deriv_match {
        upward_sim = upward_sim.max(55_706); // 0.85
    }

    let mut best = lin.max(esa).max(upward_sim);
    if best == 0 {
        return 0;
    }

    // 4. WordNet `supersense_mask` selectional compatibility check: Boost compatible semantic classes (+12.5%); dampen disjoint narrow-sense noise (*0.75).
    if q_prof.supersense != 0 && d_prof.supersense != 0 {
        if (q_prof.supersense & d_prof.supersense) != 0 {
            best = best.saturating_add(best >> 3).min(ONE);
        } else if !deriv_match
            && heyt < 68
            && crate::wordnet::senses(&q_prof.word).len() <= 2
            && crate::wordnet::senses(&d_prof.word).len() <= 2
        {
            best = (best * 3) >> 2;
        }
    }

    best.clamp(0, ONE)
}

/// Build the local 2-hop Harmonic Laplacian subgraph (`<= 160` nodes) bridging query profiles `S_Q` and turn profiles `S_D`, then return equilibrium mean voltage in `Q16.16`.
pub(super) fn local_harmonic_bridge_q16(
    q_profs: &[&WordSymbolicProfile],
    d_profs: &[&WordSymbolicProfile],
) -> i64 {
    if q_profs.is_empty() || d_profs.is_empty() {
        return 0;
    }
    let mut node_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut node_deg: Vec<u32> = Vec::with_capacity(HARMONIC_MAX_NODES);

    let intern = |w: &str,
                  est_deg: u32,
                  idx_map: &mut BTreeMap<String, usize>,
                  deg_vec: &mut Vec<u32>|
     -> Option<usize> {
        if est_deg > PPR_HUB_SINK_DEG {
            return None;
        }
        if let Some(&id) = idx_map.get(w) {
            if est_deg > deg_vec[id] {
                deg_vec[id] = est_deg;
            }
            return Some(id);
        }
        if deg_vec.len() >= HARMONIC_MAX_NODES {
            return None;
        }
        let id = deg_vec.len();
        idx_map.insert(w.to_string(), id);
        deg_vec.push(est_deg.max(1));
        Some(id)
    };

    let mut q_sources: Vec<(usize, i64)> = Vec::new();
    let mut d_targets: Vec<usize> = Vec::new();

    for qp in q_profs.iter().take(10) {
        let deg = estimate_lexicon_degree(&qp.word).min(PPR_HUB_SINK_DEG);
        if let Some(id) = intern(&qp.word, deg, &mut node_idx, &mut node_deg)
            && !q_sources.iter().any(|&(x, _)| x == id)
        {
            q_sources.push((id, ONE));
        }
    }
    for dp in d_profs.iter().take(12) {
        let deg = estimate_lexicon_degree(&dp.word).min(PPR_HUB_SINK_DEG);
        if let Some(id) = intern(&dp.word, deg, &mut node_idx, &mut node_deg)
            && !d_targets.contains(&id)
        {
            d_targets.push(id);
        }
    }
    if q_sources.is_empty() || d_targets.is_empty() {
        return 0;
    }

    // Collect intermediate 1-hop bridge concepts shared or adjacent to `S_Q` and `S_D`.
    let mut raw_edges: Vec<(usize, usize, i64)> = Vec::new();

    // Direct pairwise symbolic conductances between `S_Q` and `S_D`.
    for qp in q_profs.iter().take(10) {
        let Some(&qid) = node_idx.get(&qp.word) else {
            continue;
        };
        for dp in d_profs.iter().take(12) {
            let Some(&did) = node_idx.get(&dp.word) else {
                continue;
            };
            if qid == did {
                continue;
            }
            let sim = pair_symbolic_similarity_q16(qp, dp);
            if sim >= 12_288 {
                let ic_scale = ((qp.ic_q16 + dp.ic_q16) >> 1).max(ONE >> 2);
                raw_edges.push((qid, did, q16_mul(sim, ic_scale)));
            }
        }
    }

    // 2-hop intermediate bridge nodes from `upward_4hop` and `sparse_esa` of `S_Q` & `S_D`.
    for qp in q_profs.iter().take(8) {
        let Some(&qid) = node_idx.get(&qp.word) else {
            continue;
        };
        for (c, &w_up) in qp.upward_4hop.iter().take(8) {
            if c == &qp.word {
                continue;
            }
            let deg = estimate_lexicon_degree(c);
            if let Some(cid) = intern(c, deg, &mut node_idx, &mut node_deg) {
                raw_edges.push((qid, cid, q16_mul(w_up, qp.ic_q16)));
            }
        }
        for (g, w_g) in qp.sparse_esa.iter().take(6) {
            let deg = estimate_lexicon_degree(g);
            if let Some(gid) = intern(g, deg, &mut node_idx, &mut node_deg) {
                raw_edges.push((
                    qid,
                    gid,
                    q16_mul((*w_g).saturating_mul(4).min(ONE), qp.ic_q16),
                ));
            }
        }
    }
    for dp in d_profs.iter().take(10) {
        let Some(&did) = node_idx.get(&dp.word) else {
            continue;
        };
        for (c, &w_up) in dp.upward_4hop.iter().take(8) {
            if c == &dp.word {
                continue;
            }
            if let Some(&cid) = node_idx.get(c) {
                raw_edges.push((did, cid, q16_mul(w_up, dp.ic_q16)));
            }
        }
        for (g, w_g) in dp.sparse_esa.iter().take(6) {
            if let Some(&gid) = node_idx.get(g) {
                raw_edges.push((
                    did,
                    gid,
                    q16_mul((*w_g).saturating_mul(4).min(ONE), dp.ic_q16),
                ));
            }
        }
    }

    let mut sub = HarmonicSubgraph::new(node_deg.len());
    for (u, v, w_raw) in raw_edges {
        if u == v || w_raw <= 0 {
            continue;
        }
        let geom = isqrt_u64((node_deg[u] as u64).saturating_mul(node_deg[v] as u64)).max(1) as i64;
        let scaled = ((w_raw as i128 * 4) / (geom as i128)) as i64;
        if scaled > 0 {
            sub.add_undirected_edge(u, v, scaled.min(ONE));
        }
    }

    harmonic_affinity_q16(&sub, &q_sources, &d_targets, HARMONIC_GAMMA_Q16)
}

/// Compute BMA (Seco/Sanchez IC + Lin + Sparse Top-24 ESA + 4-hop Upward + Derivational) fused with optional Harmonic Laplacian Voltage Relaxation in pure `Q16.16`.
pub(super) fn score_profiles_bma_q16(
    q_profs: &[&WordSymbolicProfile],
    d_profs: &[&WordSymbolicProfile],
) -> i64 {
    if q_profs.is_empty() || d_profs.is_empty() {
        return 0;
    }
    let mut bma_num: i128 = 0;
    let mut bma_den: i128 = 0;
    let mut matched_q = 0i64;
    for qp in q_profs {
        let mut best_pair = 0i64;
        for dp in d_profs {
            let sim = pair_symbolic_similarity_q16(qp, dp);
            if sim > best_pair {
                best_pair = sim;
            }
        }
        if best_pair >= 12_288 {
            matched_q += 1;
        }
        bma_num += (qp.ic_q16 as i128) * (best_pair as i128);
        bma_den += qp.ic_q16 as i128;
    }
    if bma_den <= 0 {
        return 0;
    }
    let mut bma = (bma_num / bma_den) as i64;
    if matched_q >= 2 && bma > 0 {
        let bonus = ((matched_q - 1).min(3) * bma) >> 3;
        bma = bma.saturating_add(bonus).min(ONE);
    }
    bma.clamp(0, ONE)
}

// Score semantic/taxonomic affinity between query words and candidate turn words in pure `Q16.16`, fusing Seco/Sanchez Intrinsic IC + Lin LCS + Sparse Top-24 2nd-Order Gloss/ESA + 4-Hop Upward WordNet/Wikidata + Derivational Morphology + Local Graph Laplacian Harmonic Voltage Relaxation (`16` Gauss-Seidel sweeps).

// 5. DETERMINISTIC SAG2 4-SIGNAL SENTENCE-ANCHORED BRIDGE EXPANSION

/// Extract up to `top_l` (`<= 16`) sentence-anchored bridge terms `(vocab_id, a_r_q16)` from seed turns `seeds = [(turn_idx, score_q16)]` using the exact 4-signal `SAG2` formula: `a_r(t) = max_{d in S_r} [ (1 + ln(tf(t, d))) * I(t) * (1 + g_q(t, d)) * w_r(d) ]` in pure deterministic `Q16.16` integer arithmetic.
pub(super) fn sag2_extract_bridge_terms(
    ix: &Index,
    seeds: &[(usize, i64)],
    q_token_ids: &DetHashSet<u32>,
    top_l: usize,
) -> Vec<(u32, i64)> {
    if seeds.is_empty() || top_l == 0 || ix.turns.is_empty() {
        return Vec::new();
    }
    let n_docs = (ix.t_own_stats.n as u64).max(ix.turns.len() as u64).max(1);
    let max_bridge_df = ((ix.turns.len() * 25) / 100).max(6) as u32;
    let max_s = seeds.iter().map(|&(_, s)| s).max().unwrap_or(0).max(1);

    let mut best_a: BTreeMap<u32, i64> = BTreeMap::new();

    for &(ti, s_d) in seeds.iter().take(SAG2_MAX_SEEDS) {
        let Some(tr) = ix.turns.get(ti) else {
            continue;
        };
        if tr.is_question || tr.is_backchannel {
            continue;
        }
        // `w_r(d) = 0.5 + 0.5 * s_r(d) / max_{d'} s_r(d')` in `Q16.16`.
        let w_d = HALF + (((HALF as i128) * (s_d.max(0) as i128)) / (max_s as i128)) as i64;

        // Compute integer turn-level term frequencies `tf(t, d)` from turn prose.
        let mut turn_tf: DetHashMap<u32, u64> = DetHashMap::default();
        for tok in raw_tokens(&tr.body_for_headers) {
            if is_content(&tok)
                && let Some(vid) = ix.vocab.get(&tok)
            {
                *turn_tf.entry(vid).or_insert(0) += 1;
            }
        }

        // Split turn into sentences (UTF-8 safe char delimiters) and compute sentence-anchored `g_q`.
        for sent in tr.body_for_headers.split(['.', '!', '?', '\n', ';']) {
            let trimmed = sent.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut sent_ids: Vec<u32> = Vec::new();
            for tok in raw_tokens(trimmed) {
                if tok.chars().count() < 3 || !is_content(&tok) {
                    continue;
                }
                if let Some(vid) = ix.vocab.get(&tok)
                    && !sent_ids.contains(&vid)
                {
                    sent_ids.push(vid);
                }
            }
            if sent_ids.is_empty() {
                continue;
            }

            // `g_q(u) = sum_{v in T(u) cap T(q)} I(v)` in `Q16.16`.
            let mut g_q: i64 = 0;
            for &vid in &sent_ids {
                if q_token_ids.contains(&vid) {
                    let df = ix.t_own_stats.df.get(&vid).copied().unwrap_or(0);
                    g_q = g_q.saturating_add(idf_q16(n_docs, df));
                }
            }
            let one_plus_gq = ONE.saturating_add(g_q);

            for &tid in &sent_ids {
                if q_token_ids.contains(&tid) {
                    continue;
                }
                let df = ix.t_own_stats.df.get(&tid).copied().unwrap_or(0);
                if df == 0 || df > max_bridge_df {
                    continue;
                }
                let tf_d = turn_tf.get(&tid).copied().unwrap_or(1).max(1);
                let tf_w = ONE.saturating_add(ln_q16(tf_d));
                let idf = idf_q16(n_docs, df);
                let step1 = q16_mul(tf_w, idf);
                let step2 = q16_mul(step1, one_plus_gq);
                let a_val = q16_mul(step2, w_d);
                if a_val > 0 {
                    let entry = best_a.entry(tid).or_insert(0);
                    if a_val > *entry {
                        *entry = a_val;
                    }
                }
            }
        }
    }

    let mut ranked: Vec<(u32, i64)> = best_a.into_iter().collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(top_l);
    ranked
}

// 7. PIPELINE ENTRY POINT: DEFICIT-GATED BRIDGE & OWNER-DIRECTIVE SEATING

/// Closed-class biographical / taxonomic hypernym recall shape detector: matches WH-interrogatives (`what`/`which`/`who`/`whose`) paired with an abstract WordNet hypernym noun (`desc_count >= 12`), zero open-class word lists.
pub(super) fn is_biographical_hypernym_shape(tokens: &[&str]) -> bool {
    if tokens.len() < 3 {
        return false;
    }
    let first = clean_word_lower(tokens[0]);
    let has_wh = matches!(first.as_str(), "what" | "which" | "who" | "whose")
        || tokens.iter().take(3).any(|w| {
            let low = clean_word_lower(w);
            matches!(low.as_str(), "what" | "which" | "who" | "whose")
        });
    if !has_wh {
        return false;
    }
    tokens.iter().any(|&w| {
        let low = clean_word_lower(w);
        low.chars().count() >= 4
            && is_content(&low)
            && crate::wordnet::specific_ancestor_synsets(&low, 0, 2_000)
                .first()
                .is_some_and(|&(_, dc)| dc >= 12)
    })
}

/// Extract the lowest-DF exact non-stopword query group bit (`star_bit`, Owner Directive).
pub(super) fn lowest_df_star_bit(ctx: &RankCtx<'_>, speaker_lowers: &[String]) -> u64 {
    let stop = stopwords();
    let mut best_non_sp: Option<(u32, usize)> = None;
    let mut best_any: Option<(u32, usize)> = None;
    for qt in &ctx.plan.terms {
        let Some(gi) = qt.group else {
            continue;
        };
        if !qt.exact_hit || gi >= 64 {
            continue;
        }
        let df = ctx.ix.t_own_stats.df.get(&qt.id).copied().unwrap_or(0);
        if df == 0 {
            continue;
        }
        let Some(name) = ctx.ix.vocab.names.get(qt.id as usize) else {
            continue;
        };
        if name.starts_with('\u{1}') || name.chars().count() < 3 || stop.contains(name.as_str()) {
            continue;
        }
        let is_sp = speaker_lowers
            .iter()
            .any(|sp| sp.eq_ignore_ascii_case(name));
        if best_any.is_none_or(|(bdf, bg)| df < bdf || (df == bdf && gi < bg)) {
            best_any = Some((df, gi));
        }
        if !is_sp && best_non_sp.is_none_or(|(bdf, bg)| df < bdf || (df == bdf && gi < bg)) {
            best_non_sp = Some((df, gi));
        }
    }
    best_non_sp.or(best_any).map_or(0, |(_, gi)| 1u64 << gi)
}

/// Extract up to `cap` cleanest content words of turn `ti`, prioritized by lowest corpus DF.
pub(super) fn turn_rare_content_words(ix: &Index, ti: usize, cap: usize) -> Vec<String> {
    let tr = &ix.turns[ti];
    let mut scored: Vec<(u32, String)> = Vec::new();
    let stop = stopwords();
    for &cid in &tr.content {
        let Some(name) = ix.vocab.names.get(cid as usize) else {
            continue;
        };
        if name.starts_with('\u{1}')
            || name.chars().count() < 3
            || stop.contains(name.as_str())
            || !is_content(name)
        {
            continue;
        }
        let df = ix.t_own_stats.df.get(&cid).copied().unwrap_or(u32::MAX);
        scored.push((df, name.clone()));
    }
    scored.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    scored.truncate(cap);
    scored.into_iter().map(|(_, w)| w).collect()
}
