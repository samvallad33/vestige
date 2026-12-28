use super::*;

/// Build weighted FST expansion vocab maps for query concepts using pinned offline WordNet 3.1 + ConceptNet 5.7 + Wikidata CC0 + Roget 1911 + GeoNames + corpus PPMI + compound splitting + derivational stems + OOV typo/abbreviation rescue.
pub(super) fn build_fst_concept_map(
    ctx: &RankCtx<'_>,
    speaker_vocab: &DetHashSet<String>,
) -> FstConceptMaps {
    let nt = ctx.nt;
    let max_fst_df = ((nt / 7).clamp(14, 48)) as u32;
    let mut direct_weights: DetHashMap<u32, (f32, u32)> = DetHashMap::default();
    let mut fst_weights: DetHashMap<u32, (f32, u32)> = DetHashMap::default();
    let mut sibling_weights: DetHashMap<u32, (f32, u32)> = DetHashMap::default();

    let insert_best = |map: &mut DetHashMap<u32, (f32, u32)>, id: u32, w: f32, grp: u32| {
        map.entry(id)
            .and_modify(|cur| {
                if w > cur.0 {
                    cur.0 = w;
                    cur.1 = grp;
                }
            })
            .or_insert((w, grp));
    };

    let mut add_direct_tok = |tok: &str, mul: f32| -> bool {
        let mut hit = false;
        let st = stem(tok);
        let st_id_opt = if st.len() >= 3 {
            ctx.ix.vocab.get(&stem_term(&st))
        } else {
            None
        };
        let exact_id_opt = ctx.ix.vocab.get(tok);
        let grp = st_id_opt.or(exact_id_opt).unwrap_or(0);
        if let Some(id) = exact_id_opt {
            let df = ctx.ix.t_own_stats.df.get(&id).copied().unwrap_or(0);
            if df > 0 {
                hit = true;
                insert_best(&mut direct_weights, id, mul * turn_idf(nt, df), grp);
            }
        }
        if let Some(sid) = st_id_opt {
            let df = ctx.ix.t_own_stats.df.get(&sid).copied().unwrap_or(0);
            if df > 0 {
                hit = true;
                insert_best(&mut direct_weights, sid, mul * 0.82 * turn_idf(nt, df), grp);
            }
        }
        if st.len() >= 3
            && st != tok
            && let Some(plain_sid) = ctx.ix.vocab.get(&st)
        {
            let df = ctx.ix.t_own_stats.df.get(&plain_sid).copied().unwrap_or(0);
            if df > 0 {
                hit = true;
                insert_best(
                    &mut direct_weights,
                    plain_sid,
                    mul * 0.78 * turn_idf(nt, df),
                    grp,
                );
            }
        }
        hit
    };

    let add_to_map = |map: &mut DetHashMap<u32, (f32, u32)>, tok: &str, base_w: f32| {
        if tok.len() < 3
            || !is_content(tok)
            || is_wrapper_or_scaffold(tok)
            || speaker_vocab.contains(tok)
        {
            return;
        }
        let st = stem(tok);
        let st_id_opt = if st.len() >= 3 {
            ctx.ix.vocab.get(&stem_term(&st))
        } else {
            None
        };
        let exact_id_opt = ctx.ix.vocab.get(tok);
        let grp = st_id_opt.or(exact_id_opt).unwrap_or(0);
        if let Some(id) = exact_id_opt {
            let df = ctx.ix.t_own_stats.df.get(&id).copied().unwrap_or(0);
            if (1..=max_fst_df).contains(&df) {
                let w = base_w * turn_idf(nt, df);
                insert_best(map, id, w, grp);
            }
        }
        if let Some(sid) = st_id_opt {
            let df = ctx.ix.t_own_stats.df.get(&sid).copied().unwrap_or(0);
            if (1..=max_fst_df).contains(&df) {
                let w = base_w * 0.85 * turn_idf(nt, df);
                insert_best(map, sid, w, grp);
            }
        }
    };

    let q_raw = raw_tokens(&ctx.q.text);
    let mut concepts: Vec<String> = Vec::new();
    for w in &q_raw {
        let wl = w.to_ascii_lowercase();
        if wl.len() < 3
            || !is_content(&wl)
            || is_wrapper_or_scaffold(&wl)
            || speaker_vocab.contains(&wl)
        {
            continue;
        }
        if !concepts.contains(&wl) {
            concepts.push(wl);
        }
    }

    // Also extract 2-word and 3-word phrase/entity concepts (e.g., "dr seuss", "national park", "theme park", "four seasons", "hot pot", "energy bar", "green card") for Wikidata & ConceptNet.
    let mut phrases: Vec<String> = Vec::new();
    for win in q_raw.windows(2) {
        let a = win[0].to_ascii_lowercase();
        let b = win[1].to_ascii_lowercase();
        if a.len() >= 2
            && b.len() >= 3
            && !speaker_vocab.contains(&a)
            && !speaker_vocab.contains(&b)
        {
            let sp = format!("{a} {b}");
            let us = format!("{a}_{b}");
            if !phrases.contains(&sp) {
                phrases.push(sp);
            }
            if !phrases.contains(&us) {
                phrases.push(us);
            }
        }
    }
    for win in q_raw.windows(3) {
        let a = win[0].to_ascii_lowercase();
        let b = win[1].to_ascii_lowercase();
        let c = win[2].to_ascii_lowercase();
        if a.len() >= 2
            && !b.is_empty()
            && c.len() >= 3
            && !speaker_vocab.contains(&a)
            && !speaker_vocab.contains(&c)
        {
            let sp = format!("{a} {b} {c}");
            if (crate::wikidata::has_source(&sp) || !crate::wordnet::senses(&sp).is_empty())
                && !phrases.contains(&sp)
            {
                phrases.push(sp);
            }
        }
    }

    // Expand single concepts: direct + compound split + derivational + OOV edit-1/abbr + FST graphs.
    for c in &concepts {
        let grounded_here = add_direct_tok(c, 2.2);

        // 1. Compound splitting (`roadtrip -> road + trip`, `bookshelf -> book + shelf`).
        if let Some((left, right)) = split_wordnet_compound(c) {
            for part in [left, right] {
                if !is_wrapper_or_scaffold(part) {
                    add_direct_tok(part, 1.65);
                    add_to_map(&mut fst_weights, part, 0.95);
                }
            }
        }

        // 2. Derivational morphology (`educational -> education, educate`).
        for d in derivational_base_stems(c) {
            add_direct_tok(&d, 1.45);
            add_to_map(&mut fst_weights, &d, 0.85);
        }

        // 3. OOV typo / abbreviation rescue (`educaton -> education / edu`).
        if !grounded_here && c.is_ascii() && c.len() >= 6 {
            let prefix3 = &c[..3];
            for (vword, &vid) in &ctx.ix.vocab.map {
                if vword.contains(':') || !vword.bytes().all(|b| b.is_ascii_lowercase()) {
                    continue;
                }
                let df = ctx.ix.t_own_stats.df.get(&vid).copied().unwrap_or(0);
                if !(1..=max_fst_df).contains(&df) {
                    continue;
                }
                if ascii_edit_dist_le_1(c, vword) {
                    add_direct_tok(vword, 1.85);
                    // Also expand FST from the corrected word!
                    for (nbr, sc) in crate::conceptnet::two_hop_neighbors(vword, 14) {
                        let w = ((sc as f32) / 200.0).clamp(0.25, 1.0) * 0.72;
                        for tok in raw_tokens(nbr) {
                            add_to_map(&mut fst_weights, &tok, w);
                        }
                    }
                    for (nbr, sc) in crate::wordnet::full_lexicon_neighbors(vword)
                        .into_iter()
                        .take(14)
                    {
                        let w = ((sc as f32) / 100.0).clamp(0.25, 1.0) * 0.68;
                        for tok in raw_tokens(nbr) {
                            add_to_map(&mut fst_weights, &tok, w);
                        }
                    }
                } else if vword.len() == 3 && vword == prefix3 && !is_wrapper_or_scaffold(vword) {
                    add_direct_tok(vword, 1.35);
                }
            }
        }

        // 4. Wikidata entity upward containers, direct typed edges, and class instances.
        for container in crate::wikidata::upward_containers(c, 2)
            .into_iter()
            .take(12)
        {
            for tok in raw_tokens(container) {
                add_to_map(&mut fst_weights, &tok, 0.85);
            }
        }
        for (target, _) in crate::wikidata::direct_typed_edges(c).into_iter().take(12) {
            for tok in raw_tokens(target) {
                add_to_map(&mut fst_weights, &tok, 0.90);
            }
        }
        for inst in crate::wikidata::direct_instances_of(c, 12) {
            for tok in raw_tokens(inst) {
                add_to_map(&mut fst_weights, &tok, 0.78);
            }
        }

        // 5. ConceptNet 1-2 hop + reciprocal 2-hop neighbors (`sc` in `0..=200`).
        for (nbr, sc) in crate::conceptnet::two_hop_neighbors(c, 22) {
            let w = ((sc as f32) / 200.0).clamp(0.25, 1.0) * 0.80;
            for tok in raw_tokens(nbr) {
                add_to_map(&mut fst_weights, &tok, w);
            }
        }
        for (nbr, sc) in crate::conceptnet::reciprocal_two_hop_neighbors(c, 16) {
            let w = ((sc as f32) / 200.0).clamp(0.25, 1.0) * 0.78;
            for tok in raw_tokens(nbr) {
                add_to_map(&mut fst_weights, &tok, w);
            }
        }

        // 6. WordNet full lexicon neighbors (Heyting asymmetric subsumption weighted) + dual gloss hypernym bridge + gloss concepts + class-to-instances.
        for (nbr, sc) in crate::wordnet::full_lexicon_neighbors(c)
            .into_iter()
            .take(18)
        {
            let heyt = crate::wordnet::heyting_implication_ic_q16(nbr, c);
            let eff_sc = if heyt >= 76 {
                sc.max(heyt)
            } else if heyt == 38 {
                (sc * 3) / 4
            } else {
                sc
            };
            let w = ((eff_sc as f32) / 100.0).clamp(0.25, 1.0) * 0.76;
            for tok in raw_tokens(nbr) {
                add_to_map(&mut fst_weights, &tok, w);
            }
        }
        for (nbr, sc) in crate::wordnet::dual_gloss_hypernym_bridge(c, 14) {
            let w = ((sc as f32) / 100.0).clamp(0.25, 1.0) * 0.68;
            for tok in raw_tokens(nbr) {
                add_to_map(&mut fst_weights, &tok, w);
            }
        }
        for gc in crate::wordnet::gloss_and_compound_concepts(c)
            .into_iter()
            .take(12)
        {
            for tok in raw_tokens(gc) {
                add_to_map(&mut fst_weights, &tok, 0.54);
            }
        }
        if (1..=4).contains(&crate::wordnet::senses(c).len()) {
            for inst in crate::wordnet::class_to_instances(c, 2)
                .into_iter()
                .take(48)
            {
                for tok in raw_tokens(inst) {
                    add_to_map(&mut fst_weights, &tok, 0.72);
                }
            }
        }

        // 7. B4 1-hop WordNet `strict_co_hyponym_siblings` + `lcs_sibling_resonance` (stored separately and locked strictly to `queried_speakers[0]`'s `is_habitual` / preference / declarative turns in Regime B!).
        if !is_calendar_word(c) {
            for sib in crate::wordnet::strict_co_hyponym_siblings(c)
                .into_iter()
                .take(16)
            {
                if !is_calendar_word(sib) {
                    add_to_map(&mut sibling_weights, sib, 0.78);
                }
            }
            for (lcs_sib, lcs_sc) in crate::wordnet::lcs_sibling_resonance(c, 16) {
                if !is_calendar_word(lcs_sib) {
                    let w = ((lcs_sc as f32) / 100.0).clamp(0.35, 1.0) * 0.88;
                    add_to_map(&mut sibling_weights, lcs_sib, w);
                }
            }
        }

        // 8. Roget 1911 conceptual neighbors + GeoNames gazetteer neighbors & class instances + 1-hop corpus PPMI associative translation.
        for (r_nbr, r_sc) in crate::roget::conceptual_neighbors(c, 28) {
            let w = ((r_sc as f32) / 100.0).clamp(0.25, 1.0) * 0.56;
            add_to_map(&mut fst_weights, r_nbr, w);
        }
        for (g_nbr, g_sc) in crate::geonames::geo_neighbors(c)
            .into_iter()
            .filter(|(g_nbr, _)| ctx.ix.vocab.get(g_nbr).is_some())
            .take(16)
        {
            let w = ((g_sc as f32) / 100.0).clamp(0.30, 1.0) * 0.85;
            add_to_map(&mut fst_weights, g_nbr, w);
        }
        for geo_inst in crate::geonames::geo_class_instances(c) {
            if let Some(gid) = ctx.ix.vocab.get(geo_inst) {
                let df = ctx.ix.t_own_stats.df.get(&gid).copied().unwrap_or(0);
                if (1..=max_fst_df).contains(&df) {
                    add_to_map(&mut fst_weights, geo_inst, 0.76);
                }
            }
        }
        if let Some(qid_v) = ctx.ix.vocab.get(c)
            && let Some(ppmi_list) = ctx.ix.ppmi_neighbors.get(&qid_v)
        {
            for &(pid, pw) in ppmi_list.iter().take(6) {
                let df = ctx.ix.t_own_stats.df.get(&pid).copied().unwrap_or(0);
                if (1..=max_fst_df).contains(&df) {
                    let w = (pw.clamp(0.1, 2.0) * 0.36) * turn_idf(nt, df);
                    insert_best(&mut fst_weights, pid, w, pid);
                }
            }
        }
    }

    // Phrase-level Wikidata + ConceptNet lookups ("Dr. Seuss", "national park", "Four Seasons").
    for ph in &phrases {
        if crate::wikidata::has_source(ph) {
            for container in crate::wikidata::upward_containers(ph, 2)
                .into_iter()
                .take(12)
            {
                for tok in raw_tokens(container) {
                    add_to_map(&mut fst_weights, &tok, 1.05);
                }
            }
            for (target, _) in crate::wikidata::direct_typed_edges(ph).into_iter().take(12) {
                for tok in raw_tokens(target) {
                    add_to_map(&mut fst_weights, &tok, 1.10);
                }
            }
        }
        for (nbr, sc) in crate::conceptnet::two_hop_neighbors(ph, 16) {
            let w = ((sc as f32) / 200.0).clamp(0.25, 1.0) * 0.95;
            for tok in raw_tokens(nbr) {
                add_to_map(&mut fst_weights, &tok, w);
            }
        }
    }

    FstConceptMaps {
        direct_weights,
        fst_weights,
        sibling_weights,
    }
}
