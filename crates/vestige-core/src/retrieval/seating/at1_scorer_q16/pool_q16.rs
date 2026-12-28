use super::*;

/// Builds a deterministic candidate pool of up to `MAX_AT1_POOL` (`56`) turns.
pub(in crate::retrieval) fn build_at1_candidate_pool(
    ix: &Index,
    is_multi_hop: bool,
    final_turn_indices: &[usize],
    final_session_indices: &[usize],
    t_scene: crate::retrieval::rank::context::Q16Scores<'_>,
    t_own: crate::retrieval::rank::context::Q16Scores<'_>,
    t_bridge: crate::retrieval::rank::context::Q16Scores<'_>,
) -> Vec<usize> {
    let nt = ix.turns.len();
    if nt == 0 {
        return Vec::new();
    }
    let mut pool: Vec<usize> = Vec::with_capacity(MAX_AT1_POOL);
    let mut seen: BTreeSet<usize> = BTreeSet::new();
    let mut push_cand = |ti: usize| {
        if ti < nt && pool.len() < MAX_AT1_POOL && seen.insert(ti) {
            pool.push(ti);
        }
    };

    // 1. Incoming pipeline turn ranking (preserves all C2, RSB, Viterbi, and Torrens candidates)
    for &ti in final_turn_indices.iter().take(20) {
        push_cand(ti);
    }

    // 2. Top-28 turns globally by `t_scene` (`Q16`) — D'Hondt session-dispersed on `is_multi_hop` so aggregation queries ("What activities does Melanie partake in?") pull across 5+ sessions!
    let mut by_scene: Vec<(u64, usize)> = (0..nt)
        .filter_map(|ti| {
            let sc = score_at_q16(t_scene, ti);
            (sc > 0).then_some((sc, ti))
        })
        .collect();
    by_scene.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    if is_multi_hop {
        let mut sess_dhondt: BTreeMap<usize, u64> = BTreeMap::new();
        let mut rem_scene = by_scene;
        for _ in 0..28 {
            if rem_scene.is_empty() {
                break;
            }
            let mut best_i = 0usize;
            let mut best_g = 0u64;
            for (idx, &(sc, ti)) in rem_scene.iter().enumerate() {
                let c = sess_dhondt.get(&ix.turns[ti].session).copied().unwrap_or(0);
                let g = sc.saturating_mul(4) / (4 + 3 * c);
                if idx == 0 || g > best_g {
                    best_g = g;
                    best_i = idx;
                }
            }
            let (_, ti) = rem_scene.remove(best_i);
            *sess_dhondt.entry(ix.turns[ti].session).or_insert(0) += 1;
            push_cand(ti);
        }
    } else {
        for &(_, ti) in by_scene.iter().take(28) {
            push_cand(ti);
        }
    }

    // 3. Top-16 turns globally by uncarried `t_own` (`Q16`)
    let mut by_own: Vec<(u64, usize)> = (0..nt)
        .filter_map(|ti| {
            let ow = score_at_q16(t_own, ti);
            (ow > 0).then_some((ow, ti))
        })
        .collect();
    by_own.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for &(_, ti) in by_own.iter().take(16) {
        push_cand(ti);
    }

    // 4. Hot turns + `±1, ±2` exchange dyad neighbors inside `final_session_indices` (12 sessions on multi-hop!)
    let sess_cap = if is_multi_hop { 12usize } else { 6usize };
    let head_si = final_session_indices.first().copied();
    for &si in final_session_indices.iter().take(sess_cap) {
        let per_sess_hot = if is_multi_hop {
            1usize
        } else if Some(si) == head_si {
            3usize
        } else {
            2usize
        };
        let Some(members) = ix.session_turns.get(si) else {
            continue;
        };
        let mut sess_ranked: Vec<(u64, usize, usize)> = members
            .iter()
            .enumerate()
            .map(|(pos, &ti)| {
                let sc = score_at_q16(t_scene, ti);
                (sc, pos, ti)
            })
            .filter(|&(sc, _, _)| sc > 0)
            .collect();
        sess_ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
        for &(_, pos, ti) in sess_ranked.iter().take(per_sess_hot) {
            push_cand(ti);
            for off in [1usize, 2usize] {
                if let Some(&nxt) = members.get(pos + off)
                    && !ix.turns[nxt].is_backchannel
                {
                    push_cand(nxt);
                }
                if pos >= off {
                    let prv = members[pos - off];
                    if !ix.turns[prv].is_backchannel {
                        push_cand(prv);
                    }
                }
            }
        }
    }

    // 5. Top-10 zero-surface-overlap genus->hyponym lexical-bridge turns (`t_bridge > 0`), 1-per-session dispersed!
    let mut by_bridge: Vec<(u64, usize)> = (0..nt)
        .filter_map(|ti| {
            if ix.turns[ti].is_backchannel {
                return None;
            }
            let br = score_at_q16(t_bridge, ti);
            (br > 0).then_some((br, ti))
        })
        .collect();
    by_bridge.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut br_sess_seen: BTreeSet<usize> = BTreeSet::new();
    for &(_, ti) in &by_bridge {
        if br_sess_seen.len() >= 10 {
            break;
        }
        if br_sess_seen.insert(ix.turns[ti].session) {
            push_cand(ti);
        }
    }
    for &(_, ti) in by_bridge.iter().take(10) {
        push_cand(ti);
    }

    pool
}

pub(in crate::retrieval) fn eval_li_roth_turn(
    ix: &Index,
    spec: &QueryAt1Spec,
    ti: usize,
) -> (i32, i32) {
    let t = &ix.turns[ti];
    let prose = t.body_for_headers.as_str();
    let prose_toks = raw_tokens(prose);

    let has_cardinal = prose_toks.iter().any(|w| is_closed_number_word(w.as_str()));
    let has_num_any = t.form_digit || t.has_numeric || has_cardinal;
    let mut dur_exact = 0i32;
    match spec.num_kind {
        NumKind::HowLongDuration => {
            let has_unit_pair = prose_toks.windows(2).any(|p| {
                let n_ok = p[0].bytes().all(|b| b.is_ascii_digit())
                    || is_closed_number_word(p[0].as_str());
                n_ok && is_closed_duration_unit(p[1].as_str())
            }) || prose_toks.iter().any(|w| w == "since");
            dur_exact = if has_unit_pair {
                2
            } else if has_num_any {
                1
            } else {
                -1
            };
        }
        NumKind::QtyOrFreq => {
            dur_exact = if has_num_any { 1 } else { -1 };
        }
        NumKind::None => {}
    }

    let has_any_class = spec.loc_kind != LocKind::None
        || spec.time_when
        || spec.num_kind != NumKind::None
        || spec.hum_who
        || !spec.enty_head_nouns.is_empty();
    if !has_any_class {
        return (0, dur_exact);
    }

    if spec.loc_kind != LocKind::None {
        if !spec.geo_class_vocab_ids.is_empty() {
            let exact_geo = prose_toks.iter().any(|w| {
                ix.vocab
                    .get(w)
                    .is_some_and(|id| spec.geo_class_vocab_ids.contains(&id))
            });
            if exact_geo {
                return (2, dur_exact);
            }
        }
        let any_geo_prose = prose_toks.iter().any(|w| {
            w.len() >= 3
                && !spec
                    .q_entity_ids
                    .contains(&ix.vocab.get(w).unwrap_or(u32::MAX))
                && (!crate::geonames::geo_neighbors(w).is_empty()
                    || crate::wikidata::has_source(w)
                    || crate::wordnet::upward_hypernyms(w, 3)
                        .iter()
                        .any(|&h| matches!(h, "location" | "region" | "structure" | "facility")))
        });
        if any_geo_prose {
            return (2, dur_exact);
        }
        if t.has_spatial || t.form_midcap {
            return (1, dur_exact);
        }
        return (-1, dur_exact);
    }

    if spec.time_when {
        let inline_d = inline_date_tokens(prose);
        if !inline_d.is_empty() || t.form_clock {
            return (2, dur_exact);
        }
        if t.has_temporal {
            return (1, dur_exact);
        }
        return (-1, dur_exact);
    }

    if spec.num_kind != NumKind::None {
        return (dur_exact, dur_exact);
    }

    if spec.hum_who {
        let novel_ent = t
            .entities
            .iter()
            .any(|eid| !spec.q_entity_ids.contains(eid));
        let person_noun = prose_toks.iter().any(|w| {
            w.len() >= 3
                && !spec
                    .q_entity_ids
                    .contains(&ix.vocab.get(w).unwrap_or(u32::MAX))
                && crate::wordnet::upward_hypernyms(w, 3)
                    .iter()
                    .any(|&h| matches!(h, "person" | "relative" | "organization"))
        });
        if novel_ent || person_noun {
            return (2, dur_exact);
        }
        if t.form_midcap || t.form_handle {
            return (1, dur_exact);
        }
        return (-1, dur_exact);
    }

    if !spec.enty_head_nouns.is_empty() {
        let prose_hit = ix.turn_own_bags[ti].tf[0]
            .keys()
            .chain(ix.turn_own_bags[ti].tf[1].keys())
            .any(|id| !spec.q_entity_ids.contains(id) && spec.enty_vocab_ids.contains(id));
        if prose_hit {
            return (2, dur_exact);
        }
        let hyper_hit = prose_toks.iter().any(|w| {
            w.len() >= 3
                && !spec
                    .q_entity_ids
                    .contains(&ix.vocab.get(w).unwrap_or(u32::MAX))
                && spec
                    .enty_head_nouns
                    .iter()
                    .any(|hn| crate::wordnet::upward_hypernyms(w, 4).contains(&hn.as_str()))
        });
        if hyper_hit {
            return (2, dur_exact);
        }
        let blip_hit = ix.turn_own_bags[ti].tf[2]
            .keys()
            .any(|id| !spec.q_entity_ids.contains(id) && spec.enty_vocab_ids.contains(id));
        if blip_hit {
            return (1, dur_exact);
        }
        return (-1, dur_exact);
    }

    (0, dur_exact)
}
