use super::*;

// ---- moved verbatim from former `src/steps11_20.rs` (was `include!()`d into retrieval.rs) ----

pub(in crate::retrieval) fn step13_build_query_word_set(
    ix: &Index,
    q_text: &str,
    plan: &QueryPlan,
) -> (String, std::collections::BTreeSet<String>) {
    let q_lower = q_text.to_ascii_lowercase();
    let mut query_words = std::collections::BTreeSet::new();
    for tok in raw_tokens(q_text) {
        let low = tok.to_ascii_lowercase();
        if !low.is_empty() {
            query_words.insert(low);
        }
    }
    for qt in &plan.terms {
        if let Some(name) = ix.vocab.names.get(qt.id as usize) {
            query_words.insert(name.to_ascii_lowercase());
        }
    }
    (q_lower, query_words)
}

pub(in crate::retrieval) fn step13_is_rare_bridge_entity_candidate(
    ix: &Index,
    eid: u32,
    q_lower: &str,
    query_words: &std::collections::BTreeSet<String>,
) -> bool {
    if is_technical_handle(&ix.vocab, eid) {
        return false;
    }
    let Some(name) = ix.vocab.names.get(eid as usize) else {
        return false;
    };
    let Some(surface) = name.strip_prefix("\u{1}ent:") else {
        return false;
    };
    let low = surface.to_ascii_lowercase();
    if low.len() < 4 || query_words.contains(&low) {
        return false;
    }
    if MONTHS.contains(&low.as_str())
        || WEEKDAYS.contains(&low.as_str())
        || STARTER_STOP.contains(&low.as_str())
    {
        return false;
    }
    let spaced = low.replace('_', " ");
    if q_lower.contains(&spaced) {
        return false;
    }
    let parts: Vec<&str> = low.split('_').filter(|p| !p.is_empty()).collect();
    !(parts.is_empty()
        || parts.iter().all(|&p| {
            query_words.contains(p)
                || MONTHS.contains(&p)
                || WEEKDAYS.contains(&p)
                || STARTER_STOP.contains(&p)
                || stopwords().contains(p)
        }))
}

/// Step 13 (`#42 Khipu Two-Hop Rare-Entity Turn Bridge` on `t_scene`): Extracts non-query rare proper entities (`\u{1}ent:*`, `2 <= exact_df <= 8`, `idf >= 3.2`) from strong substantive hop-1 turns (`top-3`, `t_own >= 0.40 * top_t_own`) and applies a bounded proportional score lift (`<= +28%` of `base_sc`, capped at `0.80 * src_scene`) to non-question, non-backchannel, non-superseded hop-2 turns in *other* sessions that already match at least one exact query group and sit below the top-rank ceiling.
pub(in crate::retrieval) fn apply_step13_khipu_turn_bridge(
    ix: &Index,
    q_text: &str,
    plan: &QueryPlan,
    pref_on: bool,
    it: &QueryIntent,
    t_own: &[f32],
    t_exact_mask: &[u64],
    t_scene: &mut [f32],
) {
    use std::collections::{BTreeMap, BTreeSet};

    let gl = plan.groups.len().min(64);
    if pref_on
        || it.is_event_sequence
        || it.assistant_attribution
        || gl == 0
        || t_own.is_empty()
        || t_scene.len() != t_own.len()
        || t_exact_mask.len() != t_own.len()
    {
        return;
    }
    let group_mask = if gl >= 64 { u64::MAX } else { (1u64 << gl) - 1 };

    let (q_lower, query_words) = step13_build_query_word_set(ix, q_text, plan);

    let mut hop1: Vec<(f32, usize, usize)> = Vec::new();
    for (ti, &own) in t_own.iter().enumerate() {
        if own <= 0.0 || (t_exact_mask[ti] & group_mask) == 0 {
            continue;
        }
        let t = &ix.turns[ti];
        if t.field != 0 || t.is_question || t.is_backchannel || turn_is_superseded(ix, ti) {
            continue;
        }
        hop1.push((own, t.session, ti));
    }
    if hop1.is_empty() {
        return;
    }
    hop1.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let top_own = hop1[0].0;
    let top_session = hop1[0].1;
    hop1.retain(|&(own, _, _)| own >= 0.40 * top_own);
    hop1.truncate(3);

    let mut candidate_eids: BTreeSet<u32> = BTreeSet::new();
    for &(_own, _sess, ti) in &hop1 {
        for &eid in &ix.turns[ti].entities {
            if step13_is_rare_bridge_entity_candidate(ix, eid, &q_lower, &query_words) {
                candidate_eids.insert(eid);
            }
        }
    }
    if candidate_eids.is_empty() {
        return;
    }

    let mut exact_df: BTreeMap<u32, u32> = BTreeMap::new();
    for &eid in &candidate_eids {
        exact_df.insert(eid, 0);
    }
    for t in &ix.turns {
        for &eid in &t.entities {
            if let Some(cnt) = exact_df.get_mut(&eid) {
                *cnt += 1;
            }
        }
    }

    let n_docs = ix.t_own_stats.n.max(ix.turns.len() as f32).max(1.0);
    let mut rare_bridges: BTreeMap<u32, (f32, f32, usize)> = BTreeMap::new();
    for (&eid, &df) in &exact_df {
        if !(2..=8).contains(&df) {
            continue;
        }
        let idf = ((n_docs - df as f32 + 0.5) / (df as f32 + 0.5) + 1.0).ln();
        if idf < 3.2 {
            continue;
        }
        let mut best_src: Option<(f32, usize, usize)> = None;
        for &(_own, sess, ti) in &hop1 {
            if ix.turns[ti].entities.contains(&eid) {
                let sc = t_scene[ti].max(t_own[ti]);
                if sc <= 0.0 {
                    continue;
                }
                let replace = match best_src {
                    None => true,
                    Some((bsc, bsess, bti)) => {
                        sc > bsc || (sc == bsc && (sess < bsess || (sess == bsess && ti < bti)))
                    }
                };
                if replace {
                    best_src = Some((sc, sess, ti));
                }
            }
        }
        if let Some((best_src_scene, best_src_sess, _)) = best_src {
            rare_bridges.insert(eid, (idf, best_src_scene, best_src_sess));
        }
    }
    if rare_bridges.is_empty() {
        return;
    }

    let base_scene = t_scene.to_vec();
    for (tj, sc_mut) in t_scene.iter_mut().enumerate() {
        let base_sc = base_scene[tj];
        if base_sc <= 0.0 || t_own[tj] <= 0.0 || (t_exact_mask[tj] & group_mask) == 0 {
            continue;
        }
        let tj_turn = &ix.turns[tj];
        if tj_turn.session == top_session
            || tj_turn.field != 0
            || tj_turn.is_question
            || tj_turn.is_backchannel
            || turn_is_superseded(ix, tj)
        {
            continue;
        }
        let mut best_cap = 0.0f32;
        let mut hit_count = 0usize;
        let mut idf_sum = 0.0f32;
        for (&eid, &(idf, src_scene, best_src_sess)) in &rare_bridges {
            if tj_turn.session == best_src_sess {
                continue;
            }
            if tj_turn.entities.contains(&eid) {
                hit_count += 1;
                idf_sum += idf;
                if src_scene > best_cap {
                    best_cap = src_scene;
                }
            }
        }
        if hit_count > 0 && best_cap > 0.0 && idf_sum > 0.0 {
            let ceiling = 0.80 * best_cap;
            if base_sc < ceiling {
                let mult_boost = base_sc * (0.05 * idf_sum).min(0.28);
                let additive_cap = 0.22 * best_cap;
                let boost = mult_boost.min(additive_cap);
                *sc_mut = (base_sc + boost).min(ceiling);
            }
        }
    }
}

/// Closed-class first-person possessive & stance role-frame object extractor (`Step 14`): Extracts content tokens governed by closed-class first-person possessive/preference markers (`my`, `our`, `i prefer`, `i'd rather`, `rather than`, `instead of`, `i enjoy`, `i like`, `i'm looking for`).
pub(in crate::retrieval) fn step14_extract_role_frames(
    prose_body: &str,
) -> (Vec<String>, Vec<String>) {
    let mut objs: Vec<String> = Vec::new();
    for sentence in prose_body.split_inclusive(['.', '!', '?', '\n']) {
        let trimmed = sentence.trim();
        if trimmed.is_empty() || trimmed.ends_with('?') {
            continue;
        }
        for clause in trimmed.split(';') {
            let toks = raw_tokens(clause);
            if toks.len() < 2 {
                continue;
            }
            for i in 0..toks.len() {
                let w0 = toks[i].as_str();
                let w1 = toks.get(i + 1).map(String::as_str).unwrap_or("");
                let span_start = if matches!(w0, "my" | "our") {
                    Some(i + 1)
                } else if w0 == "prefer"
                    || (matches!(w0, "rather" | "instead") && matches!(w1, "than" | "of"))
                    || (matches!(w0, "i" | "i'd" | "i'm")
                        && matches!(w1, "like" | "enjoy" | "love" | "use"))
                {
                    Some(
                        if matches!(w1, "than" | "of" | "like" | "enjoy" | "love" | "use") {
                            i + 2
                        } else {
                            i + 1
                        },
                    )
                } else {
                    None
                };
                if let Some(st) = span_start {
                    let mut taken = 0usize;
                    for tok in toks.iter().skip(st).take(5) {
                        if is_content(tok) && tok.len() >= 3 {
                            if !objs.contains(tok) {
                                objs.push(tok.clone());
                            }
                            taken += 1;
                            if taken >= 3 {
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    (objs, Vec::new())
}

pub(in crate::retrieval) fn step14_is_rec_request(q_text: &str) -> bool {
    if step14_is_factual_wh_query(q_text) {
        return false;
    }
    let qp = word_padded(q_text);
    let past_cue = qp.contains(" did i ")
        || qp.contains(" did we ")
        || qp.contains(" did you ")
        || qp.contains(" was my ")
        || qp.contains(" were my ");
    !past_cue && match_closed_chain_1(&qp)
}

/// Factual question shape from the closed-class WH slots already computed for the dump.
pub(in crate::retrieval) fn step14_is_factual_wh_query(q_text: &str) -> bool {
    wh_slots(q_text) != 0
}

/// Step 14 (`Bipartite Preference Role-Object Boost`): When `pref_on && !it.assistant_attribution` (and not a factual-Wh or multi-evidence query), boosts substantive `field == 0` user preference/constraint/role-object declarations when declared objects intersect query content terms (plus leading-session structural constraints), and gently damps `field == 1` assistant replies on explicit recommendation requests so user preferences win slot #1 without eroding rank-10 recall on multi-evidence benchmarks.
pub(in crate::retrieval) fn apply_step14_bipartite_pref_boost(
    ix: &Index,
    q_text: &str,
    plan: &QueryPlan,
    pref_on: bool,
    it: &QueryIntent,
    t_own: &[f32],
    t_scene: &mut [f32],
) {
    use std::collections::{BTreeMap, BTreeSet};

    let multi_evidence_intent =
        it.multi_hop || it.sniper_how_many || it.temporal || it.is_event_sequence;
    if !pref_on
        || it.assistant_attribution
        || multi_evidence_intent
        || step14_is_factual_wh_query(q_text)
        || ix.turns.is_empty()
        || t_scene.len() != ix.turns.len()
        || t_own.len() != ix.turns.len()
    {
        return;
    }
    let is_rec = step14_is_rec_request(q_text);

    let mut q_content_ids: BTreeSet<u32> = BTreeSet::new();
    for qt in &plan.terms {
        q_content_ids.insert(qt.id);
    }
    for &fid in &plan.focal_ids {
        q_content_ids.insert(fid);
    }

    let mut global_max = 0.0f32;
    let ns = ix.session_turns.len();
    let mut sess_max = vec![0.0f32; ns];
    let mut sess_role_df: Vec<BTreeMap<u32, usize>> = vec![BTreeMap::new(); ns];

    for (ti, &sc) in t_scene.iter().enumerate() {
        if sc > global_max {
            global_max = sc;
        }
        let t = &ix.turns[ti];
        let si = t.session;
        if si < ns {
            if sc > sess_max[si] {
                sess_max[si] = sc;
            }
            let has_decl = t.is_personal_constraint || !t.role_objs.is_empty();
            let pure_info = t.is_pure_info_question && !has_decl;
            if t.field == 0 && !pure_info && !t.is_backchannel && has_decl {
                for &rid in &t.role_objs {
                    *sess_role_df[si].entry(rid).or_insert(0) += 1;
                }
            }
        }
    }
    if global_max <= 0.0 {
        return;
    }

    let hit_floor = 0.40 * global_max;
    for (ti, sc_mut) in t_scene.iter_mut().enumerate() {
        let base_sc = *sc_mut;
        if base_sc <= 0.0 {
            continue;
        }
        let t = &ix.turns[ti];
        let si = t.session;
        if si >= ns || sess_max[si] < hit_floor || t.is_backchannel || turn_is_superseded(ix, ti) {
            continue;
        }

        if t.field == 1 {
            // Preference questions ask about the user's own preferences/tools/constraints (`field == 0`), never assistant completions.
            let factor = if is_rec { 0.72 } else { 0.76 };
            *sc_mut = base_sc * factor;
            continue;
        }
        if t.field != 0 || t_own[ti] <= 0.0 {
            continue;
        }

        let q_role_hits = t
            .role_objs
            .iter()
            .filter(|id| q_content_ids.contains(id))
            .count();
        let sess_bipartite_shared = t
            .role_objs
            .iter()
            .filter(|rid| sess_role_df[si].get(rid).copied().unwrap_or(0) >= 2)
            .count();
        if q_role_hits > 0 {
            let mult = (1.48 + 0.08 * ((q_role_hits.min(3) - 1) as f32)).min(1.64);
            *sc_mut = base_sc * mult;
        } else if sess_max[si] >= 0.999 * global_max
            && base_sc >= 0.65 * global_max
            && t.is_personal_constraint
        {
            let mult = if sess_bipartite_shared > 0 {
                1.24
            } else {
                1.18
            };
            *sc_mut = base_sc * mult;
        }
    }
}
