use super::*;

/// Step 7B (Lex specialis) at HOOK B: when the query carries a rare modifier group, sessions that contain it damp their turns that lack it, so the specific rule outranks the general.
pub(in crate::retrieval) fn apply_step7_lex_specialis(
    ix: &Index,
    q_text: &str,
    plan: &QueryPlan,
    pref_on: bool,
    it: &QueryIntent,
    t_own: &[f32],
    t_scene: &mut [f32],
) {
    if pref_on || it.is_event_sequence || plan.groups.len() < 3 {
        return;
    }
    // v6: the "special law" is a named referent: only proper-name query groups compete.
    let proper = step7_query_proper_surfaces(q_text);
    let mut top_mod: Option<(usize, f32)> = None;
    for (g_idx, g_surf) in plan.groups.iter().enumerate() {
        let gl = g_surf.to_lowercase();
        if gl.len() < 3 || stopwords().contains(gl.as_str()) {
            continue;
        }
        let surf = gl
            .strip_prefix('\u{1}')
            .and_then(|r| r.strip_prefix("ent:"))
            .unwrap_or(&gl);
        if !surf.split('_').all(|part| proper.contains(part)) {
            continue;
        }
        let max_g_idf = plan
            .terms
            .iter()
            .filter(|qt| qt.group == Some(g_idx))
            .map(|qt| step7_idf(&ix.t_own_stats, qt.id))
            .fold(0.0_f32, f32::max);
        if max_g_idf >= STEP7_RARE_IDF && top_mod.is_none_or(|(_, best)| max_g_idf > best) {
            top_mod = Some((g_idx, max_g_idf));
        }
    }
    let Some((mod_g, _)) = top_mod else {
        return;
    };
    let mod_term_ids: DetHashSet<u32> = plan
        .terms
        .iter()
        .filter(|qt| qt.group == Some(mod_g))
        .map(|qt| qt.id)
        .collect();
    let turn_has_mod: Vec<bool> = ix
        .turns
        .iter()
        .map(|t| {
            t.feats.iter().any(|f| f.counts_len && mod_term_ids.contains(&f.id))
                || t.content.iter().any(|id| mod_term_ids.contains(id))
                // v2: a turn spoken by the modifier (named speaker) carries it by identity.
                || raw_tokens(&t.speaker)
                    .iter()
                    .any(|w| ix.vocab.get(w).is_some_and(|id| mod_term_ids.contains(&id)))
        })
        .collect();
    // v8: precedence, not damping.
    for sess_turns in &ix.session_turns {
        let best_special = sess_turns
            .iter()
            .filter(|&&ti| !ix.turns[ti].is_question && turn_has_mod[ti] && t_own[ti] > 0.0)
            .map(|&ti| t_scene[ti])
            .fold(0.0_f32, f32::max);
        if best_special <= 0.0 {
            continue;
        }
        for &ti in sess_turns {
            if !turn_has_mod[ti] && t_scene[ti] > best_special {
                t_scene[ti] = (0.82 * t_scene[ti]).max(best_special);
            }
        }
    }
}

/// Step 8 anchor set A(q): query terms with turn-own idf >= 1.5, plus focal ids.
pub(in crate::retrieval) fn step8_anchor_set(ix: &Index, plan: &QueryPlan) -> DetHashSet<u32> {
    let mut a: DetHashSet<u32> = plan
        .terms
        .iter()
        .filter(|qt| step7_idf(&ix.t_own_stats, qt.id) >= 1.5)
        .map(|qt| qt.id)
        .collect();
    a.extend(plan.focal_ids.iter().copied());
    a
}

/// T(t) restricted to the anchor set: content ids and length-counted feature ids.
pub(in crate::retrieval) fn step8_anchor_hits(
    t: &TurnIx,
    anchors: &DetHashSet<u32>,
) -> std::collections::BTreeSet<u32> {
    let mut out: std::collections::BTreeSet<u32> = t
        .content
        .iter()
        .copied()
        .filter(|id| anchors.contains(id))
        .collect();
    out.extend(
        t.feats
            .iter()
            .filter(|f| f.counts_len && anchors.contains(&f.id))
            .map(|f| f.id),
    );
    out
}

/// Step 8A (Kelal u-ferat, NOVEL) at HOOK A: a later same-speaker particular that refines an earlier general statement on a shared anchor inherits part of the general's rank.
pub(in crate::retrieval) fn apply_step8_kelal_u_ferat(
    ix: &Index,
    plan: &QueryPlan,
    t_turn_raw: &mut [f32],
) {
    let anchors = step8_anchor_set(ix, plan);
    if anchors.is_empty() {
        return;
    }
    let base = t_turn_raw.to_vec();
    for st in &ix.session_turns {
        if st.len() < 2 {
            continue;
        }
        for pos_j in 1..st.len() {
            let tj = st[pos_j];
            let turn_j = &ix.turns[tj];
            // v2: refinement of one's own statement is a first-person (field 0) act; assistant expansions are elaborations, not a speaker refining their own general claim.
            if turn_j.field != 0 || turn_j.is_question || base[tj] <= 0.0 {
                continue;
            }
            let hits_j = step8_anchor_hits(turn_j, &anchors);
            if hits_j.is_empty() {
                continue;
            }
            if !(turn_j.slot_entities_clean >= 1
                || turn_j.form_digit
                || turn_j.form_clock
                || turn_j.has_numeric)
            {
                continue;
            }
            let mut best: Option<(f32, usize)> = None;
            // v3: the general is the speaker's own immediately preceding turn (the particular refines what that speaker just said), not any earlier turn in a 6-turn window.
            let prev_own = st[pos_j.saturating_sub(6)..pos_j]
                .iter()
                .rev()
                .copied()
                .find(|&ti| ix.turns[ti].speaker == turn_j.speaker);
            let general: Vec<usize> = prev_own.into_iter().collect();
            for &ti in &general {
                let turn_i = &ix.turns[ti];
                if turn_i.is_question || base[ti] <= base[tj] {
                    continue;
                }
                let hits_i = step8_anchor_hits(turn_i, &anchors);
                if hits_i.is_disjoint(&hits_j) {
                    continue;
                }
                let introduces = turn_j.entities.iter().any(|e| !turn_i.entities.contains(e))
                    || (turn_j.form_digit && !turn_i.form_digit)
                    || turn_j.slot_entities_clean > turn_i.slot_entities_clean;
                if !introduces {
                    continue;
                }
                let excess = base[ti] - base[tj];
                if best.is_none_or(|(b, _)| excess > b) {
                    best = Some((excess, ti));
                }
            }
            if let Some((excess, ti)) = best {
                let src = &ix.turns[ti];
                let beta = if src.slot_entities_clean == 0 && !src.form_digit {
                    0.55
                } else {
                    0.35
                };
                t_turn_raw[tj] += beta * excess;
            }
        }
    }
}

/// Step 8B (Homeric ring composition, NOVEL) at HOOK A after 8A: when a speaker's anchored turns in a session open and close on the same stem, interior novel particulars get a lift proportional to the opener.
pub(in crate::retrieval) fn apply_step8_homeric_ring(
    ix: &Index,
    plan: &QueryPlan,
    t_turn_raw: &mut [f32],
) {
    let anchors = step8_anchor_set(ix, plan);
    if anchors.is_empty() {
        return;
    }
    let base = t_turn_raw.to_vec();
    for st in &ix.session_turns {
        // v2: the ring is a first-person (field 0) narrative frame.
        for field in 0..1usize {
            let ring: Vec<usize> = st
                .iter()
                .copied()
                .filter(|&ti| {
                    let t = &ix.turns[ti];
                    t.field == field && base[ti] > 0.0 && !step8_anchor_hits(t, &anchors).is_empty()
                })
                .collect();
            if ring.len() < 3 {
                continue;
            }
            let a = ring[0];
            let k = ring[ring.len() - 1];
            let stems_a: std::collections::BTreeSet<u32> =
                ix.turns[a].seq.iter().map(|&(_, s)| s).collect();
            let closes = ix.turns[k].seq.iter().any(|&(_, s)| stems_a.contains(&s));
            let interior = &ring[1..ring.len() - 1];
            if !closes || !interior.iter().any(|&c| !ix.turns[c].is_question) {
                continue;
            }
            let ta = &ix.turns[a];
            for &c in interior {
                let tc = &ix.turns[c];
                if tc.is_question {
                    continue;
                }
                let novel = tc
                    .content
                    .iter()
                    .filter(|id| !ta.content.contains(id))
                    .count();
                let novel_ratio = novel as f32 / tc.content.len().max(1) as f32;
                if novel_ratio >= 0.50
                    && (tc.slot_entities_clean > ta.slot_entities_clean
                        || (tc.form_digit && !ta.form_digit))
                {
                    // v3: the center may rise toward the frame, never above the opener.
                    let lifted = t_turn_raw[c] + 0.18 * base[a] * novel_ratio;
                    t_turn_raw[c] = lifted.min(base[a].max(t_turn_raw[c]));
                }
            }
        }
    }
}

/// Step 9B ingest: number of lines that open with a list marker (`1.` `2)` `- ` `* ` `•`).
pub(in crate::retrieval) fn step9_list_item_count(prose_body: &str) -> u8 {
    let mut n: u32 = 0;
    for line in prose_body.lines() {
        let l = line.trim_start();
        let digits = l.bytes().take_while(|b| b.is_ascii_digit()).count();
        let numbered = digits > 0
            && digits <= 3
            && matches!(l.as_bytes().get(digits), Some(b'.') | Some(b')'));
        if numbered || l.starts_with("- ") || l.starts_with("* ") || l.starts_with('•') {
            n += 1;
        }
    }
    n.min(u8::MAX as u32) as u8
}

/// Step 9B ingest: the first game move number at a line start ("14. Nf3", "14... e5", "3. O-O").
pub(in crate::retrieval) fn step9_first_move_num(prose_body: &str) -> u16 {
    for line in prose_body.lines() {
        let l = line.trim_start();
        let digits = l.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits == 0 || digits > 3 {
            continue;
        }
        let rest = &l[digits..];
        let Some(rest) = rest.strip_prefix("...").or_else(|| rest.strip_prefix('.')) else {
            continue;
        };
        let mv = rest.trim_start().as_bytes();
        let is_move = match mv {
            [b'O', b'-', b'O', ..] => true,
            [p, f, r, ..] if b"KQRBN".contains(p) => {
                (f.is_ascii_lowercase() && (b'a'..=b'h').contains(f))
                    || *f == b'x'
                    || (b'1'..=b'8').contains(r)
            }
            [f, r, ..] => (b'a'..=b'h').contains(f) && ((b'1'..=b'8').contains(r) || *r == b'x'),
            _ => false,
        };
        if is_move {
            if let Ok(n) = l[..digits].parse::<u16>() {
                return n;
            }
        }
    }
    0
}

/// Closed-class ordinals 1..10 for Step 9B.
pub(in crate::retrieval) fn step9_ordinal(w: &str) -> Option<u8> {
    let k = match w {
        "first" | "1st" => 1,
        "second" | "2nd" => 2,
        "third" | "3rd" => 3,
        "fourth" | "4th" => 4,
        "fifth" | "5th" => 5,
        "6th" => 6,
        "7th" => 7,
        "8th" => 8,
        "9th" => 9,
        "10th" => 10,
        _ => return None,
    };
    Some(k)
}

/// Step 9B (Method of loci) at HOOK A: "the <ordinal>" item queries lift list turns long enough to hold that slot; "after/on move N" lifts the turn that opens move N+1 (or N).
pub(in crate::retrieval) fn apply_step9_method_of_loci(
    ix: &Index,
    q_text: &str,
    t_turn_raw: &mut [f32],
) {
    let toks = raw_tokens(q_text);
    let mut ord_k: Option<u8> = None;
    let mut move_n: Option<u16> = None;
    for (i, w) in toks.iter().enumerate() {
        if i > 0 && toks[i - 1] == "the" {
            if let Some(k) = step9_ordinal(w) {
                let next = toks.get(i + 1).map(String::as_str);
                let temporal = matches!(
                    next,
                    Some("time" | "day" | "week" | "month" | "year" | "session")
                );
                if !temporal && ord_k.is_none() {
                    ord_k = Some(k);
                }
            }
        }
        if (w == "after" || w == "on") && toks.get(i + 1).is_some_and(|m| m == "move") {
            if let Some(n) = toks.get(i + 2).and_then(|n| n.parse::<u16>().ok()) {
                move_n = Some(n);
            }
        }
    }
    if let Some(k) = ord_k {
        for (ti, t) in ix.turns.iter().enumerate() {
            if !t.is_question && t_turn_raw[ti] > 0.0 && t.list_item_count >= k {
                t_turn_raw[ti] *= 1.15;
            }
        }
    }
    if let Some(n) = move_n {
        for (ti, t) in ix.turns.iter().enumerate() {
            if t_turn_raw[ti] > 0.0
                && t.first_move_num > 0
                && (t.first_move_num == n + 1 || t.first_move_num == n)
            {
                t_turn_raw[ti] *= 1.35;
            }
        }
    }
}
