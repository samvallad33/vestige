//! C2 seating lane: `speakers`.

use crate::retrieval::*;

/// Assistant-attribution left-out-session opener T@10 entry, for assistant-attribution questions only (outside the C2 skip, beside #43).
pub(in crate::retrieval) fn apply_c2_attribution_unseated_opener_t10_entry(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    if c2_skip_base(plan, query, list, 6, true) {
        return false;
    }
    let top = list[0];
    let head_sp = ix.turns[top].speaker.as_str();
    if (head_sp != "user" && head_sp != "assistant") || c2_named_session(ix, top) {
        return false;
    }
    let window = list.len().min(C2_BULLAE_WINDOW);
    let sc = |t: usize| t_scene.get(t).copied().unwrap_or(0.0);
    let ts_of = |ti: usize| {
        ix.session_ts
            .get(ix.turns[ti].session)
            .copied()
            .unwrap_or(0)
    };
    let k_sessions: Vec<usize> = list.iter().map(|&t| ix.turns[t].session).collect();
    let mut cand: Option<usize> = None;
    for (ti, t) in ix.turns.iter().enumerate() {
        if sc(ti) <= 0.0
            || t.is_question
            || c2_session_pos(ix, ti) != 0
            || k_sessions.contains(&t.session)
        {
            continue;
        }
        let tsp = t.speaker.as_str();
        if (tsp != "user" && tsp != "assistant") || c2_named_session(ix, ti) {
            continue;
        }
        // Exact scene ties go to the earliest session (the original attestation; a later session repeating the opener scores the same), the #37 tie rule.
        if cand.is_none_or(|c| sc(ti) > sc(c) || (sc(ti) == sc(c) && ts_of(ti) < ts_of(c))) {
            cand = Some(ti);
        }
    }
    let Some(cand) = cand else {
        return false;
    };
    let mut vs: Option<usize> = None;
    for i in window..list.len() {
        let v = list[i];
        let vsess = ix.turns[v].session;
        if sc(v) > sc(cand)
            || list
                .iter()
                .filter(|&&t| ix.turns[t].session == vsess)
                .count()
                != 1
        {
            continue;
        }
        if vs.is_none_or(|b| sc(v) <= sc(list[b])) {
            vs = Some(i);
        }
    }
    let Some(vs) = vs else {
        return false;
    };
    if ts_of(list[vs]) < ts_of(cand) {
        return false;
    }
    list[vs] = cand;
    true
}

/// True when the padded query contains the speaker's name as a whole token.
pub(in crate::retrieval) fn c2_query_mentions_speaker(query: &str, speaker: &str) -> bool {
    if speaker.is_empty() || speaker == "user" || speaker == "assistant" {
        return false;
    }
    let padded = word_padded(query);
    let sp = speaker.to_ascii_lowercase();
    // word_padded keeps a possessive apostrophe ("Melanie's" -> " melanie's ").
    padded.contains(&format!(" {sp} "))
        || padded.contains(&format!(" {sp}'s "))
        || padded.contains(&format!(" {sp}’s "))
}

/// True when a mentioned speaker is conjoined with someone else ("X and Y").
pub(in crate::retrieval) fn c2_speaker_conjoined(query: &str, speaker: &str) -> bool {
    if speaker.is_empty() {
        return false;
    }
    let padded = word_padded(query);
    let sp = speaker.to_ascii_lowercase();
    padded.contains(&format!(" {sp} and ")) || padded.contains(&format!(" and {sp} "))
}

/// Queried-speaker reply seat.
fn apply_c2_queried_speaker_adj(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
    head_question: bool,
    forward: bool,
    cand_decl_only: bool,
) -> bool {
    if c2_skip_base(plan, query, list, 2, true) {
        return false;
    }
    let Some(&top) = list.first() else {
        return false;
    };
    let Some(t_top) = ix.turns.get(top) else {
        return false;
    };
    let head_sp = t_top.speaker.as_str();
    if head_sp.is_empty()
        || head_sp == "user"
        || head_sp == "assistant"
        || t_top.is_question != head_question
        || c2_query_mentions_speaker(query, head_sp)
        || t_scene.get(top).copied().unwrap_or(0.0) <= 0.0
    {
        return false;
    }
    let Some(members) = ix.session_turns.get(t_top.session) else {
        return false;
    };
    let Some(pos) = members.iter().position(|&m| m == top) else {
        return false;
    };
    let adj_idx = if forward {
        pos.checked_add(1)
    } else {
        pos.checked_sub(1)
    };
    let Some(&cand) = adj_idx.and_then(|idx| members.get(idx)) else {
        return false;
    };
    let Some(t_cand) = ix.turns.get(cand) else {
        return false;
    };
    let csp = t_cand.speaker.as_str();
    if (cand_decl_only && t_cand.is_question)
        || !c2_query_mentions_speaker(query, csp)
        || c2_speaker_conjoined(query, csp)
    {
        return false;
    }
    let window = list.len().min(C2_BULLAE_WINDOW);
    let Some(slot) = list
        .get(..window)
        .and_then(|sl| sl.iter().position(|&t| t == cand))
    else {
        return false;
    };
    if slot == 0 {
        return false;
    }
    list.remove(slot);
    list.insert(0, cand);
    true
}

pub(in crate::retrieval) fn apply_c2_queried_speaker_seat(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    apply_c2_queried_speaker_adj(ix, plan, query, list, t_scene, true, true, false)
}

/// Queried-speaker previous seat.
pub(in crate::retrieval) fn apply_c2_queried_speaker_prev_seat(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    apply_c2_queried_speaker_adj(ix, plan, query, list, t_scene, false, false, true)
}

/// Queried-speaker T@5 entry.
pub(in crate::retrieval) fn apply_c2_queried_speaker_t5_entry(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    if c2_skip_base(plan, query, list, 6, true) {
        return false;
    }
    let top = list[0];
    let head_sp = ix.turns[top].speaker.as_str();
    if head_sp.is_empty() || head_sp == "user" || head_sp == "assistant" {
        return false;
    }
    let sc_top = t_scene.get(top).copied().unwrap_or(0.0);
    if sc_top <= 0.0 {
        return false;
    }
    let window = list.len().min(C2_BULLAE_WINDOW);
    let mut cand_slot = None;
    for i in window..list.len() {
        let cand = list[i];
        let t = &ix.turns[cand];
        let csp = t.speaker.as_str();
        if t.is_question
            || !c2_query_mentions_speaker(query, csp)
            || c2_speaker_conjoined(query, csp)
        {
            continue;
        }
        if t_scene.get(cand).copied().unwrap_or(0.0) < C2_XWITNESS_RATIO * sc_top {
            continue;
        }
        cand_slot = Some(i);
        break;
    }
    let Some(ci) = cand_slot else {
        return false;
    };
    let mut vs = None;
    for (i, &tid) in list[..window].iter().enumerate() {
        let sp = ix.turns[tid].speaker.as_str();
        if sp.is_empty() || sp == "user" || sp == "assistant" {
            continue;
        }
        if c2_query_mentions_speaker(query, sp) {
            continue;
        }
        vs = Some(i);
    }
    let Some(vs) = vs else {
        return false;
    };
    if !c2_s5_membership_preserved(ix, list, vs, ci) {
        return false;
    }
    list.swap(vs, ci);
    true
}

/// Queried-speaker question-head previous seat.
pub(in crate::retrieval) fn apply_c2_queried_speaker_qhead_prev_seat(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    apply_c2_queried_speaker_adj(ix, plan, query, list, t_scene, true, false, false)
}

/// Same-session user T@5 entry.
pub(in crate::retrieval) fn apply_c2_same_session_user_t5_entry(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    if c2_skip_base(plan, query, list, 6, true) {
        return false;
    }
    let top = list[0];
    let head_sp = ix.turns[top].speaker.as_str();
    if (head_sp != "user" && head_sp != "assistant") || c2_named_session(ix, top) {
        return false;
    }
    let sc_top = t_scene.get(top).copied().unwrap_or(0.0);
    if sc_top <= 0.0 {
        return false;
    }
    let window = list.len().min(C2_BULLAE_WINDOW);
    let mut top5_sessions = Vec::new();
    for &tid in &list[..window] {
        let s = ix.turns[tid].session;
        if !top5_sessions.contains(&s) {
            top5_sessions.push(s);
        }
    }
    let mut cand_slot = None;
    for i in window..list.len() {
        let cand = list[i];
        let t = &ix.turns[cand];
        if t.speaker != "user" {
            continue;
        }
        if !top5_sessions.contains(&t.session) {
            continue;
        }
        let cand_pos = c2_session_pos(ix, cand);
        let opener = cand_pos == 0;
        let later = list[..window]
            .iter()
            .any(|&tid| ix.turns[tid].session == t.session && c2_session_pos(ix, tid) < cand_pos);
        if !opener && !later {
            continue;
        }
        if t_scene.get(cand).copied().unwrap_or(0.0) <= 0.0 {
            continue;
        }
        cand_slot = Some(i);
        break;
    }
    let Some(ci) = cand_slot else {
        return false;
    };
    let mut vs = None;
    for (i, &tid) in list[..window].iter().enumerate() {
        if ix.turns[tid].speaker == "assistant" {
            vs = Some(i);
        }
    }
    let Some(vs) = vs else {
        return false;
    };
    if !c2_s5_membership_preserved(ix, list, vs, ci) {
        return false;
    }
    list.swap(vs, ci);
    true
}

/// Cross-session user-opener T@5 entry.
pub(in crate::retrieval) fn apply_c2_cross_session_user_t5_entry(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    if c2_skip_base(plan, query, list, 6, true) {
        return false;
    }
    let top = list[0];
    let head_sp = ix.turns[top].speaker.as_str();
    if (head_sp != "user" && head_sp != "assistant") || c2_named_session(ix, top) {
        return false;
    }
    let sc_top = t_scene.get(top).copied().unwrap_or(0.0);
    if sc_top <= 0.0 {
        return false;
    }
    let window = list.len().min(C2_BULLAE_WINDOW);
    let mut top5_sessions = Vec::new();
    for &tid in &list[..window] {
        let s = ix.turns[tid].session;
        if !top5_sessions.contains(&s) {
            top5_sessions.push(s);
        }
    }
    let head_sess = ix.turns[top].session;
    let head_pos = c2_session_pos(ix, top);
    let mut cand_slot = None;
    for i in window..list.len() {
        let cand = list[i];
        let t = &ix.turns[cand];
        if t.speaker != "user" {
            continue;
        }
        if top5_sessions.contains(&t.session) {
            continue;
        }
        if c2_session_pos(ix, cand) != 0 {
            continue;
        }
        if t_scene.get(cand).copied().unwrap_or(0.0) <= 0.0 {
            continue;
        }
        cand_slot = Some(i);
        break;
    }
    let Some(ci) = cand_slot else {
        return false;
    };
    let mut vs = None;
    for (i, &tid) in list[..window].iter().enumerate() {
        if ix.turns[tid].speaker != "assistant" {
            continue;
        }
        let sess = ix.turns[tid].session;
        if list[..window]
            .iter()
            .filter(|&&u| ix.turns[u].session == sess)
            .count()
            < 2
        {
            continue;
        }
        if sess == head_sess && c2_session_pos(ix, tid) == head_pos + 1 {
            continue;
        }
        vs = Some(i);
    }
    let Some(vs) = vs else {
        return false;
    };
    if !c2_s5_membership_preserved(ix, list, vs, ci) {
        return false;
    }
    list.swap(vs, ci);
    true
}

pub(in crate::retrieval) fn apply_c2_queried_speaker_first_seat(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    if c2_skip_base(plan, query, list, 2, true) {
        return false;
    }
    let top = list[0];
    let head_sp = ix.turns[top].speaker.as_str();
    if head_sp.is_empty()
        || head_sp == "user"
        || head_sp == "assistant"
        || c2_query_mentions_speaker(query, head_sp)
        || c2_speaker_conjoined(query, head_sp)
    {
        return false;
    }
    let sc_top = t_scene.get(top).copied().unwrap_or(0.0);
    if sc_top <= 0.0 {
        return false;
    }
    let window = list.len().min(C2_BULLAE_WINDOW);
    let mut cand_slot = None;
    for i in 1..window {
        let cand = list[i];
        let csp = ix.turns[cand].speaker.as_str();
        if csp.is_empty()
            || csp == "user"
            || csp == "assistant"
            || !c2_query_mentions_speaker(query, csp)
            || c2_speaker_conjoined(query, csp)
        {
            continue;
        }
        if t_scene.get(cand).copied().unwrap_or(0.0) <= 0.0 {
            continue;
        }
        if c2_first_same_speaker(ix, cand) != Some(cand) {
            continue;
        }
        cand_slot = Some(i);
        break;
    }
    let Some(slot) = cand_slot else {
        return false;
    };
    let cand = list.remove(slot);
    list.insert(0, cand);
    true
}

/// Queried-speaker first-in-session T@5 entry.
pub(in crate::retrieval) fn apply_c2_queried_speaker_first_t5_entry(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    if c2_skip_base(plan, query, list, 6, true) {
        return false;
    }
    let top = list[0];
    let head_sp = ix.turns[top].speaker.as_str();
    if head_sp.is_empty() || head_sp == "user" || head_sp == "assistant" {
        return false;
    }
    let sc_top = t_scene.get(top).copied().unwrap_or(0.0);
    if sc_top <= 0.0 {
        return false;
    }
    let window = list.len().min(C2_BULLAE_WINDOW);
    let mut cand_slot = None;
    for i in window..list.len() {
        let cand = list[i];
        let t = &ix.turns[cand];
        let csp = t.speaker.as_str();
        if csp.is_empty()
            || csp == "user"
            || csp == "assistant"
            || !c2_query_mentions_speaker(query, csp)
            || c2_speaker_conjoined(query, csp)
        {
            continue;
        }
        let sc = t_scene.get(cand).copied().unwrap_or(0.0);
        if sc <= 0.0 {
            continue;
        }
        if c2_first_same_speaker(ix, cand) != Some(cand) {
            continue;
        }
        if t.is_question && sc < C2_XWITNESS_RATIO * sc_top {
            continue;
        }
        cand_slot = Some(i);
        break;
    }
    let Some(ci) = cand_slot else {
        return false;
    };
    let mut vs = None;
    for (i, &tid) in list[..window].iter().enumerate() {
        let sp = ix.turns[tid].speaker.as_str();
        if sp.is_empty() || sp == "user" || sp == "assistant" {
            continue;
        }
        if c2_query_mentions_speaker(query, sp) {
            continue;
        }
        vs = Some(i);
    }
    let Some(vs) = vs else {
        return false;
    };
    if !c2_s5_membership_preserved(ix, list, vs, ci) {
        return false;
    }
    list.swap(vs, ci);
    true
}
