//! C2 seating lane: `openers`.

use crate::retrieval::*;

/// Cross-session opener seat.
fn apply_c2_opener_seat_inner(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
    same_session: bool,
) -> bool {
    if c2_skip_base(plan, query, list, 2, false) {
        return false;
    }
    let Some(&top) = list.first() else {
        return false;
    };
    let Some(t_top) = ix.turns.get(top) else {
        return false;
    };
    if t_top.speaker != "user"
        || (same_session && t_top.is_question)
        || c2_named_session(ix, top)
        || c2_session_pos(ix, top) < 1
    {
        return false;
    }
    let sc_top = t_scene.get(top).copied().unwrap_or(0.0);
    if sc_top <= 0.0 {
        return false;
    }
    let window = list.len().min(C2_BULLAE_WINDOW);
    for i in 1..window {
        let Some(&cand) = list.get(i) else {
            continue;
        };
        let Some(t) = ix.turns.get(cand) else {
            continue;
        };
        let sess_bad = if same_session {
            t.is_question || t.session != t_top.session
        } else {
            t.session == t_top.session
        };
        if t.speaker != "user"
            || sess_bad
            || c2_named_session(ix, cand)
            || c2_session_pos(ix, cand) != 0
            || (t_top.form_digit && !t.form_digit)
            || t_scene.get(cand).copied().unwrap_or(0.0) < C2_XWITNESS_RATIO * sc_top
        {
            continue;
        }
        list.remove(i);
        list.insert(0, cand);
        return true;
    }
    false
}

pub(in crate::retrieval) fn apply_c2_cross_opener_seat(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    apply_c2_opener_seat_inner(ix, plan, query, list, t_scene, false)
}

/// Same-session opener seat: mid-session declarative user head yields to same-session user opener.
pub(in crate::retrieval) fn apply_c2_same_opener_seat(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    apply_c2_opener_seat_inner(ix, plan, query, list, t_scene, true)
}

/// Cross-session opener-pair seat.
pub(in crate::retrieval) fn apply_c2_cross_opener_pair_seat(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    if c2_skip_base(plan, query, list, 2, false) {
        return false;
    }
    let top = list[0];
    if ix.turns[top].speaker != "user" || c2_named_session(ix, top) || c2_session_pos(ix, top) != 0
    {
        return false;
    }
    let sc_top = t_scene.get(top).copied().unwrap_or(0.0);
    if sc_top <= 0.0 {
        return false;
    }
    let window = list.len().min(C2_BULLAE_WINDOW);
    for i in 1..window {
        let cand = list[i];
        let t = &ix.turns[cand];
        if t.speaker != "user"
            || t.session == ix.turns[top].session
            || c2_named_session(ix, cand)
            || c2_session_pos(ix, cand) != 0
        {
            continue;
        }
        if t_scene.get(cand).copied().unwrap_or(0.0) < sc_top {
            continue;
        }
        let Some(members) = ix.session_turns.get(t.session) else {
            continue;
        };
        let Some(&reply) = members.get(1) else {
            continue;
        };
        if ix.turns[reply].speaker != "assistant" {
            continue;
        }
        if !list[..window].contains(&reply) {
            continue;
        }
        list.remove(i);
        list.insert(0, cand);
        return true;
    }
    false
}

/// Answered-opener declarative seat.
pub(in crate::retrieval) fn apply_c2_answered_opener_decl_seat(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    if c2_skip_base(plan, query, list, 2, false) {
        return false;
    }
    let top = list[0];
    if ix.turns[top].speaker != "user"
        || !ix.turns[top].is_question
        || c2_named_session(ix, top)
        || c2_session_pos(ix, top) != 0
    {
        return false;
    }
    let sc_top = t_scene.get(top).copied().unwrap_or(0.0);
    if sc_top <= 0.0 {
        return false;
    }
    let window = list.len().min(C2_BULLAE_WINDOW);
    let Some(members) = ix.session_turns.get(ix.turns[top].session) else {
        return false;
    };
    let Some(&reply) = members.get(1) else {
        return false;
    };
    if ix.turns[reply].speaker != "assistant" || !list[..window].contains(&reply) {
        return false;
    }
    for i in 1..window {
        let cand = list[i];
        let t = &ix.turns[cand];
        if t.speaker != "user"
            || t.is_question
            || t.session == ix.turns[top].session
            || c2_named_session(ix, cand)
            || c2_session_pos(ix, cand) != 0
        {
            continue;
        }
        if t_scene.get(cand).copied().unwrap_or(0.0) < sc_top {
            continue;
        }
        list.remove(i);
        list.insert(0, cand);
        return true;
    }
    false
}

/// Solo earlier-opener seat.
pub(in crate::retrieval) fn apply_c2_solo_earlier_opener_seat(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    if c2_skip_base(plan, query, list, 2, false) {
        return false;
    }
    let top = list[0];
    if ix.turns[top].speaker != "user" || c2_named_session(ix, top) || c2_session_pos(ix, top) != 0
    {
        return false;
    }
    let sc_top = t_scene.get(top).copied().unwrap_or(0.0);
    if sc_top <= 0.0 {
        return false;
    }
    let ts_top = ix
        .session_ts
        .get(ix.turns[top].session)
        .copied()
        .unwrap_or(0);
    if ts_top <= 0 {
        return false;
    }
    let window = list.len().min(C2_BULLAE_WINDOW);
    let top_sess = ix.turns[top].session;
    if list[1..window]
        .iter()
        .any(|&t| ix.turns[t].session == top_sess)
    {
        return false;
    }
    for i in 1..window {
        let cand = list[i];
        let t = &ix.turns[cand];
        if t.speaker != "user"
            || t.session == top_sess
            || c2_named_session(ix, cand)
            || c2_session_pos(ix, cand) != 0
        {
            continue;
        }
        if t_scene.get(cand).copied().unwrap_or(0.0) < sc_top {
            continue;
        }
        let ts_cand = ix.session_ts.get(t.session).copied().unwrap_or(0);
        if ts_cand <= 0 || ts_cand >= ts_top {
            continue;
        }
        list.remove(i);
        list.insert(0, cand);
        return true;
    }
    false
}

/// Pool opener T@10 entry.
pub(in crate::retrieval) fn apply_c2_pool_opener_t10_entry(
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
    if list.len() <= window {
        return false;
    }
    let k = list.len();
    let head_sess = ix.turns[top].session;
    let head_pos = c2_session_pos(ix, top);
    let mut vs = None;
    for i in window..k {
        let tid = list[i];
        if ix.turns[tid].speaker != "assistant" || c2_named_session(ix, tid) {
            continue;
        }
        let sess = ix.turns[tid].session;
        if list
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
        if !list
            .iter()
            .any(|&u| u != tid && ix.turns[u].speaker == "user" && ix.turns[u].session == sess)
        {
            continue;
        }
        vs = Some(i);
    }
    let Some(vs) = vs else {
        return false;
    };
    let sc_v = t_scene.get(list[vs]).copied().unwrap_or(0.0);
    if sc_v <= 0.0 {
        return false;
    }
    let turn_ts: Vec<i64> = ix
        .turns
        .iter()
        .map(|t| ix.session_ts.get(t.session).copied().unwrap_or(0))
        .collect();
    for ti in order(t_scene, &turn_ts) {
        if list.contains(&ti) || t_scene.get(ti).copied().unwrap_or(0.0) <= 0.0 {
            continue;
        }
        let t = &ix.turns[ti];
        if t.speaker != "user" || c2_named_session(ix, ti) || c2_session_pos(ix, ti) != 0 {
            continue;
        }
        if t_scene.get(ti).copied().unwrap_or(0.0) < sc_v {
            continue;
        }
        if !c2_s5_replace_preserved(ix, list, vs, ti) {
            continue;
        }
        list[vs] = ti;
        return true;
    }
    false
}

/// Same-session opener T@5 entry.
pub(in crate::retrieval) fn apply_c2_same_session_opener_t5_entry(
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
        if t.speaker != "user"
            || c2_named_session(ix, cand)
            || c2_session_pos(ix, cand) != 0
            || !top5_sessions.contains(&t.session)
            || t_scene.get(cand).copied().unwrap_or(0.0) <= 0.0
        {
            continue;
        }
        cand_slot = Some(i);
        break;
    }
    let Some(ci) = cand_slot else {
        return false;
    };
    let cand_sess = ix.turns[list[ci]].session;
    let mut vs = None;
    for (i, &tid) in list[..window].iter().enumerate() {
        if ix.turns[tid].speaker != "assistant" || ix.turns[tid].session != cand_sess {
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

/// Late opener T@5 entry.
pub(in crate::retrieval) fn apply_c2_late_opener_t5_entry(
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
    if t_scene.get(top).copied().unwrap_or(0.0) <= 0.0 {
        return false;
    }
    let window = list.len().min(C2_BULLAE_WINDOW);
    let top5_sessions: Vec<usize> = list[..window]
        .iter()
        .map(|&t| ix.turns[t].session)
        .collect();
    let mut cand_slot = None;
    for i in window..list.len() {
        let cand = list[i];
        let t = &ix.turns[cand];
        if t.speaker != "user"
            || c2_named_session(ix, cand)
            || c2_session_pos(ix, cand) != 0
            || !top5_sessions.contains(&t.session)
            || t_scene.get(cand).copied().unwrap_or(0.0) <= 0.0
        {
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

/// Head-session opener T@5 entry.
pub(in crate::retrieval) fn apply_c2_head_session_opener_t5_entry(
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
    if t_scene.get(top).copied().unwrap_or(0.0) <= 0.0 {
        return false;
    }
    let head_sess = ix.turns[top].session;
    let window = list.len().min(C2_BULLAE_WINDOW);
    let mut cand_slot = None;
    for i in window..list.len() {
        let cand = list[i];
        let t = &ix.turns[cand];
        if t.speaker == "user"
            && t.session == head_sess
            && c2_session_pos(ix, cand) == 0
            && t_scene.get(cand).copied().unwrap_or(0.0) > 0.0
        {
            cand_slot = Some(i);
            break;
        }
    }
    let Some(ci) = cand_slot else {
        return false;
    };
    let sc_c = t_scene.get(list[ci]).copied().unwrap_or(0.0);
    let mut vs: Option<(usize, f32)> = None;
    for (i, &tid) in list[..window].iter().enumerate().skip(1) {
        if ix.turns[tid].speaker != "user" || ix.turns[tid].session == head_sess {
            continue;
        }
        let sc = t_scene.get(tid).copied().unwrap_or(0.0);
        if sc > sc_c {
            continue;
        }
        if vs.is_none_or(|(_, best)| sc < best) {
            vs = Some((i, sc));
        }
    }
    let Some((vs, _)) = vs else {
        return false;
    };
    if !c2_s5_membership_preserved(ix, list, vs, ci) {
        return false;
    }
    list.swap(vs, ci);
    true
}
