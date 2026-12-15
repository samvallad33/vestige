//! C2 seating lane: `session_mates`.

use crate::retrieval::*;

/// Session substitution T@5 entry.
pub(in crate::retrieval) fn apply_c2_session_substitution_t5_entry(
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
    let mut cand: Option<(usize, f32)> = None;
    for (i, &tid) in list.iter().enumerate().skip(window) {
        let t = &ix.turns[tid];
        if t.speaker != "user" || c2_named_session(ix, tid) || top5_sessions.contains(&t.session) {
            continue;
        }
        let sc = t_scene.get(tid).copied().unwrap_or(0.0);
        if sc <= 0.0 {
            continue;
        }
        if cand.is_none_or(|(_, best)| sc > best) {
            cand = Some((i, sc));
        }
    }
    let Some((ci, sc_c)) = cand else {
        return false;
    };
    let mut vs: Option<(usize, f32)> = None;
    for (i, &tid) in list[..window].iter().enumerate().skip(1) {
        if ix.turns[tid].speaker != "user" {
            continue;
        }
        let sc = t_scene.get(tid).copied().unwrap_or(0.0);
        if sc > C2_XWITNESS_RATIO * sc_c {
            continue;
        }
        if vs.is_none_or(|(_, best)| sc < best) {
            vs = Some((i, sc));
        }
    }
    let Some((vs, _)) = vs else {
        return false;
    };
    if ix.turns[list[vs]].is_question {
        return false;
    }
    list.swap(vs, ci);
    true
}

/// Pool session substitution T@10 entry.
pub(in crate::retrieval) fn apply_c2_pool_session_substitution_t10_entry(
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
    if list.len() <= window {
        return false;
    }
    let k_sessions: Vec<usize> = list.iter().map(|&t| ix.turns[t].session).collect();
    // Most on-scene eligible pool user.
    let mut cand: Option<(usize, f32, i64)> = None;
    for (ti, t) in ix.turns.iter().enumerate() {
        let sc = t_scene.get(ti).copied().unwrap_or(0.0);
        if sc <= 0.0 || list.contains(&ti) {
            continue;
        }
        if t.speaker != "user" || c2_named_session(ix, ti) || k_sessions.contains(&t.session) {
            continue;
        }
        let ts = ix.session_ts.get(t.session).copied().unwrap_or(0);
        if cand.is_none_or(|(_, bs, bt)| sc > bs || (sc == bs && ts < bt)) {
            cand = Some((ti, sc, ts));
        }
    }
    let Some((cand, sc_c, _)) = cand else {
        return false;
    };
    let mut vs: Option<(usize, f32)> = None;
    for (i, &tid) in list.iter().enumerate().skip(window) {
        let sc = t_scene.get(tid).copied().unwrap_or(0.0);
        if sc > C2_XWITNESS_RATIO * sc_c {
            continue;
        }
        if vs.is_none_or(|(_, best)| sc < best) {
            vs = Some((i, sc));
        }
    }
    let Some((vs, _)) = vs else {
        return false;
    };
    if ix.turns[list[vs]].is_question {
        return false;
    }
    list[vs] = cand;
    true
}

/// Mentioned-declarative session-mate T@5 entry.
pub(in crate::retrieval) fn apply_c2_mentioned_session_mate_t5_entry(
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
    if t_scene.get(top).copied().unwrap_or(0.0) <= 0.0 {
        return false;
    }
    let window = list.len().min(C2_BULLAE_WINDOW);
    let top5_sessions: Vec<usize> = list[..window]
        .iter()
        .map(|&t| ix.turns[t].session)
        .collect();
    let mut cand: Option<(usize, f32)> = None;
    for (i, &tid) in list.iter().enumerate().skip(window) {
        let t = &ix.turns[tid];
        let sp = t.speaker.as_str();
        if t.is_question
            || sp.is_empty()
            || sp == "user"
            || sp == "assistant"
            || !c2_query_mentions_speaker(query, sp)
            || c2_speaker_conjoined(query, sp)
            || !top5_sessions.contains(&t.session)
        {
            continue;
        }
        let sc = t_scene.get(tid).copied().unwrap_or(0.0);
        if sc <= 0.0 {
            continue;
        }
        if cand.is_none_or(|(_, best)| sc > best) {
            cand = Some((i, sc));
        }
    }
    let Some((ci, sc_c)) = cand else {
        return false;
    };
    let mut vs: Option<(usize, f32)> = None;
    for (i, &tid) in list[..window].iter().enumerate().skip(1) {
        let sc = t_scene.get(tid).copied().unwrap_or(0.0);
        if sc > C2_XWITNESS_RATIO * sc_c {
            continue;
        }
        if vs.is_none_or(|(_, best)| sc < best) {
            vs = Some((i, sc));
        }
    }
    let Some((vs, _)) = vs else {
        return false;
    };
    let victim = list[vs];
    if ix.turns[victim].is_question {
        return false;
    }
    let ts_of = |ti: usize| {
        ix.session_ts
            .get(ix.turns[ti].session)
            .copied()
            .unwrap_or(0)
    };
    if ts_of(victim) < ts_of(list[ci]) {
        return false;
    }
    list.swap(vs, ci);
    true
}

/// Episode-run edge T@10 entry.
pub(in crate::retrieval) fn apply_c2_episode_run_edge_t10_entry(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    if c2_skip_base(plan, query, list, 6, true) {
        return false;
    }
    let window = list.len().min(C2_BULLAE_WINDOW);
    let sc = |t: usize| t_scene.get(t).copied().unwrap_or(0.0);
    let mut by_sess: Vec<(usize, Vec<usize>)> = Vec::new();
    for &t in list.iter() {
        let s = ix.turns[t].session;
        let p = c2_session_pos(ix, t);
        match by_sess.iter_mut().find(|(bs, _)| *bs == s) {
            Some((_, ps)) => ps.push(p),
            None => by_sess.push((s, vec![p])),
        }
    }
    let eligible = |t: usize| -> bool {
        if list.contains(&t) || sc(t) <= 0.0 || ix.turns[t].is_question {
            return false;
        }
        let sp = ix.turns[t].speaker.as_str();
        if !sp.is_empty() && sp != "user" && sp != "assistant" {
            return c2_query_mentions_speaker(query, sp) && !c2_speaker_conjoined(query, sp);
        }
        true
    };
    let mut cand: Option<usize> = None;
    for (s, ps) in by_sess.iter_mut() {
        ps.sort_unstable();
        let turns = &ix.session_turns[*s];
        let mut start = 0;
        while start < ps.len() {
            let mut end = start;
            while end + 1 < ps.len() && ps[end + 1] == ps[end] + 1 {
                end += 1;
            }
            if end > start {
                let mut edges: Vec<usize> = Vec::new();
                if ps[start] > 0 {
                    edges.push(turns[ps[start] - 1]);
                }
                if ps[end] + 1 < turns.len() {
                    edges.push(turns[ps[end] + 1]);
                }
                for t in edges {
                    if !eligible(t) {
                        continue;
                    }
                    if cand.is_none_or(|c| sc(t) > sc(c) || (sc(t) == sc(c) && t < c)) {
                        cand = Some(t);
                    }
                }
            }
            start = end + 1;
        }
    }
    let Some(cand) = cand else {
        return false;
    };
    let sc_c = sc(cand);
    let mut vs: Option<usize> = None;
    for i in window..list.len() {
        let v = list[i];
        let vsess = ix.turns[v].session;
        if sc(v) > sc_c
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
    let ts_of = |ti: usize| {
        ix.session_ts
            .get(ix.turns[ti].session)
            .copied()
            .unwrap_or(0)
    };
    if ts_of(list[vs]) < ts_of(cand) {
        return false;
    }
    list[vs] = cand;
    true
}

/// Episode-run edge T@5 entry.
pub(in crate::retrieval) fn apply_c2_episode_run_edge_t5_entry(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    if c2_skip_base(plan, query, list, 6, true) {
        return false;
    }
    let window = list.len().min(C2_BULLAE_WINDOW);
    let sc = |t: usize| t_scene.get(t).copied().unwrap_or(0.0);
    let top: Vec<usize> = list[..window].to_vec();
    let mut by_sess: Vec<(usize, Vec<usize>)> = Vec::new();
    for &t in top.iter() {
        let s = ix.turns[t].session;
        let p = c2_session_pos(ix, t);
        match by_sess.iter_mut().find(|(bs, _)| *bs == s) {
            Some((_, ps)) => ps.push(p),
            None => by_sess.push((s, vec![p])),
        }
    }
    let eligible = |t: usize| -> bool {
        if top.contains(&t) || sc(t) <= 0.0 || ix.turns[t].is_question {
            return false;
        }
        let sp = ix.turns[t].speaker.as_str();
        if !sp.is_empty() && sp != "user" && sp != "assistant" {
            return c2_query_mentions_speaker(query, sp) && !c2_speaker_conjoined(query, sp);
        }
        true
    };
    let mut cand: Option<usize> = None;
    for (s, ps) in by_sess.iter_mut() {
        ps.sort_unstable();
        let turns = &ix.session_turns[*s];
        let mut start = 0;
        while start < ps.len() {
            let mut end = start;
            while end + 1 < ps.len() && ps[end + 1] == ps[end] + 1 {
                end += 1;
            }
            if end > start {
                let mut edges: Vec<usize> = Vec::new();
                if ps[start] > 0 {
                    edges.push(turns[ps[start] - 1]);
                }
                if ps[end] + 1 < turns.len() {
                    edges.push(turns[ps[end] + 1]);
                }
                for t in edges {
                    if !eligible(t) {
                        continue;
                    }
                    if cand.is_none_or(|c| sc(t) > sc(c) || (sc(t) == sc(c) && t < c)) {
                        cand = Some(t);
                    }
                }
            }
            start = end + 1;
        }
    }
    let Some(cand) = cand else {
        return false;
    };
    let sc_c = sc(cand);
    let mut vs: Option<usize> = None;
    for i in 1..window {
        let v = list[i];
        let vsess = ix.turns[v].session;
        if sc(v) > sc_c
            || c2_session_pos(ix, v) == 0
            || top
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
    let ts_of = |ti: usize| {
        ix.session_ts
            .get(ix.turns[ti].session)
            .copied()
            .unwrap_or(0)
    };
    if ts_of(list[vs]) < ts_of(cand) {
        return false;
    }
    match list.iter().position(|&t| t == cand) {
        Some(ci) => list.swap(vs, ci),
        None => list[vs] = cand,
    }
    true
}

/// Neighbor-pair T@5 entry.
pub(in crate::retrieval) fn apply_c2_neighbor_pair_t5_entry(
    ix: &Index,
    plan: &QueryPlan,
    query: &str,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    if c2_skip_base(plan, query, list, 6, true) {
        return false;
    }
    let head_sp = ix.turns[list[0]].speaker.as_str();
    if head_sp.is_empty() || head_sp == "user" || head_sp == "assistant" {
        return false;
    }
    let window = list.len().min(C2_BULLAE_WINDOW);
    let sc = |t: usize| t_scene.get(t).copied().unwrap_or(0.0);
    let top: Vec<usize> = list[..window].to_vec();
    let mut cand: Option<usize> = None;
    for &x in top.iter() {
        let turns = &ix.session_turns[ix.turns[x].session];
        let p = c2_session_pos(ix, x);
        let mut nbs: Vec<usize> = Vec::new();
        if p > 0 {
            nbs.push(turns[p - 1]);
        }
        if p + 1 < turns.len() {
            nbs.push(turns[p + 1]);
        }
        for t in nbs {
            if top.contains(&t)
                || !list[window..].contains(&t)
                || sc(t) <= 0.0
                || ix.turns[t].is_question
            {
                continue;
            }
            let sp = ix.turns[t].speaker.as_str();
            if !sp.is_empty() && sp != "user" && sp != "assistant" {
                if !c2_query_mentions_speaker(query, sp) || c2_speaker_conjoined(query, sp) {
                    continue;
                }
            }
            if cand.is_none_or(|c| sc(t) > sc(c) || (sc(t) == sc(c) && t < c)) {
                cand = Some(t);
            }
        }
    }
    let Some(cand) = cand else {
        return false;
    };
    let sc_c = sc(cand);
    let mut vs: Option<usize> = None;
    for i in 1..window {
        let v = list[i];
        let vsess = ix.turns[v].session;
        if sc(v) > sc_c
            || c2_session_pos(ix, v) == 0
            || top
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
    let ts_of = |ti: usize| {
        ix.session_ts
            .get(ix.turns[ti].session)
            .copied()
            .unwrap_or(0)
    };
    if ts_of(list[vs]) < ts_of(cand) {
        return false;
    }
    let Some(ci) = list.iter().position(|&t| t == cand) else {
        return false;
    };
    list.swap(vs, ci);
    true
}

/// Assistant-reply T@5 entry, for assistant-attribution questions only (the question asks what the assistant said), which every other C2 seat skips.
pub(in crate::retrieval) fn apply_c2_assistant_reply_t5_entry(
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
    let adjacent = |a: usize, b: usize| {
        ix.turns[a].session == ix.turns[b].session
            && c2_session_pos(ix, a).abs_diff(c2_session_pos(ix, b)) == 1
    };
    let mut cand: Option<usize> = None;
    for i in window..list.len() {
        let c = list[i];
        if ix.turns[c].speaker != "assistant" || sc(c) <= 0.0 {
            continue;
        }
        if !list[..window]
            .iter()
            .any(|&u| ix.turns[u].speaker == "user" && adjacent(u, c))
        {
            continue;
        }
        if cand.is_none_or(|b| sc(c) > sc(list[b])) {
            cand = Some(i);
        }
    }
    let Some(ci) = cand else {
        return false;
    };
    let c = list[ci];
    let ts_of = |ti: usize| {
        ix.session_ts
            .get(ix.turns[ti].session)
            .copied()
            .unwrap_or(0)
    };
    let mut vs: Option<usize> = None;
    for i in 1..window {
        let v = list[i];
        if ix.turns[v].speaker != "user" || sc(v) > sc(c) || adjacent(v, c) || ts_of(v) < ts_of(c) {
            continue;
        }
        if vs.is_none_or(|b| sc(v) <= sc(list[b])) {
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
