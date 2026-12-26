use super::*;

#[inline]
pub(super) fn score_at_q16(v: crate::retrieval::rank::context::Q16Scores<'_>, idx: usize) -> u64 {
    v.at_u64(idx)
}

pub(super) fn seat_known_slot0(turns: &mut Vec<usize>, win_slot: usize, k: usize) {
    if win_slot < 5 {
        if let Some(sub) = turns.get_mut(..=win_slot) {
            sub.rotate_right(1);
        }
    } else {
        let win_ti = turns.remove(win_slot);
        turns.insert(0, win_ti);
        turns.truncate(k.max(5));
    }
}

pub(super) fn seat_turn_at_slot0(turns: &mut Vec<usize>, win_ti: usize, k: usize) {
    if let Some(win_slot) = turns.iter().position(|&x| x == win_ti) {
        seat_known_slot0(turns, win_slot, k);
    } else {
        turns.insert(0, win_ti);
        turns.truncate(k.max(5));
    }
}

pub(super) fn sync_top5_session_rotate(sessions: &mut [usize], win_sess: usize, s0: usize) {
    if win_sess != s0 {
        let sw = sessions.len().min(5);
        if let Some(spos) = sessions
            .get(..sw)
            .and_then(|sl| sl.iter().position(|&s| s == win_sess))
            && spos > 0
            && let Some(sub) = sessions.get_mut(..=spos)
        {
            sub.rotate_right(1);
        }
    }
}

pub(super) fn collect_top_user_cands(
    ix: &Index,
    turns: &[usize],
    sessions: &[usize],
    t0: usize,
    n_sess: usize,
) -> Vec<usize> {
    let mut out: Vec<usize> = turns.iter().copied().skip(1).take(9).collect();
    for &si in sessions.iter().take(n_sess) {
        if let Some(st) = ix.session_turns.get(si) {
            for &ti in st {
                if let Some(tr) = ix.turns.get(ti)
                    && ti != t0
                    && tr.field == 0
                    && !tr.is_backchannel
                    && !tr.is_standing_policy
                    && !out.contains(&ti)
                {
                    out.push(ti);
                }
            }
        }
    }
    out
}

pub(super) fn turn_has_revision_cue(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    if low.contains("no longer") || low.contains("instead of") || low.contains("rather than") {
        return true;
    }
    raw_tokens(&low)
        .iter()
        .any(|w| in_closed_toks_1(w.as_str()))
}

pub(super) fn turns_share_rare_slot_anchor(ix: &Index, t_a: usize, t_b: usize) -> bool {
    let ns = ix.session_turns.len().max(1);
    let hub_df = ((ns / 3).clamp(4, 32)) as u32;
    let a = &ix.turns[t_a];
    let b = &ix.turns[t_b];
    if a.entities
        .iter()
        .any(|e| b.entities.contains(e) && ix.s_stats.df.get(e).copied().unwrap_or(0) <= hub_df)
    {
        return true;
    }
    a.content.iter().any(|c| {
        b.content.contains(c) && (1..=hub_df).contains(&ix.s_stats.df.get(c).copied().unwrap_or(0))
    })
}

#[inline]
pub(super) fn in_closed_set_1(k: impl AsRef<str>) -> bool {
    const S: &[&str] = &[
        "a", "an", "are", "at", "could", "did", "do", "does", "for", "from", "had", "has", "have",
        "in", "is", "may", "might", "on", "should", "the", "to", "was", "were", "will", "with",
        "would",
    ];
    S.binary_search(&k.as_ref()).is_ok()
}

#[inline]
pub(super) fn in_closed_toks_1(s: &str) -> bool {
    const S: &[&str] = &[
        "actually", "adjusted", "anymore", "changed", "extended", "instead", "replaced", "revised",
        "switched", "updated", "updating",
    ];
    const L: &[&str] = &["decreased", "increased", "postponed", "rescheduled"];
    S.binary_search(&s).is_ok() || L.binary_search(&s).is_ok()
}

#[inline]
pub(super) fn match_closed_chain_2(s: &str) -> bool {
    const S: &[&str] = &[
        "did i ", "did we ", "have i ", "was i ", "i said ", "i shared",
    ];
    const L: &[&str] = &["i mentioned", "i told you"];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn match_closed_chain_3(s: &str) -> bool {
    const S: &[&str] = &["suggest", "prefer", "i'd like"];
    const L: &[&str] = &[
        "recommend",
        "i would like",
        "i'm looking",
        "i'm working",
        "i'm planning",
        "can you help me",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}
