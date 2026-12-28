use super::*;

/// Buried lexical peak.
pub(in crate::retrieval) fn apply_c2_buried_lexical_peak(
    ix: &Index,
    list: &mut Vec<usize>,
    t_scene: &[f32],
    t_own: &[f32],
    turn_ts: &[i64],
    k: usize,
) -> bool {
    if list.len() < 5 || k == 0 {
        return false;
    }
    let mut pool: Vec<usize> = list.clone();
    for ti in order(t_scene, turn_ts) {
        if pool.len() >= 50 {
            break;
        }
        if t_scene.get(ti).copied().unwrap_or(0.0) <= 0.0 {
            continue;
        }
        if !pool.contains(&ti) {
            pool.push(ti);
        }
    }
    if pool.is_empty() {
        return false;
    }
    let mut pool_max = f32::MIN;
    for &ti in &pool {
        let own = t_own.get(ti).copied().unwrap_or(0.0);
        if own > pool_max {
            pool_max = own;
        }
    }
    let mut peak: Option<usize> = None;
    for ti in 0..ix.turns.len() {
        if pool.contains(&ti) || ix.turns[ti].is_question || !c2_named_session(ix, ti) {
            continue;
        }
        let own = t_own.get(ti).copied().unwrap_or(0.0);
        if own <= pool_max || own <= 0.0 {
            continue;
        }
        if peak.is_some() {
            return false;
        }
        peak = Some(ti);
    }
    let Some(best) = peak else {
        return false;
    };
    let mut victim: Option<(f32, usize)> = None;
    for slot in 1..5.min(list.len()) {
        let ti = list[slot];
        if !ix.turns[ti].is_question {
            continue;
        }
        let own = t_own.get(ti).copied().unwrap_or(0.0);
        let take = match victim {
            None => true,
            Some((bow, bslot)) => own < bow || (own == bow && slot < bslot),
        };
        if take {
            victim = Some((own, slot));
        }
    }
    let Some((_, slot)) = victim else {
        return false;
    };
    let displaced = list[slot];
    list[slot] = best;
    if !list.contains(&displaced) {
        if list.len() < k {
            list.push(displaced);
        } else if !list.is_empty() {
            let last = list.len() - 1;
            list[last] = displaced;
        }
    }
    true
}

/// Anaphoric tail.
pub(in crate::retrieval) fn apply_c2_anaphoric_tail(
    ix: &Index,
    list: &mut Vec<usize>,
    t_own: &[f32],
) -> bool {
    if list.len() < 6 {
        return false;
    }
    let top_end = 5.min(list.len());
    let tail_end = 10.min(list.len());
    let mut best: Option<usize> = None;
    for slot in 5..tail_end {
        let ti = list[slot];
        if ix.turns[ti].is_question || !c2_named_session(ix, ti) {
            continue;
        }
        let own = t_own.get(ti).copied().unwrap_or(0.0);
        let take = match best {
            None => true,
            Some(bslot) => {
                let bow = t_own.get(list[bslot]).copied().unwrap_or(0.0);
                own > bow || (own == bow && slot < bslot)
            }
        };
        if take {
            best = Some(slot);
        }
    }
    let Some(bslot) = best else {
        return false;
    };
    let best_ti = list[bslot];
    if !ix.turns[best_ti].anaphoric {
        return false;
    }
    let best_own = t_own.get(best_ti).copied().unwrap_or(0.0);
    let mut top_max = f32::MIN;
    for slot in 0..top_end {
        let own = t_own.get(list[slot]).copied().unwrap_or(0.0);
        if own > top_max {
            top_max = own;
        }
    }
    if best_own <= top_max {
        return false;
    }
    let mut victim: Option<usize> = None;
    for slot in 1..top_end {
        let ti = list[slot];
        if !ix.turns[ti].is_question {
            continue;
        }
        let own = t_own.get(ti).copied().unwrap_or(0.0);
        let take = match victim {
            None => true,
            Some(vslot) => {
                let vow = t_own.get(list[vslot]).copied().unwrap_or(0.0);
                own < vow || (own == vow && slot < vslot)
            }
        };
        if take {
            victim = Some(slot);
        }
    }
    let Some(vslot) = victim else {
        return false;
    };
    list.swap(bslot, vslot);
    true
}

/// Unseated session peak.
pub(in crate::retrieval) fn apply_c2_unseated_session_peak(
    ix: &Index,
    list: &mut Vec<usize>,
    t_own: &[f32],
    k: usize,
) -> bool {
    if list.len() < 5 || k == 0 {
        return false;
    }
    let mut cap = f32::MIN;
    for &ti in list.iter() {
        let own = t_own.get(ti).copied().unwrap_or(0.0);
        if own > cap {
            cap = own;
        }
    }
    let mut peak: Option<usize> = None;
    for ti in 0..ix.turns.len() {
        if list.contains(&ti) || ix.turns[ti].is_question || !c2_named_session(ix, ti) {
            continue;
        }
        let own = t_own.get(ti).copied().unwrap_or(0.0);
        if own <= cap {
            continue;
        }
        if peak.is_some() {
            return false;
        }
        peak = Some(ti);
    }
    let Some(best) = peak else {
        return false;
    };
    let sess = ix.turns[best].session;
    let top = 5.min(list.len());
    if list[..top].iter().any(|&ti| ix.turns[ti].session == sess) {
        return false;
    }
    let mut victim: Option<usize> = None;
    for slot in 1..top {
        let ti = list[slot];
        if !ix.turns[ti].is_question {
            continue;
        }
        let own = t_own.get(ti).copied().unwrap_or(0.0);
        let take = match victim {
            None => true,
            Some(vslot) => {
                let vow = t_own.get(list[vslot]).copied().unwrap_or(0.0);
                own < vow || (own == vow && slot < vslot)
            }
        };
        if take {
            victim = Some(slot);
        }
    }
    let Some(slot) = victim else {
        return false;
    };
    let displaced = list[slot];
    list[slot] = best;
    if !list.contains(&displaced) {
        if list.len() < k {
            list.push(displaced);
        } else if !list.is_empty() {
            let last = list.len() - 1;
            list[last] = displaced;
        }
    }
    true
}
