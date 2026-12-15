//! C2 seating lane: `step35_mill`.

use crate::retrieval::*;

/// Mill's method of agreement (Step 35).
pub(in crate::retrieval) fn apply_c2_step35_mill_agreement(
    ix: &Index,
    plan: &QueryPlan,
    list: &mut Vec<usize>,
    t_scene: &[f32],
) -> bool {
    if list.len() < 2 {
        return false;
    }
    let anchors = c2_surface_anchor_ids(ix, plan);
    if anchors.is_empty() {
        return false;
    }
    let pool = c2_dump_pool(ix, list, t_scene);
    let posts = |ti: usize, id: u32| {
        let t = &ix.turns[ti];
        t.content.contains(&id) || t.feats.iter().any(|f| f.id == id)
    };
    let mut common: DetHashSet<usize> = DetHashSet::default();
    let mut started = false;
    for &id in &anchors {
        let mut sessions: DetHashSet<usize> = DetHashSet::default();
        for &ti in &pool {
            if posts(ti, id) {
                sessions.insert(ix.turns[ti].session);
            }
        }
        if sessions.is_empty() {
            return false;
        }
        if !started {
            common = sessions;
            started = true;
        } else {
            common.retain(|s| sessions.contains(s));
        }
        if common.is_empty() {
            return false;
        }
    }
    if common.len() != 1 {
        return false;
    }
    let agree = match common.iter().next() {
        Some(&s) => s,
        None => return false,
    };
    let head = list[0];
    if ix.turns[head].session == agree {
        return false;
    }
    let head_has: Vec<bool> = anchors.iter().map(|&id| posts(head, id)).collect();
    let head_any = head_has.iter().copied().any(|h| h);
    let head_speaker = ix.turns[head].speaker.clone();
    let window = list.len().min(C2_BULLAE_WINDOW);
    let mut slot: Option<usize> = None;
    for i in 1..window {
        let cand = list[i];
        if ix.turns[cand].session != agree {
            continue;
        }
        let qualifies = if head_any {
            ix.turns[cand].speaker == head_speaker && anchors.iter().all(|&id| posts(cand, id))
        } else {
            anchors.iter().any(|&id| posts(cand, id))
        };
        if !qualifies {
            continue;
        }
        if slot.is_some() {
            return false;
        }
        slot = Some(i);
    }
    let Some(slot) = slot else {
        return false;
    };
    let cand = list.remove(slot);
    list.insert(0, cand);
    true
}
