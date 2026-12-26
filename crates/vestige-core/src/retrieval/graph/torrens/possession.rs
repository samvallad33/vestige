use super::*;

/// Resolve 1-hop (`Where is Mary?`), 2-hop (`Where is the X?`), 3-hop (`Where was the X before the Y?`), cardinal compass (`What is <dir> of the <Y>?` / `What is the <X> <dir> of?`), and trivalent transfer (`Who did <A> <v> the <O> to?` / `What did <A> <v> to <B>?` / `Who <v> the <O>?`) state queries.
pub(in crate::retrieval) fn resolve_spatial_possession(
    ix: &Index,
    q_text: &str,
    sniper_where: bool,
) -> Vec<usize> {
    if ix.spatial_events.is_empty() {
        return Vec::new();
    }
    let cased = cased_word_tokens(q_text);
    if cased.len() < 3 {
        return Vec::new();
    }
    let lowers: Vec<String> = cased.iter().map(|t| norm_lower(t)).collect();
    let n = lowers.len();

    // 1. Cardinal Compass Deduction (`What is <dir> of the <Y>?` / `What is the <X> <dir> of?`)
    if n == 6 && lowers[0] == "what" && lowers[1] == "is" {
        if lowers[3] == "of"
            && lowers[4] == "the"
            && let Some(opp) = crate::wordnet::opposite_cardinal_direction(&lowers[2])
        {
            let dir = lowers[2].as_str();
            let y = lowers[5].as_str();
            for ev in ix.spatial_events.iter().rev() {
                if let SpatialEvent::Compass {
                    turn,
                    lhs,
                    dir: ed,
                    rhs,
                } = ev
                    && ((ed == dir && rhs == y) || (lhs == y && ed == opp))
                {
                    return vec![*turn];
                }
            }
        } else if lowers[2] == "the"
            && lowers[5] == "of"
            && let Some(opp) = crate::wordnet::opposite_cardinal_direction(&lowers[4])
        {
            let x = lowers[3].as_str();
            let dir = lowers[4].as_str();
            for ev in ix.spatial_events.iter().rev() {
                if let SpatialEvent::Compass {
                    turn,
                    lhs,
                    dir: ed,
                    rhs,
                } = ev
                    && ((lhs == x && ed == dir) || (ed == opp && rhs == x))
                {
                    return vec![*turn];
                }
            }
        }
    }

    // 2. Trivalent Transfer Deduction (`Who/What ... give/received ...`)
    if matches!(lowers[0].as_str(), "who" | "what") {
        // 2a: `"Who did <A> <v> the <O> to?"` (n == 7)
        if n == 7
            && lowers[0] == "who"
            && lowers[1] == "did"
            && starts_upper(cased[2])
            && lowers[4] == "the"
            && lowers[6] == "to"
        {
            let a = lowers[2].as_str();
            let o = lowers[5].as_str();
            for ev in ix.spatial_events.iter().rev() {
                if let SpatialEvent::Transfer {
                    turn, giver, obj, ..
                } = ev
                    && giver == a
                    && obj == o
                {
                    return vec![*turn];
                }
            }
        }
        // 2b: `"What did <A> <v> to <B>?"` (n == 6)
        if n == 6
            && lowers[0] == "what"
            && lowers[1] == "did"
            && starts_upper(cased[2])
            && lowers[4] == "to"
            && starts_upper(cased[5])
        {
            let a = lowers[2].as_str();
            let b = lowers[5].as_str();
            for ev in ix.spatial_events.iter().rev() {
                if let SpatialEvent::Transfer {
                    turn,
                    giver,
                    recipient,
                    ..
                } = ev
                    && giver == a
                    && recipient == b
                {
                    return vec![*turn];
                }
            }
        }
        // 2c: `"Who <v> the <O> to <B>?"` (n == 6)
        if n == 6
            && lowers[0] == "who"
            && lowers[2] == "the"
            && lowers[4] == "to"
            && starts_upper(cased[5])
        {
            let o = lowers[3].as_str();
            let b = lowers[5].as_str();
            for ev in ix.spatial_events.iter().rev() {
                if let SpatialEvent::Transfer {
                    turn,
                    obj,
                    recipient,
                    ..
                } = ev
                    && obj == o
                    && recipient == b
                {
                    return vec![*turn];
                }
            }
        }
        // 2d: `"Who <v> the <O>?"` (n == 4)
        if n == 4 && lowers[0] == "who" && lowers[2] == "the" {
            let o = lowers[3].as_str();
            for ev in ix.spatial_events.iter().rev() {
                if let SpatialEvent::Transfer { turn, obj, .. } = ev
                    && obj == o
                {
                    return vec![*turn];
                }
            }
        }
    }

    if !sniper_where || lowers[0] != "where" {
        return Vec::new();
    }

    // 3. Direct Agent Location (`"Where is/was <CapAgent>?"`, n == 3)
    if n == 3 && matches!(lowers[1].as_str(), "is" | "was") && starts_upper(cased[2]) {
        let target_agent = lowers[2].as_str();
        for ev in ix.spatial_events.iter().rev() {
            if let SpatialEvent::Move { turn, agent, .. } = ev
                && agent == target_agent
            {
                return vec![*turn];
            }
        }
        return Vec::new();
    }

    if n < 4 || ix.spatial_events.len() < 2 {
        return Vec::new();
    }

    // 4. Parse `"Where is/was the <obj> [before [the] <before_loc>]?"`
    let before_pos = lowers.iter().position(|w| w == "before");
    let obj_end = before_pos.unwrap_or(lowers.len());
    let Some(the_pos) = lowers[..obj_end].iter().position(|w| w == "the") else {
        return Vec::new();
    };
    if the_pos + 1 >= obj_end {
        return Vec::new();
    }
    let target_obj = &lowers[the_pos + 1];
    let before_loc: Option<&str> = before_pos.and_then(|bp| {
        let rest = &lowers[bp + 1..];
        if rest.first().map(String::as_str) == Some("the") {
            rest.get(1).map(String::as_str)
        } else {
            rest.first().map(String::as_str)
        }
    });

    // Verify `target_obj` actually participates in at least one `Interact` event
    if !ix
        .spatial_events
        .iter()
        .any(|ev| matches!(ev, SpatialEvent::Interact { obj, .. } if obj == target_obj))
    {
        return Vec::new();
    }

    let mut agent_loc: BTreeMap<&str, (&str, usize)> = BTreeMap::new();
    let mut held_by: Option<&str> = None;
    let mut last_actor: Option<&str> = None;
    // History of distinct `(place, loc_turn_idx, event_turn_idx)` transitions for `target_obj`
    let mut obj_history: Vec<(&str, usize, usize)> = Vec::new();

    for ev in &ix.spatial_events {
        match ev {
            SpatialEvent::Move { turn, agent, place } => {
                agent_loc.insert(agent.as_str(), (place.as_str(), *turn));
                if held_by == Some(agent.as_str()) {
                    if let Some((last_p, last_loc_t, last_ev_t)) = obj_history.last_mut() {
                        if *last_p == place.as_str() {
                            *last_loc_t = *turn;
                            *last_ev_t = *turn;
                        } else {
                            obj_history.push((place.as_str(), *turn, *turn));
                        }
                    } else {
                        obj_history.push((place.as_str(), *turn, *turn));
                    }
                }
            }
            SpatialEvent::Interact {
                turn,
                agent,
                obj,
                explicit_release,
                explicit_acquire,
            } => {
                if obj != target_obj {
                    continue;
                }
                last_actor = Some(agent.as_str());
                if !*explicit_acquire && (*explicit_release || held_by == Some(agent.as_str())) {
                    // Agent drops/leaves `target_obj` at their current location (`loc_turn` carries room name)
                    if let Some(&(pl, loc_turn)) = agent_loc.get(agent.as_str()) {
                        if let Some((last_p, last_loc_t, last_ev_t)) = obj_history.last_mut() {
                            if *last_p == pl {
                                *last_loc_t = loc_turn;
                                *last_ev_t = *turn;
                            } else {
                                obj_history.push((pl, loc_turn, *turn));
                            }
                        } else {
                            obj_history.push((pl, loc_turn, *turn));
                        }
                    }
                    held_by = None;
                } else {
                    // Agent acquires `target_obj` (`loc_turn` carries room name, `*turn` carries pickup)
                    held_by = Some(agent.as_str());
                    if let Some(&(pl, loc_turn)) = agent_loc.get(agent.as_str()) {
                        if let Some((last_p, last_loc_t, last_ev_t)) = obj_history.last_mut() {
                            if *last_p == pl {
                                *last_loc_t = loc_turn;
                                *last_ev_t = *turn;
                            } else {
                                obj_history.push((pl, loc_turn, *turn));
                            }
                        } else {
                            obj_history.push((pl, loc_turn, *turn));
                        }
                    }
                }
            }
            SpatialEvent::Compass { .. } | SpatialEvent::Transfer { .. } => {}
        }
    }

    let push_uniq = |out: &mut Vec<usize>, cap: usize, ti: usize| {
        if out.len() < cap && !out.contains(&ti) {
            out.push(ti);
        }
    };

    if let Some(b_loc) = before_loc {
        // 1. Search backward for the latest occurrence of `b_loc` in `obj_history` with a preceding distinct location
        for idx in (1..obj_history.len()).rev() {
            if obj_history[idx].0 == b_loc && obj_history[idx - 1].0 != b_loc {
                let mut out = Vec::with_capacity(4);
                let (_, loc_t, ev_t) = obj_history[idx - 1];
                push_uniq(&mut out, 4, loc_t);
                push_uniq(&mut out, 4, ev_t);
                for k in (0..idx - 1).rev() {
                    push_uniq(&mut out, 4, obj_history[k].1);
                    push_uniq(&mut out, 4, obj_history[k].2);
                }
                return out;
            }
        }
        // 2. `agent_loc` fallback for `"dropped the <obj> in the <place> before leaving for the <b_loc>"`:
        if let Some(last_idx) = obj_history.len().checked_sub(1)
            && obj_history[last_idx].0 != b_loc
            && last_actor
                .and_then(|a| agent_loc.get(a))
                .is_some_and(|&(pl, _)| pl == b_loc)
        {
            let mut out = Vec::with_capacity(4);
            let (_, loc_t, ev_t) = obj_history[last_idx];
            push_uniq(&mut out, 4, loc_t);
            push_uniq(&mut out, 4, ev_t);
            for k in (0..last_idx).rev() {
                push_uniq(&mut out, 4, obj_history[k].1);
                push_uniq(&mut out, 4, obj_history[k].2);
            }
            return out;
        }
        Vec::new()
    } else if let Some(last_idx) = obj_history.len().checked_sub(1) {
        let mut out = Vec::with_capacity(4);
        let (_, loc_t, ev_t) = obj_history[last_idx];
        push_uniq(&mut out, 4, loc_t);
        push_uniq(&mut out, 4, ev_t);
        for k in (0..last_idx).rev() {
            push_uniq(&mut out, 4, obj_history[k].1);
            push_uniq(&mut out, 4, obj_history[k].2);
        }
        out
    } else {
        Vec::new()
    }
}

#[inline]
pub(super) fn in_closed_set_1(k: impl AsRef<str>) -> bool {
    const S: &[&str] = &[
        "after", "and", "before", "but", "her", "here", "his", "how", "our", "she", "that", "the",
        "then", "there", "these", "they", "this", "those", "what", "when", "where", "who", "why",
    ];
    S.binary_search(&k.as_ref()).is_ok()
}

#[inline]
pub(super) fn in_closed_set_2(k: impl AsRef<str>) -> bool {
    const S: &[&str] = &[
        "are", "belongs", "current", "did", "does", "for", "from", "hold", "holds", "known",
        "name", "pertain", "serves", "that", "the", "was", "were", "what", "when", "where",
        "which", "who", "with",
    ];
    const L: &[&str] = &["associated"];
    S.binary_search(&k.as_ref()).is_ok() || L.binary_search(&k.as_ref()).is_ok()
}
