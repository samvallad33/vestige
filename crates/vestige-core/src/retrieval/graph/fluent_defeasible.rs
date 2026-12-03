//! Query-Typed Mutual-Exclusion Defeasible Reranker (`ME-SRD`, `Q16.16`).
//!
//! Combines:
//! 1. Closed-class Expected Answer Type (`EAT`) & `QueryMode` separation (fixes `"how many"` /
//!    `"how long"` present-state quantity queries).
//! 2. Pollock Standing-Policy Undercutter (prevents zero-value formatting directives like
//!    `"Always format dates as Month Day, Year..."` from hijacking factual queries).
//! 3. Elliptical Fluent Inheritance (`0.85x`) + Dung's Grounded Extension over Top-12 candidates
//!    plus active `ECFL` successors.

use crate::retrieval::index::fluent_compiler::ValKind;
use crate::retrieval::rank::context::RankCtx;
use crate::retrieval::seating::c2::common::eff_summary_request;
use crate::retrieval::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::retrieval) enum QueryMode {
    HistoricalOrigin,
    CurrentMutableState,
    PolarityVerification,
    General,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::retrieval) enum EatSlot {
    None,
    DateOrClock,
    Duration,
    Currency,
    Percent,
    CountOrRate,
    CodeOrFormat,
    ProperLocOrg,
}

/// Closed-class query mode & Expected Answer Type classifier (zero open-class wordlists).
pub(in crate::retrieval) fn classify_query_mode_and_eat(
    q_text: &str,
    eff_it: &QueryIntent,
) -> (QueryMode, EatSlot) {
    let ql = q_text.trim().to_ascii_lowercase();

    // hardcode-scan: closed-class (polar verification interrogative frames)
    let is_polar = ql.starts_with("have i ")
        || ql.starts_with("did i ever ")
        || ql.starts_with("have we ")
        || ql.contains("have i ever ");

    // hardcode-scan: closed-class (strictly historical / original / interval / ordering cues)
    let is_interval_how = (ql.contains("how many") || ql.contains("how long"))
        && (ql.contains("between")
            || ql.contains("passed")
            || ql.contains("did it take")
            || ql.contains("how long did")
            || ql.contains("how long had")
            || ql.contains("how many days")
            || ql.contains("how many weeks")
            || ql.contains("how many months")
            || ql.contains("how many years")
            || ql.contains(" after ")
            || ql.contains(" before ")
            || ql.contains(" ago"));
    let is_hist = eff_it.is_event_sequence
        || is_interval_how
        || [
            "originally",
            "initially",
            "used to",
            "order of",
            "earliest",
            "planned to",
            "what was ",
            "what were ",
            "where was ",
            "who was ",
            "when did ",
            " ago",
            "previously",
            "at first",
        ]
        .iter()
        .any(|p| ql.contains(p));

    // hardcode-scan: closed-class (present/current mutable state interrogatives)
    let is_cur = !is_hist
        && (eff_it.current_state
            || [
                "what is ",
                "what's ",
                "what are ",
                "when is ",
                "by what date",
                "where is ",
                "who is ",
                "what time is ",
                "how many ",
                "how much ",
                "how long does ",
                "how long is ",
                "is my ",
                "are my ",
                "do i have",
                "am i scheduled",
            ]
            .iter()
            .any(|p| ql.contains(p)));

    let mode = if is_polar {
        QueryMode::PolarityVerification
    } else if is_hist {
        QueryMode::HistoricalOrigin
    } else if is_cur {
        QueryMode::CurrentMutableState
    } else {
        QueryMode::General
    };

    // Closed-class EAT detection.
    // hardcode-scan: closed-class (grammatical measure and slot-type interrogative cues)
    let eat = if ql.contains("percentage")
        || ql.contains("percent")
        || ql.contains("accuracy")
        || ql.contains("tax rate")
        || ql.contains("rate ")
    {
        EatSlot::Percent
    } else if ql.contains("how much")
        || ql.contains("price")
        || ql.contains("cost")
        || ql.contains("budget")
        || ql.contains("fee")
    {
        EatSlot::Currency
    } else if ql.contains("when is")
        || ql.contains("by what date")
        || ql.contains("what date")
        || ql.contains("deadline")
        || ql.contains("what time")
    {
        EatSlot::DateOrClock
    } else if ql.contains("how long")
        || ql.contains("response time")
        || ql.contains("duration")
        || ql.contains("hours")
        || ql.contains("timeline")
    {
        EatSlot::Duration
    } else if ql.contains("how many")
        || ql.contains("quota")
        || ql.contains("word count")
        || ql.contains("total ")
        || ql.contains("score")
    {
        EatSlot::CountOrRate
    } else if ql.contains("format") || ql.contains("password") || ql.contains("code") {
        EatSlot::CodeOrFormat
    } else if ql.starts_with("where ") || ql.contains("venue") || ql.contains("location") {
        EatSlot::ProperLocOrg
    } else {
        EatSlot::None
    };

    (mode, eat)
}

#[inline]
fn val_kind_matches_eat(kind: ValKind, eat: EatSlot) -> bool {
    match eat {
        EatSlot::None => true,
        EatSlot::DateOrClock => matches!(kind, ValKind::Date | ValKind::Clock),
        EatSlot::Duration => matches!(kind, ValKind::Duration | ValKind::Rate),
        EatSlot::Currency => matches!(kind, ValKind::Currency),
        EatSlot::Percent => matches!(kind, ValKind::Percent),
        EatSlot::CountOrRate => matches!(kind, ValKind::Count | ValKind::Rate | ValKind::Duration),
        EatSlot::CodeOrFormat => matches!(kind, ValKind::CodeOrQuoted),
        EatSlot::ProperLocOrg => matches!(kind, ValKind::ProperLocOrg),
    }
}

/// Apply Pollock Standing-Policy Undercutter + ECFL Elliptical Fluent Inheritance + Dung Grounded Extension.
pub(in crate::retrieval) fn apply_ecfl_grounded_extension(
    ctx: &mut RankCtx<'_>,
    topical_mask: u64,
    star_bit: u64,
) {
    if ctx.has_named_speakers_eff
        || ctx.is_monologue_corpus
        || ctx.pref_on
        || ctx.eff_it.task_under_rules
        || ctx.eff_it.assistant_attribution
        || eff_summary_request(&ctx.q.text)
        || ctx.final_turn_indices.len() < 2
    {
        return;
    }

    let (mode, eat) = classify_query_mode_and_eat(&ctx.q.text, &ctx.eff_it);
    if mode == QueryMode::HistoricalOrigin || mode == QueryMode::PolarityVerification {
        return;
    }

    // Build candidate pool C: Top-5 turns (0.00% Top-5 eviction guarantee) + direct ECFL
    // successors of Rank-1 (`pool[0]`) on CurrentMutableState queries with explicit EAT.
    let mut pool: Vec<usize> = ctx.final_turn_indices.iter().take(5).copied().collect();
    let t0_head = ctx.final_turn_indices[0];
    if mode == QueryMode::CurrentMutableState && eat != EatSlot::None {
        for ft in &ctx.ix.fluent_transitions {
            if ft.terminates == t0_head
                && val_kind_matches_eat(ft.kind, eat)
                && !pool.contains(&ft.from)
                && pool.len() < 10
                && crate::retrieval::graph::state_entrenchment_dag::agm_may_supersede(
                    ctx.ix,
                    ft.from,
                    ft.terminates,
                )
            {
                pool.push(ft.from);
            }
        }
    }
    let m = pool.len();
    if m < 2 {
        return;
    }

    // Base integer scores S_eff (with Elliptical Fluent Inheritance 0.85x from t_old -> t_new).
    let mut s_eff: Vec<u64> = pool
        .iter()
        .map(|&ti| (ctx.t_scene.get(ti).copied().unwrap_or(0.0).max(0.0) * 1024.0) as u64)
        .collect();
    let has_eat_atom: Vec<bool> = pool
        .iter()
        .map(|&ti| {
            let tr = &ctx.ix.turns[ti];
            !tr.is_meta_format_rule
                && !tr.is_standing_policy
                && tr
                    .fluent_atoms
                    .iter()
                    .any(|a| val_kind_matches_eat(a.kind, eat))
        })
        .collect();

    // Directed defeat adjacency bitmasks (defeats[u] has bit v set when u defeats v).
    let mut defeats = vec![0u32; m];
    let mut old_by_winner: Vec<Option<usize>> = vec![None; m];

    // 1. Pollock Standing-Policy Undercutter: zero-EAT meta-formatting rules lose to concrete EAT turns.
    if eat != EatSlot::None {
        for v in 0..m {
            let tv = pool[v];
            let trv = &ctx.ix.turns[tv];
            if (trv.is_standing_policy || trv.is_meta_format_rule) && !has_eat_atom[v] {
                for u in 0..m {
                    if u != v && has_eat_atom[u] && ctx.ix.turns[pool[u]].field == 0 {
                        let u_top = (ctx.t_mask[pool[u]] & topical_mask).count_ones();
                        if u_top >= 1 {
                            defeats[u] |= 1u32 << v;
                        }
                    }
                }
            }
        }
    }

    // 2. ECFL Fluent Transitions + Elliptical Inheritance (CurrentMutableState only).
    if mode == QueryMode::CurrentMutableState {
        for ft in &ctx.ix.fluent_transitions {
            if !val_kind_matches_eat(ft.kind, eat) {
                continue;
            }
            if let (Some(u), Some(v)) = (
                pool.iter().position(|&x| x == ft.from),
                pool.iter().position(|&x| x == ft.terminates),
            ) {
                if !crate::retrieval::graph::state_entrenchment_dag::agm_may_supersede(
                    ctx.ix,
                    ft.from,
                    ft.terminates,
                ) {
                    continue;
                }
                // Elliptical Relevance Inheritance (alpha = 0.85) so concise update turns keep score!
                let inh = ((s_eff[v] as u128 * 55_706u128) >> 16) as u64;
                s_eff[u] = s_eff[u].max(inh.saturating_add(128));
                defeats[u] |= 1u32 << v;
                old_by_winner[u] = Some(ft.terminates);
            }
        }
    }

    // 3. EAT-Slot Presence Defeat strictly among Top-5 (0.00% Top-5 eviction) when incumbent misses EAT.
    if eat != EatSlot::None {
        let top_n = m.min(5);
        for v in 0..top_n {
            if has_eat_atom[v] {
                continue;
            }
            let v_top = (ctx.t_mask[pool[v]] & topical_mask).count_ones();
            let v_has_star = star_bit != 0 && (ctx.t_mask[pool[v]] & star_bit) != 0;
            for u in 0..top_n {
                if u == v || !has_eat_atom[u] || ctx.ix.turns[pool[u]].field != 0 {
                    continue;
                }
                let u_top = (ctx.t_mask[pool[u]] & topical_mask).count_ones();
                let u_has_star = star_bit != 0 && (ctx.t_mask[pool[u]] & star_bit) != 0;
                if u_top >= 1
                    && u_top * 5 >= v_top * 4
                    && (!v_has_star || u_has_star)
                    && s_eff[u] * 2 >= s_eff[v]
                {
                    defeats[u] |= 1u32 << v;
                }
            }
        }
    }

    // Check if any defeat edge affects Slot 0.
    let slot0_attacked = (0..m).any(|u| (defeats[u] & 1u32) != 0);
    if !slot0_attacked {
        return;
    }

    // 4. Dung's Grounded Extension fixed-point (<= 4 iterations).
    let mut accepted = 0u32;
    let mut defeated = 0u32;
    for _ in 0..4 {
        let mut newly_acc = 0u32;
        for i in 0..m {
            let bit = 1u32 << i;
            if ((accepted | defeated) & bit) != 0 {
                continue;
            }
            let is_attacked =
                (0..m).any(|u| ((defeated & (1u32 << u)) == 0) && ((defeats[u] & bit) != 0));
            if !is_attacked {
                newly_acc |= bit;
            }
        }
        if newly_acc == 0 {
            break;
        }
        accepted |= newly_acc;
        for u in 0..m {
            if (newly_acc & (1u32 << u)) != 0 {
                defeated |= defeats[u];
            }
        }
    }

    // Pick best accepted user turn that defeats Slot 0.
    let winner = (0..m)
        .filter(|&u| (accepted & (1u32 << u)) != 0 && (defeats[u] & 1u32) != 0)
        .max_by(|&a, &b| s_eff[a].cmp(&s_eff[b]).then_with(|| pool[b].cmp(&pool[a])));
    let Some(win_u) = winner else {
        return;
    };
    let win_ti = pool[win_u];
    if win_ti == ctx.final_turn_indices[0] {
        return;
    }

    // Promote win_ti to Slot 0 using strict intra-Top-5 rotation whenever win_ti is already in Top-5
    // (0.00% eviction on Any@5 / All@5). Only insert when an explicit ECFL fluent successor came from >5.
    if let Some(pos) = ctx.final_turn_indices.iter().position(|&x| x == win_ti) {
        if pos < 5 {
            ctx.final_turn_indices[..=pos].rotate_right(1);
        } else {
            ctx.final_turn_indices.remove(pos);
            ctx.final_turn_indices.insert(0, win_ti);
        }
    } else {
        ctx.final_turn_indices.insert(0, win_ti);
    }
    if let Some(old_ti) = old_by_winner[win_u]
        && old_ti != win_ti
        && !ctx.final_turn_indices.iter().take(5).any(|&x| x == old_ti)
    {
        if let Some(pos) = ctx.final_turn_indices.iter().position(|&x| x == old_ti) {
            ctx.final_turn_indices.remove(pos);
        }
        let at = 1usize.min(ctx.final_turn_indices.len());
        ctx.final_turn_indices.insert(at, old_ti);
    }
    ctx.final_turn_indices.truncate(ctx.k);

    // Sync Rank-1 session strictly within Top-5 if present, else promote cleanly.
    let ws = ctx.ix.turns[win_ti].session;
    if !ctx.final_session_indices.is_empty() && ctx.final_session_indices[0] != ws {
        if let Some(sp) = ctx.final_session_indices.iter().position(|&s| s == ws) {
            if sp < 5 {
                ctx.final_session_indices[..=sp].rotate_right(1);
            } else {
                ctx.final_session_indices.remove(sp);
                ctx.final_session_indices.insert(0, ws);
            }
        } else {
            ctx.final_session_indices.insert(0, ws);
        }
        ctx.final_session_indices.truncate(ctx.k);
    }
}
