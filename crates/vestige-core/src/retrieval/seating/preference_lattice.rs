//! Wave 7: Persistent User Preference Lattice & T44 Condorcet Coverage Density Duel.

use crate::retrieval::*;

#[path = "preference_lattice/persistent.rs"]
mod persistent;
pub(in crate::retrieval) use persistent::*;

pub(in crate::retrieval) fn is_pref_framing_word(w: &str) -> bool {
    in_closed_set_1(w.to_ascii_lowercase().as_str())
}

pub(in crate::retrieval) fn is_explicit_stance_directive(body_low: &str, is_pers: bool) -> bool {
    let trimmed = body_low.trim_start();
    if trimmed.starts_with("web search results")
        || trimmed.starts_with("rewrite the ")
        || trimmed.starts_with("rewrite below")
        || trimmed.starts_with("please make ")
        || trimmed.starts_with("please rewrite ")
        || trimmed.starts_with("summarize the ")
        || trimmed.starts_with("translate the ")
    {
        return false;
    }
    if is_pers || crate::retrieval::has_comparative_choice_frame(body_low) {
        return true;
    }
    // Require "without <gerund>" locally adjacent inside a 1st-person clause rather than anywhere in a pasted document.
    let has_1sg_clause = trimmed.starts_with("i ")
        || trimmed.starts_with("i'")
        || trimmed.starts_with("i\u{2019}")
        || body_low.contains(" i ")
        || body_low.contains(" i'")
        || body_low.contains(" i\u{2019}");
    let has_without_gerund = has_1sg_clause
        && body_low.split(" without ").skip(1).any(|after| {
            after
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|w| !w.is_empty())
                .take(2)
                .any(|w| w.len() >= 5 && w.ends_with("ing"))
        });
    if has_without_gerund {
        return true;
    }
    let epistemic_only = [
        "i'd like to know",
        "i'd like to explore",
        "i'd like to learn",
        "i'd like to understand",
        "i'd like to ask",
        "i'd like to find out",
        "i'd like to see if",
        "i'd like to hear",
        "i'd like to check",
        "i'd like to discuss",
        "i\u{2019}d like to know",
        "i\u{2019}d like to explore",
        "i\u{2019}d like to learn",
        "i\u{2019}d like to understand",
        "i\u{2019}d like to ask",
        "i would like to know",
        "i would like to explore",
        "i would like to learn",
        "i would like to understand",
        "i would like to ask",
    ]
    .iter()
    .any(|p| body_low.contains(p));
    [
        "i prefer",
        "i'd prefer",
        "i\u{2019}d prefer",
        "so i'd like to",
        "so i\u{2019}d like to",
        "keep my ",
        "i wanna ",
        "i aim for ",
        "i aim to ",
        "i tend to ",
        "my favorite",
        "i really like",
        "i enjoy ",
        "i love ",
        "i don't like",
        "i don\u{2019}t like",
        "i don't want",
        "i don\u{2019}t want",
        "i'd rather",
        "i\u{2019}d rather",
        "try to avoid",
        "want to avoid",
    ]
    .iter()
    .any(|pat| body_low.contains(pat))
        || (!epistemic_only
            && (body_low.contains("i'd like to")
                || body_low.contains("i\u{2019}d like to")
                || body_low.contains("i would like to")))
}

/// T44 Condorcet Coverage Density Duel for Slot-0: In Multi-Hop queries, when Rank 1 and Rank 2 are within 0.05 score margin, the candidate covering both entity and bridge query aspects takes Slot 0.
pub(in crate::retrieval) fn apply_t44_condorcet_coverage_density_duel(
    _ix: &Index,
    plan: &QueryPlan,
    final_session_indices: &mut Vec<usize>,
    s_score: &[f32],
    s_mask: &[u64],
    _k: usize,
) {
    if !plan.intent.multi_hop || plan.groups.len() < 2 || final_session_indices.len() < 2 {
        return;
    }
    let s0 = final_session_indices[0];
    let s1 = final_session_indices[1];
    let sc0 = s_score.get(s0).copied().unwrap_or(0.0);
    let sc1 = s_score.get(s1).copied().unwrap_or(0.0);

    // Only duel when within 0.08 relative score margin
    let delta = (sc0 - sc1).abs();
    let max_sc = sc0.max(sc1);
    if max_sc <= 0.0 || delta > 0.08 * max_sc {
        return;
    }

    let n_qg = plan.groups.len().min(64);
    let qg_mask = if n_qg == 64 {
        u64::MAX
    } else if n_qg == 0 {
        0
    } else {
        (1u64 << n_qg) - 1
    };
    let m0 = s_mask.get(s0).copied().unwrap_or(0) & qg_mask;
    let m1 = s_mask.get(s1).copied().unwrap_or(0) & qg_mask;

    let cov0 = m0.count_ones();
    let cov1 = m1.count_ones();

    // If s1 covers strictly more query groups than s0, or s1 is a superset of s0:
    let s1_wins = cov1 > cov0 || ((m0 & m1) == m0 && cov1 > cov0);
    if s1_wins {
        final_session_indices.swap(0, 1);
    }
}

/// S1-071 Informative Turn Priority: Short assistant confirmations ("Sure thing!", "Got it!") yield Slot 0 to same-session declarative user turns containing substantive grounded facts.
pub(in crate::retrieval) fn apply_informative_turn_priority(
    ix: &Index,
    plan: &QueryPlan,
    final_turn_indices: &mut Vec<usize>,
    t_scene: &[f32],
    _t_own: &[f32],
    t_exact_mask: &[u64],
) {
    if final_turn_indices.len() < 2 || plan.intent.is_event_sequence {
        return;
    }
    let h0 = final_turn_indices[0];
    let ht = &ix.turns[h0];

    // Check if head is a short confirmation or reaction turn
    let is_short_confirm =
        ht.field == 1 && (ht.content.len() <= 10 || ht.is_backchannel || ht.is_short_reply);
    let is_pos0_casual = ht.field == 0
        && ht.content.len() <= 6
        && turn_pos(ix, h0) == Some(0)
        && !ht.is_standing_policy;

    if is_short_confirm || is_pos0_casual {
        let h_sc = t_scene.get(h0).copied().unwrap_or(0.0);
        let h_exact = t_exact_mask.get(h0).copied().unwrap_or(0);

        // Find a declarative substantive turn in same session or top-5
        if let Some(pos) = (1..final_turn_indices.len().min(5)).find(|&slot| {
            let ti = final_turn_indices[slot];
            let ct = &ix.turns[ti];
            if ct.session != ht.session
                || ct.is_question
                || ct.is_backchannel
                || turn_is_superseded(ix, ti)
            {
                return false;
            }
            let c_sc = t_scene.get(ti).copied().unwrap_or(0.0);
            let c_exact = t_exact_mask.get(ti).copied().unwrap_or(0);
            ct.content.len() >= 12
                && (c_exact != 0 || h_exact == 0)
                && (c_sc >= 0.55 * h_sc || h_sc == 0.0)
        }) {
            let moved = final_turn_indices.remove(pos);
            final_turn_indices.insert(0, moved);
        }
    }
}

#[inline]
fn in_closed_set_1(k: impl AsRef<str>) -> bool {
    const S: &[&str] = &[
        "advice", "advise", "best", "better", "choose", "consider", "decide", "excited", "extra",
        "feel", "feeling", "find", "free", "get", "getting", "give", "good", "got", "help", "idea",
        "ideas", "keep", "keeping", "lately", "look", "looking", "make", "making", "new", "option",
        "options", "plan", "planned", "planning", "recent", "recently", "resource", "share",
        "soon", "suggest", "suggests", "sure", "tell", "think", "thinking", "thought", "time",
        "tip", "tips", "tonight", "try", "trying", "upcoming", "wait", "way", "ways", "weekend",
        "whether",
    ];
    const L: &[&str] = &[
        "considering",
        "interested",
        "recommend",
        "recommendation",
        "recommendations",
        "recommended",
        "recommends",
        "resources",
        "something",
        "suggested",
        "suggestion",
        "suggestions",
        "wondering",
    ];
    S.binary_search(&k.as_ref()).is_ok() || L.binary_search(&k.as_ref()).is_ok()
}
