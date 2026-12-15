//! Closed-Class Deontic & First-Person Standing-Constraint Matcher for long-horizon Preference Following and Instruction Following.

use std::collections::{BTreeMap, BTreeSet};

use crate::retrieval::fusion::aspect_coverage_q16::Q16_ONE;

/// Closed-class first-person standing preference / deontic constraint detector.
/// hardcode-scan: closed-class (1SG pronouns, modals, negation, universal adverbs, imperatives only).
pub(in crate::retrieval) fn is_standing_constraint_utterance(tokens: &[&str]) -> bool {
    if tokens.len() < 3 {
        return false;
    }
    let low: Vec<String> = tokens.iter().map(|t| t.to_ascii_lowercase()).collect();

    // Pattern 1: First-person pronoun + closed-class deontic/habitual marker.
    let has_1sg = low
        .iter()
        .any(|w| matches!(w.as_str(), "i" | "my" | "me" | "we" | "our"));
    let has_deontic = low.iter().any(|w| {
        matches!(
            w.as_str(),
            "always" | "never" | "must" | "should" | "don't" | "dont" | "cannot" | "can't"
        )
    });
    if has_1sg && has_deontic {
        return true;
    }

    // Pattern 2: Clause-initial imperative constraint ("always ...", "never ...", "don't ...", "make sure ...").
    if matches!(
        low[0].as_str(),
        "always" | "never" | "don't" | "dont" | "please"
    ) {
        return true;
    }
    if low.windows(2).any(|w| w[0] == "make" && w[1] == "sure") {
        return true;
    }
    false
}

/// Closed-class first-person habitual aspect detector (distinguishes standing habits/traits like `"I always run on Sundays"` or `"My routine usually..."` from one-off episodic events).
/// hardcode-scan: closed-class (1SG pronouns, copula/auxiliaries, and habitual frequency adverbs only).
pub(in crate::retrieval) fn is_habitual_first_person_utterance(tokens: &[&str]) -> bool {
    if tokens.len() < 3 {
        return false;
    }
    let low: Vec<String> = tokens.iter().map(|t| t.to_ascii_lowercase()).collect();
    let has_1sg = low.iter().any(|w| {
        matches!(
            w.as_str(),
            "i" | "my" | "me" | "myself" | "im" | "ive" | "id" | "we" | "our"
        )
    });
    if !has_1sg {
        return false;
    }
    let has_habit_adv = low.iter().any(|w| in_closed_set_1(w.as_str()));
    if has_habit_adv {
        return true;
    }
    low.windows(2)
        .any(|w| (w[0] == "used" && w[1] == "to") || (w[0] == "tend" && w[1] == "to"))
}

/// Score a candidate standing constraint turn `turn_entities` against query high-IC entities `query_hi_ic_q16` in `Q16.16`.
pub(in crate::retrieval) fn score_standing_constraint_q16(
    is_deontic_constraint: bool,
    is_active: bool,
    turn_entities: &BTreeSet<u32>,
    query_hi_ic_q16: &BTreeMap<u32, u64>,
    min_shared_ic_q16: u64,
) -> u64 {
    if !is_deontic_constraint || !is_active || query_hi_ic_q16.is_empty() {
        return 0;
    }
    let mut shared_ic: u64 = 0;
    let mut total_q_ic: u64 = 0;
    for (&eid, &ic_q16) in query_hi_ic_q16 {
        total_q_ic = total_q_ic.saturating_add(ic_q16);
        if turn_entities.contains(&eid) {
            shared_ic = shared_ic.saturating_add(ic_q16);
        }
    }
    if shared_ic < min_shared_ic_q16 || total_q_ic == 0 {
        return 0;
    }
    (((shared_ic as u128) << 16) / (total_q_ic as u128)).min(Q16_ONE as u128) as u64
}

#[inline]
fn in_closed_set_1(k: impl AsRef<str>) -> bool {
    // hardcode-scan: closed-class (closed-class grammatical tokens)
    const S: &[&str] = &[
        "always", "daily", "every", "monthly", "never", "normally", "often", "rarely", "seldom",
        "usually", "weekly",
    ];
    // hardcode-scan: closed-class (closed-class grammatical tokens)
    const L: &[&str] = &[
        "constantly",
        "generally",
        "regularly",
        "sometimes",
        "typically",
    ];
    S.binary_search(&k.as_ref()).is_ok() || L.binary_search(&k.as_ref()).is_ok()
}
