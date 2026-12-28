//! Unlock 3 + Mission 4A: Structured `[tool_call ...]` Receipt Outcome & Polarity Priority.

use crate::retrieval::index::normalize::{digit_token_set, extract_exact_technical_handles_scoped};
use crate::retrieval::query::tokens::is_content;
use crate::retrieval::rank::context::RankCtx;
use crate::retrieval::*;

#[path = "tool_receipt/apply.rs"]
mod apply;
#[path = "tool_receipt/closed.rs"]
mod closed;
pub(in crate::retrieval) use apply::*;
use closed::*;

/// Closed-class confirmation/politeness boilerplate excluded from IDF prose weighting.
fn is_confirm_scaffold(w: &str) -> bool {
    matches!(
        w,
        "thanks"
            | "thank"
            | "confirm"
            | "confirming"
            | "confirmed"
            | "please"
            | "just"
            | "want"
            | "wanted"
            | "make"
            | "sure"
            | "task_done"
            | "task"
            | "done"
            | "right"
            | "good"
            | "great"
            | "okay"
            | "need"
            | "needed"
            | "now"
            | "still"
            | "all"
            | "one"
            | "thing"
            | "detail"
            | "details"
            | "verify"
            | "verifying"
            | "asking"
            | "matches"
            | "understood"
            | "anything"
            | "everything"
            | "already"
            | "before"
            | "actually"
            | "also"
            | "exactly"
            | "looks"
            | "anyway"
            | "set"
            | "part"
            | "existing"
            | "same"
            | "only"
            | "can"
            | "could"
            | "would"
            | "like"
            | "since"
            | "another"
            | "because"
            | "instead"
            | "rather"
            | "around"
            | "about"
            | "there"
            | "their"
            | "these"
            | "those"
            | "which"
            | "where"
            | "while"
            | "after"
            | "until"
            | "without"
            | "within"
            | "though"
            | "although"
            | "however"
            | "any"
            | "some"
            | "more"
            | "most"
            | "much"
            | "many"
            | "very"
            | "too"
            | "else"
            | "back"
            | "here"
            | "then"
            | "than"
    )
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum DialogState {
    /// User confirms or requests NO mutation (`leave unchanged`, `not adding anything`, `stayed off`).
    NoMutation,
    /// User accepts/declines an open assistant offer (`please go ahead`, `I'd like..., please`, `no ..., please`).
    PendingDirective,
    /// User verifies a completed state mutation (`confirm updated`, `full refund`, `still on`).
    ConfirmMutation,
    /// General verification/lookup query.
    Neutral,
}

/// Closed-class pragmatic classification of the closing user turn in a tool-use session.
fn classify_dialog_state(q_text: &str) -> DialogState {
    let ql = q_text.to_ascii_lowercase();
    let is_attr_preservation = [
        "still set to",
        "still reflects",
        "still on",
        "still has",
        "stayed off",
        "stayed on",
        "preserved",
    ]
    .iter()
    .any(|p| ql.contains(p));
    let has_no_mut = !is_attr_preservation && has_closed_phrase_1(&ql);
    if has_no_mut {
        return DialogState::NoMutation;
    }

    let has_confirm_or_done = ql.contains("[task_done]")
        || ql.contains("confirm")
        || ql.contains("verify")
        || ql.contains("answers my question")
        || ql.contains("that's all i needed")
        || ql.contains("that’s all i needed");

    let is_directive = !has_confirm_or_done
        && (has_closed_phrase_2(&ql) || (ql.starts_with("no ") && ql.contains("please")));
    if is_directive {
        return DialogState::PendingDirective;
    }

    let is_confirm_mut =
        has_closed_phrase_3(&ql) || ql.contains("stayed off") || ql.contains("stayed on");
    if is_confirm_mut {
        return DialogState::ConfirmMutation;
    }

    DialogState::Neutral
}

/// Closed-class prose indicator that an assistant turn confirmed zero state changes.
fn prose_confirms_no_change(prose: &str) -> bool {
    let low = prose.to_ascii_lowercase();
    has_closed_phrase_4(&low)
}

/// Closed-class prose indicator that an assistant turn already completed a state mutation.
fn prose_reports_completed_action(prose: &str) -> bool {
    let low = prose.trim_start().to_ascii_lowercase();
    low.starts_with("done")
        || low.contains("has been processed")
        || low.contains("i've now processed")
        || low.contains("i’ve now processed")
        || low.contains("i have processed")
        || low.contains("i've processed")
        || low.contains("i’ve processed")
        || low.contains("has been changed")
        || low.contains("i added ")
        || low.contains("i've added ")
        || low.contains("i’ve added ")
}

#[inline]
fn turn_idf(nt: usize, df: u32) -> f32 {
    let n = (nt as f32).max(1.0);
    let d = (df as f32).max(0.5);
    ((n + 1.0) / (d + 0.5)).ln().max(0.4)
}

/// Score alignment between executed tool function names (`update_booking`, `process_return`, `get_cart`) and query tokens/stems.
fn score_tool_name_alignment(tool_names: &[String], q_toks: &[String], q_stems: &[String]) -> f32 {
    let mut hits = 0u32;
    let mut seen: DetHashSet<&str> = DetHashSet::default();
    for fname in tool_names {
        for part in fname.split('_') {
            if part.len() < 3
                || matches!(
                    part,
                    "get" | "set" | "add" | "put" | "run" | "list" | "find" | "read" | "view"
                )
            {
                continue;
            }
            if !seen.insert(part) {
                continue;
            }
            let pst = stem(part);
            if q_toks.iter().any(|qt| qt == part) || q_stems.iter().any(|qs| qs == &pst) {
                hits += 1;
            }
        }
    }
    (hits.min(3) as f32) * 0.75
}
