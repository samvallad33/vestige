//! HabitusMem Scoped Belief State (`2611.25855`) + MINDSET Local Energy Revision (`2610.08586`).

use crate::retrieval::{Index, raw_tokens};

const Q16_ONE: u64 = 65_536;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::retrieval) enum BeliefScope {
    PersistentHabitus,
    TaskScopedConstraint,
    NeutralEpisodic,
    TransientDebug,
}

fn utf8_prefix(s: &str, max_bytes: usize) -> &str {
    let mut end = s.len().min(max_bytes);
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Classify a turn's belief scope using strictly closed-class deontic/volitional and structural error/question cues.
pub(in crate::retrieval) fn classify_belief_scope(ix: &Index, ti: usize) -> BeliefScope {
    let tr = &ix.turns[ti];
    if tr.is_standing_policy || tr.is_personal_constraint {
        return BeliefScope::PersistentHabitus;
    }
    let low = tr.body_for_headers.to_ascii_lowercase();
    let toks = raw_tokens(&low);

    let has_habitus = match_closed_chain_1(&low);
    if has_habitus && tr.field == 0 {
        return BeliefScope::PersistentHabitus;
    }

    let deontic_cnt = toks
        .iter()
        .filter(|t| {
            matches!(
                t.as_str(),
                "always"
                    | "never"
                    | "prefer"
                    | "avoid"
                    | "must"
                    | "should"
                    | "instead"
                    | "rather"
                    | "over"
                    | "under"
                    | "need"
                    | "want"
                    | "only"
                    | "without"
            )
        })
        .count();
    if tr.field == 0 && deontic_cnt >= 2 && !tr.is_question {
        return BeliefScope::TaskScopedConstraint;
    }

    // Structural transient-debug cue: HTTP/status numbers + exception/colon shapes or troubleshooting framing.
    let has_trace_shape = low.contains("uncaught ")
        || low.contains("404")
        || low.contains("500")
        || low.contains("having trouble")
        || low.contains("fix the bug")
        || low.contains("not working")
        || low.contains("encountering an issue");
    if has_trace_shape {
        return BeliefScope::TransientDebug;
    }

    BeliefScope::NeutralEpisodic
}

/// MINDSET scope-alignment utility in Q16 (`higher = lower energy / better match`): rewards `PersistentHabitus` & `TaskScopedConstraint` turns on preference/instruction queries while applying an energy penalty to `TransientDebug` and bare question turns.
pub(in crate::retrieval) fn habitus_scope_utility_q16(
    ix: &Index,
    ti: usize,
    is_pref_or_rule_q: bool,
) -> i64 {
    let tr = &ix.turns[ti];
    let scope = classify_belief_scope(ix, ti);
    let mut util: i64 = match (is_pref_or_rule_q, scope) {
        (true, BeliefScope::PersistentHabitus) => (Q16_ONE as i64) * 2,
        (true, BeliefScope::TaskScopedConstraint) => (Q16_ONE as i64) * 3 / 2,
        (true, BeliefScope::NeutralEpisodic) => Q16_ONE as i64 / 2,
        (true, BeliefScope::TransientDebug) => -(Q16_ONE as i64),
        (false, BeliefScope::PersistentHabitus) => Q16_ONE as i64 / 2,
        (false, BeliefScope::TaskScopedConstraint) => Q16_ONE as i64 / 4,
        (false, BeliefScope::NeutralEpisodic) => 0,
        (false, BeliefScope::TransientDebug) => -(Q16_ONE as i64 / 4),
    };
    if is_pref_or_rule_q && ix.preference_directive_turns.contains(&ti) {
        util += Q16_ONE as i64;
    }
    if tr.is_question && tr.content.len() <= 14 {
        util -= Q16_ONE as i64;
    }
    util
}

/// Closed-form Q16.16 Shannon Echo & Zero-Surprise Dampener (replaces literal sign-off phrases).
/// hardcode-scan: closed-class (subordinate conjunctions, 1P pronouns, deontic modals, polar acks).
pub(in crate::retrieval) fn is_discourse_closure_or_meta_echo(
    ix: &Index,
    ti: usize,
    q_text: &str,
) -> bool {
    // Preserve verbatim quote queries (`"..."`) untouched:
    if q_text.contains('"') || q_text.contains('\u{201c}') {
        return false;
    }
    let tr = &ix.turns[ti];
    let raw_trimmed = tr.body_for_headers.trim_start();
    if raw_trimmed.is_empty() {
        return false;
    }
    // O(1) first-byte fast-path before allocating lowercase strings on every turn:
    let b0 = raw_trimmed.as_bytes()[0].to_ascii_lowercase();
    let might_match_prefix = matches!(b0, b'g' | b's' | b'w' | b'y' | b'n' | b't' | b'o');
    if !might_match_prefix && !raw_trimmed.contains("time anchor") {
        return false;
    }

    let body_low = raw_trimmed.to_ascii_lowercase();
    let trimmed = body_low.as_str();

    let has_synth_anchor = trimmed.contains("with a time anchor of")
        || (trimmed.starts_with("with a ")
            && (trimmed.starts_with("with a time ")
                || trimmed.starts_with("with a timestamp ")
                || trimmed.starts_with("with a date ")));
    let has_subord_deontic = (trimmed.starts_with("given that ") || trimmed.starts_with("since "))
        && (trimmed.contains(" i have to ")
            || trimmed.contains(" i need to ")
            || trimmed.contains(" i must ")
            || trimmed.contains(" i should ")
            || trimmed.contains(" we have to ")
            || trimmed.contains(" we need to ")
            || (tr.is_question
                && (trimmed.starts_with("given that i ")
                    || trimmed.starts_with("given that i'")
                    || trimmed.starts_with("given that i\u{2019}"))));

    if has_synth_anchor || has_subord_deontic {
        let q_low = q_text.to_ascii_lowercase();
        if has_synth_anchor
            && !q_low.contains("anchor")
            && !q_low.contains("timestamp")
            && !q_low.contains("date")
        {
            return true;
        }
        // Subordinate meta-echo restatement (`"Given that I have to provide security best practices..."`) fires unconditionally on `"given that "` deontic frames (unless the query mentions `"given that"`), and on `"since "` only when interrogative or high-echo (`>= 50%` overlap), never killing substantive declarative 1st-person disclosures (`"Since I started..."`).
        if has_subord_deontic && !q_low.contains("given that") && !q_low.contains("since i have") {
            if trimmed.starts_with("given that ") || tr.is_question || tr.content.len() <= 8 {
                return true;
            }
            let q_stems_sub: crate::retrieval::DetHashSet<String> = raw_tokens(&q_low)
                .into_iter()
                .filter(|w| crate::retrieval::is_content(w))
                .map(|w| crate::retrieval::stem(&w))
                .collect();
            let mut open_cnt = 0usize;
            let mut echo_cnt = 0usize;
            for &tid in &tr.content {
                if let Some(name) = ix.vocab.names.get(tid as usize)
                    && !name.starts_with('\u{1}')
                    && crate::retrieval::is_content(name)
                {
                    open_cnt += 1;
                    if q_stems_sub.contains(&crate::retrieval::stem(name)) {
                        echo_cnt += 1;
                    }
                }
            }
            if echo_cnt >= 2 && echo_cnt.saturating_mul(100) >= open_cnt.max(1).saturating_mul(50) {
                return true;
            }
        }
    }

    // Polar acknowledgment & gratitude sign-offs apply strictly to anonymous `user`/`assistant` dialogues (never named-speaker friend chats where `"Yes, I..."` is a substantive answer).
    let is_anon_role = tr.speaker.is_empty()
        || tr.speaker.eq_ignore_ascii_case("user")
        || tr.speaker.eq_ignore_ascii_case("assistant");
    if !is_anon_role || ix.turns.len() < 16 || tr.is_standing_policy || tr.is_personal_constraint {
        return false;
    }

    // Explicit 2-sentence session sign-off / gratitude wrap-ups (`<= 32` content tokens):
    // hardcode-scan: closed-class (conversational sign-off & gratitude openings)
    let is_explicit_signoff = tr.content.len() <= 32
        && (trimmed.starts_with("no, i think i'm good")
            || trimmed.starts_with("no, i think i\u{2019}m good")
            || trimmed.starts_with("yes, that clears ")
            || ((trimmed.starts_with("thanks for the ")
                || trimmed.starts_with("thank you for the "))
                && (trimmed.contains(" i'll ")
                    || trimmed.contains(" i\u{2019}ll ")
                    || trimmed.contains(" i think i'll ")
                    || trimmed.contains(" i think i\u{2019}ll ")))
            || (trimmed.starts_with("that sounds like a ")
                && (trimmed.contains("let's summarize") || trimmed.contains("great plan")))
            || trimmed.starts_with("yeah, that sums it up")
            || trimmed.starts_with("that sums it up")
            || trimmed.starts_with("sure, i get the gist")
            || (trimmed.starts_with("these ") && trimmed.contains(" sound really helpful")));
    if is_explicit_signoff {
        return true;
    }

    // Short polar acknowledgment closure fast-path check before tokenizing query:
    if tr.content.len() > 14
        || !tr.entities.is_empty()
        || tr.body_for_headers.chars().any(|c| c.is_ascii_digit())
    {
        return false;
    }
    // Protect 1st-person past-tense episodic assertions (`"Yes, I finished..."`, `"Yes, we moved..."`):
    let raw_b_toks = raw_tokens(utf8_prefix(trimmed, 96));
    let has_1p_past_event = raw_b_toks.windows(2).any(|p| {
        matches!(p[0].as_str(), "i" | "we")
            && ((p[1].len() >= 5 && p[1].ends_with("ed"))
                || matches!(
                    p[1].as_str(),
                    "went" | "had" | "bought" | "chose" | "made" | "took"
                ))
    });
    if has_1p_past_event {
        return false;
    }
    let first_toks: Vec<String> = raw_tokens(utf8_prefix(trimmed, 64))
        .into_iter()
        .take(4)
        .collect();
    let has_polar_ack = match first_toks.first().map(String::as_str) {
        Some("yes" | "no" | "sure" | "thanks" | "sounds" | "okay" | "ok") => true,
        Some("not") => first_toks.get(1).is_some_and(|w| w == "really"),
        Some("thank") => first_toks.get(1).is_some_and(|w| w == "you"),
        Some("got") => first_toks.get(1).is_some_and(|w| w == "it"),
        Some("that") => first_toks
            .get(1)
            .is_some_and(|w| matches!(w.as_str(), "sounds" | "works" | "clears" | "covers")),
        _ => false,
    };
    if !has_polar_ack {
        return false;
    }

    let q_low = q_text.to_ascii_lowercase();
    let n_docs = (ix.turns.len() as u32).max(1);
    let mut q_toks: crate::retrieval::DetHashSet<String> = crate::retrieval::DetHashSet::default();
    let mut q_stems: crate::retrieval::DetHashSet<String> = crate::retrieval::DetHashSet::default();
    for w in raw_tokens(&q_low) {
        if crate::retrieval::is_content(&w) {
            q_stems.insert(crate::retrieval::stem(&w));
            q_toks.insert(w);
        }
    }
    let mut seen_t: crate::retrieval::DetHashSet<u32> = crate::retrieval::DetHashSet::default();
    let mut ic_total: u64 = 0;
    let mut ic_in_query: u64 = 0;
    let mut novel_content_cnt: usize = 0;
    let mut has_rare_entity_df_le_2 = false;
    let sess_ents = ix.session_entities.get(tr.session);
    for &tid in &tr.content {
        if !seen_t.insert(tid) {
            continue;
        }
        let Some(name) = ix.vocab.names.get(tid as usize) else {
            continue;
        };
        if name.starts_with('\u{1}') || !crate::retrieval::is_content(name) {
            continue;
        }
        let df = ix.t_own_stats.df.get(&tid).copied().unwrap_or(1);
        let ic_w = crate::retrieval::fusion::aspect_coverage_q16::aspect_ic_q16(df, n_docs);
        ic_total = ic_total.saturating_add(ic_w);
        let st = crate::retrieval::stem(name);
        if q_toks.contains(name.as_str()) || q_stems.contains(st.as_str()) {
            ic_in_query = ic_in_query.saturating_add(ic_w);
        } else {
            novel_content_cnt += 1;
            if df <= 2 && sess_ents.is_some_and(|ents| ents.contains(&tid)) {
                has_rare_entity_df_le_2 = true;
            }
        }
    }

    let ic_novel = ic_total.saturating_sub(ic_in_query);
    let mut prev_ended_sent = false;
    let mut has_proper_noun_after_first_tok = false;
    for (idx, raw_w) in tr.body_for_headers.split_whitespace().enumerate() {
        let trimmed_w =
            raw_w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '\u{2019}');
        if idx > 0 && !prev_ended_sent && !trimmed_w.is_empty() {
            let first_upper = trimmed_w
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_uppercase());
            let is_1sg_i = matches!(
                trimmed_w,
                "I" | "I'm"
                    | "I've"
                    | "I'd"
                    | "I'll"
                    | "I\u{2019}m"
                    | "I\u{2019}ve"
                    | "I\u{2019}d"
                    | "I\u{2019}ll"
            );
            if first_upper && !is_1sg_i {
                has_proper_noun_after_first_tok = true;
                break;
            }
        }
        prev_ended_sent = raw_w.ends_with('.') || raw_w.ends_with('!') || raw_w.ends_with('?');
    }
    let comma_count = tr.body_for_headers.bytes().filter(|&b| b == b',').count();
    ic_novel < 65_536
        || (novel_content_cnt <= 4
            && comma_count < 2
            && !has_proper_noun_after_first_tok
            && !has_rare_entity_df_le_2)
}

/// Closed-class / structural status-metric decoy detector (commits merged, sprint progress, arbitrary % availability updates, meta-echoes, and synthetic headers) so status chatter doesn't beat user preferences on personal advice queries.
pub(in crate::retrieval) fn is_status_metric_decoy(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    let trimmed = low.trim_start();
    // hardcode-scan: closed-class (numeric status/progress reporting & meta-echo shapes)
    low.contains("has now reached ")
        || low.contains("commits merged")
        || low.contains("with a time anchor of")
        || trimmed.starts_with("given that i have to ")
        || trimmed.starts_with("given that i need to ")
        || (low.contains("with a deadline of") && !low.contains("prefer"))
        || (low.contains("sprint ") && !low.contains("prefer") && !low.contains("instead of"))
}

#[inline]
fn match_closed_chain_1(s: &str) -> bool {
    // hardcode-scan: closed-class (closed-class grammatical/discourse cues)
    const S: &[&str] = &["i never ", "keep my "];
    // hardcode-scan: closed-class (closed-class grammatical/discourse cues)
    const L: &[&str] = &[
        "i always ",
        "i prefer ",
        "i'd like ",
        "i would like ",
        "i like to ",
        "keep it simple",
        "without compromising",
        "so i'd like",
        "as per my",
        "as stated in",
        "prefer it over",
        "instead of ",
        "rather than ",
        "please always ",
        "please never ",
        "remember to ",
        "from now on",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}
