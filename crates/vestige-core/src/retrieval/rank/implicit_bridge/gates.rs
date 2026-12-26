use super::*;

/// Closed-class conversational advice/request/temporal wrapper words stripped before FST concept expansion and non-scaffold match counting.
pub(super) fn is_wrapper_or_scaffold(w: &str) -> bool {
    const S: &[&str] = &[
        "actually", "advice", "ago", "also", "always", "am", "another", "any", "anyone",
        "anything", "are", "ask", "asked", "asking", "aware", "back", "be", "been", "before",
        "being", "best", "better", "bit", "bought", "buy", "buying", "can", "close", "could",
        "day", "days", "describe", "details", "did", "do", "does", "doing", "done", "ever",
        "everyone", "explain", "far", "feel", "feeling", "first", "focus", "future", "gave", "get",
        "getting", "give", "go", "going", "gone", "good", "got", "gotten", "great", "had", "has",
        "have", "having", "help", "how", "idea", "ideas", "is", "just", "keep", "kind", "knew",
        "know", "known", "last", "lately", "latest", "likely", "list", "little", "long", "look",
        "looking", "made", "make", "making", "many", "may", "mention", "might", "mind", "month",
        "months", "more", "most", "much", "must", "need", "needed", "never", "new", "next", "nice",
        "nothing", "now", "often", "open", "optimal", "option", "options", "other", "people",
        "person", "plan", "planned", "planning", "prepare", "prepared", "question", "really",
        "reason", "recent", "recently", "safe", "said", "say", "shall", "share", "should", "some",
        "someone", "soon", "sort", "special", "start", "started", "starting", "suggest", "take",
        "taken", "taking", "tell", "thank", "thanks", "thing", "things", "think", "thinking",
        "thought", "time", "times", "tip", "tips", "today", "told", "tomorrow", "tonight", "took",
        "try", "trying", "type", "upcoming", "useful", "want", "wanted", "wants", "was", "way",
        "ways", "week", "weekend", "weeks", "went", "were", "what", "when", "where", "which",
        "who", "whom", "whose", "why", "will", "worth", "would", "year", "years",
    ];
    const L: &[&str] = &[
        "available",
        "considerations",
        "considered",
        "currently",
        "effective",
        "effectively",
        "everything",
        "experience",
        "experiencing",
        "information",
        "interested",
        "mentioned",
        "necessary",
        "preparations",
        "preparing",
        "previously",
        "questions",
        "recommend",
        "recommendation",
        "recommendations",
        "recommended",
        "resources",
        "something",
        "suggested",
        "suggestion",
        "suggestions",
        "yesterday",
    ];
    S.binary_search(&w).is_ok() || L.binary_search(&w).is_ok()
}

/// Closed-class check for present-tense advice/safety/recommendation/decision query frames (excluding explicit past-memory recall phrasing like "did I / did you / when did").
pub(super) fn is_implicit_advice_frame(q_text: &str) -> bool {
    let ql = q_text.trim().to_ascii_lowercase();
    if has_closed_phrase_1(&ql) {
        return false;
    }
    // 1. General English modal/interrogative advice, safety, evaluation, and volitional frames.
    let has_modal_or_advice_mood = (ql.ends_with('?')
        && (ql.starts_with("are ") || ql.contains(", are ") || ql.contains("; are ")))
        || has_advice_mood_cue(&ql);
    if has_modal_or_advice_mood {
        return true;
    }
    // 2. General present-tense auxiliary/modal yes-no evaluative question (`?`) with 1st-person subject that is not a past/temporal or profile-recall lookup (e.g., "Would this be an issue for my schedule?", "Do I need to worry about...?").
    let toks = raw_tokens(&ql);
    let has_1sg = toks.iter().any(|w| {
        matches!(
            w.as_str(),
            "i" | "i'm" | "i've" | "i'd" | "my" | "me" | "we" | "our"
        )
    });
    let starts_aux_yesno = toks.first().is_some_and(|w| {
        matches!(
            w.as_str(),
            "do" | "does"
                | "would"
                | "will"
                | "should"
                | "can"
                | "could"
                | "may"
                | "might"
                | "is"
                | "are"
                | "am"
        )
    });
    let has_past_temp_tok = toks.iter().any(|w| {
        matches!(
            w.as_str(),
            "ago" | "yesterday" | "last" | "first" | "before" | "after" | "previously" | "earlier"
        )
    });
    if ql.ends_with('?')
        && has_1sg
        && starts_aux_yesno
        && !has_past_temp_tok
        && !is_personal_profile_recall_query(q_text)
    {
        return true;
    }
    // 3. Present-tense benefactive imperative command without `?` (starts with non-WH/non-pronoun word and carries a benefactive `for the` / `for my` / `for our` frame).
    if !ql.ends_with('?')
        && (ql.contains(" for the ") || ql.contains(" for my ") || ql.contains(" for our "))
        && toks.first().is_some_and(|w| !in_closed_set_1(w.as_str()))
    {
        return true;
    }
    false
}

/// Closed-class check for direct 1st-person personal-profile recall queries (e.g.
pub(super) fn is_personal_profile_recall_query(q_text: &str) -> bool {
    let ql = q_text.to_ascii_lowercase();
    let explicit_told_you = ql.contains("did i tell")
        || ql.contains("did i ever tell")
        || ql.contains("have i told")
        || ql.contains("have i mentioned")
        || ql.contains("did i mention")
        || ql.contains("told you about");
    let toks = raw_tokens(&ql);
    if has_closed_phrase_2(&ql)
        || toks
            .iter()
            .any(|w| matches!(w.as_str(), "first" | "last" | "ago" | "yesterday"))
        || (ql.contains("earlier") && !explicit_told_you)
        || (ql.starts_with("which ") && ql.contains(" or "))
    {
        return false;
    }
    let has_1sg = toks
        .iter()
        .any(|w| matches!(w.as_str(), "i" | "my" | "me" | "mine" | "we" | "our"));
    if !has_1sg {
        return false;
    }
    let starts_q = toks.first().is_some_and(|w| {
        matches!(
            w.as_str(),
            "what"
                | "which"
                | "who"
                | "where"
                | "how"
                | "did"
                | "do"
                | "have"
                | "am"
                | "is"
                | "are"
                | "remind"
        )
    });
    starts_q
        || [
            "did i tell",
            "did i ever tell",
            "did i mention",
            "did i share",
            "have i told",
            "have i mentioned",
            "remind me",
            "for a living",
        ]
        .iter()
        .any(|p| ql.contains(p))
}

/// Closed-class explicit assistant memory-acknowledgment phrase check.
pub(super) fn is_explicit_memory_ack(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    has_closed_phrase_3(&low) || (low.contains("keep ") && low.contains(" in mind"))
}

/// Closed-class check for user imperative task prompts, discourse reactions/closings, or request/gratitude wrappers that must never be treated as personal-state disclosures.
pub(super) fn is_request_or_gratitude_wrapper(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    if let Some(first) = raw_tokens(&low).first()
        && in_closed_set_2(first.as_str())
    {
        return true;
    }
    has_closed_phrase_4(&low)
}

/// Closed-class check for assistant task-output, apology, or farewell-closing replies that confirm the preceding user turn was a task/reaction rather than a personal disclosure.
pub(super) fn is_assistant_task_or_closing_reply(text: &str) -> bool {
    let low = text.trim_start().to_ascii_lowercase();
    if low.starts_with("here is ")
        || low.starts_with("here are ")
        || low.starts_with("here's a ")
        || low.starts_with("here's an ")
        || low.starts_with("here's the ")
    {
        return true;
    }
    has_closed_phrase_5(&low)
}

/// True when a dialogue turn is a zero-substance greeting, farewell, or filler (e.g., "Hey Melanie! Just wanted to say hi!", "You're welcome!").
pub(super) fn is_zero_substance_greeting(tr: &TurnIx) -> bool {
    if tr.is_backchannel {
        return true;
    }
    let toks = raw_tokens(&tr.body_for_headers);
    if toks.len() > 16 {
        return false;
    }
    let low = tr.body_for_headers.to_ascii_lowercase();
    let has_greet = has_closed_phrase_6(&low);
    if has_greet && toks.len() <= 14 {
        return true;
    }
    // Ultra-short turn with zero non-scaffold tokens.
    let non_scaf = toks
        .iter()
        .filter(|w| is_content(w) && !is_wrapper_or_scaffold(w))
        .count();
    toks.len() <= 10 && non_scaf == 0
}

pub(super) fn has_closed_class_greeting_or_ack_lead(low: &str) -> bool {
    let trimmed = low.trim_start();
    [
        "hey ", "hi ", "hello ", "yep", "yeah", "haha", "wow", "thanks", "aw",
    ]
    .iter()
    .any(|p| trimmed.starts_with(p))
}

pub(super) fn is_zero_substance_greeting_with_hits(tr: &TurnIx, dh: u32, fh: u32) -> bool {
    if is_zero_substance_greeting(tr) {
        return true;
    }
    if dh == 0 && fh == 0 {
        let toks = raw_tokens(&tr.body_for_headers);
        if toks.len() <= 18
            && has_closed_class_greeting_or_ack_lead(&tr.body_for_headers.to_ascii_lowercase())
        {
            return true;
        }
    }
    false
}

/// Closed-class check for calendar weekday/month names excluded from co-hyponym sibling expansion so temporal words do not cross-match adjacent days or months.
pub(super) fn is_calendar_word(w: &str) -> bool {
    const S: &[&str] = &[
        "april", "august", "december", "february", "friday", "january", "july", "june", "march",
        "may", "monday", "november", "october", "saturday", "sunday", "thursday", "tuesday",
    ];
    const L: &[&str] = &["september", "wednesday"];
    S.binary_search(&w).is_ok() || L.binary_search(&w).is_ok()
}

/// Closed-class 1st-person preference, habit, affinity, or standing-goal stance detector used alongside `TurnIx::is_habitual` and `TurnIx::is_personal_constraint` to anchor B4 WordNet co-hyponym / LCS sibling resonance to the queried speaker's traits.
pub(super) fn is_speaker_preference_or_habit_turn(tr: &TurnIx) -> bool {
    if tr.is_habitual || tr.is_personal_constraint {
        return true;
    }
    if tr.is_question || tr.is_backchannel {
        return false;
    }
    let low = tr.body_for_headers.to_ascii_lowercase();
    has_closed_phrase_7(&low)
}

#[inline]
pub(super) fn turn_idf(nt: usize, df: u32) -> f32 {
    let n = (nt as f32).max(1.0);
    let d = (df as f32).max(0.5);
    ((n + 1.0) / (d + 0.5)).ln().max(0.5)
}
