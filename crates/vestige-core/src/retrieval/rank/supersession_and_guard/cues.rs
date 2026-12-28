use super::*;

/// Closed-class grammatical/wh/temporal/discourse scaffold words excluded from selective `topical_mask` and `star_bit` calculation.
pub(super) fn is_scaffold_token(w: &str) -> bool {
    const S: &[&str] = &[
        "actually", "address", "after", "ago", "also", "always", "am", "amount", "any", "anything",
        "are", "ask", "asked", "attend", "attended", "average", "be", "been", "before", "being",
        "best", "between", "can", "cost", "could", "count", "day", "days", "detail", "details",
        "did", "do", "does", "doing", "done", "earliest", "event", "events", "exact", "first",
        "footage", "gave", "get", "give", "go", "going", "good", "got", "had", "happened", "has",
        "have", "having", "help", "how", "is", "just", "kind", "know", "last", "lately", "latest",
        "level", "location", "long", "look", "looking", "made", "make", "many", "may", "mention",
        "might", "month", "months", "more", "most", "much", "must", "name", "names", "need",
        "never", "next", "now", "number", "numbers", "often", "order", "passed", "past", "peak",
        "price", "rate", "really", "recent", "recently", "said", "say", "score", "shall", "should",
        "since", "size", "some", "specific", "spent", "start", "started", "status", "take",
        "target", "tell", "thing", "things", "think", "time", "times", "title", "today",
        "tomorrow", "took", "total", "type", "value", "visit", "visited", "want", "was", "way",
        "ways", "week", "weeks", "went", "were", "what", "when", "where", "which", "who", "whom",
        "whose", "why", "will", "would", "year", "years",
    ];
    const L: &[&str] = &[
        "currently",
        "everything",
        "mentioned",
        "participate",
        "participated",
        "something",
        "yesterday",
    ];
    S.binary_search(&w).is_ok() || L.binary_search(&w).is_ok()
}

/// Closed-class check for explicit historical/origin/order queries where we must NOT prefer a later update over the original historical fact.
pub(super) fn is_historical_or_order_query(q_text: &str) -> bool {
    let ql = q_text.to_ascii_lowercase();
    let explicit_current_or_update = has_closed_phrase_1(&ql);
    let hard_hist = has_closed_phrase_2(&ql);
    if hard_hist {
        return true;
    }
    if explicit_current_or_update {
        return false;
    }
    has_closed_phrase_3(&ql)
}

/// Closed-class check for explicit factual WH-state questions (strictly excluding imperative task/instruction-following prompts like `"Draft a..."` or `"Write a..."`, and NEVER trusting Stage 03's broad `it.current_state` default).
pub(super) fn is_explicit_wh_fact_query(q_text: &str) -> bool {
    if is_historical_or_order_query(q_text) {
        return false;
    }
    let ql = q_text.trim().to_ascii_lowercase();
    if !ql.ends_with('?') {
        return false;
    }
    if ql.starts_with("write ")
        || ql.starts_with("draft ")
        || ql.starts_with("create ")
        || ql.starts_with("generate ")
        || ql.starts_with("help me ")
        || ql.starts_with("can you ")
        || ql.starts_with("could you ")
        || ql.starts_with("would you ")
        || ql.starts_with("have i ")
        || ql.starts_with("have we ")
        || ql.contains("what should")
        || ql.contains("what are some")
        || ql.contains("pros and cons")
        || ql.contains("what approach")
        || ql.contains("best way")
        || ql.contains("optimal time")
    {
        return false;
    }
    has_closed_phrase_4(&ql)
        || ((ql.starts_with("what ") || ql.starts_with("who ") || ql.starts_with("where "))
            && (ql.contains(" does ") || ql.contains(" do i ") || ql.contains(" is ")))
}

/// Closed-class check for present/current-state factual queries.
pub(super) fn is_present_state_query(q_text: &str, it: &QueryIntent) -> bool {
    if is_historical_or_order_query(q_text) {
        return false;
    }
    let ql = q_text.trim().to_ascii_lowercase();
    // Exempt existential past-experience queries ("Have I integrated Flask-Login...?", "Have we used X before?", "Did I ever...") from present-state supersession overwrites.
    if ql.starts_with("have i ")
        || ql.starts_with("have we ")
        || ql.contains("have i ever")
        || ql.contains("did i ever")
        || ql.ends_with(" before?")
        || ql.ends_with(" before.")
    {
        return false;
    }
    if it.current_state {
        return true;
    }
    is_explicit_wh_fact_query(q_text)
        || [
            "what time is ",
            "what are ",
            " do i ",
            "is my ",
            "are my ",
            "what payment ",
            "what method ",
            "is used for",
            "am i ",
        ]
        .iter()
        .any(|p| ql.contains(p))
}

/// Closed-class state-update / supersession discourse markers indicating that a later turn supersedes an earlier fact or schedule.
pub(super) fn has_update_or_supersession_marker(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    has_closed_phrase_5(&low)
}

/// Closed-class epistemic self-correction markers indicating that an earlier memory was factually mistaken (supersedes even on past-tense `"what was "` queries).
pub(super) fn has_epistemic_self_correction_marker(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    [
        "was misremembering",
        "misremembered",
        "to correct myself",
        "mixing up",
        "mixed up",
        "turns out",
    ]
    .iter()
    .any(|p| low.contains(p))
}

/// Closed-class cues marking `t0` itself as an explicitly initial or superseded state.
pub(super) fn has_initial_or_stale_cue(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    [
        "initially ",
        "originally ",
        "was planning ",
        "previously ",
        "at first ",
    ]
    .iter()
    .any(|p| low.contains(p))
}

/// Compute selective `topical_mask` and lowest-DF exact grounded `star_bit`.
pub(super) fn compute_topical_and_star(ctx: &RankCtx<'_>) -> (u64, u64, Vec<String>) {
    let mut speaker_vocab: DetHashSet<String> = DetHashSet::default();
    if ctx.has_named_speakers_eff {
        for tr in &ctx.ix.turns {
            if !tr.speaker.is_empty() {
                speaker_vocab.insert(tr.speaker.to_ascii_lowercase());
            }
        }
    }
    let bindings = ctx.ix.nicks.bindings_in(&ctx.q.text);
    let mut queried_speakers = Vec::new();
    if ctx.has_named_speakers_eff {
        for tok in raw_tokens(&ctx.q.text) {
            let low = tok.to_ascii_lowercase();
            let canon = bindings.get(&low).cloned().unwrap_or(low);
            if speaker_vocab.contains(&canon) && !queried_speakers.contains(&canon) {
                queried_speakers.push(canon);
            }
        }
    }

    let max_g = ctx.plan.groups.len().min(62);
    let max_star_df = ((ctx.nt / 7).clamp(10, 40)) as u32;
    let mut group_min_exact_df = vec![u32::MAX; max_g];
    for qt in &ctx.plan.terms {
        if let Some(gi) = qt.group
            && gi < max_g
            && qt.exact_hit
            && let Some(&df) = ctx.ix.t_own_stats.df.get(&qt.id)
            && df > 0
            && df < group_min_exact_df[gi]
        {
            group_min_exact_df[gi] = df;
        }
    }

    let mut topical_mask = 0u64;
    let mut star_bit = 0u64;
    let mut best_star_key: (bool, u32) = (false, u32::MAX);
    // Capitalized non-initial proper nouns in the query (`Starlight`, `Siam`, `Basil`, `LeadGen`, `TechSolutions`, `Hanoi`) are canonical entity anchors and take priority over lower-DF generic adjectives/participles like `"approved"`.
    let mut proper_words: DetHashSet<String> = DetHashSet::default();
    for (wi, raw_w) in ctx.q.text.split_whitespace().enumerate() {
        let clean = raw_w.trim_matches(|c: char| !c.is_ascii_alphanumeric());
        if wi > 0
            && clean.len() >= 3
            && clean.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        {
            proper_words.insert(clean.to_ascii_lowercase());
            proper_words.insert(stem(&clean.to_ascii_lowercase()));
        }
    }
    for gi in 0..max_g {
        let bit = 1u64 << gi;
        if (ctx.grounded_group_mask & bit) == 0 {
            continue;
        }
        let gword = ctx.plan.groups[gi].to_ascii_lowercase();
        if gword.len() < 2
            || !is_content(&gword)
            || is_scaffold_token(&gword)
            || speaker_vocab.contains(&gword)
        {
            continue;
        }
        topical_mask |= bit;
        let df = group_min_exact_df[gi];
        if df <= max_star_df {
            let is_prop = proper_words.contains(&gword) || proper_words.contains(&stem(&gword));
            let key = (is_prop, df);
            let better = match (key.0, best_star_key.0) {
                (true, false) => true,
                (false, true) => false,
                _ => key.1 < best_star_key.1,
            };
            if better {
                best_star_key = key;
                star_bit = bit;
            }
        }
    }
    (topical_mask, star_bit, queried_speakers)
}
