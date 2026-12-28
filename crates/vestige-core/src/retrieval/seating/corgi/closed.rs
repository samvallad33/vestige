#[inline]
pub(super) fn has_closed_cue_1(s: &str) -> bool {
    const S: &[&str] = &["when is "];
    const L: &[&str] = &[
        "when was ",
        "when were ",
        "when did ",
        "when are ",
        "when will ",
        "what date",
        "which date",
        "what day ",
        "which day ",
        "which month",
        "which year",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_cue_2(s: &str) -> bool {
    const S: &[&str] = &[
        "did i ", "did we ", "did you ", "have i ", "have we ", "had i ", "was my ", "were my ",
        "was i ", "were we ", "who did ", "who was ", "who is ",
    ];
    const L: &[&str] = &[
        "what was ",
        "what were ",
        "what did ",
        "where did ",
        "where was ",
        "where do i ",
        "where am i ",
        "remind me of ",
        "what is my current",
        "what's my current",
        "what\u{2019}s my current",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_cue_3(s: &str) -> bool {
    const S: &[&str] = &["how to ", "explain "];
    const L: &[&str] = &[
        "how should i ",
        "how do i ",
        "how can i ",
        "how would i ",
        "can you explain",
        "could you explain",
        "walk me through",
        "show me how",
        "what is the best way",
        "what's the best way",
        "step by step",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_cue_4(s: &str) -> bool {
    const S: &[&str] = &["suggest", "any tips"];
    const L: &[&str] = &[
        "recommend",
        "good options",
        "any options",
        "any advice",
        "any ideas",
        "what should i pick",
        "what should i choose",
        "which should i",
        "i'm planning ",
        "i\u{2019}m planning ",
        "i am planning ",
        "i'm looking for ",
        "i\u{2019}m looking for ",
        "i am looking for ",
        "would you suggest",
        "would you recommend",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn in_closed_toks_5(s: &str) -> bool {
    const S: &[&str] = &[
        "append", "check", "cite", "confirm", "convert", "display", "format", "label", "prefix",
        "quote", "round", "specify", "verify", "write",
    ];
    const L: &[&str] = &["abbreviate", "capitalize", "reconfirm"];
    S.binary_search(&s).is_ok() || L.binary_search(&s).is_ok()
}

#[inline]
pub(super) fn in_closed_toks_6(s: &str) -> bool {
    const S: &[&str] = &[
        "avoid", "choose", "enjoy", "like", "love", "pick", "plan", "planning", "prefer",
        "schedule", "suggest", "want",
    ];
    const L: &[&str] = &["recommend", "scheduling"];
    S.binary_search(&s).is_ok() || L.binary_search(&s).is_ok()
}
