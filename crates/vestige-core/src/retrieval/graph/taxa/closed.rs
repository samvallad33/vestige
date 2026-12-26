#[inline]
pub(super) fn has_closed_phrase_1(s: &str) -> bool {
    const S: &[&str] = &[
        "did i ", "did we ", "did you ", "how old ", "was i ", "were we ", "was my ", "were my ",
        "who was ",
    ];
    const L: &[&str] = &[
        "when did ",
        "where did ",
        "how many ",
        "how much ",
        "how long ",
        "what was ",
        "which session",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_phrase_2(s: &str) -> bool {
    const L: &[&str] = &[
        "i'll remember",
        "will remember",
        "make a note",
        "made a note",
        "i've noted",
        "noted down",
        "keep that in mind",
        "keep this in mind",
        "keep it in mind",
        "keep your ",
        "noted your ",
    ];
    L.iter().any(|p| s.contains(p))
}
