#[inline]
pub(super) fn in_closed_set_1(k: impl AsRef<str>) -> bool {
    const S: &[&str] = &[
        "change", "changed", "increase", "keep", "kept", "lower", "lowered", "move", "moved",
        "raise", "raised", "reduce", "reduced", "set", "switch", "switched", "update", "updated",
    ];
    const L: &[&str] = &["increased"];
    S.binary_search(&k.as_ref()).is_ok() || L.binary_search(&k.as_ref()).is_ok()
}

#[inline]
pub(super) fn has_closed_cue_1(s: &str) -> bool {
    const L: &[&str] = &[
        "just to verify",
        "just verifying",
        "still set to",
        "double check",
        "double-check",
        "confirm that",
        "verify that",
        "verify one last",
        "confirm if",
        "confirm whether",
        "is it still",
        "are we still",
        "to make sure",
    ];
    L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_cue_2(s: &str) -> bool {
    const S: &[&str] = &["all set", "all done"];
    const L: &[&str] = &[
        "that's all",
        "thats all",
        "that is all",
        "nothing else",
        "thanks for confirming",
        "thank you for confirming",
        "that's everything",
        "thats everything",
        "that is everything",
        "no more questions",
        "we're done",
        "we are done",
        "no further",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_cue_3(s: &str) -> bool {
    const S: &[&str] = &["go ahead"];
    const L: &[&str] = &[
        "please proceed",
        "looks good, proceed",
        "looks good proceed",
        "yes, proceed",
        "yes proceed",
        "please confirm",
        "please process",
        "process it",
        "submit it",
        "that matches",
        "sounds good, please",
        "sounds good please",
        "confirmed, please",
        "yes, please",
        "yes please",
        "approve it",
        "approved, proceed",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_cue_4(s: &str) -> bool {
    const S: &[&str] = &["shall i "];
    const L: &[&str] = &[
        "would you like me to",
        "should i ",
        "do you want me to",
        "please confirm",
        "can you confirm",
        "could you confirm",
        "ready to ",
        "go ahead and ",
        "proceed with ",
        "let me know if",
        "does that look",
        "does this look",
        "is that correct",
        "look good",
        "to confirm",
        "before i ",
        "anything else",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn match_closed_chain_5(s: &str) -> bool {
    const S: &[&str] = &[" what ", " where ", " when ", " who ", " why ", " which "];
    const L: &[&str] = &[" how many ", " how much ", " how long "];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}
