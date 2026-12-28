#[inline]
pub(super) fn has_closed_phrase_1(s: &str) -> bool {
    const S: &[&str] = &[" now?", "latest", "updated", "instead", "conflict"];
    const L: &[&str] = &[
        "currently",
        "right now",
        "most recent",
        "changed to",
        "switched to",
        "contradict",
        "inconsisten",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_phrase_2(s: &str) -> bool {
    const S: &[&str] = &[
        "used to", "first ", "before ", "how long", "how many", "when did", "ago", "order of",
        "earliest", "at first",
    ];
    const L: &[&str] = &[
        "originally",
        "initially",
        "planned to",
        "previously",
        "before the update",
        "before i changed",
        "before i moved",
        "before switching",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_phrase_3(s: &str) -> bool {
    const S: &[&str] = &[
        "who was ", " did i ", " did my ", " did we ", " have i ", " ever ",
    ];
    const L: &[&str] = &[
        "what were",
        "what was ",
        "where was ",
        " did you ",
        " have we ",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_phrase_4(s: &str) -> bool {
    const S: &[&str] = &[
        "what is ", "what's ", "where's ", "who is ", "who's ", "which ",
    ];
    const L: &[&str] = &[
        "what\u{2019}s ",
        "where is ",
        "where\u{2019}s ",
        "who\u{2019}s ",
        "who does ",
        "what does ",
        "where do i ",
        "what do i ",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_phrase_5(s: &str) -> bool {
    const S: &[&str] = &[
        "moved to", "update:", "now he's", "now it's", "rebooked", "instead.", "instead!",
        "canceled", "heads up", "mixed up", "realign", "up from ",
    ];
    const L: &[&str] = &[
        "extended to",
        "been extended",
        "reschedule",
        "rescheduled",
        "switched to",
        "switch over",
        "changed to",
        "change to",
        "decided to change",
        "change my ",
        "changed my mind",
        "changing the rules",
        "changed the rules",
        "finally changing",
        "assigned a new",
        "update on",
        "team update",
        "process update",
        "updated to",
        "updated the ",
        "updated its ",
        "just updated",
        "saw an update",
        "officially complete",
        "had to cancel",
        "no longer",
        "not anymore",
        "replaced by",
        "replaced with",
        "now replaced",
        "now retired",
        "now disabled",
        "now read-only",
        "now handling",
        "now she's",
        "now we're",
        "now coming",
        "appointed as",
        "rebooking",
        "moving forward",
        "from now on",
        "cancelled",
        "postponed",
        "pushed back",
        "pushed to",
        "deviated from",
        "later informed",
        "to correct myself",
        "was misremembering",
        "misremembered",
        "turns out",
        "migrated to",
        "used to see",
        "mixing up",
        "revised down",
        "revised our",
        "capped at",
        "now report",
        "shifting the",
        "switch to",
        "new default",
        "effective immediately",
        "much easier to just maintain",
        "ever since",
        "since then",
        "to reflect the new",
        "reflect the updated",
        "trying to update",
        "recently improved to",
        "has improved to",
        "down from ",
        "revised to",
        "adjusted to",
        "now set to",
        "changed from ",
        "switched from ",
        "updated from ",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}
