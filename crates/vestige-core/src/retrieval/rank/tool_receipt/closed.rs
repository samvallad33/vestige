#[inline]
pub(super) fn has_closed_phrase_1(s: &str) -> bool {
    const S: &[&str] = &["as-is", "as is", "no extra"];
    const L: &[&str] = &[
        "unchanged",
        "not adding",
        "without adding",
        "no changes",
        "don't add",
        "do not add",
        "leave the ",
        "keeping the ",
        "keep it read",
        "read-only",
        "wasn't treated as",
        "not treated as",
        "not processed as",
        "no label or shipment",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_phrase_2(s: &str) -> bool {
    const L: &[&str] = &[
        "please go ahead",
        "go ahead and",
        "i'd like a ",
        "i’d like a ",
        "i would like a ",
        "yes, please",
        "no, that's all",
        "no, that’s all",
        "please add ",
        "please process ",
    ];
    L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_phrase_3(s: &str) -> bool {
    const S: &[&str] = &["updated ", "still on", "canceled"];
    const L: &[&str] = &[
        "processed",
        "full refund",
        "return label",
        "still set to",
        "still has",
        "preserved",
        "cancelled",
        "exchanged",
        "final outcome",
        "restocking fee",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_phrase_4(s: &str) -> bool {
    const S: &[&str] = &["only ran"];
    const L: &[&str] = &[
        "made no changes",
        "without adding",
        "nothing has been changed",
        "have not changed",
        "not processed as",
        "was not processed",
        "no additional changes",
        "left unchanged",
        "remains unchanged",
        "no changes were made",
        "haven't changed",
        "have not added",
        "not added anything",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}
