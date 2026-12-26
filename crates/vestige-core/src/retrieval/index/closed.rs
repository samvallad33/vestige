#[inline]
pub(super) fn in_closed_set_1(k: impl AsRef<str>) -> bool {
    const S: &[&str] = &[
        "am", "avoid", "can't", "cannot", "cant", "don't", "dont", "got", "had", "have", "i'm",
        "i've", "im", "ive", "my", "never", "our", "without",
    ];
    S.binary_search(&k.as_ref()).is_ok()
}

#[inline]
pub(super) fn has_closed_phrase_1(s: &str) -> bool {
    const S: &[&str] = &[
        "add_", "update_", "process_", "create_", "cancel_", "delete_", "remove_", "modify_",
        "edit_", "set_", "change_", "submit_", "place_", "apply_", "issue_", "refund_", "book_",
        "rebook_", "patch_", "post_", "put_", "write_",
    ];
    const L: &[&str] = &["exchange_"];
    S.iter().any(|p| s.starts_with(p)) || L.iter().any(|p| s.starts_with(p))
}

#[inline]
pub(super) fn match_closed_chain_2(s: &str) -> bool {
    const S: &[&str] = &["plan to ", "gonna "];
    const L: &[&str] = &[
        "off to go ",
        "thinking about ",
        "planning to ",
        "going to ",
        "might go ",
        "maybe we can",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn match_closed_chain_3(s: &str) -> bool {
    const S: &[&str] = &["i am ", "i'm ", "i have ", "my "];
    const L: &[&str] = &[
        "i\u{2019}m ",
        "i've been ",
        "i\u{2019}ve been ",
        "i recently ",
    ];
    S.iter().any(|p| s.starts_with(p)) || L.iter().any(|p| s.starts_with(p))
}

#[inline]
pub(super) fn match_closed_chain_4(s: &str) -> bool {
    const S: &[&str] = &["i'm good", "i'm fine", "i'm ok", "i'm done"];
    const L: &[&str] = &[
        "i\u{2019}m good",
        "i am good",
        "i\u{2019}m fine",
        "i am fine",
        "i'm sorry",
        "i'm ready",
    ];
    S.iter().any(|p| s.starts_with(p)) || L.iter().any(|p| s.starts_with(p))
}
