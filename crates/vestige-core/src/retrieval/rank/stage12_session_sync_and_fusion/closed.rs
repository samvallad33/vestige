#[inline]
pub(super) fn in_closed_set_1(k: impl AsRef<str>) -> bool {
    const S: &[&str] = &[
        "clear", "covered", "give", "issues", "over", "project", "provide", "resolved", "summary",
        "time", "various", "worked",
    ];
    const L: &[&str] = &[
        "approached",
        "comprehensive",
        "developed",
        "everything",
        "including",
        "progressed",
        "summarize",
        "understanding",
    ];
    S.binary_search(&k.as_ref()).is_ok() || L.binary_search(&k.as_ref()).is_ok()
}

#[inline]
pub(super) fn match_closed_chain_1(s: &str) -> bool {
    const S: &[&str] = &["did you "];
    const L: &[&str] = &[
        "have you ",
        "remind me",
        "last time",
        "previous conversation",
        "previous chat",
        "you recommended",
        "you suggested",
        "you provided",
        "you told me",
        "you gave me",
        "you mentioned",
        "you shared",
        "we talked about",
        "we discussed",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn match_closed_chain_2(s: &str) -> bool {
    const L: &[&str] = &[
        "i'm planning",
        "i'm looking",
        "i'm about to",
        "i'm working on",
        "i'm updating",
        "i'm thinking about",
        "i'm trying to decide",
        "i\u{2019}m planning",
        "i\u{2019}m looking",
        "i\u{2019}m about to",
        "i\u{2019}m working on",
        "i\u{2019}m updating",
        "i\u{2019}m thinking about",
        "i\u{2019}m trying to decide",
    ];
    L.iter().any(|p| s.starts_with(p))
}

#[inline]
pub(super) fn match_closed_chain_3(s: &str) -> bool {
    const S: &[&str] = &["suggest", "prefer", "i'd like"];
    const L: &[&str] = &[
        "recommend",
        "i would like",
        "i'm looking",
        "i'm working",
        "i'm planning",
        "can you help me",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn match_closed_chain_4(s: &str) -> bool {
    const S: &[&str] = &["thanks", "got it", "awesome"];
    const L: &[&str] = &[
        "this plan looks",
        "that looks ",
        "that sounds ",
        "thank you",
        "great idea",
    ];
    S.iter().any(|p| s.starts_with(p)) || L.iter().any(|p| s.starts_with(p))
}

#[inline]
pub(super) fn match_closed_chain_5(s: &str) -> bool {
    const S: &[&str] = &["suggest", "prefer", "i'd like"];
    const L: &[&str] = &[
        "recommend",
        "i would like",
        "i'm looking",
        "i'm working",
        "i'm planning",
        "can you help me",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}
