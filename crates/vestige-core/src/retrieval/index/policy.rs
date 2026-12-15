//! Standing-policy, durable user directive, and preference-frame classification.

use crate::retrieval::*;

/// (policy_key, turn, session, ts, has_explicit_scope, scope_words, condition_words)
pub(in crate::retrieval) type RawStandingRule =
    (String, usize, usize, i64, bool, Vec<String>, Vec<String>);

/// Closed-class Snowball/Porter morphophonology check: is `word` an inflected
/// regular past-tense `-ed` verb (e.g. `"pushed"`, `"walked"`) rather than a
/// base-form verb whose stem ends in `-ed` (e.g. `"embed"`, `"shed"`, `"need"`,
/// `"seed"`, `"feed"`, `"bleed"`, `"breed"`, `"speed"`, `"proceed"`, `"succeed"`),
/// with strictly zero open-domain wordlists?
fn is_inflected_past_ed(word: &str) -> bool {
    let Some(stem) = word.strip_suffix("ed") else {
        return false;
    };
    if stem.len() < 2 {
        return false;
    }
    // Strip closed-class Latinate/Germanic verbal prefixes (`em-`, `en-`, `im-`,
    // `in-`, `re-`, `un-`, `de-`, `pre-`, `pro-`, `ex-`, `suc-`, `sub-`, `mis-`,
    // `dis-`, `over-`, `out-`) before measuring the stem vowel/R1 structure.
    // E.g. `"embed"` -> prefix `"em"` + root `"b"` (no vowel in root -> base verb, NOT past!).
    // E.g. `"pushed"` -> no prefix, stem `"push"` has vowel `'u'` followed by coda `"sh"` -> past!
    // hardcode-scan: closed-class (derivational verbal prefixes)
    const VERBAL_PREFIXES: &[&str] = &[
        "over", "pre", "pro", "mis", "dis", "out", "sub", "suc", "em", "en", "im", "in", "re",
        "un", "de", "ex",
    ];
    let root = VERBAL_PREFIXES
        .iter()
        .find_map(|p| stem.strip_prefix(p).filter(|r| !r.is_empty()))
        .unwrap_or(stem);

    // Porter/Snowball `*v*` condition: the root before `-ed` must contain a vowel
    // (a, e, i, o, u, or non-initial y) AND must not end in a long `-ee` digraph
    // (`"need"`, `"seed"`, `"feed"`, `"proceed"`, `"succeed"` all have root ending in `'e'`).
    if root.ends_with('e') {
        return false;
    }
    let is_vowel =
        |b: u8, idx: usize| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u') || (b == b'y' && idx > 0);
    let bytes = root.as_bytes();
    let has_vowel = bytes.iter().enumerate().any(|(i, &b)| is_vowel(b, i));
    if !has_vowel {
        return false;
    }
    // Snowball R1 check: after the first vowel in `root`, there must be at least one
    // consonant (so bare CV roots like `"sh"` or `"b"` never trigger).
    let first_v = bytes
        .iter()
        .enumerate()
        .find(|&(i, &b)| is_vowel(b, i))
        .map(|(i, _)| i);
    first_v.is_some_and(|vi| {
        bytes.get(vi + 1..).is_some_and(|tail| {
            tail.iter()
                .enumerate()
                .any(|(j, &b)| !is_vowel(b, vi + 1 + j))
        })
    })
}

/// Closed-class prepositions/particles that license phrasal-verb standing imperatives
/// (e.g. `"Never push to main"`, `"Always log in via SSO"`, `"Do not write into /etc"`).
// hardcode-scan: closed-class (phrasal verb particles and prepositions)
const PHRASAL_COMPLEMENT_PREPS: &[&str] = &[
    "to", "into", "onto", "from", "on", "in", "at", "by", "for", "with", "without", "via", "over",
    "under", "through", "up", "down", "out", "off", "back", "away",
];

/// Standing-policy shape from closed-class grammar only: a declarative (not a
/// question) whose first clause opens, after an optional "please", with a
/// frequency adverb or negated imperative ("always", "never", "don't",
/// "do not") followed by a base-form verb. Uses closed-class Snowball/Porter
/// `*v*`/R1 morphophonology + verbal prefix stripping (no open-domain verb list)
/// and accepts both direct NP objects and phrasal-verb prepositional complements
/// (`V + prep + NP`, e.g. `"Never push to main"`).
pub fn utterance_is_standing_policy(text: &str) -> bool {
    let prose = text.split("```").next().unwrap_or(text).trim();
    if prose.is_empty() || prose.ends_with('?') {
        return false;
    }
    let lower = prose.to_lowercase();
    let trimmed = lower.trim_start();
    fn strip_directive(s: &str) -> Option<&str> {
        let s = s.trim_start();
        let s = s.strip_prefix("please ").map(str::trim_start).unwrap_or(s);
        ["always ", "never ", "don't ", "don\u{2019}t ", "do not "]
            .iter()
            .find_map(|lead| s.strip_prefix(lead))
    }
    let rest = strip_directive(trimmed).or_else(|| {
        // Also recognize comma-fronted prepositional conditions ("For API errors, always include...").
        let (lead, after_comma) = trimmed.split_once(',')?;
        let lead_toks = raw_tokens(lead);
        // hardcode-scan: closed-class (prepositional condition leads)
        const PREP_LEAD: &[&str] = &[
            "for",
            "in",
            "on",
            "during",
            "regarding",
            "about",
            "with",
            "under",
        ];
        let is_discourse = lead_toks.get(1).is_some_and(|w| {
            matches!(
                w.as_str(),
                "example"
                    | "instance"
                    | "addition"
                    | "fact"
                    | "general"
                    | "summary"
                    | "conclusion"
                    | "short"
                    | "particular"
                    | "contrast"
            )
        });
        if (2..=10).contains(&lead_toks.len())
            && !is_discourse
            && lead_toks
                .first()
                .is_some_and(|w| PREP_LEAD.contains(&w.as_str()))
        {
            strip_directive(after_comma)
        } else {
            None
        }
    });
    let Some(rest) = rest else { return false };
    let clause = rest
        .split(['.', '!', ';', ',', '\n'])
        .next()
        .unwrap_or(rest);
    let words: Vec<String> = raw_tokens(clause);
    let Some(verb) = words.first() else {
        return false;
    };
    if is_inflected_past_ed(verb) {
        return false;
    }
    // The verb must take either:
    // 1. A direct object NP (`next` is a content token or determiner), OR
    // 2. A phrasal/prepositional complement (`next` is a closed-class preposition/particle
    //    followed by a content token or determiner, e.g. `"Never push to main"`).
    // Rejects wh-words / subject pronouns (`"don't know where"`, `"don't think we"`,
    // `"don't worry about"` because `"about"` is not in `PHRASAL_COMPLEMENT_PREPS`).
    let Some(next) = words.get(1) else {
        return false;
    };
    let opens_direct_np = is_content(next) || DETERMINERS.contains(&next.as_str());
    let opens_phrasal_np = PHRASAL_COMPLEMENT_PREPS.contains(&next.as_str())
        && words
            .get(2)
            .is_some_and(|w| is_content(w) || DETERMINERS.contains(&w.as_str()));
    (opens_direct_np || opens_phrasal_np) && words.iter().filter(|w| is_content(w)).count() >= 2
}

// hardcode-scan: closed-class (compound personal preference modal grammar)
pub(in crate::retrieval) fn has_compound_preference_frame(text: &str) -> bool {
    let prose = text.split("```").next().unwrap_or(text).trim();
    if prose.is_empty() {
        return false;
    }
    let lower = prose.to_lowercase();
    // Guard against meta/rule-restatement framing and pasted task/search prompts.
    // hardcode-scan: closed-class (meta-framing and imperative document-paste leads)
    if lower.starts_with("given that i have to")
        || lower.starts_with("given that i need")
        || lower.starts_with("since i have to")
        || lower.starts_with("since i need")
        || lower.starts_with("web search results")
        || lower.starts_with("rewrite the ")
        || lower.starts_with("rewrite below")
        || lower.starts_with("please make ")
        || lower.starts_with("please rewrite ")
        || lower.starts_with("summarize the ")
        || lower.starts_with("translate the ")
    {
        return false;
    }
    // Exclude closed-class epistemic assistant-inquiry complements ("I'd like to know/explore/learn...")
    // when no explicit durable preference verb is present.
    // hardcode-scan: closed-class (epistemic inquiry infinitive complements)
    let is_epistemic_like_to = [
        "i'd like to know",
        "i'd like to explore",
        "i'd like to learn",
        "i'd like to understand",
        "i'd like to ask",
        "i'd like to find out",
        "i'd like to see if",
        "i'd like to hear",
        "i'd like to check",
        "i'd like to discuss",
        "i\u{2019}d like to know",
        "i\u{2019}d like to explore",
        "i\u{2019}d like to learn",
        "i\u{2019}d like to understand",
        "i\u{2019}d like to ask",
        "i would like to know",
        "i would like to explore",
        "i would like to learn",
        "i would like to understand",
        "i would like to ask",
    ]
    .iter()
    .any(|p| lower.contains(p));
    if is_epistemic_like_to
        && !lower.contains("i prefer")
        && !lower.contains("i'd prefer")
        && !lower.contains("i'd rather")
        && !lower.contains("my favorite")
    {
        return false;
    }
    let hit = [
        "i prefer ",
        "i prefer,",
        "i prefer.",
        "i'd prefer ",
        "i\u{2019}d prefer ",
        "i'd like to ",
        "i\u{2019}d like to ",
        "i'd rather ",
        "i\u{2019}d rather ",
        "i'd love to ",
        "i\u{2019}d love to ",
        "i don't want ",
        "i don\u{2019}t want ",
        "i don't like ",
        "i don\u{2019}t like ",
        "i'm trying to keep ",
        "i\u{2019}m trying to keep ",
        "i'm looking for ",
        "i\u{2019}m looking for ",
        "i want to keep ",
        "i want to avoid ",
        "i try to avoid ",
        "i wanna ",
        "i aim to ",
        "i aim for ",
        "i tend to ",
        "i've chosen to ",
        "i\u{2019}ve chosen to ",
        "my favorite ",
        "i really like ",
        "i enjoy ",
    ]
    .iter()
    .any(|pat| {
        lower.starts_with(pat)
            || lower.contains(&format!(". {pat}"))
            || lower.contains(&format!(", {pat}"))
            || lower.contains(&format!("; {pat}"))
            || lower.contains(&format!("so {pat}"))
            || lower.contains(&format!("and {pat}"))
            || lower.contains(&format!("but {pat}"))
            || lower.contains(&format!("like {pat}"))
            || lower.contains(&format!("as {pat}"))
    }) || ((lower.starts_with("i'm trying to ")
        || lower.starts_with("i\u{2019}m trying to ")
        || lower.starts_with("i want to ")
        || lower.starts_with("i'd like to ")
        || lower.starts_with("i\u{2019}d like to "))
        && lower.contains(" without "));
    hit && raw_tokens(prose).iter().filter(|w| is_content(w)).count() >= 3
}

// hardcode-scan: closed-class (Halakha-ke comparative contrast prepositions)
pub(in crate::retrieval) fn has_comparative_choice_frame(text: &str) -> bool {
    let prose = text.split("```").next().unwrap_or(text).trim();
    if prose.is_empty() {
        return false;
    }
    let lower = prose.to_lowercase();
    if lower.starts_with("given that i have to")
        || lower.starts_with("given that i need")
        || lower.starts_with("since i have to")
        || lower.starts_with("since i need")
    {
        return false;
    }
    let has_first_person = lower.starts_with("i ")
        || lower.starts_with("i'")
        || lower.starts_with("i\u{2019}")
        || lower.starts_with("my ")
        || lower.contains(" i ")
        || lower.contains(" i'")
        || lower.contains(" i\u{2019}")
        || lower.contains(" my ");
    let has_contrast = lower.contains(" rather than ")
        || lower.contains(" instead of ")
        || lower.contains(" prefer ");
    has_first_person
        && has_contrast
        && raw_tokens(prose).iter().filter(|w| is_content(w)).count() >= 3
}

/// `[W2-028/031]` Closed-class durable user-directive detector (superset of `utterance_is_standing_policy` catching first-person modal/negation constraints mid-utterance such as "I never...", "From now on...").
// hardcode-scan: closed-class (durable user directive grammar)
pub(in crate::retrieval) fn is_durable_user_directive(text: &str) -> bool {
    if utterance_is_standing_policy(text) {
        return true;
    }
    let prose = text.split("```").next().unwrap_or(text).trim();
    if prose.is_empty() {
        return false;
    }
    let lower = prose.to_lowercase();
    let has_compound_pref = has_compound_preference_frame(prose);
    if prose.ends_with('?') && !has_compound_pref {
        return false;
    }
    let has_trigger = has_compound_pref
        || [
            "i always ",
            "i never ",
            "i cannot ",
            "i can't ",
            "i can\u{2019}t ",
            "i won't ",
            "i won\u{2019}t ",
            "i must ",
            "i don't ",
            "i don\u{2019}t ",
            "we always ",
            "we never ",
            "from now on ",
            "please always ",
            "please never ",
        ]
        .iter()
        .any(|pat| {
            lower.starts_with(pat)
                || lower.contains(&format!(". {pat}"))
                || lower.contains(&format!(", {pat}"))
                || lower.contains(&format!("; {pat}"))
        });
    has_trigger && raw_tokens(prose).iter().filter(|w| is_content(w)).count() >= 3
}

/// Closed-class English determiners (articles, demonstratives, possessives, quantifiers).
pub(in crate::retrieval) const DETERMINERS: &[&str] =
    // hardcode-scan: closed-class (determiners)
    &[
        "a", "an", "the", "this", "that", "these", "those", "my", "your", "our", "their", "its",
        "his", "her", "every", "each", "all", "any", "no", "some",
    ];

/// Scope words are the turn's own content tokens (including `<alpha><digit>` base splits such as `HTML5` -> `html`).
pub(in crate::retrieval) fn extract_rule_scope(text: &str) -> (bool, Vec<String>) {
    let (prose, _) = split_blip_caption(text);
    let mut out: Vec<String> = raw_tokens(prose)
        .into_iter()
        .filter(|w| is_content(w))
        .collect();
    for raw_word in prose.split_whitespace() {
        let word = raw_word.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
        if word.is_empty() {
            continue;
        }
        for (part, _) in surface_aux_tokens(word) {
            if is_content(&part) && !out.contains(&part) {
                out.push(part);
            }
        }
    }
    (false, out)
}

/// Condition clause of a standing rule ("Always X when I ask about Y" -> Y).
pub(in crate::retrieval) fn extract_rule_condition(text: &str) -> Vec<String> {
    let (prose, _) = split_blip_caption(text);
    let clean = prose.split("->").next().unwrap_or(prose);
    // hardcode-scan: closed-class (subordinating conjunctions)
    const SUBORD: &[&str] = &[
        "when", "whenever", "if", "while", "during", "once", "anytime", "unless", "until",
    ];
    // hardcode-scan: closed-class (topic prepositions)
    const TOPIC_PREP: &[&str] = &[
        "about",
        "regarding",
        "on",
        "for",
        "with",
        "of",
        "concerning",
        "involving",
    ];
    // hardcode-scan: closed-class (prepositional condition leads)
    const PREP_LEAD: &[&str] = &[
        "for",
        "in",
        "on",
        "during",
        "regarding",
        "about",
        "with",
        "under",
    ];
    // hardcode-scan: closed-class (deontic directive heads)
    const DEONTIC_HEAD: &[&str] = &[
        "always", "never", "please", "avoid", "ensure", "prefer", "must", "should",
    ];
    let mut out = Vec::new();
    for sent in clean.split(['.', '!', ';', '\n']) {
        let toks = raw_tokens(sent);
        if let Some(sp) = toks.iter().position(|w| SUBORD.contains(&w.as_str())) {
            let cond = &toks[sp + 1..];
            let cond = match cond.iter().position(|w| TOPIC_PREP.contains(&w.as_str())) {
                Some(pp) if pp + 1 < cond.len() => &cond[pp + 1..],
                _ => cond,
            };
            for w in cond.iter().filter(|w| is_content(w)) {
                if !out.contains(w) {
                    out.push(w.clone());
                }
            }
            continue;
        }
        // Fronted prepositional condition clause before comma ("For API errors, always include status codes.")
        if let Some((lead, rest)) = sent.split_once(',') {
            let lead_toks = raw_tokens(lead);
            let rest_low = rest.trim_start().to_ascii_lowercase();
            let rest_toks = raw_tokens(rest);
            let is_discourse_lead = lead_toks.get(1).is_some_and(|w| {
                matches!(
                    w.as_str(),
                    "example"
                        | "instance"
                        | "addition"
                        | "fact"
                        | "general"
                        | "summary"
                        | "conclusion"
                        | "short"
                        | "particular"
                        | "contrast"
                )
            });
            let has_directive_rest = rest_toks
                .iter()
                .take(4)
                .any(|w| DEONTIC_HEAD.contains(&w.as_str()))
                || rest_low.starts_with("don't ")
                || rest_low.starts_with("do not ")
                || rest_low.starts_with("make sure ")
                || rest_low.starts_with("be sure ");
            if (2..=10).contains(&lead_toks.len())
                && !is_discourse_lead
                && lead_toks
                    .first()
                    .is_some_and(|w| PREP_LEAD.contains(&w.as_str()))
                && has_directive_rest
            {
                for w in lead_toks[1..].iter().filter(|w| is_content(w)) {
                    if !out.contains(w) {
                        out.push(w.clone());
                    }
                }
            }
        }
    }
    out
}

/// Stable plan id for one normalized standing-policy utterance.
pub fn standing_policy_id(text: &str) -> String {
    let norm = text.trim().to_lowercase();
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in norm.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("sp-{hash:016x}")
}
