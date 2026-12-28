#[inline]
pub(super) fn in_closed_set_1(k: impl AsRef<str>) -> bool {
    const S: &[&str] = &[
        "a", "an", "he", "how", "i", "it", "she", "the", "they", "we", "what", "when", "where",
        "which", "who", "why", "you",
    ];
    S.binary_search(&k.as_ref()).is_ok()
}

#[inline]
pub(super) fn in_closed_set_2(k: impl AsRef<str>) -> bool {
    const S: &[&str] = &[
        "add", "ah", "alright", "awesome", "compose", "continue", "convert", "cool", "create",
        "describe", "draft", "edit", "explain", "fix", "format", "generate", "give", "great",
        "hello", "hey", "hi", "list", "make", "nice", "no", "nope", "oh", "ok", "okay", "outline",
        "please", "provide", "remove", "rewrite", "show", "sure", "well", "wow", "write", "yeah",
        "yep", "yes", "yum",
    ];
    const L: &[&str] = &["interesting", "summarize", "translate"];
    S.binary_search(&k.as_ref()).is_ok() || L.binary_search(&k.as_ref()).is_ok()
}

#[inline]
pub(super) fn has_closed_phrase_1(s: &str) -> bool {
    const S: &[&str] = &[
        "did i", "did you", "did we", "was i", "were we", "told you", "earlier", "when did",
        "who did", "how many", "what did",
    ];
    const L: &[&str] = &[
        "have i ever",
        "have i told",
        "have i mentioned",
        "i mentioned",
        "remind me",
        "previously",
        "last time",
        "where did",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_phrase_2(s: &str) -> bool {
    const S: &[&str] = &["when did", "how many", "how much", "after ", "updated"];
    const L: &[&str] = &[
        "before i ",
        "before we ",
        "before the ",
        "recently changed",
        "now instead",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_phrase_3(s: &str) -> bool {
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
        "keep that information",
        "keep this information",
        "i'll keep that",
        "will keep that",
        "i understand your ",
        "i understand you ",
        "i understand the ",
    ];
    L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_phrase_4(s: &str) -> bool {
    const S: &[&str] = &[
        "suggest", "tips", "advice", "can you", "help me", "tell me", "thanks", "thx", "got it",
        "i agree", "i'm glad", "i mean ",
    ];
    const L: &[&str] = &[
        "recommend",
        "looking for ",
        "gift ideas",
        "could you",
        "thank you",
        "next question:",
        "sounds good",
        "that's a good",
        "that's a great",
        "okay, i'm going",
        "ok, i'm going",
        "let's see",
        "i never realized",
        "i had no idea",
        "i didn't know",
        "i didn't realize",
        "i am glad",
        "glad to hear",
        "good to know",
        "great to know",
        "puts my mind at ease",
        "give these a try",
        "give this a try",
        "give it a try",
        "give them a try",
        "i'll check out",
        "i'll have to ",
        "can't wait to try",
        "incorporating these ",
        "i'll look into",
        "i will check out",
        "that makes sense",
        "i see what you mean",
        "you're right",
        "that's helpful",
        "very helpful",
        "so helpful",
        "try next time",
        "you mentioned",
        "i'll try ",
        "i'll definitely ",
        "i'll do that",
        "i'll start ",
        "going to check out",
        "i'm excited to try",
        "i'm definitely going to",
        "these are all great",
        "sound amazing",
        "sounds amazing",
        "i provided it",
        "there is no error",
        "did not generate",
        "i will tell the ",
        "i want to send you",
        "i am going to ask you",
        "if i ask you",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_phrase_5(s: &str) -> bool {
    const S: &[&str] = &["as an ai", "```"];
    const L: &[&str] = &[
        " here is ",
        " here are ",
        " here's a ",
        " here's an ",
        " here's the ",
        "glad i could help",
        "glad i could chat",
        "happy to help",
        "pleased to help",
        "here to provide helpful insights",
        "don't hesitate",
        "feel free to reach out",
        "found the information useful",
        "found that useful",
        "found this useful",
        "yes, that's right",
        "yes, it's ",
        "certainly, i completely understand",
        "there's been a misunderstanding",
        "just a language model",
        "best of luck",
        "i hope you enjoy",
        "i hope these tips",
        "enjoy your visit",
        "enjoy your stay",
        "i apologize for",
        "please provide me",
        "please send me",
        "please go ahead",
        "natural conclusion",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_phrase_6(s: &str) -> bool {
    const S: &[&str] = &["say hi"];
    const L: &[&str] = &[
        "just wanted to say hi",
        "wanted to say hi",
        "say hello",
        "how're ya",
        "how are you",
        "how are ya",
        "talk to you soon",
        "catch up soon",
        "you're welcome",
        "no problem",
        "hope you enjoy",
        "let me know how it turns out",
        "good to hear from you",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_phrase_7(s: &str) -> bool {
    const S: &[&str] = &[
        "i love ", "i enjoy ", "i'm keen", "my dream", "my goal", "i'd love", "i avoid ",
    ];
    const L: &[&str] = &[
        "i'm a fan",
        "i am a fan",
        "i prefer ",
        "i'm allergic",
        "i always ",
        "i usually ",
        "we always ",
        "my favorite",
        "i want to ",
        "i hope to ",
        "i've always",
        "i've never",
        "i'm trying ",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_phrase_8(s: &str) -> bool {
    const S: &[&str] = &[
        "did i", "did you", "did we", "was i", "were we", "told you", "earlier", "when did",
        "who did", "how many", "what did",
    ];
    const L: &[&str] = &[
        "have i ever",
        "have i told",
        "have i mentioned",
        "i mentioned",
        "remind me",
        "previously",
        "last time",
        "where did",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_phrase_9(s: &str) -> bool {
    const L: &[&str] = &[
        "top priority",
        "number one",
        "#1 priority",
        "emphasized that",
        "most important",
        "biggest takeaway",
        "key takeaway",
        "main concern",
        "the main thing",
        "address this",
        "wasn't my style",
        "didn't enjoy",
    ];
    L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_closed_phrase_10(s: &str) -> bool {
    const S: &[&str] = &[
        "prefer", "usually", "always", "never", "avoid", "without", "hard to", "struggle",
        "worried", "learned", "focus on", "not work", "cannot", "can't", "nervous", "stressed",
        "as a ",
    ];
    const L: &[&str] = &[
        "struggling",
        "takes a hit",
        "top priority",
        "won't work",
        "will not work",
        "don't have",
        "didn't enjoy",
        "wasn't my style",
        "challenging to",
        "making a real effort",
        "need to get better",
        "determined to",
        "really want to",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_advice_mood_cue(s: &str) -> bool {
    const S: &[&str] = &[
        "suggest", "advice", "tips", "should i", "can i ", "can you ", "could i ", "is it ok",
        "worth ", "how do i", "help me ", "want to ", "plan my ", "for my ", "with my ",
    ];
    const L: &[&str] = &[
        "recommend",
        "suggestion",
        "should we",
        "could you ",
        "do you think",
        "do you have any",
        "are there any",
        "is there any",
        "is it safe",
        "is this safe",
        "is it necessary",
        "is it okay",
        "is it good",
        "wondering if",
        "what's the best",
        "what\u{2019}s the best",
        "what is the best",
        "what's a good",
        "what is a good",
        "what should ",
        "what approach",
        "what options",
        "what roles ",
        "what preparations",
        "best way to ",
        "good option",
        "good for ",
        "suited for",
        "pros and cons",
        "how can i",
        "how should i",
        "how long can",
        "how about ",
        "any good ",
        "any ideas",
        "any suggestions",
        "any special",
        "anything i need",
        "anything i should",
        "keep in mind",
        "be aware of",
        "special considerations",
        "would like to",
        "like to know",
        "like to learn",
        "like to understand",
        "planning a ",
        "organize my ",
        "schedule my ",
        "structure my ",
        "thinking of ",
        "thinking about ",
        "considering ",
        "looking to ",
        "looking into ",
        "starting a ",
        "prepare for ",
        "preparing for ",
        "dealing with ",
        "handling ",
        "given my ",
        "tend to be",
        "tends to be",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
pub(super) fn has_anaphoric_validation_cue(s: &str) -> bool {
    const L: &[&str] = &[
        "that's a ",
        "that\u{2019}s a ",
        "that is a ",
        "that's an ",
        "that\u{2019}s an ",
        "that is an ",
        "that's very ",
        "that\u{2019}s very ",
        "that's such a",
        "that\u{2019}s such a",
        "that's really ",
        "that\u{2019}s really ",
        "that sounds ",
        "that does sound",
        "that makes sense",
        "that makes perfect sense",
        "that preference",
        "it's great that",
        "it\u{2019}s great that",
        "it's understandable",
        "it\u{2019}s understandable",
        "it sounds like",
        "note added",
        "thank you for sharing",
        "thanks for sharing",
        "i've flagged this",
        "i\u{2019}ve flagged this",
        "we will definitely avoid",
        "i'll make a note",
        "i\u{2019}ll make a note",
    ];
    L.iter().any(|p| s.contains(p))
}
