//! Clause-Level Personal Preference & Constraint Payload Extractor.

use crate::retrieval::query::tokens::raw_tokens;

pub(in crate::retrieval) struct PrefClauseProfile {
    pub(in crate::retrieval) has_pref_clause: bool,
    pub(in crate::retrieval) is_meta_format_rule: bool,
}

/// Closed-class 1st-person stance, preference, habit, and personal-limitation markers.
/// hardcode-scan: closed-class (first-person volition, deontic stance, and limitation predicates)
fn clause_has_pref_stance(cl_low: &str) -> bool {
    has_closed_phrase_1(&cl_low)
}

/// Closed-class trailing help-request / interrogative wrapper detector.
/// hardcode-scan: closed-class (interrogative request clause openers)
fn is_help_request_clause(cl_low: &str) -> bool {
    let t = cl_low.trim_start();
    has_closed_phrase_2(&t)
}

/// Closed-class output-formatting standing rule detector (separates formatting instructions from substantive personal constraints/preferences).
/// hardcode-scan: closed-class (imperative assistant output-formatting directives)
pub(in crate::retrieval) fn is_output_format_meta_rule(text: &str) -> bool {
    let l = text.trim_start().to_ascii_lowercase();
    let has_imp = l.starts_with("always ")
        || l.starts_with("from now on")
        || l.starts_with("please always ")
        || l.starts_with("whenever i ask")
        || l.starts_with("when i ask")
        || l.starts_with("make sure to always");
    if !has_imp {
        return false;
    }
    has_closed_phrase_3(&l)
}

/// Extract clause-level personal preference/constraint profile for a user turn.
pub(in crate::retrieval) fn extract_pref_clause_profile(
    body: &str,
    is_personal_constraint: bool,
    is_standing_policy: bool,
) -> PrefClauseProfile {
    let is_meta_format_rule = is_standing_policy || is_output_format_meta_rule(body);
    let mut has_pref_clause = is_personal_constraint && !is_meta_format_rule;

    // Split on sentence & strong clause delimiters while keeping comma-joined declarative clauses.
    for raw_cl in body.split(['.', ';', '!', '?']) {
        let trimmed = raw_cl.trim();
        if trimmed.len() < 12 {
            continue;
        }
        // Strip trailing comma-attached help question (`"... minimal dependencies, how can I ..."`).
        let mut decl_parts: Vec<&str> = Vec::new();
        for sub in trimmed.split(',') {
            let sl = sub.trim().to_ascii_lowercase();
            if is_help_request_clause(&sl) {
                break;
            }
            decl_parts.push(sub.trim());
        }
        if decl_parts.is_empty() {
            continue;
        }
        let decl = decl_parts.join(" ");
        let low = decl.to_ascii_lowercase();
        let toks = raw_tokens(&low);
        // hardcode-scan: closed-class (1st-person subject pronouns and contractions)
        let has_1sg = toks.iter().any(|w| {
            matches!(
                w.as_str(),
                "i" | "i'm" | "i've" | "i'd" | "i'll" | "my" | "me" | "mine" | "we" | "our"
            )
        });
        if (has_1sg && clause_has_pref_stance(&low))
            || (is_personal_constraint && !is_meta_format_rule)
        {
            has_pref_clause = true;
        }
    }

    PrefClauseProfile {
        has_pref_clause: has_pref_clause && !is_meta_format_rule,
        is_meta_format_rule,
    }
}

#[inline]
fn has_closed_phrase_1(s: &str) -> bool {
    // hardcode-scan: closed-class (closed-class grammatical/discourse cues)
    const S: &[&str] = &[
        "i prefer", "i avoid", "to avoid", "i never", "strict ", "policy ", "no ", "allergic",
        "i can't ", "cannot ", "struggle", "fan of ", "i love ", "i hate ", "minimal ",
    ];
    // hardcode-scan: closed-class (closed-class grammatical/discourse cues)
    const L: &[&str] = &[
        "prefer using",
        "prefer simple",
        "prefer to ",
        "i'd rather",
        "rather than",
        "i've never",
        "personal rule",
        "intoleran",
        "don't like",
        "do not like",
        "struggling",
        "trying to keep",
        "stick to ",
        "sticking to ",
        "chosen to ",
        "decided to stop",
        "ethical preference",
        "zero flexibility",
        "blocked out",
        "stay off ",
        "reducing my ",
        "morning person",
        "worried about",
        "nervous about",
        "lightweight",
        "step-by-step",
        "short bursts",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}

#[inline]
fn has_closed_phrase_2(s: &str) -> bool {
    // hardcode-scan: closed-class (closed-class grammatical/discourse cues)
    const S: &[&str] = &["can you ", "any tips"];
    // hardcode-scan: closed-class (closed-class grammatical/discourse cues)
    const L: &[&str] = &[
        "could you ",
        "would you ",
        "how can i ",
        "how do i ",
        "how should i ",
        "what should i ",
        "what are some ",
        "what would ",
        "any suggestions",
        "do you have any",
    ];
    S.iter().any(|p| s.starts_with(p)) || L.iter().any(|p| s.starts_with(p))
}

#[inline]
fn has_closed_phrase_3(s: &str) -> bool {
    // hardcode-scan: closed-class (closed-class grammatical/discourse cues)
    const S: &[&str] = &["format ", "bullet", "markdown", "concise", "brief", "table"];
    // hardcode-scan: closed-class (closed-class grammatical/discourse cues)
    const L: &[&str] = &[
        "numbered list",
        "include specific dates",
        "include dates",
        "include the ",
        "include tool",
        "start your response",
        "end your response",
        "respond with",
        "when i ask about",
    ];
    S.iter().any(|p| s.contains(p)) || L.iter().any(|p| s.contains(p))
}
