//! Structured Architectural Decision-Why Schema and Counterfactual Guard.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Canonical section header embedded in Strata node content for Decision-Why records.
pub const DECISION_WHY_HEADER: &str = "[DECISION-WHY]";
/// Exact Strata tag attached to every record carrying a verified [`DecisionWhy`].
pub const HAS_DECISION_WHY_TAG: &str = "has:decision-why";
/// Exact Strata tag prefix indexing each explicit rejected code token on a decision.
pub const REJECTED_ALT_TAG_PREFIX: &str = "rejected-alt:";

/// One counterfactual option considered and rejected, paired with its concrete failure reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectedAlternative {
    pub alternative: String,
    pub why_rejected: String,
}

/// Complete causal rationale required for durable engineering decisions and patterns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionWhy {
    pub root_cause: String,
    pub invariant: String,
    pub rejected_alternatives: Vec<RejectedAlternative>,
    pub verification: String,
}

fn collapse_single_line(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn parse_rejected_entry_str(raw: &str) -> RejectedAlternative {
    let trimmed = raw
        .trim()
        .trim_start_matches('-')
        .trim_start_matches('*')
        .trim();
    for sep in ["=> REJECTED:", "=> rejected:", "-> REJECTED:", "=>", "->"] {
        if let Some((alt, why)) = trimmed.split_once(sep) {
            return RejectedAlternative {
                alternative: collapse_single_line(alt),
                why_rejected: collapse_single_line(why.trim_start_matches("REJECTED:").trim()),
            };
        }
    }
    for sep in [" because ", ": "] {
        if let Some((alt, why)) = trimmed.split_once(sep) {
            return RejectedAlternative {
                alternative: collapse_single_line(alt),
                why_rejected: collapse_single_line(why),
            };
        }
    }
    RejectedAlternative {
        alternative: collapse_single_line(trimmed),
        why_rejected: String::new(),
    }
}

fn parse_rejected_value(val: &Value) -> Vec<RejectedAlternative> {
    let Some(arr) = val.as_array() else {
        return val
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(Vec::new, |s| vec![parse_rejected_entry_str(s)]);
    };
    let mut out = Vec::new();
    for item in arr {
        if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
            out.push(parse_rejected_entry_str(s));
        } else if let Some(obj) = item.as_object() {
            let pick = |keys: &[&str]| -> String {
                keys.iter()
                    .find_map(|k| obj.get(*k))
                    .and_then(Value::as_str)
                    .map_or_default(collapse_single_line)
            };
            let alternative = pick(&["alternative", "option", "approach", "name"]);
            let why_rejected = pick(&[
                "why_rejected",
                "whyRejected",
                "reason",
                "failure_reason",
                "why",
            ]);
            if !alternative.is_empty() || !why_rejected.is_empty() {
                out.push(RejectedAlternative {
                    alternative,
                    why_rejected,
                });
            }
        }
    }
    out
}

fn is_invisible_or_bidi_format(c: char) -> bool {
    c == '\0'
        || matches!(
            u32::from(c),
            0x00AD
                | 0x061C
                | 0x180E
                | 0x200B..=0x200F
                | 0x202A..=0x202E
                | 0x2060..=0x206F
                | 0xFEFF
                | 0xFFF9..=0xFFFB
                | 0xE0000..=0xE007F
        )
}

fn strip_invisible_format_chars(s: &str) -> String {
    if !s.chars().any(is_invisible_or_bidi_format) {
        return s.to_string();
    }
    s.chars()
        .filter(|&c| !is_invisible_or_bidi_format(c))
        .collect()
}

fn is_ident_only(token: &str) -> bool {
    !token.is_empty()
        && token
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
}

fn contains_ident_bounded(haystack: &str, needle: &str) -> bool {
    let is_id = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '$';
    haystack.match_indices(needle).any(|(at, _)| {
        let before_ok = haystack
            .get(..at)
            .unwrap_or("")
            .chars()
            .next_back()
            .is_none_or(|c| !is_id(c));
        let after_ok = haystack
            .get(at + needle.len()..)
            .unwrap_or("")
            .chars()
            .next()
            .is_none_or(|c| !is_id(c));
        before_ok && after_ok
    })
}

fn extract_backticked_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some((_, after_open)) = rest.split_once('`') {
        let Some((inside, tail)) = after_open.split_once('`') else {
            break;
        };
        let stripped = strip_invisible_format_chars(inside.trim());
        let candidate = stripped.trim();
        if (3..=96).contains(&candidate.len())
            && !candidate.chars().any(char::is_control)
            && !out.iter().any(|existing| existing == candidate)
        {
            out.push(candidate.to_string());
        }
        rest = tail;
    }
    out
}

impl DecisionWhy {
    /// Parse a canonical `[DECISION-WHY]` block out of stored memory content.
    pub fn parse_from_content(content: &str) -> Option<Self> {
        let (_, block) = content.split_once(DECISION_WHY_HEADER)?;
        let mut root_cause = String::new();
        let mut invariant = String::new();
        let mut rejected_alternatives = Vec::new();
        let mut verification = String::new();
        let mut in_rejected = false;

        for raw_line in block.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line
                .strip_prefix("Root Cause:")
                .or_else(|| line.strip_prefix("Root cause:"))
            {
                in_rejected = false;
                root_cause = collapse_single_line(rest);
            } else if let Some(rest) = line
                .strip_prefix("Invariant:")
                .or_else(|| line.strip_prefix("invariant:"))
            {
                in_rejected = false;
                invariant = collapse_single_line(rest);
            } else if let Some(rest) = line
                .strip_prefix("Rejected Alternatives:")
                .or_else(|| line.strip_prefix("Rejected alternatives:"))
            {
                in_rejected = true;
                for part in rest
                    .trim()
                    .split(';')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    rejected_alternatives.push(parse_rejected_entry_str(part));
                }
            } else if let Some(rest) = line
                .strip_prefix("Verification:")
                .or_else(|| line.strip_prefix("verification:"))
            {
                in_rejected = false;
                verification = collapse_single_line(rest);
            } else if in_rejected && (line.starts_with('-') || line.starts_with('*')) {
                rejected_alternatives.push(parse_rejected_entry_str(line));
            }
        }

        if root_cause.is_empty()
            && invariant.is_empty()
            && rejected_alternatives.is_empty()
            && verification.is_empty()
        {
            return None;
        }
        Some(Self {
            root_cause,
            invariant,
            rejected_alternatives,
            verification,
        })
    }

    /// Extract optional Decision-Why fields from JSON arguments merged with inline content.
    pub fn from_args_or_content(raw: &Value, content: &str) -> Option<Self> {
        let sub = raw
            .get("decision_why")
            .or_else(|| raw.get("decisionWhy"))
            .filter(|v| v.is_object());
        let from_content = Self::parse_from_content(content);

        let get_field = |snake: &str, camel: &str, fallback: Option<&String>| -> String {
            sub.and_then(|s| s.get(snake).or_else(|| s.get(camel)))
                .or_else(|| raw.get(snake).or_else(|| raw.get(camel)))
                .and_then(Value::as_str)
                .map(collapse_single_line)
                .filter(|s| !s.is_empty())
                .or_else(|| fallback.filter(|s| !s.is_empty()).cloned())
                .unwrap_or_default()
        };

        let root_cause = get_field(
            "root_cause",
            "rootCause",
            from_content.as_ref().map(|c| &c.root_cause),
        );
        let invariant = get_field(
            "invariant",
            "invariant",
            from_content.as_ref().map(|c| &c.invariant),
        );
        let verification = get_field(
            "verification",
            "verification",
            from_content.as_ref().map(|c| &c.verification),
        );

        let mut rejected_alternatives = sub
            .and_then(|s| {
                s.get("rejected_alternatives")
                    .or_else(|| s.get("rejectedAlternatives"))
            })
            .or_else(|| {
                raw.get("rejected_alternatives")
                    .or_else(|| raw.get("rejectedAlternatives"))
            })
            .map_or_default(parse_rejected_value);
        if rejected_alternatives.is_empty()
            && let Some(ref parsed) = from_content
        {
            rejected_alternatives.clone_from(&parsed.rejected_alternatives);
        }

        if root_cause.is_empty()
            && invariant.is_empty()
            && rejected_alternatives.is_empty()
            && verification.is_empty()
        {
            return None;
        }
        Some(Self {
            root_cause,
            invariant,
            rejected_alternatives,
            verification,
        })
    }

    fn is_substantive_clause(s: &str, min_alnum_chars: usize, min_alnum_words: usize) -> bool {
        let trimmed = s.trim();
        trimmed.chars().filter(|c| c.is_alphanumeric()).count() >= min_alnum_chars
            && trimmed
                .split_whitespace()
                .filter(|w| w.chars().any(char::is_alphanumeric))
                .count()
                >= min_alnum_words
    }

    fn is_substantive_verification(s: &str) -> bool {
        let trimmed = s.trim();
        let alnum_chars = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
        if alnum_chars < 6 {
            return false;
        }
        let alnum_words = trimmed
            .split_whitespace()
            .filter(|w| w.chars().any(char::is_alphanumeric))
            .count();
        let has_punct = trimmed
            .chars()
            .any(|c| matches!(c, ':' | '/' | '_' | '-' | '.' | '`'));
        alnum_words >= 2 || (alnum_chars >= 8 && has_punct)
    }

    pub fn validate_required(raw: &Value, content: &str) -> Result<Self, Vec<&'static str>> {
        Self::validate_required_ext(raw, content, false)
    }

    pub fn validate_required_ext(
        raw: &Value,
        content: &str,
        require_code_alt: bool,
    ) -> Result<Self, Vec<&'static str>> {
        let candidate = Self::from_args_or_content(raw, content).unwrap_or(Self {
            root_cause: String::new(),
            invariant: String::new(),
            rejected_alternatives: Vec::new(),
            verification: String::new(),
        });
        let mut errors = Vec::new();
        if !Self::is_substantive_clause(&candidate.root_cause, 8, 2) {
            errors.push("MISSING_DECISION_WHY_ROOT_CAUSE");
        }
        if !Self::is_substantive_clause(&candidate.invariant, 8, 2) {
            errors.push("MISSING_DECISION_WHY_INVARIANT");
        }
        let has_code_identifier = |alt: &str| -> bool {
            !extract_backticked_tokens(alt).is_empty()
                || alt
                    .chars()
                    .any(|c| matches!(c, '`' | '_' | ':' | '/' | '.' | '(' | ')'))
                || alt.split_whitespace().count() >= 2
        };
        let valid_rejected = !candidate.rejected_alternatives.is_empty()
            && candidate.rejected_alternatives.iter().all(|r| {
                r.alternative
                    .trim()
                    .chars()
                    .filter(|c| c.is_alphanumeric())
                    .count()
                    >= 2
                    && Self::is_substantive_clause(&r.why_rejected, 8, 2)
                    && !r
                        .alternative
                        .trim()
                        .eq_ignore_ascii_case(r.why_rejected.trim())
            })
            && (!require_code_alt
                || candidate
                    .rejected_alternatives
                    .iter()
                    .any(|r| has_code_identifier(&r.alternative)));
        if !valid_rejected {
            errors.push("MISSING_DECISION_WHY_REJECTED_ALTERNATIVES");
        }
        if !Self::is_substantive_verification(&candidate.verification) {
            errors.push("MISSING_DECISION_WHY_VERIFICATION");
        }
        if errors.is_empty() {
            Ok(candidate)
        } else {
            Err(errors)
        }
    }

    pub fn render_canonical_block(&self) -> String {
        let mut lines = Vec::with_capacity(5 + self.rejected_alternatives.len());
        lines.push(DECISION_WHY_HEADER.to_string());
        lines.push(format!(
            "Root Cause: {}",
            collapse_single_line(&self.root_cause)
        ));
        lines.push(format!(
            "Invariant: {}",
            collapse_single_line(&self.invariant)
        ));
        lines.push("Rejected Alternatives:".to_string());
        for item in &self.rejected_alternatives {
            lines.push(format!(
                "- {} => REJECTED: {}",
                collapse_single_line(&item.alternative),
                collapse_single_line(&item.why_rejected)
            ));
        }
        lines.push(format!(
            "Verification: {}",
            collapse_single_line(&self.verification)
        ));
        lines.join("\n")
    }

    pub fn embed_into_content(&self, base_content: &str) -> String {
        let prefix = base_content
            .split_once(DECISION_WHY_HEADER)
            .map_or(base_content, |(before, _)| before)
            .trim_end();
        let block = self.render_canonical_block();
        if prefix.is_empty() {
            block
        } else {
            format!("{prefix}\n\n{block}")
        }
    }

    pub fn rejected_tokens(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for item in &self.rejected_alternatives {
            for tok in extract_backticked_tokens(&item.alternative) {
                if !out.iter().any(|(existing, _)| existing == &tok) {
                    out.push((tok, item.why_rejected.clone()));
                }
            }
        }
        out
    }

    pub fn index_tags(&self) -> Vec<String> {
        let mut tags = vec![HAS_DECISION_WHY_TAG.to_string()];
        for (tok, _) in self.rejected_tokens() {
            let tag = format!("{REJECTED_ALT_TAG_PREFIX}{tok}");
            if !tags.contains(&tag) && tags.len() < 16 {
                tags.push(tag);
            }
        }
        tags
    }

    pub fn compact_guard_summary(&self) -> String {
        let rejected_str = self
            .rejected_alternatives
            .iter()
            .take(3)
            .map(|r| format!("{} (rejected: {})", r.alternative, r.why_rejected))
            .collect::<Vec<_>>()
            .join("; ");
        format!("Invariant: {} | Rejected: {rejected_str}", self.invariant)
    }

    pub fn check_counterfactual_violation(
        &self,
        old_text: Option<&str>,
        new_text: &str,
    ) -> Option<(String, String)> {
        let clean_new = strip_invisible_format_chars(new_text);
        if clean_new.trim().is_empty() {
            return None;
        }
        let clean_old = old_text.map(strip_invisible_format_chars);
        let matches_token = |text: &str, tok: &str| {
            if is_ident_only(tok) {
                contains_ident_bounded(text, tok)
            } else {
                text.contains(tok)
            }
        };
        for (tok, why) in self.rejected_tokens() {
            if matches_token(&clean_new, &tok)
                && !clean_old
                    .as_deref()
                    .is_some_and(|old| matches_token(old, &tok))
            {
                return Some((tok, why));
            }
        }
        None
    }
}
