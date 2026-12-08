//! Structured Architectural Decision-Why Schema & Counterfactual Guard (Issue #874).
//!
//! Ensures engineering decisions and patterns stored in Strata always preserve
//! the full causal rationale (`root_cause`, `invariant`, `rejected_alternatives`
//! paired with each option's concrete failure reason, and `verification` proof),
//! round-trip losslessly from stored node text, and enable deterministic pre-edit
//! counterfactual checks (`OP-REJECTED-ALT`) when an edit re-introduces an
//! explicitly rejected mechanism without superseding the governing decision.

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
    /// Rejected mechanism, API, or design approach. Wrap specific banned identifiers
    /// or calls in backticks (for example `` `RwLock::try_write` ``) to arm `OP-REJECTED-ALT`.
    pub alternative: String,
    /// Concrete failure mode, invariant violation, or benchmark regression that disqualified it.
    pub why_rejected: String,
}

/// Complete causal rationale required for durable engineering decisions and patterns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionWhy {
    /// Concrete failure, bottleneck, or protocol constraint that forced this decision.
    pub root_cause: String,
    /// Non-negotiable condition that future edits to anchored files/symbols must preserve.
    pub invariant: String,
    /// Counterfactual approaches considered and why each failed.
    pub rejected_alternatives: Vec<RejectedAlternative>,
    /// Exact test, command, or Strata receipt proving the invariant holds.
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
    if let Some((alt, why)) = trimmed.split_once(" because ") {
        return RejectedAlternative {
            alternative: collapse_single_line(alt),
            why_rejected: collapse_single_line(why),
        };
    }
    if let Some((alt, why)) = trimmed.split_once(": ") {
        return RejectedAlternative {
            alternative: collapse_single_line(alt),
            why_rejected: collapse_single_line(why),
        };
    }
    RejectedAlternative {
        alternative: collapse_single_line(trimmed),
        why_rejected: String::new(),
    }
}

fn parse_rejected_value(val: &Value) -> Vec<RejectedAlternative> {
    let Some(arr) = val.as_array() else {
        if let Some(single) = val.as_str().map(str::trim).filter(|s| !s.is_empty()) {
            return vec![parse_rejected_entry_str(single)];
        }
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in arr {
        if let Some(s) = item.as_str() {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                out.push(parse_rejected_entry_str(trimmed));
            }
        } else if let Some(obj) = item.as_object() {
            let alt = obj
                .get("alternative")
                .or_else(|| obj.get("option"))
                .or_else(|| obj.get("approach"))
                .or_else(|| obj.get("name"))
                .and_then(Value::as_str)
                .map_or_default(collapse_single_line);
            let why = obj
                .get("why_rejected")
                .or_else(|| obj.get("whyRejected"))
                .or_else(|| obj.get("reason"))
                .or_else(|| obj.get("failure_reason"))
                .or_else(|| obj.get("why"))
                .and_then(Value::as_str)
                .map_or_default(collapse_single_line);
            if !alt.is_empty() || !why.is_empty() {
                out.push(RejectedAlternative {
                    alternative: alt,
                    why_rejected: why,
                });
            }
        }
    }
    out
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
        let before_ok = haystack[..at].chars().next_back().is_none_or(|c| !is_id(c));
        let after_ok = haystack[at + needle.len()..]
            .chars()
            .next()
            .is_none_or(|c| !is_id(c));
        before_ok && after_ok
    })
}

fn extract_backticked_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('`') {
        let after_open = &rest[open + 1..];
        let Some(close) = after_open.find('`') else {
            break;
        };
        let candidate = after_open[..close].trim();
        if candidate.len() >= 3
            && candidate.len() <= 96
            && !candidate.chars().any(char::is_control)
            && !out.iter().any(|existing| existing == candidate)
        {
            out.push(candidate.to_string());
        }
        rest = &after_open[close + 1..];
    }
    out
}

impl DecisionWhy {
    /// Parse a canonical `[DECISION-WHY]` block out of stored memory content.
    pub fn parse_from_content(content: &str) -> Option<Self> {
        let idx = content.find(DECISION_WHY_HEADER)?;
        let block = &content[idx + DECISION_WHY_HEADER.len()..];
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
                continue;
            }
            if let Some(rest) = line.strip_prefix("Invariant:") {
                in_rejected = false;
                invariant = collapse_single_line(rest);
                continue;
            }
            if let Some(rest) = line
                .strip_prefix("Rejected Alternatives:")
                .or_else(|| line.strip_prefix("Rejected alternatives:"))
            {
                in_rejected = true;
                let inline = rest.trim();
                if !inline.is_empty() {
                    for part in inline.split(';').map(str::trim).filter(|s| !s.is_empty()) {
                        rejected_alternatives.push(parse_rejected_entry_str(part));
                    }
                }
                continue;
            }
            if let Some(rest) = line.strip_prefix("Verification:") {
                in_rejected = false;
                verification = collapse_single_line(rest);
                continue;
            }
            if in_rejected && (line.starts_with('-') || line.starts_with('*')) {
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

    /// Extract optional Decision-Why fields from JSON arguments (`decision_why` object or
    /// top-level convenience fields) merged with any inline `[DECISION-WHY]` block in `content`.
    pub fn from_args_or_content(raw: &Value, content: &str) -> Option<Self> {
        let sub = raw
            .get("decision_why")
            .or_else(|| raw.get("decisionWhy"))
            .filter(|v| v.is_object());
        let from_content = Self::parse_from_content(content);

        let get_str = |snake: &str, camel: &str| -> Option<String> {
            sub.and_then(|s| s.get(snake).or_else(|| s.get(camel)))
                .or_else(|| raw.get(snake).or_else(|| raw.get(camel)))
                .and_then(Value::as_str)
                .map(collapse_single_line)
                .filter(|s| !s.is_empty())
        };

        let root_cause = get_str("root_cause", "rootCause")
            .or_else(|| {
                from_content
                    .as_ref()
                    .map(|c| c.root_cause.clone())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_default();
        let invariant = get_str("invariant", "invariant")
            .or_else(|| {
                from_content
                    .as_ref()
                    .map(|c| c.invariant.clone())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_default();
        let verification = get_str("verification", "verification")
            .or_else(|| {
                from_content
                    .as_ref()
                    .map(|c| c.verification.clone())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_default();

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

    /// Enforce mandatory Decision-Why completeness for engineering `decision` and `pattern` writes.
    /// Returns exact machine-checkable missing field codes on failure.
    pub fn validate_required(raw: &Value, content: &str) -> Result<Self, Vec<&'static str>> {
        let candidate = Self::from_args_or_content(raw, content).unwrap_or(Self {
            root_cause: String::new(),
            invariant: String::new(),
            rejected_alternatives: Vec::new(),
            verification: String::new(),
        });
        let mut errors = Vec::new();
        if candidate.root_cause.trim().len() < 4 {
            errors.push("MISSING_DECISION_WHY_ROOT_CAUSE");
        }
        if candidate.invariant.trim().len() < 4 {
            errors.push("MISSING_DECISION_WHY_INVARIANT");
        }
        let valid_rejected = !candidate.rejected_alternatives.is_empty()
            && candidate
                .rejected_alternatives
                .iter()
                .all(|r| r.alternative.trim().len() >= 2 && r.why_rejected.trim().len() >= 4);
        if !valid_rejected {
            errors.push("MISSING_DECISION_WHY_REJECTED_ALTERNATIVES");
        }
        if candidate.verification.trim().len() < 3 {
            errors.push("MISSING_DECISION_WHY_VERIFICATION");
        }
        if errors.is_empty() {
            Ok(candidate)
        } else {
            Err(errors)
        }
    }

    /// Render the canonical multi-line `[DECISION-WHY]` rationale block.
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

    /// Embed the canonical `[DECISION-WHY]` block into `base_content` without duplicating an existing block.
    pub fn embed_into_content(&self, base_content: &str) -> String {
        let prefix = match base_content.find(DECISION_WHY_HEADER) {
            Some(idx) => base_content[..idx].trim_end(),
            None => base_content.trim_end(),
        };
        let block = self.render_canonical_block();
        if prefix.is_empty() {
            block
        } else {
            format!("{prefix}\n\n{block}")
        }
    }

    /// Extract explicit `(rejected_code_token, why_rejected)` pairs from backticked code spans
    /// inside `rejected_alternatives` so counterfactual edits can be caught deterministically.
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

    /// Exact Strata tags (`has:decision-why` + `rejected-alt:<token>`) to index on the saved node.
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

    /// Compact single-line summary preserving Invariant and Rejected Alternatives for pre-edit gates.
    pub fn compact_guard_summary(&self) -> String {
        let rejected_str = self
            .rejected_alternatives
            .iter()
            .take(3)
            .map(|r| format!("{} (rejected: {})", r.alternative, r.why_rejected))
            .collect::<Vec<_>>()
            .join("; ");
        format!("Invariant: {} | Rejected: {}", self.invariant, rejected_str)
    }

    /// Check whether newly added code in `new_text` (not already present in `old_text`)
    /// re-introduces a backticked rejected mechanism from `rejected_alternatives`.
    pub fn check_counterfactual_violation(
        &self,
        old_text: Option<&str>,
        new_text: &str,
    ) -> Option<(String, String)> {
        if new_text.trim().is_empty() {
            return None;
        }
        for (tok, why) in self.rejected_tokens() {
            let present_in_new = if is_ident_only(&tok) {
                contains_ident_bounded(new_text, &tok)
            } else {
                new_text.contains(&tok)
            };
            if !present_in_new {
                continue;
            }
            let already_in_old = old_text.is_some_and(|old| {
                if is_ident_only(&tok) {
                    contains_ident_bounded(old, &tok)
                } else {
                    old.contains(&tok)
                }
            });
            if !already_in_old {
                return Some((tok, why));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn validate_required_rejects_summary_only_and_reasonless_alternatives() {
        let err = DecisionWhy::validate_required(&json!({}), "Refactored lock acquisition")
            .expect_err("summary-only must fail");
        assert_eq!(
            err,
            vec![
                "MISSING_DECISION_WHY_ROOT_CAUSE",
                "MISSING_DECISION_WHY_INVARIANT",
                "MISSING_DECISION_WHY_REJECTED_ALTERNATIVES",
                "MISSING_DECISION_WHY_VERIFICATION",
            ]
        );

        let bare_alt_err = DecisionWhy::validate_required(
            &json!({
                "decision_why": {
                    "root_cause": "Concurrent retry workers deadlocked when lock order inverted.",
                    "invariant": "Always acquire account_lock before ledger_lock.",
                    "rejected_alternatives": [{ "alternative": "`RwLock::try_write`", "why_rejected": "" }],
                    "verification": "cargo test settlement_deadlock"
                }
            }),
            "Fixed lock order",
        )
        .expect_err("rejected alternative without failure reason must fail");
        assert_eq!(
            bare_alt_err,
            vec!["MISSING_DECISION_WHY_REJECTED_ALTERNATIVES"]
        );
    }

    #[test]
    fn canonical_block_round_trips_and_catches_counterfactual_reintroduction() {
        let dw = DecisionWhy::validate_required(
            &json!({
                "decision_why": {
                    "root_cause": "180-char sanitize cap dropped rejected_alternatives before PreToolUse.",
                    "invariant": "Hydrate full Decision-Why rationale while neutralizing StruQ brackets.",
                    "rejected_alternatives": [
                        {
                            "alternative": "Use `detail_level: \"summary\"` or `try_spin_lock` fallback",
                            "why_rejected": "Summary chops rationale at 240 chars and spin lock starves writer threads."
                        }
                    ],
                    "verification": "cargo test -p vestige-core decision_why"
                }
            }),
            "Eliminated rationale truncation in `crates/vestige-mcp/src/seed_provider.rs:854`.",
        )
        .expect("valid DecisionWhy");

        let embedded =
            dw.embed_into_content("Eliminated rationale truncation in `seed_provider.rs:854`.");
        let parsed = DecisionWhy::parse_from_content(&embedded).expect("round-trip parse");
        assert_eq!(parsed, dw);
        assert!(dw.index_tags().contains(&"has:decision-why".to_string()));
        assert!(
            dw.index_tags()
                .contains(&"rejected-alt:try_spin_lock".to_string())
        );

        // Counterfactual reintroduction of `try_spin_lock` is caught; unrelated identifier is allowed.
        let hit = parsed.check_counterfactual_violation(
            Some("let guard = mutex.lock();"),
            "let guard = try_spin_lock(&mutex);",
        );
        assert!(hit.is_some());
        assert_eq!(hit.unwrap().0, "try_spin_lock");

        assert!(
            parsed
                .check_counterfactual_violation(
                    Some("let guard = try_spin_lock(&mutex);"),
                    "let guard = try_spin_lock(&mutex);\n// comment",
                )
                .is_none(),
            "existing code already containing token must not false-positive"
        );
        assert!(
            parsed
                .check_counterfactual_violation(None, "let guard = my_try_spin_lock_metrics();",)
                .is_none(),
            "identifier boundary must prevent substring false positives"
        );
    }
}
