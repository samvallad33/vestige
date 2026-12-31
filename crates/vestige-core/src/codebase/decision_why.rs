//! Structured Architectural Decision-Why Schema and Counterfactual Guard.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[path = "decision_why/canon.rs"]
mod canon;
#[path = "decision_why/parse.rs"]
mod parse;
#[path = "decision_why/record.rs"]
mod record;
#[path = "decision_why/strip.rs"]
mod strip;
use canon::{
    canonicalize_code_spacing, canonicalize_code_untyped, contains_ident_bounded,
    contains_token_bounded, extract_backticked_tokens, is_ident_only,
};
use parse::{
    collapse_single_line, is_ascii_ident_byte, parse_rejected_entry_str, parse_rejected_value,
    split_all_outside_backticks, strip_invisible_format_chars,
};
pub use strip::*;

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
