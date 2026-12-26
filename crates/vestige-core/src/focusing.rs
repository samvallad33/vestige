//! Deterministic Gendlin Focusing protocol, TAE facet crossing, Cornell untangling, and EXP 1-7 auditor.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[path = "focusing/clearing.rs"]
mod clearing;
#[path = "focusing/facets.rs"]
mod facets;
#[path = "focusing/process.rs"]
mod process;
pub use clearing::*;
pub use facets::*;
pub use process::*;

/// Current Gendlin Focusing protocol algorithm version recorded in inventory outputs.
pub const FOCUSING_PROTOCOL_VERSION: &str = "gendlin-focusing-v1";

/// Honest epistemic boundary attached to structural Focusing diagnostics.
pub const FOCUSING_CLAIM_BOUNDARY: &str = "Focusing inventories and EXP stage assessments classify recorded graph handles, labile anchors, conflict slots, and execution receipts deterministically. They identify unresolved blockages and ungrounded claims without embeddings, LLMs, or causal certainty claims.";

/// Rational diminishing-returns half-saturation constant for workspace burden scaling (`FP-61`).
/// At `B = 3_600` (e.g. 9 stopped items), `clear_space_ratio_bps = 5_000` (not saturated);
/// 3 stopped items (`B = 1_200`) retain `7_500` bps (`75%` clear space), and saturation
/// (`< 4_000` bps) occurs strictly when total pre-truncation burden `B > 5_400`.
pub const BURDEN_HALF_SATURATION: u64 = 3_600;
