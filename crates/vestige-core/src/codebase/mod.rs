//! Codebase Anchor & Staleness Module
//!
//! Pure, deterministic file-span anchoring (`path#symbol` or `path#Lstart-Lend`)
//! and hash-based staleness verification for Strata code memories.

pub mod anchor;
pub mod decision_why;
pub mod staleness;

pub use anchor::{
    AnchorDraft, AnchorStatus, AnchorVerification, CodeAnchor, ExtractedSymbol,
    MAX_ANCHORED_FILE_BYTES, MAX_SPAN_LINES, capture_anchor, extract_symbols_from_source,
    find_symbol_definition, hash_span, symbol_handle, symbols_overlapping_lines, verify_anchor,
};
pub use decision_why::{
    DECISION_WHY_HEADER, DecisionWhy, HAS_DECISION_WHY_TAG, REJECTED_ALT_TAG_PREFIX,
    RejectedAlternative,
};
