//! Maximum Token-Compression Wire Stack (Phase P4 — Modules 1, 2A, 3B, 3C, 4B, 5).
//!
//! Provides exact BPE token budgeting (`bpe-openai` `o200k_base`), TOON v4.4 tabular
//! serialization (`toon-format`), Evidence Aliases, BLAKE3 Merkle `etag` / `known_handles`
//! delta skipping, fail-closed `ScopePredicate`, keyed-BLAKE3 `CursorV2`, Q16.16 Corpus
//! Shannon Information Content (`IC`), budgeted `VisibilityGate` (<=25% bridges),
//! `enforce_slot0_lock`, dual-channel `VWC-1` causal chains, 24-34 tok `vestige:proof:v1`
//! digests, 12-22 tok `fossilize` acks, telegraphic CAS `AGENTS.md` fences, Hashline AST
//! anchors (`src/auth.rs#verify_jwt:L42@a3f`), and 3-tier `V5:DENY` hook coaching.

use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "exact-bpe")]
use std::sync::OnceLock;

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vestige_core::KnowledgeNode;
use vestige_core::retrieval::materialized_view::log2_q16;

#[path = "wire_codec/packet.rs"]
mod packet;
pub use packet::*;

/// Default maximum tokens for L0 `index` memory skeletons (`<= 48` BPE tokens).
pub const SKELETON_MAX_TOKENS: usize = 48;

/// Maximum bridge fraction in `VisibilityGate` (25% = 1/4 of returned slots).
pub const MAX_BRIDGE_RATIO_DENOM: usize = 4;

// ============================================================================
// 1. BPE TOKEN COUNTER & `<= 48-TOK` SKELETONS (`o200k_base`)
// ============================================================================

#[cfg(feature = "exact-bpe")]
fn o200k_tokenizer() -> &'static bpe_openai::Tokenizer {
    static TOK: OnceLock<&'static bpe_openai::Tokenizer> = OnceLock::new();
    TOK.get_or_init(bpe_openai::o200k_base)
}

#[cfg(not(feature = "exact-bpe"))]
fn count_tokens_o200k_slim(text: &str) -> usize {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut tokens = 0usize;
    while i < len {
        let mut b = bytes.get(i).copied().unwrap_or(0);
        // Optional single leading space attaches to the next word/digit/punct piece in o200k_base.
        if b == b' '
            && let Some(&next) = bytes.get(i + 1)
            && !next.is_ascii_whitespace()
        {
            i += 1;
            b = next;
        }
        if b.is_ascii_whitespace() {
            while i < len && bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
                i += 1;
            }
            tokens += 1;
        } else if b.is_ascii_digit() {
            let start = i;
            while i < len && bytes.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
            tokens += (i - start).div_ceil(3);
        } else if b.is_ascii_alphabetic() {
            let start = i;
            let first_upper = b.is_ascii_uppercase();
            i += 1;
            if first_upper && bytes.get(i).is_some_and(u8::is_ascii_uppercase) {
                while i < len && bytes.get(i).is_some_and(u8::is_ascii_uppercase) {
                    i += 1;
                }
            } else {
                while i < len && bytes.get(i).is_some_and(u8::is_ascii_lowercase) {
                    i += 1;
                }
            }
            if bytes.get(i) == Some(&b'\'')
                && bytes
                    .get(i + 1)
                    .is_some_and(|c| matches!(c.to_ascii_lowercase(), b's' | b't' | b'm' | b'd'))
            {
                i += 2;
            }
            tokens += (i - start).div_ceil(7);
        } else if b < 0x80 {
            let start = i;
            i += 1;
            while i < len
                && bytes
                    .get(i)
                    .is_some_and(|&c| c == b && (c == b'-' || c == b'=' || c == b'_' || c == b'/'))
            {
                i += 1;
            }
            tokens += (i - start).div_ceil(4);
        } else {
            let ch_len = text
                .get(i..)
                .and_then(|s| s.chars().next())
                .map_or(1, char::len_utf8);
            i += ch_len;
            tokens += 1;
        }
    }
    tokens
}

/// `o200k_base` BPE token count for `text` (uses `bpe-openai` when `exact-bpe` is enabled,
/// or the zero-table `o200k_base` pretokenizer counter in slim default release binaries).
#[must_use]
pub fn count_tokens_o200k(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    #[cfg(feature = "exact-bpe")]
    {
        o200k_tokenizer().count(text)
    }
    #[cfg(not(feature = "exact-bpe"))]
    {
        count_tokens_o200k_slim(text)
    }
}

/// Deterministically truncate `text` to at most `max_tokens` `o200k_base` BPE tokens
/// (collapsing redundant whitespace first), guaranteeing `count_tokens_o200k(&out) <= max_tokens`.
#[must_use]
pub fn truncate_to_token_budget(text: &str, max_tokens: usize) -> String {
    let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if max_tokens == 0 || collapsed.is_empty() {
        return String::new();
    }
    if count_tokens_o200k(&collapsed) <= max_tokens {
        return collapsed;
    }
    let words: Vec<&str> = collapsed.split(' ').collect();
    let mut lo = 0usize;
    let mut hi = words.len();
    let mut best = String::new();
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let cand = format!("{}…", words.get(..mid).unwrap_or(&[]).join(" "));
        if count_tokens_o200k(&cand) <= max_tokens {
            best = cand;
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if best.is_empty() {
        // Single ultra-long token fallback: trim by char binary search.
        let chars: Vec<char> = collapsed.chars().collect();
        let mut c_lo = 0usize;
        let mut c_hi = chars.len();
        while c_lo < c_hi {
            let mid = c_lo + (c_hi - c_lo).div_ceil(2);
            let mut cand: String = chars.get(..mid).unwrap_or(&[]).iter().collect();
            cand.push('…');
            if count_tokens_o200k(&cand) <= max_tokens {
                best = cand;
                c_lo = mid;
            } else {
                c_hi = mid - 1;
            }
        }
    }
    best
}

// ============================================================================
// 2. UNIFIED RECALL PLAN, FAIL-CLOSED SCOPE PREDICATE & KEYED-BLAKE3 CURSORV2
// ============================================================================

/// Progressive disclosure wire detail tier (L0 `index` default).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetailTier {
    /// L0 default: compact ID, why-code, and <=48-tok skeleton.
    #[default]
    Index,
    /// L1: adds tags, anchors, scores, and evidence aliases.
    Summary,
    /// L2: full lossless memory bodies.
    Hydrate,
}

impl DetailTier {
    #[must_use]
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("summary" | "l1" | "medium") => Self::Summary,
            Some("hydrate" | "full" | "l2" | "detailed") => Self::Hydrate,
            _ => Self::Index,
        }
    }
}

/// Fail-closed scope filter rejecting empty/control-char scopes and enforcing explicit cross-scope opt-in.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopePredicate {
    pub scope: String,
    pub include_cross_scope: bool,
}

impl ScopePredicate {
    pub fn parse(scope: Option<&str>, include_cross_scope: bool) -> Result<Self, String> {
        let s = scope.unwrap_or("user").trim();
        if s.is_empty() || s.len() > 200 || s.chars().any(char::is_control) {
            return Err("scope must be 1..=200 visible non-control characters".to_string());
        }
        Ok(Self {
            scope: s.to_string(),
            include_cross_scope,
        })
    }

    #[must_use]
    pub fn allows(&self, record_scope: &str) -> bool {
        self.include_cross_scope || record_scope == self.scope
    }
}

/// Keyed-BLAKE3 authenticated pagination cursor preventing cross-scope forgery or tampering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CursorV2 {
    pub v: u8,
    pub scope: String,
    pub offset: usize,
    pub snapshot_seq: u64,
    pub query_digest: String,
}

impl CursorV2 {
    pub fn encode(&self, key: &[u8; 32]) -> Result<String, String> {
        let payload =
            serde_json::to_vec(self).map_err(|e| format!("cannot encode CursorV2: {e}"))?;
        let mac = blake3::keyed_hash(key, &payload);
        let mut wire = Vec::with_capacity(payload.len() + 16);
        wire.extend_from_slice(mac.as_bytes().get(..16).unwrap_or(&[0u8; 16]));
        wire.extend_from_slice(&payload);
        Ok(base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(wire))
    }

    pub fn decode(token: &str, expected_scope: &str, key: &[u8; 32]) -> Result<Self, String> {
        let wire = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .decode(token.trim())
            .map_err(|e| format!("invalid CursorV2 encoding: {e}"))?;
        if wire.len() < 18 {
            return Err("truncated CursorV2 token".to_string());
        }
        let mac_slice = wire.get(..16).unwrap_or(&[]);
        let payload = wire.get(16..).unwrap_or(&[]);
        let expected = blake3::keyed_hash(key, payload);
        let expected_slice = expected.as_bytes().get(..16).unwrap_or(&[]);
        if !bool::from(subtle::ConstantTimeEq::ct_eq(mac_slice, expected_slice)) {
            return Err("CursorV2 authentication failed (tampered cursor)".to_string());
        }
        let cursor: Self = serde_json::from_slice(payload)
            .map_err(|e| format!("malformed CursorV2 payload: {e}"))?;
        if cursor.v != 2 {
            return Err(format!("unsupported CursorV2 version {}", cursor.v));
        }
        if cursor.scope != expected_scope {
            return Err(format!(
                "CursorV2 scope mismatch: cursor='{}' != request='{expected_scope}'",
                cursor.scope
            ));
        }
        Ok(cursor)
    }
}

/// Universal compact `DecisionWhy` classification code (`2-3` BPE tokens).
#[must_use]
pub fn decision_why_code(node: &KnowledgeNode) -> &'static str {
    if node
        .content
        .contains(vestige_core::codebase::DECISION_WHY_HEADER)
        || node
            .tags
            .iter()
            .any(|t| t == vestige_core::codebase::HAS_DECISION_WHY_TAG)
    {
        return "WHY:INV";
    }
    if node
        .tags
        .iter()
        .any(|t| t == "pinned" || t == "owner-directive" || t == "rule")
    {
        return "WHY:RULE";
    }
    match node.node_type.as_str() {
        "decision" => "WHY:DEC",
        "correction" => "WHY:FIX",
        "pattern" => "WHY:PAT",
        "procedure" => "WHY:PROC",
        _ => "WHY:FACT",
    }
}

// ============================================================================
// 3. Q16.16 CORPUS SHANNON IC, VISIBILITY GATE (<=25% BRIDGES) & SLOT-0 LOCK
// ============================================================================

/// Deterministic Q16.16 Corpus Shannon Information Content:
/// `IC(t) = -log2(df / N) = log2(N) - log2(df)` in Q16.16 (`0` when `df >= N`, higher = rarer).
/// Replaces hardcoded open-domain English stopword lists across every language!
#[must_use]
pub fn corpus_shannon_ic_q16(df: usize, n_docs: usize) -> u64 {
    if n_docs <= 1 || df == 0 {
        return 0;
    }
    let n = n_docs as u64;
    let d = (df as u64).min(n).max(1);
    log2_q16(n).saturating_sub(log2_q16(d))
}

/// Minimum Q16.16 Shannon IC threshold for a corpus token to carry prefilter signal
/// (`0.585` bits = `38_338` in Q16.16, automatically filtering tokens appearing in >66% of docs
/// on corpora with `>= 6` docs, while preserving all tokens on tiny corpora).
pub const PREFILTER_MIN_IC_Q16: u64 = 38_338;

/// Closed-class grammatical pronoun guard (strictly closed-class, zero open-domain nouns).
#[must_use]
pub fn is_closed_class_pronoun(tok_lower: &str) -> bool {
    matches!(
        tok_lower,
        "i" | "me"
            | "my"
            | "we"
            | "us"
            | "our"
            | "you"
            | "your"
            | "he"
            | "him"
            | "his"
            | "she"
            | "her"
            | "it"
            | "its"
            | "they"
            | "them"
            | "their"
            | "this"
            | "that"
            | "these"
            | "those"
            | "who"
            | "whom"
            | "whose"
            | "which"
            | "what"
            | "where"
            | "when"
            | "why"
            | "how"
            | "someone"
            | "everyone"
            | "anyone"
            | "nobody"
            | "nothing"
            | "something"
            | "everything"
    )
}
