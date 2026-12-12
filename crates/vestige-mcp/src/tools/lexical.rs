//! Exact-token lexical ranking over stored memory text.
//!
//! This is BM25 with a fixed formula: same log, same query, same order.
//! Tokens are case-folded splits on non-letters and non-digits. There is no
//! stemmer, no edit distance, no embedding, and no score that means "similar
//! in meaning." A term scores only when it occurs as a whole token in the
//! memory's content or in one of its tags.

use std::collections::BTreeSet;

use vestige_core::KnowledgeNode;

/// About 3_000 tokens of hook text, counted the same way the rest of the
/// server counts tokens: UTF-8 bytes divided by 4.
pub const HOOK_TOKEN_BUDGET: usize = 3_000;
pub const HOOK_CHAR_BUDGET: usize = HOOK_TOKEN_BUDGET * 4;

// Identity tags a two-hop bridge may walk. Exact prefix, case-sensitive.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexicalHit {
    pub index: usize,
    /// BM25 rounded to millionths. Higher is a closer exact-token match.
    /// Ties break by caller-supplied salience, then recency, then id.
    pub score_micro: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TagBridge {
    pub index: usize,
    /// `[shared identity, middle memory id, onward identity]`.
    pub path: [String; 3],
}

// Case-folded exact tokens. One-character pieces are dropped.

// Rank `nodes` by exact-token BM25 against `query`. Score 0 is omitted.
// Order is score, then the `tie` key descending, then id descending, so the
// same store always returns the same list.

/// Take whole records until `char_budget` is spent. The first hit is kept
/// even when it is the only record and it is long; later records that fit
/// the remaining budget are added while skipping any oversized intermediate
/// record. `max_items` is a hard cap.
pub fn pack<'a>(
    nodes: &'a [KnowledgeNode],
    hits: &[LexicalHit],
    char_budget: usize,
    max_items: usize,
) -> Vec<&'a KnowledgeNode> {
    let mut out = Vec::new();
    let mut used = 0usize;
    for hit in hits {
        if out.len() >= max_items {
            break;
        }
        let Some(node) = nodes.get(hit.index) else {
            continue;
        };
        let cost = node
            .content
            .len()
            .saturating_add(node.id.len())
            .saturating_add(32);
        if !out.is_empty() && used.saturating_add(cost) > char_budget {
            continue;
        }
        used = used.saturating_add(cost);
        out.push(node);
    }
    out
}

// Memories two exact identity tags away from `seeds`: a seed shares one
// identity with a middle memory, and that middle shares a different identity
// with the far memory. The far memory shares none of the seed identities, so
// a one-hop neighbor is not reported again as a bridge.

/// Drop a memory that is about some other recorded person when the prompt
/// named one. A memory with no `person:` tag can still match on its words.
pub fn allows_person(node: &KnowledgeNode, named: &BTreeSet<String>) -> bool {
    if named.is_empty() {
        return true;
    }
    let people: Vec<&str> = node
        .tags
        .iter()
        .filter_map(|tag| tag.strip_prefix("person:").map(|_| tag.as_str()))
        .collect();
    people.is_empty() || people.iter().any(|tag| named.contains(*tag))
}
