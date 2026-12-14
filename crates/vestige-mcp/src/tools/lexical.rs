//! Budget packing and `person:` tag filtering for exact-token lexical hits.

use std::collections::BTreeSet;

use vestige_core::KnowledgeNode;

pub const HOOK_TOKEN_BUDGET: usize = 3_000;
pub const HOOK_CHAR_BUDGET: usize = HOOK_TOKEN_BUDGET * 4;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexicalHit {
    pub index: usize,
    pub score_micro: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TagBridge {
    pub index: usize,
    pub path: [String; 3],
}

pub fn pack<'a>(
    nodes: &'a [KnowledgeNode],
    hits: &[LexicalHit],
    char_budget: usize,
    max_items: usize,
) -> Vec<&'a KnowledgeNode> {
    let mut out = Vec::new();
    let mut used = 0_usize;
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

pub fn allows_person(node: &KnowledgeNode, named: &BTreeSet<String>) -> bool {
    if named.is_empty() {
        return true;
    }
    let mut any_person = false;
    for tag in &node.tags {
        if tag.starts_with("person:") {
            any_person = true;
            if named.contains(tag) {
                return true;
            }
        }
    }
    !any_person
}
