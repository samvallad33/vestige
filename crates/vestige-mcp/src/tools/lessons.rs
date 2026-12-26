//! The newest saved lessons about a file.
//!
//! Strength grows with use, so on a file with a long history the lesson saved today ranks below
//! every old one. Whoever looks a file up gets its newest lessons first.

use vestige_core::codebase::HAS_DECISION_WHY_TAG;
use vestige_core::{KnowledgeNode, Storage};

/// Places kept for the newest lessons when a file is looked up or walked.
pub(crate) const RESERVED: usize = 5;

/// A live record that says why something is the way it is: a root cause, a rejected fix, a correction.
pub(crate) fn is_lesson(node: &KnowledgeNode) -> bool {
    let has = |tag: &str| node.tags.iter().any(|t| t.eq_ignore_ascii_case(tag));
    node.suppression_count == 0
        && node.is_currently_valid()
        && (has(HAS_DECISION_WHY_TAG)
            || has("root-cause")
            || matches!(node.node_type.as_str(), "lesson" | "correction"))
        && !has("quarantined")
        && !has("duplicate")
        && !vestige_hook::rules::is_unapproved_proposal(&node.tags)
}

/// Ids of the newest lessons in `nodes`, newest first, at most [`RESERVED`].
pub(crate) fn newest<'a>(nodes: impl Iterator<Item = &'a KnowledgeNode>) -> Vec<String> {
    let mut lessons: Vec<&KnowledgeNode> = nodes.filter(|n| is_lesson(n)).collect();
    lessons.sort_by(|a, b| {
        b.created_at
            .cmp(&a.created_at)
            .then_with(|| b.id.cmp(&a.id))
    });
    lessons
        .into_iter()
        .take(RESERVED)
        .map(|n| n.id.clone())
        .collect()
}

/// The newest lessons recorded on `file_handle` (`file:<path>`) that nothing has replaced.
pub(crate) fn newest_on_file(
    storage: &Storage,
    scope: &str,
    file_handle: &str,
) -> Result<Vec<String>, String> {
    let replaced = storage
        .superseded_node_ids()
        .map_err(|err| err.to_string())?;
    let mut nodes = Vec::new();
    for id in storage.resolve_handle(file_handle).ids {
        if !replaced.contains(&id)
            && storage
                .node_is_in_scope(&id, scope)
                .map_err(|err| err.to_string())?
            && let Some(node) = storage.get_node(&id).map_err(|err| err.to_string())?
        {
            nodes.push(node);
        }
    }
    Ok(newest(nodes.iter()))
}
