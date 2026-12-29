use rapidhash::fast::RapidHashMap;

use super::super::{
    BTreeSet, HashMap, KnowledgeNode, PacketSnapshot, Storage, Value, fast_bridges, json, lexical,
};

pub(super) type KeyedPacketEntry = ((bool, bool, bool, bool, bool, bool, bool, i64), usize);

#[allow(
    clippy::too_many_arguments,
    reason = "internal tail packer for assemble::packet"
)]
pub(super) fn pack_packet_response<F>(
    storage: &Storage,
    cwd_opt: Option<&str>,
    count: usize,
    nodes: &[KnowledgeNode],
    snapshot: &PacketSnapshot,
    pos_by_id: &HashMap<String, usize>,
    entities: &BTreeSet<String>,
    hits: &[lexical::LexicalHit],
    selected: &[&KnowledgeNode],
    scores: &RapidHashMap<String, i128>,
    circuit_diag: &Value,
    node_visible: F,
) -> Value
where
    F: Fn(&KnowledgeNode) -> bool,
{
    let selection = if !entities.is_empty() {
        "exact_recorded_entities"
    } else if hits.is_empty() {
        "abstained_below_floor"
    } else {
        "stara_total_recall_v2"
    };
    let seed_indexes: Vec<usize> = selected
        .iter()
        .filter_map(|node| pos_by_id.get(&node.id).copied())
        .collect();
    let bridges: Vec<Value> = fast_bridges(
        nodes,
        snapshot.nodes_by_entity.as_ref(),
        &seed_indexes,
        4,
        &node_visible,
    )
    .iter()
    .filter_map(|b| {
        nodes
            .get(b.index)
            .filter(|n| node_visible(n))
            .map(|n| json!({ "id": n.id, "content": n.content, "tags": n.tags, "path": b.path }))
    })
    .collect();
    let mut top_receipt_idx: Vec<usize> = Vec::with_capacity(selected.len().saturating_mul(2));
    for node in selected {
        if let Some(list) = snapshot.receipts_by_memory.get(&node.id) {
            top_receipt_idx.extend(list.iter().copied().take(8));
        }
    }
    top_receipt_idx.sort_unstable_by(|a, b| b.cmp(a));
    top_receipt_idx.dedup();
    top_receipt_idx.truncate(8);
    let receipts: Vec<Value> = top_receipt_idx
        .into_iter()
        .filter_map(|ri| {
            snapshot.receipts.get(ri).map(|r| {
                let g = |k: &str| r.get(k).cloned().unwrap_or(Value::Null);
                json!({
                    "receipt_id": g("receipt_id"),
                    "memory_id": g("memory_id"),
                    "trigger_id": g("trigger_id"),
                    "reason": g("reason"),
                    "direction": raise_direction(r),
                    "old_score": g("old_score"),
                    "new_score": g("new_score"),
                    "old_stability_q": g("old_stability_q"),
                    "new_stability_q": g("new_stability_q"),
                    "timestamp_ms": g("timestamp_ms"),
                })
            })
        })
        .collect();
    let rules_rows = crate::rules_hook::collect_authoritative_rules(storage, cwd_opt);
    json!({
        "memory_count": count,
        "rules": rules_rows,
        "entities": entities,
        "memories": selected.iter().map(|n| json!({
            "id": n.id,
            "node_type": n.node_type,
            "content": n.content,
            "tags": n.tags,
            "stability": n.stability,
            "salience_delta_q": scores.get(&n.id).copied().unwrap_or_default().to_string(),
        })).collect::<Vec<_>>(),
        "bridges": bridges,
        "backfill_receipts": receipts,
        "backfill_autofire": crate::tools::backfill::autofire_enabled(),
        "selection": selection,
        "token_budget": lexical::HOOK_TOKEN_BUDGET,
        "ranking_signal": vestige_core::retrieval::ENGINE,
        "circuit": circuit_diag,
    })
}

pub(super) fn raise_direction(receipt: &Value) -> &'static str {
    let raised = match (
        receipt.get("new_stability_q").and_then(Value::as_i64),
        receipt.get("old_stability_q").and_then(Value::as_i64),
    ) {
        (Some(new), Some(old)) => new > old,
        _ => {
            receipt.get("new_score").and_then(Value::as_f64)
                > receipt.get("old_score").and_then(Value::as_f64)
        }
    };
    if raised { "raise" } else { "lower" }
}

pub(super) fn prioritize_file_lessons(
    keyed: &mut [KeyedPacketEntry],
    nodes: &[KnowledgeNode],
    entities: &BTreeSet<String>,
) {
    if !entities.iter().any(|tag| tag.starts_with("file:")) {
        return;
    }
    let newest = crate::tools::lessons::newest(
        keyed
            .iter()
            .filter_map(|(_, index)| nodes.get(*index))
            .filter(|node| {
                node.tags
                    .iter()
                    .any(|tag| tag.starts_with("file:") && entities.contains(tag))
            }),
    );
    keyed.sort_by_key(|(key, index)| {
        let place = nodes
            .get(*index)
            .and_then(|node| newest.iter().position(|id| *id == node.id));
        (!key.0, place.unwrap_or(usize::MAX))
    });
}
