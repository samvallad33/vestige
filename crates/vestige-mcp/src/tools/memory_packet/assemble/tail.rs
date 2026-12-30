use rapidhash::fast::RapidHashMap;

use super::super::{
    BTreeSet, HashMap, HashSet, KnowledgeNode, PacketSnapshot, Storage, Value, fast_bridges, json,
    lexical,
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

type MemSortKey = (bool, i128, u64, usize, usize);

fn mem_sort_key(row: &Value, store_rank: usize, pos: usize) -> MemSortKey {
    let delta_q = row
        .get("salience_delta_q")
        .and_then(Value::as_str)
        .and_then(|s| s.parse::<i128>().ok()) // SILENT-OK: non-numeric delta sorts as 0
        .unwrap_or(0);
    let stab_bits = row
        .get("stability")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map_or(0, f64::to_bits);
    (
        delta_q > 0,
        delta_q,
        stab_bits,
        usize::MAX - store_rank,
        usize::MAX - pos,
    )
}

fn item_dedup_key(item: &Value, id: &str, rank: usize) -> (String, String) {
    let content = item
        .get("content")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    match content {
        Some(text) => (id.to_string(), text.to_string()),
        None => (id.to_string(), format!("rank:{rank}")),
    }
}

fn push_unique(
    out: &mut Vec<Value>,
    seen: &mut HashSet<(String, String)>,
    item: &Value,
    key: (String, String),
) {
    if seen.insert(key) {
        out.push(item.clone());
    }
}

pub(crate) fn packet_all_stores(
    storage: &Storage,
    scope: &str,
    args: &Value,
) -> Result<Value, String> {
    let mut primary = super::packet(storage, scope, args)?;
    let prompt = args.get("prompt").and_then(Value::as_str).unwrap_or("");
    let extra_dirs = if prompt.trim().is_empty() {
        Vec::new()
    } else {
        crate::store_registry::list_registered_store_dirs(storage.data_dir())
    };
    if extra_dirs.is_empty() {
        return Ok(primary);
    }

    let requested = usize::try_from(
        args.get("limit")
            .and_then(Value::as_u64)
            .unwrap_or(8)
            .clamp(1, 24),
    )
    .unwrap_or(8);
    let mut total_count = 0u64;
    let mut entities = BTreeSet::new();
    let (mut rules, mut seen_rules): (Vec<Value>, HashSet<(String, String)>) =
        (Vec::new(), HashSet::new());
    let (mut mems, mut seen_mems): (Vec<(MemSortKey, Value)>, HashSet<(String, String)>) =
        (Vec::new(), HashSet::new());
    let (mut bridges, mut seen_bridges): (Vec<Value>, HashSet<(String, String)>) =
        (Vec::new(), HashSet::new());
    let (mut receipts, mut seen_receipts): (Vec<Value>, HashSet<(String, String)>) =
        (Vec::new(), HashSet::new());
    let mut best_selection = String::from("abstained_below_floor");

    let mut fold = |pkt: &Value, rank: usize| {
        total_count = total_count
            .saturating_add(pkt.get("memory_count").and_then(Value::as_u64).unwrap_or(0));
        let arr = |k: &str| pkt.get(k).and_then(Value::as_array).into_iter().flatten();
        entities.extend(
            arr("entities")
                .filter_map(Value::as_str)
                .map(str::to_string),
        );
        for r in arr("rules") {
            if let Some(id) = r.get("id").and_then(Value::as_str) {
                push_unique(&mut rules, &mut seen_rules, r, item_dedup_key(r, id, rank));
            }
        }
        for (pos, m) in arr("memories").enumerate() {
            if let Some(id) = m.get("id").and_then(Value::as_str)
                && seen_mems.insert(item_dedup_key(m, id, rank))
            {
                mems.push((mem_sort_key(m, rank, pos), m.clone()));
            }
        }
        for b in arr("bridges") {
            if let Some(id) = b.get("id").and_then(Value::as_str) {
                push_unique(
                    &mut bridges,
                    &mut seen_bridges,
                    b,
                    item_dedup_key(b, id, rank),
                );
            }
        }
        for r in arr("backfill_receipts") {
            let rid = r
                .get("receipt_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let key = rid.map_or_else(
                || {
                    format!(
                        "{}:{}",
                        r.get("memory_id").and_then(Value::as_str).unwrap_or(""),
                        r.get("trigger_id").and_then(Value::as_str).unwrap_or("")
                    )
                },
                str::to_string,
            );
            let reason = r
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            push_unique(&mut receipts, &mut seen_receipts, r, (key, reason));
        }
        if best_selection == "abstained_below_floor"
            && let Some(sel) = pkt.get("selection").and_then(Value::as_str)
            && sel != "abstained_below_floor"
        {
            best_selection = sel.to_string();
        }
    };

    fold(&primary, 0);
    for (idx, extra_dir) in extra_dirs.iter().enumerate() {
        let Ok(extra_store) = crate::strata_memory::open_cached(extra_dir) else {
            continue;
        };
        let Ok(extra_pkt) = super::packet(extra_store.as_ref(), scope, args) else {
            continue;
        };
        fold(&extra_pkt, idx + 1);
    }

    mems.sort_by(|(ka, _), (kb, _)| kb.cmp(ka));
    receipts.sort_by_key(|r| {
        std::cmp::Reverse(r.get("timestamp_ms").and_then(Value::as_i64).unwrap_or(0))
    });
    bridges.truncate(4);
    receipts.truncate(8);
    if let Some(obj) = primary.as_object_mut() {
        obj.insert("memory_count".into(), json!(total_count));
        obj.insert("rules".into(), Value::Array(rules));
        obj.insert("entities".into(), json!(entities));
        obj.insert(
            "memories".into(),
            Value::Array(mems.into_iter().take(requested).map(|(_, v)| v).collect()),
        );
        obj.insert("bridges".into(), Value::Array(bridges));
        obj.insert("backfill_receipts".into(), Value::Array(receipts));
        obj.insert("selection".into(), json!(best_selection));
    }
    Ok(primary)
}
