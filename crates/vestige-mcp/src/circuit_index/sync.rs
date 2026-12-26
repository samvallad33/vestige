use super::{
    CircuitEdge, HashMap, HashMapExt, HashSet, IndexedNode, Q16_ONE, Q16_ONE_U32, Storage,
    StoreCircuitCache, Value, edge_base_conductance, ensure_scope_cached, fast_store_stamp,
    round_clamped_i64, tokenize_counts,
};

pub(super) fn sync_cache<'a>(
    cache: &'a mut StoreCircuitCache,
    storage: &Storage,
    labile_ids: &HashSet<String>,
    scope: Option<&str>,
) -> &'a StoreCircuitCache {
    let mut labile_hash = u64::try_from(labile_ids.len()).unwrap_or(u64::MAX);
    for id in labile_ids {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in id.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        labile_hash ^= h.rotate_left(u32::try_from(h & 63).unwrap_or(0));
    }
    let live_head = crate::strata_memory::head_seq(storage);
    let (fast_nodes, fast_files, fast_bytes) = fast_store_stamp(storage);
    let fast_fp = (
        fast_nodes,
        fast_files,
        fast_bytes,
        labile_hash ^ u64::try_from(cache.zset.weights.len()).unwrap_or(u64::MAX),
        cache.generation,
    );
    if ((live_head.is_some()
        && cache.head_seq == live_head
        && cache.last_labile_hash == labile_hash
        && cache.last_delta_seq == cache.delta_seq)
        || (fast_nodes > 0 && cache.fast_fp == fast_fp))
        && !cache.nodes.is_empty()
    {
        ensure_scope_cached(cache, storage, scope);
        return cache;
    }

    let all_nodes = storage.get_all_nodes(i32::MAX, 0).unwrap_or_default();
    let all_edges = storage.get_all_connections().unwrap_or_default();
    let receipts = storage.salience_receipts().unwrap_or_default();
    let retired = storage.superseded_node_ids().unwrap_or_default();

    let fp = (
        all_nodes.len(),
        all_edges.len(),
        receipts.len(),
        retired.len(),
        labile_hash ^ cache.delta_seq,
    );
    if cache.fingerprint == fp && !cache.nodes.is_empty() {
        cache.head_seq = live_head;
        cache.last_labile_hash = labile_hash;
        cache.last_delta_seq = cache.delta_seq;
        cache.fast_fp = fast_fp;
        ensure_scope_cached(cache, storage, scope);
        return cache;
    }
    cache.fast_fp = fast_fp;

    cache.nodes.clear();
    cache.id_to_idx.clear();
    cache.postings.clear();
    cache.scope_ids.clear();
    cache.links_by_id.clear();
    cache.zset.weights.clear();
    cache.scores = crate::tools::memory_packet::scores_from_receipts(&receipts);

    let mut hebbian_node_q: HashMap<String, i64> = HashMap::new();
    let mut hebbian_pair_q: HashMap<String, HashMap<String, i64>> = HashMap::new();
    let undone: HashSet<String> = receipts
        .iter()
        .filter_map(|r| {
            r.get("undo_of")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
        .collect();
    for r in &receipts {
        if r.get("undo_of").is_some_and(|v| !v.is_null())
            || r.get("receipt_id")
                .and_then(Value::as_str)
                .is_some_and(|id| undone.contains(id))
        {
            continue;
        }
        let mem = r.get("memory_id").and_then(Value::as_str).unwrap_or("");
        let trig = r.get("trigger_id").and_then(Value::as_str).unwrap_or("");
        let delta = match (
            r.get("new_stability_q").and_then(Value::as_i64),
            r.get("old_stability_q").and_then(Value::as_i64),
        ) {
            (Some(n), Some(o)) => n - o,
            _ => 0,
        };
        if !mem.is_empty() {
            *hebbian_node_q.entry(mem.to_string()).or_default() += delta;
            if !trig.is_empty() && trig != mem {
                *hebbian_pair_q
                    .entry(trig.to_string())
                    .or_default()
                    .entry(mem.to_string())
                    .or_default() += delta;
            }
        }
    }

    let mut sorted_nodes = all_nodes;
    sorted_nodes.sort_by(|a, b| {
        a.created_at
            .cmp(&b.created_at)
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut tag_groups: HashMap<String, Vec<u32>> = HashMap::new();
    for (i, node) in sorted_nodes.into_iter().enumerate() {
        let Ok(idx) = u32::try_from(i) else {
            break;
        };
        let tokens = tokenize_counts(&node);
        for tok in tokens.keys() {
            cache.postings.entry(tok.clone()).or_default().push(idx);
        }
        for tag in &node.tags {
            if tag.contains(':') {
                tag_groups.entry(tag.clone()).or_default().push(idx);
            }
        }
        let is_retired = retired.contains(&node.id);
        let is_labile = labile_ids.contains(&node.id);
        let heb = hebbian_node_q.get(&node.id).copied().unwrap_or(0);
        cache.zset.apply_delta(node.id.clone(), 1);
        cache.id_to_idx.insert(node.id.clone(), idx);
        cache.nodes.push(IndexedNode {
            id: node.id.clone(),
            idx,
            node,
            tokens,
            retired: is_retired,
            labile: is_labile,
            hebbian_delta_q: heb,
        });
    }

    let n = cache.nodes.len();
    cache.adj = vec![Vec::new(); n];

    let mut raw_edges: Vec<(u32, u32, String, i64, bool)> = Vec::new();
    for e in &all_edges {
        if !e.source_id.is_empty() && !e.target_id.is_empty() && e.source_id != e.target_id {
            for (from, to) in [(&e.source_id, &e.target_id), (&e.target_id, &e.source_id)] {
                cache.links_by_id.entry(from.clone()).or_default().push(
                    vestige_core::retrieval::TurnLink {
                        kind: e.link_type.clone(),
                        to: to.clone(),
                        degree: 2,
                    },
                );
            }
        }
        let (Some(&u), Some(&v)) = (
            cache.id_to_idx.get(&e.source_id),
            cache.id_to_idx.get(&e.target_id),
        ) else {
            continue;
        };
        if u == v {
            continue;
        }
        let (base_g, opposing) = edge_base_conductance(&e.link_type);
        let strength_q = round_clamped_i64(
            e.strength.clamp(0.1, 2.0) * f64::from(Q16_ONE_U32),
            0.0,
            f64::from(i32::MAX),
        );
        let heb_pair = hebbian_pair_q
            .get(e.source_id.as_str())
            .and_then(|m| m.get(e.target_id.as_str()))
            .or_else(|| {
                hebbian_pair_q
                    .get(e.target_id.as_str())
                    .and_then(|m| m.get(e.source_id.as_str()))
            })
            .copied()
            .unwrap_or(0);
        let heb_mult = (Q16_ONE + (heb_pair.clamp(-Q16_ONE / 2, Q16_ONE) / 2)).max(Q16_ONE / 4);
        let g = (base_g * strength_q / Q16_ONE) * heb_mult / Q16_ONE;
        raw_edges.push((u, v, e.link_type.clone(), g.max(1024), opposing));
    }
    for (trig, mems) in &hebbian_pair_q {
        let Some(&u) = cache.id_to_idx.get(trig.as_str()) else {
            continue;
        };
        for (mem, delta) in mems {
            if let Some(&v) = cache.id_to_idx.get(mem.as_str())
                && u != v
            {
                let boost = (Q16_ONE + (*delta).clamp(-Q16_ONE / 2, Q16_ONE)).max(Q16_ONE / 4);
                raw_edges.push((u, v, "backfill".to_string(), boost, false));
            }
        }
    }
    for (tag, members) in tag_groups {
        if !(2..=32).contains(&members.len()) {
            continue;
        }
        let kind = if tag.starts_with("slot:") {
            "slot"
        } else {
            "tag"
        };
        let (base_g, _) = edge_base_conductance(kind);
        let Some(&hub) = members.first() else {
            continue;
        };
        for &m in members.iter().skip(1) {
            raw_edges.push((hub, m, kind.to_string(), base_g, false));
        }
    }

    let mut degree = vec![1usize; n];
    for &(u, v, _, _, _) in &raw_edges {
        if let Some(d) = degree.get_mut(u as usize) {
            *d += 1;
        }
        if let Some(d) = degree.get_mut(v as usize) {
            *d += 1;
        }
    }
    for (u, v, kind, g, opposing) in raw_edges {
        let du = degree.get(u as usize).copied().unwrap_or(1);
        let dv = degree.get(v as usize).copied().unwrap_or(1);
        let deg_prod = f64::from(u32::try_from(du.saturating_mul(dv)).unwrap_or(u32::MAX))
            .sqrt()
            .max(1.0);
        let damped_g = round_clamped_i64(
            f64::from(i32::try_from(g).unwrap_or(i32::MAX)) / deg_prod,
            512.0,
            f64::from(i32::MAX),
        );
        for (from, to) in [(u, v), (v, u)] {
            if let Some(adj_slot) = cache.adj.get_mut(from as usize) {
                adj_slot.push(CircuitEdge {
                    to,
                    kind: kind.clone(),
                    conductance_q16: damped_g,
                    opposing_polarity: opposing,
                });
            }
        }
    }

    cache.fingerprint = fp;
    cache.head_seq = live_head;
    cache.last_labile_hash = labile_hash;
    cache.last_delta_seq = cache.delta_seq;
    cache.receipts = receipts;
    ensure_scope_cached(cache, storage, scope);
    cache
}
