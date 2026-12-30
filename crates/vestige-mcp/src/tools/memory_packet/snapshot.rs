use super::{
    Arc, CachedPacketSnapshot, DoubleArrayAhoCorasick, EntitySurface, FULL_ENGINE_NODE_CAP,
    HashMap, HashMapExt, HashSet, IDENTITY_PREFIXES, KnowledgeNode, MaterializedRetrievalView,
    Mutex, PacketSnapshot, RapidHashMap, Storage, TurnLink, Value, ViewDelta,
    build_retrieval_engine_subset, for_each_day_key, is_bogus_person_name, is_standing_node,
    packet_cache, scores_from_receipts, tokenize_for_prefilter,
};

pub(super) fn load_cached_snapshot(
    storage: &Storage,
    scope: &str,
) -> Result<PacketSnapshot, String> {
    let stamp = crate::circuit_index::fast_store_stamp(storage);
    let key = (storage.db_path().to_path_buf(), scope.to_string());
    if stamp.0 > 0
        && let Ok(guard) = packet_cache().lock()
        && let Some(hit) = guard.get(&key)
        && hit.stamp == stamp
    {
        return Ok(hit.snapshot.clone());
    }
    let raw_nodes = storage
        .get_all_nodes_in_scope(scope, i32::MAX, 0)
        .map_err(|e| e.to_string())?;
    let retired = storage.superseded_node_ids().map_err(|e| e.to_string())?;
    let live_nodes: Vec<KnowledgeNode> = raw_nodes
        .into_iter()
        .filter(|n| !retired.contains(&n.id))
        .collect();
    let receipts = Arc::new(storage.salience_receipts().map_err(|e| e.to_string())?);
    let score_map = scores_from_receipts(receipts.as_ref());
    let mut receipts_by_memory: RapidHashMap<String, Vec<usize>> =
        RapidHashMap::with_capacity(receipts.len());
    for (ri, row) in receipts.iter().enumerate().rev() {
        if let Some(id) = row.get("memory_id").and_then(Value::as_str) {
            receipts_by_memory
                .entry(id.to_owned())
                .or_default()
                .push(ri);
        }
    }
    let has_temporal_bounds = live_nodes
        .iter()
        .any(|n| n.valid_from.is_some() || n.valid_until.is_some());

    let mut links_by_source: HashMap<String, Vec<TurnLink>> = HashMap::new();
    for edge in storage.get_all_connections().unwrap_or_default() {
        links_by_source
            .entry(edge.source_id)
            .or_default()
            .push(TurnLink {
                kind: edge.link_type,
                to: edge.target_id,
                degree: 0,
            });
    }

    let mut pos_by_id: HashMap<String, usize> = HashMap::with_capacity(live_nodes.len());
    let mut entity_seen: HashSet<String> = HashSet::new();
    let mut entity_surfaces: Vec<EntitySurface> = Vec::new();
    let mut person_seen: HashSet<String> = HashSet::new();
    let mut person_surfaces: Vec<(String, String, String)> = Vec::new();
    let mut nodes_by_entity: HashMap<String, Vec<usize>> = HashMap::new();
    let mut index_tag_postings: RapidHashMap<String, Vec<usize>> = RapidHashMap::new();
    let mut postings: HashMap<String, Vec<(u32, u16)>> = HashMap::new();
    let mut standing_idx: Vec<usize> = Vec::new();
    let use_bmw_view = live_nodes.len() > FULL_ENGINE_NODE_CAP;
    let mut bmw_builder = use_bmw_view.then(MaterializedRetrievalView::new);
    let mut bmw_lsn = 0u64;

    for (idx, node) in live_nodes.iter().enumerate() {
        pos_by_id.insert(node.id.clone(), idx);
        if is_standing_node(node) {
            standing_idx.push(idx);
        }
        let mut push_idx_tag = |k: &str| {
            let list = index_tag_postings.entry(k.to_owned()).or_default();
            if list.last().copied() != Some(idx) {
                list.push(idx);
            }
        };
        for_each_day_key(&node.content, |k| push_idx_tag(&k));
        for tag in &node.tags {
            if ["avoid:", "yearly:", "facts-of:", "day:", "date:"]
                .iter()
                .any(|p| tag.starts_with(p))
            {
                push_idx_tag(tag);
            }
            if tag.starts_with("date:") || tag.starts_with("day:") {
                for_each_day_key(tag, |k| push_idx_tag(&k));
            }
            if let Some(name) = tag.strip_prefix("person:")
                && (name.is_empty() || is_bogus_person_name(&name.to_lowercase()))
            {
                continue;
            }
            if IDENTITY_PREFIXES.iter().any(|p| tag.starts_with(p)) {
                nodes_by_entity.entry(tag.clone()).or_default().push(idx);
                if entity_seen.insert(tag.clone()) {
                    let lower = tag.to_lowercase();
                    let surface_lower =
                        lower.split_once(':').map_or_default(|(_, s)| s.to_string());
                    let (leaf_lower, leaf_spaced_lower) = if lower.starts_with("symbol:")
                        && let Some((_, leaf)) = lower.rsplit_once(':')
                        && !leaf.is_empty()
                    {
                        (
                            Some(leaf.to_string()),
                            leaf.contains('~').then(|| leaf.replace('~', " ")),
                        )
                    } else {
                        (None, None)
                    };
                    entity_surfaces.push((
                        tag.clone(),
                        lower,
                        surface_lower,
                        leaf_lower,
                        leaf_spaced_lower,
                    ));
                }
                if let Some(name) = tag.strip_prefix("person:")
                    && !name.is_empty()
                    && !is_bogus_person_name(&name.to_lowercase())
                    && person_seen.insert(tag.clone())
                {
                    person_surfaces.push((tag.clone(), tag.to_lowercase(), name.to_lowercase()));
                }
            }
        }
        let mut tf: HashMap<String, u16> = HashMap::new();
        let slice = node
            .content
            .get(..node.content.floor_char_boundary(4096))
            .unwrap_or(&node.content);
        let mut bmw_tokens: Vec<String> = Vec::new();
        for tok in tokenize_for_prefilter(slice) {
            if use_bmw_view {
                bmw_tokens.push(tok.clone());
            }
            let e = tf.entry(tok).or_insert(0);
            *e = e.saturating_add(1);
        }
        for tag in &node.tags {
            for tok in tokenize_for_prefilter(tag) {
                if use_bmw_view {
                    bmw_tokens.push(tok.clone());
                    bmw_tokens.push(tok.clone());
                }
                let e = tf.entry(tok).or_insert(0);
                *e = e.saturating_add(2);
            }
        }
        if let Some(view) = bmw_builder.as_mut() {
            bmw_lsn = bmw_lsn.saturating_add(1);
            let _ = view.apply_delta(
                bmw_lsn,
                ViewDelta::Upsert {
                    doc_id: node.id.clone(),
                    scope: scope.to_string(),
                    tokens: bmw_tokens,
                    created_at_ms: node.created_at.timestamp_millis(),
                },
            );
        }
        let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
        for (tok, count) in tf {
            postings.entry(tok).or_default().push((idx_u32, count));
        }
    }

    let (entity_ac, surface_entities, surface_persons) = {
        type PatState<'a> = (
            RapidHashMap<&'a str, u32>,
            Vec<(&'a str, u32)>,
            Vec<Vec<usize>>,
            Vec<Vec<usize>>,
        );
        fn add_pat<'a>(
            pat: &'a str,
            ent_idx: Option<usize>,
            per_idx: Option<usize>,
            state: &mut PatState<'a>,
        ) {
            if pat.is_empty() {
                return;
            }
            let pid = if let Some(&id) = state.0.get(pat) {
                id
            } else {
                let id = u32::try_from(state.1.len()).unwrap_or(u32::MAX);
                state.0.insert(pat, id);
                state.1.push((pat, id));
                state.2.push(Vec::new());
                state.3.push(Vec::new());
                id
            };
            let pid_usize = usize::try_from(pid).unwrap_or(usize::MAX);
            if let Some(ei) = ent_idx
                && let Some(slot) = state.2.get_mut(pid_usize)
            {
                slot.push(ei);
            }
            if let Some(pi) = per_idx
                && let Some(slot) = state.3.get_mut(pid_usize)
            {
                slot.push(pi);
            }
        }
        let mut st: PatState<'_> = (RapidHashMap::new(), Vec::new(), Vec::new(), Vec::new());
        for (ei, (_, lower, surface_lower, leaf_lower, leaf_spaced_lower)) in
            entity_surfaces.iter().enumerate()
        {
            add_pat(lower, Some(ei), None, &mut st);
            add_pat(surface_lower, Some(ei), None, &mut st);
            if let Some(leaf) = leaf_lower.as_deref() {
                add_pat(leaf, Some(ei), None, &mut st);
            }
            if let Some(spaced) = leaf_spaced_lower.as_deref() {
                add_pat(spaced, Some(ei), None, &mut st);
            }
        }
        for (pi, (_, lower, name_lower)) in person_surfaces.iter().enumerate() {
            add_pat(lower, None, Some(pi), &mut st);
            add_pat(name_lower, None, Some(pi), &mut st);
        }
        let ac = if st.1.is_empty() {
            None
        } else {
            match DoubleArrayAhoCorasick::with_values(st.1) {
                Ok(built) => Some(Arc::new(built)),
                Err(err) => {
                    tracing::error!(error = %err, "entity_ac build failed; exact entity matching degraded");
                    None
                }
            }
        };
        (ac, st.2, st.3)
    };
    let entity_tags: Vec<String> = entity_surfaces.into_iter().map(|(raw, ..)| raw).collect();
    let person_tags: Vec<String> = person_surfaces.into_iter().map(|(raw, ..)| raw).collect();

    let wordnet_warm = vestige_core::wordnet::is_noun_table_ready()
        && vestige_core::wordnet::is_full_lexicon_ready();
    let full_retrieval = (wordnet_warm && live_nodes.len() <= FULL_ENGINE_NODE_CAP).then(|| {
        let all_idx: Vec<usize> = (0..live_nodes.len()).collect();
        Arc::new(build_retrieval_engine_subset(
            &live_nodes,
            &all_idx,
            &links_by_source,
            None,
        ))
    });

    let snapshot = PacketSnapshot {
        nodes: Arc::new(live_nodes),
        pos_by_id: Arc::new(pos_by_id),
        scores: Arc::new(score_map),
        receipts,
        receipts_by_memory: Arc::new(receipts_by_memory),
        has_temporal_bounds,
        links_by_source: Arc::new(links_by_source),
        entity_tags: Arc::new(entity_tags),
        person_tags: Arc::new(person_tags),
        entity_ac,
        surface_entities: Arc::new(surface_entities),
        surface_persons: Arc::new(surface_persons),
        nodes_by_entity: Arc::new(nodes_by_entity),
        index_tag_postings: Arc::new(index_tag_postings),
        postings: Arc::new(postings),
        bmw_view: bmw_builder.map(|v| Arc::new(Mutex::new(v))),
        standing_idx: Arc::new(standing_idx),
        full_retrieval,
    };
    if wordnet_warm
        && stamp.0 > 0
        && let Ok(mut guard) = packet_cache().lock()
    {
        if guard.len() >= 16 {
            guard.clear();
        }
        guard.insert(
            key,
            CachedPacketSnapshot {
                stamp,
                snapshot: snapshot.clone(),
            },
        );
    }
    Ok(snapshot)
}
