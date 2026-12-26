use super::{
    ApiError, AppState, FsPath, HashSet, Json, State, Value, cinema_proof_frame,
    collect_strata_anchors, enrich_node, fs, normalize_epoch_ms, read_review_mode,
    recorded_tension_pairs, split_uid64, storage_error,
};

pub(super) fn parse_session_entry(session_id: &str, entry: &Value) -> Option<(i64, Value)> {
    fn push_id(injected: &mut Vec<String>, id: &str) {
        let clean = id.trim();
        if !clean.is_empty() && !injected.iter().any(|existing| existing == clean) {
            injected.push(clean.to_string());
        }
    }
    let sid = session_id.trim();
    if sid.is_empty() {
        return None;
    }
    let mut injected: Vec<String> = Vec::new();

    for key in ["injectedMemoryIds", "injected_memory_ids", "memoryIds"] {
        if let Some(arr) = entry.get(key).and_then(Value::as_array) {
            for item in arr {
                if let Some(id) = item.as_str() {
                    push_id(&mut injected, id);
                }
            }
        }
    }

    let mut max_ctx_touched: i64 = 0;
    if let Some(contexts) = entry.get("contexts").and_then(Value::as_object) {
        for ctx in contexts.values() {
            if let Some(t) = ctx.get("touched").and_then(Value::as_i64) {
                max_ctx_touched = max_ctx_touched.max(t);
            }
            if let Some(held) = ctx.get("held").and_then(Value::as_array) {
                for item in held {
                    if let Some(id) = item.as_str() {
                        push_id(&mut injected, id);
                    } else if let Some(pair) = item.as_array()
                        && let Some(id) = pair.first().and_then(Value::as_str)
                    {
                        push_id(&mut injected, id);
                    } else if let Some(id) = item.get("id").and_then(Value::as_str) {
                        push_id(&mut injected, id);
                    }
                }
            }
        }
    }

    if injected.is_empty()
        && let Some(manifest) = entry
            .get("checkpoint")
            .and_then(|c| c.get("manifest"))
            .and_then(Value::as_array)
    {
        for item in manifest {
            if let Some(id) = item.as_str() {
                push_id(&mut injected, id);
            }
        }
    }

    let last_active_ms = entry
        .get("lastActiveMs")
        .or_else(|| entry.get("last_active_ms"))
        .and_then(Value::as_i64)
        .map_or_else(
            || {
                let touched = entry
                    .get("touched")
                    .and_then(Value::as_i64)
                    .unwrap_or(0)
                    .max(max_ctx_touched);
                normalize_epoch_ms(touched)
            },
            normalize_epoch_ms,
        );

    Some((last_active_ms, {
        let runtime = entry
            .get("runtime")
            .or_else(|| entry.get("host"))
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        serde_json::json!({
            "sessionId": sid,
            "runtime": runtime,
            "injectedMemoryIds": injected,
            "lastActiveMs": last_active_ms,
        })
    }))
}

pub(super) fn read_active_reflex_sessions(data_dir: &FsPath) -> Vec<Value> {
    let sessions_path = data_dir.join("reflex").join("sessions.json");
    let Ok(raw) = fs::read_to_string(sessions_path) else {
        return Vec::new();
    };
    let Ok(parsed) = serde_json::from_str::<Value>(&raw) else {
        return Vec::new();
    };

    let mut rows: Vec<(i64, String, Value)> = Vec::new();
    match parsed {
        Value::Object(map) => {
            if let Some(arr) = map.get("sessions").and_then(Value::as_array) {
                for item in arr {
                    let sid = item
                        .get("sessionId")
                        .or_else(|| item.get("session_id"))
                        .or_else(|| item.get("id"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if let Some((ms, val)) = parse_session_entry(sid, item) {
                        rows.push((ms, sid.to_string(), val));
                    }
                }
            } else {
                for (sid, entry) in &map {
                    if let Some((ms, val)) = parse_session_entry(sid, entry) {
                        rows.push((ms, sid.clone(), val));
                    }
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                let sid = item
                    .get("sessionId")
                    .or_else(|| item.get("session_id"))
                    .or_else(|| item.get("id"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if let Some((ms, val)) = parse_session_entry(sid, &item) {
                    rows.push((ms, sid.to_string(), val));
                }
            }
        }
        _ => {}
    }

    rows.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    rows.into_iter().map(|(_, _, val)| val).collect()
}

pub(super) async fn load_observatory_contradictions(state: &AppState) -> Vec<Value> {
    if crate::strata_memory::is_strata_backend(state.storage.as_ref()) {
        if let Ok(Json(val)) = recorded_tension_pairs(state, 30)
            && let Some(arr) = val.get("contradictions").and_then(Value::as_array)
        {
            return arr.clone();
        }
        return Vec::new();
    }
    let storage_clone = std::sync::Arc::clone(&state.storage);
    if let Ok(val) = crate::tools::contradictions::execute(
        &storage_clone,
        Some(serde_json::json!({ "limit": 30 })),
    )
    .await
        && let Some(arr) = val.get("contradictions").and_then(Value::as_array)
    {
        return arr
            .iter()
            .filter(|row| {
                row.get("relation")
                    .and_then(Value::as_str)
                    .is_none_or(|rel| rel == "contradicts")
            })
            .cloned()
            .collect();
    }
    Vec::new()
}

pub(super) fn attach_cinema_proof_frames(body: &mut Value) {
    let Some(items) = body.get_mut("items").and_then(Value::as_array_mut) else {
        return;
    };
    for item in items {
        let frame = cinema_proof_frame(item);
        if let Some(obj) = item.as_object_mut() {
            obj.insert("proof_frame".to_string(), frame);
        }
    }
}

/// Single-request live Strata bootstrap payload for the WebGPU Observatory:
/// up to 200 live memories with deterministic 64-bit FNV-1a split UIDs,
/// codebase/file/symbol/commit/project anchors, recorded graph edges among
/// those memories, real Strata log head + mesh digest metadata, recent
/// Operator gate executions (`STOP` + `ALLOW` + `PASS`), active sessions,
/// recorded contradictions, verification commands, and active governance mode.
///
/// Always answers `200 OK` with `nodes: []` and `edges: []` on an empty Strata
/// store — never `404`.
pub async fn get_observatory_bootstrap(
    State(state): State<AppState>,
) -> Result<Json<Value>, ApiError> {
    let nodes = state.storage.get_all_nodes(200, 0).map_err(storage_error)?;
    let total_memories = state.storage.get_stats().map_or_else(
        |_| i64::try_from(nodes.len()).unwrap_or(0),
        |s| s.total_nodes,
    );

    let strata_meta = crate::strata_memory::read_store(state.storage.as_ref(), |store| {
        let head = store.log().head();
        (
            head.last_acked_seq,
            crate::capsule::hex(&head.last_frame_hash),
            crate::capsule::hex(&head.prev_segment_hash),
            crate::capsule::hex(&store.mesh_digest()),
            store.head_clock_ms(),
            store.checkpoints().len(),
        )
    });
    let is_open_strata = strata_meta.is_some();
    let is_strata =
        is_open_strata || crate::strata_memory::is_strata_backend(state.storage.as_ref());
    let proof_header = crate::resources::proof_header::line(state.storage.as_ref());
    let (head_seq, head_frame_hash, prev_segment_hash, mesh_digest, clock_ms, checkpoint_count) =
        strata_meta.unwrap_or_else(|| {
            let zeros = "0".repeat(64);
            (0, zeros.clone(), zeros.clone(), zeros, 0, 0)
        });

    let strata_anchors = collect_strata_anchors(state.storage.as_ref(), &nodes);
    let mut loaded_ids: HashSet<&str> = HashSet::with_capacity(nodes.len());
    let mut nodes_json: Vec<Value> = Vec::with_capacity(nodes.len());
    for n in &nodes {
        loaded_ids.insert(n.id.as_str());
        let (uid_lo, uid_hi) = split_uid64(&n.id);
        let label = if n.content.chars().count() > 80 {
            format!("{}...", n.content.chars().take(77).collect::<String>())
        } else {
            n.content.clone()
        };
        let enriched = enrich_node(n, &strata_anchors);
        nodes_json.push(serde_json::json!({
            "id": n.id,
            "uidLo": uid_lo,
            "uidHi": uid_hi,
            "label": label,
            "headline": enriched.headline,
            "content": n.content,
            "nodeType": n.node_type,
            "retention": n.retention_strength,
            "storageStrength": n.storage_strength,
            "retrievalStrength": n.retrieval_strength,
            "tags": n.tags,
            "source": n.source,
            "createdAt": n.created_at.to_rfc3339(),
            "updatedAt": n.updated_at.to_rfc3339(),
            "sealed": is_open_strata,
            "fileAnchor": enriched.file_anchor,
            "symbolAnchor": enriched.symbol_anchor,
            "commitAnchor": enriched.commit_anchor,
            "projectAnchor": enriched.project_anchor,
            "isSuppressed": enriched.is_suppressed,
        }));
    }

    let mut edges_json: Vec<Value> = Vec::new();
    if !loaded_ids.is_empty() {
        let all_edges = state.storage.get_all_connections().unwrap_or_default();
        let mut seen_edges: HashSet<(String, String, String)> = HashSet::new();
        for e in all_edges {
            if !loaded_ids.contains(e.source_id.as_str())
                || !loaded_ids.contains(e.target_id.as_str())
            {
                continue;
            }
            if !seen_edges.insert((
                e.source_id.clone(),
                e.target_id.clone(),
                e.link_type.clone(),
            )) {
                continue;
            }
            let (src_lo, src_hi) = split_uid64(&e.source_id);
            let (dst_lo, dst_hi) = split_uid64(&e.target_id);
            edges_json.push(serde_json::json!({
                "source": e.source_id,
                "target": e.target_id,
                "sourceUidLo": src_lo,
                "sourceUidHi": src_hi,
                "targetUidLo": dst_lo,
                "targetUidHi": dst_hi,
                "weight": e.strength,
                "edgeType": e.link_type,
            }));
        }
    }

    let stops_raw = tokio::task::spawn_blocking(|| {
        crate::tools::precedent::execute_wide(
            Some(serde_json::json!({ "decision": "all", "limit": 100 })),
            100,
        )
    })
    .await
    .ok()
    .and_then(Result::ok);

    let (stop_items, stops_envelope) = if let Some(mut body) = stops_raw {
        attach_cinema_proof_frames(&mut body);
        let items = body
            .get("items")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        (items, body)
    } else {
        (Vec::new(), serde_json::json!({ "items": [], "total": 0 }))
    };

    let active_sessions = read_active_reflex_sessions(state.storage.data_dir());
    let contradictions = load_observatory_contradictions(&state).await;
    let review_mode = read_review_mode(&state);
    let pending_count = state.storage.count_pending_memory_prs().unwrap_or(0);

    Ok(Json(serde_json::json!({
        "nodes": nodes_json,
        "edges": edges_json,
        "nodeCount": nodes_json.len(),
        "edgeCount": edges_json.len(),
        "totalMemories": total_memories,
        "isStrata": is_strata,
        "headSeq": head_seq,
        "headFrameHash": head_frame_hash,
        "prevSegmentHash": prev_segment_hash,
        "meshDigest": mesh_digest,
        "clockMs": clock_ms,
        "checkpointCount": checkpoint_count,
        "proofHeader": proof_header,
        "strata": {
            "isStrata": is_strata,
            "headSeq": head_seq,
            "headFrameHash": head_frame_hash,
            "prevSegmentHash": prev_segment_hash,
            "meshDigest": mesh_digest,
            "clockMs": clock_ms,
            "checkpointCount": checkpoint_count,
            "proofHeader": proof_header,
        },
        "stops": stop_items,
        "operator": stops_envelope,
        "activeSessions": active_sessions,
        "contradictions": contradictions,
        "verifyCommands": {
            "commitProofCli": "vestige verify-proof --repo . --commit HEAD",
            "strataVerifyEndpoint": "/api/strata/verify",
        },
        "mode": review_mode.as_str(),
        "pendingCount": pending_count,
        "governance": {
            "mode": review_mode.as_str(),
            "pendingCount": pending_count,
        },
    })))
}
