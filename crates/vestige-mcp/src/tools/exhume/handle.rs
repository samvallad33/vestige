use super::{
    Arc, DEFAULT_TAG_LIMIT, DateTime, HANDLE_REQUIRED_DETAIL, HandleResolution, KnowledgeNode,
    Storage, Utc, Value, handle_required_payload, json, node_payload_with_detail,
    one_hop_neighbors,
};

pub(super) fn filter_resolution_scope(
    storage: &Storage,
    mut res: HandleResolution,
    scope: Option<&str>,
) -> HandleResolution {
    let Some(sc) = scope else {
        return res;
    };
    res.ids
        .retain(|id| storage.node_is_in_scope(id, sc).unwrap_or(false));
    res.candidates
        .retain(|(id, _)| storage.node_is_in_scope(id, sc).unwrap_or(false));
    if res.ids.is_empty() && res.candidates.len() == 1 {
        let (id, kind) = res.candidates.remove(0);
        res.kind = kind;
        res.ids.push(id);
    }
    res
}

pub(super) fn normalize_file_handle(raw: &str) -> String {
    let stripped = raw.strip_prefix("file:").unwrap_or(raw);
    let no_hash = stripped
        .replace('\\', "/")
        .trim_start_matches("./")
        .split('#')
        .next()
        .unwrap_or(stripped)
        .to_string();
    // Strip trailing :line or :start-end suffix (preserving Windows drive prefix like C:/).
    if let Some((head, tail)) = no_hash.rsplit_once(':')
        && !head.is_empty()
        && tail
            .chars()
            .all(|c| c.is_ascii_digit() || c == '-' || c == ':')
    {
        return head.to_string();
    }
    no_hash
}

#[derive(Clone, Copy)]
pub(super) struct ResolutionOptions<'a> {
    pub(super) limit: Option<usize>,
    pub(super) detail_level: Option<&'a str>,
    pub(super) offset: usize,
    pub(super) scope: Option<&'a str>,
    pub(super) valid_at: Option<DateTime<Utc>>,
}

#[allow(
    clippy::ref_option,
    reason = "callers hold Option<Value> from execute()"
)]
pub(super) fn handle_flow(
    storage: &Arc<Storage>,
    args: &Option<Value>,
) -> Option<Result<Value, String>> {
    let object = args.as_ref()?.as_object()?;
    let limit = object
        .get("limit")
        .and_then(Value::as_u64)
        .map(|n| usize::try_from(n).unwrap_or(usize::MAX).max(1));
    let detail_level = object
        .get("detail_level")
        .or_else(|| object.get("detailLevel"))
        .and_then(Value::as_str);
    let offset = object
        .get("offset")
        .and_then(Value::as_u64)
        .map_or(0, |n| usize::try_from(n).unwrap_or(usize::MAX));
    let include_cross_scope = object
        .get("includeCrossScope")
        .or_else(|| object.get("include_cross_scope"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let explicit_scope: Option<&str> = if include_cross_scope {
        None
    } else if let Some(raw_sc_val) = object.get("scope") {
        let Some(raw_sc) = raw_sc_val.as_str() else {
            return Some(Err("Invalid scope: expected a string".to_string()));
        };
        let trimmed = raw_sc.trim();
        if trimmed.is_empty() || trimmed.len() > 200 || trimmed.chars().any(char::is_control) {
            return Some(Err(
                "Invalid scope: expected a non-empty identifier of at most 200 visible characters"
                    .to_string(),
            ));
        }
        Some(trimmed)
    } else {
        None
    };
    let raw_valid_at = object
        .get("validAt")
        .or_else(|| object.get("valid_at"))
        .and_then(Value::as_str);
    let valid_at = match super::super::search_unified::parse_valid_at(raw_valid_at) {
        Ok(ts) => ts,
        Err(e) => return Some(Err(e)),
    };
    let opts = ResolutionOptions {
        limit,
        detail_level,
        offset,
        scope: explicit_scope,
        valid_at,
    };
    let resolve_scoped = |q: &str| {
        filter_resolution_scope(storage.as_ref(), storage.resolve_handle(q), explicit_scope)
    };

    if let Some(handles_arr) = object.get("handles").and_then(Value::as_array) {
        let mut results = Vec::new();
        let mut unresolved = Vec::new();
        let mut seen_ids = std::collections::HashSet::new();
        for raw_h in handles_arr.iter().filter_map(Value::as_str).take(16) {
            let h = raw_h.trim();
            if h.is_empty() {
                continue;
            }
            let mut query_h = h.to_string();
            let mut res = resolve_scoped(&query_h);
            if res.ids.is_empty()
                && res.candidates.is_empty()
                && !h.contains(':')
                && (h.contains('/') || h.contains('\\') || h.contains('.'))
            {
                let file_tag = format!("file:{}", normalize_file_handle(h));
                let fb = resolve_scoped(&file_tag);
                if !fb.ids.is_empty() || !fb.candidates.is_empty() {
                    query_h = file_tag;
                    res = fb;
                }
            }
            if res.ids.is_empty() && res.candidates.is_empty() {
                unresolved.push(h.to_string());
            } else {
                res.ids.retain(|id| seen_ids.insert(id.clone()));
                if !res.ids.is_empty() || !res.candidates.is_empty() {
                    results.push(handle_resolution_payload(storage, &query_h, res, opts));
                }
            }
        }
        return Some(Ok(json!({
            "mode": "batch_handles",
            "resolved_count": results.len(),
            "unresolved": unresolved,
            "results": results,
        })));
    }

    if object.get("recent").and_then(Value::as_bool) == Some(true) {
        let sc = explicit_scope.unwrap_or("user");
        let cap = opts.limit.unwrap_or(10).min(50);
        let nodes = match storage.get_all_nodes_in_scope(sc, 200, 0) {
            Ok(list) => list,
            Err(err) => return Some(Err(err.to_string())),
        };
        let scan_capped = nodes.len() >= 200;
        let check_ts = opts.valid_at.unwrap_or_else(Utc::now);
        let mut live: Vec<KnowledgeNode> = nodes
            .into_iter()
            .filter(|n| n.suppression_count == 0 && n.is_valid_at(check_ts))
            .collect();
        live.sort_by(|a, b| {
            b.stability
                .total_cmp(&a.stability)
                .then_with(|| b.updated_at.cmp(&a.updated_at))
        });
        let truncated = scan_capped || live.len() > cap;
        live.truncate(cap);
        let detail = opts.detail_level.unwrap_or("summary");
        let items: Vec<Value> = live
            .iter()
            .map(|n| node_payload_with_detail(n, detail))
            .collect();
        return Some(Ok(json!({
            "mode": "recent",
            "scope": sc,
            "count": items.len(),
            "truncated": truncated,
            "results": items,
        })));
    }

    if let Some(prefix) = object
        .get("tag_prefix")
        .or_else(|| object.get("tagPrefix"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let sc = explicit_scope.unwrap_or("user");
        let cap = opts.limit.unwrap_or(20).min(50);
        let prefix_lower = prefix.to_ascii_lowercase();
        let nodes = match storage.get_all_nodes_in_scope(sc, 400, 0) {
            Ok(list) => list,
            Err(err) => return Some(Err(err.to_string())),
        };
        let scan_capped = nodes.len() >= 400;
        let check_ts = opts.valid_at.unwrap_or_else(Utc::now);
        let mut matched: Vec<KnowledgeNode> = nodes
            .into_iter()
            .filter(|n| {
                n.suppression_count == 0
                    && n.is_valid_at(check_ts)
                    && n.tags
                        .iter()
                        .any(|t| t.to_ascii_lowercase().starts_with(&prefix_lower))
            })
            .collect();
        matched.sort_by(|a, b| {
            b.stability
                .total_cmp(&a.stability)
                .then_with(|| b.updated_at.cmp(&a.updated_at))
        });
        let truncated = scan_capped || matched.len() > cap;
        matched.truncate(cap);
        let detail = opts.detail_level.unwrap_or("summary");
        let items: Vec<Value> = matched
            .iter()
            .map(|n| node_payload_with_detail(n, detail))
            .collect();
        return Some(Ok(json!({
            "mode": "tag_prefix",
            "tag_prefix": prefix,
            "scope": sc,
            "count": items.len(),
            "truncated": truncated,
            "results": items,
        })));
    }

    if let Some(handle_val) = object.get("handle") {
        let handle = handle_val.as_str().map_or("", str::trim);
        if handle.is_empty() {
            let free_text = object
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or_default();
            return Some(Ok(handle_required_payload(
                storage,
                free_text,
                explicit_scope,
            )));
        }
        if handle.eq_ignore_ascii_case("vst:focusing") {
            return Some(
                crate::cognitive_kernel::build_focusing_inventory(
                    storage.as_ref(),
                    explicit_scope,
                    5,
                )
                .map(|inv| {
                    json!({
                        "handle": "vst:focusing",
                        "kind": "virtual_focusing",
                        "status": "resolved",
                        "focusing": inv,
                    })
                }),
            );
        }
        let mut resolved_handle = handle.to_string();
        let mut resolution = resolve_scoped(&resolved_handle);
        if resolution.ids.is_empty()
            && resolution.candidates.is_empty()
            && !handle.contains(':')
            && !handle.chars().any(char::is_whitespace)
            && (handle.contains('/') || handle.contains('\\') || handle.contains('.'))
        {
            let file_tag = format!("file:{}", normalize_file_handle(handle));
            let fallback = resolve_scoped(&file_tag);
            if !fallback.ids.is_empty() || !fallback.candidates.is_empty() {
                resolved_handle = file_tag;
                resolution = fallback;
            }
        }
        return Some(Ok(handle_resolution_payload(
            storage,
            &resolved_handle,
            resolution,
            opts,
        )));
    }

    if let Some(id) = object.get("id").and_then(Value::as_str).map(str::trim)
        && !id.is_empty()
    {
        return Some(Ok(handle_resolution_payload(
            storage,
            id,
            resolve_scoped(id),
            opts,
        )));
    }
    if let Some(raw_file) = object.get("file").and_then(Value::as_str).map(str::trim)
        && !raw_file.is_empty()
    {
        let norm = normalize_file_handle(raw_file);
        let file_handle = format!("file:{norm}");
        let mut resolved_handle = file_handle;
        let mut resolution = resolve_scoped(&resolved_handle);
        if resolution.ids.is_empty() && resolution.candidates.is_empty() {
            let raw_res = resolve_scoped(&norm);
            if !raw_res.ids.is_empty() || !raw_res.candidates.is_empty() {
                resolved_handle = norm;
                resolution = raw_res;
            }
        }
        return Some(Ok(handle_resolution_payload(
            storage,
            &resolved_handle,
            resolution,
            opts,
        )));
    }
    let query = object
        .get("query")
        .and_then(Value::as_str)
        .map_or("", str::trim);
    if query.is_empty() || !crate::strata_memory::is_strata_backend(storage.as_ref()) {
        return None;
    }
    let resolution = resolve_scoped(query);
    if resolution.ids.is_empty() && resolution.candidates.is_empty() {
        Some(Ok(handle_required_payload(storage, query, explicit_scope)))
    } else {
        Some(Ok(handle_resolution_payload(
            storage, query, resolution, opts,
        )))
    }
}

pub(super) fn handle_resolution_payload(
    storage: &Arc<Storage>,
    handle: &str,
    resolution: HandleResolution,
    opts: ResolutionOptions<'_>,
) -> Value {
    let single = resolution.ids.len() == 1;
    let detail_level = opts
        .detail_level
        .unwrap_or(if single { "full" } else { "summary" });
    let limit = opts
        .limit
        .or_else(|| (!single).then_some(DEFAULT_TAG_LIMIT));
    if !resolution.ids.is_empty() {
        let mut indexed_nodes: Vec<(String, KnowledgeNode)> = resolution
            .ids
            .iter()
            .filter_map(|id| {
                storage
                    .get_node(id)
                    .ok()
                    .flatten()
                    .filter(|n| {
                        opts.valid_at.is_none_or(|ts| {
                            n.valid_from.is_none_or(|t| t <= ts)
                                && n.valid_until.is_none_or(|t| t > ts)
                        })
                    })
                    .map(|node| (id.clone(), node))
            })
            .collect();
        let total_nodes = indexed_nodes.len();
        if indexed_nodes.len() > 1 {
            let salience = super::super::memory_packet::scores(storage.as_ref());
            indexed_nodes.sort_by(|(_, a), (_, b)| {
                b.is_currently_valid()
                    .cmp(&a.is_currently_valid())
                    .then_with(|| super::super::memory_packet::compare(a, b, &salience))
            });
            if handle.starts_with("file:") {
                let newest =
                    super::super::lessons::newest(indexed_nodes.iter().map(|(_, node)| node));
                indexed_nodes.sort_by_key(|(id, _)| {
                    newest.iter().position(|n| n == id).unwrap_or(usize::MAX)
                });
            }
        }
        if opts.offset > 0 {
            indexed_nodes.drain(..opts.offset.min(indexed_nodes.len()));
        }
        if let Some(l) = limit {
            indexed_nodes.truncate(l);
        }
        let active_ids: Vec<String> = indexed_nodes.iter().map(|(id, _)| id.clone()).collect();
        let raw_nodes: Vec<KnowledgeNode> = indexed_nodes.into_iter().map(|(_, n)| n).collect();
        let tier = super::super::wire_codec::DetailTier::parse(opts.detail_level);
        let compact = super::super::wire_codec::build_compact_recall_packet(
            &raw_nodes,
            tier,
            None,
            &std::collections::BTreeSet::new(),
        );
        let nodes: Vec<Value> = raw_nodes
            .into_iter()
            .map(|n| node_payload_with_detail(&n, detail_level))
            .collect();
        let neighbors = one_hop_neighbors(storage, &active_ids, detail_level, opts.scope);
        let mut out = json!({
            "handle": handle,
            "kind": resolution.kind.as_str(),
            "exact": resolution.exact,
            "etag": compact.etag,
            "toon": compact.toon,
            "nodes": nodes,
            "neighbors": neighbors,
        });
        if let Some(obj) = out.as_object_mut() {
            if nodes.len() < total_nodes {
                obj.insert("totalNodes".to_string(), json!(total_nodes));
                let shown_through = opts.offset + nodes.len();
                if shown_through < total_nodes {
                    obj.insert(
                        "next".to_string(),
                        json!({
                            "handle": handle,
                            "offset": shown_through,
                            "limit": limit,
                            "detail_level": detail_level,
                        }),
                    );
                }
            }
            if !single && detail_level == "summary" {
                obj.insert("detailLevel".to_string(), json!("summary"));
            }
        }
        return out;
    }
    if !resolution.candidates.is_empty() {
        let cands: Vec<Value> = resolution
            .candidates
            .iter()
            .map(|(id, kind)| json!({"id": id, "kind": kind.as_str()}))
            .collect();
        return json!({
            "error": "ambiguous",
            "detail": format!(
                "handle prefix matched {} record(s); pass a longer prefix or the full id",
                resolution.candidates.len()
            ),
            "handle": handle,
            "kind": resolution.kind.as_str(),
            "candidates": cands,
            "discovered_handles": cands,
        });
    }
    if let Some(detail) = resolution.handle_required {
        return json!({
            "error": "handle_required",
            "detail": detail,
            "candidates": [],
            "discovered_handles": [],
        });
    }
    if !handle.trim().is_empty() {
        return json!({
            "error": "not_found",
            "detail": format!("no memory matched handle '{handle}'"),
            "handle": handle,
            "candidates": [],
            "discovered_handles": [],
        });
    }
    json!({
        "error": "handle_required",
        "detail": HANDLE_REQUIRED_DETAIL.to_string(),
        "candidates": [],
        "discovered_handles": [],
    })
}
