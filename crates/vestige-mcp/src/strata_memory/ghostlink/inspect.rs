use super::{
    BTreeMap, CompositionRecord, EXPLORE_MAX_HOPS, LEGACY_INFERRED, Lens, PartnerTally, PoolFilter,
    ProposeRequest, Storage, Value, i64_to_f64, json, memory, newest_first, node_type_of,
    path_json, preview, propose_bridge, record_json, retrievable,
};

pub fn inspect(
    storage: &Storage,
    view: &str,
    event_id: Option<&str>,
    memory_id: Option<&str>,
    limit: usize,
) -> Result<Value, String> {
    let memory = memory(storage)?;
    let store = memory.lock();
    let snapshot = store.ghost_snapshot(PoolFilter::default());
    let records = snapshot.records();
    match view {
        "recent" => {
            let mut all: Vec<&CompositionRecord> = records.iter().collect();
            newest_first(&mut all);
            let events: Vec<Value> = all
                .iter()
                .take(limit)
                .map(|r| record_json(&store, r))
                .collect();
            Ok(json!({ "view": "recent", "events": events, "headSeq": snapshot.head_seq() }))
        }
        "get" => {
            let id = event_id
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .ok_or("event_id (a composition record id) is required for inspect view 'get'")?;
            let record = records
                .iter()
                .find(|r| r.id == id)
                .ok_or_else(|| format!("composition record not found: {id}"))?;
            let members: Vec<Value> = [&record.first_id, &record.second_id]
                .iter()
                .map(|member| {
                    let node = store.node_record(member).filter(|r| retrievable(r));
                    json!({
                        "memoryId": member,
                        "live": node.is_some(),
                        "nodeType": node.as_ref().map(|r| r.node_type.clone()),
                        "scope": node.as_ref().map(|r| r.scope.clone()),
                        "preview": node.as_ref().map(|r| preview(&r.content)),
                        "edge": "derived_from",
                    })
                })
                .collect();
            Ok(json!({
                "view": "get",
                "event": record_json(&store, record),
                "members": members,
                "outcomes": record.outcome_type.iter().map(|o| json!({ "outcomeType": o })).collect::<Vec<_>>(),
                "headSeq": snapshot.head_seq(),
            }))
        }
        "memory" | "neighbors" => {
            let id = memory_id
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .ok_or_else(|| format!("memory_id is required for inspect view '{view}'"))?;
            let mut involving: Vec<&CompositionRecord> = records
                .iter()
                .filter(|r| r.first_id == id || r.second_id == id)
                .collect();
            newest_first(&mut involving);
            if view == "memory" {
                let events: Vec<Value> = involving
                    .iter()
                    .take(limit)
                    .map(|r| record_json(&store, r))
                    .collect();
                return Ok(json!({
                    "view": "memory",
                    "memoryId": id,
                    "events": events,
                    "headSeq": snapshot.head_seq(),
                }));
            }
            let mut by_partner: BTreeMap<String, PartnerTally> = BTreeMap::new();
            for record in involving.iter().filter(|r| r.complete) {
                let partner = if record.first_id == id {
                    &record.second_id
                } else {
                    &record.first_id
                };
                let entry = by_partner
                    .entry(partner.clone())
                    .or_insert_with(|| (0, Vec::new(), record.id.clone()));
                entry.0 += 1;
                if let Some(outcome) = &record.outcome_type
                    && !entry.1.contains(outcome)
                {
                    entry.1.push(outcome.clone());
                }
            }
            let mut neighbors: Vec<(String, PartnerTally)> = by_partner.into_iter().collect();
            neighbors.sort_by(|a, b| b.1.0.cmp(&a.1.0).then_with(|| a.0.cmp(&b.0)));
            let neighbors: Vec<Value> = neighbors
                .into_iter()
                .take(limit)
                .map(|(partner, (count, mut outcomes, latest))| {
                    outcomes.sort();
                    json!({
                        "memoryId": partner,
                        "composedCount": count,
                        "outcomes": outcomes,
                        "latestRecordId": latest,
                        "nodeType": node_type_of(&store, &partner),
                    })
                })
                .collect();
            Ok(json!({
                "view": "neighbors",
                "memoryId": id,
                "neighbors": neighbors,
                "headSeq": snapshot.head_seq(),
            }))
        }
        other => Err(format!(
            "Invalid view '{other}' for mode 'inspect'. Allowed: recent, get, memory, neighbors."
        )),
    }
}

pub fn bounty(storage: &Storage, request: &ProposeRequest) -> Result<Value, String> {
    let memory = memory(storage)?;
    let (lanes, head) = {
        let store = memory.lock();
        let snapshot = store.ghost_snapshot(PoolFilter::default());
        let mut records: Vec<&CompositionRecord> = snapshot
            .records()
            .iter()
            .filter(|r| {
                r.complete
                    && request.scope.as_deref().is_none_or(|s| r.scope == s)
                    && (request.tags.is_empty()
                        || [&r.first_id, &r.second_id].iter().any(|m| {
                            store
                                .node_record(m)
                                .is_some_and(|n| n.tags.iter().any(|t| request.tags.contains(t)))
                        }))
            })
            .collect();
        newest_first(&mut records);
        let lane = |keep: fn(&str) -> bool| -> Vec<Value> {
            records
                .iter()
                .filter(|r| r.outcome_type.as_deref().is_some_and(keep))
                .take(request.limit)
                .map(|r| record_json(&store, r))
                .collect()
        };
        let already: Vec<Value> = records
            .iter()
            .take(request.limit)
            .map(|r| record_json(&store, r))
            .collect();
        let closed = lane(|o| {
            matches!(
                o,
                "dead_end"
                    | "rejected"
                    | "bad_severity"
                    | "closed_by_scope"
                    | "closed_by_duplicate"
                    | "closed_by_false_assumption"
                    | "closed_by_user"
                    | "expired_lane"
            )
        });
        let duplicate = lane(|o| matches!(o, "duplicate_risk" | "closed_by_duplicate"));
        let needs_poc = lane(|o| o == "needs_poc");
        ((already, closed, duplicate, needs_poc), snapshot.head_seq())
    };
    let never = propose_bridge(
        &memory,
        &ProposeRequest {
            lens: Lens::Bridge,
            ..request.clone()
        },
    );
    let never_lanes = never
        .get("candidates")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let top: Vec<Value> = never_lanes.iter().take(3).cloned().collect();
    let (already, closed, duplicate, needs_poc) = lanes;
    Ok(json!({
        "mode": "bounty",
        "alreadyComposedLanes": already,
        "neverComposedLanes": never_lanes,
        "closedDoors": closed,
        "duplicateRiskLanes": duplicate,
        "needsPocLanes": needs_poc,
        "topWeirdCombinations": top,
        "admission": never.get("admission").cloned().unwrap_or(Value::Null),
        "headSeq": head,
        "guardrails": [
            "never-composed lane is not a finding",
            "composition score is not severity",
            "submit/reportable still needs source refs, scope fit, and PoC evidence"
        ],
    }))
}

pub fn explore(
    storage: &Storage,
    kind: &str,
    from: &str,
    to: Option<&str>,
    limit: usize,
) -> Result<Value, String> {
    let memory = memory(storage)?;
    let store = memory.lock();
    let from = from.trim();
    let live = |id: &str| store.node_record(id).is_some_and(retrievable);
    let snapshot = store.ghost_snapshot(PoolFilter::default());
    let describe = |id: &str| -> Value {
        match store.node_record(id).filter(|r| retrievable(r)) {
            Some(r) => {
                json!({ "memory_id": id, "nodeType": &r.node_type, "memory_preview": preview(&r.content) })
            }
            None => json!({ "memory_id": id, "nodeType": Value::Null, "artifact": true }),
        }
    };
    let edge_strength = |src: &str, dst: &str, edge_kind: &str| -> f64 {
        let milli = snapshot
            .recorded_strengths(src)
            .get(&(dst.to_string(), edge_kind.to_string()))
            .copied()
            .unwrap_or(1000);
        i64_to_f64(milli) / 1000.0
    };
    let basis = "recorded typed vocabulary edges only (legacy_inferred excluded); shortest paths break ties by id";
    match kind {
        "chain" => {
            let to = to
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .ok_or("'to' is required for chain")?;
            let path = (live(from) && live(to))
                .then(|| snapshot.recorded_path(from, to, EXPLORE_MAX_HOPS))
                .flatten();
            if let Some(path) = path {
                let strengths: Vec<f64> = path
                    .iter()
                    .map(|s| edge_strength(&s.from, &s.to, &s.kind))
                    .collect();
                let confidence = if strengths.is_empty() {
                    1.0
                } else {
                    let count = u32::try_from(strengths.len()).unwrap_or(u32::MAX);
                    strengths
                        .iter()
                        .product::<f64>()
                        .powf(1.0 / f64::from(count))
                };
                let mut origin = describe(from);
                if let Some(obj) = origin.as_object_mut() {
                    obj.insert("connection_type".to_string(), json!("origin"));
                    obj.insert("reversed".to_string(), json!(false));
                    obj.insert("connection_strength".to_string(), json!(1.0));
                    obj.insert("reasoning".to_string(), json!("origin of the chain"));
                }
                let steps: Vec<Value> = std::iter::once(origin)
                    .chain(path.iter().zip(&strengths).map(|(step, strength)| {
                        let mut item = describe(&step.to);
                        if let Some(obj) = item.as_object_mut() {
                            obj.insert("connection_type".to_string(), json!(step.kind));
                            obj.insert("reversed".to_string(), json!(step.reversed));
                            obj.insert("connection_strength".to_string(), json!(strength));
                            let why = if step.reversed {
                                format!("recorded {} edge, walked from its target", step.kind)
                            } else {
                                format!("recorded {} edge", step.kind)
                            };
                            obj.insert("reasoning".to_string(), json!(why));
                        }
                        item
                    }))
                    .collect();
                Ok(json!({
                    "action": "chain",
                    "from": from,
                    "to": to,
                    "steps": steps,
                    "path": path_json(&path),
                    "total_hops": path.len(),
                    "confidence": confidence,
                    "basis": basis,
                    "headSeq": snapshot.head_seq(),
                }))
            } else {
                let reason = if !live(from) {
                    format!("'from' {from} is not a live memory")
                } else if live(to) {
                    format!(
                        "no recorded typed path within {EXPLORE_MAX_HOPS} hops between these memories"
                    )
                } else {
                    format!("'to' {to} is not a live memory")
                };
                Ok(json!({
                    "action": "chain",
                    "from": from,
                    "to": to,
                    "steps": [],
                    "message": "No chain found between these memories",
                    "reason": reason,
                    "basis": basis,
                    "headSeq": snapshot.head_seq(),
                }))
            }
        }
        "associations" => {
            let (typed, legacy) = if live(from) {
                let legacy = snapshot
                    .recorded_neighbors(from, true)
                    .iter()
                    .filter(|(_, k, _)| k == LEGACY_INFERRED)
                    .count();
                (snapshot.recorded_neighbors(from, false), legacy)
            } else {
                (Vec::new(), 0)
            };
            let associations: Vec<Value> = typed
                .iter()
                .take(limit)
                .map(|(neighbor, kind, forward)| {
                    let mut item = describe(neighbor);
                    if let Some(obj) = item.as_object_mut() {
                        obj.insert(
                            "strength".to_string(),
                            json!(edge_strength(from, neighbor, kind)),
                        );
                        obj.insert("link_type".to_string(), json!(kind));
                        obj.insert(
                            "direction".to_string(),
                            json!(if *forward { "outgoing" } else { "incoming" }),
                        );
                        obj.insert("source".to_string(), json!("recorded_edge"));
                    }
                    item
                })
                .collect();
            Ok(json!({
                "action": "associations",
                "from": from,
                "associations": associations,
                "count": associations.len(),
                "legacyInferredExcluded": legacy,
                "basis": basis,
                "headSeq": snapshot.head_seq(),
            }))
        }
        "bridges" => {
            let to = to
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .ok_or("'to' is required for bridges")?;
            let bridges = if live(from) && live(to) {
                snapshot.recorded_bridges(from, to, EXPLORE_MAX_HOPS)
            } else {
                Vec::new()
            };
            let details: Vec<Value> = bridges
                .iter()
                .take(limit)
                .map(|(id, hops)| {
                    let mut item = describe(id);
                    if let Some(obj) = item.as_object_mut() {
                        obj.insert("hopsFromSource".to_string(), json!(hops));
                    }
                    item
                })
                .collect();
            let ids: Vec<&str> = bridges
                .iter()
                .take(limit)
                .map(|(id, _)| id.as_str())
                .collect();
            Ok(json!({
                "action": "bridges",
                "from": from,
                "to": to,
                "bridges": ids,
                "bridgeDetails": details,
                "count": ids.len(),
                "basis": basis,
                "headSeq": snapshot.head_seq(),
            }))
        }
        other => Err(format!(
            "Invalid kind '{other}' for mode 'explore'. Allowed: chain, associations, bridges."
        )),
    }
}
