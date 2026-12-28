use super::{
    BridgeCandidate, BridgeReport, CLAIM_BOUNDARY, DivergentEval, GhostSnapshot, HashMap,
    JUXTAPOSITION_NOTE, Lane, MEASURED_MEMBER_CAP, NEVER_USES, NeverComposedCandidate, PoolFilter,
    ProposeRequest, ScoredBridge, StrataMemory, StrataStore, Value, W_CLOSED_BY, W_DERIVED_FROM,
    W_TOUCHED_ARTIFACT, W_TOUCHED_ASSOCIATION, composition_novelty, composition_trust, filter_of,
    json, kinds_arrow, node_type_of, outcome_score_adjustment, outcome_signal, path_json, plural,
    preview, retrievability_at_of, short_id, strata_bridge_score,
};

pub(super) fn rank_bridges(
    store: &StrataStore,
    snapshot: &GhostSnapshot<'_>,
    limit: usize,
    per_memory: usize,
) -> (BridgeReport, usize, Vec<ScoredBridge>) {
    let clock = store.head_clock_ms();
    let retention_of = |id: &str| retrievability_at_of(store, id, clock);
    let mut retention: HashMap<String, f64> = HashMap::new();
    let mut outcomes: HashMap<String, Vec<String>> = HashMap::new();
    let (report, admitted) =
        snapshot.bridge_ranked(limit, per_memory, |first, second, _, strength| {
            let mut member = |id: &str| {
                if !retention.contains_key(id) {
                    retention.insert(id.to_string(), retention_of(id));
                    outcomes.insert(id.to_string(), snapshot.prior_outcomes(id, id));
                }
                retention.get(id).copied().unwrap_or(0.0)
            };
            let trust = composition_trust(member(first), member(second));
            let novelty =
                composition_novelty(snapshot.weave_degree(first), snapshot.weave_degree(second));
            let adjustment = if outcomes.get(first).is_none_or(Vec::is_empty)
                && outcomes.get(second).is_none_or(Vec::is_empty)
            {
                0.0
            } else {
                outcome_score_adjustment(&snapshot.prior_outcomes(first, second))
            };
            strata_bridge_score(strength, novelty, trust, adjustment)
        });
    let scored = report
        .candidates
        .iter()
        .cloned()
        .map(|candidate| {
            let novelty = composition_novelty(
                snapshot.weave_degree(&candidate.first_id),
                snapshot.weave_degree(&candidate.second_id),
            );
            let trust = composition_trust(
                retention_of(&candidate.first_id),
                retention_of(&candidate.second_id),
            );
            let prior_outcomes = snapshot.prior_outcomes(&candidate.first_id, &candidate.second_id);
            let adjustment = outcome_score_adjustment(&prior_outcomes);
            let strength = snapshot.path_evidence(&candidate.path);
            ScoredBridge {
                score: strata_bridge_score(strength, novelty, trust, adjustment),
                candidate,
                strength,
                novelty,
                trust,
                adjustment,
                prior_outcomes,
            }
        })
        .collect();
    (report, admitted, scored)
}

pub(super) fn bridge_question(store: &StrataStore, c: &BridgeCandidate) -> String {
    format!(
        "{} {} reaches {} {} through {}, but they were never composed. What does the first establish about the second along this path? State one testable claim and the observation that would falsify it, then weave the outcome.",
        node_type_of(store, &c.first_id),
        short_id(&c.first_id),
        node_type_of(store, &c.second_id),
        short_id(&c.second_id),
        kinds_arrow(&c.path),
    )
}

pub(super) fn bridge_reason(hops: u32) -> String {
    format!(
        "Connected by {} but never composed",
        plural(hops, "typed-edge hop", "typed-edge hops")
    )
}

pub(super) fn content_preview(store: &StrataStore, id: &str) -> String {
    store
        .node_record(id)
        .map_or_else(String::new, |r| preview(&r.content))
}

pub(in crate::strata_memory) fn bridge_trait_candidates(
    memory: &StrataMemory,
    scope: Option<&str>,
    tags: Option<&[String]>,
    limit: usize,
) -> Vec<NeverComposedCandidate> {
    let store = memory.lock();
    let snapshot = store.ghost_snapshot(PoolFilter {
        scope: scope.map(str::to_string),
        tags: tags.map_or_default(<[String]>::to_vec),
    });
    let (_, _, scored) = rank_bridges(&store, &snapshot, limit, usize::MAX);
    scored
        .into_iter()
        .map(|item| {
            let first = store.node_record(&item.candidate.first_id);
            let second = store.node_record(&item.candidate.second_id);
            NeverComposedCandidate {
                first_id: item.candidate.first_id.clone(),
                second_id: item.candidate.second_id.clone(),
                score: item.score,
                novelty_score: item.novelty,
                bridge_score: item.strength,
                trust_score: item.trust,
                outcome_score_adjustment: item.adjustment,
                shared_tags: Vec::new(),
                boundary_tags: Vec::new(),
                shared_terms: Vec::new(),
                outcome_signal: outcome_signal(&item.prior_outcomes),
                prior_outcomes: item.prior_outcomes,
                first_node_type: first.as_ref().map_or_default(|r| r.node_type.clone()),
                second_node_type: second.as_ref().map_or_default(|r| r.node_type.clone()),
                first_preview: first.as_ref().map_or_default(|r| preview(&r.content)),
                second_preview: second.as_ref().map_or_default(|r| preview(&r.content)),
                reason: bridge_reason(item.candidate.hops),
                composition_question: bridge_question(&store, &item.candidate),
            }
        })
        .collect()
}

pub(super) fn per_memory_json(per_memory: usize) -> Value {
    if per_memory == usize::MAX {
        json!({ "max": Value::Null, "rule": "uncapped" })
    } else {
        json!({
            "max": per_memory,
            "rule": "each memory takes at most this many pairs on a page, best first; bridge pairs over the cap only fill room the capped picks leave, divergent pairs over it wait for a later page",
        })
    }
}

pub(super) fn pool_json(request: &ProposeRequest, size: usize) -> Value {
    json!({
        "size": size,
        "scope": request.scope,
        "includeCrossScope": request.scope.is_none(),
        "tags": request.tags,
        "excludes": "retired (suppressed, undone, superseded) memories and composition records",
    })
}

pub(super) fn propose_bridge(memory: &StrataMemory, request: &ProposeRequest) -> Value {
    let store = memory.lock();
    let snapshot = store.ghost_snapshot(filter_of(request));
    let (report, admitted, scored) =
        rank_bridges(&store, &snapshot, request.limit, request.per_memory);
    let head = report.head_seq;
    let (pool_size, with_edges, touching, woven) = (
        report.pool_size,
        report.pool_nodes_with_admitting_edges,
        report.admitting_edges_touching_pool,
        report.woven_pairs_excluded,
    );
    let candidates: Vec<Value> = scored
        .iter()
        .map(|item| {
            let c = &item.candidate;
            json!({
                "firstId": c.first_id,
                "secondId": c.second_id,
                "lens": "bridge",
                "score": item.score,
                "noveltyScore": item.novelty,
                "bridgeScore": item.strength,
                "proofStrength": item.strength,
                "trustScore": item.trust,
                "outcomeScoreAdjustment": item.adjustment,
                "sharedTags": [],
                "boundaryTags": [],
                "sharedTerms": [],
                "priorOutcomes": item.prior_outcomes,
                "outcomeSignal": outcome_signal(&item.prior_outcomes),
                "firstNodeType": node_type_of(&store, &c.first_id),
                "secondNodeType": node_type_of(&store, &c.second_id),
                "firstPreview": content_preview(&store, &c.first_id),
                "secondPreview": content_preview(&store, &c.second_id),
                "hops": c.hops,
                "reason": bridge_reason(c.hops),
                "compositionQuestion": bridge_question(&store, c),
                "proof": {
                    "lens": "bridge",
                    "headSeq": head,
                    "hops": c.hops,
                    "path": path_json(&c.path),
                    "strength": item.strength,
                    "neverWoven": true,
                },
            })
        })
        .collect();
    let mut admission = json!({
        "lens": "bridge",
        "admits": "pool pairs that reach each other within 3 undirected hops over recorded touched / derived_from / closed_by edges and were never woven",
        "scoring": format!(
            "1.5 + 3*proofStrength + 1.5*novelty + trust + outcomeAdjustment; proofStrength = product of step weights (closed_by {W_CLOSED_BY}, derived_from {W_DERIVED_FROM}, touched with a file or symbol {W_TOUCHED_ARTIFACT}, touched between two memories (auto-connect) {W_TOUCHED_ASSOCIATION}) x 1/log2(2 + extra degree) at every intermediate node x the endpoints' geometric-mean hub damping / hops, read off the proof path (the strongest shortest path); novelty = mean(1/(1+weaveDegree)), trust = mean FSRS retention"
        ),
        "perMemoryCap": per_memory_json(request.per_memory),
        "pool": pool_json(request, pool_size),
        "poolNodesWithAdmittingEdges": with_edges,
        "admittingEdgesTouchingPool": touching,
        "admittedPairs": admitted,
        "wovenPairsExcluded": woven,
        "headSeq": head,
        "neverUses": NEVER_USES,
    });
    if candidates.is_empty()
        && let Some(obj) = admission.as_object_mut()
    {
        let why = if pool_size < 2 {
            "the pool has fewer than two live memories for this scope and tag filter"
        } else if with_edges == 0 {
            "no pool memory has a recorded touched, derived_from or closed_by edge; record typed edges or weave compositions, or ask lens='divergent' for pairs no recorded edge joins"
        } else if woven > 0 && admitted == 0 {
            "every pair within 3 typed hops is already woven"
        } else {
            "no two pool memories are within 3 recorded typed-edge hops"
        };
        obj.insert("emptyBecause".to_string(), json!(why));
    }
    json!({
        "mode": "propose",
        "lens": "bridge",
        "candidates": candidates,
        "scope": request.scope,
        "includeCrossScope": request.scope.is_none(),
        "headSeq": head,
        "admission": admission,
        "evidenceStatus": "hypothesis",
        "globalNoveltyVerified": false,
        "claimBoundary": CLAIM_BOUNDARY,
    })
}

pub(super) fn path_min_json(eval: &DivergentEval) -> Value {
    eval.path_min
        .map_or_else(|| json!("beyond_6"), |hops| json!(hops))
}

pub(super) fn nearest_path(eval: &DivergentEval) -> String {
    eval.path_min.map_or_else(
        || "none within 6 hops".to_string(),
        |hops| {
            format!(
                "{} via {}",
                plural(hops, "hop", "hops"),
                kinds_arrow(&eval.path)
            )
        },
    )
}

pub(super) fn divergent_json(
    store: &StrataStore,
    head: u64,
    as_of_ms: i64,
    eval: &DivergentEval,
) -> Value {
    let (first, second) = (&eval.first_id, &eval.second_id);
    let first_record = store.node_record(first);
    let second_record = store.node_record(second);
    let (first_type, second_type) = (node_type_of(store, first), node_type_of(store, second));
    let reason = match (eval.lane, eval.divergence) {
        (Lane::Measured, Some(divergence)) => format!(
            "No recorded relation joins them; Path_min {} over every recorded edge, typed divergence {divergence:.2}",
            eval.path_min.map_or_else(|| "beyond 6".to_string(), |hops| hops.to_string())
        ),
        _ => "No recorded relation joins them and a member has no typed profile: a forced juxtaposition, not a finding".to_string(),
    };
    let question = format!(
        "No recorded relation connects {first_type} {} and {second_type} {} (verified at log seq {head}; nearest path: {}). Force a composition: name the mechanism that would connect them, one prediction it makes, and the observation that would kill it. If no mechanism survives, weave dead_end.",
        short_id(first),
        short_id(second),
        nearest_path(eval),
    );
    let mut proof = json!({
        "lens": "divergent",
        "headSeq": head,
        "noEdgeVerified": true,
        "neverWoven": true,
        "pathMin": path_min_json(eval),
        "pathVia": eval.path_via.as_str(),
        "divergenceMeasured": eval.lane == Lane::Measured,
        "typedNeighborCounts": eval.typed_neighbor_counts,
        "sharedTypedNeighbors": eval.shared_typed_neighbors,
    });
    if eval.path_min.is_some()
        && let Some(obj) = proof.as_object_mut()
    {
        obj.insert("path".to_string(), json!(path_json(&eval.path)));
    }
    json!({
        "firstId": first,
        "secondId": second,
        "lens": "divergent",
        "lane": eval.lane.as_str(),
        "score": eval.score,
        "scoreBasis": if eval.lane == Lane::Measured { "min(pathMin, 7) x (1 - typedOverlap)" } else { "unmeasured" },
        "pathMin": path_min_json(eval),
        "divergence": eval.divergence,
        "firstNodeType": first_type,
        "secondNodeType": second_type,
        "firstScope": first_record.as_ref().map_or_default(|r| r.scope.clone()),
        "secondScope": second_record.as_ref().map_or_default(|r| r.scope.clone()),
        "firstRetention": retrievability_at_of(store, first, as_of_ms),
        "secondRetention": retrievability_at_of(store, second, as_of_ms),
        "firstPreview": first_record.as_ref().map_or_default(|r| preview(&r.content)),
        "secondPreview": second_record.as_ref().map_or_default(|r| preview(&r.content)),
        "sharedTags": [],
        "boundaryTags": [],
        "sharedTerms": [],
        "reason": reason,
        "compositionQuestion": question,
        "proof": proof,
    })
}

pub(super) fn propose_divergent(
    memory: &StrataMemory,
    request: &ProposeRequest,
) -> Result<Value, String> {
    let store = memory.lock();
    let snapshot = store
        .ghost_snapshot(filter_of(request))
        .with_rotating_window();
    let page = snapshot
        .divergent_page_with(request.cursor.as_deref(), request.limit, request.per_memory)
        .map_err(|err| err.to_string())?;
    let (head, as_of) = (page.head_seq, page.retention_as_of_ms);
    let candidates: Vec<Value> = page
        .measured
        .iter()
        .chain(page.juxtaposition.iter())
        .map(|eval| divergent_json(&store, head, as_of, eval))
        .collect();
    let s = &page.summary;
    let mut admission = json!({
        "lens": "divergent",
        "admits": "pool pairs joined by no recorded edge of any kind in either direction (typed, legacy_inferred, anchored_to, anything) and never woven",
        "pathMin": "shortest undirected path over every recorded edge, radius 6; beyond it counts as 7",
        "divergence": "1 - |Nt(a) & Nt(b)| / sqrt(|Nt(a)| * |Nt(b)|), Nt = neighbor ids over touched / derived_from / closed_by edges",
        "lanes": "measured (both typed profiles exist): score = min(pathMin, 7) x divergence, best first, ties to the pair whose weaker side has more typed neighbors (min(|Nt(a)|, |Nt(b)|)), then ids. juxtaposition (a profile is empty): no score; a deterministic spread sampler picks pairs, preferring pairs beyond the radius",
        "measuredWindow": format!(
            "every typed member is measured: up to {MEASURED_MEMBER_CAP} members per window, in blocks seeded by the log head; the lane walks every block pair across pages (window {} of {} on this page)",
            s.measured_window_index + 1,
            s.measured_windows
        ),
        "perMemoryCap": per_memory_json(request.per_memory),
        "legacyEdges": "legacy_inferred edges only shorten pathMin: they can dampen a score or remove the one pair they join, never add a candidate or raise a score",
        "pool": pool_json(request, s.pool_size),
        "eligiblePairs": s.eligible_pairs,
        "headSeq": head,
        "neverUses": NEVER_USES,
    });
    if candidates.is_empty()
        && let Some(obj) = admission.as_object_mut()
    {
        let why = if s.pool_size < 2 {
            "the pool has fewer than two live memories for this scope and tag filter"
        } else if s.eligible_pairs == 0 {
            "every pool pair is already joined by a recorded edge or woven"
        } else {
            "this cursor has walked the whole schedule; omit it to start again"
        };
        obj.insert("emptyBecause".to_string(), json!(why));
    }
    Ok(json!({
        "mode": "propose",
        "lens": "divergent",
        "candidates": candidates,
        "laneCounts": { "measured": page.measured.len(), "juxtaposition": page.juxtaposition.len() },
        "eligiblePairs": {
            "total": s.eligible_pairs,
            "measured": s.measured_eligible_pairs,
            "juxtaposition": s.juxtaposition_eligible_pairs,
        },
        "juxtapositionNote": JUXTAPOSITION_NOTE,
        "summary": {
            "poolSize": s.pool_size,
            "nodesWithTypedProfile": s.nodes_with_typed_profile,
            "isolatedNodes": s.isolated_nodes,
            "legacyEdgesInPool": s.legacy_edges_in_pool,
            "legacyOnlyPairsInPool": s.legacy_only_pairs_in_pool,
            "typedEdgesInPool": s.typed_edges_in_pool,
            "measuredMembersEvaluated": s.measured_members_evaluated,
            "measuredMembersBeyondCap": s.measured_members_beyond_cap,
            "measuredWindows": s.measured_windows,
            "measuredWindowIndex": s.measured_window_index,
            "positionsScanned": s.positions_scanned,
        },
        "nextCursor": page.next_cursor,
        "scope": request.scope,
        "includeCrossScope": request.scope.is_none(),
        "headSeq": head,
        "retentionAsOfMs": as_of,
        "admission": admission,
        "evidenceStatus": "hypothesis",
        "globalNoveltyVerified": false,
        "claimBoundary": CLAIM_BOUNDARY,
    }))
}
