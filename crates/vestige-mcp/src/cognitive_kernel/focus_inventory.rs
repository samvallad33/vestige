use super::{
    BTreeMap, ConnectionRecord, DateTime, HashSet, KnowledgeNode, Storage, Utc, Value,
    build_edge_index, canonical_pair, edge_tension_partner, has_tangle_failure_tag,
    has_verified_receipt_tag, is_node_closed, json, unscope_process_key, with_kernel,
};

/// Deterministic Gendlin Focusing inventory & EXP 1-7 structural audit.
pub fn build_focusing_inventory(
    storage: &Storage,
    scope: Option<&str>,
    titration_cap: usize,
) -> Result<Value, String> {
    use vestige_core::focusing::{
        ConcernKind, FOCUSING_CLAIM_BOUNDARY, FOCUSING_PROTOCOL_VERSION, SpaceCandidate,
        StructuralProcessEvidence, assess_exp_stage, clear_a_space,
    };

    let nodes = match scope.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => storage
            .get_all_nodes_in_scope(s, i32::MAX, 0)
            .map_err(|e| e.to_string())?,
        None => storage
            .get_all_nodes(i32::MAX, 0)
            .map_err(|e| e.to_string())?,
    };
    let retired = storage.superseded_node_ids().map_err(|e| e.to_string())?;

    let (labile_ids, conflict_hold_partners, untangled_pairs, active_focusing_processes) =
        with_kernel(storage, true, false, |_, k| {
            let procs: BTreeMap<String, _> = k
                .focusing_processes
                .iter()
                .filter_map(|(key, proc)| {
                    unscope_process_key(scope, key)
                        .map(|clean_k| (clean_k.to_string(), proc.summary()))
                })
                .collect();
            (
                k.labile_anchors
                    .keys()
                    .cloned()
                    .collect::<HashSet<String>>(),
                k.conflict_holds.clone(),
                k.untangled_pairs.clone(),
                procs,
            )
        });

    let edge_index = crate::strata_memory::all_raw_connections(storage)
        .or_else(|| storage.get_all_connections().ok()) // SILENT-OK: falls back to per-node connection lookup when bulk read is unavailable
        .map(build_edge_index);

    let mut fail_sig_counts: BTreeMap<String, u32> = BTreeMap::new();
    let mut latest_closed_fail_sig: BTreeMap<String, DateTime<Utc>> = BTreeMap::new();
    let mut closed_ids = HashSet::new();
    let mut non_tangle_ids = HashSet::new();
    let mut reopened_fix_ids = HashSet::new();
    let mut live_ids = HashSet::new();
    let mut live_nodes = Vec::new();
    for node in nodes {
        if retired.contains(&node.id) {
            continue;
        }
        live_ids.insert(node.id.clone());
        let edges = match &edge_index {
            Some(index) => index.get(&node.id).cloned().unwrap_or_default(),
            None => storage
                .get_connections_for_memory(&node.id)
                .unwrap_or_default(),
        };
        let is_closed = is_node_closed(&node.id, &edges);
        let is_reopened_failure = edges
            .iter()
            .any(|e| e.source_id == node.id && e.link_type == "reopened");
        let is_failure = is_reopened_failure || has_tangle_failure_tag(&node.tags);
        let is_commit =
            node.node_type == "git_commit" || node.tags.iter().any(|t| t == "git-commit");
        if is_failure || is_commit {
            non_tangle_ids.insert(node.id.clone());
        }
        if is_closed {
            closed_ids.insert(node.id.clone());
            for tag in &node.tags {
                if tag.starts_with("fail-") {
                    latest_closed_fail_sig
                        .entry(tag.clone())
                        .and_modify(|ts| {
                            if node.created_at > *ts {
                                *ts = node.created_at;
                            }
                        })
                        .or_insert(node.created_at);
                }
            }
        }
        live_nodes.push((node, edges, is_closed, is_failure, is_reopened_failure));
    }

    for (node, edges, _, _, _) in &live_nodes {
        for e in edges {
            if e.source_id == node.id && e.link_type == "reopened" && e.target_id != node.id {
                reopened_fix_ids.insert(e.target_id.clone());
            }
        }
    }

    for (node, _, is_closed, _, is_reopened_failure) in &mut live_nodes {
        if !*is_closed {
            let superseded_by_newer_close = !*is_reopened_failure
                && node.tags.iter().any(|t| {
                    t.starts_with("fail-")
                        && latest_closed_fail_sig
                            .get(t)
                            .is_some_and(|closed_at| node.created_at < *closed_at)
                });
            if superseded_by_newer_close {
                *is_closed = true;
                closed_ids.insert(node.id.clone());
                continue;
            }
            for tag in &node.tags {
                if tag.starts_with("fail-") {
                    *fail_sig_counts.entry(tag.clone()).or_insert(0) += 1;
                }
            }
        }
    }

    let has_overdue_stop_debt = live_nodes.iter().any(|(n, _, closed, _, _)| {
        !*closed
            && n.tags
                .iter()
                .any(|t| matches!(t.as_str(), "OVERDUE" | "operator-stop" | "enforcement-gap"))
    });

    let scoped_query = scope.map(str::trim).filter(|s| !s.is_empty());
    let mut external_live_partners = std::collections::BTreeSet::new();
    if scoped_query.is_none() {
        for (n, edges, _, _, _) in &live_nodes {
            for e in edges {
                if let Some(other) = edge_tension_partner(&n.id, e, &non_tangle_ids)
                    && !retired.contains(other)
                    && !closed_ids.contains(other)
                    && !live_ids.contains(other)
                    && !external_live_partners.contains(other)
                    && matches!(storage.get_node(other), Ok(Some(_)))
                {
                    external_live_partners.insert(other.to_string());
                }
            }
            if let Some(partners) = conflict_hold_partners.get(&n.id) {
                for other in partners {
                    if !retired.contains(other)
                        && !closed_ids.contains(other)
                        && !live_ids.contains(other)
                        && !external_live_partners.contains(other.as_str())
                        && matches!(storage.get_node(other), Ok(Some(_)))
                    {
                        external_live_partners.insert(other.clone());
                    }
                }
            }
            for t in &n.tags {
                if let Some(other) = t.strip_prefix("conflict:")
                    && !other.is_empty()
                    && !retired.contains(other)
                    && !closed_ids.contains(other)
                    && !live_ids.contains(other)
                    && !external_live_partners.contains(other)
                    && matches!(storage.get_node(other), Ok(Some(_)))
                {
                    external_live_partners.insert(other.to_string());
                }
            }
        }
    }
    let is_partner_live = |self_id: &str, other: &str| -> bool {
        !retired.contains(other)
            && !closed_ids.contains(other)
            && !untangled_pairs.contains(&canonical_pair(self_id, other))
            && (live_ids.contains(other) || external_live_partners.contains(other))
    };

    live_nodes.sort_by(|a, b| {
        let priority = |(n, edges, closed, is_fail, _): &(
            KnowledgeNode,
            Vec<ConnectionRecord>,
            bool,
            bool,
            bool,
        )|
         -> u8 {
            let has_live_tension_edge = edges.iter().any(|e| {
                edge_tension_partner(&n.id, e, &non_tangle_ids)
                    .is_some_and(|other| is_partner_live(&n.id, other))
            });
            let is_active_stoppage = (*is_fail && !*closed)
                || labile_ids.contains(&n.id)
                || reopened_fix_ids.contains(&n.id)
                || conflict_hold_partners.get(&n.id).is_some_and(|partners| {
                    partners.iter().any(|other| is_partner_live(&n.id, other))
                })
                || (!*closed
                    && (has_live_tension_edge
                        || n.node_type == "hypothesis"
                        || n.tags.iter().any(|t| {
                            t == "hold-conflict"
                                || t == "ghostlink-hypothesis"
                                || t.strip_prefix("conflict:").is_some_and(|other| {
                                    other.is_empty() || is_partner_live(&n.id, other)
                                })
                        })));
            if is_active_stoppage {
                return 0;
            }
            let is_closure_claim = n.node_type == "decision" || n.node_type == "rule";
            let has_verified_receipt = *closed
                || has_verified_receipt_tag(&n.tags)
                || edges.iter().any(|e| {
                    (e.target_id == n.id
                        && (e.link_type == "closed_by" || e.link_type == "evidence_of"))
                        || (e.source_id == n.id && e.link_type == "closes")
                });
            if is_closure_claim && !has_verified_receipt {
                1
            } else if *closed {
                3
            } else {
                2
            }
        };
        priority(a)
            .cmp(&priority(b))
            .then_with(|| b.0.created_at.cmp(&a.0.created_at))
            .then_with(|| b.0.id.cmp(&a.0.id))
    });

    let mut space_candidates: Vec<SpaceCandidate> = Vec::new();
    let mut seen_stopped_fail_sigs: BTreeMap<String, usize> = BTreeMap::new();
    let mut stage_counts: BTreeMap<String, usize> = BTreeMap::new();
    let (
        mut premature_closure_count,
        mut structure_bound_loop_count,
        mut enforcement_gap_count,
        mut focusing_alpha_count,
        mut audited_records,
    ) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut deepening_queue: Vec<Value> = Vec::new();

    for (node, edges, is_closed, is_failure, is_reopened_failure) in &live_nodes {
        let anchors: Vec<String> = node
            .tags
            .iter()
            .filter(|t| t.starts_with("file:") || t.starts_with("symbol:"))
            .cloned()
            .collect();
        let tag_repeat = node
            .tags
            .iter()
            .filter(|t| t.starts_with("fail-"))
            .filter_map(|t| fail_sig_counts.get(t).copied())
            .max()
            .unwrap_or(1);
        let repeat_count = if *is_reopened_failure {
            tag_repeat.max(2)
        } else {
            tag_repeat
        };

        let contradiction_partner = conflict_hold_partners
            .get(&node.id)
            .and_then(|partners| {
                partners
                    .iter()
                    .find(|other| is_partner_live(&node.id, other))
                    .cloned()
            })
            .or_else(|| {
                edges.iter().find_map(|e| {
                    edge_tension_partner(&node.id, e, &non_tangle_ids)
                        .filter(|p| is_partner_live(&node.id, p))
                        .map(str::to_string)
                })
            });
        let is_tangle = contradiction_partner.is_some()
            || node.tags.iter().any(|t| {
                t == "hold-conflict"
                    || t.strip_prefix("conflict:")
                        .is_some_and(|other| other.is_empty() || is_partner_live(&node.id, other))
            });
        let is_open_hypothesis = (node.node_type == "hypothesis"
            || node.tags.iter().any(|t| t == "ghostlink-hypothesis"))
            && !*is_closed;
        let is_labile = labile_ids.contains(&node.id);
        let reopened_regression = reopened_fix_ids.contains(&node.id);
        let closed_by_reopened_fix = *is_closed
            && edges.iter().any(|e| {
                (e.source_id == node.id
                    && e.link_type == "closed_by"
                    && reopened_fix_ids.contains(&e.target_id))
                    || (e.target_id == node.id
                        && e.link_type == "closes"
                        && reopened_fix_ids.contains(&e.source_id))
            });

        let anchors_len = anchors.len();
        if *is_failure && !*is_closed {
            if let Some(sig) = node.tags.iter().find(|t| t.starts_with("fail-")).cloned()
                && let Some(&existing_idx) = seen_stopped_fail_sigs.get(&sig)
            {
                if let Some(existing) = space_candidates.get_mut(existing_idx) {
                    existing.repeat_count = existing.repeat_count.max(repeat_count);
                    existing.anchors.extend(anchors);
                }
            } else {
                if let Some(sig) = node.tags.iter().find(|t| t.starts_with("fail-")).cloned() {
                    seen_stopped_fail_sigs.insert(sig, space_candidates.len());
                }
                space_candidates.push(SpaceCandidate {
                    handle: node.id.clone(),
                    kind: ConcernKind::StoppedProcess,
                    label: node.content.clone(),
                    repeat_count,
                    anchors,
                    counterpart_handle: None,
                });
            }
        } else if is_tangle && !*is_closed {
            space_candidates.push(SpaceCandidate {
                handle: node.id.clone(),
                kind: ConcernKind::TangleConflict,
                label: node.content.clone(),
                repeat_count: 1,
                anchors,
                counterpart_handle: contradiction_partner,
            });
        } else if is_labile || is_open_hypothesis || reopened_regression {
            space_candidates.push(SpaceCandidate {
                handle: node.id.clone(),
                kind: ConcernKind::OpenFeltCrux,
                label: node.content.clone(),
                repeat_count: 1,
                anchors,
                counterpart_handle: None,
            });
        }

        let is_generalized_pattern = node.node_type == "pattern"
            && node.tags.iter().any(|t| {
                matches!(
                    t.as_str(),
                    "law-proposal" | "dream-compiled" | "focusing-explication"
                )
            });
        let is_auditable_process = *is_failure
            || is_tangle
            || is_open_hypothesis
            || is_labile
            || reopened_regression
            || is_generalized_pattern
            || node.node_type == "decision"
            || node.node_type == "rule";
        if is_auditable_process && audited_records < 20 {
            audited_records += 1;
            let closes_a_stoppage = edges.iter().any(|e| {
                (e.target_id == node.id && e.link_type == "closed_by")
                    || (e.source_id == node.id && e.link_type == "closes")
            });
            let incoming_witness_evidence = edges
                .iter()
                .any(|e| e.target_id == node.id && e.link_type == "evidence_of");
            let has_receipt = !((*is_failure && !*is_closed) || closed_by_reopened_fix)
                && (has_verified_receipt_tag(&node.tags)
                    || closes_a_stoppage
                    || *is_closed
                    || incoming_witness_evidence
                    || (is_generalized_pattern
                        && edges
                            .iter()
                            .filter(|e| e.source_id == node.id && e.link_type == "derived_from")
                            .count()
                            >= 3));
            let supporting_facets = edges
                .iter()
                .filter(|e| {
                    (e.source_id == node.id
                        && matches!(
                            e.link_type.as_str(),
                            "derived_from" | "closes" | "supersedes" | "closed_by"
                        ))
                        || (e.target_id == node.id
                            && matches!(
                                e.link_type.as_str(),
                                "evidence_of" | "closes" | "closed_by"
                            ))
                })
                .count();
            let has_causal_crux_link = edges.iter().any(|e| {
                (e.source_id == node.id
                    && matches!(
                        e.link_type.as_str(),
                        "closes" | "derived_from" | "supersedes" | "closed_by"
                    ))
                    || (e.target_id == node.id
                        && matches!(e.link_type.as_str(), "closes" | "closed_by"))
            });
            let closure_claimed =
                node.node_type == "decision" || node.node_type == "rule" || is_generalized_pattern;

            let assessment = assess_exp_stage(&StructuralProcessEvidence {
                handle: Some(node.id.clone()),
                anchored_handles_count: anchors_len.saturating_add(supporting_facets),
                failure_handles_count: usize::from(*is_failure),
                crux_defined: is_open_hypothesis
                    || is_tangle
                    || is_labile
                    || reopened_regression
                    || has_causal_crux_link,
                rejected_formulations_count: usize::from(
                    node.tags.iter().any(|t| t == "rejected-handle"),
                ),
                facets_checked: supporting_facets,
                talk_back_resolved: (!is_tangle || *is_closed)
                    && !is_labile
                    && !reopened_regression
                    && !closed_by_reopened_fix
                    && (*is_closed || has_receipt),
                stopped_repeat_count: if closed_by_reopened_fix {
                    repeat_count.max(2)
                } else if *is_closed {
                    0
                } else {
                    repeat_count
                },
                felt_shift_verified: (*is_closed || closure_claimed)
                    && has_receipt
                    && !reopened_regression
                    && !closed_by_reopened_fix,
                execution_receipt_present: has_receipt,
                cross_domain_generalized: node
                    .tags
                    .iter()
                    .any(|t| t == "law-proposal" || t == "dream-compiled"),
                audit_verdict_ignored: has_overdue_stop_debt && closure_claimed && !has_receipt,
                closure_claimed,
            });

            *stage_counts
                .entry(assessment.stage.as_str().to_string())
                .or_insert(0) += 1;
            premature_closure_count += usize::from(assessment.premature_closure_risk);
            structure_bound_loop_count += usize::from(assessment.structure_bound_loop);
            enforcement_gap_count += usize::from(assessment.enforcement_gap_risk);
            focusing_alpha_count += usize::from(assessment.focusing_alpha_present);
            if (assessment.premature_closure_risk
                || assessment.structure_bound_loop
                || assessment.enforcement_gap_risk)
                && deepening_queue.len() < 5
            {
                deepening_queue.push(json!({
                    "handle": node.id,
                    "nodeType": node.node_type,
                    "expStage": assessment.stage.as_str(),
                    "expLevel": assessment.stage_level,
                    "prematureClosureRisk": assessment.premature_closure_risk,
                    "structureBoundLoop": assessment.structure_bound_loop,
                    "enforcementGapRisk": assessment.enforcement_gap_risk,
                    "nextDeepeningMove": assessment.next_deepening_move,
                }));
            }
        }
    }

    if let Ok(intentions) = storage.get_active_intentions() {
        for intention in intentions {
            let scope_matches = scope
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_none_or(|s| intention.effective_scope() == s);
            if scope_matches {
                space_candidates.push(SpaceCandidate {
                    handle: intention.id,
                    kind: ConcernKind::DormantIntention,
                    label: intention.content,
                    repeat_count: 1,
                    anchors: intention.related_memories,
                    counterpart_handle: None,
                });
            }
        }
    }

    Ok(json!({
        "view": "focusing",
        "protocol": FOCUSING_PROTOCOL_VERSION,
        "scope": scope,
        "clearingSpace": clear_a_space(&space_candidates, titration_cap),
        "focusingProcesses": active_focusing_processes,
        "expSummary": {
            "auditedRecords": audited_records,
            "stageCounts": stage_counts,
            "prematureClosureCount": premature_closure_count,
            "structureBoundLoopCount": structure_bound_loop_count,
            "enforcementGapCount": enforcement_gap_count,
            "focusingAlphaCount": focusing_alpha_count,
            "deepeningQueue": deepening_queue,
        },
        "claimBoundary": FOCUSING_CLAIM_BOUNDARY,
    }))
}
