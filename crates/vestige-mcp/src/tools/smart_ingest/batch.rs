use super::{
    Arc, BatchItem, BatchSettings, CAPTURE_COMPOSITE_FLOOR, CAPTURE_NODE_TYPES, CognitiveEngine,
    DateTime, ImportanceEvent, ImportanceEventType, IngestInput, IntentRecord, Mutex, SecretPolicy,
    Storage, StorageError, SynapticSignalSnapshot, Utc, Value, apply_accepted_tag_suggestions,
    apply_state_ttl, attach_intent_record, build_source_envelope, enrich_create_response,
    intent_replay_response, json, parse_validity_timestamp, reinforce_duplicate,
    resolve_validity_range, scope_credential_refusal, score_cognitive_and_intent, set_field,
    similar_tag_suggestions, strata_memory, validity_response,
};

#[allow(clippy::unused_async, reason = "async batch ingest handler signature")]
pub(super) async fn execute_batch(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    items: Vec<BatchItem>,
    item_intents: &[Option<String>],
    settings: BatchSettings<'_>,
    claimed_role: Option<&str>,
) -> Result<Value, String> {
    if items.is_empty() {
        return Err("Items array cannot be empty".to_string());
    }
    if items.len() > 20 {
        return Err("Maximum 20 items per batch".to_string());
    }

    let canonical_hashes: Vec<String> = items
        .iter()
        .map(|item| strata::store::canonical::canonical_hash_hex(&item.content))
        .collect();
    let moments: Vec<Option<DateTime<Utc>>> = items
        .iter()
        .map(|item| {
            parse_validity_timestamp(item.valid_from.as_deref(), "validFrom")
                .ok()
                .flatten()
        })
        .collect();
    let mut processing_order: Vec<usize> = (0..items.len()).collect();
    processing_order.sort_by(|&left, &right| {
        let ml = moments.get(left).copied().flatten();
        let mr = moments.get(right).copied().flatten();
        ml.is_none()
            .cmp(&mr.is_none())
            .then(ml.cmp(&mr))
            .then(canonical_hashes.get(left).cmp(&canonical_hashes.get(right)))
            .then(left.cmp(&right))
    });
    let mut items: Vec<Option<BatchItem>> = items.into_iter().map(Some).collect();

    let mut results = Vec::new();
    let mut created = 0u32;
    let updated = 0u32;
    let mut skipped = 0u32;
    let mut errors = 0u32;
    let mut replayed = 0u32;
    let mut reinforced = 0u32;

    for &i in &processing_order {
        let Some(item) = items.get_mut(i).and_then(Option::take) else {
            continue;
        };
        let intent_id = item_intents.get(i).cloned().flatten();
        let scope = item
            .scope
            .clone()
            .unwrap_or_else(|| settings.default_scope.to_string());
        if let Some(refusal) = scope_credential_refusal(&scope) {
            errors += 1;
            results.push(json!({ "index": i, "status": "rejected", "reason": refusal }));
            continue;
        }
        if let Some(intent_id) = intent_id.as_deref() {
            match storage.find_intent_record(&scope, intent_id) {
                Ok(Some((replay_of, effect_seq, digest))) => {
                    replayed += 1;
                    let mut result = intent_replay_response(
                        &scope,
                        intent_id,
                        &replay_of,
                        effect_seq,
                        &digest,
                        &item.content,
                    );
                    set_field(&mut result, "index", json!(i));
                    set_field(&mut result, "status", json!("replayed"));
                    results.push(result);
                    continue;
                }
                Ok(None) => {}
                Err(reason) => {
                    errors += 1;
                    results.push(
                        json!({ "index": i, "status": "error", "reason": reason.to_string() }),
                    );
                    continue;
                }
            }
        }
        let mut validity = match resolve_validity_range(
            &item.content,
            item.valid_from.as_deref(),
            item.valid_until.as_deref(),
        ) {
            Ok(range) => range,
            Err(reason) => {
                errors += 1;
                results.push(json!({ "index": i, "status": "error", "reason": reason }));
                continue;
            }
        };
        apply_state_ttl(&mut validity, item.node_type.as_deref(), Utc::now());
        if item.content.trim().is_empty() {
            skipped += 1;
            results.push(json!({ "index": i, "status": "skipped", "reason": "Empty content" }));
            continue;
        }
        if item.content.len() > 1_000_000 {
            skipped += 1;
            results.push(
                json!({ "index": i, "status": "skipped", "reason": "Content too large (max 1MB)" }),
            );
            continue;
        }

        let item_force = settings.force_create || item.force_create.unwrap_or(false);
        let secret_policy = if item.allow_secrets.unwrap_or(false) {
            SecretPolicy::AllowExplicitly
        } else {
            SecretPolicy::Reject
        };
        let requested_tags = item.tags.clone().unwrap_or_default();
        let tag_suggestions = similar_tag_suggestions(storage, &scope, &requested_tags);
        if item.preview_tag_suggestions.unwrap_or(false) {
            skipped += 1;
            results.push(json!({
                "index": i,
                "status": "previewed",
                "decision": "preflight",
                "wouldWrite": false,
                "scope": scope,
                "validity": validity_response(&validity),
                "tagSuggestions": tag_suggestions.suggestions,
                "tagSuggestionStatus": tag_suggestions.status,
            }));
            continue;
        }
        let accepted_tag_suggestions = item.accepted_tag_suggestions.clone().unwrap_or_default();
        let mut tags = match apply_accepted_tag_suggestions(
            item.tags.unwrap_or_default(),
            &tag_suggestions,
            (!accepted_tag_suggestions.is_empty()).then_some(&accepted_tag_suggestions),
        ) {
            Ok(tags) => tags,
            Err(reason) => {
                errors += 1;
                results.push(json!({ "index": i, "status": "error", "reason": reason }));
                continue;
            }
        };
        let (importance_composite, importance_snapshot) =
            score_cognitive_and_intent(cognitive, &item.content, &mut tags);

        let submitted_source = item.source.clone().unwrap_or_default();
        let item_hash = canonical_hashes
            .get(i)
            .cloned()
            .unwrap_or_else(|| strata::store::canonical::canonical_hash_hex(&item.content));
        let effective_item_source = item
            .source
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "vestige-ingest".to_string());
        let item_envelope =
            build_source_envelope(&effective_item_source, &item_hash, &scope, false);
        let hook_tags = tags.clone();
        let input = IngestInput {
            content: item.content.clone(),
            node_type: item.node_type.unwrap_or_else(|| "fact".to_string()),
            source: Some(effective_item_source),
            sentiment_score: 0.0,
            sentiment_magnitude: importance_composite,
            tags,
            valid_from: validity.range.from,
            valid_until: validity.range.until,
            validity_inferred: validity.inferred_phrase.is_some(),
            source_envelope: Some(item_envelope),
        };

        if !item_force {
            match storage.find_duplicate_by_canonical_hash(&scope, &item.content) {
                Ok(Some(original)) => {
                    reinforced += 1;
                    match reinforce_duplicate(
                        storage,
                        &scope,
                        &item_hash,
                        &item.content,
                        intent_id.as_deref(),
                        &original,
                        &validity,
                        &tag_suggestions,
                        &accepted_tag_suggestions,
                        &submitted_source,
                        &hook_tags,
                    ) {
                        Ok(mut result) => {
                            set_field(&mut result, "index", json!(i));
                            set_field(&mut result, "status", json!("saved"));
                            results.push(result);
                        }
                        Err(reason) => {
                            errors += 1;
                            results
                                .push(json!({ "index": i, "status": "error", "reason": reason }));
                        }
                    }
                    continue;
                }
                Ok(None) => {}
                Err(reason) => {
                    errors += 1;
                    results.push(
                        json!({ "index": i, "status": "error", "reason": reason.to_string() }),
                    );
                    continue;
                }
            }
        }

        match storage.ingest_in_scope_with_secret_policy(input, &scope, secret_policy) {
            Ok(node) => {
                let effect_seq = storage.node_effect_seq(&node.id);
                created += 1;
                let synaptic_capture = run_post_ingest_with_snapshot(
                    storage,
                    cognitive,
                    &node.id,
                    &node.content,
                    &node.node_type,
                    importance_composite,
                    &importance_snapshot,
                );
                let mut result = json!({
                    "index": i,
                    "status": "saved",
                    "decision": "create",
                    "nodeId": node.id,
                    "scope": scope,
                    "synapticCapture": synaptic_capture,
                    "validity": validity_response(&validity),
                    "tagSuggestions": tag_suggestions.suggestions,
                    "tagSuggestionStatus": tag_suggestions.status,
                    "acceptedTagSuggestions": accepted_tag_suggestions,
                });
                enrich_create_response(storage, &mut result, &node.id, &item.content, &hook_tags);
                attach_intent_record(
                    storage,
                    &mut result,
                    &scope,
                    &IntentRecord {
                        intent_id: intent_id.as_deref(),
                        node_id: &node.id,
                        effect_seq,
                        submitted_content: &item.content,
                        submitted_source: &submitted_source,
                        stored_tags: &hook_tags,
                    },
                );
                results.push(result);
            }
            Err(e) => {
                errors += 1;
                let status = if matches!(&e, StorageError::SecretDetected { .. }) {
                    "rejected"
                } else {
                    "error"
                };
                results.push(json!({ "index": i, "status": status, "reason": e.to_string() }));
            }
        }
    }

    results.sort_by_key(|r| r.get("index").and_then(Value::as_u64).unwrap_or(0));

    let batch_outcome = if errors > 0 {
        if created + updated + reinforced > 0 {
            "partial"
        } else {
            "failed"
        }
    } else if created + updated + reinforced == 0 {
        "no_changes"
    } else {
        "applied"
    };
    let mut envelope = json!({
        "success": errors == 0,
        "mode": "batch",
        "atomic": false,
        "batchOutcome": batch_outcome,
        "batchMergePolicy": settings.merge_policy,
        "summary": {
            "total": results.len(),
            "created": created,
            "updated": updated,
            "replayed": replayed,
            "reinforced": reinforced,
            "skipped": skipped,
            "errors": errors
        },
        "results": results
    });
    if claimed_role.is_some() {
        crate::actor_surface::attach_actor_block(&mut envelope, storage, claimed_role);
    }
    Ok(envelope)
}

pub(super) fn run_post_ingest_with_snapshot(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    node_id: &str,
    content: &str,
    node_type: &str,
    importance_composite: f64,
    importance_snapshot: &SynapticSignalSnapshot,
) -> Option<Value> {
    let project = project_name_for_node(storage.as_ref(), node_id);
    let mut captured_ids: Vec<String> = Vec::new();
    let tagged = if let Ok(mut cog) = cognitive.try_lock() {
        cog.importance_signals.learn_content(content);
        cog.cross_project
            .record_project_memory(node_id, &project, None);
        cog.synaptic_tagging
            .tag_memory_with_context(node_id, node_type);
        let threshold = cog.synaptic_tagging.config().prp_threshold;
        if should_trigger_prp(
            node_type,
            importance_composite,
            importance_snapshot,
            threshold,
        ) {
            let event = capture_event(
                node_id,
                node_type,
                importance_composite,
                importance_snapshot,
                threshold,
            );
            captured_ids = cog
                .synaptic_tagging
                .trigger_prp(event)
                .captured_memories
                .into_iter()
                .map(|m| m.memory_id)
                .collect();
        }
        true
    } else {
        false
    };

    let is_strata = strata_memory::is_strata_backend(storage.as_ref());
    if !tagged {
        return is_strata.then(crate::tools::unavailable::synaptic_capture_on_strata);
    }

    let mut report = json!({
        "tagged": true,
        "importanceComposite": finite_or_zero(importance_composite),
        "capturedCount": captured_ids.len(),
        "capturedMemoryIds": captured_ids,
    });
    if is_strata {
        let contract = crate::tools::unavailable::synaptic_capture_on_strata();
        if let (Some(rep), Some(con)) = (report.as_object_mut(), contract.as_object()) {
            for (k, v) in con {
                rep.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
    }
    Some(report)
}

pub(super) fn finite_or_zero(value: f64) -> f64 {
    if value.is_finite() { value } else { 0.0 }
}

pub(super) fn project_name_for_node(storage: &Storage, node_id: &str) -> String {
    storage
        .get_node(node_id)
        .ok()
        .flatten()
        .and_then(|node| {
            node.tags.into_iter().find_map(|tag| {
                tag.strip_prefix("codebase:")
                    .map(str::trim)
                    .filter(|name| !name.is_empty())
                    .map(str::to_string)
            })
        })
        .unwrap_or_else(|| "default".to_string())
}

pub(super) fn node_type_is_capture_event(node_type: &str) -> bool {
    CAPTURE_NODE_TYPES
        .iter()
        .any(|kind| node_type.eq_ignore_ascii_case(kind))
}

pub(super) fn should_trigger_prp(
    node_type: &str,
    importance_composite: f64,
    snapshot: &SynapticSignalSnapshot,
    prp_threshold: f64,
) -> bool {
    (importance_composite.is_finite() && importance_composite >= CAPTURE_COMPOSITE_FLOOR)
        || node_type_is_capture_event(node_type)
        || [
            snapshot.novelty,
            snapshot.arousal,
            snapshot.reward,
            snapshot.attention,
            snapshot.composite,
        ]
        .into_iter()
        .any(|v| v.is_finite() && v >= prp_threshold)
}

pub(super) fn capture_event(
    node_id: &str,
    node_type: &str,
    importance_composite: f64,
    snapshot: &SynapticSignalSnapshot,
    prp_threshold: f64,
) -> ImportanceEvent {
    let kind = if node_type_is_capture_event(node_type) {
        ImportanceEventType::UserFlag
    } else if snapshot.arousal.is_finite()
        && snapshot.arousal >= CAPTURE_COMPOSITE_FLOOR
        && snapshot.arousal >= snapshot.novelty
        && snapshot.arousal >= snapshot.reward
    {
        ImportanceEventType::EmotionalContent
    } else {
        ImportanceEventType::NoveltySpike
    };
    let mut event = ImportanceEvent::for_memory(node_id, kind);
    event.context = Some(node_type.to_string());
    let floor = if prp_threshold.is_finite() {
        prp_threshold.clamp(0.0, 1.0)
    } else {
        0.0
    };
    event.strength = event.strength.max(floor);
    if kind == ImportanceEventType::EmotionalContent {
        let magnitude = finite_or_zero(snapshot.arousal).max(finite_or_zero(importance_composite));
        event.strength = event.strength.max(magnitude).clamp(0.0, 1.0);
    } else if kind == ImportanceEventType::NoveltySpike {
        let pe = finite_or_zero(importance_composite)
            .max(finite_or_zero(snapshot.novelty))
            .max(finite_or_zero(snapshot.composite));
        event.strength = event.strength.max(pe).clamp(0.0, 1.0);
    }
    event
}
