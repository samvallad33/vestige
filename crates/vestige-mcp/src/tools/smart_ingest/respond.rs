use super::{
    Arc, BTreeMap, CognitiveEngine, ImportanceContext, IngestInput, LEAN_ENTITY_SPANS,
    MAX_RESPONSE_ENTITY_SPANS, MERGE_PREVIEW_CHARS, Map, Mutex, SecretPolicy, SourceEnvelope,
    Storage, StorageError, SynapticSignalSnapshot, TagSuggestionReport, Utc, ValidityResolution,
    Value, bounded_echo_tags, json, scan_secrets, set_field, strata_memory, validity_response,
};

pub(super) fn intent_replay_response(
    scope: &str,
    intent_id: &str,
    replay_of: &str,
    effect_seq: u64,
    digest: &str,
    submitted: &str,
) -> Value {
    json!({
        "success": true,
        "decision": "replay",
        "replayed": true,
        "replayOf": replay_of,
        "effectSeq": effect_seq,
        "intentDigest": digest,
        "intentId": intent_id,
        "requestCanonicalHash": strata::store::canonical::canonical_hash_hex(submitted),
        "scope": scope,
        "message": "intent_id is already recorded for this scope: the first outcome is replayed and nothing was written",
    })
}

pub(super) fn enrich_create_response(
    storage: &Arc<Storage>,
    response: &mut Value,
    node_id: &str,
    content: &str,
    tags: &[String],
) {
    if let Some(receipt) = storage.latest_receipt_id_for_node(node_id) {
        set_field(response, "receiptId", json!(receipt));
    }
    set_field(
        response,
        "canonicalHash",
        json!(strata::store::canonical::canonical_hash_hex(content)),
    );
    let spans = crate::intake::entities::extract_typed_spans(content);
    let entities = Value::Array(
        spans
            .iter()
            .take(MAX_RESPONSE_ENTITY_SPANS)
            .map(|span| {
                json!({
                    "kind": span.kind.as_str(),
                    "surface": span.surface,
                    "byteStart": span.byte_start,
                    "byteEnd": span.byte_end,
                })
            })
            .collect(),
    );
    set_field(response, "entities", entities);
    set_field(
        response,
        "importance",
        crate::intake::importance::compute_and_format(content, &spans, tags),
    );
}

pub(super) struct IntentRecord<'a> {
    pub(super) intent_id: Option<&'a str>,
    pub(super) node_id: &'a str,
    pub(super) effect_seq: Option<u64>,
    pub(super) submitted_content: &'a str,
    pub(super) submitted_source: &'a str,
    pub(super) stored_tags: &'a [String],
}

pub(super) fn attach_intent_record(
    storage: &Arc<Storage>,
    response: &mut Value,
    scope: &str,
    record: &IntentRecord<'_>,
) {
    let Some(intent_id) = record.intent_id else {
        return;
    };
    let digest = strata::store::canonical::intent_digest(
        &strata::store::canonical::canonical_hash_hex(record.submitted_content),
        record.submitted_source,
        record.stored_tags,
    );
    match storage.record_intent_entry(
        scope,
        intent_id,
        record.node_id,
        record.effect_seq.unwrap_or(0),
        &digest,
    ) {
        Ok(()) => set_field(response, "intentId", json!(intent_id)),
        Err(err) => set_field(
            response,
            "intentError",
            json!(format!(
                "memory saved but intent {intent_id} was not recorded, so a retry will not replay: {err}"
            )),
        ),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "duplicate reinforcement threads storage, hashes, validity, and tag reports across internal pipeline"
)]
pub(super) fn reinforce_duplicate(
    storage: &Arc<Storage>,
    scope: &str,
    canonical_hash: &str,
    content: &str,
    intent_id: Option<&str>,
    original: &str,
    validity: &ValidityResolution,
    tag_suggestions: &TagSuggestionReport,
    accepted_tag_suggestions: &BTreeMap<String, String>,
    submitted_source: &str,
    stored_tags: &[String],
) -> Result<Value, String> {
    let echo_tags = bounded_echo_tags(stored_tags);
    let echo_content = format!(
        "duplicate of {original}\ncanonical_hash: {canonical_hash}\nsubmitted_line_count: {}",
        content.lines().count()
    );
    let (echo_id, echo_receipt, echo_seq) = if let Some(echo_id) =
        strata_memory::reuse_duplicate_echo(
            storage.as_ref(),
            scope,
            original,
            &echo_content,
            &echo_tags,
        ) {
        let receipt = storage.latest_receipt_id_for_node(&echo_id);
        let seq = storage.node_effect_seq(&echo_id);
        (echo_id, receipt, seq)
    } else {
        let echo = storage
            .ingest_in_scope_with_secret_policy(
                IngestInput {
                    content: echo_content,
                    node_type: "note".to_string(),
                    source: Some("duplicate".to_string()),
                    sentiment_score: 0.0,
                    sentiment_magnitude: 0.0,
                    tags: echo_tags,
                    valid_from: None,
                    valid_until: None,
                    validity_inferred: false,
                    source_envelope: None,
                },
                scope,
                SecretPolicy::Reject,
            )
            .map_err(|e| e.to_string())?;
        let receipt = storage.latest_receipt_id_for_node(&echo.id);
        let seq = storage.node_effect_seq(&echo.id);
        (echo.id, receipt, seq)
    };
    let edge_exists = storage
        .get_connections_for_memory(&echo_id)
        .is_ok_and(|edges| {
            edges.iter().any(|e| {
                e.link_type == "evidence_of" && e.source_id == echo_id && e.target_id == original
            })
        });
    let edge = if edge_exists {
        Ok(Vec::new())
    } else {
        strata_memory::save_links(
            storage.as_ref(),
            &echo_id,
            &[(
                strata_memory::DeclaredLink::EvidenceOf,
                original.to_string(),
            )],
        )
    };
    let mut response = json!({
        "success": true,
        "decision": "reinforce",
        "scope": scope,
        "duplicateOf": original,
        "echoNodeId": echo_id,
        "canonicalHash": canonical_hash,
        "rawBytes": content.len(),
        "pipeline": strata::store::canonical::CANONICAL_PIPELINE_VERSION,
        "receiptId": echo_receipt,
        "message": "Canonically identical memory already exists: an echo node and an evidence_of edge were recorded and the original was left untouched",
        "validity": validity_response(validity),
        "tagSuggestions": tag_suggestions.suggestions,
        "tagSuggestionStatus": tag_suggestions.status,
        "acceptedTagSuggestions": accepted_tag_suggestions,
    });
    match edge {
        Ok(written) => set_field(&mut response, "links", json!(written)),
        Err(err) => set_field(&mut response, "linkError", json!(err)),
    }
    attach_intent_record(
        storage,
        &mut response,
        scope,
        &IntentRecord {
            intent_id,
            node_id: &echo_id,
            effect_seq: echo_seq,
            submitted_content: content,
            submitted_source,
            stored_tags,
        },
    );
    Ok(response)
}

pub(super) fn lean_response(value: &mut Value) {
    let Some(obj) = value.as_object_mut() else {
        return;
    };
    for key in [
        "similarity",
        "predictionError",
        "supersededId",
        "mergedFrom",
        "mergePreview",
        "previousContent",
        "autoClosedUntil",
        "reconsolidation",
        "synapticCapture",
    ] {
        if obj.get(key).is_some_and(Value::is_null) {
            obj.remove(key);
        }
    }
    if let Some(preview) = obj.get("mergePreview").and_then(Value::as_str) {
        let total = preview.chars().count();
        if total > MERGE_PREVIEW_CHARS {
            let short: String = preview.chars().take(MERGE_PREVIEW_CHARS).collect();
            obj.insert("mergePreview".to_string(), Value::String(short));
            obj.insert("mergePreviewTruncated".to_string(), Value::Bool(true));
        }
        obj.insert("mergedContentLength".to_string(), Value::from(total));
    }
    if let Some(entities) = obj.get_mut("entities").and_then(Value::as_array_mut) {
        entities.truncate(LEAN_ENTITY_SPANS);
        if entities.is_empty() {
            obj.remove("entities");
        }
    }
    if let Some(importance) = obj.get_mut("importance").and_then(Value::as_object_mut) {
        let score = importance.get("score").cloned();
        let weights_version = importance.get("weightsVersion").cloned();
        importance.clear();
        if let Some(score) = score {
            importance.insert("score".to_string(), score);
        }
        if let Some(weights_version) = weights_version {
            importance.insert("weightsVersion".to_string(), weights_version);
        }
    }
    if obj
        .get("tagSuggestions")
        .and_then(Value::as_array)
        .is_some_and(Vec::is_empty)
    {
        obj.remove("tagSuggestions");
    }
    if obj
        .get("acceptedTagSuggestions")
        .and_then(Value::as_object)
        .is_some_and(Map::is_empty)
    {
        obj.remove("acceptedTagSuggestions");
    }
    if !obj.contains_key("wouldWrite")
        && !obj.contains_key("tagSuggestions")
        && obj
            .get("tagSuggestionStatus")
            .is_some_and(tag_status_reports_nothing)
    {
        obj.remove("tagSuggestionStatus");
    }
    if obj.get("validity").is_some_and(validity_is_empty) {
        obj.remove("validity");
    }
}

pub(super) fn compact_proof_response(value: &mut Value) {
    let Some(obj) = value.as_object_mut() else {
        return;
    };
    for key in [
        "entities",
        "importance",
        "importanceScore",
        "predictionError",
        "hasEmbedding",
        "embeddingsCompiledIn",
        "dedup",
        "message",
        "reason",
        "tagSuggestionStatus",
        "synapticCapture",
        "actor",
    ] {
        obj.remove(key);
    }
    if let Some(auto) = obj.get_mut("autoConnect").and_then(Value::as_object_mut) {
        let edges = auto.get("edges").cloned();
        let receipt_id = auto.get("receiptId").cloned();
        auto.clear();
        if let Some(edges) = edges {
            auto.insert("edges".to_string(), edges);
        }
        if let Some(receipt_id) = receipt_id {
            auto.insert("receiptId".to_string(), receipt_id);
        }
    }
}

pub(super) fn tag_status_reports_nothing(status: &Value) -> bool {
    status.get("status").and_then(Value::as_str) == Some("complete")
        && status
            .get("requestedTagsTruncated")
            .and_then(Value::as_bool)
            == Some(false)
        && [
            "ignoredOverlongInputTags",
            "ignoredOverlongVocabularyTags",
            "ignoredSecretShapedVocabularyTags",
        ]
        .iter()
        .all(|key| status.get(*key).and_then(Value::as_u64) == Some(0))
}

pub(super) fn validity_is_empty(validity: &Value) -> bool {
    validity.get("source").and_then(Value::as_str) == Some("none")
        && validity.get("inferredPhrase").is_some_and(Value::is_null)
        && validity.get("validFrom").is_some_and(Value::is_null)
        && validity.get("validUntil").is_some_and(Value::is_null)
        && validity
            .get("ambiguousPhrases")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty)
}

pub(super) fn scope_credential_refusal(scope: &str) -> Option<String> {
    let kinds: Vec<String> = scan_secrets(scope)
        .into_iter()
        .filter(vestige_core::SecretFinding::blocks_ingestion)
        .map(|finding| finding.kind.to_string())
        .collect();
    (!kinds.is_empty()).then(|| StorageError::SecretDetected { kinds }.to_string())
}

pub(super) fn score_cognitive_and_intent(
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    content: &str,
    tags: &mut Vec<String>,
) -> (f64, SynapticSignalSnapshot) {
    let mut snapshot = SynapticSignalSnapshot {
        novelty: 0.0,
        arousal: 0.0,
        reward: 0.0,
        attention: 0.0,
        composite: 0.0,
    };
    if let Ok(cog) = cognitive.try_lock() {
        let importance = cog
            .importance_signals
            .compute_importance(content, &ImportanceContext::current());
        snapshot = SynapticSignalSnapshot {
            novelty: importance.novelty,
            arousal: importance.arousal,
            reward: importance.reward,
            attention: importance.attention,
            composite: importance.composite,
        };
        let intent_result = cog.intent_detector.detect_intent();
        if intent_result.confidence > 0.5 {
            let intent_tag = format!("intent:{:?}", intent_result.primary_intent);
            let intent_tag = if intent_tag.len() > 50 {
                let end = intent_tag.floor_char_boundary(47);
                format!("{}...", intent_tag.get(..end).unwrap_or(&intent_tag))
            } else {
                intent_tag
            };
            tags.push(intent_tag);
        }
    }
    (snapshot.composite, snapshot)
}

pub(super) fn build_source_envelope(
    effective_source: &str,
    canonical_hash: &str,
    scope: &str,
    include_content_hash: bool,
) -> SourceEnvelope {
    let mut env = SourceEnvelope::default();
    env.source_system = Some(effective_source.to_string());
    env.source_id = Some(canonical_hash.to_string());
    env.source_project = Some(scope.to_string());
    if include_content_hash {
        env.content_hash = Some(canonical_hash.to_string());
    }
    env.synced_at = Some(Utc::now());
    env
}
