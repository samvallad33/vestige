use super::{
    Arc, CognitiveEngine, DEFAULT_MEMORY_SCOPE, IngestInput, IntentRecord, Map, Mutex,
    SecretPolicy, SmartIngestArgs, Storage, TakenIntents, Utc, Value,
    apply_accepted_tag_suggestions, apply_state_ttl, attach_intent_record, build_source_envelope,
    enrich_create_response, execute_batch, intent_replay_response, json, reinforce_duplicate,
    resolve_validity_range, run_post_ingest_with_snapshot, scope_credential_refusal,
    score_cognitive_and_intent, set_field, similar_tag_suggestions, validity_response,
};

pub(super) async fn execute_verbose(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
    intents: &TakenIntents,
) -> Result<Value, String> {
    if args
        .as_ref()
        .is_some_and(|v| v.get("content").is_some() && v.get("items").is_some())
    {
        return Err("Provide either content or items, never both; no memories were stored".into());
    }
    let args: SmartIngestArgs = match args {
        Some(v) => serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?,
        None => return Err("Missing arguments".to_string()),
    };
    let scope = args
        .scope
        .unwrap_or_else(|| DEFAULT_MEMORY_SCOPE.to_string());
    if let Some(refusal) = scope_credential_refusal(&scope) {
        return Err(refusal);
    }
    let claimed_role = args
        .role
        .as_deref()
        .map(str::trim)
        .filter(|role| !role.is_empty())
        .map(str::to_string);

    if let Some(items) = args.items {
        let batch_merge_policy = args
            .batch_merge_policy
            .unwrap_or_else(|| "smart".to_string());
        let default_force_create = match batch_merge_policy.as_str() {
            "force_create" => true,
            "smart" => false,
            other => {
                return Err(format!(
                    "Invalid batchMergePolicy '{other}'. Must be 'force_create' or 'smart'."
                ));
            }
        };
        let global_force = args.force_create.unwrap_or(default_force_create);
        return execute_batch(
            storage,
            cognitive,
            items,
            &intents.items,
            BatchSettings {
                force_create: global_force,
                merge_policy: &batch_merge_policy,
                default_scope: &scope,
            },
            claimed_role.as_deref(),
        )
        .await;
    }

    let content = args.content.ok_or(
        "Missing 'content' field. Provide 'content' for single mode or 'items' for batch mode.",
    )?;

    if let Some(intent_id) = intents.single.as_deref()
        && let Some((replay_of, effect_seq, digest)) = storage
            .find_intent_record(&scope, intent_id)
            .map_err(|e| e.to_string())?
    {
        return Ok(intent_replay_response(
            &scope, intent_id, &replay_of, effect_seq, &digest, &content,
        ));
    }

    let mut validity = resolve_validity_range(
        &content,
        args.valid_from.as_deref(),
        args.valid_until.as_deref(),
    )?;
    apply_state_ttl(&mut validity, args.node_type.as_deref(), Utc::now());
    let secret_policy = if args.allow_secrets.unwrap_or(false) {
        SecretPolicy::AllowExplicitly
    } else {
        SecretPolicy::Reject
    };

    if content.trim().is_empty() {
        return Err("Content cannot be empty".to_string());
    }
    if content.len() > 1_000_000 {
        return Err("Content too large (max 1MB)".to_string());
    }

    let requested_tags = args.tags.clone().unwrap_or_default();
    let tag_suggestions = similar_tag_suggestions(storage, &scope, &requested_tags);
    if args.preview_tag_suggestions.unwrap_or(false) {
        return Ok(json!({
            "success": true,
            "decision": "preflight",
            "wouldWrite": false,
            "scope": scope,
            "validity": validity_response(&validity),
            "tagSuggestions": tag_suggestions.suggestions,
            "tagSuggestionStatus": tag_suggestions.status,
            "nextStep": "Accept any mapping explicitly with acceptedTagSuggestions, or ingest unchanged without it. No tags were auto-applied and no memory was stored."
        }));
    }
    let accepted_tag_suggestions = args.accepted_tag_suggestions.clone().unwrap_or_default();
    let mut tags = apply_accepted_tag_suggestions(
        args.tags.unwrap_or_default(),
        &tag_suggestions,
        (!accepted_tag_suggestions.is_empty()).then_some(&accepted_tag_suggestions),
    )?;
    let (importance_composite, importance_snapshot) =
        score_cognitive_and_intent(cognitive, &content, &mut tags);

    let submitted_source = args.source.clone().unwrap_or_default();
    let canonical_hash = strata::store::canonical::canonical_hash_hex(&content);
    let effective_source = args
        .source
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "vestige-ingest".to_string());
    let auto_envelope = build_source_envelope(&effective_source, &canonical_hash, &scope, true);
    let hook_tags = tags.clone();
    let input = IngestInput {
        content: content.clone(),
        node_type: args.node_type.unwrap_or_else(|| "fact".to_string()),
        source: Some(effective_source),
        sentiment_score: 0.0,
        sentiment_magnitude: importance_composite,
        tags,
        valid_from: validity.range.from,
        valid_until: validity.range.until,
        validity_inferred: validity.inferred_phrase.is_some(),
        source_envelope: Some(auto_envelope),
    };

    if !args.force_create.unwrap_or(false)
        && let Some(original) = storage
            .find_duplicate_by_canonical_hash(&scope, &content)
            .map_err(|e| e.to_string())?
    {
        return reinforce_duplicate(
            storage,
            &scope,
            &canonical_hash,
            &content,
            intents.single.as_deref(),
            &original,
            &validity,
            &tag_suggestions,
            &accepted_tag_suggestions,
            &submitted_source,
            &hook_tags,
        );
    }

    let node = storage
        .ingest_in_scope_with_secret_policy(input, &scope, secret_policy)
        .map_err(|e| e.to_string())?;
    let effect_seq = storage.node_effect_seq(&node.id);
    let synaptic_capture = run_post_ingest_with_snapshot(
        storage,
        cognitive,
        &node.id,
        &node.content,
        &node.node_type,
        importance_composite,
        &importance_snapshot,
    );
    let failure_hooks =
        run_failure_hooks(storage, &node.id, &node.content, &hook_tags, &scope).await;
    let mut response = json!({
        "success": true,
        "decision": "create",
        "nodeId": node.id,
        "scope": scope,
        "synapticCapture": synaptic_capture,
        "validity": validity_response(&validity),
        "tagSuggestions": tag_suggestions.suggestions,
        "tagSuggestionStatus": tag_suggestions.status,
        "acceptedTagSuggestions": accepted_tag_suggestions,
    });
    enrich_create_response(storage, &mut response, &node.id, &content, &hook_tags);
    attach_intent_record(
        storage,
        &mut response,
        &scope,
        &IntentRecord {
            intent_id: intents.single.as_deref(),
            node_id: &node.id,
            effect_seq,
            submitted_content: &content,
            submitted_source: &submitted_source,
            stored_tags: &hook_tags,
        },
    );
    if claimed_role.is_some() {
        crate::actor_surface::attach_actor_block(&mut response, storage, claimed_role.as_deref());
    }
    if let Some(hooks) = failure_hooks {
        set_field(&mut response, "failureHooks", hooks);
    }
    Ok(response)
}

pub(super) fn env_flag_enabled(name: &str) -> bool {
    std::env::var(name).ok().as_deref().is_none_or(|v| {
        let v = v.trim();
        !(v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("no")
            || v == "0")
    })
}

pub(super) fn env_flag_opt_in(name: &str) -> bool {
    std::env::var(name).ok().as_deref().is_some_and(|v| {
        let v = v.trim();
        v == "1"
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("yes")
    })
}

pub(super) async fn run_failure_hooks(
    storage: &Arc<Storage>,
    node_id: &str,
    content: &str,
    tags: &[String],
    scope: &str,
) -> Option<Value> {
    if !vestige_core::advanced::retroactive_backfill::looks_like_failure(content, tags) {
        return None;
    }
    let mut hooks = Map::new();
    if env_flag_opt_in("VESTIGE_FAILURE_FEEDBACK") {
        match storage.apply_failure_feedback(node_id, chrono::Duration::minutes(30)) {
            Ok(report) => {
                hooks.insert(
                    "failureFeedback".to_string(),
                    serde_json::to_value(report).unwrap_or(Value::Null),
                );
            }
            Err(error) => {
                tracing::warn!(%error, node_id, "post-retrieval failure feedback skipped");
            }
        }
    }
    if env_flag_enabled("VESTIGE_BACKFILL_AUTOFIRE") {
        match super::super::backfill::execute(
            storage,
            Some(json!({ "failure_id": node_id, "scope": scope, "promote": false })),
        )
        .await
        {
            Ok(result) => {
                let causes = result.get("causes").and_then(Value::as_array);
                let promoted = causes.map_or(0, |arr| {
                    arr.iter()
                        .filter(|c| c.get("promoted") == Some(&Value::Bool(true)))
                        .count()
                });
                hooks.insert(
                    "backfill".to_string(),
                    json!({
                        "triggered": result.get("triggered").cloned().unwrap_or(Value::Bool(false)),
                        "causesPromoted": promoted,
                        "candidatesFound": causes.map_or(0, Vec::len),
                        "preview": true,
                        "scope": scope,
                        "evidenceStatus": "hypothesis",
                        "causalityVerified": false,
                    }),
                );
            }
            Err(error) => tracing::warn!(%error, node_id, "live backfill skipped"),
        }
    }
    (!hooks.is_empty()).then_some(Value::Object(hooks))
}

pub(super) struct BatchSettings<'a> {
    pub(super) force_create: bool,
    pub(super) merge_policy: &'a str,
    pub(super) default_scope: &'a str,
}
