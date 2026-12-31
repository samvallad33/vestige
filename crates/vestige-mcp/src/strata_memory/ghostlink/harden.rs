use super::{
    HARDEN_SOURCE_PREFIX, HardenSeed, HashMap, SourceKey, Storage, StrataMemory, Utc, Value,
    blocking_secrets_in, json, map_store, memory, preview, receipt_id_for, retrievability_of,
    retrievable, similarity,
};

pub fn predict(storage: &Storage, context: Option<&Value>) -> Result<Value, String> {
    let has_topics = context
        .and_then(|c| c.get("current_topics"))
        .and_then(Value::as_array)
        .is_some_and(|ts| {
            ts.iter()
                .any(|t| t.as_str().is_some_and(|s| !s.trim().is_empty()))
        });
    if has_topics {
        return Err(similarity("predict current_topics").to_string());
    }
    let memory = memory(storage)?;
    let store = memory.lock();
    let file = context
        .and_then(|c| c.get("current_file"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|f| !f.is_empty());
    let mut predictions: Vec<(f64, String, Value)> = Vec::new();
    if let Some(file) = file {
        for record in store.node_map().values().filter(|r| retrievable(r)) {
            if let Some(anchor) = store
                .anchors_for(&record.id)
                .into_iter()
                .find(|a| a.file_path == file)
            {
                let retention = retrievability_of(&store, &record.id);
                predictions.push((
                    retention,
                    record.id.clone(),
                    json!({
                        "memory_id": record.id,
                        "content_preview": preview(&record.content),
                        "confidence": retention,
                        "reasoning": "code anchor on current_file (exact path)",
                        "anchorId": anchor.id,
                        "symbol": anchor.symbol,
                    }),
                ));
            }
        }
    }
    predictions.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let predictions: Vec<Value> = predictions
        .into_iter()
        .take(20)
        .map(|(_, _, v)| v)
        .collect();
    Ok(json!({
        "predictions": predictions,
        "suggestions": [],
        "speculative": [],
        "top_interests": [],
        "prediction_accuracy": Value::Null,
        "predict_degraded": false,
        "basis": "Strata: exact code anchors on context.current_file, ranked by FSRS retention. The learned interest model (query text) is not consulted, and current_topics returns similarity_disabled.",
    }))
}

pub fn harden(storage: &Storage, seeds: &[HardenSeed]) -> Result<Vec<Value>, String> {
    Ok(harden_with(memory(storage)?.as_ref(), seeds))
}

pub fn harden_with(memory: &StrataMemory, seeds: &[HardenSeed]) -> Vec<Value> {
    let mut store = memory.lock();
    let now = Utc::now().timestamp_millis();
    let mut present: HashMap<String, String> = HashMap::new();
    for record in store.nodes().into_iter().filter(retrievable) {
        if let Some(key) = &record.source
            && key.system.starts_with(HARDEN_SOURCE_PREFIX)
            && key.project.is_empty()
        {
            present
                .entry(key.system.clone())
                .or_insert_with(|| record.id.clone());
        }
    }
    seeds
        .iter()
        .map(|seed| {
            let source = format!("{HARDEN_SOURCE_PREFIX}{}", seed.law_id);
            if let Some(id) = present.get(&source) {
                return json!({
                    "lawId": seed.law_id,
                    "name": seed.name,
                    "decision": "already_present",
                    "id": id,
                    "receiptId": store.origin_seq(id).map(receipt_id_for),
                });
            }
            let mut all_texts = vec![seed.law_id.as_str(), seed.name.as_str(), seed.content.as_str()];
            all_texts.extend(seed.tags.iter().map(String::as_str));
            if let Some(bad_u) = all_texts.iter().find_map(|t| {
                crate::tools::bot_fleet::scan_concealed_unicode(t).into_iter().next()
            }) {
                return json!({
                    "lawId": seed.law_id,
                    "name": seed.name,
                    "decision": "failed",
                    "error": format!("UNICODE_CONCEALMENT_REJECTED: {} ({})", bad_u.kind, bad_u.codepoint),
                });
            }
            let secrets = blocking_secrets_in(all_texts);
            if !secrets.is_empty() {
                return json!({
                    "lawId": seed.law_id,
                    "name": seed.name,
                    "decision": "failed",
                    "error": format!("law text looks like a secret ({}); not written", secrets.join(", ")),
                });
            }
            match store.ingest_in_scope_with_receipt(
                strata::store::IngestInput {
                    content: seed.content.clone(),
                    source: Some(SourceKey {
                        system: source,
                        project: String::new(),
                        id: seed.law_id.clone(),
                    }),
                    source_updated_at_ms: None,
                    node_type: "pattern".to_string(),
                    tags: seed.tags.clone(),
                    created_at_ms: Some(now),
                    valid_from_ms: None,
                    valid_until_ms: None,
                },
                vestige_core::DEFAULT_MEMORY_SCOPE,
            ) {
                Ok((id, effect)) => json!({
                    "lawId": seed.law_id,
                    "name": seed.name,
                    "decision": "seeded",
                    "id": id,
                    "receiptId": receipt_id_for(effect),
                }),
                Err(err) => json!({
                    "lawId": seed.law_id,
                    "name": seed.name,
                    "decision": "failed",
                    "error": map_store(err).to_string(),
                }),
            }
        })
        .collect()
}
