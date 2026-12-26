use super::*;

pub fn parse_evidence(raw: Option<&Value>) -> Result<Vec<ExternalEvidence>, String> {
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    let entries = raw
        .as_array()
        .ok_or("evidence must be an array of {url, sha256, retrievedAt, note}")?;
    if entries.len() > MAX_WEAVE_EVIDENCE {
        return Err(format!(
            "at most {MAX_WEAVE_EVIDENCE} evidence entries per weave"
        ));
    }
    let now_ms = Utc::now().timestamp_millis();
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        let url = entry
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if !(url.starts_with("https://") || url.starts_with("http://"))
            || url.len() > 2048
            || url.chars().any(char::is_whitespace)
        {
            return Err(format!(
                "evidence url must be an http(s) URL of at most 2048 characters: {url:?}"
            ));
        }
        let sha256 = entry
            .get("sha256")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "evidence sha256 must be 64 hex characters (the hash of the fetched content) for {url}"
            ));
        }
        let retrieved = entry
            .get("retrievedAt")
            .and_then(Value::as_str)
            .unwrap_or("");
        let retrieved_at_ms = DateTime::parse_from_rfc3339(retrieved)
            .map_err(|_| format!("evidence retrievedAt must be an RFC 3339 time for {url}"))?
            .timestamp_millis();
        if retrieved_at_ms > now_ms + 300_000 {
            return Err(format!("evidence retrievedAt is in the future for {url}"));
        }
        let note = entry
            .get("note")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|n| !n.is_empty());
        if note.is_some_and(|n| n.chars().count() > 500) {
            return Err(format!(
                "evidence note must be at most 500 characters for {url}"
            ));
        }
        if out.iter().any(|e: &ExternalEvidence| e.sha256 == sha256) {
            return Err(format!("evidence sha256 {sha256} is listed twice"));
        }
        let span = parse_span(entry, url)?;
        out.push(ExternalEvidence {
            url: url.to_string(),
            sha256,
            retrieved_at_ms,
            note: note.map(str::to_owned),
            span_sha256: span.as_ref().map(|s| s.0.clone()),
            span_start: span.as_ref().map(|s| s.1),
            span_end: span.as_ref().map(|s| s.2),
        });
    }
    Ok(out)
}

pub fn weave_closing(
    storage: &Storage,
    first_id: &str,
    second_id: &str,
    outcome_type: &str,
    lens: Option<&str>,
    evidence: &[ExternalEvidence],
    hypothesis_id: Option<&str>,
) -> Result<Value, String> {
    weave_with(
        memory(storage)?.as_ref(),
        first_id,
        second_id,
        outcome_type,
        lens,
        evidence,
        hypothesis_id,
    )
}

pub fn weave_with_evidence(
    storage: &Storage,
    first_id: &str,
    second_id: &str,
    outcome_type: &str,
    lens: Option<&str>,
    evidence: &[ExternalEvidence],
) -> Result<Value, String> {
    weave_closing(
        storage,
        first_id,
        second_id,
        outcome_type,
        lens,
        evidence,
        None,
    )
}

pub(super) fn parse_span(entry: &Value, url: &str) -> Result<Option<(String, u64, u64)>, String> {
    let sha = entry.get("spanSha256").and_then(Value::as_str);
    let start = entry.get("spanStart").and_then(Value::as_u64);
    let end = entry.get("spanEnd").and_then(Value::as_u64);
    if sha.is_none() && start.is_none() && end.is_none() {
        return Ok(None);
    }
    let sha = sha.unwrap_or("").trim().to_ascii_lowercase();
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "evidence spanSha256 must be 64 hex characters for {url}"
        ));
    }
    let (Some(start), Some(end)) = (start, end) else {
        return Err(format!(
            "evidence spanStart and spanEnd are required with spanSha256 for {url}"
        ));
    };
    if end <= start || end - start > 1_000_000 {
        return Err(format!(
            "evidence span must be a non-empty range of at most 1000000 bytes for {url}"
        ));
    }
    Ok(Some((sha, start, end)))
}

pub(super) fn composition_content(
    a: &str,
    b: &str,
    outcome_type: &str,
    lens: &str,
    evidence: &[ExternalEvidence],
) -> String {
    let mut content =
        format!("GhostLink composition of {a} and {b}. Outcome: {outcome_type}. Lens: {lens}.");
    if !evidence.is_empty() {
        content.push_str("\nEvidence:");
        for e in evidence {
            let when = DateTime::from_timestamp_millis(e.retrieved_at_ms)
                .map_or_default(|t| t.to_rfc3339_opts(SecondsFormat::Secs, true));
            let _ = write!(
                content,
                "\n- {} sha256:{} retrieved {when}",
                e.url, e.sha256
            );
            if let (Some(span), Some(start), Some(end)) = (&e.span_sha256, e.span_start, e.span_end)
            {
                let _ = write!(content, " span:{span} [{start},{end})");
            }
            if let Some(note) = &e.note {
                let _ = write!(content, " ({note})");
            }
        }
    }
    content
}

pub(super) fn evidence_json(evidence: &[ExternalEvidence]) -> Value {
    Value::Array(
        evidence
            .iter()
            .map(|e| {
                json!({
                    "url": e.url,
                    "sha256": e.sha256,
                    "retrievedAtMs": e.retrieved_at_ms,
                    "note": e.note,
                    "tag": format!("{EVIDENCE_TAG_PREFIX}{}", e.sha256),
                    "spanSha256": e.span_sha256,
                    "spanStart": e.span_start,
                    "spanEnd": e.span_end,
                })
            })
            .collect(),
    )
}

pub fn weave_with(
    memory: &StrataMemory,
    first_id: &str,
    second_id: &str,
    outcome_type: &str,
    lens: Option<&str>,
    evidence: &[ExternalEvidence],
    hypothesis_id: Option<&str>,
) -> Result<Value, String> {
    if !OUTCOME_TYPES.contains(&outcome_type) {
        return Err(format!("unsupported outcome_type: {outcome_type}"));
    }
    let lens = match lens.map(str::trim) {
        None | Some("") => "unknown",
        Some("bridge") => "bridge",
        Some("divergent") => "divergent",
        Some(other) => {
            return Err(format!(
                "unknown lens '{other}'; use 'bridge' or 'divergent'"
            ));
        }
    };
    let (a, b) = canonical_pair("weave", first_id, second_id)?;
    let mut store = memory.lock();
    for id in [a, b] {
        let record = store
            .get_node(id)
            .filter(retrievable)
            .ok_or_else(|| format!("memory not found or retired: {id}"))?;
        if composition_pair(&record).is_some() {
            return Err(format!(
                "{id} is a composition record; weave composes two memories"
            ));
        }
    }
    let scope = store.node_record(a).map_or_else(
        || vestige_core::DEFAULT_MEMORY_SCOPE.to_string(),
        |r| r.scope.clone(),
    );
    let hypothesis_id = hypothesis_id.map(str::trim).filter(|id| !id.is_empty());
    if let Some(id) = hypothesis_id {
        let record = store
            .get_node(id)
            .filter(retrievable)
            .ok_or_else(|| format!("hypothesis not found or retired: {id}"))?;
        if !hypothesis_record(&record) {
            return Err(format!("{id} is not a sealed GhostLink hypothesis"));
        }
        let parents = hypothesis_parents(&record)
            .ok_or_else(|| format!("{id} does not name the pair it was sealed for"))?;
        if parents != (a.to_string(), b.to_string()) {
            return Err(format!(
                "hypothesis {id} was sealed for {} and {}, not {a} and {b}",
                parents.0, parents.1
            ));
        }
        let closes = format!("closes:{id}");
        if store
            .get_all_nodes_in_scope(&scope)
            .iter()
            .any(|n| n.tags.iter().any(|t| t == &closes))
        {
            return Err(format!("hypothesis {id} is already closed"));
        }
    }
    let content = composition_content(a, b, outcome_type, lens, evidence);
    let tags: Vec<String> = [
        GHOSTLINK_TAG.to_string(),
        WEAVE_TAG.to_string(),
        format!("{OUTCOME_TAG_PREFIX}{outcome_type}"),
        format!("{LENS_TAG_PREFIX}{lens}"),
    ]
    .into_iter()
    .chain(
        evidence
            .iter()
            .map(|e| format!("{EVIDENCE_TAG_PREFIX}{}", e.sha256)),
    )
    .chain(evidence.iter().filter_map(|e| {
        e.span_sha256
            .as_ref()
            .map(|s| format!("{SPAN_TAG_PREFIX}{s}"))
    }))
    .chain(hypothesis_id.map(|id| format!("closes:{id}")))
    .collect();
    verify_payload_clean("weave", "composition/evidence", &content, &tags)?;
    let now = Utc::now().timestamp_millis();
    let (record_id, record_effect) = store
        .ingest_in_scope_with_receipt(
            strata::store::IngestInput {
                content,
                source: Some(SourceKey {
                    system: weave_source(a, b),
                    project: String::new(),
                    id: String::new(),
                }),
                source_updated_at_ms: None,
                node_type: COMPOSITION_NODE_TYPE.to_string(),
                tags,
                created_at_ms: Some(now),
                valid_from_ms: None,
                valid_until_ms: None,
            },
            &scope,
        )
        .map_err(|err| map_store(err).to_string())?;
    let mut receipts = vec![json!({
        "write": "composition_record",
        "id": record_id,
        "receiptId": receipt_id_for(record_effect),
    })];
    let make_edge = |target: &str, kind: EdgeKind| ConnectionRecord {
        source_id: record_id.clone(),
        target_id: target.to_string(),
        strength_milli: 1000,
        link_type: kind.as_str().to_string(),
        meta_sha: None,
        created_at_ms: now,
        activation_count: 0,
    };
    for member in [a, b] {
        match store.save_connection(&make_edge(member, EdgeKind::DerivedFrom)) {
            Ok(effect) => receipts.push(json!({
                "write": "derived_from",
                "source": record_id,
                "target": member,
                "receiptId": receipt_id_for(effect),
            })),
            Err(err) => {
                return Err(format!(
                    "weave recorded {record_id} ({}) but its derived_from edge to {member} was not admitted: {}; the record weaves nothing until the pair is woven again",
                    receipt_id_for(record_effect),
                    map_store(err)
                ));
            }
        }
    }
    if let Some(id) = hypothesis_id {
        let entry = match store.save_connection(&make_edge(id, EdgeKind::EvidenceOf)) {
            Ok(effect) => json!({
                "write": "evidence_of", "source": record_id, "target": id, "receiptId": receipt_id_for(effect),
            }),
            Err(err) => json!({
                "write": "evidence_of", "source": record_id, "target": id, "error": map_store(err).to_string(),
            }),
        };
        receipts.push(entry);
    }
    let snapshot = store.ghost_snapshot(PoolFilter::default());
    let mut pair_records: Vec<&CompositionRecord> = snapshot
        .records()
        .iter()
        .filter(|r| r.complete && r.first_id == a && r.second_id == b)
        .collect();
    newest_first(&mut pair_records);
    let mut pair_outcomes: Vec<String> = pair_records
        .iter()
        .filter_map(|r| r.outcome_type.clone())
        .collect();
    pair_outcomes.sort();
    pair_outcomes.dedup();
    let records_json: Vec<Value> = pair_records
        .iter()
        .map(|r| record_json(&store, r))
        .collect();
    Ok(json!({
        "mode": "weave",
        "decision": "woven",
        "evidence": evidence_json(evidence),
        "nodeId": record_id,
        "recordId": record_id,
        "firstId": a,
        "secondId": b,
        "outcomeType": outcome_type,
        "lens": lens,
        "hypothesisId": hypothesis_id,
        "scope": scope,
        "receipts": receipts,
        "pairRecords": records_json,
        "pairOutcomes": pair_outcomes,
        "outcomeSignal": outcome_signal(&pair_outcomes),
        "headSeq": snapshot.head_seq(),
        "note": "The pair is woven: both lenses now exclude it, and each member's typed profile gains this record through derived_from. Suppress or undo the record to unweave it.",
    }))
}
