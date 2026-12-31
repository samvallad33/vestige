use super::{
    Arc, BTreeMap, MemoryTraceEvent, REDACTED_SMART_INGEST_SECRET_ARGS_HASH, Storage,
    SuppressReason, Utc, Value, VestigeEvent, WriteSource, broadcast, fnv1a_hex,
    has_blocking_secret, is_write_decision, json,
};

/// Derive the run id for a tool call (`runId`/`run_id` arg if present, else fresh `run_<uuid>`).
pub fn run_id_for(args: &Option<Value>) -> String {
    if let Some(a) = args {
        for key in ["runId", "run_id"] {
            if let Some(s) = a.get(key).and_then(Value::as_str)
                && !s.is_empty()
            {
                return s.to_string();
            }
        }
    }
    format!("run_{}", uuid::Uuid::new_v4().simple())
}

pub(super) fn hash_args_ref(args: Option<&Value>) -> String {
    let bytes = args
        .and_then(|v| serde_json::to_vec(v).ok())
        .unwrap_or_default();
    fnv1a_hex(&bytes)
}

pub fn hash_args(args: &Option<Value>) -> String {
    hash_args_ref(args.as_ref())
}

pub(super) fn trace_args_hash(tool: &str, args: Option<&Value>) -> String {
    if matches!(
        tool,
        "smart_ingest"
            | "fossilize"
            | "ingest"
            | "session_checkpoint"
            | "curate"
            | "memory"
            | "session"
            | "intention"
    ) && value_has_blocking_secret(args)
    {
        return REDACTED_SMART_INGEST_SECRET_ARGS_HASH.to_string();
    }
    hash_args_ref(args)
}

pub(super) fn value_has_blocking_secret(val: Option<&Value>) -> bool {
    let Some(val) = val else {
        return false;
    };
    match val {
        Value::String(s) => has_blocking_secret(s),
        Value::Array(arr) => arr.iter().any(|item| value_has_blocking_secret(Some(item))),
        Value::Object(map) => map
            .iter()
            .any(|(k, v)| has_blocking_secret(k) || value_has_blocking_secret(Some(v))),
        _ => false,
    }
}

/// Persist one trace event and broadcast it to the dashboard (best-effort).
pub fn record(
    storage: &Arc<Storage>,
    event_tx: Option<&broadcast::Sender<VestigeEvent>>,
    event: MemoryTraceEvent,
) {
    if crate::strata_memory::is_strata_backend(storage.as_ref()) {
        return;
    }
    let event = event.with_at(Utc::now().timestamp_millis());
    let seq = match storage.append_trace_event(&event) {
        Ok(seq) => seq,
        Err(e) => {
            tracing::warn!("trace append failed: {e}");
            return;
        }
    };
    if let Some(tx) = event_tx {
        let _ = tx.send(VestigeEvent::TraceEvent {
            run_id: event.run_id().to_string(),
            seq,
            event,
            timestamp: Utc::now(),
        });
    }
}

/// Record the opening `mcp.call` event for a tool invocation.
pub fn record_call(
    storage: &Arc<Storage>,
    event_tx: Option<&broadcast::Sender<VestigeEvent>>,
    run_id: &str,
    tool: &str,
    args: &Option<Value>,
) {
    record(
        storage,
        event_tx,
        MemoryTraceEvent::McpCall {
            run_id: run_id.to_string(),
            tool: tool.to_string(),
            args_hash: trace_args_hash(tool, args.as_ref()),
            at: 0,
        },
    );
}

/// Inspect a successful tool result and record downstream trace events.
pub fn record_result(
    storage: &Arc<Storage>,
    event_tx: Option<&broadcast::Sender<VestigeEvent>>,
    run_id: &str,
    tool: &str,
    result: &Value,
) {
    for receipt_id in extract_embedded_receipt_ids(result) {
        let _ = storage.link_receipt_to_run(&receipt_id, run_id);
    }

    let (ids, activation) = extract_retrieved(result);
    if !ids.is_empty() {
        record(
            storage,
            event_tx,
            MemoryTraceEvent::MemoryRetrieve {
                run_id: run_id.to_string(),
                ids,
                activation,
                at: 0,
            },
        );
    }

    for (id, reason) in extract_suppressed(result) {
        record(
            storage,
            event_tx,
            MemoryTraceEvent::MemorySuppress {
                run_id: run_id.to_string(),
                id,
                reason,
                at: 0,
            },
        );
    }

    for (id, decision) in extract_writes(result) {
        record(
            storage,
            event_tx,
            MemoryTraceEvent::MemoryWrite {
                run_id: run_id.to_string(),
                id,
                diff: json!({ "decision": decision }),
                source: WriteSource::Agent,
                at: 0,
            },
        );
    }

    for (ids, winner_id, detail) in extract_contradictions(result) {
        record(
            storage,
            event_tx,
            MemoryTraceEvent::ContradictionDetected {
                run_id: run_id.to_string(),
                ids,
                winner_id,
                detail,
                at: 0,
            },
        );
    }

    if let Some((claim, evidence_ids, confidence)) = extract_veto(result) {
        record(
            storage,
            event_tx,
            MemoryTraceEvent::SanhedrinVeto {
                run_id: run_id.to_string(),
                claim,
                evidence_ids,
                confidence,
                at: 0,
            },
        );
    }

    let proposal_ids = extract_dream_proposals(result, tool);
    if !proposal_ids.is_empty() {
        record(
            storage,
            event_tx,
            MemoryTraceEvent::DreamPatch {
                run_id: run_id.to_string(),
                proposal_ids,
                at: 0,
            },
        );
    }
}

pub(super) fn extract_embedded_receipt_ids(result: &Value) -> Vec<String> {
    fn push_unique(id: &str, out: &mut Vec<String>) {
        if !out.iter().any(|existing| existing == id) {
            out.push(id.to_string());
        }
    }
    fn push_from_item(item: &Value, out: &mut Vec<String>) {
        if let Some(capture) = item.get("synapticCapture") {
            if let Some(id) = capture.get("receiptId").and_then(Value::as_str) {
                push_unique(id, out);
            }
            if let Some(forward) = capture.get("forwardReceipts").and_then(Value::as_array) {
                for pair in forward {
                    if let Some(id) = pair.get("receiptId").and_then(Value::as_str) {
                        push_unique(id, out);
                    }
                }
            }
        }
    }

    let mut out = Vec::new();
    push_from_item(result, &mut out);
    if let Some(items) = result.get("results").and_then(Value::as_array) {
        for item in items {
            push_from_item(item, &mut out);
        }
    }
    out
}

pub(super) fn extract_retrieved(result: &Value) -> (Vec<String>, BTreeMap<String, f64>) {
    let mut ids = Vec::new();
    let mut activation = BTreeMap::new();
    if let Some(arr) = result.get("results").and_then(Value::as_array) {
        for item in arr {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                ids.push(id.to_string());
                if let Some(a) = item
                    .get("activation")
                    .or_else(|| item.get("score"))
                    .and_then(Value::as_f64)
                {
                    activation.insert(id.to_string(), a);
                }
            }
        }
    }
    if ids.is_empty()
        && let Some(arr) = result.get("evidence").and_then(Value::as_array)
    {
        for item in arr {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                ids.push(id.to_string());
                if let Some(t) = item.get("trust").and_then(Value::as_f64) {
                    activation.insert(id.to_string(), t);
                }
            }
        }
    }
    (ids, activation)
}

pub(super) fn extract_suppressed(result: &Value) -> Vec<(String, SuppressReason)> {
    let mut out = Vec::new();
    if let Some(arr) = result
        .get("receipt")
        .and_then(|r| r.get("suppressed"))
        .and_then(Value::as_array)
    {
        for item in arr {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                let reason = item
                    .get("reason")
                    .and_then(Value::as_str)
                    .map_or(SuppressReason::LowTrust, parse_suppress_reason);
                out.push((id.to_string(), reason));
            }
        }
    }
    if let Some(arr) = result.get("superseded").and_then(Value::as_array) {
        for item in arr {
            if let Some(id) = item
                .get("id")
                .and_then(Value::as_str)
                .or_else(|| item.as_str())
            {
                out.push((id.to_string(), SuppressReason::Contradicted));
            }
        }
    }
    out
}

pub(super) fn parse_suppress_reason(s: &str) -> SuppressReason {
    match s {
        "decayed" => SuppressReason::Decayed,
        "contradicted" => SuppressReason::Contradicted,
        "privacy" => SuppressReason::Privacy,
        "competition" => SuppressReason::Competition,
        _ => SuppressReason::LowTrust,
    }
}

pub(super) fn extract_writes(result: &Value) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let push = |out: &mut Vec<(String, String)>, item: &Value| {
        let label = item
            .get("decision")
            .or_else(|| item.get("action"))
            .and_then(Value::as_str);
        let id = item
            .get("nodeId")
            .or_else(|| item.get("id"))
            .and_then(Value::as_str);
        if let (Some(label), Some(id)) = (label, id)
            && is_write_decision(label)
        {
            out.push((id.to_string(), label.to_string()));
        }
    };
    push(&mut out, result);
    if let Some(arr) = result.get("results").and_then(Value::as_array) {
        for item in arr {
            push(&mut out, item);
        }
    }
    out
}

pub(super) fn extract_contradictions(result: &Value) -> Vec<(Vec<String>, Option<String>, String)> {
    let Some(arr) = result.get("contradictions").and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|item| {
            let s = item.get("stronger")?.get("id")?.as_str()?;
            let w = item.get("weaker")?.get("id")?.as_str()?;
            let detail = format!(
                "Contradiction: kept {s} over {w}{}",
                item.get("topic_overlap")
                    .and_then(Value::as_f64)
                    .map_or_default(|o| format!(" (topic overlap {:.0}%)", o * 100.0))
            );
            Some((
                vec![s.to_string(), w.to_string()],
                Some(s.to_string()),
                detail,
            ))
        })
        .collect()
}

pub(super) fn extract_veto(result: &Value) -> Option<(String, Vec<String>, f64)> {
    let veto = result.get("veto").or_else(|| result.get("sanhedrin"))?;
    let claim = veto
        .get("claim")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if claim.is_empty() {
        return None;
    }
    let evidence_ids = veto
        .get("evidenceIds")
        .or_else(|| veto.get("evidence_ids"))
        .and_then(Value::as_array)
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        });
    let confidence = veto
        .get("confidence")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    Some((claim, evidence_ids, confidence))
}

pub(super) fn extract_dream_proposals(result: &Value, tool: &str) -> Vec<String> {
    if tool != "dream" && tool != "consolidate" {
        return Vec::new();
    }
    let mut out = Vec::new();
    for key in ["proposalIds", "proposals", "connections"] {
        if let Some(arr) = result.get(key).and_then(Value::as_array) {
            for item in arr {
                if let Some(id) = item
                    .get("id")
                    .and_then(Value::as_str)
                    .or_else(|| item.as_str())
                {
                    out.push(id.to_string());
                }
            }
        }
    }
    if let Some(arr) = result.get("insights").and_then(Value::as_array) {
        for (i, item) in arr.iter().enumerate() {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                out.push(id.to_string());
                continue;
            }
            let kind = item
                .get("insight_type")
                .and_then(Value::as_str)
                .unwrap_or("insight");
            let src = item
                .get("source_memories")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(|s| s.chars().take(8).collect::<String>())
                        .collect::<Vec<_>>()
                        .join("+")
                })
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("idx{i}"));
            out.push(format!("dream:{kind}:{src}"));
        }
    }
    out
}
