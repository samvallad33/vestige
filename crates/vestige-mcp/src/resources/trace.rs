//! `trace://` URI scheme exposing replayable agent-run traces as MCP resources.

use std::sync::Arc;

use serde_json::{Value, json};
use vestige_core::Storage;

#[allow(
    clippy::unused_async,
    reason = "MCP resource handler keeping uniform async read signature"
)]
pub async fn read(storage: &Arc<Storage>, uri: &str) -> Result<String, String> {
    let raw = uri.strip_prefix("trace://").unwrap_or("");
    let path = raw.split_once('?').map_or(raw, |(p, _)| p);

    match path {
        "" | "runs" => read_runs(storage),
        "latest" => read_latest(storage),
        other => match other.strip_suffix("/summary") {
            Some(run_id) => read_summary(storage, run_id),
            None => read_run(storage, other),
        },
    }
}

fn pretty(value: &Value) -> Result<String, String> {
    serde_json::to_string_pretty(value).map_err(|e| e.to_string())
}

fn read_runs(storage: &Arc<Storage>) -> Result<String, String> {
    let runs: Vec<Value> = storage
        .list_agent_runs(50)
        .map_err(|e| e.to_string())?
        .iter()
        .map(summary_json)
        .collect();
    pretty(&json!({ "runs": runs }))
}

fn read_latest(storage: &Arc<Storage>) -> Result<String, String> {
    let run = storage
        .list_agent_runs(1)
        .map_err(|e| e.to_string())?
        .into_iter()
        .next()
        .ok_or_else(|| "No agent runs recorded yet".to_string())?;
    read_run(storage, &run.run_id)
}

fn read_run(storage: &Arc<Storage>, run_id: &str) -> Result<String, String> {
    let events = storage.get_trace(run_id).map_err(|e| e.to_string())?;
    if events.is_empty() {
        return Err(format!("No trace found for run: {run_id}"));
    }
    let summary = storage.get_agent_run(run_id).ok().flatten();
    pretty(&json!({
        "runId": run_id,
        "summary": summary.as_ref().map(summary_json),
        "events": events,
    }))
}

fn read_summary(storage: &Arc<Storage>, run_id: &str) -> Result<String, String> {
    let summary = storage
        .get_agent_run(run_id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("No run: {run_id}"))?;
    pretty(&summary_json(&summary))
}

fn summary_json(s: &vestige_core::AgentRunSummary) -> Value {
    json!({
        "runId": s.run_id,
        "firstTool": s.first_tool,
        "eventCount": s.event_count,
        "retrievedCount": s.retrieved_count,
        "suppressedCount": s.suppressed_count,
        "writeCount": s.write_count,
        "vetoCount": s.veto_count,
        "startedAt": s.started_at,
        "lastAt": s.last_at,
    })
}
