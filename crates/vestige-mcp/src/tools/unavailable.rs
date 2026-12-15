//! Uniform `status: "unavailable"` payloads and refusals for capabilities omitted on Strata.

use serde_json::{Value, json};

pub const EMBEDDINGS_UNAVAILABLE: &str = "embeddings_unavailable";
pub const SIMILARITY_DISABLED: &str = "similarity_disabled";
pub const SYNAPTIC_CAPTURE_UNAVAILABLE: &str = "synaptic_capture_unavailable";
pub const CONSOLIDATE_NOOP: &str = "every consolidate phase (all, lifecycle, logs) is a no-op on a Strata log, so nothing would be decayed, promoted, pruned, merged or embedded, and the zeros a no-op returns would read as a completed pass; maintain action='dream' replays recorded edges and folds one FSRS review per endpoint";

pub fn tag_suggestions_on_strata(scope: &str) -> Value {
    json!({
        "status": "unavailable",
        "reason": SIMILARITY_DISABLED,
        "scope": scope,
    })
}

pub fn synaptic_capture_on_strata() -> Value {
    json!({
        "status": "unavailable",
        "reason": SYNAPTIC_CAPTURE_UNAVAILABLE,
        "detail": "A Strata log records no synaptic tags or capture events in 4.x, so no capture is claimed. The write was admitted and has its own receipt.",
        "durable": false,
        "tagPersisted": false,
    })
}

pub fn withheld_in_4_0(what: &str, why: &str) -> String {
    format!("unavailable_in_4_0: {what} is not available on Strata in Vestige 4.0: {why}.")
}

pub fn part(reason: &str, detail: &str) -> Value {
    json!({
        "status": "unavailable",
        "reason": reason,
        "detail": detail,
    })
}

pub fn is_unavailable(value: &Value) -> bool {
    value.get("status").and_then(Value::as_str) == Some("unavailable")
}
