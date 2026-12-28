use super::{
    INTENTION_GRAPH_ALGORITHM_VERSION, INTENTION_GRAPH_SCHEMA_VERSION,
    MAX_ATTENTION_INTERVAL_SECONDS, MAX_CONFLICT_KEYS, MAX_DESCRIPTION_BYTES, MAX_EVENT_RECEIPTS,
    MAX_EVENTS_PER_OBSERVATION, MAX_ID_BYTES, MAX_PLANS, MAX_REQUIREMENTS_PER_PLAN,
    MAX_SOURCE_KEY_BYTES, MAX_SOURCES, MAX_TEXT_BYTES, Value, json,
};

pub(super) fn closed_obj(title: Option<&str>, required: &[&str], properties: Value) -> Value {
    let mut map = serde_json::Map::new();
    if let Some(t) = title {
        map.insert("title".to_owned(), json!(t));
    }
    map.insert("type".to_owned(), json!("object"));
    map.insert("required".to_owned(), json!(required));
    map.insert("properties".to_owned(), properties);
    map.insert("additionalProperties".to_owned(), Value::Bool(false));
    Value::Object(map)
}

/// Public JSON Schema for the nested command payload.
pub fn schema() -> Value {
    let id_str = bounded_string_schema(MAX_ID_BYTES);
    let desc_str = bounded_string_schema(MAX_DESCRIPTION_BYTES);
    let text_str = bounded_string_schema(MAX_TEXT_BYTES);
    let interval_int =
        json!({ "type": "integer", "minimum": 0, "maximum": MAX_ATTENTION_INTERVAL_SECONDS });
    let pos_int = json!({ "type": "integer", "minimum": 1 });
    let dt_str = json!({ "type": "string", "format": "date-time" });
    let conflicts = bounded_string_array_schema(MAX_CONFLICT_KEYS, MAX_ID_BYTES);

    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Vestige Intention Evidence Lifecycle",
        "schema_version": INTENTION_GRAPH_SCHEMA_VERSION,
        "algorithm_version": INTENTION_GRAPH_ALGORITHM_VERSION,
        "type": "object",
        "oneOf": [
            closed_obj(Some("plan"), &["action", "id", "description"], json!({
                "action": { "const": "plan" },
                "id": id_str,
                "description": desc_str,
                "priority": priority_schema(),
                "requirements": requirements_schema(),
                "min_attention_interval_seconds": interval_int,
                "conflict_keys": conflicts,
            })),
            closed_obj(Some("revise"), &["action", "id", "expected_version"], json!({
                "action": { "const": "revise" },
                "id": id_str,
                "expected_version": pos_int,
                "description": desc_str,
                "priority": priority_schema(),
                "requirements": requirements_schema(),
                "min_attention_interval_seconds": interval_int,
                "conflict_keys": conflicts,
            })),
            closed_obj(Some("observe"), &["action", "event_id", "source_key", "source_revision"], json!({
                "action": { "const": "observe" },
                "event_id": id_str,
                "source_key": bounded_string_schema(MAX_SOURCE_KEY_BYTES),
                "source_revision": pos_int,
                "value": evidence_value_schema(true),
                "observed_events": bounded_string_array_schema(MAX_EVENTS_PER_OBSERVATION, MAX_ID_BYTES),
                "covered_events": bounded_string_array_schema(MAX_EVENTS_PER_OBSERVATION, MAX_ID_BYTES),
                "coverage_start": dt_str,
                "coverage_end": dt_str,
            })),
            closed_obj(Some("evaluate"), &["action"], json!({ "action": { "const": "evaluate" }, "id": id_str })),
            closed_obj(Some("explain"), &["action", "id"], json!({ "action": { "const": "explain" }, "id": id_str })),
            closed_obj(Some("portfolio"), &["action"], json!({ "action": { "const": "portfolio" } })),
            closed_obj(Some("complete"), &["action", "id", "expected_version", "basis"], json!({
                "action": { "const": "complete" },
                "id": id_str,
                "expected_version": pos_int,
                "basis": {
                    "oneOf": [
                        closed_obj(None, &["type", "report"], json!({
                            "type": { "const": "user_report" },
                            "report": text_str,
                        })),
                        closed_obj(None, &["type", "requirement_ids"], json!({
                            "type": { "const": "evidence" },
                            "requirement_ids": bounded_string_array_schema(MAX_REQUIREMENTS_PER_PLAN, MAX_ID_BYTES),
                        })),
                    ]
                }
            })),
            closed_obj(Some("cancel"), &["action", "id", "expected_version", "reason"], json!({
                "action": { "const": "cancel" },
                "id": id_str,
                "expected_version": pos_int,
                "reason": text_str,
            })),
            closed_obj(Some("acknowledge"), &["action", "queue_id"], json!({
                "action": { "const": "acknowledge" },
                "queue_id": id_str,
            })),
        ],
        "semantics": {
            "evidence_provenance": "caller_asserted",
            "evaluation_records": "deterministic labels, not cryptographic proof or authorization",
            "absence": "requires an elapsed explicit requirement window plus complete source coverage of that window and named event",
            "external_effects": "never performed or authorized by this engine, including purchases",
            "journal": "caller-owned; replay accepts timestamped commands",
        },
        "limits": {
            "plans": MAX_PLANS,
            "requirements_per_plan": MAX_REQUIREMENTS_PER_PLAN,
            "sources": MAX_SOURCES,
            "event_receipts": MAX_EVENT_RECEIPTS,
        }
    })
}

pub(super) fn requirements_schema() -> Value {
    let id_str = bounded_string_schema(MAX_ID_BYTES);
    let src_str = bounded_string_schema(MAX_SOURCE_KEY_BYTES);
    let val_schema = evidence_value_schema(false);
    json!({
        "type": "array",
        "maxItems": MAX_REQUIREMENTS_PER_PLAN,
        "items": {
            "oneOf": [
                closed_obj(Some("evidence"), &["type", "id", "source_key", "condition"], json!({
                    "type": { "const": "evidence" },
                    "id": id_str,
                    "source_key": src_str,
                    "memory_id": id_str,
                    "condition": {
                        "oneOf": [
                            closed_obj(None, &["op"], json!({ "op": { "const": "exists" } })),
                            closed_obj(None, &["op", "value"], json!({ "op": { "const": "equals" }, "value": val_schema })),
                            closed_obj(None, &["op", "value"], json!({ "op": { "const": "not_equals" }, "value": val_schema })),
                        ]
                    }
                })),
                closed_obj(Some("event"), &["type", "id", "source_key", "event", "expectation"], json!({
                    "type": { "const": "event" },
                    "id": id_str,
                    "source_key": src_str,
                    "memory_id": id_str,
                    "event": id_str,
                    "expectation": { "enum": ["occurred", "absent"] },
                    "window_start": { "type": "string", "format": "date-time" },
                    "window_end": { "type": "string", "format": "date-time" },
                    "grace_seconds": { "type": "integer", "minimum": 0, "maximum": MAX_ATTENTION_INTERVAL_SECONDS },
                })),
                closed_obj(Some("plan_fulfilled"), &["type", "id", "plan_id"], json!({
                    "type": { "const": "plan_fulfilled" },
                    "id": id_str,
                    "plan_id": id_str,
                })),
            ]
        }
    })
}

pub(super) fn priority_schema() -> Value {
    json!({ "enum": ["low", "normal", "high", "critical"] })
}

pub(super) fn evidence_value_schema(nullable: bool) -> Value {
    let mut variants = vec![
        json!({ "type": "boolean" }),
        json!({ "type": "integer", "minimum": i64::MIN, "maximum": i64::MAX }),
        bounded_string_schema(MAX_TEXT_BYTES),
    ];
    if nullable {
        variants.push(json!({ "type": "null" }));
    }
    json!({ "oneOf": variants })
}

pub(super) fn bounded_string_schema(max_length: usize) -> Value {
    json!({ "type": "string", "minLength": 1, "maxLength": max_length })
}

pub(super) fn bounded_string_array_schema(max_items: usize, max_length: usize) -> Value {
    json!({
        "type": "array",
        "maxItems": max_items,
        "uniqueItems": true,
        "items": bounded_string_schema(max_length),
    })
}
