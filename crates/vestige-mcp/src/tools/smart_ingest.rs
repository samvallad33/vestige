//! Smart Ingest Tool — proof-carrying memory admission with idempotency (`intent_id`),
//! canonical-hash duplicate reinforcement (`echo` + `evidence_of`), validity inference,
//! declared links, auto-connect, and cognitive pre/post-ingest hooks.

use crate::cognitive::CognitiveEngine;
use crate::strata_memory;
use chrono::{DateTime, NaiveDate, TimeZone, Utc};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use tokio::sync::Mutex;
use vestige_core::{
    DEFAULT_MEMORY_SCOPE, ImportanceContext, ImportanceEvent, ImportanceEventType, IngestInput,
    SecretPolicy, SourceEnvelope, Storage, StorageError, SynapticSignalSnapshot, scan_secrets,
};

#[path = "smart_ingest/batch.rs"]
mod batch;
#[path = "smart_ingest/intents.rs"]
mod intents;
#[path = "smart_ingest/respond.rs"]
mod respond;
#[path = "smart_ingest/verbose.rs"]
mod verbose;
use batch::{execute_batch, run_post_ingest_with_snapshot};
pub use intents::*;
use respond::{
    IntentRecord, attach_intent_record, build_source_envelope, compact_proof_response,
    enrich_create_response, intent_replay_response, lean_response, reinforce_duplicate,
    scope_credential_refusal, score_cognitive_and_intent,
};
use verbose::{BatchSettings, execute_verbose};

const DEFAULT_STATE_TTL_DAYS: i64 = 30;
const MERGE_PREVIEW_CHARS: usize = 240;
const LEAN_ENTITY_SPANS: usize = 8;
const MAX_DECLARED_LINKS: usize = 16;
const MAX_ECHO_TAGS: usize = 16;
const AUTO_CONNECT_PAIRS_SHOWN: usize = 5;
const MAX_RESPONSE_ENTITY_SPANS: usize = 32;
const CAPTURE_COMPOSITE_FLOOR: f64 = 0.65;
const CAPTURE_NODE_TYPES: &[&str] = &[
    "decision",
    "error",
    "bug",
    "rule",
    "preference",
    "correction",
];

type PendingLinks = Vec<(Option<usize>, Vec<(strata_memory::DeclaredLink, String)>)>;

fn set_field(target: &mut Value, key: &str, val: Value) {
    if let Some(obj) = target.as_object_mut() {
        obj.insert(key.to_string(), val);
    }
}

fn intent_id_property() -> Value {
    json!({
        "type": "string",
        "maxLength": 128,
        "pattern": "^[A-Za-z0-9._:-]+$",
        "description": "Idempotency key for this write. Replaying an intent_id already recorded in this scope returns the first outcome (decision 'replay', replayOf set) and performs no write of any kind, whatever the new bytes say; the response's requestCanonicalHash makes a divergent replay visible."
    })
}

pub fn schema() -> Value {
    let mut s = json!({
        "type": "object",
        "properties": {
            "content": { "type": "string", "description": "What to remember (single mode). Strata admits it as a new memory; the legacy engine compares it with existing memories." },
            "node_type": { "type": "string", "description": "fact, concept, event, person, place, note, pattern, decision, or state. 'state' snapshots expire after VESTIGE_STATE_TTL_DAYS (default 30) unless validUntil is set, then rank last with currentlyValid=false.", "default": "fact" },
            "tags": { "type": "array", "items": { "type": "string" }, "description": "Tags, stored exactly as given. Legacy engine only: near-miss same-scope tag suggestions come back, never auto-applied." },
            "source": { "type": "string", "description": "Source or reference for this knowledge" },
            "scope": { "type": "string", "description": "Project namespace (default 'user')." },
            "validFrom": { "type": "string", "description": "When the fact becomes true (RFC3339 or YYYY-MM-DD). Omitted: one unambiguous 'as of DATE' phrase is inferred." },
            "validUntil": { "type": "string", "description": "When the fact stops being true (RFC3339 or YYYY-MM-DD, after validFrom)." },
            "forceCreate": { "type": "boolean", "description": "Legacy engine only: create even when a merge would apply. Strata always creates.", "default": false },
            "allowSecrets": { "type": "boolean", "description": "Store a detected credential for this item. Dangerous; redact or store a reference instead.", "default": false },
            "previewTagSuggestions": { "type": "boolean", "description": "Read-only preflight: inferred validity, plus tag suggestions on the legacy engine only; nothing stored.", "default": false },
            "acceptedTagSuggestions": { "type": "object", "additionalProperties": { "type": "string" }, "description": "Legacy engine only: accepted input-tag to existing-tag mappings from a preflight; revalidated before ingest." },
            "batchMergePolicy": { "type": "string", "enum": ["force_create", "smart"], "description": "Batch only. 'smart' (default): an item whose text already exists in the scope reinforces it with an echo. 'force_create' stores every item as a new memory.", "default": "smart" },
            "role": { "type": "string", "description": "CLAIMED role for provenance (e.g. 'qa', 'architect'). Claims never override the process identity and never self-grant authority: the operator-controlled policy resolves the effective role, and unregistered claims stay neutral at 1.0. The response 'actor' block reports the resolution." },
            "intent_id": intent_id_property(),
            "links": {
                "type": "array",
                "maxItems": 16,
                "description": "Typed links from this memory to existing memories in the same scope, each written through the gate with its own receipt. derived_from: this memory derives from it. evidence_of: this memory is evidence about it. closes: this memory closes it (an issue, a failure). supersedes: this memory fully replaces it (for corrections prefer the review-gated corrects path). reopened: this memory is a later failure on the same exact handle after a close. Strata only.",
                "items": {
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "enum": ["derived_from", "evidence_of", "closes", "supersedes", "reopened"]},
                        "to": {"type": "string", "description": "Exact id of an existing memory"}
                    },
                    "required": ["kind", "to"]
                }
            },
            "items": {
                "type": "array",
                "description": "Batch: up to 20 items with the same fields as single mode, each force-created unless batchMergePolicy='smart'. For session end or before compaction.",
                "maxItems": 20,
                "items": {
                    "type": "object",
                    "properties": {
                        "content": { "type": "string" },
                        "links": { "type": "array", "maxItems": 16, "description": "Typed links from this item, as in single mode", "items": {"type": "object"} },
                        "tags": { "type": "array", "items": { "type": "string" } },
                        "node_type": { "type": "string", "default": "fact" },
                        "source": { "type": "string" },
                        "scope": { "type": "string" },
                        "validFrom": { "type": "string" },
                        "validUntil": { "type": "string" },
                        "forceCreate": { "type": "boolean", "default": false },
                        "allowSecrets": { "type": "boolean", "default": false },
                        "previewTagSuggestions": { "type": "boolean", "default": false },
                        "acceptedTagSuggestions": { "type": "object", "additionalProperties": { "type": "string" } },
                        "intent_id": intent_id_property()
                    },
                    "required": ["content"]
                }
            }
        },
        "oneOf": [
            {"required":["content"], "not":{"required":["items"]}},
            {"required":["items"], "not":{"required":["content"]}}
        ]
    });
    if let Some(props) = s.get_mut("properties").and_then(Value::as_object_mut) {
        props.insert(
            "outputProfile".to_string(),
            json!({
                "type": "string",
                "enum": ["compact", "standard", "full"],
                "description": "'compact' (default): proof fields only ({decision, nodeId, receiptId, canonicalHash, scope}). 'standard': proof fields plus entities and importance."
            }),
        );
        for (field, description) in [
            (
                "entities",
                "Explicit case-sensitive identities, e.g. person:Maya or place:Bangkok Garden. Stored as exact tags; never inferred from prose.",
            ),
            (
                "attributes",
                "Explicit facts, e.g. allergy:peanut or preference:ambience=quiet. Stored as exact tags.",
            ),
        ] {
            let property = json!({"type":"array","maxItems":64,"items":{"type":"string","maxLength":512},"description":description});
            props.insert(field.to_string(), property.clone());
            if let Some(item_props) = props
                .get_mut("items")
                .and_then(|v| v.get_mut("items"))
                .and_then(|v| v.get_mut("properties"))
                .and_then(Value::as_object_mut)
            {
                item_props.insert(field.to_string(), property);
            }
        }
    }
    s
}

fn normalize_personal_item(item: &mut Value) -> Result<(), String> {
    let object = item
        .as_object_mut()
        .ok_or("ingest item must be an object")?;
    let mut metadata = Vec::new();
    for field in ["entities", "attributes"] {
        if let Some(value) = object.remove(field) {
            let values = value
                .as_array()
                .ok_or_else(|| format!("{field} must be an array"))?;
            if values.len() > 64 {
                return Err(format!("at most 64 {field} per memory"));
            }
            for value in values {
                let text = value
                    .as_str()
                    .ok_or_else(|| format!("{field} must contain strings"))?;
                let (kind, name) = text
                    .split_once(':')
                    .ok_or_else(|| format!("{field} need typed values"))?;
                if name.trim().is_empty() || text.len() > 512 || text.chars().any(char::is_control)
                {
                    return Err(format!("invalid {field} value"));
                }
                if field == "entities"
                    && !matches!(
                        kind,
                        "person"
                            | "place"
                            | "food"
                            | "file"
                            | "service"
                            | "symbol"
                            | "path"
                            | "commit"
                            | "issue"
                            | "url"
                    )
                {
                    return Err("unsupported explicit entity kind".into());
                }
                if crate::provenance::is_reserved_provenance_claim(text, false) {
                    return Err(format!(
                        "PROVENANCE_CLAIM_REJECTED: reserved system/authority claim '{text}' in '{field}' cannot be minted."
                    ));
                }
                metadata.push(Value::String(text.to_string()));
            }
        }
    }
    if !metadata.is_empty() {
        let tags = object
            .entry("tags")
            .or_insert_with(|| json!([]))
            .as_array_mut()
            .ok_or("tags must be an array")?;
        for value in metadata {
            if !tags.contains(&value) {
                tags.push(value);
            }
        }
    }
    Ok(())
}

fn personal_metadata(args: Option<Value>) -> Result<Option<Value>, String> {
    let Some(mut args) = args else {
        return Ok(None);
    };
    normalize_personal_item(&mut args)?;
    if let Some(items) = args.get_mut("items").and_then(Value::as_array_mut) {
        for item in items {
            normalize_personal_item(item)?;
        }
    }
    Ok(Some(args))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SmartIngestArgs {
    content: Option<String>,
    #[serde(alias = "node_type")]
    node_type: Option<String>,
    tags: Option<Vec<String>>,
    source: Option<String>,
    scope: Option<String>,
    valid_from: Option<String>,
    valid_until: Option<String>,
    force_create: Option<bool>,
    allow_secrets: Option<bool>,
    preview_tag_suggestions: Option<bool>,
    accepted_tag_suggestions: Option<BTreeMap<String, String>>,
    batch_merge_policy: Option<String>,
    items: Option<Vec<BatchItem>>,
    #[serde(alias = "claimed_role")]
    role: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BatchItem {
    content: String,
    tags: Option<Vec<String>>,
    #[serde(alias = "node_type")]
    node_type: Option<String>,
    source: Option<String>,
    scope: Option<String>,
    valid_from: Option<String>,
    valid_until: Option<String>,
    force_create: Option<bool>,
    allow_secrets: Option<bool>,
    preview_tag_suggestions: Option<bool>,
    accepted_tag_suggestions: Option<BTreeMap<String, String>>,
}

#[derive(Debug, Clone, Copy)]
struct ValidityRange {
    from: Option<DateTime<Utc>>,
    until: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone)]
struct ValidityResolution {
    range: ValidityRange,
    source: &'static str,
    inferred_phrase: Option<String>,
    ambiguous_phrases: Vec<String>,
}

fn parse_validity_timestamp(
    raw: Option<&str>,
    field: &str,
) -> Result<Option<DateTime<Utc>>, String> {
    let Some(raw) = raw else { return Ok(None) };
    if raw.trim() != raw || raw.is_empty() {
        return Err(format!(
            "Invalid {field}: expected RFC3339 or YYYY-MM-DD without surrounding whitespace"
        ));
    }
    if let Ok(timestamp) = DateTime::parse_from_rfc3339(raw) {
        return Ok(Some(timestamp.with_timezone(&Utc)));
    }
    if let Ok(date) = NaiveDate::parse_from_str(raw, "%Y-%m-%d") {
        let naive_dt = date
            .and_hms_opt(0, 0, 0)
            .ok_or_else(|| format!("Invalid {field}: midnight is out of range"))?;
        return Ok(Some(Utc.from_utc_datetime(&naive_dt)));
    }
    Err(format!("Invalid {field}: expected RFC3339 or YYYY-MM-DD"))
}

fn parse_validity_range(
    valid_from: Option<&str>,
    valid_until: Option<&str>,
) -> Result<ValidityRange, String> {
    let from = parse_validity_timestamp(valid_from, "validFrom")?;
    let until = parse_validity_timestamp(valid_until, "validUntil")?;
    if let (Some(f), Some(u)) = (from, until)
        && u <= f
    {
        return Err("Invalid validity range: validUntil must be after validFrom".to_string());
    }
    Ok(ValidityRange { from, until })
}

fn infer_as_of_dates(content: &str) -> Vec<(DateTime<Utc>, String)> {
    let lowered = content.to_ascii_lowercase();
    let bytes = content.as_bytes();
    let mut inferred = BTreeMap::new();
    for (phrase_start, _) in lowered.match_indices("as of ") {
        if phrase_start > 0
            && content
                .get(..phrase_start)
                .and_then(|prefix| prefix.chars().next_back())
                .is_some_and(|ch| ch.is_alphanumeric() || ch == '_' || ch == '-')
        {
            continue;
        }
        let date_start = phrase_start + "as of ".len();
        let date_end = date_start + 10;
        let Some(candidate) = bytes.get(date_start..date_end) else {
            continue;
        };
        if !candidate.iter().enumerate().all(|(idx, byte)| {
            if matches!(idx, 4 | 7) {
                *byte == b'-'
            } else {
                byte.is_ascii_digit()
            }
        }) {
            continue;
        }
        if bytes
            .get(date_end)
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'-')
        {
            continue;
        }
        let Ok(raw_date) = std::str::from_utf8(candidate) else {
            continue;
        };
        let Ok(date) = NaiveDate::parse_from_str(raw_date, "%Y-%m-%d") else {
            continue;
        };
        let Some(naive_dt) = date.and_hms_opt(0, 0, 0) else {
            continue;
        };
        let timestamp = Utc.from_utc_datetime(&naive_dt);
        let phrase = bytes
            .get(phrase_start..date_end)
            .and_then(|slice| std::str::from_utf8(slice).ok())
            .unwrap_or("as of <date>")
            .to_string();
        inferred.entry(timestamp).or_insert(phrase);
    }
    inferred.into_iter().collect()
}

fn resolve_validity_range(
    content: &str,
    valid_from: Option<&str>,
    valid_until: Option<&str>,
) -> Result<ValidityResolution, String> {
    let mut range = parse_validity_range(valid_from, valid_until)?;
    let explicit = valid_from.is_some() || valid_until.is_some();
    let inferred = infer_as_of_dates(content);
    let mut source = if explicit { "explicit" } else { "none" };
    let mut inferred_phrase = None;
    let mut ambiguous_phrases = Vec::new();

    if range.from.is_none() {
        if inferred.len() == 1
            && let Some((timestamp, phrase)) = inferred.first().cloned()
        {
            if range.until.is_some_and(|until| until <= timestamp) {
                ambiguous_phrases.push(phrase);
                source = "inferred_as_of_conflicts_with_explicit_validity_ignored";
            } else {
                range.from = Some(timestamp);
                inferred_phrase = Some(phrase);
                source = if explicit {
                    "explicit_and_inferred_as_of"
                } else {
                    "inferred_as_of"
                };
            }
        } else if inferred.len() > 1 {
            ambiguous_phrases = inferred.into_iter().map(|(_, phrase)| phrase).collect();
            source = if explicit {
                "explicit_with_ambiguous_as_of_ignored"
            } else {
                "ambiguous_as_of_not_applied"
            };
        }
    }
    Ok(ValidityResolution {
        range,
        source,
        inferred_phrase,
        ambiguous_phrases,
    })
}

fn state_ttl_days() -> i64 {
    std::env::var("VESTIGE_STATE_TTL_DAYS")
        .ok()
        .and_then(|raw| raw.trim().parse::<i64>().ok())
        .filter(|days| *days >= 0)
        .unwrap_or(DEFAULT_STATE_TTL_DAYS)
}

fn apply_state_ttl(
    resolution: &mut ValidityResolution,
    node_type: Option<&str>,
    now: DateTime<Utc>,
) {
    if !node_type.is_some_and(|kind| kind.eq_ignore_ascii_case("state"))
        || resolution.range.until.is_some()
    {
        return;
    }
    let ttl = state_ttl_days();
    if ttl == 0 {
        return;
    }
    let until = now + chrono::Duration::days(ttl);
    if resolution.range.from.is_some_and(|from| from >= until) {
        return;
    }
    resolution.range.until = Some(until);
    if resolution.source == "none" {
        resolution.source = "state_default_ttl";
    }
}

fn validity_response(resolution: &ValidityResolution) -> Value {
    json!({
        "validFrom": resolution.range.from.map(|v| v.to_rfc3339()),
        "validUntil": resolution.range.until.map(|v| v.to_rfc3339()),
        "source": resolution.source,
        "inferredPhrase": resolution.inferred_phrase,
        "ambiguousPhrases": resolution.ambiguous_phrases,
    })
}

#[derive(Debug, Clone)]
struct TagSuggestionReport {
    suggestions: Vec<Value>,
    status: Value,
}

fn similar_tag_suggestions(
    storage: &Arc<Storage>,
    scope: &str,
    requested: &[String],
) -> TagSuggestionReport {
    let complete_status =
        |scanned: bool, count: usize, truncated: bool, skipped_overlong: usize| {
            json!({
                "status": "complete",
                "scope": scope,
                "vocabularyScanned": scanned,
                "vocabularyCount": count,
                "maximumVocabulary": 10_000,
                "requestedTagsTruncated": truncated,
                "ignoredOverlongInputTags": 0,
                "ignoredOverlongVocabularyTags": skipped_overlong,
                "ignoredSecretShapedVocabularyTags": 0,
                "unicodeNormalization": "NFKC plus Unicode lowercase",
            })
        };
    if requested.is_empty() {
        return TagSuggestionReport {
            suggestions: Vec::new(),
            status: complete_status(false, 0, false, 0),
        };
    }
    let status = match storage.tag_vocabulary(Some(scope)) {
        Ok(vocab) => complete_status(
            true,
            vocab.tags.len(),
            requested.len() > 50,
            vocab.skipped_overlong,
        ),
        Err(error) => {
            let text = error.to_string();
            if text.contains(crate::tools::unavailable::SIMILARITY_DISABLED) {
                crate::tools::unavailable::tag_suggestions_on_strata(scope)
            } else {
                json!({ "status": "unavailable", "reason": text, "scope": scope })
            }
        }
    };
    TagSuggestionReport {
        suggestions: Vec::new(),
        status,
    }
}
