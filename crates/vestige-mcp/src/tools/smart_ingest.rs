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

fn apply_accepted_tag_suggestions(
    tags: Vec<String>,
    report: &TagSuggestionReport,
    accepted: Option<&BTreeMap<String, String>>,
) -> Result<Vec<String>, String> {
    let Some(accepted) = accepted else {
        return Ok(tags);
    };
    if accepted.iter().any(|(input, existing)| {
        [input.as_str(), existing.as_str()]
            .into_iter()
            .any(|val| scan_secrets(val).into_iter().any(|f| f.blocks_ingestion()))
    }) {
        return Err(
            "Refused acceptedTagSuggestions containing a probable credential; secret bytes were not stored, logged, or returned"
                .to_string(),
        );
    }
    for (input, existing) in accepted {
        let valid = report.suggestions.iter().any(|s| {
            s.get("inputTag").and_then(Value::as_str) == Some(input.as_str())
                && s.get("similarExistingTag").and_then(Value::as_str) == Some(existing.as_str())
        });
        if !valid {
            return Err(format!(
                "acceptedTagSuggestions mapping '{input}' -> '{existing}' is not a current same-scope suggestion; run previewTagSuggestions again"
            ));
        }
        if !tags.iter().any(|tag| tag == input) {
            return Err(format!(
                "acceptedTagSuggestions source '{input}' is not present in tags"
            ));
        }
    }

    let mut rewritten = Vec::with_capacity(tags.len());
    let mut seen = HashSet::new();
    for tag in tags {
        let canonical = accepted.get(&tag).cloned().unwrap_or(tag);
        if seen.insert(canonical.clone()) {
            rewritten.push(canonical);
        }
    }
    Ok(rewritten)
}

pub async fn execute(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
) -> Result<Value, String> {
    let args = personal_metadata(args)?;
    let compact_profile = args
        .as_ref()
        .and_then(|v| v.get("outputProfile").or_else(|| v.get("output_profile")))
        .and_then(Value::as_str)
        .is_none_or(|p| p.eq_ignore_ascii_case("compact"));
    let (args, links) = take_links(storage, args)?;
    let (args, intents) = take_intent_ids(args)?;
    let mut value = execute_verbose(storage, cognitive, args, &intents).await?;
    let is_no_write = value.get("replayed").and_then(Value::as_bool) == Some(true)
        || value.get("decision").and_then(Value::as_str) == Some("preflight");
    if !is_no_write {
        write_links(storage, &mut value, &links);
        auto_connect_saved(storage, &mut value);
    }
    lean_response(&mut value);
    if compact_profile {
        compact_proof_response(&mut value);
    }
    if let Some(results) = value.get_mut("results").and_then(Value::as_array_mut) {
        for item in results {
            lean_response(item);
            if compact_profile {
                compact_proof_response(item);
            }
        }
    }
    Ok(value)
}

fn take_links(
    storage: &Arc<Storage>,
    args: Option<Value>,
) -> Result<(Option<Value>, PendingLinks), String> {
    let Some(mut args) = args else {
        return Ok((None, Vec::new()));
    };
    let default_scope = args
        .get("scope")
        .and_then(Value::as_str)
        .unwrap_or(DEFAULT_MEMORY_SCOPE)
        .to_string();
    let mut pending: PendingLinks = Vec::new();
    if let Some(raw) = args.as_object_mut().and_then(|map| map.remove("links")) {
        pending.push((None, parse_links(&raw)?));
    }
    if let Some(items) = args.get_mut("items").and_then(Value::as_array_mut) {
        for (index, item) in items.iter_mut().enumerate() {
            if let Some(raw) = item.as_object_mut().and_then(|map| map.remove("links")) {
                pending.push((Some(index), parse_links(&raw)?));
            }
        }
    }
    pending.retain(|(_, links)| !links.is_empty());
    if pending.is_empty() {
        return Ok((Some(args), pending));
    }
    if !strata_memory::is_strata_backend(storage.as_ref()) {
        return Err("links need a Strata log; this store has none".into());
    }
    for (index, links) in &pending {
        let scope = index
            .and_then(|i| {
                args.get("items")
                    .and_then(Value::as_array)
                    .and_then(|items| items.get(i))
                    .and_then(|item| item.get("scope"))
                    .and_then(Value::as_str)
            })
            .unwrap_or(&default_scope);
        strata_memory::check_links(storage.as_ref(), scope, links)?;
    }
    Ok((Some(args), pending))
}

fn parse_links(raw: &Value) -> Result<Vec<(strata_memory::DeclaredLink, String)>, String> {
    let entries = raw
        .as_array()
        .ok_or("links must be an array of {kind, to}")?;
    if entries.len() > MAX_DECLARED_LINKS {
        return Err(format!("at most {MAX_DECLARED_LINKS} links per memory"));
    }
    entries
        .iter()
        .map(|entry| {
            let raw_kind = entry.get("kind").and_then(Value::as_str).unwrap_or("");
            let kind = strata_memory::DeclaredLink::parse(raw_kind).ok_or_else(|| {
                format!(
                    "link kind '{raw_kind}' is not declarable; use one of {}",
                    strata_memory::DeclaredLink::NAMES.join(", ")
                )
            })?;
            let to = entry
                .get("to")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|to| !to.is_empty())
                .ok_or("each link needs `to`: the id of an existing memory")?;
            Ok((kind, to.to_string()))
        })
        .collect()
}

#[derive(Debug, Default)]
struct TakenIntents {
    single: Option<String>,
    items: Vec<Option<String>>,
}

fn remove_intent_id(map: &mut Map<String, Value>) -> Option<Value> {
    let primary = map.remove("intent_id");
    let alias = map.remove("intentId");
    primary.or(alias)
}

fn take_intent_ids(args: Option<Value>) -> Result<(Option<Value>, TakenIntents), String> {
    let Some(mut args) = args else {
        return Ok((None, TakenIntents::default()));
    };
    let mut intents = TakenIntents::default();
    if let Some(raw) = args.as_object_mut().and_then(remove_intent_id) {
        intents.single = Some(validate_intent_id(&raw)?);
    }
    if let Some(items) = args.get_mut("items").and_then(Value::as_array_mut) {
        for item in items {
            let raw = item.as_object_mut().and_then(remove_intent_id);
            intents
                .items
                .push(raw.as_ref().map(validate_intent_id).transpose()?);
        }
    }
    Ok((Some(args), intents))
}

fn validate_intent_id(raw: &Value) -> Result<String, String> {
    let id = raw.as_str().ok_or("intent_id must be a string")?;
    if id.is_empty() || id.len() > 128 {
        return Err("intent_id must be 1 to 128 characters".to_string());
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
    {
        return Err("intent_id may only contain the characters [A-Za-z0-9._:-]".to_string());
    }
    Ok(id.to_string())
}

fn write_links(storage: &Arc<Storage>, value: &mut Value, pending: &PendingLinks) {
    for (index, links) in pending {
        let slot = match index {
            None => Some(&mut *value),
            Some(i) => {
                let target_idx = u64::try_from(*i).ok();
                value
                    .get_mut("results")
                    .and_then(Value::as_array_mut)
                    .and_then(|results| {
                        results
                            .iter_mut()
                            .find(|r| r.get("index").and_then(Value::as_u64) == target_idx)
                    })
            }
        };
        let Some(slot) = slot else { continue };
        let Some(node_id) = slot
            .get("nodeId")
            .or_else(|| slot.get("echoNodeId"))
            .and_then(Value::as_str)
            .map(str::to_owned)
        else {
            set_field(
                slot,
                "linkError",
                json!("nothing was saved, so no link was written"),
            );
            continue;
        };
        match strata_memory::save_links(storage.as_ref(), &node_id, links) {
            Ok(written) => {
                let mut all = slot
                    .get("links")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                if let Some(arr) = json!(written).as_array() {
                    all.extend(arr.iter().cloned());
                }
                set_field(slot, "links", Value::Array(all));
            }
            Err(err) => set_field(slot, "linkError", json!(err)),
        }
    }
}

fn bounded_echo_tags(stored: &[String]) -> Vec<String> {
    let mut extras: Vec<String> = stored
        .iter()
        .map(|tag| tag.trim().to_string())
        .filter(|tag| !tag.is_empty() && tag != "duplicate")
        .collect();
    extras.sort_unstable();
    extras.dedup();
    extras.truncate(MAX_ECHO_TAGS.saturating_sub(1));
    let mut tags = Vec::with_capacity(1 + extras.len());
    tags.push("duplicate".to_string());
    tags.extend(extras);
    tags.sort_unstable();
    tags.dedup();
    tags
}

fn auto_connect_saved(storage: &Arc<Storage>, value: &mut Value) {
    if let Some(node_id) = value
        .get("nodeId")
        .and_then(Value::as_str)
        .map(str::to_owned)
    {
        let scope = value
            .get("scope")
            .and_then(Value::as_str)
            .unwrap_or(DEFAULT_MEMORY_SCOPE)
            .to_string();
        auto_connect_slot(storage, value, &node_id, &scope);
    }
    if let Some(results) = value.get_mut("results").and_then(Value::as_array_mut) {
        for slot in results {
            let Some(node_id) = slot
                .get("nodeId")
                .and_then(Value::as_str)
                .map(str::to_owned)
            else {
                continue;
            };
            let scope = slot
                .get("scope")
                .and_then(Value::as_str)
                .unwrap_or(DEFAULT_MEMORY_SCOPE)
                .to_string();
            auto_connect_slot(storage, slot, &node_id, &scope);
        }
    }
}

fn auto_connect_slot(storage: &Arc<Storage>, slot: &mut Value, node_id: &str, scope: &str) {
    let node = match storage.get_node(node_id) {
        Ok(Some(node)) => node,
        Ok(None) => return,
        Err(err) => {
            set_field(
                slot,
                "autoConnectError",
                json!(format!("auto-connect could not read {node_id} back: {err}")),
            );
            return;
        }
    };
    match crate::auto_connect::auto_connect_new_memory(
        storage.as_ref(),
        node_id,
        scope,
        &node.content,
        &node.tags,
    ) {
        Ok(report) if report.edges > 0 || !report.skipped.is_empty() => {
            let mut auto_obj = json!({
                "edges": report.edges,
                "sharedIdentities": report.shared_identities,
                "pairsTotal": report.pairs.len(),
                "pairsShown": report.pairs.len().min(AUTO_CONNECT_PAIRS_SHOWN),
                "pairs": report
                    .pairs
                    .iter()
                    .take(AUTO_CONNECT_PAIRS_SHOWN)
                    .map(|p| json!({
                        "source": p.source_id,
                        "target": p.target_id,
                        "joinedOn": p.identities,
                    }))
                    .collect::<Vec<_>>(),
                "receiptId": report.receipt_id,
            });
            if let Some(obj) = auto_obj.as_object_mut() {
                if !report.skipped_common_tags.is_empty() {
                    obj.insert(
                        "skippedCommonTags".to_string(),
                        json!(report.skipped_common_tags),
                    );
                }
                if !report.skipped.is_empty() {
                    obj.insert(
                        "skipped".to_string(),
                        json!(
                            report
                                .skipped
                                .iter()
                                .map(|s| json!({
                                    "tag": s.tag,
                                    "carriers": s.carriers,
                                    "scopeSize": s.scope_size,
                                    "reason": s.reason.to_string(),
                                }))
                                .collect::<Vec<_>>()
                        ),
                    );
                }
                if report.not_linked > 0 {
                    obj.insert("notLinked".to_string(), json!(report.not_linked));
                }
            }
            set_field(slot, "autoConnect", auto_obj);
        }
        Ok(_) => {}
        Err(err) => set_field(slot, "autoConnectError", json!(err)),
    }
}

fn intent_replay_response(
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

fn enrich_create_response(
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

struct IntentRecord<'a> {
    intent_id: Option<&'a str>,
    node_id: &'a str,
    effect_seq: Option<u64>,
    submitted_content: &'a str,
    submitted_source: &'a str,
    stored_tags: &'a [String],
}

fn attach_intent_record(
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
fn reinforce_duplicate(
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

fn lean_response(value: &mut Value) {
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

fn compact_proof_response(value: &mut Value) {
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

fn tag_status_reports_nothing(status: &Value) -> bool {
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

fn validity_is_empty(validity: &Value) -> bool {
    validity.get("source").and_then(Value::as_str) == Some("none")
        && validity.get("inferredPhrase").is_some_and(Value::is_null)
        && validity.get("validFrom").is_some_and(Value::is_null)
        && validity.get("validUntil").is_some_and(Value::is_null)
        && validity
            .get("ambiguousPhrases")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty)
}

fn scope_credential_refusal(scope: &str) -> Option<String> {
    let kinds: Vec<String> = scan_secrets(scope)
        .into_iter()
        .filter(vestige_core::SecretFinding::blocks_ingestion)
        .map(|finding| finding.kind.to_string())
        .collect();
    (!kinds.is_empty()).then(|| StorageError::SecretDetected { kinds }.to_string())
}

fn score_cognitive_and_intent(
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

fn build_source_envelope(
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

async fn execute_verbose(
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

fn env_flag_enabled(name: &str) -> bool {
    std::env::var(name).ok().as_deref().is_none_or(|v| {
        let v = v.trim();
        !(v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("no")
            || v == "0")
    })
}

fn env_flag_opt_in(name: &str) -> bool {
    std::env::var(name).ok().as_deref().is_some_and(|v| {
        let v = v.trim();
        v == "1"
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("yes")
    })
}

async fn run_failure_hooks(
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
        match super::backfill::execute(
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

struct BatchSettings<'a> {
    force_create: bool,
    merge_policy: &'a str,
    default_scope: &'a str,
}

#[allow(clippy::unused_async, reason = "async batch ingest handler signature")]
async fn execute_batch(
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

fn run_post_ingest_with_snapshot(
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

fn finite_or_zero(value: f64) -> f64 {
    if value.is_finite() { value } else { 0.0 }
}

fn project_name_for_node(storage: &Storage, node_id: &str) -> String {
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

fn node_type_is_capture_event(node_type: &str) -> bool {
    CAPTURE_NODE_TYPES
        .iter()
        .any(|kind| node_type.eq_ignore_ascii_case(kind))
}

fn should_trigger_prp(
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

fn capture_event(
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
