//! Compact wire schemas for `tools/list` (#212).
//!
//! `tools/list` serves a budgeted compact view of every tool schema:
//! discriminator enums, types, and required arrays survive; deep variant
//! trees, per-field prose, and defaults do not. The FULL schema for any
//! tool stays on the wire through `memory_status` with `view='tools'` and
//! `tool='<name>'` (see [`full_schema`]), so compaction loses no
//! discoverability — it moves it one call deeper, which is the progressive
//! disclosure the server already documents in its instructions string.
//!
//! Budget: the serialized `tools/list` payload must stay under 22 KiB. The
//! guard test in `server.rs` fails the build when a schema change pushes
//! the catalog over.

use std::collections::{BTreeMap, HashSet};

use serde_json::{Map, Value, json};

/// Cap for tool-level and inputSchema-root descriptions.
const ROOT_DESCRIPTION_CAP: usize = 60;
/// Cap for descriptions on discriminator properties (`action`/`view`/`mode`).
const SELECTOR_DESCRIPTION_CAP: usize = 50;
/// Properties this deep in the tree keep their `items` shape only as a type.
const ITEMS_FLATTEN_DEPTH: usize = 2;
/// An object this deep keeps only its type. Every field a call names at the
/// root or one level down (a variant's field, a grouped filter) is above it.
const OBJECT_FLATTEN_DEPTH: usize = 3;

/// Filter fields grouped into objects at the root of a schema. Keeps flat
/// filter lists from dominating the wire budget while staying one level deep
/// instead of one property each. Handler parsing is unchanged: a group is a
/// normal object property, and nothing here moves a required field.
const FOLD_GROUPS: &[(&str, &[&str])] = &[
    (
        "source",
        &[
            "source_author",
            "source_id",
            "source_project",
            "source_status",
            "source_system",
            "source_type",
            "source_updated_after",
            "source_updated_before",
        ],
    ),
    (
        "filters",
        &[
            "include_types",
            "exclude_types",
            "tag_prefix",
            "min_retention",
            "min_similarity",
            "concrete",
            "validAt",
            "rank_native_fusion",
            "context_packet",
            "known_packet_id",
            "token_budget",
            "retrieval_mode",
        ],
    ),
];

fn truncate(s: &str, limit: usize) -> String {
    if s.len() <= limit {
        return s.to_string();
    }
    let end = s.floor_char_boundary(limit);
    let cut = &s[..end];
    if let Some(i) = cut.rfind(". ")
        && i > limit / 2
    {
        return cut[..=i].to_string();
    }
    match cut.rfind(' ') {
        Some(i) if i > 0 => cut[..i].to_string(),
        _ => cut.to_string(),
    }
}

/// Keywords a union node keeps from its own schema.
// hardcode-scan: protocol (JSON-schema keywords)
const UNION_OWN_KEYWORDS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "prefixItems",
    "enum",
    "description",
    "minimum",
    "maximum",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "pattern",
];

/// JSON type name of a discriminator value.
fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
        Value::Null => "null",
        Value::String(_) => "string",
    }
}

/// A oneOf/anyOf node on the wire. Scalar alternatives (a value that is a
/// string, integer or boolean) become a type list. Object alternatives keep
/// the node's own properties and gain every variant's properties, so no
/// field a call may send is missing from the wire: a client that drops
/// undeclared fields would otherwise strip real arguments (smart_ingest's
/// `content`, causal_walk's start point `kind`). A property the variants pin
/// with `const` (the discriminator: `action`, `kind`, `view`, ...) becomes an
/// enum of those values. Which field goes with which variant stays
/// full-schema detail, one call deeper.
fn compact_union(
    map: &Map<String, Value>,
    depth: usize,
    keep_desc: bool,
    defs: Option<&Map<String, Value>>,
    visited: &mut HashSet<String>,
) -> Value {
    let variants: Vec<Value> = map
        .get("oneOf")
        .or_else(|| map.get("anyOf"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let object_like = map.contains_key("properties")
        || variants
            .iter()
            .any(|v| v.get("properties").is_some() || v.get("type") == Some(&json!("object")));
    if !object_like {
        let mut types: Vec<Value> = Vec::new();
        for variant in &variants {
            let listed = match variant.get("type") {
                Some(Value::Array(list)) => list.clone(),
                Some(single) => vec![single.clone()],
                None => Vec::new(),
            };
            for kind in listed {
                if !types.contains(&kind) {
                    types.push(kind);
                }
            }
        }
        return match types.as_slice() {
            [] => json!({}),
            [only] => json!({ "type": only }),
            _ => json!({ "type": types }),
        };
    }

    // The node's own schema keywords only. Annotations some unions carry
    // (`$schema`, `algorithm_version`, `limits`, ...) make strict JSON Schema
    // compilers reject the whole tool.
    let mut own = map.clone();
    own.retain(|key, _| UNION_OWN_KEYWORDS.contains(&key.as_str()));
    let mut out = match compact(&Value::Object(own), depth, keep_desc, defs, visited) {
        Value::Object(out) => out,
        _ => Map::new(),
    };
    out.insert("type".into(), json!("object"));

    let mut discriminators: Vec<(String, Vec<Value>)> = Vec::new();
    let mut variant_fields: Vec<(String, Value)> = Vec::new();
    let mut required_sets: Vec<Vec<Value>> = Vec::new();
    for variant in &variants {
        if let Some(props) = variant.get("properties").and_then(Value::as_object) {
            for (name, schema) in props {
                match schema.get("const") {
                    Some(value) => match discriminators.iter_mut().find(|(key, _)| key == name) {
                        Some((_, values)) if !values.contains(value) => values.push(value.clone()),
                        Some(_) => {}
                        None => discriminators.push((name.clone(), vec![value.clone()])),
                    },
                    None => variant_fields.push((name.clone(), schema.clone())),
                }
            }
        }
        required_sets.push(
            variant
                .get("required")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default(),
        );
    }

    let mut props = match out.remove("properties") {
        Some(Value::Object(m)) => m,
        _ => Map::new(),
    };
    for (name, values) in &discriminators {
        let kind = values.first().map_or("string", json_type);
        props.insert(name.clone(), json!({ "type": kind, "enum": values }));
    }
    for (name, schema) in variant_fields {
        if !props.contains_key(&name) {
            props.insert(name, compact(&schema, depth + 1, false, defs, visited));
        }
    }

    // A field every variant requires is required whichever variant is sent.
    if let Some((first, rest)) = required_sets.split_first() {
        let mut always: Vec<Value> = first
            .iter()
            .filter(|name| rest.iter().all(|set| set.contains(name)))
            .filter(|name| name.as_str().is_some_and(|n| props.contains_key(n)))
            .cloned()
            .collect();
        if !always.is_empty() {
            let mut required = match out.remove("required") {
                Some(Value::Array(a)) => a,
                _ => Vec::new(),
            };
            always.retain(|name| !required.contains(name));
            required.extend(always);
            out.insert("required".into(), Value::Array(required));
        }
    }
    out.insert("properties".into(), Value::Object(props));

    // The enum already lists the variants; the text only says where their
    // exact fields are.
    // Which field goes with which variant is one call deeper; memory_status
    // says so in its own description, so no pointer is repeated here.
    out.remove("description");
    Value::Object(out)
}

fn compact(
    node: &Value,
    depth: usize,
    keep_desc: bool,
    defs: Option<&Map<String, Value>>,
    visited: &mut HashSet<String>,
) -> Value {
    match node {
        Value::Object(map) => {
            if let Some(ref_str) = map.get("$ref").and_then(Value::as_str) {
                let target_name = ref_str
                    .strip_prefix("#/$defs/")
                    .or_else(|| ref_str.strip_prefix("#/definitions/"));
                if let Some(name) = target_name
                    && let Some(target_schema) = defs.and_then(|d| d.get(name))
                    && visited.insert(ref_str.to_string())
                {
                    let resolved = compact(target_schema, depth, keep_desc, defs, visited);
                    visited.remove(ref_str);
                    return resolved;
                }
                return json!({ "type": "object" });
            }
            if depth >= OBJECT_FLATTEN_DEPTH
                && (map.contains_key("properties")
                    || map.contains_key("oneOf")
                    || map.contains_key("anyOf"))
            {
                return json!({ "type": "object" });
            }
            if map.contains_key("oneOf") || map.contains_key("anyOf") {
                return compact_union(map, depth, keep_desc, defs, visited);
            }
            let mut out = Map::new();
            for (key, value) in map {
                match key.as_str() {
                    "description" => {
                        if let Some(text) = value.as_str() {
                            let cap = if depth == 0 {
                                ROOT_DESCRIPTION_CAP
                            } else if keep_desc {
                                SELECTOR_DESCRIPTION_CAP
                            } else {
                                0
                            };
                            let truncated = truncate(text, cap);
                            if !truncated.is_empty() {
                                out.insert(key.clone(), Value::String(truncated));
                            }
                        }
                    }
                    // Anthropic rejects a tool `inputSchema` whose ROOT carries
                    // `oneOf`/`anyOf`/`allOf` (400 invalid_request_error:
                    // "input_schema does not support oneOf, allOf, or anyOf at
                    // the top level"). A root union is already flattened by
                    // `compact_union` above; a root `allOf` holds only the
                    // per-action `params` guides, and those stay in the full
                    // schema served by `session status view='tools'
                    // tool='<name>'`, so dropping it here loses nothing.
                    "oneOf" | "anyOf" | "allOf" if depth == 0 => {}
                    // Defaults, examples, formats, and shared definition
                    // blocks are full-schema material. A `$ref` into a dropped
                    // `$defs` block becomes a plain object; the full schema
                    // keeps the real shape.
                    "default" | "examples" | "format" | "$defs" => {}
                    "$ref" => {
                        out.insert("type".into(), json!("object"));
                    }
                    "properties" if depth == 0 => {
                        out.insert(
                            key.clone(),
                            compact_root_properties(value, defs, visited),
                        );
                    }
                    "items" if depth >= ITEMS_FLATTEN_DEPTH => {
                        let resolved = if value.get("$ref").is_some() {
                            compact(value, depth + 1, false, defs, visited)
                        } else {
                            value.clone()
                        };
                        let item_type = resolved
                            .get("type")
                            .cloned()
                            .unwrap_or_else(|| json!("object"));
                        if item_type == json!("array") {
                            let nested_items = resolved.get("items").map_or_else(
                                || json!({ "type": "object" }),
                                |sub| compact(sub, depth + 2, false, defs, visited),
                            );
                            out.insert(
                                key.clone(),
                                json!({ "type": "array", "items": nested_items }),
                            );
                        } else {
                            let mut item_obj = Map::new();
                            item_obj.insert("type".to_string(), item_type);
                            if let Some(en) = resolved.get("enum") {
                                item_obj.insert("enum".to_string(), en.clone());
                            }
                            out.insert(key.clone(), Value::Object(item_obj));
                        }
                    }
                    _ => {
                        let child_keeps =
                            keep_desc && matches!(key.as_str(), "action" | "view" | "mode");
                        out.insert(
                            key.clone(),
                            compact(value, depth + 1, child_keeps, defs, visited),
                        );
                    }
                }
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| compact(item, depth + 1, keep_desc, defs, visited))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Root `properties` get the #212 fold: the long tail of investigation
/// filters moves into grouped objects, everything else compacts in place
/// with descriptions kept only on discriminators.
fn compact_root_properties(
    properties: &Value,
    defs: Option<&Map<String, Value>>,
    visited: &mut HashSet<String>,
) -> Value {
    let Value::Object(props) = properties else {
        return compact(properties, 1, false, defs, visited);
    };
    let mut out = Map::new();
    let mut groups: BTreeMap<String, Map<String, Value>> = BTreeMap::new();
    for (name, schema) in props {
        let mut placed = false;
        for (group, members) in FOLD_GROUPS {
            if !props.contains_key(*group) && members.contains(&name.as_str()) {
                // Preserve complete array `items` / `prefixItems` / `enum` contracts
                // while stripping field prose (`keep_desc = false` at depth 2).
                let entry = compact(schema, 2, false, defs, visited);
                groups
                    .entry((*group).to_string())
                    .or_default()
                    .insert(name.clone(), entry);
                placed = true;
                break;
            }
        }
        if !placed {
            let is_selector = matches!(name.as_str(), "action" | "view" | "mode");
            out.insert(name.clone(), compact(schema, 1, is_selector, defs, visited));
        }
    }
    // A group's name says what it holds (`filters`, `source`); every member
    // is optional, so the group carries no text of its own on the wire.
    for (group, members) in groups {
        out.insert(
            group,
            json!({
                "type": "object",
                "properties": Value::Object(members),
            }),
        );
    }
    Value::Object(out)
}

/// Compact one full tool schema for the `tools/list` wire. Idempotent on
/// already-compact input; the full schema passed in is never mutated.
pub fn of(full: &Value) -> Value {
    let defs = full
        .get("$defs")
        .or_else(|| full.get("definitions"))
        .and_then(Value::as_object);
    let mut visited = HashSet::new();
    let mut compacted = compact(full, 0, true, defs, &mut visited);
    // A `required` entry that named a field now living inside a fold group
    // would make the compact schema unsatisfiable. Prune to what the compact
    // root still declares.
    let root_props: Vec<Value> = compacted
        .get("properties")
        .and_then(Value::as_object)
        .map_or_default(|props| props.keys().map(|key| Value::String(key.clone())).collect());
    if let Some(required) = compacted.get_mut("required").and_then(Value::as_array_mut) {
        required.retain(|entry| root_props.iter().any(|prop| prop == entry));
    }
    compacted
}

fn merge_unfolded_field(obj: &mut Map<String, Value>, name: String, value: Value) {
    if value.is_null() {
        return;
    }
    match obj.get(&name) {
        Some(existing) if !existing.is_null() => {}
        _ => {
            obj.insert(name, value);
        }
    }
}

/// Undo the #212 fold on an incoming call. `tools/list` advertises the long
/// tail of filter fields inside `filters` and `source` objects, but the
/// handlers read them at the top level, so a call shaped like the advertised
/// schema had those fields silently ignored. Fields of the tool's own root
/// schema move back to the top level; an explicit top-level value wins. A
/// tool with a real root property of the group's name (smart_ingest's
/// `source`) is left alone.
pub fn unfold_arguments(tool: &str, args: &mut Value) {
    let Some(obj) = args.as_object_mut() else {
        return;
    };
    if !FOLD_GROUPS
        .iter()
        .any(|(group, _)| obj.get(*group).is_some_and(Value::is_object))
    {
        return;
    }
    let Some(full) = full_schema(tool) else {
        return;
    };
    let Some(root) = full.get("properties").and_then(Value::as_object) else {
        return;
    };
    for (group, members) in FOLD_GROUPS {
        if root.contains_key(*group) {
            continue;
        }
        let Some(Value::Object(inner)) = obj.remove(*group) else {
            continue;
        };
        let mut left = Map::new();
        for (name, value) in inner {
            if members.contains(&name.as_str()) && root.contains_key(&name) {
                merge_unfolded_field(obj, name, value);
            } else {
                left.insert(name, value);
            }
        }
        if !left.is_empty() {
            obj.insert((*group).to_string(), Value::Object(left));
        }
    }
}

/// Full schemas by advertised tool name. `tools/list` serves the compact
/// form; this registry is how `memory_status` `view='tools'` hands back the
/// complete schema for a selected tool, so no detail is lost — it lives one
/// call deeper. The parity guard test in `server.rs` fails the build if this
/// registry and the catalog ever disagree on a name.
pub fn full_schema(name: &str) -> Option<Value> {
    use super::{
        backfill, causal_walk, codebase_unified, curate_unified, dedup, forgotten_lesson, gather,
        ghostlink, intention_graph, maintain, memory_status, memory_unified, precedent, project,
        recall, receipt, remember_unified, selftest, session_context, session_unified,
        smart_ingest, suppress,
    };
    Some(match name {
        "session" => session_unified::schema(),
        "remember" => remember_unified::schema(),
        "curate" => curate_unified::schema(),
        "recall" => recall::schema(),
        "receipt" => receipt::schema(),
        "memory" => memory_unified::schema(),
        "codebase" => codebase_unified::schema(),
        "project" => project::schema(),
        "intention" => intention_graph::schema(),
        "smart_ingest" => smart_ingest::schema(),
        #[cfg(feature = "connectors")]
        "source_sync" => super::source_sync::schema(),
        "memory_status" => memory_status::schema(),
        "maintain" => maintain::schema(),
        "dedup" => dedup::unified_schema(),
        "ghostlink" => ghostlink::schema(),
        "session_start" => session_context::schema(),
        "suppress" => suppress::schema(),
        "backfill" => backfill::schema(),
        "causal_walk" => causal_walk::schema(),
        "selftest" => selftest::schema(),
        "forgotten_lesson" => forgotten_lesson::schema(),
        "precedent" => precedent::schema(),
        "gather" => gather::schema(),
        "graph" => super::graph_unified::schema(),
        "purge" => memory_unified::purge_schema(),
        _ => return None,
    })
}

// Every tool name `full_schema` knows, for the guards below.
