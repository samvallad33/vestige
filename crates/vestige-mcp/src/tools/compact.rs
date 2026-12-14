//! Compact wire schemas for `tools/list` (#212).

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

const ROOT_DESCRIPTION_CAP: usize = 60;
const SELECTOR_DESCRIPTION_CAP: usize = 50;
const ITEMS_FLATTEN_DEPTH: usize = 2;
const OBJECT_FLATTEN_DEPTH: usize = 3;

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

// hardcode-scan: protocol (JSON-schema keywords)
const UNION_OWN_KEYWORDS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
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

fn truncate(s: &str, limit: usize) -> String {
    if s.len() <= limit {
        return s.to_string();
    }
    let cut = s.get(..s.floor_char_boundary(limit)).unwrap_or(s);
    if let Some(i) = cut.rfind(". ")
        && i > limit / 2
    {
        return cut.get(..=i).unwrap_or(cut).to_string();
    }
    match cut.rfind(' ') {
        Some(i) if i > 0 => cut.get(..i).unwrap_or(cut).to_string(),
        _ => cut.to_string(),
    }
}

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

fn compact_union(map: &Map<String, Value>, depth: usize, keep_desc: bool) -> Value {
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
            [only] => json!({"type": only}),
            _ => json!({"type": types}),
        };
    }

    let mut own = map.clone();
    own.retain(|key, _| UNION_OWN_KEYWORDS.contains(&key.as_str()));
    let mut out = match compact(&Value::Object(own), depth, keep_desc) {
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
        props.insert(name.clone(), json!({"type": kind, "enum": values}));
    }
    for (name, schema) in variant_fields {
        if !props.contains_key(&name) {
            props.insert(name, compact(&schema, depth + 1, false));
        }
    }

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
    out.remove("description");
    Value::Object(out)
}

fn compact(node: &Value, depth: usize, keep_desc: bool) -> Value {
    match node {
        Value::Object(map) => {
            if depth >= OBJECT_FLATTEN_DEPTH
                && (map.contains_key("properties")
                    || map.contains_key("oneOf")
                    || map.contains_key("anyOf"))
            {
                return json!({"type": "object"});
            }
            if map.contains_key("oneOf") || map.contains_key("anyOf") {
                return compact_union(map, depth, keep_desc);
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
                    "oneOf" | "anyOf" | "allOf" if depth == 0 => {}
                    "default" | "examples" | "format" | "$defs" => {}
                    "$ref" => {
                        out.insert("type".into(), json!("object"));
                    }
                    "properties" if depth == 0 => {
                        out.insert(key.clone(), compact_root_properties(value));
                    }
                    "items" if depth >= ITEMS_FLATTEN_DEPTH => {
                        let item_type = value
                            .get("type")
                            .cloned()
                            .unwrap_or_else(|| json!("object"));
                        out.insert(key.clone(), json!({"type": item_type}));
                    }
                    _ => {
                        let child_keeps =
                            keep_desc && matches!(key.as_str(), "action" | "view" | "mode");
                        out.insert(key.clone(), compact(value, depth + 1, child_keeps));
                    }
                }
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| compact(item, depth + 1, keep_desc))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn compact_root_properties(properties: &Value) -> Value {
    let Value::Object(props) = properties else {
        return compact(properties, 1, false);
    };
    let mut out = Map::new();
    let mut groups: BTreeMap<String, Map<String, Value>> = BTreeMap::new();
    for (name, schema) in props {
        if let Some((group, _)) = FOLD_GROUPS
            .iter()
            .find(|(_, members)| members.contains(&name.as_str()))
        {
            groups.entry((*group).to_string()).or_default().insert(
                name.clone(),
                json!({"type": schema.get("type").cloned().unwrap_or_else(|| json!("string"))}),
            );
        } else {
            let is_selector = matches!(name.as_str(), "action" | "view" | "mode");
            out.insert(name.clone(), compact(schema, 1, is_selector));
        }
    }
    for (group, members) in groups {
        out.insert(
            group,
            json!({"type": "object", "properties": Value::Object(members)}),
        );
    }
    Value::Object(out)
}

pub fn of(full: &Value) -> Value {
    let mut compacted = compact(full, 0, true);
    let root_props: Vec<Value> = compacted
        .get("properties")
        .and_then(Value::as_object)
        .map_or_default(|props| props.keys().map(|k| Value::String(k.clone())).collect());
    if let Some(required) = compacted.get_mut("required").and_then(Value::as_array_mut) {
        required.retain(|entry| root_props.contains(entry));
    }
    compacted
}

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
                obj.entry(name).or_insert(value);
            } else {
                left.insert(name, value);
            }
        }
        if !left.is_empty() {
            obj.insert((*group).to_string(), Value::Object(left));
        }
    }
}

pub fn full_schema(name: &str) -> Option<Value> {
    Some(match name {
        "session" => super::session_unified::schema(),
        "remember" => super::remember_unified::schema(),
        "curate" => super::curate_unified::schema(),
        "recall" => super::recall::schema(),
        "receipt" => super::receipt::schema(),
        "memory" => super::memory_unified::schema(),
        "codebase" => super::codebase_unified::schema(),
        "project" => super::project::schema(),
        "intention" => super::intention_graph::schema(),
        "smart_ingest" => super::smart_ingest::schema(),
        #[cfg(feature = "connectors")]
        "source_sync" => super::source_sync::schema(),
        "memory_status" => super::memory_status::schema(),
        "maintain" => super::maintain::schema(),
        "dedup" => super::dedup::unified_schema(),
        "ghostlink" => super::ghostlink::schema(),
        "session_start" => super::session_context::schema(),
        "suppress" => super::suppress::schema(),
        "backfill" => super::backfill::schema(),
        "causal_walk" => super::causal_walk::schema(),
        "selftest" => super::selftest::schema(),
        "forgotten_lesson" => super::forgotten_lesson::schema(),
        "precedent" => super::precedent::schema(),
        "gather" => super::gather::schema(),
        "purge" => super::memory_unified::purge_schema(),
        _ => return None,
    })
}
