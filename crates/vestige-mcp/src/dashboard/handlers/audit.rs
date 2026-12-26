use super::*;

pub(super) fn infer_project(node: &KnowledgeNode) -> Option<String> {
    if let Some(project) = node
        .source_envelope
        .as_ref()
        .and_then(|e| e.source_project.as_deref())
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        return Some(project.to_string());
    }
    for tag in &node.tags {
        for prefix in ["codebase:", "project:"] {
            if let Some(name) = tag
                .strip_prefix(prefix)
                .map(str::trim)
                .filter(|n| !n.is_empty())
            {
                return Some(name.to_string());
            }
        }
    }
    node.source
        .as_deref()
        .map(str::trim)
        .filter(|s| {
            !s.is_empty()
                && !s.contains('/')
                && !s.contains(':')
                && !s.contains(char::is_whitespace)
        })
        .map(str::to_string)
}

#[derive(Debug, Deserialize)]
pub struct AuditParams {
    pub limit: Option<i32>,
}

pub async fn get_memory_audit(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Query(params): Query<AuditParams>,
) -> Result<Json<Value>, ApiError> {
    let limit = params.limit.unwrap_or(100).clamp(1, 500);
    let node = get_node_or_404(&state, &id)?;
    let transitions = state
        .storage
        .get_state_transitions(&id, limit)
        .map_err(storage_error)?;

    let mut events: Vec<(DateTime<Utc>, Value)> = transitions
        .iter()
        .filter_map(|t| {
            let action = audit_action_for(&t.reason_type, &t.from_state, &t.to_state)?;
            let triggered_by = match t.reason_type.as_str() {
                "user_suppression" | "manual_override" => "user",
                _ => "system",
            };
            let reason = t.reason_data.clone().unwrap_or_else(|| {
                format!("{} → {} ({})", t.from_state, t.to_state, t.reason_type)
            });
            Some((
                t.timestamp,
                json!({
                    "action": action,
                    "timestamp": t.timestamp.to_rfc3339(),
                    "reason": reason,
                    "triggered_by": triggered_by,
                }),
            ))
        })
        .collect();

    events.push((
        node.created_at,
        json!({
            "action": "created",
            "timestamp": node.created_at.to_rfc3339(),
            "reason": "Memory ingested",
            "triggered_by": "system",
        }),
    ));
    events.sort_by_key(|(ts, _)| Reverse(*ts));
    let events: Vec<Value> = events.into_iter().map(|(_, v)| v).collect();

    Ok(Json(json!({ "memoryId": node.id, "events": events })))
}

pub(super) fn audit_action_for(
    reason_type: &str,
    from_state: &str,
    to_state: &str,
) -> Option<&'static str> {
    match reason_type {
        "access" | "cue_reactivation" => Some("accessed"),
        "time_decay" | "competition_loss" => Some("demoted"),
        "user_suppression" => Some("suppressed"),
        "suppression_expired" | "interference_resolved" => Some("reconsolidated"),
        "manual_override" => Some("edited"),
        "system_init" => None,
        other if other.contains("dream") => Some("dreamed"),
        _ => {
            let rank = |s: &str| match s {
                "active" => 3,
                "silent" => 1,
                "unavailable" => 0,
                _ => 2,
            };
            Some(match rank(to_state).cmp(&rank(from_state)) {
                Ordering::Greater => "promoted",
                Ordering::Less => "demoted",
                Ordering::Equal => "accessed",
            })
        }
    }
}

// ============================================================================
// OBSERVATORY BOOTSTRAP, CAUSAL WHY-INSPECTOR & STRATA LOG VERIFICATION
// ============================================================================

pub(super) fn split_uid64(id: &str) -> (u32, u32) {
    let uid = vestige_telemetry::fnv1a_64(id.as_bytes());
    let lo = u32::try_from(uid & 0xFFFF_FFFF).unwrap_or(0);
    let hi = u32::try_from(uid >> 32).unwrap_or(0);
    (lo, hi)
}

pub(super) fn clean_headline(content: &str) -> String {
    content
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map_or_default(|line| {
            line.chars()
                .take(120)
                .collect::<String>()
                .trim()
                .to_string()
        })
}

pub(super) fn extract_prefixed_tag(tags: &[String], prefix: &str) -> Option<String> {
    tags.iter().find_map(|tag| {
        tag.strip_prefix(prefix)
            .map(str::trim)
            .filter(|val| !val.is_empty())
            .map(ToString::to_string)
    })
}

pub(super) fn strip_trailing_line_col(raw: &str) -> &str {
    let mut cur = raw;
    for _ in 0..2 {
        if let Some((before, after)) = cur.rsplit_once(':')
            && !before.is_empty()
            && !before.ends_with(':')
            && !after.is_empty()
            && after.bytes().all(|b| b.is_ascii_digit())
        {
            cur = before;
        } else {
            break;
        }
    }
    cur
}

pub(super) fn normalize_file_candidate(raw: &str) -> Option<String> {
    let trimmed = raw
        .trim()
        .trim_matches(|c: char| {
            matches!(
                c,
                '`' | '\'' | '\"' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | ',' | ';'
            )
        })
        .trim_end_matches('.');
    if trimmed.is_empty()
        || trimmed.starts_with('-')
        || trimmed.contains("://")
        || trimmed.contains(char::is_whitespace)
        || trimmed.chars().any(char::is_control)
        || trimmed
            .bytes()
            .any(|b| matches!(b, b'*' | b'?' | b'$' | b'|' | b'&' | b'='))
    {
        return None;
    }
    let without_line = strip_trailing_line_col(trimmed);
    let norm = without_line.replace('\\', "/");
    let clean = norm.strip_prefix("./").unwrap_or(&norm);
    if !clean.contains('/') || clean.contains("..") || clean.contains("::") {
        return None;
    }
    let file_name = clean.rsplit('/').next()?;
    let (stem, ext) = file_name.rsplit_once('.')?;
    if stem.is_empty()
        || ext.is_empty()
        || ext.len() > 10
        || !ext.bytes().all(|b| b.is_ascii_alphanumeric())
        || !ext.bytes().any(|b| b.is_ascii_alphabetic())
    {
        return None;
    }
    Some(clean.to_string())
}

pub(super) fn extract_backtick_file_path(content: &str) -> Option<String> {
    let mut rest = content;
    while let Some(start) = rest.find('`') {
        let after_open = rest.get(start + 1..)?;
        let Some(end) = after_open.find('`') else {
            break;
        };
        let span = after_open.get(..end).unwrap_or("");
        if let Some(path) = normalize_file_candidate(span) {
            return Some(path);
        }
        rest = after_open.get(end + 1..).unwrap_or("");
    }
    None
}

pub(super) fn extract_file_paths_from_text(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_unique = |p: String| {
        if !out.contains(&p) {
            out.push(p);
        }
    };
    if let Some(bt) = extract_backtick_file_path(text) {
        push_unique(bt);
    }
    for token in text.split_whitespace() {
        if let Some(path) = normalize_file_candidate(token) {
            push_unique(path);
        }
    }
    out
}

#[derive(Debug, Clone)]
pub(super) struct NodeEnrichment {
    pub(super) headline: String,
    pub(super) file_anchor: Option<String>,
    pub(super) symbol_anchor: Option<String>,
    pub(super) commit_anchor: Option<String>,
    pub(super) project_anchor: Option<String>,
    pub(super) is_suppressed: bool,
}

pub(super) fn collect_strata_anchors(
    storage: &vestige_core::Storage,
    nodes: &[KnowledgeNode],
) -> std::collections::HashMap<String, (Option<String>, Option<String>)> {
    if let Some(map) = crate::strata_memory::read_store(storage, |store| {
        let mut out = std::collections::HashMap::with_capacity(nodes.len());
        for n in nodes {
            let anchors = store.anchors_for(&n.id);
            if let Some(first) = anchors.iter().find(|a| !a.file_path.trim().is_empty()) {
                out.insert(
                    n.id.clone(),
                    (
                        Some(first.file_path.trim().replace('\\', "/")),
                        first
                            .symbol
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(ToString::to_string),
                    ),
                );
            }
        }
        out
    }) {
        return map;
    }
    let ids: Vec<String> = nodes.iter().map(|n| n.id.clone()).collect();
    storage
        .code_anchors_for_nodes(&ids)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|(id, anchors)| {
            let first = anchors
                .into_iter()
                .find(|a| !a.file_path.trim().is_empty())?;
            Some((
                id,
                (
                    Some(first.file_path.trim().replace('\\', "/")),
                    first
                        .symbol
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string),
                ),
            ))
        })
        .collect()
}

pub(super) fn enrich_node(
    node: &KnowledgeNode,
    strata_anchors: &std::collections::HashMap<String, (Option<String>, Option<String>)>,
) -> NodeEnrichment {
    let (strata_file, strata_symbol) = strata_anchors
        .get(&node.id)
        .cloned()
        .unwrap_or((None, None));
    let file_anchor = strata_file
        .or_else(|| extract_prefixed_tag(&node.tags, "file:").map(|p| p.replace('\\', "/")))
        .or_else(|| extract_backtick_file_path(&node.content));
    let symbol_anchor = extract_prefixed_tag(&node.tags, "symbol:").or(strata_symbol);
    let commit_anchor = extract_prefixed_tag(&node.tags, "commit:");
    let project_anchor = extract_prefixed_tag(&node.tags, "project:");
    let is_suppressed = node.retention_strength <= 0.001;
    NodeEnrichment {
        headline: clean_headline(&node.content),
        file_anchor,
        symbol_anchor,
        commit_anchor,
        project_anchor,
        is_suppressed,
    }
}

pub(super) fn normalize_epoch_ms(raw: i64) -> i64 {
    if raw > 0 && raw < 100_000_000_000 {
        raw.saturating_mul(1_000)
    } else {
        raw.max(0)
    }
}
