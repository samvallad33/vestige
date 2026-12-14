//! Shared current-code retrieval and evidence contract for MCP delivery paths.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::Arc;

use serde_json::{Value, json};
use vestige_core::codebase::{AnchorStatus, AnchorVerification, verify_anchor};
use vestige_core::{KnowledgeNode, Storage};

pub(super) fn is_code_memory(node: &KnowledgeNode) -> bool {
    matches!(node.node_type.as_str(), "pattern" | "decision")
        && node
            .tags
            .iter()
            .any(|tag| tag == "codebase" || tag.starts_with("codebase:"))
}

pub(super) fn current_nodes(
    storage: &Arc<Storage>,
    kind: &str,
    codebase: Option<&str>,
    scope: &str,
    limit: i32,
) -> Result<Vec<KnowledgeNode>, String> {
    let tag = codebase.map(|c| format!("codebase:{c}"));
    storage
        .current_code_context_nodes(kind, tag.as_deref(), scope, limit)
        .map_err(|e| format!("Cannot read current code context: {e}"))
}

pub(super) struct ScopeCounts {
    pub(super) scope: String,
    pub(super) patterns: usize,
    pub(super) decisions: usize,
    pub(super) events: usize,
}

impl ScopeCounts {
    pub(super) fn has_advice(&self) -> bool {
        self.patterns + self.decisions > 0
    }

    pub(super) fn json(&self) -> Value {
        json!({
            "scope": self.scope,
            "patterns": self.patterns,
            "decisions": self.decisions,
            "events": self.events,
        })
    }
}

pub(super) fn code_scopes(
    storage: &Arc<Storage>,
    codebase: Option<&str>,
) -> Result<Vec<ScopeCounts>, String> {
    let tag = codebase.map(|c| format!("codebase:{c}"));
    let kinds: &[&str] = if tag.is_some() {
        &["pattern", "decision", "event"]
    } else {
        &["pattern", "decision"]
    };
    let mut by_scope: BTreeMap<String, ScopeCounts> = BTreeMap::new();
    for kind in kinds {
        let counts = storage
            .current_code_context_scope_counts(kind, tag.as_deref())
            .map_err(|e| format!("scope listing is unavailable on this storage backend: {e}"))?;
        for (scope, count) in counts {
            let row = by_scope.entry(scope.clone()).or_insert(ScopeCounts {
                scope,
                patterns: 0,
                decisions: 0,
                events: 0,
            });
            match *kind {
                "pattern" => row.patterns = count,
                "decision" => row.decisions = count,
                _ => row.events = count,
            }
        }
    }
    Ok(by_scope.into_values().collect())
}

pub(super) fn summary(content: &str) -> String {
    let body = content
        .lines()
        .find(|l| !l.trim().is_empty() && !l.trim().starts_with('#'))
        .unwrap_or(content)
        .trim();
    let end = body.find(". ").map_or(body.len(), |i| i + 1).min(240);
    body.get(..body.floor_char_boundary(end))
        .unwrap_or(body)
        .to_string()
}

pub(super) fn annotate(
    storage: &Arc<Storage>,
    items: &mut [Value],
    repo_path: Option<&str>,
    enabled: bool,
) -> Result<Value, String> {
    annotate_with(storage, items, repo_path, enabled, true)
}

pub(super) fn annotate_with(
    storage: &Arc<Storage>,
    items: &mut [Value],
    repo_path: Option<&str>,
    enabled: bool,
    persist: bool,
) -> Result<Value, String> {
    let root = repo_path
        .filter(|_| enabled)
        .filter(|s| !s.trim().is_empty())
        .and_then(|s| std::fs::canonicalize(s.trim()).ok())
        .filter(|p| p.is_dir());
    let Some(root) = root else {
        let reason = if enabled {
            "Pass repoPath for an available checkout; source evidence was not checked"
        } else {
            "Source verification disabled by caller"
        };
        for item in items {
            if let Some(obj) = item.as_object_mut() {
                obj.insert("anchorStatus".into(), json!("unverifiable"));
                obj.insert(
                    "evidence".into(),
                    json!({
                        "state": "unavailable",
                        "reason": reason,
                        "checkedAnchors": 0,
                        "totalAnchors": null,
                        "claimVerified": false
                    }),
                );
            }
        }
        return Ok(json!({"enabled": false, "reason": reason, "repoPath": null}));
    };
    let ids: Vec<String> = items
        .iter()
        .filter_map(|v| v.get("id").and_then(Value::as_str).map(str::to_owned))
        .collect();
    let verified = verify_nodes_with(storage, &root, &ids, persist)?;
    annotate_items(items, &verified);
    let fresh = verified.values().filter(|(s, _)| s.is_fresh()).count();
    let stale = verified.values().filter(|(s, _)| s.is_stale()).count();
    Ok(json!({
        "enabled": true,
        "repoPath": root,
        "checked": ids.len(),
        "fresh": fresh,
        "stale": stale,
        "unverifiable": ids.len() - fresh - stale,
        "warning": (stale > 0).then(|| format!("{stale} code memories need rechecking; inspect staleReason before acting")),
        "basis": "live checkout; source-span matches do not prove natural-language claims"
    }))
}

pub(super) fn verification_json(v: &AnchorVerification) -> Value {
    json!({
        "anchorId": v.anchor_id,
        "checkedAt": v.checked_at.to_rfc3339(),
        "path": v.file_path,
        "symbol": v.symbol,
        "status": v.status.as_str(),
        "detail": v.detail,
        "recordedLine": v.recorded_line,
        "currentLine": v.current_line,
    })
}

fn worst_status(verifications: &[AnchorVerification]) -> AnchorStatus {
    if verifications
        .iter()
        .any(|v| v.status == AnchorStatus::Missing)
    {
        AnchorStatus::Missing
    } else if verifications
        .iter()
        .any(|v| v.status == AnchorStatus::Drifted)
    {
        AnchorStatus::Drifted
    } else if !verifications.is_empty() && verifications.iter().all(|v| v.status.is_fresh()) {
        if verifications
            .iter()
            .any(|v| v.status == AnchorStatus::Moved)
        {
            AnchorStatus::Moved
        } else {
            AnchorStatus::Verified
        }
    } else {
        AnchorStatus::Unverifiable
    }
}

pub(super) fn verify_nodes(
    storage: &Arc<Storage>,
    repo_root: &Path,
    node_ids: &[String],
) -> Result<HashMap<String, (AnchorStatus, Vec<AnchorVerification>)>, String> {
    verify_nodes_with(storage, repo_root, node_ids, true)
}

pub(super) fn verify_nodes_with(
    storage: &Arc<Storage>,
    repo_root: &Path,
    node_ids: &[String],
    persist: bool,
) -> Result<HashMap<String, (AnchorStatus, Vec<AnchorVerification>)>, String> {
    let mut out = HashMap::new();
    let mut by_node = storage
        .code_anchors_for_nodes(node_ids)
        .map_err(|e| format!("Cannot read code anchors: {e}"))?;
    let mut seen = BTreeSet::new();
    let mut order: Vec<String> = node_ids
        .iter()
        .filter(|id| by_node.contains_key(*id) && seen.insert(id.as_str()))
        .cloned()
        .collect();
    let mut rest: Vec<String> = by_node
        .keys()
        .filter(|id| !seen.contains(id.as_str()))
        .cloned()
        .collect();
    rest.sort();
    order.extend(rest);

    for node_id in order {
        let anchors = by_node.remove(&node_id).unwrap_or_default();
        let mut verdicts = Vec::with_capacity(anchors.len());
        for anchor in &anchors {
            let v = verify_anchor(anchor, repo_root);
            if persist
                && (anchor.last_status != Some(v.status) || anchor.last_verified_at.is_none())
            {
                let _ = storage.record_anchor_verification(&anchor.id, v.status, v.checked_at);
            }
            verdicts.push(v);
        }
        out.insert(node_id, (worst_status(&verdicts), verdicts));
    }
    Ok(out)
}

pub(super) fn annotate_items(
    items: &mut [Value],
    verified: &HashMap<String, (AnchorStatus, Vec<AnchorVerification>)>,
) -> Vec<String> {
    let mut stale_ids = Vec::new();
    for item in items.iter_mut() {
        let Some(id) = item.get("id").and_then(Value::as_str).map(str::to_string) else {
            continue;
        };
        let Some(obj) = item.as_object_mut() else {
            continue;
        };

        if let Some((status, verdicts)) = verified.get(&id) {
            obj.insert(
                "anchorStatus".to_string(),
                Value::String(status.as_str().to_string()),
            );
            obj.insert(
                "anchors".to_string(),
                Value::Array(verdicts.iter().map(verification_json).collect()),
            );
            let matching = verdicts.iter().filter(|v| v.status.is_fresh()).count();
            let checked = verdicts
                .iter()
                .filter(|v| v.status != AnchorStatus::Unverifiable)
                .count();
            let state = if status.is_stale() {
                "needs_recheck"
            } else if matching == verdicts.len() && matching > 0 {
                "unchanged_evidence"
            } else if checked > 0 {
                "partial"
            } else {
                "unavailable"
            };
            obj.insert(
                "evidence".into(),
                json!({
                    "state": state,
                    "checkedAnchors": checked,
                    "matchingAnchors": matching,
                    "totalAnchors": verdicts.len(),
                    "claimVerified": false,
                }),
            );
            if status.is_stale() {
                stale_ids.push(id);
                let reason = verdicts
                    .iter()
                    .filter(|v| v.is_stale())
                    .map(|v| v.detail.clone())
                    .collect::<Vec<_>>()
                    .join(" ");
                obj.insert("stale".to_string(), Value::Bool(true));
                obj.insert("staleReason".to_string(), Value::String(reason));
            }
        } else {
            obj.insert(
                "evidence".into(),
                json!({
                    "state": "unanchored",
                    "checkedAnchors": 0,
                    "matchingAnchors": 0,
                    "totalAnchors": 0,
                    "claimVerified": false,
                }),
            );
            obj.insert(
                "anchorStatus".to_string(),
                Value::String("unanchored".to_string()),
            );
            obj.insert(
                "anchorNote".to_string(),
                Value::String(
                    "This memory has no source anchor, so Vestige cannot check it against the code. It may be perfectly correct - it just cannot prove it."
                        .to_string(),
                ),
            );
        }
    }
    stale_ids
}
