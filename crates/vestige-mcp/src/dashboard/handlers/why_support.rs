use super::*;

#[derive(Debug, Default, Deserialize)]
pub struct ObservatoryWhyParams {
    #[serde(alias = "memoryId")]
    pub memory_id: Option<String>,
    #[serde(alias = "stopDigest")]
    pub stop_digest: Option<String>,
    #[serde(alias = "receiptId")]
    pub receipt_id: Option<String>,
    pub decision: Option<String>,
    #[serde(alias = "uidLo")]
    pub uid_lo: Option<u32>,
    #[serde(alias = "uidHi")]
    pub uid_hi: Option<u32>,
    pub session: Option<String>,
    pub file: Option<String>,
    pub rule: Option<String>,
    pub target: Option<String>,
}

pub(super) fn is_non_stop_pseudo_rule(rule: &str) -> bool {
    let lower = rule.trim().to_ascii_lowercase();
    lower == "allow"
        || lower == "allowed"
        || lower == "pass"
        || lower == "fork"
        || lower == "join"
        || lower == "exit"
        || lower.starts_with("exit ")
        || lower.starts_with("exit+")
        || lower.starts_with("exit:")
        || lower.starts_with("exit=")
}

pub(super) fn classify_decision_token(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_uppercase().as_str() {
        "STOP" | "STOPPED" | "BLOCK" | "BLOCKED" | "DENY" | "DENIED" | "QUARANTINE" => Some("stop"),
        "ALLOW" | "ALLOWED" | "PASS" | "PASSED" | "OK" => Some("allow"),
        "RECALLED" | "SAVED" | "RECORDED" | "COMMITTED" | "SUPPRESSED" | "MEMORY" => Some("memory"),
        _ => None,
    }
}

pub(super) fn trimmed_opt(opt: Option<&str>) -> Option<&str> {
    opt.map(str::trim).filter(|s| !s.is_empty())
}

pub(super) fn paths_overlap(a: &str, b: &str) -> bool {
    let na = a.trim().replace('\\', "/");
    let nb = b.trim().replace('\\', "/");
    let ca = na.strip_prefix("./").unwrap_or(&na);
    let cb = nb.strip_prefix("./").unwrap_or(&nb);
    if ca.is_empty() || cb.is_empty() {
        return false;
    }
    if ca == cb {
        return true;
    }
    ca.ends_with(&format!("/{cb}")) || cb.ends_with(&format!("/{ca}"))
}

pub(super) fn tokenize_for_context_match(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-' && c != '.')
        .map(|tok| tok.trim_matches('.').to_ascii_lowercase())
        .filter(|tok| tok.len() >= 3)
        .collect()
}

pub(super) fn format_why_memory_entry(
    node: &KnowledgeNode,
    enriched: &NodeEnrichment,
    relation: &str,
) -> Value {
    let (uid_lo, uid_hi) = split_uid64(&node.id);
    serde_json::json!({
        "kind": "memory",
        "id": node.id,
        "uidLo": uid_lo,
        "uidHi": uid_hi,
        "headline": enriched.headline,
        "content": node.content,
        "nodeType": node.node_type,
        "fileAnchor": enriched.file_anchor,
        "symbolAnchor": enriched.symbol_anchor,
        "commitAnchor": enriched.commit_anchor,
        "projectAnchor": enriched.project_anchor,
        "retention": node.retention_strength,
        "storageStrength": node.storage_strength,
        "isSuppressed": enriched.is_suppressed,
        "relation": relation,
    })
}

pub(super) fn resolve_why_anchor_node(
    storage: &vestige_core::Storage,
    loaded_nodes: &[KnowledgeNode],
    strata_anchors: &std::collections::HashMap<String, (Option<String>, Option<String>)>,
    memory_id: Option<&str>,
    uid_pair: Option<(u32, u32)>,
    file: Option<&str>,
) -> Option<KnowledgeNode> {
    if let Some(mid) = memory_id {
        if let Ok(Some(node)) = storage.get_node(mid) {
            return Some(node);
        }
        let resolution = storage.resolve_handle(mid);
        if let Some(first_id) = resolution.ids.first()
            && let Ok(Some(node)) = storage.get_node(first_id)
        {
            return Some(node);
        }
        if let Some((cand_id, _)) = resolution.candidates.first()
            && let Ok(Some(node)) = storage.get_node(cand_id)
        {
            return Some(node);
        }
        if let Some(found) = loaded_nodes.iter().find(|n| n.id.starts_with(mid)) {
            return Some(found.clone());
        }
    }
    if let Some((want_lo, want_hi)) = uid_pair {
        if let Some(found) = loaded_nodes
            .iter()
            .find(|n| split_uid64(&n.id) == (want_lo, want_hi))
        {
            return Some(found.clone());
        }
        let mut offset = 200_i32;
        while offset <= 5_200 {
            let page = storage.get_all_nodes(500, offset).unwrap_or_default();
            if page.is_empty() {
                break;
            }
            if let Some(found) = page
                .iter()
                .find(|n| split_uid64(&n.id) == (want_lo, want_hi))
            {
                return Some(found.clone());
            }
            if page.len() < 500 {
                break;
            }
            offset += 500;
        }
    }
    if let Some(target_file) = file {
        for n in loaded_nodes {
            let enriched = enrich_node(n, strata_anchors);
            if enriched
                .file_anchor
                .as_deref()
                .is_some_and(|fa| paths_overlap(fa, target_file))
            {
                return Some(n.clone());
            }
        }
    }
    None
}
