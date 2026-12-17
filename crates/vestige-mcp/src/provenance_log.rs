//! #774 quarantine records carried by admitted frames folded during mesh sync.

#![forbid(unsafe_code)]

use serde_json::{Value, json};
use strata::store::{IngestInput, StrataStore};
use vestige_core::Storage;
use vestige_core::provenance::{
    decode_hex_32, encode_hex, project_provenance_bodies, quarantine_body, release_body,
};

use crate::strata_memory::with_store;
use crate::unicode_firewall::scrub_untrusted_text_lossy;

const TARGET_SCOPE_TAG_PREFIX: &str = "provenance-scope:";

pub fn quarantine(storage: &Storage, summary: &str) -> Result<Value, String> {
    with_store(storage, |store| quarantine_store(store, summary))?
}

pub fn quarantine_in_scope(
    storage: &Storage,
    summary: &str,
    target_scope: &str,
) -> Result<Value, String> {
    with_store(storage, |store| {
        quarantine_store_in_scope(store, summary, target_scope)
    })?
}

pub fn release(storage: &Storage, receipt_hex: &str, anchor_hex: &str) -> Result<Value, String> {
    with_store(storage, |store| {
        release_store(store, receipt_hex, anchor_hex)
    })?
}

pub fn status(storage: &Storage) -> Result<Value, String> {
    with_store(storage, |s| status_store(s))
}

fn normalize_quarantine_summary(summary: &str) -> Result<String, String> {
    let scrubbed = scrub_untrusted_text_lossy(summary);
    let collapsed: String = scrubbed
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if collapsed.is_empty() {
        return Err("summary must not be empty".to_string());
    }
    Ok(collapsed)
}

pub fn quarantine_store(store: &mut StrataStore, summary: &str) -> Result<Value, String> {
    let normalized = normalize_quarantine_summary(summary)?;
    let (body, receipt) = quarantine_body("", &normalized)?;
    let appended = ingest_marker_if_absent(store, &body, &["provenance:quarantine".to_string()])?;
    Ok(outcome(
        "quarantined",
        appended,
        &receipt.receipt_digest,
        store,
    ))
}

pub fn quarantine_store_in_scope(
    store: &mut StrataStore,
    summary: &str,
    target_scope: &str,
) -> Result<Value, String> {
    let normalized = normalize_quarantine_summary(summary)?;
    let (body, receipt) = quarantine_body("", &normalized)?;
    let trimmed_scope = target_scope.trim();
    let mut tags = vec!["provenance:quarantine".to_string()];
    if !trimmed_scope.is_empty() {
        tags.push(format!("{TARGET_SCOPE_TAG_PREFIX}{trimmed_scope}"));
    }
    let appended = ingest_marker_if_absent(store, &body, &tags)?;
    Ok(outcome(
        "quarantined",
        appended,
        &receipt.receipt_digest,
        store,
    ))
}

pub fn release_store(
    store: &mut StrataStore,
    receipt_hex: &str,
    anchor_hex: &str,
) -> Result<Value, String> {
    release_store_with_scope_override(store, receipt_hex, anchor_hex, None)
}

pub fn release_store_in_scope(
    store: &mut StrataStore,
    receipt_hex: &str,
    anchor_hex: &str,
    target_scope: &str,
) -> Result<Value, String> {
    release_store_with_scope_override(store, receipt_hex, anchor_hex, Some(target_scope))
}

fn resolve_quarantine_target_scope(store: &StrataStore, summary: &str) -> String {
    for node in store.nodes().iter().rev() {
        if !node.is_live() {
            continue;
        }
        if node.content.ends_with(summary)
            && node.tags.iter().any(|t| t == "provenance:quarantine")
        {
            if let Some(tagged_scope) = node
                .tags
                .iter()
                .find_map(|t| t.strip_prefix(TARGET_SCOPE_TAG_PREFIX))
                .filter(|s| !s.trim().is_empty())
            {
                return tagged_scope.trim().to_string();
            }
            if !node.scope.trim().is_empty() {
                return node.scope.trim().to_string();
            }
        }
    }
    vestige_core::DEFAULT_MEMORY_SCOPE.to_string()
}

fn release_store_with_scope_override(
    store: &mut StrataStore,
    receipt_hex: &str,
    anchor_hex: &str,
    scope_override: Option<&str>,
) -> Result<Value, String> {
    let receipt_digest = decode_hex_32(receipt_hex).ok_or("receipt must be 64 hex characters")?;
    let anchor_digest = decode_hex_32(anchor_hex).ok_or("anchor must be 64 hex characters")?;
    let known = project_provenance_bodies(&store.mesh_upsert_contents());
    let summary = known
        .retained
        .iter()
        .find(|record| record.receipt.receipt_digest == receipt_digest)
        .map(|record| record.summary.clone())
        .ok_or_else(|| "no quarantined memory has that receipt".to_string())?;
    let target_scope = scope_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(
            || resolve_quarantine_target_scope(store, &summary),
            ToString::to_string,
        );
    let marker = release_body(receipt_digest, anchor_digest);
    let appended = ingest_marker_if_absent(store, &marker, &["provenance:release".to_string()])?;
    if appended {
        let now_ms = chrono::Utc::now().timestamp_millis().max(1);
        ingest_released_memory_if_absent(
            store,
            &summary,
            &[
                format!("anchor:{}", encode_hex(&anchor_digest)),
                "provenance:released".to_string(),
            ],
            &target_scope,
            now_ms,
        )?;
    }
    Ok(outcome("released", appended, &receipt_digest, store))
}

pub fn status_store(store: &StrataStore) -> Value {
    let view = project_provenance_bodies(&store.mesh_upsert_contents());
    let quarantined: Vec<Value> = view
        .quarantined
        .iter()
        .map(|r| {
            json!({
                "receipt_digest": encode_hex(&r.receipt.receipt_digest),
                "summary_digest": encode_hex(&r.receipt.summary_digest),
                "summary": r.summary,
                "reason": r.receipt.reason,
            })
        })
        .collect();
    let released: Vec<Value> = view
        .released
        .iter()
        .map(|r| {
            json!({
                "receipt_digest": encode_hex(&r.receipt_digest),
                "anchor_digest": encode_hex(&r.anchor_digest),
                "summary": r.summary,
            })
        })
        .collect();
    json!({
        "mesh_digest": encode_hex(&store.mesh_digest()),
        "quarantined": quarantined,
        "released": released,
        "retained_quarantine_bodies": view.retained.len(),
    })
}

fn outcome(state: &str, appended: bool, receipt: &[u8; 32], store: &StrataStore) -> Value {
    json!({
        "state": state,
        "appended": appended,
        "receipt_digest": encode_hex(receipt),
        "mesh_digest": encode_hex(&store.mesh_digest()),
    })
}

fn ingest_marker_if_absent(
    store: &mut StrataStore,
    content: &str,
    tags: &[String],
) -> Result<bool, String> {
    if store
        .nodes()
        .iter()
        .any(|node| node.is_live() && node.content == content)
    {
        return Ok(false);
    }
    let digest = blake3::hash(content.as_bytes()).to_hex().to_string();
    store
        .ingest_in_scope(
            IngestInput {
                content: content.to_string(),
                source: Some(strata::store::SourceKey {
                    system: "system:provenance".to_string(),
                    project: String::new(),
                    id: digest,
                }),
                node_type: "provenance".to_string(),
                tags: tags.to_vec(),
                created_at_ms: Some(0),
                ..IngestInput::default()
            },
            "",
        )
        .map_err(|err| err.to_string())?;
    Ok(true)
}

fn ingest_released_memory_if_absent(
    store: &mut StrataStore,
    content: &str,
    tags: &[String],
    target_scope: &str,
    created_at_ms: i64,
) -> Result<bool, String> {
    if let Some(first) = crate::tools::bot_fleet::scan_concealed_unicode(content).first() {
        return Err(format!(
            "UNICODE_CONCEALMENT_REJECTED in provenance_log: {} ({})",
            first.kind, first.codepoint
        ));
    }
    if store
        .nodes()
        .iter()
        .any(|node| node.is_live() && node.content == content && node.scope == target_scope)
    {
        return Ok(false);
    }
    let digest = blake3::hash(content.as_bytes()).to_hex().to_string();
    store
        .ingest_in_scope(
            IngestInput {
                content: content.to_string(),
                source: Some(strata::store::SourceKey {
                    system: "system:provenance".to_string(),
                    project: target_scope.to_string(),
                    id: digest,
                }),
                node_type: "fact".to_string(),
                tags: tags.to_vec(),
                created_at_ms: Some(created_at_ms),
                ..IngestInput::default()
            },
            target_scope,
        )
        .map_err(|err| err.to_string())?;
    Ok(true)
}
