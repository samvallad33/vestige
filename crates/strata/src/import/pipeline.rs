//! Shared deterministic import pipeline, git exact-match binder, secret scanner,
//! resumable checkpoints, and `ImportReceipt` (#775 & #774).

use std::collections::{BTreeMap, BTreeSet};

use crate::import::connector::{RawSourceRecord, SourceConnector};

mod checks;
mod jsonl;
mod types;

pub use jsonl::JsonlSnapshotConnector;
pub use types::{
    GitExactIndex, HoldReason, ImportCheckpoint, ImportOptions, ImportReceipt, ImportRunOutput,
    ImportedFrame, SecretFinding, VectorAuditStub,
};

use checks::{
    MAX_TEXT_BYTES, compute_vector_stub, deterministic_mem_id, scan_text_secrets,
    split_oversized_text, strip_vectors_from_metadata,
};
use types::normalize_safe_relative_path;

/// Execute the Wave 14N universal import pipeline over any [`SourceConnector`].
pub fn run_import(
    connector: &dyn SourceConnector,
    collection: &str,
    opts: ImportOptions,
) -> ImportRunOutput {
    let mut read_errors = Vec::new();
    let mut reason_codes = BTreeSet::new();

    let snapshot_digest = match connector.snapshot_digest(collection) {
        Ok(d) => d,
        Err(e) => {
            reason_codes.insert(e.code.clone());
            read_errors.push(e);
            "unavailable".to_string()
        }
    };

    let reported_count = match connector.count(collection) {
        Ok(c) => c,
        Err(e) => {
            reason_codes.insert(e.code.clone());
            read_errors.push(e);
            None
        }
    };

    let (mut cursor, mut raw_records) = match opts.resume_checkpoint {
        Some(cp) if cp.collection == collection && cp.verify() => {
            (cp.next_cursor, cp.staged_records)
        }
        _ => (None, Vec::new()),
    };

    let mut pages_pulled = 0usize;
    loop {
        if let Some(limit) = opts.stop_after_pages
            && pages_pulled >= limit
        {
            let cp = ImportCheckpoint::seal(collection.to_string(), cursor, raw_records);
            return ImportRunOutput {
                frames: Vec::new(),
                receipt: ImportReceipt {
                    connector_slug: connector.slug().to_string(),
                    connector_family: connector.family().code().to_string(),
                    connector_version: connector.version().to_string(),
                    collection: collection.to_string(),
                    snapshot_digest,
                    canonical_head: "paused-at-checkpoint".to_string(),
                    imported_count: 0,
                    linked_count: 0,
                    held_count: 0,
                    held_reasons: BTreeMap::new(),
                    id_map: BTreeMap::new(),
                    unresolved_refs: Vec::new(),
                    ambiguous_refs: Vec::new(),
                    reason_codes: vec!["PausedAtCheckpoint".to_string()],
                    read_errors,
                    secret_findings: Vec::new(),
                },
                pending_checkpoint: Some(cp),
            };
        }

        match connector.pull_page(collection, cursor.as_deref()) {
            Ok(page) => {
                raw_records.extend(page.records);
                pages_pulled += 1;
                match page.next_cursor {
                    Some(next) => cursor = Some(next),
                    None => break,
                }
            }
            Err(e) => {
                reason_codes.insert(e.code.clone());
                read_errors.push(e);
                break;
            }
        }
    }

    if let Some(expected) = reported_count
        && (raw_records.len() as u64) != expected
    {
        reason_codes.insert("IncompleteExport".to_string());
    }

    raw_records.sort_by(|a, b| a.source_id.cmp(&b.source_id));

    let mut expanded_records = Vec::with_capacity(raw_records.len());
    for rec in raw_records {
        if let Some(ref txt) = rec.text
            && txt.len() > MAX_TEXT_BYTES
        {
            let pieces = split_oversized_text(txt);
            let root_id = rec.source_id.clone();
            for (chunk_idx, piece) in pieces.into_iter().enumerate() {
                let chunk_source_id = if chunk_idx == 0 {
                    root_id.clone()
                } else {
                    format!("{root_id}#chunk-{chunk_idx}")
                };
                let mut cites = rec.cites.clone();
                if chunk_idx > 0 {
                    cites.push(root_id.clone());
                }
                expanded_records.push(RawSourceRecord {
                    source_id: chunk_source_id,
                    text: Some(piece),
                    metadata: rec.metadata.clone(),
                    embedding: if chunk_idx == 0 {
                        rec.embedding.clone()
                    } else {
                        None
                    },
                    commit_ref: rec.commit_ref.clone(),
                    file_paths: rec.file_paths.clone(),
                    cites,
                });
            }
        } else {
            expanded_records.push(rec);
        }
    }

    let mut id_map = BTreeMap::new();
    for rec in &expanded_records {
        id_map
            .entry(rec.source_id.clone())
            .or_insert_with(|| deterministic_mem_id(connector.slug(), collection, &rec.source_id));
    }

    let mut cited_targets = BTreeSet::new();
    for rec in &expanded_records {
        for c in &rec.cites {
            if id_map.contains_key(c) {
                cited_targets.insert(c.clone());
            }
        }
    }

    let writer_id = format!("importer:{}", connector.slug());
    let mut frames = Vec::new();
    let mut held_reasons = BTreeMap::new();
    let mut unresolved_refs = Vec::new();
    let mut ambiguous_refs = Vec::new();
    let mut secret_findings = Vec::new();
    let mut processed_ids = BTreeSet::new();
    let mut chain_head = *blake3::hash(b"strata-import-genesis").as_bytes();
    let mut linked_count = 0usize;

    for rec in expanded_records {
        if !processed_ids.insert(rec.source_id.clone()) {
            held_reasons.insert(
                format!("{}#dup", rec.source_id),
                HoldReason::DuplicateSourceId,
            );
            reason_codes.insert("DuplicateSourceId".to_string());
            continue;
        }

        let mem_id = id_map
            .get(&rec.source_id)
            .cloned()
            .unwrap_or_else(|| deterministic_mem_id(connector.slug(), collection, &rec.source_id));
        let (clean_meta, meta_vec_stub) = strip_vectors_from_metadata(&rec.metadata);
        let vec_stub = rec
            .embedding
            .as_deref()
            .map(compute_vector_stub)
            .or(meta_vec_stub);

        let text = match &rec.text {
            Some(t) if !t.trim().is_empty() => t.clone(),
            _ => {
                held_reasons.insert(rec.source_id, HoldReason::NoTextPayload);
                reason_codes.insert("NoTextPayload".to_string());
                continue;
            }
        };

        let rec_secrets = scan_text_secrets(&rec.source_id, &text);
        let has_secret = !rec_secrets.is_empty();
        secret_findings.extend(rec_secrets);

        let mut commit_anchor = None;
        let mut verified_files = Vec::new();
        if let Some(cref) = &rec.commit_ref {
            if let Some(git) = &opts.git_index {
                match git.resolve_commit(cref) {
                    Ok(Some(full_sha)) => {
                        for fp in &rec.file_paths {
                            if let Some(norm) = normalize_safe_relative_path(fp)
                                && (git.verify_file_at_commit(&full_sha, &norm)
                                    || git.commits.get(&full_sha).is_some_and(BTreeSet::is_empty))
                            {
                                verified_files.push(norm);
                            } else {
                                unresolved_refs.push(format!("{}:{fp}", rec.source_id));
                            }
                        }
                        commit_anchor = Some(full_sha);
                    }
                    Ok(None) => unresolved_refs.push(format!("{}:{cref}", rec.source_id)),
                    Err("AmbiguousRef") => {
                        ambiguous_refs.push(format!("{}:{cref}", rec.source_id));
                        reason_codes.insert("AmbiguousRef".to_string());
                    }
                    Err(_) => {}
                }
            } else {
                unresolved_refs.push(format!("{}:{cref}", rec.source_id));
            }
        } else {
            for fp in &rec.file_paths {
                if let Some(norm) = normalize_safe_relative_path(fp) {
                    verified_files.push(norm);
                } else {
                    unresolved_refs.push(format!("{}:{fp}", rec.source_id));
                }
            }
        }

        let mut cited_mem_ids = Vec::new();
        for c in &rec.cites {
            if let Some(target_mem) = id_map.get(c) {
                cited_mem_ids.push(target_mem.clone());
            } else {
                unresolved_refs.push(format!("{}->{c}", rec.source_id));
            }
        }

        let has_anchor = commit_anchor.is_some()
            || !verified_files.is_empty()
            || !cited_mem_ids.is_empty()
            || cited_targets.contains(&rec.source_id);

        let quarantined = if has_secret {
            held_reasons.insert(rec.source_id.clone(), HoldReason::SecretDetected);
            reason_codes.insert("SecretDetected".to_string());
            Some(HoldReason::SecretDetected)
        } else if has_anchor {
            linked_count += 1;
            None
        } else {
            held_reasons.insert(rec.source_id.clone(), HoldReason::MissingProvenanceReceipt);
            reason_codes.insert("MissingProvenanceReceipt".to_string());
            Some(HoldReason::MissingProvenanceReceipt)
        };

        let metadata_json = match serde_json::to_string(&clean_meta) {
            Ok(s) => s,
            Err(_) => "{}".to_string(),
        };

        let mut fh = blake3::Hasher::new();
        fh.update(&chain_head);
        fh.update(mem_id.as_bytes());
        fh.update(rec.source_id.as_bytes());
        fh.update(text.as_bytes());
        fh.update(metadata_json.as_bytes());
        if let Some(ca) = &commit_anchor {
            fh.update(ca.as_bytes());
        }
        for vf in &verified_files {
            fh.update(vf.as_bytes());
        }
        for cm in &cited_mem_ids {
            fh.update(cm.as_bytes());
        }
        if let Some(q) = &quarantined {
            fh.update(format!("{q:?}").as_bytes());
        }
        chain_head = *fh.finalize().as_bytes();
        let frame_hash = blake3::Hash::from_bytes(chain_head).to_hex().to_string();

        frames.push(ImportedFrame {
            mem_id,
            source_id: rec.source_id,
            writer_id: writer_id.clone(),
            text,
            metadata_json,
            vector_audit: vec_stub,
            commit_anchor,
            verified_files,
            cited_mem_ids,
            quarantined,
            frame_hash,
        });
    }

    let canonical_head = blake3::Hash::from_bytes(chain_head).to_hex().to_string();
    let held_count = held_reasons.len();
    let imported_count = frames.len();

    ImportRunOutput {
        frames,
        receipt: ImportReceipt {
            connector_slug: connector.slug().to_string(),
            connector_family: connector.family().code().to_string(),
            connector_version: connector.version().to_string(),
            collection: collection.to_string(),
            snapshot_digest,
            canonical_head,
            imported_count,
            linked_count,
            held_count,
            held_reasons,
            id_map,
            unresolved_refs,
            ambiguous_refs,
            reason_codes: reason_codes.into_iter().collect(),
            read_errors,
            secret_findings,
        },
        pending_checkpoint: None,
    }
}

/// Appends a reversible release frame freeing a previously quarantined record
/// once an exact causal anchor arrives (#775 section 4).
#[allow(
    clippy::needless_pass_by_value,
    reason = "public frame-release API accepts owned commit SHA"
)]
pub fn release_quarantined_frame(
    frame: &ImportedFrame,
    verified_commit_sha: String,
) -> ImportedFrame {
    let mut released = frame.clone();
    released.commit_anchor = Some(verified_commit_sha.clone());
    released.quarantined = None;
    let mut fh = blake3::Hasher::new();
    fh.update(frame.frame_hash.as_bytes());
    fh.update(b":release:");
    fh.update(verified_commit_sha.as_bytes());
    released.frame_hash = fh.finalize().to_hex().to_string();
    released
}
