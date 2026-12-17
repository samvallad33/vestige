//! Shared deterministic import pipeline, git exact-match binder, secret scanner,
//! resumable checkpoints, and `ImportReceipt` (#775 & #774).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::import::connector::{
    ConnectorFamily, ConnectorReadError, PullPage, RawSourceRecord, SourceConnector,
};

/// Reason code for a quarantined / held record during import.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HoldReason {
    MissingProvenanceReceipt,
    NoTextPayload,
    DuplicateSourceId,
    OversizedPayload,
    SecretDetected,
}

/// Stripped vector audit summary (vectors NEVER enter Strata ranking).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorAuditStub {
    pub dims: usize,
    pub blake3_hex: String,
}

/// Canonical frame produced by the importer for Strata admission.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportedFrame {
    pub mem_id: String,
    pub source_id: String,
    pub writer_id: String,
    pub text: String,
    pub metadata_json: String,
    pub vector_audit: Option<VectorAuditStub>,
    pub commit_anchor: Option<String>,
    pub verified_files: Vec<String>,
    pub cited_mem_ids: Vec<String>,
    pub quarantined: Option<HoldReason>,
    pub frame_hash: String,
}

/// Secret finding summary recorded in the `ImportReceipt`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecretFinding {
    pub source_id: String,
    pub pattern: String,
}

/// Complete cryptographic `ImportReceipt` emitted by every import run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportReceipt {
    pub connector_slug: String,
    pub connector_family: String,
    pub connector_version: String,
    pub collection: String,
    pub snapshot_digest: String,
    pub canonical_head: String,
    pub imported_count: usize,
    pub linked_count: usize,
    pub held_count: usize,
    pub held_reasons: BTreeMap<String, HoldReason>,
    pub id_map: BTreeMap<String, String>,
    pub unresolved_refs: Vec<String>,
    pub ambiguous_refs: Vec<String>,
    pub reason_codes: Vec<String>,
    pub read_errors: Vec<ConnectorReadError>,
    pub secret_findings: Vec<SecretFinding>,
}

/// Resumable signed cursor checkpoint so interrupted imports finish identically.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportCheckpoint {
    pub collection: String,
    pub next_cursor: Option<String>,
    pub staged_records: Vec<RawSourceRecord>,
    pub checkpoint_blake3: String,
}

impl ImportCheckpoint {
    fn compute_hash(
        collection: &str,
        next_cursor: Option<&str>,
        staged_records: &[RawSourceRecord],
    ) -> String {
        let mut h = blake3::Hasher::new();
        let push = |h: &mut blake3::Hasher, bytes: &[u8]| {
            h.update(&(bytes.len() as u64).to_le_bytes());
            h.update(bytes);
        };
        push(&mut h, collection.as_bytes());
        if let Some(c) = next_cursor {
            h.update(&[1]);
            push(&mut h, c.as_bytes());
        } else {
            h.update(&[0]);
        }
        h.update(&(staged_records.len() as u64).to_le_bytes());
        for rec in staged_records {
            if let Ok(bytes) = serde_json::to_vec(rec) {
                push(&mut h, &bytes);
            }
        }
        h.finalize().to_hex().to_string()
    }

    pub fn seal(
        collection: String,
        next_cursor: Option<String>,
        staged_records: Vec<RawSourceRecord>,
    ) -> Self {
        let checkpoint_blake3 =
            Self::compute_hash(&collection, next_cursor.as_deref(), &staged_records);
        Self {
            collection,
            next_cursor,
            staged_records,
            checkpoint_blake3,
        }
    }

    pub fn verify(&self) -> bool {
        Self::compute_hash(
            &self.collection,
            self.next_cursor.as_deref(),
            &self.staged_records,
        ) == self.checkpoint_blake3
    }

    pub fn save_to_file(&self, path: &Path) -> std::io::Result<()> {
        let bytes = serde_json::to_vec_pretty(self).map_err(std::io::Error::other)?;
        fs::write(path, bytes)
    }

    pub fn load_from_file(path: &Path) -> std::io::Result<Self> {
        let cp: Self = serde_json::from_slice(&fs::read(path)?).map_err(std::io::Error::other)?;
        if !cp.verify() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "ImportCheckpoint integrity check failed",
            ));
        }
        Ok(cp)
    }
}

fn normalize_safe_relative_path(raw: &str) -> Option<String> {
    let norm = raw.trim().replace('\\', "/");
    if norm.is_empty() || norm.starts_with('/') {
        return None;
    }
    if norm.as_bytes().get(1) == Some(&b':') {
        return None;
    }
    let has_unsafe_component = Path::new(&norm).components().any(|comp| {
        matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    });
    (!has_unsafe_component).then_some(norm)
}

/// Exact-match Git commit & tree path index (never links by time proximity).
#[derive(Debug, Clone, Default)]
pub struct GitExactIndex {
    pub commits: BTreeMap<String, BTreeSet<String>>,
}

impl GitExactIndex {
    pub fn resolve_commit(&self, prefix: &str) -> Result<Option<String>, &'static str> {
        let p = prefix.trim().to_ascii_lowercase();
        if p.len() < 7 || p.len() > 40 || !p.chars().all(|c| c.is_ascii_hexdigit()) {
            return Ok(None);
        }
        let mut matches = self
            .commits
            .range(p.clone()..)
            .take_while(|(sha, _)| sha.starts_with(&p))
            .map(|(sha, _)| sha);
        let Some(first) = matches.next() else {
            return Ok(None);
        };
        if matches.next().is_some() {
            return Err("AmbiguousRef");
        }
        Ok(Some(first.clone()))
    }

    pub fn verify_file_at_commit(&self, sha: &str, rel_path: &str) -> bool {
        let Some(norm) = normalize_safe_relative_path(rel_path) else {
            return false;
        };
        self.commits
            .get(sha)
            .is_some_and(|tree| tree.contains(&norm))
    }
}

const MAX_TEXT_BYTES: usize = 2 * 1024 * 1024;
const MIN_SECRET_ENTROPY_BITS: f64 = 3.8;
const MIN_VECTOR_VALUES_LEN: usize = 8;

const fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

const fn is_sk_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn shannon_entropy_bits(bytes: &[u8]) -> f64 {
    let Ok(len_u32) = u32::try_from(bytes.len()) else {
        return 0.0;
    };
    if len_u32 == 0 {
        return 0.0;
    }
    let mut counts = [0_u32; 256];
    for &b in bytes {
        if let Some(slot) = counts.get_mut(usize::from(b)) {
            *slot = slot.saturating_add(1);
        }
    }
    let total = f64::from(len_u32);
    let mut entropy = 0.0_f64;
    for &count in &counts {
        if count > 0 {
            let p = f64::from(count) / total;
            entropy -= p * p.log2();
        }
    }
    entropy
}

fn scan_text_secrets(source_id: &str, text: &str) -> Vec<SecretFinding> {
    let mut patterns = BTreeSet::new();
    let bytes = text.as_bytes();

    if text.contains("-----BEGIN PRIVATE KEY-----") {
        patterns.insert("private_key_pem");
    }
    if text.contains("-----BEGIN RSA PRIVATE KEY-----") {
        patterns.insert("rsa_private_key_pem");
    }

    let mut idx = 0_usize;
    while idx < bytes.len() {
        let prev_is_ident = idx > 0 && bytes.get(idx - 1).is_some_and(|&b| is_ident_byte(b));
        if !prev_is_ident && let Some(tail) = bytes.get(idx..) {
            if tail.starts_with(b"sk-") {
                let is_proj = tail.starts_with(b"sk-proj-");
                let token_body = tail.get(3..).unwrap_or(&[]);
                let token_len = token_body
                    .iter()
                    .take_while(|&&b| is_sk_token_byte(b))
                    .count();
                if let Some(secret_tail) = token_body.get(..token_len)
                    && secret_tail.len() >= 24
                    && shannon_entropy_bits(secret_tail) >= MIN_SECRET_ENTROPY_BITS
                {
                    patterns.insert(if is_proj {
                        "openai_api_key"
                    } else {
                        "openai_legacy_key"
                    });
                }
                idx = idx.saturating_add(3 + token_len);
                continue;
            }
            if tail.starts_with(b"AKIA") || tail.starts_with(b"ASIA") {
                let token_len = tail.iter().take_while(|&&b| is_ident_byte(b)).count();
                if let Some(aws_tok) = tail.get(..token_len)
                    && aws_tok.len() == 20
                    && aws_tok
                        .iter()
                        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
                    && !aws_tok.ends_with(b"EXAMPLE")
                {
                    patterns.insert("aws_access_key");
                }
                idx = idx.saturating_add(token_len.max(4));
                continue;
            }
            if tail.starts_with(b"ghp_") {
                let body = tail.get(4..).unwrap_or(&[]);
                let token_len = body.iter().take_while(|&&b| is_ident_byte(b)).count();
                if let Some(pat_tail) = body.get(..token_len)
                    && pat_tail.len() >= 24
                    && shannon_entropy_bits(pat_tail) >= MIN_SECRET_ENTROPY_BITS
                {
                    patterns.insert("github_pat");
                }
                idx = idx.saturating_add(4 + token_len);
                continue;
            }
        }
        idx += 1;
    }

    patterns
        .into_iter()
        .map(|pattern| SecretFinding {
            source_id: source_id.to_string(),
            pattern: pattern.to_string(),
        })
        .collect()
}

fn hash_f32_iter(dims: usize, iter: impl Iterator<Item = f32>) -> VectorAuditStub {
    let mut h = blake3::Hasher::new();
    for f in iter {
        h.update(&f.to_le_bytes());
    }
    VectorAuditStub {
        dims,
        blake3_hex: h.finalize().to_hex().to_string(),
    }
}

fn strip_vectors_from_metadata(meta: &Value) -> (Value, Option<VectorAuditStub>) {
    let mut cleaned = meta.clone();
    let mut stub = None;
    if let Some(obj) = cleaned.as_object_mut() {
        for (key, min_len) in [
            ("embedding", 1_usize),
            ("vector", 1_usize),
            ("values", MIN_VECTOR_VALUES_LEN),
            ("embeddings", 1_usize),
        ] {
            let should_strip = obj
                .get(key)
                .and_then(Value::as_array)
                .is_some_and(|arr| arr.len() >= min_len && arr.iter().all(Value::is_number));
            if should_strip
                && let Some(val) = obj.remove(key)
                && let Some(arr) = val.as_array()
            {
                stub = Some(hash_f32_iter(
                    arr.len(),
                    arr.iter().map(|v| {
                        #[allow(
                            clippy::cast_possible_truncation,
                            reason = "vector audit stub intentionally normalizes JSON f64 weights to IEEE-754 f32"
                        )]
                        let f = v.as_f64().unwrap_or(0.0) as f32;
                        f
                    }),
                ));
            }
        }
    }
    (cleaned, stub)
}

fn compute_vector_stub(vec: &[f32]) -> VectorAuditStub {
    hash_f32_iter(vec.len(), vec.iter().copied())
}

fn deterministic_mem_id(slug: &str, collection: &str, source_id: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [
        b"strata-import-v1:".as_slice(),
        slug.as_bytes(),
        b":",
        collection.as_bytes(),
        b":",
        source_id.as_bytes(),
    ] {
        h.update(part);
    }
    let hex = h.finalize().to_hex();
    format!("mem-{}", hex.as_str().get(..16).unwrap_or(""))
}

fn split_oversized_text(text: &str) -> Vec<String> {
    if text.len() <= MAX_TEXT_BYTES {
        return vec![text.to_string()];
    }
    let mut chunks = Vec::new();
    let mut start = 0_usize;
    while start < text.len() {
        let remaining = text.len() - start;
        if remaining <= MAX_TEXT_BYTES {
            if let Some(tail) = text.get(start..) {
                chunks.push(tail.to_string());
            }
            break;
        }
        let mut end = start + MAX_TEXT_BYTES;
        while end > start && !text.is_char_boundary(end) {
            end -= 1;
        }
        if let Some(window) = text.get(start..end)
            && let Some(nl_pos) = window.rfind('\n')
            && nl_pos > 0
        {
            end = start + nl_pos + 1;
        }
        if end == start {
            break;
        }
        if let Some(piece) = text.get(start..end) {
            chunks.push(piece.to_string());
        }
        start = end;
    }
    chunks
}

/// Options controlling a single import execution.
#[derive(Debug, Clone, Default)]
pub struct ImportOptions {
    pub git_index: Option<GitExactIndex>,
    pub resume_checkpoint: Option<ImportCheckpoint>,
    pub stop_after_pages: Option<usize>,
}

/// Output of running the universal import pipeline.
#[derive(Debug, Clone)]
pub struct ImportRunOutput {
    pub frames: Vec<ImportedFrame>,
    pub receipt: ImportReceipt,
    pub pending_checkpoint: Option<ImportCheckpoint>,
}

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
                                    || git
                                        .commits
                                        .get(&full_sha)
                                        .is_some_and(BTreeSet::is_empty))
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

        let metadata_json = serde_json::to_string(&clean_meta).unwrap_or_else(|_| "{}".to_string());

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

#[allow(
    clippy::needless_pass_by_value,
    reason = "accepts both &str/String and error values directly"
)]
fn read_err(code: &str, detail: impl ToString) -> ConnectorReadError {
    ConnectorReadError {
        code: code.to_string(),
        detail: detail.to_string(),
    }
}

/// Family H / Universal JSONL & NDJSON Snapshot Connector.
pub struct JsonlSnapshotConnector {
    pub store_slug: String,
    pub store_family: ConnectorFamily,
    pub path: std::path::PathBuf,
    pub page_size: usize,
    pub reported_total_override: Option<u64>,
}

impl JsonlSnapshotConnector {
    pub fn new(
        store_slug: impl Into<String>,
        store_family: ConnectorFamily,
        path: impl Into<std::path::PathBuf>,
    ) -> Self {
        Self {
            store_slug: store_slug.into(),
            store_family,
            path: path.into(),
            page_size: 250,
            reported_total_override: None,
        }
    }

    fn read_lines(&self) -> Result<Vec<String>, ConnectorReadError> {
        let bytes = fs::read(&self.path).map_err(|e| read_err("SourceReadIoError", e))?;
        let text = String::from_utf8(bytes).map_err(|e| read_err("InvalidUtf8Payload", e))?;
        Ok(text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect())
    }
}

impl SourceConnector for JsonlSnapshotConnector {
    fn slug(&self) -> &str {
        &self.store_slug
    }

    fn family(&self) -> ConnectorFamily {
        self.store_family
    }

    fn list_collections(&self) -> Result<Vec<String>, ConnectorReadError> {
        Ok(vec!["default".to_string()])
    }

    fn count(&self, _collection: &str) -> Result<Option<u64>, ConnectorReadError> {
        if let Some(ov) = self.reported_total_override {
            return Ok(Some(ov));
        }
        Ok(Some(self.read_lines()?.len() as u64))
    }

    fn pull_page(
        &self,
        _collection: &str,
        cursor: Option<&str>,
    ) -> Result<PullPage, ConnectorReadError> {
        let lines = self.read_lines()?;
        let start = cursor
            .map(|c| c.parse::<usize>().map_err(|e| read_err("InvalidCursor", e)))
            .transpose()?
            .unwrap_or(0);

        if self.page_size == 0 {
            return Err(read_err("InvalidPageSize", "page_size must be at least 1"));
        }
        let end = start.saturating_add(self.page_size).min(lines.len());
        let records = lines
            .get(start..end)
            .unwrap_or(&[])
            .iter()
            .map(|line| {
                serde_json::from_str::<RawSourceRecord>(line)
                    .map_err(|e| read_err("MalformedRecordJson", e))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let next_cursor = (end < lines.len()).then(|| end.to_string());
        Ok(PullPage {
            records,
            next_cursor,
        })
    }

    fn snapshot_digest(&self, _collection: &str) -> Result<String, ConnectorReadError> {
        let bytes = fs::read(&self.path).map_err(|e| read_err("SourceReadIoError", e))?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }
}
