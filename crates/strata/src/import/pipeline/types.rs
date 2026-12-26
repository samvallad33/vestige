//! Shared data types, checkpoint serialization, and exact-match Git index for imports.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};

use crate::import::connector::{ConnectorReadError, RawSourceRecord};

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

pub(super) fn normalize_safe_relative_path(raw: &str) -> Option<String> {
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
