//! Pure storage contracts, constants, and domain-separated digests.

use super::{Result, StorageError};
use serde_json::Value;
use std::collections::BTreeSet;

pub const BLAST_LINK_TYPES: [&str; 3] = ["derived_from", "backfill_candidate", "evidence_of"];
pub const BLAST_MAX_DEPTH: u32 = 5;
pub const BLAST_SCAN_NODE_CAP: usize = 20_000;
pub const PORTABLE_ARCHIVE_FORMAT: &str = "vestige.portable.v1";

pub const REPLAY_SELECTION_BOUNDARY: &str = "post_retrieval_context_ablation";
pub const REPLAY_ALGORITHM_VERSION: &str = "vestige.post_retrieval_context_ablation.v1";
pub const REPLAY_SCHEMA_VERSION: u32 = 1;
pub const REPLAY_CLAIM_BOUNDARY: &str = "Controlled replay shows how the recorded memory context changes when specified evidence is withheld. It does not establish that a memory caused an agent answer or any real-world outcome.";

pub const SYNAPTIC_CAPTURE_ALGORITHM_V1: &str = "vestige.synaptic_capture.v1";
pub const SYNAPTIC_CAPTURE_SCHEMA_V1: &str =
    "https://vestige.dev/schemas/receipt/synaptic-capture/v1";
pub const SYNAPTIC_CAPTURE_ALGORITHM_V2: &str = "vestige.synaptic_capture.v2";
pub const SYNAPTIC_CAPTURE_SCHEMA_V2: &str =
    "https://vestige.dev/schemas/receipt/synaptic-capture/v2";
pub const SYNAPTIC_CONTEXT_ALGORITHM_V1: &str = "vestige.synaptic_context.v1";
pub const SYNAPTIC_CONTEXT_THRESHOLD_V1: f64 = 0.25;
pub const SYNAPTIC_CAPTURE_CLAIM_BOUNDARY: &str = "Evidence-backed temporal association with a measured memory-state change; not proof that the trigger caused the earlier memory or a downstream outcome.";

const PRIVATE_DIGEST_DOMAIN: &[u8] = b"vestige.replay.private-item.v1";
const POLICY_DIGEST_DOMAIN: &[u8] = b"vestige.replay.policy.v1";
const IDEMPOTENCY_DOMAIN: &[u8] = b"vestige.replay.idempotency.v1";

pub fn commit_sha_of(content: &str) -> Option<String> {
    content.lines().find_map(|line| {
        let token = line
            .trim_start()
            .strip_prefix("commit ")?
            .split_whitespace()
            .next()?;
        (token.len() >= 6 && token.chars().all(|c| c.is_ascii_hexdigit()))
            .then(|| token.to_ascii_lowercase())
    })
}

fn put_fields(mut hasher: blake3::Hasher, fields: &[&[u8]]) -> blake3::Hash {
    for value in fields {
        hasher.update(&u64::try_from(value.len()).unwrap_or(u64::MAX).to_be_bytes());
        hasher.update(value);
    }
    hasher.finalize()
}

pub fn private_evidence_digest(
    private_key: &[u8; 32],
    evidence_slot: &str,
    evidence_bytes: &[u8],
) -> String {
    let h = put_fields(
        blake3::Hasher::new_keyed(private_key),
        &[
            PRIVATE_DIGEST_DOMAIN,
            evidence_slot.as_bytes(),
            evidence_bytes,
        ],
    );
    format!("b3k:{}", h.to_hex())
}

pub fn replay_policy_digest(canonical_policy: &[u8]) -> String {
    let h = put_fields(
        blake3::Hasher::new(),
        &[POLICY_DIGEST_DOMAIN, canonical_policy],
    );
    format!("b3:{}", h.to_hex())
}

pub fn replay_evidence_slot(rank: usize) -> String {
    format!("evidence_{rank}")
}

pub fn replay_idempotency_key(
    algorithm_version: &str,
    source_receipt_id: &str,
    redaction_generation: u64,
    withheld_slots: &[String],
) -> String {
    let normalized: BTreeSet<&str> = withheld_slots.iter().map(String::as_str).collect();
    let gen_bytes = redaction_generation.to_be_bytes();
    let mut fields: Vec<&[u8]> = vec![
        IDEMPOTENCY_DOMAIN,
        algorithm_version.as_bytes(),
        source_receipt_id.as_bytes(),
        &gen_bytes,
    ];
    fields.extend(normalized.into_iter().map(str::as_bytes));
    format!("b3:{}", put_fields(blake3::Hasher::new(), &fields).to_hex())
}

pub fn canonical_walk_json(params: &Value) -> Result<String> {
    if !params.is_object() {
        return Err(StorageError::Init(
            "walk receipt params must be a JSON object".into(),
        ));
    }
    let bytes = serde_json_canonicalizer::to_vec(params)
        .map_err(|error| StorageError::Init(format!("walk params canonicalization: {error}")))?;
    String::from_utf8(bytes)
        .map_err(|error| StorageError::Init(format!("canonical walk params not UTF-8: {error}")))
}
