//! End-to-end verification for migrated Strata log directories.

use std::collections::BTreeMap;
use std::path::Path;

use strata::migrate::records::{
    KIND_EDGE, KIND_FSRS_STATE, KIND_MIGRATION_RECEIPT, KIND_NODE, KIND_PARAMS, KIND_TOMBSTONE,
    MigrationReceipt, decode_params, decode_receipt,
};

use crate::verify::{pin, readonly};

/// Outcome of a full migrated-log verification.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct MigrationVerifyReport {
    /// Total frames in the log.
    pub frames_total: u64,
    /// Receipt checksum over its body.
    pub checksum_ok: bool,
    /// Receipt ed25519 signature under the pinned verifying key.
    pub signature_ok: bool,
    /// Frame counts replayed against the receipt's per-table counts.
    pub counts_match: bool,
    /// Human-readable detail for every failure found.
    pub failures: Vec<String>,
    /// True when no check failed.
    pub ok: bool,
}

fn receipt_count(receipt: &MigrationReceipt, name: &str) -> u64 {
    receipt
        .body
        .counts
        .iter()
        .find(|(n, _)| *n == name)
        .map_or(0, |(_, c)| *c)
}

fn expected_counts(receipt: &MigrationReceipt) -> [(&'static str, u8, u64); 3] {
    [
        (
            "KIND_NODE",
            KIND_NODE,
            receipt_count(receipt, "knowledge_nodes") + receipt_count(receipt, "walk_receipts"),
        ),
        (
            "KIND_EDGE",
            KIND_EDGE,
            receipt_count(receipt, "memory_connections"),
        ),
        (
            "KIND_TOMBSTONE",
            KIND_TOMBSTONE,
            receipt_count(receipt, "sync_tombstones")
                + receipt_count(receipt, "deletion_tombstones"),
        ),
    ]
}

fn expected_fsrs_states(params_id: Option<&str>, receipt: &MigrationReceipt) -> Option<u64> {
    strata::migrate::params_carry_fsrs_states(params_id?).then(|| {
        receipt_count(receipt, "knowledge_nodes")
            .saturating_sub(receipt_count(receipt, "fsrs_cards"))
    })
}

/// Verify a migrated log directory without writing.
pub fn verify_migrated_log(dir: &Path) -> Result<MigrationVerifyReport, String> {
    let frames = readonly::scan_log(dir)?.frames;
    let frames_total = frames.len() as u64;
    let mut failures: Vec<String> = Vec::new();

    let receipt_index = frames
        .iter()
        .rposition(|f| f.kind == KIND_MIGRATION_RECEIPT)
        .ok_or_else(|| "no MIGRATION_RECEIPT (frame 46) in the log".to_string())?;
    let receipt_frame = frames
        .get(receipt_index)
        .ok_or_else(|| "missing MIGRATION_RECEIPT frame".to_string())?;
    let receipt =
        decode_receipt(&receipt_frame.payload).map_err(|e| format!("receipt decode: {e}"))?;

    let checksum_ok = receipt.verify_checksum();
    if !checksum_ok {
        failures.push("receipt checksum does not bind its body".into());
    }
    let pinned = pin::require_receipt_pin(dir, &receipt.verifying_key);
    let signature_ok = pinned.is_ok() && receipt.verify_signature();
    if let Err(err) = &pinned {
        failures.push(err.clone());
    } else if !signature_ok {
        failures.push(
            "receipt ed25519 signature does not verify under the pinned receipt-signing.key".into(),
        );
    }

    let mut counts: BTreeMap<u8, u64> = BTreeMap::new();
    for frame in frames.iter().take(receipt_index) {
        *counts.entry(frame.kind).or_default() += 1;
    }
    let mut counts_match = true;
    for (name, kind, expected) in expected_counts(&receipt) {
        let actual = counts.get(&kind).copied().unwrap_or(0);
        if actual != expected {
            counts_match = false;
            failures.push(format!(
                "{name}: log has {actual} frame(s), receipt says {expected}"
            ));
        }
    }
    let params_id = frames
        .iter()
        .find(|f| f.kind == KIND_PARAMS)
        .and_then(|f| decode_params(&f.payload).ok())
        .map(|params| params.params_id);
    if let Some(expected) = expected_fsrs_states(params_id.as_deref(), &receipt) {
        let actual = counts.get(&KIND_FSRS_STATE).copied().unwrap_or(0);
        if actual != expected {
            counts_match = false;
            failures.push(format!(
                "KIND_FSRS_STATE: log has {actual} frame(s), receipt implies {expected}"
            ));
        }
    }
    if receipt.body.schema_version == 0 {
        failures.push("receipt claims schema_version 0".into());
    }

    let ok = failures.is_empty();
    Ok(MigrationVerifyReport {
        frames_total,
        checksum_ok,
        signature_ok,
        counts_match,
        failures,
        ok,
    })
}
