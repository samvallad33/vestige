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

fn receipt_count_opt(receipt: &MigrationReceipt, name: &str) -> Option<u64> {
    receipt
        .body
        .counts
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, c)| *c)
}

fn receipt_count(receipt: &MigrationReceipt, name: &str) -> u64 {
    receipt_count_opt(receipt, name).unwrap_or(0)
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

    let expected_nodes =
        receipt_count(&receipt, "knowledge_nodes") + receipt_count(&receipt, "walk_receipts");
    let actual_nodes = counts.get(&KIND_NODE).copied().unwrap_or(0);
    if actual_nodes != expected_nodes {
        counts_match = false;
        failures.push(format!(
            "KIND_NODE: log has {actual_nodes} frame(s), receipt says {expected_nodes}"
        ));
    }

    let source_edges = receipt_count(&receipt, "memory_connections");
    let actual_edges = counts.get(&KIND_EDGE).copied().unwrap_or(0);
    if let Some(skipped_edges) = receipt_count_opt(&receipt, "skipped_dangling_edges") {
        let expected_edges = source_edges.saturating_sub(skipped_edges);
        if actual_edges != expected_edges {
            counts_match = false;
            failures.push(format!(
                "KIND_EDGE: log has {actual_edges} frame(s), receipt says {expected_edges} ({source_edges} - {skipped_edges} dangling)"
            ));
        }
    } else if actual_edges > source_edges {
        counts_match = false;
        failures.push(format!(
            "KIND_EDGE: log has {actual_edges} frame(s), exceeding receipt memory_connections {source_edges}"
        ));
    }

    let expected_tombstones =
        receipt_count(&receipt, "sync_tombstones") + receipt_count(&receipt, "deletion_tombstones");
    let actual_tombstones = counts.get(&KIND_TOMBSTONE).copied().unwrap_or(0);
    if actual_tombstones != expected_tombstones {
        counts_match = false;
        failures.push(format!(
            "KIND_TOMBSTONE: log has {actual_tombstones} frame(s), receipt says {expected_tombstones}"
        ));
    }

    let params_id = match frames.iter().find(|f| f.kind == KIND_PARAMS) {
        Some(f) => match decode_params(&f.payload) {
            Ok(params) => Some(params.params_id),
            Err(err) => {
                counts_match = false;
                failures.push(format!("KIND_PARAMS frame corrupt: {err}"));
                None
            }
        },
        None => None,
    };
    if params_id
        .as_deref()
        .is_some_and(strata::migrate::params_carry_fsrs_states)
    {
        let kn = receipt_count(&receipt, "knowledge_nodes");
        let fc = receipt_count(&receipt, "fsrs_cards");
        let actual_fsrs = counts.get(&KIND_FSRS_STATE).copied().unwrap_or(0);
        if let Some(skipped_cards) = receipt_count_opt(&receipt, "skipped_dangling_cards") {
            let live_cards = fc.saturating_sub(skipped_cards);
            let expected_fsrs = kn.saturating_sub(live_cards);
            if actual_fsrs != expected_fsrs {
                counts_match = false;
                failures.push(format!(
                    "KIND_FSRS_STATE: log has {actual_fsrs} frame(s), receipt implies {expected_fsrs}"
                ));
            }
        } else {
            let min_fsrs = kn.saturating_sub(fc);
            if actual_fsrs < min_fsrs || actual_fsrs > kn {
                counts_match = false;
                failures.push(format!(
                    "KIND_FSRS_STATE: log has {actual_fsrs} frame(s), receipt implies {min_fsrs}..={kn}"
                ));
            }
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
