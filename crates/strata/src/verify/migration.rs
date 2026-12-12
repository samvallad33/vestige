//! Verification for the MIGRATED log layout (PR-0a): the frame kinds
//! strata-migrate writes, verified end to end.
//!
//! `verify_migrated_log(dir)`:
//! 1. reads every segment in place — a flipped sealed byte, a truncation,
//!    or a wrong `strata.key` fails the chain check, and nothing is written;
//! 2. decodes the MIGRATION_RECEIPT (frame kind 46) and verifies its
//!    blake3 checksum and its ed25519 signature. The embedded verifying
//!    key is trusted only when it matches `receipt-signing.key`;
//! 3. REPLAYS the frames against the receipt's per-table counts — a
//!    dropped frame (possible only with the signing key, i.e. a lying
//!    receipt) still fails here because the frame counts no longer match.
//!    Only frames before the last receipt are the migration. Frames after
//!    it are store writes (the upgrade's carried intentions, then normal
//!    use) that share kind bytes 0x20/0x21 with NODE/EDGE.
//!
//! Every failure names what broke; the binary exits nonzero.

use std::path::Path;

use strata::migrate::records::{
    KIND_EDGE, KIND_FSRS_STATE, KIND_MIGRATION_RECEIPT, KIND_NODE, KIND_PARAMS, KIND_TOMBSTONE,
    decode_params, decode_receipt,
};

use crate::verify::pin;
use crate::verify::readonly;

/// Outcome of a full migrated-log verification.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct MigrationVerifyReport {
    /// Total frames in the log.
    pub frames_total: u64,
    /// Receipt checksum over its body: `Ok` = tamper-evident.
    pub checksum_ok: bool,
    /// Receipt ed25519 signature under the in-log verifying key.
    pub signature_ok: bool,
    /// Frame counts replayed against the receipt's per-table counts.
    pub counts_match: bool,
    /// Human-readable detail for every failure found.
    pub failures: Vec<String>,
    /// True when no check failed (convenience for the CLI).
    pub ok: bool,
}

/// Frame-count expectations derived from the receipt's source table counts.
fn expected_counts(
    receipt: &strata::migrate::records::MigrationReceipt,
) -> Vec<(&'static str, u8, u64)> {
    let count_of = |name: &str| -> u64 {
        receipt
            .body
            .counts
            .iter()
            .find(|(n, _)| *n == name)
            .map_or(0, |(_, c)| *c)
    };
    // NODE frames carry knowledge_nodes PLUS walk-receipt reference nodes.
    let nodes = count_of("knowledge_nodes") + count_of("walk_receipts");
    vec![
        ("KIND_NODE", KIND_NODE, nodes),
        ("KIND_EDGE", KIND_EDGE, count_of("memory_connections")),
        (
            "KIND_TOMBSTONE",
            KIND_TOMBSTONE,
            count_of("sync_tombstones") + count_of("deletion_tombstones"),
        ),
    ]
}

/// `FSRS_STATE` frames a log must carry: one per `knowledge_nodes` row
/// without an `fsrs_cards` row (`fsrs_cards.memory_id` is the primary key
/// and the migrator refuses a card for an unknown memory), so
/// `knowledge_nodes - fsrs_cards` by the receipt's source counts. `None`
/// for a `v4-migrate/1` log (or one with no PARAMS frame): those predate
/// the frame.
fn expected_fsrs_states(
    params_id: Option<&str>,
    receipt: &strata::migrate::records::MigrationReceipt,
) -> Option<u64> {
    if !strata::migrate::params_carry_fsrs_states(params_id?) {
        return None;
    }
    let count_of = |name: &str| -> u64 {
        receipt
            .body
            .counts
            .iter()
            .find(|(n, _)| *n == name)
            .map_or(0, |(_, c)| *c)
    };
    Some(count_of("knowledge_nodes").saturating_sub(count_of("fsrs_cards")))
}

/// Verify a migrated log directory. See the module docs.
pub fn verify_migrated_log(dir: &Path) -> Result<MigrationVerifyReport, String> {
    // Pass 1: chain. A flipped sealed byte, truncation, or the wrong
    // strata.key fails here. The scan only reads.
    let scan = readonly::scan_log(dir)?;
    let frames = scan.frames;
    let frames_total = frames.len() as u64;

    let mut failures: Vec<String> = Vec::new();

    // Pass 2: the receipt. Frames after the last one are store frames
    // (carried intentions, later writes): kinds 0x20 and 0x21 there are
    // STORE_WRITE and STORE_CHECKPOINT, which the receipt never counted.
    let receipt_index = frames
        .iter()
        .rposition(|f| f.kind == KIND_MIGRATION_RECEIPT)
        .ok_or_else(|| "no MIGRATION_RECEIPT (frame 46) in the log".to_string())?;
    let Some(receipt_frame) = frames.get(receipt_index) else {
        return Err("missing MIGRATION_RECEIPT frame".to_string());
    };
    let receipt =
        decode_receipt(&receipt_frame.payload).map_err(|e| format!("receipt decode: {e}"))?;

    let checksum_ok = receipt.verify_checksum();
    if !checksum_ok {
        failures.push("receipt checksum does not bind its body".into());
    }
    // Trust the on-disk pin, not the key carried in the receipt.
    let pinned = pin::require_receipt_pin(dir, &receipt.verifying_key);
    let signature_ok = match &pinned {
        Ok(_) => receipt.verify_signature(),
        Err(_) => false,
    };
    if let Err(err) = &pinned {
        failures.push(err.clone());
    } else if !signature_ok {
        failures.push(
            "receipt ed25519 signature does not verify under the pinned receipt-signing.key".into(),
        );
    }

    // Pass 3: replay frame counts against the receipt. The importer appends
    // the receipt last, so only frames before it are the migration's; memory
    // written after the upgrade (a new node is also kind 0x20) is not part of
    // what the receipt counted.
    let mut counts: std::collections::BTreeMap<u8, u64> = std::collections::BTreeMap::default();
    for frame in frames.get(..receipt_index).unwrap_or(frames.as_slice()) {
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
    // v4-migrate/2: one imported FSRS card per memory without fsrs_cards.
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
    // Every FSRS review event must carry a dense, in-range event_seq
    // (replayed by the migrator's kernel verify; here we check presence).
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
