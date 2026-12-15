//! Wire records written into the STRATA log by migration (`0x1F..=0x27` and kind `46`).

use borsh::{BorshDeserialize, BorshSerialize};
use ed25519_dalek::Signer;
use strata::kernel::checkpoint::Checkpoint;
use strata::kernel::event::ReviewEvent;
use strata::kernel::fsrs::CardPhase;

/// First frame of a fresh migration log: provenance for everything after it.
pub const KIND_GENESIS: u8 = 0x1F;
/// Migration parameter set (`v4-migrate/1` or `v4-migrate/2`), written after `GENESIS`.
pub const KIND_PARAMS: u8 = 0x26;
/// One `knowledge_nodes` row (or a V40 `walk_receipts` reference node).
pub const KIND_NODE: u8 = 0x20;
/// One `memory_connections` row.
pub const KIND_EDGE: u8 = 0x21;
/// One synthesized review event (`ReviewEvent` + `borsh(Option<i64>)` `reviewed_at_ms`).
pub const KIND_FSRS_REVIEW: u8 = 0x22;
/// One `sync_tombstones` or `deletion_tombstones` row.
pub const KIND_TOMBSTONE: u8 = 0x23;
/// One supersession lineage pointer (`knowledge_nodes.superseded_by`).
pub const KIND_SUPERSESSION: u8 = 0x24;
/// Sealed fold checkpoint (payload = kernel `Checkpoint`).
pub const KIND_CHECKPOINT: u8 = 0x25;
/// Imported FSRS card state for a `knowledge_nodes` row without an `fsrs_cards` row.
pub const KIND_FSRS_STATE: u8 = 0x27;
/// Final frame of a migration: signed `MIGRATION_RECEIPT`.
pub const KIND_MIGRATION_RECEIPT: u8 = 46;

/// Current wire version of every migration record.
pub const RECORD_VERSION: u16 = 1;

/// Scheme identifier recorded in every receipt body.
pub const RECEIPT_SIGNING_KEY_ID: &str = "vestige-migrate-receipt-v1";

/// Receipt-signing key filename stored next to (never inside) the destination log (`0600`).
pub const RECEIPT_KEY_FILE: &str = "receipt-signing.key";

const RECEIPT_SIGNATURE_CONTEXT: &[u8] = b"vestige strata migration receipt v1";

/// First frame of a fresh migration log.
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct GenesisRecord {
    pub record_version: u16,
    pub archive_format: String,
    pub vestige_version: String,
    pub schema_version: u32,
}

/// Second frame of a fresh migration log: active parameter set and source anchor.
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct ParamsRecord {
    pub record_version: u16,
    pub params_id: String,
    pub schema_version: u32,
    pub source_blake3: String,
    pub envelope_head: String,
}

/// Migrated knowledge node (`kernel_id` is dense 1-based; `legacy_id` preserves UUID).
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct NodeRecord {
    pub record_version: u16,
    pub legacy_id: String,
    pub kernel_id: u64,
    pub content: String,
    pub node_type: String,
    pub tags: Vec<String>,
    pub created_ms: i64,
    pub updated_ms: i64,
    pub last_accessed_ms: i64,
    pub legacy: Vec<(String, String)>,
    pub source: Option<SourceKey>,
    pub source_updated_at_ms: Option<i64>,
}

/// Provenance key `(source_system, source_project, source_id)`.
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct SourceKey {
    pub system: String,
    pub project: String,
    pub id: String,
}

/// Migrated typed edge (declared 8-type vocabulary or `legacy_inferred`).
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct EdgeRecord {
    pub record_version: u16,
    pub source_kernel_id: u64,
    pub target_kernel_id: u64,
    pub source_legacy_id: String,
    pub target_legacy_id: String,
    pub link_type: String,
    pub legacy_inferred: bool,
    pub legacy_link_type: String,
    pub strength_q32: i64,
    pub created_ms: i64,
    pub last_activated_ms: i64,
    pub activation_count: i32,
    pub legacy: Vec<(String, String)>,
}

/// Migrated tombstone row (`sync_tombstones` or `deletion_tombstones`).
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct TombstoneRecord {
    pub record_version: u16,
    pub origin_table: String,
    pub source_table: Option<String>,
    pub row_id: String,
    pub deleted_ms: i64,
    pub reason: Option<String>,
    pub node_type: Option<String>,
    pub tags: Vec<String>,
}

/// Supersession lineage pointer (`knowledge_nodes.superseded_by`).
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct SupersessionRecord {
    pub record_version: u16,
    pub superseded_legacy_id: String,
    pub superseded_by_legacy_id: String,
    pub superseded_kernel_id: u64,
    pub superseded_by_kernel_id: u64,
}

/// Refit FSRS card state imported from `knowledge_nodes` scheduling columns (kind `0x27`).
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct FsrsStateRecord {
    pub record_version: u16,
    pub kernel_id: u64,
    pub legacy_id: String,
    pub algo_version: u32,
    pub stability_q: i64,
    pub difficulty_q: i64,
    pub review_count: u32,
    pub lapse_count: u32,
    pub phase: CardPhase,
    pub reviewed_at_ms: i64,
    pub v3_retrievability_q: i64,
    pub v3_decay_q: i64,
    pub fitted_at_ms: i64,
}

/// Body of the signed `MIGRATION_RECEIPT` (all collections ordered deterministically).
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct ReceiptBody {
    pub record_version: u16,
    pub source_blake3_before: String,
    pub source_blake3_after: String,
    pub schema_version: u32,
    pub envelope_head: String,
    pub counts: Vec<(String, u64)>,
    pub dropped_vectors: u64,
    pub dropped_columns: Vec<String>,
    pub signing_key_id: String,
}

/// Wire form of frame kind 46: body, BLAKE3 checksum, and Ed25519 signature.
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct MigrationReceipt {
    pub record_version: u16,
    pub body: ReceiptBody,
    pub verifying_key: [u8; 32],
    pub signature: [u8; 64],
    pub checksum: [u8; 32],
}

fn receipt_signing_message(body_bytes: &[u8]) -> Vec<u8> {
    let mut msg = Vec::with_capacity(RECEIPT_SIGNATURE_CONTEXT.len() + body_bytes.len());
    msg.extend_from_slice(RECEIPT_SIGNATURE_CONTEXT);
    msg.extend_from_slice(body_bytes);
    msg
}

impl MigrationReceipt {
    /// Seal a body with a caller-managed Ed25519 signing key.
    pub fn seal(body: ReceiptBody, signing: &ed25519_dalek::SigningKey) -> Self {
        #[expect(
            clippy::expect_used,
            reason = "in-memory Vec serialization of fixed-field ReceiptBody cannot fail"
        )]
        let bytes = borsh::to_vec(&body).expect("borsh encode receipt body");
        let checksum = *blake3::hash(&bytes).as_bytes();
        let signature = signing.sign(&receipt_signing_message(&bytes)).to_bytes();
        Self {
            record_version: RECORD_VERSION,
            body,
            verifying_key: signing.verifying_key().to_bytes(),
            signature,
            checksum,
        }
    }

    /// Verify the BLAKE3 tamper-evidence checksum over `body`.
    pub fn verify_checksum(&self) -> bool {
        borsh::to_vec(&self.body)
            .is_ok_and(|bytes| *blake3::hash(&bytes).as_bytes() == self.checksum)
    }

    /// Verify Ed25519 authorship under the embedded verifying key.
    pub fn verify_signature(&self) -> bool {
        use ed25519_dalek::{Signature, VerifyingKey};
        let Ok(vk) = VerifyingKey::from_bytes(&self.verifying_key) else {
            return false;
        };
        borsh::to_vec(&self.body).is_ok_and(|bytes| {
            vk.verify_strict(
                &receipt_signing_message(&bytes),
                &Signature::from_bytes(&self.signature),
            )
            .is_ok()
        })
    }
}

/// Load the destination's `0600` receipt-signing key or create one from OS CSPRNG entropy.
pub fn load_or_create_receipt_key(
    dir: &std::path::Path,
) -> Result<ed25519_dalek::SigningKey, std::io::Error> {
    let path = dir.join(RECEIPT_KEY_FILE);
    if path.exists() {
        let seed: [u8; 32] = std::fs::read(&path)?.try_into().map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{RECEIPT_KEY_FILE} is not 32 bytes"),
            )
        })?;
        return Ok(ed25519_dalek::SigningKey::from_bytes(&seed));
    }
    let mut seed = [0u8; 32];
    getrandom::fill(&mut seed).map_err(|e| std::io::Error::other(e.to_string()))?;
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)?
            .write_all(&seed)?;
    }
    #[cfg(not(unix))]
    std::fs::write(&path, seed)?;
    Ok(ed25519_dalek::SigningKey::from_bytes(&seed))
}

pub fn decode_genesis(payload: &[u8]) -> Result<GenesisRecord, borsh::io::Error> {
    GenesisRecord::try_from_slice(payload)
}

pub fn decode_params(payload: &[u8]) -> Result<ParamsRecord, borsh::io::Error> {
    ParamsRecord::try_from_slice(payload)
}

pub fn decode_node(payload: &[u8]) -> Result<NodeRecord, borsh::io::Error> {
    NodeRecord::try_from_slice(payload)
}

pub fn decode_edge(payload: &[u8]) -> Result<EdgeRecord, borsh::io::Error> {
    EdgeRecord::try_from_slice(payload)
}

const REVIEW_EVENT_WIRE_LEN: usize = 8 + 1 + 8;

pub fn decode_review(payload: &[u8]) -> Result<ReviewEvent, borsh::io::Error> {
    Ok(split_review(payload)?.0)
}

pub fn decode_reviewed_at_ms(payload: &[u8]) -> Result<Option<i64>, borsh::io::Error> {
    Ok(split_review(payload)?.1)
}

fn split_review(payload: &[u8]) -> Result<(ReviewEvent, Option<i64>), borsh::io::Error> {
    let (event_bytes, time_bytes) = payload
        .split_at_checked(REVIEW_EVENT_WIRE_LEN)
        .filter(|(_, t)| !t.is_empty())
        .ok_or_else(|| {
            borsh::io::Error::new(
                borsh::io::ErrorKind::InvalidData,
                "FSRS review is missing reviewed_at_ms",
            )
        })?;
    Ok((
        ReviewEvent::try_from_slice(event_bytes)?,
        Option::<i64>::try_from_slice(time_bytes)?,
    ))
}

pub fn decode_tombstone(payload: &[u8]) -> Result<TombstoneRecord, borsh::io::Error> {
    TombstoneRecord::try_from_slice(payload)
}

pub fn decode_supersession(payload: &[u8]) -> Result<SupersessionRecord, borsh::io::Error> {
    SupersessionRecord::try_from_slice(payload)
}

pub fn decode_fsrs_state(payload: &[u8]) -> Result<FsrsStateRecord, borsh::io::Error> {
    FsrsStateRecord::try_from_slice(payload)
}

pub fn decode_checkpoint(payload: &[u8]) -> Result<Checkpoint, borsh::io::Error> {
    Checkpoint::try_from_slice(payload)
}

pub fn decode_receipt(payload: &[u8]) -> Result<MigrationReceipt, borsh::io::Error> {
    MigrationReceipt::try_from_slice(payload)
}
