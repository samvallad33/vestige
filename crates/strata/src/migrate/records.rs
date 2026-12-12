//! Wire records the migration writes into the STRATA log.
//!
//! Kind-byte allocation: `strata-gate` owns codes `1..=7` and `0` is reserved
//! ("unknown") by the log layer. The migration family starts at `0x1F`
//! (`GENESIS`) so it cannot collide with gate records in a shared log.
//! `MIGRATION_RECEIPT` is frame kind 46 (`0x2E`) per the PR-0a spec; the
//! `kinds.rs` registry adopts it in PR-0c.
//!
//! Every payload begins with a little-endian `u16` `record_version` so a
//! future migration format can evolve without kind renegotiation. Version 1
//! is the layout documented here.
//!
//! The `FSRS_REVIEW` payload is the kernel's `ReviewEvent` followed by
//! `borsh(Option<i64>)` `reviewed_at_ms`. The `CHECKPOINT` payload is
//! `strata::kernel::checkpoint::Checkpoint` verbatim. Migration records reuse
//! kernel wire types wherever one exists — one encoding per concept.

use borsh::{BorshDeserialize, BorshSerialize};
use ed25519_dalek::Signer;
use strata::kernel::checkpoint::Checkpoint;
use strata::kernel::event::ReviewEvent;
use strata::kernel::fsrs::CardPhase;

/// First frame of a fresh migration log: provenance for everything after it.
pub const KIND_GENESIS: u8 = 0x1F;
/// Migration parameter set `v4-migrate/1`: schema version, source BLAKE3,
/// envelope chain head. Written immediately after `GENESIS`.
pub const KIND_PARAMS: u8 = 0x26;
/// One `knowledge_nodes` row (or a V40 `walk_receipts` reference node).
pub const KIND_NODE: u8 = 0x20;
/// One `memory_connections` row. Declared rows keep an 8-type kind;
/// inferred rows store `legacy_inferred` in `link_type`.
pub const KIND_EDGE: u8 = 0x21;
/// One synthesized review event (payload = kernel `ReviewEvent`).
pub const KIND_FSRS_REVIEW: u8 = 0x22;
/// One `sync_tombstones` or `deletion_tombstones` row.
pub const KIND_TOMBSTONE: u8 = 0x23;
/// One supersession lineage pointer (`knowledge_nodes.superseded_by`).
pub const KIND_SUPERSESSION: u8 = 0x24;
/// Sealed fold checkpoint (payload = kernel `Checkpoint`).
pub const KIND_CHECKPOINT: u8 = 0x25;
/// One imported FSRS card: the `knowledge_nodes` scheduling columns of a
/// memory with no `fsrs_cards` row (payload = [`FsrsStateRecord`]).
/// Written from parameter set `v4-migrate/2` on.
pub const KIND_FSRS_STATE: u8 = 0x27;
/// Final frame of a migration: signed MIGRATION_RECEIPT (kind 46; PR-0c's
/// `kinds.rs` adopts this code).
pub const KIND_MIGRATION_RECEIPT: u8 = 46;

/// Current wire version of every migration record below.
pub const RECORD_VERSION: u16 = 1;

/// Identity string recorded in every receipt body (the authorship proof is
/// the ed25519 signature + in-log verifying key; this names the scheme).
pub const RECEIPT_SIGNING_KEY_ID: &str = "vestige-migrate-receipt-v1";

/// The receipt-signing key file, written next to the destination log with
/// 0600 permissions. It is NOT part of the log: the log itself carries only
/// the verifying key. Verification trusts a receipt only when this file's
/// public half matches that embedded key.
pub const RECEIPT_KEY_FILE: &str = "receipt-signing.key";

/// ed25519 signing domain for the MIGRATION_RECEIPT signature.
const RECEIPT_SIGNATURE_CONTEXT: &[u8] = b"vestige strata migration receipt v1";

// Not a doc comment: this note is about the receipt checksum, and a `///`
// block here would document `GenesisRecord`.
// The blake3 CHECKSUM over the receipt body: tamper-evidence only. It
// proves nothing about authorship (anyone can recompute it) — the ed25519
// signature is the authorship proof. (Audit finding: a keyed-BLAKE3
// "signature" was presented as verification while anyone could re-derive
// both the key and the digest.)

/// First frame of a fresh migration log: provenance for everything after it.
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct GenesisRecord {
    pub record_version: u16,
    /// Source archive format identifier (expected `vestige.portable.v1`).
    pub archive_format: String,
    /// Vestige version that produced the source archive.
    pub vestige_version: String,
    /// SQLite schema version of the source database.
    pub schema_version: u32,
}

/// Second frame of a fresh migration log: the parameter set actually used.
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct ParamsRecord {
    pub record_version: u16,
    /// Parameter set id (`v4-migrate/1`).
    pub params_id: String,
    /// Schema version of the migrated source.
    pub schema_version: u32,
    /// BLAKE3 hex of the source files (db, then `-wal`, then `-shm` in
    /// canonical order) taken before any byte was read through SQL.
    pub source_blake3: String,
    /// `entry_digest` of the last verified `receipt_envelopes` row
    /// (empty string when the source kept no envelopes).
    pub envelope_head: String,
}

/// A migrated knowledge node. `kernel_id` is the dense 1-based STRATA
/// identity assigned in source row order; `legacy_id` keeps the original
/// UUID so nothing is lost and back-references stay possible.
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct NodeRecord {
    pub record_version: u16,
    pub legacy_id: String,
    pub kernel_id: u64,
    pub content: String,
    pub node_type: String,
    pub tags: Vec<String>,
    /// Milliseconds since the Unix epoch.
    pub created_ms: i64,
    pub updated_ms: i64,
    pub last_accessed_ms: i64,
    /// EVERY other source column, verbatim (ints/floats/text as canonical
    /// strings, blobs hex). FSRS state, scope, source, suppression,
    /// sentiment, and the rest of the 52 columns ride here (blocker 4):
    /// nothing a v3 row carried is silently dropped. `source` is also lifted
    /// onto [`NodeRecord::source`] so the store provenance is not only a
    /// legacy pair.
    pub legacy: Vec<(String, String)>,
    /// v3 provenance. `None` when the row had no source. Mirrors
    /// `strata::store::SourceKey`: a connector key is
    /// `(source_system, source_project, source_id)`; a free-form `source`
    /// text with no key is `system = <text>` and empty project/id.
    pub source: Option<SourceKey>,
    /// `source_updated_at` when that column is set. When the column is
    /// absent and [`NodeRecord::source`] is set, this is the row's
    /// `updated_at`. `None` when there is no source timestamp.
    pub source_updated_at_ms: Option<i64>,
}

/// Provenance key `(source_system, source_project, source_id)`.
///
/// Field layout matches `strata::store::SourceKey` so an imported node can be
/// re-ingested without renaming. A v3 free-form `source` string (no
/// `source_system` / `source_id`) is stored in `system` with empty `project`
/// and `id`.
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct SourceKey {
    /// Connector/system name, or the free-form v3 `source` text.
    pub system: String,
    /// Project namespace within the system. Empty when the row had none.
    pub project: String,
    /// The source row id. Empty when the row only had free-form `source`.
    pub id: String,
}

/// A migrated typed edge. A declared v3 `link_type` (the 8-type vocabulary)
/// is stored as itself. Every inferred v3 link stores `legacy_inferred` in
/// the existing `link_type` field — never `derived_from` or another causal
/// kind — with `legacy_inferred = 1` and the original type kept aside.
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct EdgeRecord {
    pub record_version: u16,
    pub source_kernel_id: u64,
    pub target_kernel_id: u64,
    pub source_legacy_id: String,
    pub target_legacy_id: String,
    /// Declared vocabulary type, or `legacy_inferred` for an inferred v3 link.
    pub link_type: String,
    /// True when `link_type` was rewritten from an inferred v3 type.
    pub legacy_inferred: bool,
    /// Original legacy link type, kept for provenance only.
    pub legacy_link_type: String,
    /// Edge strength quantized to Q32.32 (`strata::kernel::canonical`).
    pub strength_q32: i64,
    pub created_ms: i64,
    pub last_activated_ms: i64,
    pub activation_count: i32,
    /// Every other source column, verbatim (e.g. v39 edge_meta).
    pub legacy: Vec<(String, String)>,
}

/// A migrated tombstone row (`sync_tombstones` or `deletion_tombstones`).
/// The two source tables have different column sets; fields only present in
/// `deletion_tombstones` are `None`/empty for sync tombstones.
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct TombstoneRecord {
    pub record_version: u16,
    /// Source table the tombstone came from.
    pub origin_table: String,
    /// The table the tombstone targets (sync_tombstones.table_name); None
    /// where the source has no such column.
    pub source_table: Option<String>,
    /// Tombstoned row id (memory id for deletion tombstones).
    pub row_id: String,
    pub deleted_ms: i64,
    pub reason: Option<String>,
    /// deletion_tombstones only.
    pub node_type: Option<String>,
    /// deletion_tombstones only.
    pub tags: Vec<String>,
}

/// A supersession lineage pointer from the bitemporal store
/// (`knowledge_nodes.superseded_by`): A was superseded by B, and both ids are
/// kept — legacy strings always, kernel ids when both endpoints were mapped
/// (0 otherwise).
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct SupersessionRecord {
    pub record_version: u16,
    pub superseded_legacy_id: String,
    pub superseded_by_legacy_id: String,
    pub superseded_kernel_id: u64,
    pub superseded_by_kernel_id: u64,
}

/// A v3 memory's spaced-repetition state, carried as a card (kind `0x27`).
///
/// Real v3 stores keep scheduling on `knowledge_nodes` (`stability`,
/// `difficulty`, `reps`, `lapses`, `learning_state`, `last_accessed`) and
/// leave `fsrs_cards` empty. Most rows have `reps = 0`, because v3 raised
/// stability on access without counting a review, so a rating series cannot
/// carry them. The importer carries the state itself.
///
/// v3 and Strata use different forgetting curves (v3's personalized `w20`
/// decay against Strata's pinned `algo_version` curve), so the v3 stability
/// is not copied. `stability_q` is refit so that Strata's retrievability at
/// `fitted_at_ms` equals v3's at that clock: `v3_retrievability_q`. The raw
/// v3 columns still ride verbatim on the node's `legacy` capture.
///
/// The store folds this into the card keyed by `handle_of(legacy_id)`, with
/// `last_seq` = this frame's seq and `reviewed_at_ms` as the review clock.
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct FsrsStateRecord {
    pub record_version: u16,
    /// Importer kernel id of the node (same as its `NODE` frame).
    pub kernel_id: u64,
    /// v3 memory id. The store's card handle derives from it.
    pub legacy_id: String,
    /// Algorithm version whose retrievability curve `stability_q` targets.
    pub algo_version: u32,
    /// Refit stability in days, Q32.32, inside the kernel's stability bounds.
    pub stability_q: i64,
    /// v3 `difficulty`, clamped to `[1, 10]`, Q32.32.
    pub difficulty_q: i64,
    /// v3 `reps`.
    pub review_count: u32,
    /// v3 `lapses`, at most `review_count`.
    pub lapse_count: u32,
    /// v3 `learning_state`: `review`, `relearning`, else `Learning`.
    pub phase: CardPhase,
    /// Last review wall clock: v3 `last_accessed`, the clock v3's decay
    /// measured elapsed time from. Unix ms.
    pub reviewed_at_ms: i64,
    /// v3 retrievability at `fitted_at_ms` (the fit target), Q32.32.
    pub v3_retrievability_q: i64,
    /// v3 forgetting-curve decay used for that target (`fsrs_config.w20`,
    /// or v3's default), Q32.32. The other fit inputs ride on the node's
    /// legacy columns.
    pub v3_decay_q: i64,
    /// Fit clock, unix ms: the source's latest node timestamp, or one day
    /// after `reviewed_at_ms` when that is later. Taken from the source, not
    /// the wall clock, so two runs write identical bytes.
    pub fitted_at_ms: i64,
}

/// Body of the signed MIGRATION_RECEIPT. All collections are ordered Vecs
/// (H6: no HashMap in hashed state); `counts` is sorted by table name.
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct ReceiptBody {
    pub record_version: u16,
    /// BLAKE3 hex of the source files before the migration read them.
    pub source_blake3_before: String,
    /// BLAKE3 hex of the same files re-hashed after the migration; the
    /// migrator refuses to seal a receipt whose before != after, so a
    /// sealed receipt always carries equal values.
    pub source_blake3_after: String,
    /// Schema version of the migrated source.
    pub schema_version: u32,
    /// Last verified `receipt_envelopes` entry digest (empty = none).
    pub envelope_head: String,
    /// Source row counts per table, sorted by table name.
    pub counts: Vec<(String, u64)>,
    /// `node_embeddings` rows whose vector values were never read (H1:
    /// vectors do not survive into STRATA; this counts what was dropped).
    pub dropped_vectors: u64,
    /// Source columns that did NOT ride into the log, named (blocker 4:
    /// the receipt must never present itself as a fuller copy than it is).
    pub dropped_columns: Vec<String>,
    /// [`RECEIPT_SIGNING_KEY_ID`].
    pub signing_key_id: String,
}

/// Wire form of frame kind 46: body, checksum, and an ed25519 signature
/// made by a non-derivable random key stored OUTSIDE the log (0600). The
/// log carries only the verifying key.
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct MigrationReceipt {
    pub record_version: u16,
    pub body: ReceiptBody,
    /// Ed25519 verifying key (the signing key never touches the log).
    pub verifying_key: [u8; 32],
    /// Ed25519 signature over borsh(body).
    pub signature: [u8; 64],
    /// Plain blake3 checksum of borsh(body): tamper-evidence, not authorship.
    pub checksum: [u8; 32],
}

impl MigrationReceipt {
    /// Seal a body with a caller-managed ed25519 signing key.
    pub fn seal(body: ReceiptBody, signing: &ed25519_dalek::SigningKey) -> Self {
        #[expect(
            clippy::expect_used,
            reason = "in-memory Vec serialization of fixed-field ReceiptBody cannot fail"
        )]
        let bytes = borsh::to_vec(&body).expect("borsh encode receipt body");
        let checksum = *blake3::hash(&bytes).as_bytes();
        let mut msg = Vec::with_capacity(bytes.len() + RECEIPT_SIGNATURE_CONTEXT.len());
        msg.extend_from_slice(RECEIPT_SIGNATURE_CONTEXT);
        msg.extend_from_slice(&bytes);
        let signature = signing.sign(&msg).to_bytes();
        Self {
            record_version: RECORD_VERSION,
            body,
            verifying_key: signing.verifying_key().to_bytes(),
            signature,
            checksum,
        }
    }

    /// The checksum binds the body (tamper-evidence).
    pub fn verify_checksum(&self) -> bool {
        match borsh::to_vec(&self.body) {
            Ok(bytes) => *blake3::hash(&bytes).as_bytes() == self.checksum,
            Err(_) => false,
        }
    }

    /// The signature proves authorship under the in-log verifying key.
    pub fn verify_signature(&self) -> bool {
        use ed25519_dalek::{Signature, VerifyingKey};
        let Ok(vk) = VerifyingKey::from_bytes(&self.verifying_key) else {
            return false;
        };
        match borsh::to_vec(&self.body) {
            Ok(bytes) => {
                let mut msg = Vec::with_capacity(bytes.len() + RECEIPT_SIGNATURE_CONTEXT.len());
                msg.extend_from_slice(RECEIPT_SIGNATURE_CONTEXT);
                msg.extend_from_slice(&bytes);
                vk.verify_strict(&msg, &Signature::from_bytes(&self.signature))
                    .is_ok()
            }
            Err(_) => false,
        }
    }
}

/// Load the destination's receipt-signing key (0600) or create one from the
/// OS entropy pool. The key is NEVER derived from public data (audit: the
/// old seed was blake3 over the source BLAKE3 written into the log, so any
/// reader could re-derive strata.key and forge segments).
pub fn load_or_create_receipt_key(
    dir: &std::path::Path,
) -> Result<ed25519_dalek::SigningKey, std::io::Error> {
    let path = dir.join(RECEIPT_KEY_FILE);
    if path.exists() {
        let bytes = std::fs::read(&path)?;
        let seed: [u8; 32] = bytes.try_into().map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{RECEIPT_KEY_FILE} is not 32 bytes"),
            )
        })?;
        return Ok(ed25519_dalek::SigningKey::from_bytes(&seed));
    }
    let mut seed = [0u8; 32];
    os_entropy_fill(&mut seed)?;
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)?;
        f.write_all(&seed)?;
    }
    #[cfg(not(unix))]
    std::fs::write(&path, seed)?;
    Ok(ed25519_dalek::SigningKey::from_bytes(&seed))
}

/// Read OS entropy through the platform CSPRNG (getrandom(2), getentropy,
/// BCryptGenRandom). No weak fallback: a platform without entropy fails the
/// migration instead of shipping a derivable key.
fn os_entropy_fill(buf: &mut [u8]) -> Result<(), std::io::Error> {
    getrandom::fill(buf).map_err(|e| std::io::Error::other(e.to_string()))
}

/// Decode a `KIND_GENESIS` payload.
pub fn decode_genesis(payload: &[u8]) -> Result<GenesisRecord, borsh::io::Error> {
    GenesisRecord::try_from_slice(payload)
}

/// Decode a `KIND_PARAMS` payload.
pub fn decode_params(payload: &[u8]) -> Result<ParamsRecord, borsh::io::Error> {
    ParamsRecord::try_from_slice(payload)
}

/// Decode a `KIND_NODE` payload.
pub fn decode_node(payload: &[u8]) -> Result<NodeRecord, borsh::io::Error> {
    NodeRecord::try_from_slice(payload)
}

/// Decode a `KIND_EDGE` payload.
pub fn decode_edge(payload: &[u8]) -> Result<EdgeRecord, borsh::io::Error> {
    EdgeRecord::try_from_slice(payload)
}

/// `ReviewEvent` borsh size: `card_id u64 || rating u8 || event_seq u64`.
const REVIEW_EVENT_WIRE_LEN: usize = 8 + 1 + 8;

/// Decode a `KIND_FSRS_REVIEW` payload.
///
/// The prefix is the kernel `ReviewEvent` (unchanged, so checkpoint hashes
/// stay valid). It is always followed by `borsh(Option<i64>)`
/// `reviewed_at_ms`. A bare `ReviewEvent` does not decode.
pub fn decode_review(payload: &[u8]) -> Result<ReviewEvent, borsh::io::Error> {
    Ok(split_review(payload)?.0)
}

/// `reviewed_at_ms` after the kernel `ReviewEvent`.
pub fn decode_reviewed_at_ms(payload: &[u8]) -> Result<Option<i64>, borsh::io::Error> {
    Ok(split_review(payload)?.1)
}

fn split_review(payload: &[u8]) -> Result<(ReviewEvent, Option<i64>), borsh::io::Error> {
    let Some((event_bytes, time_bytes)) = payload.split_at_checked(REVIEW_EVENT_WIRE_LEN) else {
        return Err(borsh::io::Error::new(
            borsh::io::ErrorKind::InvalidData,
            "FSRS review is missing reviewed_at_ms",
        ));
    };
    if time_bytes.is_empty() {
        return Err(borsh::io::Error::new(
            borsh::io::ErrorKind::InvalidData,
            "FSRS review is missing reviewed_at_ms",
        ));
    }
    let event = ReviewEvent::try_from_slice(event_bytes)?;
    let reviewed_at_ms = Option::<i64>::try_from_slice(time_bytes)?;
    Ok((event, reviewed_at_ms))
}

/// Decode a `KIND_TOMBSTONE` payload.
pub fn decode_tombstone(payload: &[u8]) -> Result<TombstoneRecord, borsh::io::Error> {
    TombstoneRecord::try_from_slice(payload)
}

/// Decode a `KIND_SUPERSESSION` payload.
pub fn decode_supersession(payload: &[u8]) -> Result<SupersessionRecord, borsh::io::Error> {
    SupersessionRecord::try_from_slice(payload)
}

/// Decode a `KIND_FSRS_STATE` payload. Trailing bytes are an error.
pub fn decode_fsrs_state(payload: &[u8]) -> Result<FsrsStateRecord, borsh::io::Error> {
    FsrsStateRecord::try_from_slice(payload)
}

/// Decode a `KIND_CHECKPOINT` payload (kernel wire type).
pub fn decode_checkpoint(payload: &[u8]) -> Result<Checkpoint, borsh::io::Error> {
    Checkpoint::try_from_slice(payload)
}

/// Decode a `KIND_MIGRATION_RECEIPT` payload.
pub fn decode_receipt(payload: &[u8]) -> Result<MigrationReceipt, borsh::io::Error> {
    MigrationReceipt::try_from_slice(payload)
}
