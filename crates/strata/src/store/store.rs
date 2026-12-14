//! `StrataStore` — the STRATA-native memory store.
//!
//! The durable source of truth is a [`strata::StrataLog`] under `<dir>/log`.
//! Everything else (node registry, edge indexes, FSRS fold, checkpoint list)
//! is a derived index rebuilt by replay on open — proven bit-identical by
//! [`StrataStore::state_digest`] across open/close/open cycles.

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::path::{Path, PathBuf};

use borsh::{BorshDeserialize, BorshSerialize};
use rapidhash::HashMapExt;
use rapidhash::fast::RapidHashMap as HashMap;
use strata::StrataLog;
use strata::gate::policy::{ANY_KIND, WILDCARD_PREFIX};
use strata::gate::record::{EffectRecord, GateRecord, Propose, RecordKind, Verdict, action_kind};
use strata::gate::{GateRuntime, Policy, Rule, SeqAck};
use strata::kernel::checkpoint::{Checkpoint, checkpoint_hash};
use strata::kernel::event::{ReviewEvent, StrataEvent};
use strata::kernel::fsrs::{ALGO_V2, ALGO_V4, FsrsFold};
use strata::kernel::kernel::Kernel;
use strata::kernel::state::State;
use strata::kernel::verify::verify_with_head;

use crate::store::anchor::AnchorIndex;
use crate::store::backfill::{
    BackfillAdjustment, BackfillReceipt, bounded_stability, records_entity,
};
use crate::store::canonical::{DUPLICATE_SOURCE, canonical_hash};
use crate::store::card::{CardEvent, ImportedCard};
use crate::store::error::StoreError;
use crate::store::gate_log::StrataEventLog;
use crate::store::op::{KIND_STORE_CHECKPOINT, KIND_STORE_WRITE, StoreOp};
use crate::store::types::{
    AnchorRecord, ConnectionRecord, EdgeDirection, EdgeKind, IngestInput, IntentionRecord,
    NodeRecord, VALID_FOREVER_MS,
};

#[path = "mesh.rs"]
pub(crate) mod mesh;

/// Subdirectory holding the durable log.
const LOG_DIR: &str = "log";

/// Create `path` and any missing parents; directories made here are owner-only
/// (0700) on unix.
fn create_private_dir_all(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(path)?;
        set_private_dir(path)
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(path)
    }
}

/// Restrict an existing directory to its owner (0700) on unix.
#[cfg_attr(
    not(unix),
    expect(
        clippy::unnecessary_wraps,
        reason = "Unix implementation enforces 0700 directory permissions via io::Result"
    )
)]
fn set_private_dir(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Ok(())
    }
}

/// Durability barrier for a directory's entries. Unix: fsync the directory.
/// Windows cannot open a directory for this and has no per-directory barrier
/// to call, so there it is a no-op.
#[cfg_attr(
    not(unix),
    expect(
        clippy::unnecessary_wraps,
        reason = "Unix implementation fsyncs directory fd via io::Result"
    )
)]
fn sync_dir(dir: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        std::fs::File::open(dir)?.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(())
    }
}

// Failpoint hook (test-only): the number of backup file copies that still
// succeed on this thread; once it reaches 0 every copy fails. `None` = off.

/// Copy a file, creating the destination owner-only (0600) on unix so the
/// copy is never readable by others, even briefly. The copy is synced before
/// this returns.
fn copy_private_file(from: &Path, to: &Path) -> std::io::Result<()> {
    let mut source = std::fs::File::open(from)?;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut target = options.open(to)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        target.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    std::io::copy(&mut source, &mut target)?;
    target.sync_all()
}

/// Move a staged, synced backup to `dest` and make the move durable.
fn publish_backup(staging: &Path, dest: &Path, dest_is_new: bool) -> std::io::Result<()> {
    if dest_is_new {
        std::fs::rename(staging, dest)?;
        return match dest.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => sync_dir(parent),
            _ => sync_dir(Path::new(".")),
        };
    }
    // `dest` already exists. With no `log/` of its own it takes the staged
    // one whole, in one rename. Otherwise the files are moved in one by one,
    // replacing any of the same name, in name order so the segments land
    // before `head.state`; the anchor file lands last either way.
    set_private_dir(dest)?;
    let staging_log = staging.join(LOG_DIR);
    let dest_log = dest.join(LOG_DIR);
    if std::fs::symlink_metadata(&dest_log).is_err() {
        std::fs::rename(&staging_log, &dest_log)?;
    } else {
        set_private_dir(&dest_log)?;
        let mut names = Vec::new();
        for entry in std::fs::read_dir(&staging_log)? {
            names.push(entry?.file_name());
        }
        names.sort();
        for name in &names {
            std::fs::rename(staging_log.join(name), dest_log.join(name))?;
        }
    }
    sync_dir(&dest_log)?;
    let staged_meta = staging.join(META_NAME);
    if staged_meta.exists() {
        std::fs::rename(&staged_meta, dest.join(META_NAME))?;
    }
    // The intent index travels with the log (see `stage_backup`): the
    // legacy snapshot and the append log, each only when this backup has it.
    let staged_intents = staging.join(INTENT_INDEX_FILE);
    if staged_intents.exists() {
        std::fs::rename(&staged_intents, dest.join(INTENT_INDEX_FILE))?;
    }
    let staged_intent_log = staging.join(INTENT_INDEX_LOG);
    if staged_intent_log.exists() {
        std::fs::rename(&staged_intent_log, dest.join(INTENT_INDEX_LOG))?;
    }
    sync_dir(dest)?;
    // Everything is in place and durable; the emptied staging directory is
    // only litter, so failing to remove it does not fail the backup.
    let _ = std::fs::remove_dir_all(staging);
    Ok(())
}

/// Anchor file: hash of the head checkpoint (tamper-evidence for the
/// successor-less head, per the strata-kernel verify contract).
const META_NAME: &str = "store.meta";
/// Legacy snapshot of the intent index: `<dir>/intent-index`.
///
/// An intent id is caller state the log never sees, so the `(scope, intent
/// id)` table lives beside the log like `store.meta` does. Stores written
/// before the append log keep this borsh `BTreeMap` (byte-sorted keys). It
/// is still read on open. New records append to [`INTENT_INDEX_LOG`] and do
/// not rewrite this file.
const INTENT_INDEX_FILE: &str = "intent-index";
/// Append-only intent log: `<dir>/intent-index.log`.
///
/// Each record is a frame: `u32` little-endian payload length, borsh
/// [`IntentLogRecord`], then the first 16 bytes of `blake3(payload)`. A torn
/// tail (a short final frame) is ignored. A complete frame whose checksum
/// fails is an error: silent loss would turn a recorded intent into a fresh
/// write. First write wins across the legacy snapshot and the log.
const INTENT_INDEX_LOG: &str = "intent-index.log";
/// blake3 prefix stored after each intent-log payload.
const INTENT_LOG_CHECKSUM_LEN: usize = 16;
/// Largest accepted intent-log payload. A longer length that still fits in
/// the file is corruption; a longer length that runs past the end is a tear.
const MAX_INTENT_FRAME: usize = 64 * 1024;

/// One intent-index row (see [`StrataStore::record_intent`]).
#[derive(BorshSerialize, BorshDeserialize, Debug, Clone, PartialEq, Eq)]
pub(crate) struct IntentIndexEntry {
    /// Node the intented write created.
    pub(crate) node_id: String,
    /// Gate-space effect seq of the admitting EFFECT (the `eff-` receipt).
    pub(crate) effect_seq: u64,
    /// `strata::store::canonical::intent_digest` of the recorded response.
    pub(crate) response_digest: String,
}

/// One appended intent-log record. The key is `(scope, intent_id)`.
#[derive(BorshSerialize, BorshDeserialize, Debug, Clone, PartialEq, Eq)]
struct IntentLogRecord {
    scope: String,
    intent_id: String,
    node_id: String,
    effect_seq: u64,
    response_digest: String,
}

/// Intent table plus the durable prefix of the append log.
struct IntentDurable {
    index: HashMap<String, HashMap<String, IntentIndexEntry>>,
    /// Bytes of `intent-index.log` that form complete, checksummed frames.
    log_len: u64,
}

/// Read the intent-index side file. Missing file = empty table (a store from
/// before this feature). A present-but-undecodable file is an error: silent
/// loss would turn every recorded intent into a fresh write.
fn load_intent_index(
    dir: &Path,
) -> Result<BTreeMap<(String, String), IntentIndexEntry>, StoreError> {
    let bytes = match std::fs::read(dir.join(INTENT_INDEX_FILE)) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(err) => return Err(StoreError::Io(err)),
    };
    borsh::from_slice(&bytes)
        .map_err(|e| StoreError::Verify(format!("intent index side file is unreadable: {e}")))
}

// Write the intent-index side file atomically (tmp + rename, 0600 on unix).

/// Read the legacy snapshot, then replay the append log. First write wins:
/// a log record whose key is already in the snapshot is kept as the snapshot
/// wrote it. A torn tail is dropped. A checksum failure anywhere a complete
/// frame was claimed is an error.
fn load_intent_state(dir: &Path) -> Result<IntentDurable, StoreError> {
    let legacy = load_intent_index(dir)?;
    let mut index: HashMap<String, HashMap<String, IntentIndexEntry>> = HashMap::new();
    for ((scope, intent_id), entry) in legacy {
        index.entry(scope).or_default().insert(intent_id, entry);
    }
    let path = dir.join(INTENT_INDEX_LOG);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(IntentDurable { index, log_len: 0 });
        }
        Err(err) => return Err(StoreError::Io(err)),
    };
    let mut offset = 0usize;
    while offset < bytes.len() {
        let rest = bytes.len() - offset;
        if rest < 4 {
            break;
        }
        let Some(len_slice) = bytes.get(offset..offset + 4) else {
            break;
        };
        let Ok(len_arr): Result<[u8; 4], _> = len_slice.try_into() else {
            break;
        };
        let len = u32::from_le_bytes(len_arr) as usize;
        let Some(total) = 4usize
            .checked_add(len)
            .and_then(|n| n.checked_add(INTENT_LOG_CHECKSUM_LEN))
        else {
            break;
        };
        if len == 0 || len > MAX_INTENT_FRAME {
            if total <= rest {
                return Err(StoreError::Verify(format!(
                    "intent log frame at byte {offset} claims {len} payload bytes"
                )));
            }
            break;
        }
        if total > rest {
            break;
        }
        let Some(payload) = bytes.get(offset + 4..offset + 4 + len) else {
            break;
        };
        let Some(checksum) = bytes.get(offset + 4 + len..offset + total) else {
            break;
        };
        let actual = blake3::hash(payload);
        if actual.as_bytes().get(..INTENT_LOG_CHECKSUM_LEN) != Some(checksum) {
            return Err(StoreError::Verify(format!(
                "intent log checksum failed at byte {offset}"
            )));
        }
        let record: IntentLogRecord = borsh::from_slice(payload).map_err(|e| {
            StoreError::Verify(format!(
                "intent log frame at byte {offset} is unreadable: {e}"
            ))
        })?;
        index
            .entry(record.scope)
            .or_default()
            .entry(record.intent_id)
            .or_insert(IntentIndexEntry {
                node_id: record.node_id,
                effect_seq: record.effect_seq,
                response_digest: record.response_digest,
            });
        offset += total;
    }
    // A torn tail is not durable. Drop it so the next append (and a backup)
    // continues from the last good frame. Failure to truncate leaves the
    // tail in place; the next `record_intent` truncates before it appends.
    if (bytes.len() as u64) > offset as u64 {
        let mut options = std::fs::OpenOptions::new();
        options.write(true);
        if let Ok(file) = options.open(&path) {
            let _ = file.set_len(offset as u64);
            let _ = file.sync_all();
        }
    }
    Ok(IntentDurable {
        index,
        log_len: offset as u64,
    })
}

/// Append one intent frame and return the new durable length. The map is
/// not touched here: the caller inserts only after this returns `Ok`.
fn append_intent_record(
    dir: &Path,
    valid_len: u64,
    record: &IntentLogRecord,
) -> Result<u64, StoreError> {
    use std::io::{Seek, SeekFrom, Write};

    let payload = borsh::to_vec(record).map_err(|e| StoreError::Encode(e.to_string()))?;
    if payload.is_empty() || payload.len() > MAX_INTENT_FRAME {
        return Err(StoreError::InvalidInput(
            "intent log record does not fit one frame".into(),
        ));
    }
    let payload_len_u32 = u32::try_from(payload.len())
        .map_err(|_| StoreError::InvalidInput("intent log record exceeds u32 frame cap".into()))?;
    let digest = blake3::hash(&payload);
    let mut frame = Vec::with_capacity(4 + payload.len() + INTENT_LOG_CHECKSUM_LEN);
    frame.extend_from_slice(&payload_len_u32.to_le_bytes());
    frame.extend_from_slice(&payload);
    frame.extend_from_slice(
        digest
            .as_bytes()
            .get(..INTENT_LOG_CHECKSUM_LEN)
            .unwrap_or(&[]),
    );

    let path = dir.join(INTENT_INDEX_LOG);
    let created = !path.exists();
    let mut options = std::fs::OpenOptions::new();
    options.create(true).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&path)?;
    let on_disk = file.metadata()?.len();
    if on_disk < valid_len {
        return Err(StoreError::Verify(
            "intent log is shorter than its last durable prefix".into(),
        ));
    }
    if on_disk > valid_len {
        file.set_len(valid_len)?;
    }
    file.seek(SeekFrom::Start(valid_len))?;
    file.write_all(&frame)?;
    file.sync_all()?;
    if created {
        sync_dir(dir)?;
    }
    Ok(valid_len + frame.len() as u64)
}

/// Rating folded for a brand-new node's ingest review ("Good").
const INGEST_RATING: u8 = 3;
/// Default node type when an ingest input leaves it empty.
const DEFAULT_NODE_TYPE: &str = "fact";

#[derive(BorshSerialize, BorshDeserialize)]
struct StoreMeta {
    magic: [u8; 8],
    head_checkpoint_hash: [u8; 32],
    head_log_seq: u64,
}

/// Policy that admits `RETIRE` (supersede) as well as writes.
///
/// The MCP server pins [`default_policy`], which holds every retire. Tests
/// that need a recorded supersession chain open with this policy instead.
pub fn permissive_policy() -> Policy {
    Policy {
        rules: vec![Rule {
            match_kind: ANY_KIND,
            match_params_hash_prefix: WILDCARD_PREFIX,
            max_blast_radius: u32::MAX,
            forbid_forgotten_lessons: false,
            require_human: false,
            verdict: Verdict::Allow,
        }],
    }
}

/// Domain separator for a RETIRE rule id. The prefix is not a hash of node
/// content, ids, or names.
const RETIRE_RULE_DOMAIN: &[u8] = b"strata.retire.v1\0";

/// Named RETIRE rule: successor was admitted in this tool call.
pub const RULE_EDIT: &str = "edit";
/// Named RETIRE rule: suppression.
pub const RULE_SUPPRESS: &str = "suppress";
/// Named RETIRE rule: intention update.
pub const RULE_INTENTIONS: &str = "intentions";
/// Named RETIRE rule: purge. Also requires [`AdmissionContext::confirm`].
pub const RULE_PURGE: &str = "purge";

/// Named GRANT rule. Only a human-confirmed CLI admission copies its hash
/// into `params_hash`. Every other GRANT hits the hold that follows it.
pub const RULE_MESH_GRANT: &str = "mesh-grant";

/// Domain for [`RULE_MESH_GRANT`]. Separate from the retire domain so the
/// eight-byte prefix cannot collide with `edit`, `suppress`, `intentions`,
/// or `purge`.
const MESH_GRANT_DOMAIN: &[u8] = b"strata.mesh.grant.v1\0";

const NAMED_RETIRE_RULES: [&str; 4] = [RULE_EDIT, RULE_SUPPRESS, RULE_INTENTIONS, RULE_PURGE];

/// What the caller claims about a RETIRE. The gate matches the rule id here,
/// never node content or names.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AdmissionContext {
    /// Exact rule id: `edit`, `suppress`, `intentions`, `purge`, or `mesh-grant`.
    pub rule_id: Option<String>,
    /// Required for `purge`. Ignored by the other three retire rules.
    pub confirm: bool,
    /// Set only by the human-confirmed mesh CLI path. An MCP caller leaves
    /// this false, so a GRANT it proposes is held.
    pub human_confirmed: bool,
}

/// Receipt for an admitted RETIRE. `receipt_id` is `eff-` plus the effect seq.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetireReceipt {
    /// `eff-` + 16 lowercase hex digits of [`Self::effect_seq`].
    pub receipt_id: String,
    /// Named rule that authorized this RETIRE, when one did.
    pub rule_id: Option<&'static str>,
    /// Gate-space seq of the admitting [`EffectRecord`].
    pub effect_seq: u64,
}

/// `eff-` + 16 lowercase hex digits of the admitting effect's gate seq.
pub fn effect_receipt_id(effect_seq: u64) -> String {
    format!("eff-{effect_seq:016x}")
}

/// blake3(domain || rule id). Admission copies this into `PROPOSE.params_hash`
/// only after the context's rule id matches exactly.
fn rule_id_hash(rule_id: &str) -> [u8; 32] {
    let mut body = Vec::with_capacity(RETIRE_RULE_DOMAIN.len() + rule_id.len());
    body.extend_from_slice(RETIRE_RULE_DOMAIN);
    body.extend_from_slice(rule_id.as_bytes());
    hash32(&body)
}

fn rule_id_prefix(rule_id: &str) -> [u8; 8] {
    let hash = rule_id_hash(rule_id);
    let mut prefix = [0u8; 8];
    prefix.copy_from_slice(&hash[..8]);
    prefix
}

/// Rule id encoded in `params_hash`, or `None` when it is not one of the four.
pub fn retire_rule_id(params_hash: &[u8; 32]) -> Option<&'static str> {
    NAMED_RETIRE_RULES
        .into_iter()
        .find(|id| params_hash[..8] == rule_id_prefix(id))
}

/// `edit` also needs the successor in this tool call. `purge` also needs
/// `confirm`. Any other id, including a missing one, does not authorize.
fn named_retire_rule(
    rule_id: Option<&str>,
    confirm: bool,
    successor_in_call: bool,
) -> Option<&'static str> {
    match rule_id {
        Some(RULE_EDIT) if successor_in_call => Some(RULE_EDIT),
        Some(RULE_SUPPRESS) => Some(RULE_SUPPRESS),
        Some(RULE_INTENTIONS) => Some(RULE_INTENTIONS),
        Some(RULE_PURGE) if confirm => Some(RULE_PURGE),
        _ => None,
    }
}

fn mesh_grant_hash() -> [u8; 32] {
    let mut body = Vec::with_capacity(MESH_GRANT_DOMAIN.len() + RULE_MESH_GRANT.len());
    body.extend_from_slice(MESH_GRANT_DOMAIN);
    body.extend_from_slice(RULE_MESH_GRANT.as_bytes());
    hash32(&body)
}

fn mesh_grant_prefix() -> [u8; 8] {
    let hash = mesh_grant_hash();
    let mut prefix = [0u8; 8];
    prefix.copy_from_slice(&hash[..8]);
    prefix
}

/// `Some(hash)` only when the context is the human-confirmed mesh-grant path.
pub(crate) fn mesh_grant_params(ctx: &AdmissionContext) -> Option<[u8; 32]> {
    if ctx.human_confirmed && ctx.rule_id.as_deref() == Some(RULE_MESH_GRANT) {
        Some(mesh_grant_hash())
    } else {
        None
    }
}

fn retire_allow(rule_id: &str) -> Rule {
    Rule {
        match_kind: action_kind::RETIRE,
        match_params_hash_prefix: rule_id_prefix(rule_id),
        max_blast_radius: u32::MAX,
        forbid_forgotten_lessons: false,
        require_human: false,
        verdict: Verdict::Allow,
    }
}

/// The default pinned policy: four named RETIRE allows, then hold every
/// other RETIRE, then allow anything else under a blast-radius cap.
///
/// First match wins. A named rule matches only when admission copied that
/// rule id's hash into `params_hash` from [`AdmissionContext`]. Empty policy
/// denies everything (useful for tests).
pub fn default_policy() -> Policy {
    Policy {
        rules: vec![
            retire_allow(RULE_EDIT),
            retire_allow(RULE_SUPPRESS),
            retire_allow(RULE_INTENTIONS),
            retire_allow(RULE_PURGE),
            Rule {
                match_kind: action_kind::RETIRE,
                match_params_hash_prefix: WILDCARD_PREFIX,
                max_blast_radius: u32::MAX,
                forbid_forgotten_lessons: false,
                require_human: false,
                verdict: Verdict::Hold,
            },
            Rule {
                match_kind: action_kind::GRANT,
                match_params_hash_prefix: mesh_grant_prefix(),
                max_blast_radius: 1,
                forbid_forgotten_lessons: false,
                require_human: false,
                verdict: Verdict::Allow,
            },
            Rule {
                match_kind: action_kind::GRANT,
                match_params_hash_prefix: WILDCARD_PREFIX,
                max_blast_radius: u32::MAX,
                forbid_forgotten_lessons: false,
                require_human: false,
                verdict: Verdict::Hold,
            },
            Rule {
                match_kind: ANY_KIND,
                match_params_hash_prefix: WILDCARD_PREFIX,
                max_blast_radius: 10_000,
                forbid_forgotten_lessons: false,
                require_human: false,
                verdict: Verdict::Allow,
            },
        ],
    }
}

/// What an admitted node or intention effect did. Derived by replaying the log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectAction {
    /// First upsert of a node (ingest). Folds one Good review.
    Create,
    /// Later upsert of an existing node (`set_created_at`). No new review.
    Rewrite,
    /// Successor admitted under the `edit` RETIRE rule. The predecessor stays
    /// in the log; its card is not copied.
    Edit,
    /// Explicit FSRS review. `rating` is 1..=4.
    Review,
    /// Intention row inserted or replaced by `UpsertIntentions`. A batch
    /// proves one effect per row, all citing the same EFFECT. Not a card.
    Intention,
    /// Code anchor recorded by `RecordAnchors` or `ReplaceAnchors`. One
    /// effect per anchor row, named by the anchor id. Not a card.
    Anchor,
    /// Verification verdict cached by `RecordAnchorVerdict`, named by the
    /// anchor id. Not a card.
    AnchorVerdict,
    /// Typed edge admitted by `SaveEdge` or `SaveEdges`, named by its source
    /// id; `edge` carries the target and kind. A `SaveEdges` batch proves one
    /// effect per edge, all citing the same EFFECT. Not a card: it never
    /// shadows the source's own receipt in [`StrataStore::latest_effect`].
    Edge,
    /// Exact stability adjustment or its compensating undo. Full before,
    /// after and entity evidence is in [`StrataStore::backfill_receipts`].
    Backfill,
    /// A writer was granted under the mesh-grant rule.
    Grant,
    /// A range of a granted chain was admitted.
    Merge,
    /// A claim-slot contradiction was recorded.
    Conflict,
    /// A claim was asserted.
    Claim,
    /// A writer signed two heads at one position.
    Equivocation,
    /// A peer presented a different mesh policy hash.
    PolicyMismatch,
    /// A segment index hint did not match the segment bytes.
    IndexMismatch,
    /// A data key was destroyed.
    Tombstone,
    /// A peer range was refused as a whole.
    DenyRange,
    /// A new writer chain recorded where it forked from.
    Fork,
    /// A memory was purged.
    Purge,
}

/// One node, intention or anchor effect proved from the log: covering
/// propose, Allow gate, and a data frame whose blake3 matches the effect's
/// payload digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectProof {
    /// Gate-space seq of the EFFECT record (`eff-` receipt id).
    pub effect_seq: u64,
    /// Log seq of the STORE_WRITE frame (FSRS `event_seq` for reviews).
    pub data_seq: u64,
    /// Node the effect names. An intention id for [`EffectAction::Intention`];
    /// an anchor id for [`EffectAction::Anchor`] and
    /// [`EffectAction::AnchorVerdict`].
    pub node_id: String,
    /// Which mutation landed.
    pub action: EffectAction,
    /// blake3 of the `StoreOp` payload. Equals `EFFECT.payload_digest`.
    pub payload_digest: [u8; 32],
    /// Review rating when `action` is [`EffectAction::Review`].
    pub rating: Option<u8>,
    /// `(target_id, link_type)` when `action` is [`EffectAction::Edge`].
    pub edge: Option<(String, String)>,
}

/// Stable u64 card handle for a node id: first 8 bytes of blake3(id),
/// little-endian. Collision probability is negligible (documented, not
/// guarded: 2^-64 birthday bound per pair).
pub fn handle_of(id: &str) -> u64 {
    let digest = blake3::hash(id.as_bytes());
    let mut bytes = [0u8; 8];
    if let Some(prefix) = digest.as_bytes().get(..8) {
        bytes.copy_from_slice(prefix);
    }
    u64::from_le_bytes(bytes)
}

fn hash32(bytes: &[u8]) -> [u8; 32] {
    *blake3::hash(bytes).as_bytes()
}

/// Is this record a duplicate echo node? Echo nodes carry
/// `source.system == "duplicate"` (see [`DUPLICATE_SOURCE`]) and never enter
/// the canonical index, so a duplicate of a duplicate still resolves to the
/// original.
fn is_duplicate_echo(record: &NodeRecord) -> bool {
    record
        .source
        .as_ref()
        .is_some_and(|key| key.system == DUPLICATE_SOURCE)
}

/// Live echo nodes kept per original. Past this, a new reinforce reuses the
/// earliest live echo and writes nothing. Exact content+tag matches reuse
/// even when the original is still under the cap.
pub const MAX_LIVE_ECHOES_PER_ORIGINAL: usize = 16;

/// One duplicate echo, keyed under `(scope, original id)`.
#[derive(Clone, Debug)]
struct EchoSlot {
    id: String,
    content: String,
    tags: Vec<String>,
}

/// Original id from an echo's first line: `duplicate of {id}`.
fn echo_original(content: &str) -> Option<&str> {
    let line = content.lines().next()?;
    let id = line.strip_prefix("duplicate of ")?;
    if id.is_empty() || id.contains(char::is_whitespace) {
        return None;
    }
    Some(id)
}

fn borsh_vec<T: BorshSerialize>(value: &T) -> Result<Vec<u8>, StoreError> {
    borsh::to_vec(value).map_err(|e| StoreError::Encode(e.to_string()))
}

/// Unix epoch milliseconds. Used only to stamp an explicit review.
fn admission_now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

/// Canonical projection of the derived state used by [`StrataStore::state_digest`].
#[derive(BorshSerialize)]
struct StateDigest<'a> {
    nodes: Vec<(&'a str, &'a NodeRecord)>,
    origins: Vec<(&'a str, u64)>,
    edges: &'a [ConnectionRecord],
    fsrs_root: [u8; 32],
    checkpoints: Vec<[u8; 32]>,
    orphan_writes: u64,
    /// card handle → latest explicit `reviewed_at_ms`.
    reviewed_at: Vec<(u64, i64)>,
    intentions: Vec<(&'a str, &'a IntentionRecord)>,
    /// Code anchors in (node id, anchor id) order.
    anchors: Vec<&'a AnchorRecord>,
}

/// A payload is this type only when borsh consumes it exactly. Kind bytes
/// 0x20 and 0x21 are shared by store frames and migration frames.
pub(crate) fn decode_exact<T>(payload: &[u8]) -> Option<T>
where
    T: BorshDeserialize + BorshSerialize,
{
    let value = T::try_from_slice(payload).ok()?;
    let encoded = borsh::to_vec(&value).ok()?;
    (encoded == payload).then_some(value)
}

/// What a kind-0x20 payload is. A store write wins when both decoders accept it.
#[derive(Debug)]
pub(crate) enum WritePayload {
    StoreOp(StoreOp),
    ImportedNode(strata::migrate::NodeRecord),
    Neither,
}

/// What a kind-0x21 payload is. A checkpoint whose magic matches wins when both accept it.
#[derive(Debug)]
pub(crate) enum CheckpointPayload {
    Checkpoint(Checkpoint),
    ImportedEdge(strata::migrate::EdgeRecord),
    Neither,
}

/// A migration node only when the payload round-trips and its version is current.
pub(crate) fn migration_node(payload: &[u8]) -> Option<strata::migrate::NodeRecord> {
    decode_exact::<strata::migrate::NodeRecord>(payload)
        .filter(|node| node.record_version == strata::migrate::RECORD_VERSION)
}

/// A migration edge only when the payload round-trips and its version is current.
pub(crate) fn migration_edge(payload: &[u8]) -> Option<strata::migrate::EdgeRecord> {
    decode_exact::<strata::migrate::EdgeRecord>(payload)
        .filter(|edge| edge.record_version == strata::migrate::RECORD_VERSION)
}

/// The proofs one admitted `StoreOp` lands. `prove_effects` (full log scan)
/// and the incremental effect index share this, so they cannot diverge.
/// `handles` maps card handles to node ids seen so far (admitted upserts and
/// imported nodes).
fn effect_proofs_for_op(
    op: &StoreOp,
    effect_seq: u64,
    data_seq: u64,
    digest: [u8; 32],
    rule: Option<&'static str>,
    handles: &mut HashMap<u64, String>,
) -> Result<Vec<EffectProof>, StoreError> {
    let single = |node_id: String, action, rating, edge| {
        Ok(vec![EffectProof {
            effect_seq,
            data_seq,
            node_id,
            action,
            payload_digest: digest,
            rating,
            edge,
        }])
    };
    match op {
        StoreOp::UpsertNode { record } => {
            let handle = handle_of(&record.id);
            let action = if handles.contains_key(&handle) {
                EffectAction::Rewrite
            } else {
                EffectAction::Create
            };
            handles.insert(handle, record.id.clone());
            single(record.id.clone(), action, None, None)
        }
        StoreOp::SupersedeNode { superseded_by, .. } if rule == Some(RULE_EDIT) => {
            single(superseded_by.clone(), EffectAction::Edit, None, None)
        }
        StoreOp::ReviewNode {
            card_id, rating, ..
        } => {
            let Some(node_id) = handles.get(card_id).cloned() else {
                return Err(StoreError::Verify(format!(
                    "review effect {effect_seq} names an unknown card"
                )));
            };
            single(node_id, EffectAction::Review, Some(*rating), None)
        }
        StoreOp::AdjustSalience { adjustment, .. } => single(
            adjustment.memory_id.clone(),
            EffectAction::Backfill,
            None,
            None,
        ),
        // One admitted batch: every row cites this effect.
        StoreOp::UpsertIntentions { records } => Ok(records
            .iter()
            .map(|record| EffectProof {
                effect_seq,
                data_seq,
                node_id: record.id.clone(),
                action: EffectAction::Intention,
                payload_digest: digest,
                rating: None,
                edge: None,
            })
            .collect()),
        StoreOp::RecordAnchors { anchors } | StoreOp::ReplaceAnchors { anchors, .. } => Ok(anchors
            .iter()
            .map(|anchor| EffectProof {
                effect_seq,
                data_seq,
                node_id: anchor.id.clone(),
                action: EffectAction::Anchor,
                payload_digest: digest,
                rating: None,
                edge: None,
            })
            .collect()),
        StoreOp::RecordAnchorVerdict { anchor_id, .. } => {
            single(anchor_id.clone(), EffectAction::AnchorVerdict, None, None)
        }
        StoreOp::SaveEdge { edge } => single(
            edge.source_id.clone(),
            EffectAction::Edge,
            None,
            Some((edge.target_id.clone(), edge.link_type.clone())),
        ),
        // One admitted batch: every edge cites this effect, in batch order.
        StoreOp::SaveEdges { edges } => Ok(edges
            .iter()
            .map(|edge| EffectProof {
                effect_seq,
                data_seq,
                node_id: edge.source_id.clone(),
                action: EffectAction::Edge,
                payload_digest: digest,
                rating: None,
                edge: Some((edge.target_id.clone(), edge.link_type.clone())),
            })
            .collect()),
        StoreOp::GrantWriter { writer_did, .. } => {
            single(writer_did.clone(), EffectAction::Grant, None, None)
        }
        StoreOp::MergeChain { writer_did, .. } => {
            single(writer_did.clone(), EffectAction::Merge, None, None)
        }
        StoreOp::ConflictRecord { subject_id, .. } => {
            single(subject_id.clone(), EffectAction::Conflict, None, None)
        }
        StoreOp::AssertClaim { subject_id, .. } => {
            single(subject_id.clone(), EffectAction::Claim, None, None)
        }
        StoreOp::Equivocation { writer_did, .. } => {
            single(writer_did.clone(), EffectAction::Equivocation, None, None)
        }
        StoreOp::PolicyMismatch { .. } => {
            single(String::new(), EffectAction::PolicyMismatch, None, None)
        }
        StoreOp::IndexMismatch { handle, .. } => {
            single(handle.clone(), EffectAction::IndexMismatch, None, None)
        }
        StoreOp::TombstoneReceipt { memory_id, .. } => {
            single(memory_id.clone(), EffectAction::Tombstone, None, None)
        }
        StoreOp::DenyRange { writer_did, .. } => {
            single(writer_did.clone(), EffectAction::DenyRange, None, None)
        }
        StoreOp::ForkGenesis {
            derived_from_did, ..
        } => single(derived_from_did.clone(), EffectAction::Fork, None, None),
        StoreOp::PurgeTombstone { memory_id } => {
            single(memory_id.clone(), EffectAction::Purge, None, None)
        }
        StoreOp::SupersedeNode { .. } => Ok(Vec::new()),
    }
}

/// The clock an admitted op carries in its own payload: a node's
/// `created_at_ms`, an edge's `created_at_ms`, a review's `reviewed_at_ms`,
/// an anchor verdict's `checked_at_ms`. `None` for an op that records no
/// clock (an edit's retire, an intention or anchor batch). Frames carry no
/// time, so this is the only clock the log holds for an effect.
fn op_clock_ms(op: &StoreOp) -> Option<i64> {
    match op {
        StoreOp::UpsertNode { record } => Some(record.created_at_ms),
        StoreOp::SaveEdge { edge } => Some(edge.created_at_ms),
        // One admitted batch carries one clock: its first edge's.
        StoreOp::SaveEdges { edges } => edges.first().map(|edge| edge.created_at_ms),
        StoreOp::ReviewNode { reviewed_at_ms, .. } => *reviewed_at_ms,
        StoreOp::RecordAnchorVerdict { checked_at_ms, .. } => Some(*checked_at_ms),
        StoreOp::AdjustSalience { adjustment, .. } => Some(adjustment.timestamp_ms),
        StoreOp::SupersedeNode { .. }
        | StoreOp::UpsertIntentions { .. }
        | StoreOp::RecordAnchors { .. }
        | StoreOp::ReplaceAnchors { .. }
        | StoreOp::GrantWriter { .. }
        | StoreOp::MergeChain { .. }
        | StoreOp::ConflictRecord { .. }
        | StoreOp::AssertClaim { .. }
        | StoreOp::Equivocation { .. }
        | StoreOp::PolicyMismatch { .. }
        | StoreOp::IndexMismatch { .. }
        | StoreOp::TombstoneReceipt { .. }
        | StoreOp::DenyRange { .. }
        | StoreOp::ForkGenesis { .. }
        | StoreOp::PurgeTombstone { .. } => None,
    }
}

/// Incremental index over the proved effects: lookups by receipt seq or by
/// node id without re-reading the log. Derived state, rebuilt by replay and
/// extended by every admitted write, like the other registries.
#[derive(Default)]
struct EffectIndex {
    proofs: Vec<EffectProof>,
    /// The clock each proof's op recorded, parallel to `proofs`
    /// (see [`op_clock_ms`]).
    clocks: Vec<Option<i64>>,
    /// Effect seq -> first proof that cites it.
    by_seq: HashMap<u64, usize>,
    /// Node id -> latest non-edge proof (highest effect seq; later wins ties).
    latest: HashMap<String, usize>,
    /// Card handle -> node id, including imported nodes.
    handles: HashMap<u64, String>,
    /// First review naming a card that was never created. Lookups report it
    /// the way a full scan would.
    poisoned: Option<String>,
}

impl EffectIndex {
    fn note_imported(&mut self, legacy_id: &str) {
        self.handles
            .insert(handle_of(legacy_id), legacy_id.to_string());
    }

    fn record(
        &mut self,
        op: &StoreOp,
        effect_seq: u64,
        data_seq: u64,
        digest: [u8; 32],
        rule: Option<&'static str>,
    ) {
        if self.poisoned.is_some() {
            return;
        }
        match effect_proofs_for_op(op, effect_seq, data_seq, digest, rule, &mut self.handles) {
            Ok(rows) => {
                let clock = op_clock_ms(op);
                for proof in rows {
                    let idx = self.proofs.len();
                    self.by_seq.entry(proof.effect_seq).or_insert(idx);
                    if proof.action != EffectAction::Edge {
                        let newer = self.latest.get(&proof.node_id).is_none_or(|&at| {
                            self.proofs
                                .get(at)
                                .is_none_or(|prior| prior.effect_seq <= proof.effect_seq)
                        });
                        if newer {
                            self.latest.insert(proof.node_id.clone(), idx);
                        }
                    }
                    self.proofs.push(proof);
                    self.clocks.push(clock);
                }
            }
            Err(StoreError::Verify(message)) => self.poisoned = Some(message),
            Err(other) => self.poisoned = Some(other.to_string()),
        }
    }

    fn check(&self) -> Result<(), StoreError> {
        match &self.poisoned {
            Some(message) => Err(StoreError::Verify(message.clone())),
            None => Ok(()),
        }
    }
}

pub(crate) fn classify_write_payload(payload: &[u8]) -> WritePayload {
    if let Some(op) = decode_exact::<StoreOp>(payload) {
        WritePayload::StoreOp(op)
    } else if let Some(node) = migration_node(payload) {
        WritePayload::ImportedNode(node)
    } else {
        WritePayload::Neither
    }
}

pub(crate) fn classify_checkpoint_payload(payload: &[u8]) -> CheckpointPayload {
    if let Some(cp) = decode_exact::<Checkpoint>(payload)
        .filter(|cp| cp.magic == strata::kernel::checkpoint::MAGIC)
    {
        CheckpointPayload::Checkpoint(cp)
    } else if let Some(edge) = migration_edge(payload) {
        CheckpointPayload::ImportedEdge(edge)
    } else {
        CheckpointPayload::Neither
    }
}

/// One recorded supersession hop, in log order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupersedeHop {
    /// Node that was superseded.
    pub id: String,
    /// Node that replaced `id`.
    pub superseded_by: String,
    /// Log seq of the frame that recorded the hop.
    pub frame_seq: u64,
    /// Chain hash of that frame.
    pub frame_hash: [u8; 32],
    /// `SupersedeNode` for a retire op, `supersedes` for a typed edge.
    pub recorded_as: &'static str,
}

/// Creating frame of one node, plus the supersession chain that names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedOrigin {
    /// Log seq of the first admitted `UpsertNode` for this id.
    pub frame_seq: u64,
    /// Frame kind byte (`KIND_STORE_WRITE`).
    pub frame_kind: u8,
    /// Chain hash of the creating frame.
    pub frame_hash: [u8; 32],
    /// `payload_blake3` of the creating frame.
    pub payload_blake3: [u8; 32],
    /// Log seq of the admitting `PROPOSE`, when present.
    pub propose_frame_seq: Option<u64>,
    /// Log seq of the admitting `GATE`, when present.
    pub gate_frame_seq: Option<u64>,
    /// Log seq of the admitting `EFFECT`, when present.
    pub effect_frame_seq: Option<u64>,
    /// Node record carried by the creating frame.
    pub record: NodeRecord,
    /// Recorded supersession hops in the connected component of this node.
    pub supersede_chain: Vec<SupersedeHop>,
}

#[expect(
    clippy::struct_field_names,
    reason = "internal log sequence triplet explicitly names distinct seq domains"
)]
struct AdmittedEffect {
    effect_log_seq: u64,
    propose_seq: u64,
    gate_seq: u64,
}

/// The STRATA-native memory store.
///
/// See the crate docs for the write path and determinism contract. v1 is
/// single-threaded single-writer (`!Send` through the gate-log cache).
pub struct StrataStore {
    dir: PathBuf,
    /// The log directory: `<dir>/log`, or the staged log the upgrade admits
    /// into before renaming it there.
    log_dir: PathBuf,
    log: StrataLog,
    gate_log: StrataEventLog,
    policy: Policy,
    /// Node registry (derived).
    nodes: BTreeMap<String, NodeRecord>,
    /// id -> gate-space effect seq of the WRITE that last admitted it (node
    /// or intention). Gate context ids; keeps `ReadNoReceipt` clean.
    origins: BTreeMap<String, u64>,
    /// Intention registry (derived). Not FSRS cards.
    intentions: BTreeMap<String, IntentionRecord>,
    /// Edge list in landing order (derived).
    edges: Vec<ConnectionRecord>,
    /// source id -> edge indexes (forward).
    forward: HashMap<String, Vec<usize>>,
    /// target id -> edge indexes (reverse).
    reverse: HashMap<String, Vec<usize>>,
    /// FSRS fold state (derived, kernel-canonical).
    fsrs: State,
    /// Card-fold events (reviews and imported v3 cards) in fold order with
    /// their hashes (reused by verification).
    review_events: Vec<(u64, [u8; 32], CardEvent)>,
    /// O(1) latest event seq per card id (updated in `fold_card`).
    last_card_event: HashMap<u64, u64>,
    /// Latest review clock per card. Rebuilt from `ReviewNode` payloads and
    /// imported `FSRS_REVIEW` / `FSRS_STATE` frames. Empty when the latest
    /// review frame omitted the field.
    reviewed_at: HashMap<u64, i64>,
    /// Sealed checkpoints in log order.
    checkpoints: Vec<Checkpoint>,
    /// Data frames that had no admitting effect in the log (ignored).
    orphan_writes: u64,
    /// Tool call is open. `edit` may retire only a successor admitted here.
    tool_call_open: bool,
    /// Node ids admitted since [`StrataStore::begin_tool_call`].
    call_admitted: HashSet<String>,
    /// Admitting effect seq -> named rule, for RETIREs the context authorized.
    retire_rules: HashMap<u64, &'static str>,
    /// Admitted `UpsertNode` frames per node id, in log order. Derived: replay
    /// rebuilds it. Undo reads it to append a compensating record; it never
    /// rewrites or truncates the log.
    upserts: BTreeMap<String, Vec<(u64, NodeRecord)>>,
    /// Code anchors (derived). Rows of a retired node stay here; reads
    /// filter them out.
    anchors: AnchorIndex,
    /// Proved effects by receipt seq and node id (derived). Lets receipt
    /// lookups answer without re-reading the log.
    effect_index: EffectIndex,
    /// scope -> canonical content hash -> first regular node id still live.
    node_canonical_index: HashMap<String, HashMap<[u8; 32], String>>,
    /// scope -> intent id -> recorded first write, for idempotent replay.
    intent_index: HashMap<String, HashMap<String, IntentIndexEntry>>,
    /// Durable prefix of [`INTENT_INDEX_LOG`], in bytes. The next record
    /// appends here. A torn tail is not included.
    intent_log_len: u64,
    /// scope -> original id -> echo nodes in log order.
    echo_index: HashMap<String, HashMap<String, Vec<EchoSlot>>>,
    /// Adjustment receipts in landing order, plus their data-frame seqs.
    /// Rebuilt only from admitted `AdjustSalience` payloads.
    backfill_history: Vec<(BackfillReceipt, u64)>,
    /// A pair remains used after undo, preventing re-run compounding.
    backfill_pairs: HashSet<(String, String)>,
    /// Mesh grants and receipts. Rebuilt by replay. Omitted from `state_digest`.
    mesh: mesh::MeshSide,
    /// O(1) cached maximum of node `created_at_ms` and explicit `reviewed_at` clocks.
    /// Eliminates O(N^2) full-store scans on `retrievability()` / `page_nodes()` / `get_stats()`.
    head_clock_ms_cache: i64,
    /// Exact tag -> live node ids (derived: rebuilt by replay and updated on every upsert/supersede).
    /// Eliminates O(N) tag scans in `resolve_handle`.
    tag_index: HashMap<String, BTreeSet<String>>,
    /// Active FSRS kernel algorithm version (`ALGO_V4` FSRS-7 for new stores; preserves recorded `ALGO_V2`/`ALGO_V1` on existing or migrated logs).
    algo_version: u32,
    /// When enabled, every live `UpsertNode` admission must carry non-empty `SourceKey` provenance
    /// and pass `strata::gate::provenance::verify_or_autobind`, and record-to-record causal edges
    /// must target existing nodes.
    strict_provenance: bool,
}

impl StrataStore {
    /// Active FSRS kernel algorithm version (`ALGO_V4` FSRS-7 on new stores; preserved version on replayed/migrated stores).
    pub fn algo_version(&self) -> u32 {
        self.algo_version
    }

    /// Enable strict store-boundary provenance and graph-referential enforcement on live writes.
    /// Existing frames and v3 migration imports have already replayed before this flag is armed.
    pub fn enable_strict_provenance(&mut self) {
        self.strict_provenance = true;
    }

    /// Whether strict store-boundary provenance enforcement is active.
    pub fn is_strict_provenance(&self) -> bool {
        self.strict_provenance
    }

    /// Open (or create) a store under `dir` with the default policy
    /// (allow writes, hold destructive).
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, StoreError> {
        Self::open_with_policy(dir, default_policy())
    }

    /// Open (or create) a store under `dir` with a caller-pinned policy.
    ///
    /// Replay only honors recorded gate verdicts, so opening with a different
    /// policy than the one that wrote the log is safe; it only affects new
    /// admissions (and `rederive_verdicts`).
    pub fn open_with_policy(dir: impl AsRef<Path>, policy: Policy) -> Result<Self, StoreError> {
        let dir = dir.as_ref();
        Self::open_log_with_policy(dir, mesh::active_log_dir(dir), policy)
    }

    /// Open a store whose log lives at `log_dir` instead of `<dir>/log`.
    /// `store.meta` is still read from and written to `dir`.
    ///
    /// The v3 upgrade admits carried-over rows into the staged log
    /// (`<dir>/log.strata-staging`) with the normal write path, then renames
    /// it onto `<dir>/log`. The frames do not name their directory, so
    /// [`StrataStore::open`] on `dir` after the rename replays the same state.
    pub fn open_log_with_policy(
        dir: impl AsRef<Path>,
        log_dir: impl AsRef<Path>,
        policy: Policy,
    ) -> Result<Self, StoreError> {
        let dir = dir.as_ref().to_path_buf();
        let log_dir = log_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        let log = StrataLog::open(&log_dir)?;
        let frames = log.read_frames(1)?;
        let gate_log = StrataEventLog::from_frames(log.clone(), &frames);
        // Intent index: legacy snapshot, then the append log. Absent on
        // stores from before this feature, which upgrade in place.
        let intents = load_intent_state(&dir)?;
        let mut store = Self {
            dir,
            log_dir,
            log,
            gate_log,
            policy,
            nodes: BTreeMap::new(),
            origins: BTreeMap::new(),
            edges: Vec::new(),
            forward: HashMap::new(),
            reverse: HashMap::new(),
            fsrs: State::default(),
            review_events: Vec::new(),
            last_card_event: HashMap::new(),
            reviewed_at: HashMap::new(),
            checkpoints: Vec::new(),
            orphan_writes: 0,
            intentions: BTreeMap::new(),
            tool_call_open: false,
            call_admitted: HashSet::new(),
            retire_rules: HashMap::new(),
            upserts: BTreeMap::new(),
            anchors: AnchorIndex::default(),
            effect_index: EffectIndex::default(),
            node_canonical_index: HashMap::new(),
            intent_index: intents.index,
            intent_log_len: intents.log_len,
            echo_index: HashMap::new(),
            backfill_history: Vec::new(),
            backfill_pairs: HashSet::new(),
            mesh: mesh::MeshSide::default(),
            head_clock_ms_cache: 0,
            tag_index: HashMap::new(),
            algo_version: ALGO_V4,
            strict_provenance: false,
        };
        store.replay_frames(frames)?;
        store.recover_and_verify_checkpoint_chain()?;
        Ok(store)
    }

    // ------------------------------------------------------------------
    // Replay: rebuild every derived map from the log alone
    // ------------------------------------------------------------------

    fn replay_frames(&mut self, frames: Vec<strata::FrameRecord>) -> Result<(), StoreError> {
        // Gate-space structures (gate frames only, dense 0-based seqs).
        let mut propose_at: HashMap<u64, Propose> = HashMap::new();
        let mut gates_for: HashMap<u64, Vec<(u64, GateRecord)>> = HashMap::new();
        // payload_digest -> admitted-but-unconsumed effect gate seqs.
        let mut pending: HashMap<[u8; 32], VecDeque<u64>> = HashMap::new();
        let mut gate_seq_counter: u64 = 0;
        // Importer kernel id -> v3 memory id. Imported FSRS frames name
        // cards by kernel id; the store keys cards by `handle_of(id)`.
        let mut imported_ids: HashMap<u64, String> = HashMap::new();
        let mut checkpoint_segments: Vec<(u64, u32)> = Vec::new();
        let mut inferred_existing_algo: Option<u32> = None;
        for f in &frames {
            if f.kind == KIND_STORE_CHECKPOINT {
                if let CheckpointPayload::Checkpoint(cp) = classify_checkpoint_payload(&f.payload) {
                    checkpoint_segments.push((cp.log_seq, cp.algo_version));
                    inferred_existing_algo = Some(cp.algo_version);
                }
            } else if f.kind == KIND_STORE_WRITE {
                match classify_write_payload(&f.payload) {
                    WritePayload::StoreOp(StoreOp::UpsertNode { record })
                        if inferred_existing_algo.is_none()
                            && strata::kernel::fsrs::is_known_algo_version(record.kernel_id) =>
                    {
                        inferred_existing_algo = Some(record.kernel_id);
                    }
                    WritePayload::ImportedNode(_) if inferred_existing_algo.is_none() => {
                        inferred_existing_algo = Some(ALGO_V2);
                    }
                    _ => {}
                }
            } else if (f.kind == strata::migrate::records::KIND_FSRS_REVIEW
                || f.kind == strata::migrate::records::KIND_FSRS_STATE)
                && inferred_existing_algo.is_none()
            {
                inferred_existing_algo = Some(ALGO_V2);
            }
        }
        if let Some(existing_algo) = inferred_existing_algo {
            self.algo_version = existing_algo;
        }
        let default_tail_algo = self.algo_version;

        for frame in frames {
            let active_frame_algo = checkpoint_segments
                .iter()
                .find(|(cp_seq, _)| *cp_seq >= frame.seq)
                .map_or(default_tail_algo, |(_, ver)| *ver);
            self.algo_version = active_frame_algo;
            let seq = frame.seq;
            if let Some(kind) = RecordKind::from_u8(frame.kind) {
                let gseq = gate_seq_counter;
                gate_seq_counter += 1;
                match kind {
                    RecordKind::Propose => {
                        if let Ok(p) = Propose::try_from_slice(&frame.payload) {
                            propose_at.insert(gseq, p);
                        }
                    }
                    RecordKind::Gate => {
                        if let Ok(g) = GateRecord::try_from_slice(&frame.payload) {
                            gates_for.entry(g.propose_seq).or_default().push((gseq, g));
                        }
                    }
                    RecordKind::Effect => {
                        if let Ok(effect) = EffectRecord::try_from_slice(&frame.payload) {
                            let covering_propose = propose_at
                                .get(&effect.propose_seq)
                                .is_some_and(|p| p.action_hash == effect.action_hash);
                            let admitting_gate =
                                gates_for.get(&effect.propose_seq).is_some_and(|gs| {
                                    gs.iter().any(|(gsq, g)| {
                                        *gsq == effect.gate_seq
                                            && g.verdict == Verdict::Allow
                                            && *gsq < gseq
                                    })
                                });
                            if covering_propose && admitting_gate {
                                if let Some(propose) = propose_at.get(&effect.propose_seq)
                                    && let Some(rule) = retire_rule_id(&propose.params_hash)
                                {
                                    self.retire_rules.insert(gseq, rule);
                                }
                                pending
                                    .entry(effect.payload_digest)
                                    .or_default()
                                    .push_back(gseq);
                            }
                        }
                    }
                    _ => {}
                }
            } else if frame.kind == KIND_STORE_WRITE {
                // 0x20 is also a migration KIND_NODE.
                match classify_write_payload(&frame.payload) {
                    WritePayload::StoreOp(op) => {
                        let digest = hash32(&frame.payload);
                        let admitted = pending.get_mut(&digest).and_then(VecDeque::pop_front);
                        if let Some(gseq) = admitted {
                            self.apply_op(&op, gseq, seq)?;
                            let rule = self.retire_rules.get(&gseq).copied();
                            self.effect_index.record(&op, gseq, seq, digest, rule);
                        } else {
                            self.orphan_writes += 1;
                        }
                    }
                    WritePayload::ImportedNode(node) => {
                        imported_ids.insert(node.kernel_id, node.legacy_id.clone());
                        self.effect_index.note_imported(&node.legacy_id);
                        self.apply_imported_node(&node);
                    }
                    WritePayload::Neither => self.orphan_writes += 1,
                }
            } else if frame.kind == KIND_STORE_CHECKPOINT {
                // 0x21 is also a migration KIND_EDGE.
                match classify_checkpoint_payload(&frame.payload) {
                    CheckpointPayload::Checkpoint(cp) => self.checkpoints.push(cp),
                    CheckpointPayload::ImportedEdge(edge) => self.apply_imported_edge(&edge),
                    CheckpointPayload::Neither => {}
                }
            } else if frame.kind == strata::migrate::records::KIND_SUPERSESSION {
                // A v3 `superseded_by` link, carried by the importer. The old
                // node stops being live and its successor stays the answer.
                if let Ok(link) = strata::migrate::records::decode_supersession(&frame.payload) {
                    self.apply_imported_supersession(&link);
                }
            } else if frame.kind == strata::migrate::records::KIND_FSRS_REVIEW {
                // A synthetic review from a v3 `fsrs_cards` row.
                self.apply_imported_review(&frame.payload, seq, &imported_ids)?;
            } else if frame.kind == strata::migrate::records::KIND_FSRS_STATE {
                // A v3 card carried from the `knowledge_nodes` columns.
                if let Ok(record) = strata::migrate::records::decode_fsrs_state(&frame.payload) {
                    self.apply_imported_fsrs_state(&record, seq)?;
                }
            }
            // Unknown kinds are ignored: forward compatibility.
        }
        Ok(())
    }

    /// Apply one admitted op to the derived maps. Live writes and replay call
    /// this with the same inputs, which is what makes reopen bit-identical.
    ///
    /// `gate_effect_seq` is the admitting effect's gate-space seq (used for
    /// origins/gate contexts); `frame_seq` is the data frame's log seq (used
    /// as the FSRS `event_seq`).
    fn apply_op(
        &mut self,
        op: &StoreOp,
        gate_effect_seq: u64,
        frame_seq: u64,
    ) -> Result<(), StoreError> {
        match op {
            StoreOp::UpsertNode { record } => {
                let handle = handle_of(&record.id);
                let is_new = !self.fsrs.cards.contains_key(&handle);
                self.origins.insert(record.id.clone(), gate_effect_seq);
                self.upserts
                    .entry(record.id.clone())
                    .or_default()
                    .push((frame_seq, record.clone()));
                let prev_record = self.nodes.insert(record.id.clone(), record.clone());
                self.update_tag_index_for_upsert(prev_record.as_ref(), record);
                if record.created_at_ms > self.head_clock_ms_cache {
                    self.head_clock_ms_cache = record.created_at_ms;
                } else if prev_record.as_ref().is_some_and(|old| {
                    old.created_at_ms == self.head_clock_ms_cache
                        && record.created_at_ms < old.created_at_ms
                }) {
                    self.recompute_head_clock_ms();
                }
                if is_new {
                    // Canonical dedup index: only the FIRST regular node for
                    // a canonical form becomes the dedup target, and duplicate
                    // echo nodes (`source.system == "duplicate"`) never do.
                    // Later upserts of an existing id (rewrites, undos) do not
                    // re-index: identity is fixed at creation.
                    // A target that has since been retired (edited, suppressed,
                    // undone) gives its place to the next node with that form.
                    if !is_duplicate_echo(record) {
                        let chash = canonical_hash(&record.content);
                        let held_by_live_node = self
                            .node_canonical_index
                            .get(&record.scope)
                            .and_then(|by_hash| by_hash.get(&chash))
                            .and_then(|id| self.nodes.get(id))
                            .is_some_and(NodeRecord::is_live);
                        if !held_by_live_node {
                            self.node_canonical_index
                                .entry(record.scope.clone())
                                .or_default()
                                .insert(chash, record.id.clone());
                        }
                    } else if let Some(original) = echo_original(&record.content) {
                        self.echo_index
                            .entry(record.scope.clone())
                            .or_default()
                            .entry(original.to_string())
                            .or_default()
                            .push(EchoSlot {
                                id: record.id.clone(),
                                content: record.content.clone(),
                                tags: record.tags.clone(),
                            });
                    }
                    // Every ingest folds one ReviewEvent ("Good") into the
                    // kernel state under the record's kernel version.
                    self.fold_review(handle, INGEST_RATING, record.kernel_id, frame_seq)?;
                }
            }
            StoreOp::SaveEdge { edge } => self.index_edge(edge),
            StoreOp::SaveEdges { edges } => {
                for edge in edges {
                    self.index_edge(edge);
                }
            }
            StoreOp::SupersedeNode { id, superseded_by } => {
                let removed_tags = if let Some(record) = self.nodes.get_mut(id) {
                    let was_live = record.is_live();
                    record.superseded_by = Some(superseded_by.clone());
                    was_live.then(|| record.tags.clone())
                } else {
                    None
                };
                if let Some(tags) = removed_tags {
                    self.remove_node_from_tag_index(id, &tags);
                }
            }
            StoreOp::ReviewNode {
                card_id,
                rating,
                reviewed_at_ms,
            } => {
                self.fold_review(*card_id, *rating, self.algo_version, frame_seq)?;
                // Latest explicit review wins. `None` drops any earlier clock
                // so retrievability falls back to sequence distance.
                match reviewed_at_ms {
                    Some(ms) => {
                        let prev = self.reviewed_at.insert(*card_id, *ms);
                        if *ms > self.head_clock_ms_cache {
                            self.head_clock_ms_cache = *ms;
                        } else if prev == Some(self.head_clock_ms_cache)
                            && *ms < self.head_clock_ms_cache
                        {
                            self.recompute_head_clock_ms();
                        }
                    }
                    None => {
                        if self.reviewed_at.remove(card_id) == Some(self.head_clock_ms_cache) {
                            self.recompute_head_clock_ms();
                        }
                    }
                }
            }
            StoreOp::AdjustSalience {
                adjustment,
                old_stability_q,
                prior_card_event_seq,
                undo_of,
            } => {
                self.validate_backfill_op(
                    adjustment,
                    *old_stability_q,
                    *prior_card_event_seq,
                    undo_of.as_deref(),
                )?;
                self.fold_card(
                    CardEvent::AdjustStability {
                        card_id: handle_of(&adjustment.memory_id),
                        event_seq: frame_seq,
                        stability_q: adjustment.new_stability_q,
                    },
                    self.algo_version,
                )?;
                if undo_of.is_none() {
                    self.backfill_pairs
                        .insert((adjustment.memory_id.clone(), adjustment.trigger_id.clone()));
                }
                self.backfill_history.push((
                    BackfillReceipt {
                        receipt_id: effect_receipt_id(gate_effect_seq),
                        memory_id: adjustment.memory_id.clone(),
                        trigger_id: adjustment.trigger_id.clone(),
                        shared_entity: adjustment.shared_entity.clone(),
                        reason: adjustment.reason.clone(),
                        old_stability_q: *old_stability_q,
                        new_stability_q: adjustment.new_stability_q,
                        timestamp_ms: adjustment.timestamp_ms,
                        undo_of: undo_of.clone(),
                    },
                    frame_seq,
                ));
            }
            StoreOp::UpsertIntentions { records } => {
                for record in records {
                    self.origins.insert(record.id.clone(), gate_effect_seq);
                    self.intentions.insert(record.id.clone(), record.clone());
                }
            }
            // Anchors are not origins: a receipt replay of a memory resolves
            // through the node's own write, never through its anchors.
            StoreOp::RecordAnchors { anchors } => self.anchors.record(anchors),
            StoreOp::ReplaceAnchors { node_id, anchors } => {
                self.anchors.replace(node_id, anchors);
            }
            StoreOp::RecordAnchorVerdict {
                anchor_id,
                status,
                checked_at_ms,
            } => self.anchors.verdict(anchor_id, status, *checked_at_ms),
            StoreOp::GrantWriter { .. }
            | StoreOp::MergeChain { .. }
            | StoreOp::ConflictRecord { .. }
            | StoreOp::AssertClaim { .. }
            | StoreOp::Equivocation { .. }
            | StoreOp::PolicyMismatch { .. }
            | StoreOp::IndexMismatch { .. }
            | StoreOp::TombstoneReceipt { .. }
            | StoreOp::DenyRange { .. }
            | StoreOp::ForkGenesis { .. }
            | StoreOp::PurgeTombstone { .. } => self.mesh.observe(self.dir.as_path(), op),
        }
        Ok(())
    }

    /// Append one admitted edge and index both of its ends.
    fn index_edge(&mut self, edge: &ConnectionRecord) {
        let idx = self.edges.len();
        self.edges.push(edge.clone());
        self.forward
            .entry(edge.source_id.clone())
            .or_default()
            .push(idx);
        self.reverse
            .entry(edge.target_id.clone())
            .or_default()
            .push(idx);
    }

    /// Imported node. Kind stays on the edge records; this only fills the registry.
    fn apply_imported_node(&mut self, node: &strata::migrate::NodeRecord) {
        // The importer keys every carried v3 column as `<table>.<column>`.
        let legacy = |column: &str| {
            let qualified = format!("knowledge_nodes.{column}");
            node.legacy
                .iter()
                .find(|(key, _)| *key == qualified)
                .map(|(_, value)| value.as_str())
        };
        // v3 kept each memory's project namespace in `scope`; keep it, or
        // every project's memories would merge into `user`.
        let scope = legacy("scope")
            .map(str::trim)
            .filter(|scope| !scope.is_empty() && *scope != "NULL")
            .unwrap_or("user")
            .to_string();
        // A v3-suppressed memory was out of retrieval. Keep it that way: the
        // record stays on the log and in the backup, but it is not live.
        let suppressed = legacy("suppression_count")
            .and_then(|count| count.trim().parse::<i64>().ok())
            .is_some_and(|count| count > 0);
        let record = NodeRecord {
            id: node.legacy_id.clone(),
            kernel_id: ALGO_V2,
            scope,
            content: node.content.clone(),
            node_type: if node.node_type.is_empty() {
                DEFAULT_NODE_TYPE.to_string()
            } else {
                node.node_type.clone()
            },
            tags: node.tags.clone(),
            created_at_ms: node.created_ms,
            valid_from_ms: node.created_ms,
            valid_until_ms: VALID_FOREVER_MS,
            superseded_by: suppressed.then(|| IMPORTED_SUPPRESSED_MARKER.to_string()),
            source: node
                .source
                .as_ref()
                .map(|key| crate::store::types::SourceKey {
                    system: key.system.clone(),
                    project: key.project.clone(),
                    id: key.id.clone(),
                }),
            source_updated_at_ms: node.source_updated_at_ms,
        };
        let created_ms = record.created_at_ms;
        let is_live = record.is_live();
        let tags = record.tags.clone();
        let id = record.id.clone();
        let prev = self.nodes.insert(id.clone(), record);
        if let Some(old) = prev.as_ref()
            && old.is_live()
        {
            self.remove_node_from_tag_index(&old.id, &old.tags);
        }
        if is_live {
            for tag in &tags {
                self.tag_index
                    .entry(tag.clone())
                    .or_default()
                    .insert(id.clone());
            }
        }
        if created_ms > self.head_clock_ms_cache {
            self.head_clock_ms_cache = created_ms;
        }
    }

    /// Imported v3 supersession: both ends must be imported nodes.
    fn apply_imported_supersession(&mut self, link: &strata::migrate::records::SupersessionRecord) {
        if !self.nodes.contains_key(&link.superseded_by_legacy_id) {
            return;
        }
        let removed = if let Some(record) = self.nodes.get_mut(&link.superseded_legacy_id) {
            let was_live = record.is_live();
            record.superseded_by = Some(link.superseded_by_legacy_id.clone());
            was_live.then(|| record.tags.clone())
        } else {
            None
        };
        if let Some(tags) = removed {
            self.remove_node_from_tag_index(&link.superseded_legacy_id, &tags);
        }
    }

    /// Imported edge. `link_type` is copied, including `legacy_inferred`.
    fn apply_imported_edge(&mut self, edge: &strata::migrate::EdgeRecord) {
        let milli = (strata::kernel::canonical::from_q32_32(edge.strength_q32) * 1000.0).round();
        let strength_milli = if milli.is_finite() && milli >= 0.0 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "milli is finite, non-negative and saturates at i64::MAX by Rust float-to-int cast semantics"
            )]
            let value = milli as i64;
            value
        } else {
            0
        };
        let record = ConnectionRecord {
            source_id: edge.source_legacy_id.clone(),
            target_id: edge.target_legacy_id.clone(),
            strength_milli,
            link_type: edge.link_type.clone(),
            meta_sha: None,
            created_at_ms: edge.created_ms,
            activation_count: i64::from(edge.activation_count),
        };
        let idx = self.edges.len();
        self.forward
            .entry(record.source_id.clone())
            .or_default()
            .push(idx);
        self.reverse
            .entry(record.target_id.clone())
            .or_default()
            .push(idx);
        self.edges.push(record);
    }

    /// Imported `FSRS_REVIEW` frame (a v3 `fsrs_cards` rating series).
    ///
    /// The importer names the card by its kernel id; the fold keys it by
    /// the node's handle, like every admitted review. The frame's seq is the
    /// event seq. The payload's `reviewed_at_ms` sets the review clock as a
    /// `ReviewNode` would. A review naming no imported node is ignored.
    fn apply_imported_review(
        &mut self,
        payload: &[u8],
        frame_seq: u64,
        imported_ids: &HashMap<u64, String>,
    ) -> Result<(), StoreError> {
        let (Ok(event), Ok(reviewed_at_ms)) = (
            strata::migrate::records::decode_review(payload),
            strata::migrate::records::decode_reviewed_at_ms(payload),
        ) else {
            return Ok(());
        };
        let Some(id) = imported_ids.get(&event.card_id) else {
            return Ok(());
        };
        if !self.nodes.contains_key(id) {
            return Ok(());
        }
        let handle = handle_of(id);
        self.fold_review(handle, event.rating, ALGO_V2, frame_seq)?;
        match reviewed_at_ms {
            Some(ms) => {
                let prev = self.reviewed_at.insert(handle, ms);
                if ms > self.head_clock_ms_cache {
                    self.head_clock_ms_cache = ms;
                } else if prev == Some(self.head_clock_ms_cache) && ms < self.head_clock_ms_cache {
                    self.recompute_head_clock_ms();
                }
            }
            None => {
                if self.reviewed_at.remove(&handle) == Some(self.head_clock_ms_cache) {
                    self.recompute_head_clock_ms();
                }
            }
        }
        Ok(())
    }

    /// Imported `FSRS_STATE` frame: the v3 card itself.
    ///
    /// Folds a [`CardEvent::Import`] at the frame's seq and sets the review
    /// clock to v3's `last_accessed`. Only a node with no card yet takes
    /// it, so a later frame never rewinds a card that already folded
    /// reviews. A record for an unknown node, or from another wire version,
    /// is ignored.
    fn apply_imported_fsrs_state(
        &mut self,
        record: &strata::migrate::FsrsStateRecord,
        frame_seq: u64,
    ) -> Result<(), StoreError> {
        if record.record_version != strata::migrate::RECORD_VERSION
            || !self.nodes.contains_key(&record.legacy_id)
        {
            return Ok(());
        }
        let handle = handle_of(&record.legacy_id);
        if self.fsrs.cards.contains_key(&handle) {
            return Ok(());
        }
        self.fold_card(
            CardEvent::Import(ImportedCard {
                card_id: handle,
                event_seq: frame_seq,
                stability_q: record.stability_q,
                difficulty_q: record.difficulty_q,
                review_count: record.review_count,
                lapse_count: record.lapse_count,
                phase: record.phase,
            }),
            ALGO_V2,
        )?;
        self.reviewed_at.insert(handle, record.reviewed_at_ms);
        if record.reviewed_at_ms > self.head_clock_ms_cache {
            self.head_clock_ms_cache = record.reviewed_at_ms;
        }
        Ok(())
    }

    fn fold_review(
        &mut self,
        card_id: u64,
        rating: u8,
        kernel_id: u32,
        event_seq: u64,
    ) -> Result<(), StoreError> {
        self.fold_card(
            CardEvent::Review(ReviewEvent {
                card_id,
                rating,
                event_seq,
            }),
            kernel_id,
        )
    }

    fn fold_card(&mut self, event: CardEvent, kernel_id: u32) -> Result<(), StoreError> {
        let event_hash = hash32(&borsh_vec(&event)?);
        let kernel = Kernel::<CardEvent>::for_version(kernel_id)
            .map_err(|e| StoreError::Verify(e.to_string()))?;
        kernel.apply(&mut self.fsrs, &event);
        self.last_card_event.insert(event.card_id(), event.seq());
        self.review_events.push((event.seq(), event_hash, event));
        Ok(())
    }

    // ------------------------------------------------------------------
    // Admission: every mutation passes PROPOSE -> GATE -> EFFECT -> data
    // ------------------------------------------------------------------

    fn admit_write(
        &mut self,
        op: StoreOp,
        action_kind_code: u8,
        context: Vec<u64>,
    ) -> Result<(u64, u64), StoreError> {
        self.admit_write_with_params(op, action_kind_code, context, None)
    }

    /// `params_hash` overrides the default (the op hash) when a named RETIRE
    /// rule authorized this admission. The override is the rule-id digest,
    /// never a digest of node content.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "admission takes ownership of the op so callers hand off a freshly built StoreOp"
    )]
    pub(crate) fn admit_write_with_params(
        &mut self,
        op: StoreOp,
        action_kind_code: u8,
        context: Vec<u64>,
        params_hash: Option<[u8; 32]>,
    ) -> Result<(u64, u64), StoreError> {
        // The gate frames below have no error channel: refuse up front when
        // the log has already found damage in acked history.
        self.log.ensure_writable()?;
        self.validate_live_op(&op)?;
        let fresh_id = match &op {
            StoreOp::UpsertNode { record }
                if self.tool_call_open && !self.nodes.contains_key(&record.id) =>
            {
                Some(record.id.clone())
            }
            _ => None,
        };
        let op_bytes = borsh_vec(&op)?;
        let action_hash = hash32(&op_bytes);
        let params_hash = params_hash.unwrap_or(action_hash);

        let mut runtime = GateRuntime::new(self.gate_log.clone(), self.policy.clone());
        let propose = Propose {
            action_hash,
            action_kind: action_kind_code,
            params_hash,
            context,
        };
        // A full volume refuses a frame instead of aborting; each gate step
        // is checked so a refused write stops here with the error.
        let _ = self.gate_log.take_refusal();
        let propose_ack = runtime.commit_propose(propose);
        self.refused_append()?;
        let gate_ack = runtime.commit_gate(propose_ack.seq);
        self.refused_append()?;
        let gate_ack = gate_ack.map_err(|e| StoreError::Gate(e.to_string()))?;
        let Some((_, verdict)) = runtime.latest_gate(propose_ack.seq) else {
            return Err(StoreError::Gate(
                "commit_gate did not record a gate verdict".into(),
            ));
        };
        match verdict {
            Verdict::Allow => {}
            Verdict::Deny => {
                return Err(StoreError::Denied {
                    propose_seq: propose_ack.seq,
                });
            }
            Verdict::Hold => {
                return Err(StoreError::Held {
                    propose_seq: propose_ack.seq,
                });
            }
        }

        let effect = EffectRecord {
            propose_seq: propose_ack.seq,
            gate_seq: gate_ack.seq,
            action_hash,
            payload_digest: hash32(&op_bytes),
        };
        let effect_ack = runtime.commit_effect(effect);
        self.refused_append()?;
        let effect_ack: SeqAck = effect_ack.map_err(|r| StoreError::Rejected(r.to_string()))?;
        if let Some(rule) = retire_rule_id(&params_hash) {
            self.retire_rules.insert(effect_ack.seq, rule);
        }

        // The data frame lands only after an admitted effect cites its digest.
        let data_acks = self.log.append_batch(vec![(KIND_STORE_WRITE, op_bytes)])?;
        let data_seq = data_acks.first().map(|ack| ack.seq).ok_or_else(|| {
            StoreError::Verify("append_batch returned no ack for the data frame".into())
        })?;

        self.apply_op(&op, effect_ack.seq, data_seq)?;
        let rule = self.retire_rules.get(&effect_ack.seq).copied();
        self.effect_index
            .record(&op, effect_ack.seq, data_seq, action_hash, rule);
        if let Some(id) = fresh_id {
            self.call_admitted.insert(id);
        }
        Ok((effect_ack.seq, data_seq))
    }

    /// Surface a gate frame the log refused for lack of space.
    fn refused_append(&self) -> Result<(), StoreError> {
        match self.gate_log.take_refusal() {
            Some(e) => Err(StoreError::Log(e)),
            None => Ok(()),
        }
    }

    fn context_for(&self, ids: &[&str]) -> Vec<u64> {
        ids.iter()
            .filter_map(|id| self.origins.get(*id).copied())
            .collect()
    }

    fn validate_live_op(&self, op: &StoreOp) -> Result<(), StoreError> {
        match op {
            StoreOp::UpsertNode { record } => {
                if record.content.trim().is_empty() {
                    return Err(StoreError::InvalidInput("content must not be empty".into()));
                }
                if record.valid_until_ms < record.valid_from_ms {
                    return Err(StoreError::InvalidInput(format!(
                        "inverted validity range: valid_until_ms ({}) < valid_from_ms ({})",
                        record.valid_until_ms, record.valid_from_ms
                    )));
                }
                if self.strict_provenance && !self.nodes.contains_key(&record.id) {
                    let Some(ref sk) = record.source else {
                        return Err(StoreError::InvalidInput(format!(
                            "MISSING_PROVENANCE_SOURCE_KEY: live UpsertNode '{}' rejected at StrataStore boundary because SourceKey is None",
                            record.id
                        )));
                    };
                    if sk.system.trim().is_empty() {
                        return Err(StoreError::InvalidInput(format!(
                            "EMPTY_PROVENANCE_SOURCE_SYSTEM: live UpsertNode '{}' has empty SourceKey.system",
                            record.id
                        )));
                    }
                    let outcome = crate::gate::verify_or_autobind(crate::gate::ProvenanceInput {
                        writer_id: sk.system.clone(),
                        passport_digest: None,
                        session_id: record.scope.clone(),
                        prev_session_ts: None,
                        session_ts: record.created_at_ms.max(0).cast_unsigned(),
                        explicit_links: Vec::new(),
                        explicit_files: Vec::new(),
                        active_tool_receipt: Some(hash32(record.id.as_bytes())),
                    });
                    if let crate::gate::ProvenanceOutcome::ClockSpoofRejected(spoof) = outcome {
                        return Err(StoreError::Rejected(format!(
                            "clock spoof rejected ({} < {})",
                            spoof.attempted_ts, spoof.prev_ts
                        )));
                    }
                }
                Ok(())
            }
            StoreOp::SaveEdge { edge } => self.validate_edge_record(edge),
            StoreOp::SaveEdges { edges } => {
                if edges.is_empty() {
                    return Err(StoreError::InvalidInput(
                        "an edge batch must hold at least one edge".into(),
                    ));
                }
                for edge in edges {
                    self.validate_edge_record(edge)?;
                }
                Ok(())
            }
            StoreOp::UpsertIntentions { records } => {
                for rec in records {
                    if rec.id.trim().is_empty() || rec.content.trim().is_empty() {
                        return Err(StoreError::InvalidInput(
                            "intention id and content must not be empty".into(),
                        ));
                    }
                }
                Ok(())
            }
            StoreOp::RecordAnchors { anchors } | StoreOp::ReplaceAnchors { anchors, .. } => {
                self.validate_anchor_records(anchors, true)
            }
            StoreOp::RecordAnchorVerdict { status, .. } => {
                // hardcode-scan: protocol (closed AnchorStatus wire names)
                let allowed = ["verified", "moved", "drifted", "missing", "unverifiable"];
                if !allowed.contains(&status.as_str()) {
                    return Err(StoreError::InvalidInput(format!(
                        "invalid anchor verdict status '{status}'"
                    )));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn validate_edge_record(&self, connection: &ConnectionRecord) -> Result<(), StoreError> {
        let Some(kind) = EdgeKind::parse(&connection.link_type) else {
            return Err(StoreError::InvalidInput(format!(
                "link_type '{}' is not in the typed-edge vocabulary",
                connection.link_type
            )));
        };
        if connection.target_id.trim().is_empty() {
            return Err(StoreError::InvalidInput(
                "edge target_id must not be empty".into(),
            ));
        }
        if connection.source_id == connection.target_id {
            return Err(StoreError::InvalidInput(format!(
                "self-loop edge refused ({} -> {})",
                connection.source_id, connection.target_id
            )));
        }
        if connection.strength_milli < 0 || connection.strength_milli > 1000 {
            return Err(StoreError::InvalidInput(format!(
                "strength_milli ({}) must be in 0..=1000",
                connection.strength_milli
            )));
        }
        self.require_node(&connection.source_id)?;
        if self.strict_provenance
            && matches!(
                kind,
                EdgeKind::DerivedFrom
                    | EdgeKind::Supersedes
                    | EdgeKind::Corrects
                    | EdgeKind::EvidenceOf
                    | EdgeKind::Reopened
            )
        {
            self.require_node(&connection.target_id)?;
        }
        Ok(())
    }

    fn validate_anchor_records(
        &self,
        anchors: &[AnchorRecord],
        check_hijack: bool,
    ) -> Result<(), StoreError> {
        for anchor in anchors {
            if anchor.captured_at_ms < 0 {
                return Err(StoreError::InvalidInput(
                    "anchor captured_at_ms must be >= 0".into(),
                ));
            }
            if let (Some(s), Some(e)) = (anchor.start_line, anchor.end_line)
                && (s == 0 || e < s)
            {
                return Err(StoreError::InvalidInput(format!(
                    "invalid anchor line span {s}..={e}"
                )));
            }
            if check_hijack
                && let Some(existing) = self.anchors.get(&anchor.id)
                && existing.node_id != anchor.node_id
                && !self.is_supersession_successor(&existing.node_id, &anchor.node_id)
            {
                return Err(StoreError::InvalidInput(format!(
                    "anchor '{}' belongs to node '{}' and cannot be reassigned to unrelated node '{}'",
                    anchor.id, existing.node_id, anchor.node_id
                )));
            }
        }
        Ok(())
    }

    fn is_supersession_successor(&self, origin_id: &str, candidate_id: &str) -> bool {
        let mut cursor = origin_id;
        for _ in 0..32 {
            let Some(node) = self.nodes.get(cursor) else {
                return false;
            };
            let Some(next) = node.superseded_by.as_deref() else {
                return false;
            };
            if next == candidate_id {
                return true;
            }
            cursor = next;
        }
        false
    }

    fn require_node(&self, id: &str) -> Result<&NodeRecord, StoreError> {
        self.nodes
            .get(id)
            .ok_or_else(|| StoreError::NotFound(format!("node {id}")))
    }

    // ------------------------------------------------------------------
    // vestige-core memory surface
    // ------------------------------------------------------------------

    /// Ingest a memory into the default scope (""), returning its id.
    pub fn ingest(&mut self, input: IngestInput) -> Result<String, StoreError> {
        self.ingest_in_scope(input, "")
    }

    /// Ingest a memory into a named scope, returning its id.
    ///
    /// The id is derived from the log head (`mem-<next-seq-hex>`), so it is
    /// deterministic under replay.
    pub fn ingest_in_scope(
        &mut self,
        input: IngestInput,
        scope: &str,
    ) -> Result<String, StoreError> {
        self.ingest_in_scope_with_receipt(input, scope)
            .map(|(id, _)| id)
    }

    /// [`Self::ingest_in_scope`], also returning the gate-space seq of the
    /// admitting EFFECT (the `eff-` receipt id, see [`effect_receipt_id`]).
    pub fn ingest_in_scope_with_receipt(
        &mut self,
        input: IngestInput,
        scope: &str,
    ) -> Result<(String, u64), StoreError> {
        if input.content.trim().is_empty() {
            return Err(StoreError::InvalidInput("content must not be empty".into()));
        }
        let id = format!("mem-{:016x}", self.log.head().next_seq);
        let created_at_ms = input.created_at_ms.unwrap_or(0);
        let mut tags = input.tags;
        tags.sort_unstable();
        tags.dedup();
        let record = NodeRecord {
            id: id.clone(),
            kernel_id: self.algo_version,
            scope: scope.to_string(),
            content: input.content,
            node_type: if input.node_type.is_empty() {
                DEFAULT_NODE_TYPE.to_string()
            } else {
                input.node_type
            },
            tags,
            created_at_ms,
            valid_from_ms: input.valid_from_ms.unwrap_or(created_at_ms),
            valid_until_ms: input.valid_until_ms.unwrap_or(VALID_FOREVER_MS),
            superseded_by: None,
            source: input.source.clone(),
            source_updated_at_ms: input.source_updated_at_ms,
        };
        // A brand-new fact references nothing yet: empty context.
        let (effect_seq, _) = self.admit_write(
            StoreOp::UpsertNode { record },
            action_kind::WRITE,
            Vec::new(),
        )?;
        Ok((id, effect_seq))
    }

    /// The node a canonical duplicate resolves to: the first regular node
    /// ingested in `scope` whose canonical content hash is `hash`.
    ///
    /// `None` when no live regular node holds that canonical form. Echo nodes
    /// and v3-imported nodes are never answers (see
    /// [`Self::node_canonical_index`]), and neither is a node that has been
    /// retired: text that was edited away or suppressed can be saved again,
    /// as a new record.
    pub fn find_node_by_canonical_hash(
        &self,
        scope: &str,
        hash: &[u8; 32],
    ) -> Result<Option<String>, StoreError> {
        Ok(self
            .node_canonical_index
            .get(scope)
            .and_then(|by_hash| by_hash.get(hash))
            .filter(|id| self.nodes.get(*id).is_some_and(NodeRecord::is_live))
            .cloned())
    }

    /// The recorded first write for `(scope, intent_id)`, for idempotent
    /// replay: `(node_id, effect_seq, response_digest)`.
    ///
    /// `None` when no write under this intent landed yet. Entries live in
    /// the [`INTENT_INDEX_FILE`] side file and survive reopen.
    pub fn find_intent(
        &self,
        scope: &str,
        intent_id: &str,
    ) -> Result<Option<(String, u64, String)>, StoreError> {
        Ok(self
            .intent_index
            .get(scope)
            .and_then(|by_id| by_id.get(intent_id))
            .map(|entry| {
                (
                    entry.node_id.clone(),
                    entry.effect_seq,
                    entry.response_digest.clone(),
                )
            }))
    }

    /// Record `(scope, intent_id) -> (node_id, effect_seq, response_digest)`
    /// after the intented write was admitted. First write wins: an existing
    /// entry is kept untouched and the call succeeds without writing, so a
    /// replayed submission always resolves to the FIRST write.
    ///
    /// The entry is appended to [`INTENT_INDEX_LOG`] and fsynced. A failed
    /// append leaves both the map and the durable prefix unchanged. The
    /// legacy snapshot is not rewritten.
    pub fn record_intent(
        &mut self,
        scope: &str,
        intent_id: &str,
        node_id: &str,
        effect_seq: u64,
        response_digest: &str,
    ) -> Result<(), StoreError> {
        if intent_id.is_empty() {
            return Err(StoreError::InvalidInput(
                "intent id must not be empty".into(),
            ));
        }
        if node_id.is_empty() {
            return Err(StoreError::InvalidInput(
                "intent entry must name a node".into(),
            ));
        }
        if self
            .intent_index
            .get(scope)
            .is_some_and(|by_id| by_id.contains_key(intent_id))
        {
            // INSERT OR REPLACE never: the first write is the replay answer.
            return Ok(());
        }
        // Persist first, then adopt: a failed write leaves no map mutation.
        let record = IntentLogRecord {
            scope: scope.to_string(),
            intent_id: intent_id.to_string(),
            node_id: node_id.to_string(),
            effect_seq,
            response_digest: response_digest.to_string(),
        };
        let log_len = append_intent_record(&self.dir, self.intent_log_len, &record)?;
        self.intent_log_len = log_len;
        self.intent_index.entry(record.scope).or_default().insert(
            record.intent_id,
            IntentIndexEntry {
                node_id: record.node_id,
                effect_seq: record.effect_seq,
                response_digest: record.response_digest,
            },
        );
        Ok(())
    }

    /// A live echo to reuse for `original`, or `None` when a new echo should
    /// be written.
    ///
    /// An echo whose content and tags both match (tags compared sorted and
    /// deduplicated) wins, including when this original is already at
    /// [`MAX_LIVE_ECHOES_PER_ORIGINAL`]. Otherwise, at the cap, the earliest
    /// live echo id is returned and the caller writes nothing.
    pub fn reuse_duplicate_echo(
        &self,
        scope: &str,
        original: &str,
        content: &str,
        tags: &[String],
    ) -> Option<String> {
        let slots = self
            .echo_index
            .get(scope)
            .and_then(|by_orig| by_orig.get(original))?;
        let mut tags = tags.to_vec();
        tags.sort_unstable();
        tags.dedup();
        let mut live: Vec<&EchoSlot> = slots
            .iter()
            .filter(|slot| self.nodes.get(&slot.id).is_some_and(NodeRecord::is_live))
            .collect();
        live.sort_by(|left, right| left.id.cmp(&right.id));
        if let Some(exact) = live
            .iter()
            .find(|slot| slot.content == content && slot.tags == tags)
        {
            return Some(exact.id.clone());
        }
        if live.len() >= MAX_LIVE_ECHOES_PER_ORIGINAL {
            return live.first().map(|slot| slot.id.clone());
        }
        None
    }

    /// Insert or replace intentions through one admitted write.
    ///
    /// Returns the gate-space effect seq. The caller has already checked a
    /// compare-and-swap when the batch is a check claim; this method does
    /// not re-read the previous rows.
    pub fn upsert_intentions(&mut self, records: Vec<IntentionRecord>) -> Result<u64, StoreError> {
        if records.is_empty() {
            return Err(StoreError::InvalidInput("intention batch is empty".into()));
        }
        let mut seen = HashSet::with_capacity(records.len());
        for record in &records {
            if record.id.is_empty() {
                return Err(StoreError::InvalidInput(
                    "intention id must not be empty".into(),
                ));
            }
            if !seen.insert(record.id.as_str()) {
                let id = &record.id;
                return Err(StoreError::InvalidInput(format!(
                    "duplicate intention id {id}"
                )));
            }
        }
        let ids: Vec<&str> = records.iter().map(|record| record.id.as_str()).collect();
        let context = self.context_for(&ids);
        let (effect_seq, _) = self.admit_write(
            StoreOp::UpsertIntentions { records },
            action_kind::WRITE,
            context,
        )?;
        Ok(effect_seq)
    }

    /// One intention by id.
    pub fn get_intention(&self, id: &str) -> Option<IntentionRecord> {
        self.intentions.get(id).cloned()
    }

    /// Every intention, in id order.
    pub fn intentions(&self) -> Vec<IntentionRecord> {
        self.intentions.values().cloned().collect()
    }

    /// A node that exists and is not retired, or why not.
    fn require_live_node(&self, id: &str) -> Result<&NodeRecord, StoreError> {
        let record = self.require_node(id)?;
        if !record.is_live() {
            return Err(StoreError::InvalidInput(format!("node {id} is retired")));
        }
        Ok(record)
    }

    /// Shape checks shared by record and replace. Writes nothing.
    fn check_anchor_batch(&self, anchors: &[AnchorRecord]) -> Result<(), StoreError> {
        if anchors.is_empty() {
            return Err(StoreError::InvalidInput("anchor batch is empty".into()));
        }
        let mut seen = HashSet::with_capacity(anchors.len());
        for anchor in anchors {
            if anchor.id.is_empty() || anchor.node_id.is_empty() || anchor.file_path.is_empty() {
                return Err(StoreError::InvalidInput(
                    "anchor id, node id and file path must not be empty".into(),
                ));
            }
            if !seen.insert(anchor.id.as_str()) {
                let id = &anchor.id;
                return Err(StoreError::InvalidInput(format!(
                    "duplicate anchor id {id}"
                )));
            }
            self.require_live_node(&anchor.node_id)?;
        }
        Ok(())
    }

    /// Insert or replace code anchors by anchor id through one admitted
    /// write. Every anchor must name a live node. Returns the gate-space
    /// effect seq; a refused batch appends nothing.
    pub fn record_anchors(&mut self, anchors: Vec<AnchorRecord>) -> Result<u64, StoreError> {
        self.check_anchor_batch(&anchors)?;
        let nodes: BTreeSet<&str> = anchors
            .iter()
            .map(|anchor| anchor.node_id.as_str())
            .collect();
        let context = self.context_for(&nodes.into_iter().collect::<Vec<_>>());
        let (effect_seq, _) = self.admit_write(
            StoreOp::RecordAnchors { anchors },
            action_kind::WRITE,
            context,
        )?;
        Ok(effect_seq)
    }

    /// Replace every anchor of `node_id` with `anchors` through one admitted
    /// write. The memory itself is not rewritten. Every row must name
    /// `node_id`, and the node must be live.
    pub fn replace_anchors(
        &mut self,
        node_id: &str,
        anchors: Vec<AnchorRecord>,
    ) -> Result<u64, StoreError> {
        self.require_live_node(node_id)?;
        self.check_anchor_batch(&anchors)?;
        if anchors.iter().any(|anchor| anchor.node_id != node_id) {
            return Err(StoreError::InvalidInput(format!(
                "every replacement anchor must name node {node_id}"
            )));
        }
        let context = self.context_for(&[node_id]);
        let (effect_seq, _) = self.admit_write(
            StoreOp::ReplaceAnchors {
                node_id: node_id.to_string(),
                anchors,
            },
            action_kind::WRITE,
            context,
        )?;
        Ok(effect_seq)
    }

    /// Cache one anchor's latest verdict. `Ok(None)` and nothing appended
    /// when the anchor is unknown or its node is retired (the SQLite store's
    /// `UPDATE` of zero rows).
    pub fn record_anchor_verdict(
        &mut self,
        anchor_id: &str,
        status: &str,
        checked_at_ms: i64,
    ) -> Result<Option<u64>, StoreError> {
        if status.is_empty() {
            return Err(StoreError::InvalidInput(
                "anchor verdict must not be empty".into(),
            ));
        }
        let Some(node_id) = self.anchor(anchor_id).map(|anchor| anchor.node_id) else {
            return Ok(None);
        };
        let context = self.context_for(&[node_id.as_str()]);
        let (effect_seq, _) = self.admit_write(
            StoreOp::RecordAnchorVerdict {
                anchor_id: anchor_id.to_string(),
                status: status.to_string(),
                checked_at_ms,
            },
            action_kind::WRITE,
            context,
        )?;
        Ok(Some(effect_seq))
    }

    /// Anchors of a live node, ordered by file path, start line, then id.
    /// A retired or unknown node has none.
    pub fn anchors_for(&self, node_id: &str) -> Vec<AnchorRecord> {
        if !self.nodes.get(node_id).is_some_and(NodeRecord::is_live) {
            return Vec::new();
        }
        let mut rows = self.anchors.rows_of(node_id);
        rows.sort_by(|a, b| {
            a.file_path
                .cmp(&b.file_path)
                .then(a.start_line.cmp(&b.start_line))
                .then(a.id.cmp(&b.id))
        });
        rows
    }

    /// One anchor by id, when its node is live.
    pub fn anchor(&self, anchor_id: &str) -> Option<AnchorRecord> {
        let row = self.anchors.get(anchor_id)?;
        self.nodes
            .get(&row.node_id)
            .is_some_and(NodeRecord::is_live)
            .then(|| row.clone())
    }

    /// Gate-space effect seq of the write that created `id`, if it exists.
    pub fn origin_seq(&self, id: &str) -> Option<u64> {
        self.origins.get(id).copied()
    }

    /// Origin of `id` read from the log: the first admitted `UpsertNode`
    /// frame, the gate frames that admitted it, and every recorded
    /// supersession hop in that node's chain.
    ///
    /// `None` when no admitted upsert names `id`. The log records no actor
    /// and no source envelope; callers surface those as absent.
    pub fn recorded_origin(&self, id: &str) -> Result<Option<RecordedOrigin>, StoreError> {
        let frames = self.log.read_frames(1)?;
        let mut propose_at: HashMap<u64, Propose> = HashMap::new();
        let mut gates_for: HashMap<u64, Vec<(u64, GateRecord)>> = HashMap::new();
        let mut propose_log: HashMap<u64, u64> = HashMap::new();
        let mut gate_log: HashMap<u64, u64> = HashMap::new();
        let mut pending: HashMap<[u8; 32], VecDeque<AdmittedEffect>> = HashMap::new();
        let mut gate_seq_counter: u64 = 0;
        let mut origin: Option<RecordedOrigin> = None;
        let mut hops: Vec<SupersedeHop> = Vec::new();

        for frame in &frames {
            let seq = frame.seq;
            if let Some(kind) = RecordKind::from_u8(frame.kind) {
                let gseq = gate_seq_counter;
                gate_seq_counter += 1;
                match kind {
                    RecordKind::Propose => {
                        propose_log.insert(gseq, seq);
                        if let Ok(propose) = Propose::try_from_slice(&frame.payload) {
                            propose_at.insert(gseq, propose);
                        }
                    }
                    RecordKind::Gate => {
                        gate_log.insert(gseq, seq);
                        if let Ok(gate) = GateRecord::try_from_slice(&frame.payload) {
                            gates_for
                                .entry(gate.propose_seq)
                                .or_default()
                                .push((gseq, gate));
                        }
                    }
                    RecordKind::Effect => {
                        if let Ok(effect) = EffectRecord::try_from_slice(&frame.payload) {
                            let covering = propose_at
                                .get(&effect.propose_seq)
                                .is_some_and(|propose| propose.action_hash == effect.action_hash);
                            let admitting =
                                gates_for.get(&effect.propose_seq).is_some_and(|gates| {
                                    gates.iter().any(|(gate_seq, gate)| {
                                        *gate_seq == effect.gate_seq
                                            && gate.verdict == Verdict::Allow
                                            && *gate_seq < gseq
                                    })
                                });
                            if covering && admitting {
                                pending.entry(effect.payload_digest).or_default().push_back(
                                    AdmittedEffect {
                                        effect_log_seq: seq,
                                        propose_seq: effect.propose_seq,
                                        gate_seq: effect.gate_seq,
                                    },
                                );
                            }
                        }
                    }
                    _ => {}
                }
                continue;
            }
            if frame.kind != KIND_STORE_WRITE {
                continue;
            }
            let digest = hash32(&frame.payload);
            let admitted = pending.get_mut(&digest).and_then(VecDeque::pop_front);
            let Some(admitted) = admitted else {
                continue;
            };
            let Ok(op) = StoreOp::try_from_slice(&frame.payload) else {
                continue;
            };
            match op {
                StoreOp::UpsertNode { record } if record.id == id && origin.is_none() => {
                    origin = Some(RecordedOrigin {
                        frame_seq: seq,
                        frame_kind: frame.kind,
                        frame_hash: frame.frame_hash,
                        payload_blake3: frame.payload_blake3,
                        propose_frame_seq: propose_log.get(&admitted.propose_seq).copied(),
                        gate_frame_seq: gate_log.get(&admitted.gate_seq).copied(),
                        effect_frame_seq: Some(admitted.effect_log_seq),
                        record,
                        supersede_chain: Vec::new(),
                    });
                }
                StoreOp::SupersedeNode {
                    id: sid,
                    superseded_by,
                } => {
                    hops.push(SupersedeHop {
                        id: sid,
                        superseded_by,
                        frame_seq: seq,
                        frame_hash: frame.frame_hash,
                        recorded_as: "SupersedeNode",
                    });
                }
                StoreOp::SaveEdge { edge } if edge.link_type == EdgeKind::Supersedes.as_str() => {
                    hops.push(SupersedeHop {
                        id: edge.target_id,
                        superseded_by: edge.source_id,
                        frame_seq: seq,
                        frame_hash: frame.frame_hash,
                        recorded_as: "supersedes",
                    });
                }
                StoreOp::SaveEdges { edges } => {
                    for edge in edges {
                        if edge.link_type == EdgeKind::Supersedes.as_str() {
                            hops.push(SupersedeHop {
                                id: edge.target_id,
                                superseded_by: edge.source_id,
                                frame_seq: seq,
                                frame_hash: frame.frame_hash,
                                recorded_as: "supersedes",
                            });
                        }
                    }
                }
                _ => {}
            }
        }

        let Some(mut origin) = origin else {
            return Ok(None);
        };
        origin.supersede_chain = supersede_component(&hops, id);
        Ok(Some(origin))
    }

    /// Every node id and the effect seq that admitted it, in id order.
    pub fn origins(&self) -> Vec<(String, u64)> {
        self.origins
            .iter()
            .map(|(id, seq)| (id.clone(), *seq))
            .collect()
    }

    /// Fetch one node by id.
    pub fn get_node(&self, id: &str) -> Option<NodeRecord> {
        self.nodes.get(id).cloned()
    }

    /// All live (non-superseded) nodes in a scope, ordered by id.
    pub fn get_all_nodes_in_scope(&self, scope: &str) -> Vec<NodeRecord> {
        self.nodes
            .values()
            .filter(|r| r.scope == scope && r.is_live())
            .cloned()
            .collect()
    }

    /// Rewrite a node's creation time (admitted as a WRITE; no new review is
    /// folded for an existing card).
    pub fn set_created_at(&mut self, id: &str, created_at_ms: i64) -> Result<(), StoreError> {
        let mut record = self.require_node(id)?.clone();
        record.created_at_ms = created_at_ms;
        let context = self.context_for(&[id]);
        self.admit_write(StoreOp::UpsertNode { record }, action_kind::WRITE, context)?;
        Ok(())
    }

    /// Append one typed edge (vocabulary-validated; the source node must
    /// exist — targets may point at non-memory artifacts like file anchors).
    pub fn save_connection(&mut self, connection: &ConnectionRecord) -> Result<u64, StoreError> {
        if EdgeKind::parse(&connection.link_type).is_none() {
            return Err(StoreError::InvalidInput(format!(
                "link_type '{}' is not in the typed-edge vocabulary",
                connection.link_type
            )));
        }
        if connection.strength_milli < 0 {
            return Err(StoreError::InvalidInput(
                "strength_milli must be >= 0".into(),
            ));
        }
        self.require_node(&connection.source_id)?;
        let mut context = self.context_for(&[&connection.source_id]);
        if self.nodes.contains_key(&connection.target_id) {
            context.extend(self.context_for(&[&connection.target_id]));
        }
        context.sort_unstable();
        context.dedup();
        let (effect_seq, _) = self.admit_write(
            StoreOp::SaveEdge {
                edge: connection.clone(),
            },
            action_kind::WRITE,
            context,
        )?;
        Ok(effect_seq)
    }

    /// Append several typed edges as ONE admitted write: one gate decision,
    /// one effect and one data frame for the batch, instead of one of each
    /// per edge. Every edge is checked the way [`Self::save_connection`]
    /// checks one, before anything is proposed, so a batch lands whole or not
    /// at all. Returns the effect seq every edge of the batch cites
    /// ([`Self::effects_by_seq`] lists them).
    ///
    /// An empty batch is refused. A batch of one is written as a plain
    /// [`StoreOp::SaveEdge`], so a single edge reads the same in every build.
    pub fn save_connections(
        &mut self,
        connections: &[ConnectionRecord],
    ) -> Result<u64, StoreError> {
        match connections {
            [] => {
                return Err(StoreError::InvalidInput(
                    "an edge batch must hold at least one edge".into(),
                ));
            }
            [only] => return self.save_connection(only),
            _ => {}
        }
        let mut context: Vec<u64> = Vec::new();
        for connection in connections {
            if EdgeKind::parse(&connection.link_type).is_none() {
                return Err(StoreError::InvalidInput(format!(
                    "link_type '{}' is not in the typed-edge vocabulary",
                    connection.link_type
                )));
            }
            if connection.strength_milli < 0 {
                return Err(StoreError::InvalidInput(
                    "strength_milli must be >= 0".into(),
                ));
            }
            self.require_node(&connection.source_id)?;
            context.extend(self.context_for(&[&connection.source_id]));
            if self.nodes.contains_key(&connection.target_id) {
                context.extend(self.context_for(&[&connection.target_id]));
            }
        }
        context.sort_unstable();
        context.dedup();
        let (effect_seq, _) = self.admit_write(
            StoreOp::SaveEdges {
                edges: connections.to_vec(),
            },
            action_kind::WRITE,
            context,
        )?;
        Ok(effect_seq)
    }

    /// All edges touching a memory: outgoing first, then incoming.
    pub fn get_connections_for_memory(&self, memory_id: &str) -> Vec<ConnectionRecord> {
        self.get_edges_for(memory_id, EdgeDirection::Both, None)
    }

    /// Typed edge query in one or both directions, optionally filtered by kind.
    pub fn get_edges_for(
        &self,
        node_id: &str,
        direction: EdgeDirection,
        kind: Option<EdgeKind>,
    ) -> Vec<ConnectionRecord> {
        let matches_kind = |e: &ConnectionRecord| kind.is_none_or(|k| e.link_type == k.as_str());
        let mut out = Vec::new();
        if matches!(direction, EdgeDirection::Outgoing | EdgeDirection::Both)
            && let Some(idxs) = self.forward.get(node_id)
        {
            for &i in idxs {
                if let Some(edge) = self.edges.get(i)
                    && matches_kind(edge)
                {
                    out.push(edge.clone());
                }
            }
        }
        if matches!(direction, EdgeDirection::Incoming | EdgeDirection::Both)
            && let Some(idxs) = self.reverse.get(node_id)
        {
            for &i in idxs {
                if let Some(edge) = self.edges.get(i)
                    && matches_kind(edge)
                {
                    out.push(edge.clone());
                }
            }
        }
        out
    }

    /// Open a tool call. `edit` may retire a node only when its successor was
    /// admitted after this and before [`Self::end_tool_call`].
    pub fn begin_tool_call(&mut self) {
        self.tool_call_open = true;
        self.call_admitted.clear();
    }

    /// Close the tool call and drop the successor set.
    pub fn end_tool_call(&mut self) {
        self.tool_call_open = false;
        self.call_admitted.clear();
    }

    /// Mark `id` as superseded by `superseded_by`.
    ///
    /// Routed as a `RETIRE` with no rule id. The default policy holds it.
    pub fn supersede(&mut self, id: &str, superseded_by: &str) -> Result<(), StoreError> {
        self.admit_supersede(id, superseded_by, &AdmissionContext::default())
            .map(|_| ())
    }

    /// RETIRE `id` in favor of `superseded_by` when `ctx` carries a named rule.
    ///
    /// The default policy allows exactly `edit` (successor admitted in this
    /// tool call), `suppress`, `intentions`, and `purge` (`confirm` set).
    /// Every other RETIRE is held. An allowed RETIRE returns an `eff-`
    /// receipt naming the rule.
    pub fn retire(
        &mut self,
        id: &str,
        superseded_by: &str,
        ctx: &AdmissionContext,
    ) -> Result<RetireReceipt, StoreError> {
        let (seq, rule_id) = self.admit_supersede(id, superseded_by, ctx)?;
        Ok(RetireReceipt {
            receipt_id: effect_receipt_id(seq),
            rule_id,
            effect_seq: seq,
        })
    }

    /// Receipt for an allowed RETIRE, including one rebuilt by replay.
    pub fn retire_receipt(&self, effect_seq: u64) -> Option<RetireReceipt> {
        self.retire_rules
            .get(&effect_seq)
            .map(|rule| RetireReceipt {
                receipt_id: effect_receipt_id(effect_seq),
                rule_id: Some(*rule),
                effect_seq,
            })
    }

    fn admit_supersede(
        &mut self,
        id: &str,
        superseded_by: &str,
        ctx: &AdmissionContext,
    ) -> Result<(u64, Option<&'static str>), StoreError> {
        self.require_node(id)?;
        self.require_node(superseded_by)?;
        if id == superseded_by {
            return Err(StoreError::InvalidInput(
                "a node cannot supersede itself".into(),
            ));
        }
        if self.require_node(id)?.superseded_by.is_some() {
            return Err(StoreError::InvalidInput(format!(
                "node {id} is already superseded"
            )));
        }
        let successor_in_call = self.call_admitted.contains(superseded_by);
        let rule = named_retire_rule(ctx.rule_id.as_deref(), ctx.confirm, successor_in_call);
        let params = rule.map(rule_id_hash);
        let context = self.context_for(&[id, superseded_by]);
        let (effect_seq, _) = self.admit_write_with_params(
            StoreOp::SupersedeNode {
                id: id.to_string(),
                superseded_by: superseded_by.to_string(),
            },
            action_kind::RETIRE,
            context,
            params,
        )?;
        Ok((effect_seq, rule))
    }

    /// All (superseded, superseder) pairs, ordered by superseded id.
    pub fn supersession_pairs(&self) -> Vec<(String, String)> {
        self.nodes
            .iter()
            .filter_map(|(id, r)| r.superseded_by.clone().map(|by| (id.clone(), by)))
            .collect()
    }

    /// Fold an explicit FSRS review for a node (rating 1..=4).
    ///
    /// Returns the gate-space effect seq of the admitted review.
    /// `reviewed_at_ms` is the admission clock: unix epoch milliseconds.
    pub fn review(&mut self, id: &str, rating: u8) -> Result<u64, StoreError> {
        self.review_at(id, rating, Some(admission_now_ms()))
    }

    /// Same as [`Self::review`] with a caller-supplied clock.
    ///
    /// `None` is written as `borsh` option tag `0`, not an omitted field.
    /// Returns the gate-space effect seq of the admitted review.
    pub fn review_at(
        &mut self,
        id: &str,
        rating: u8,
        reviewed_at_ms: Option<i64>,
    ) -> Result<u64, StoreError> {
        self.require_node(id)?;
        if !(1..=4).contains(&rating) {
            return Err(StoreError::InvalidInput("rating must be 1..=4".into()));
        }
        let context = self.context_for(&[id]);
        let (effect_seq, _) = self.admit_write(
            StoreOp::ReviewNode {
                card_id: handle_of(id),
                rating,
                reviewed_at_ms,
            },
            action_kind::WRITE,
            context,
        )?;
        Ok(effect_seq)
    }

    /// Apply a backward-only, exact-entity salience adjustment atomically.
    /// Returns `None` if this pair already ran or quantized bounds leave the
    /// score unchanged. Reads and these no-ops append no gate/data frames.
    pub fn apply_backfill(
        &mut self,
        mut adjustment: BackfillAdjustment,
    ) -> Result<Option<BackfillReceipt>, StoreError> {
        if self
            .backfill_pairs
            .contains(&(adjustment.memory_id.clone(), adjustment.trigger_id.clone()))
        {
            return Ok(None);
        }
        if adjustment.new_stability_q <= 0 {
            return Err(StoreError::InvalidInput(
                "backfill stability must be positive Q32.32 days".into(),
            ));
        }
        let card_id = handle_of(&adjustment.memory_id);
        let old = self
            .card_state(&adjustment.memory_id)
            .ok_or_else(|| StoreError::NotFound(adjustment.memory_id.clone()))?
            .stability_q;
        adjustment.new_stability_q = bounded_stability(old, adjustment.new_stability_q);
        let prior = self
            .last_card_event_seq(card_id)
            .ok_or_else(|| StoreError::NotFound(adjustment.memory_id.clone()))?;
        self.validate_backfill_op(&adjustment, old, prior, None)?;
        if adjustment.new_stability_q == old {
            return Ok(None);
        }
        let context = self.context_for(&[&adjustment.memory_id, &adjustment.trigger_id]);
        self.admit_write(
            StoreOp::AdjustSalience {
                adjustment,
                old_stability_q: old,
                prior_card_event_seq: prior,
                undo_of: None,
            },
            action_kind::WRITE,
            context,
        )?;
        Ok(self
            .backfill_history
            .last()
            .map(|(receipt, _)| receipt.clone()))
    }

    /// Restore an adjustment's exact old score with a compensating admitted
    /// write. A later review or salience update conflicts even if it happened
    /// to leave the same score. Repeating an undo returns its existing receipt
    /// and appends nothing; an undo cannot itself be undone by this API.
    pub fn undo_backfill(
        &mut self,
        receipt_id: &str,
        timestamp_ms: i64,
    ) -> Result<BackfillReceipt, StoreError> {
        if let Some((receipt, _)) = self
            .backfill_history
            .iter()
            .find(|(receipt, _)| receipt.undo_of.as_deref() == Some(receipt_id))
        {
            return Ok(receipt.clone());
        }
        let (original, original_seq) = self
            .backfill_history
            .iter()
            .find(|(receipt, _)| receipt.receipt_id == receipt_id)
            .cloned()
            .ok_or_else(|| StoreError::NotFound(receipt_id.to_string()))?;
        if original.undo_of.is_some() {
            return Err(StoreError::InvalidInput(
                "cannot undo a backfill undo".into(),
            ));
        }
        let adjustment = BackfillAdjustment {
            memory_id: original.memory_id.clone(),
            trigger_id: original.trigger_id.clone(),
            shared_entity: original.shared_entity.clone(),
            reason: format!("Undo backfill {receipt_id}: restore the exact previous stability"),
            new_stability_q: original.old_stability_q,
            timestamp_ms,
        };
        self.validate_backfill_op(
            &adjustment,
            original.new_stability_q,
            original_seq,
            Some(receipt_id),
        )?;
        let context = self.context_for(&[&original.memory_id, &original.trigger_id]);
        self.admit_write(
            StoreOp::AdjustSalience {
                adjustment,
                old_stability_q: original.new_stability_q,
                prior_card_event_seq: original_seq,
                undo_of: Some(receipt_id.to_string()),
            },
            action_kind::WRITE,
            context,
        )?;
        self.backfill_history
            .last()
            .map(|(receipt, _)| receipt.clone())
            .ok_or_else(|| StoreError::Verify("admitted backfill undo has no receipt".into()))
    }

    /// Every admitted adjustment and undo, in log order. Reading this index
    /// appends nothing. The index is reconstructed on reopen and replay.
    pub fn backfill_receipts(&self) -> Vec<BackfillReceipt> {
        self.backfill_history
            .iter()
            .map(|(receipt, _)| receipt.clone())
            .collect()
    }

    fn last_card_event_seq(&self, card_id: u64) -> Option<u64> {
        self.last_card_event.get(&card_id).copied()
    }

    /// Called before admission and during replay, so a malformed admitted
    /// payload can never silently corrupt a card or its pair index.
    fn validate_backfill_op(
        &self,
        adjustment: &BackfillAdjustment,
        old: i64,
        prior: u64,
        undo_of: Option<&str>,
    ) -> Result<(), StoreError> {
        let invalid = |reason: &str| StoreError::InvalidInput(format!("backfill: {reason}"));
        if adjustment.reason.trim().is_empty() || adjustment.shared_entity.trim().is_empty() {
            return Err(invalid(
                "an exact shared entity and plain-language reason are required",
            ));
        }
        if adjustment.timestamp_ms < 0 || adjustment.new_stability_q <= 0 {
            return Err(invalid(
                "timestamp must be nonnegative and stability positive",
            ));
        }
        let target = self.require_node(&adjustment.memory_id)?;
        let trigger = self.require_node(&adjustment.trigger_id)?;
        if !target.is_live() {
            return Err(invalid("target memory is retired"));
        }
        if target.id == trigger.id || target.scope != trigger.scope {
            return Err(invalid("distinct memories in the same scope are required"));
        }
        let card_id = handle_of(&adjustment.memory_id);
        let card = self
            .card_state(&adjustment.memory_id)
            .ok_or_else(|| StoreError::NotFound(adjustment.memory_id.clone()))?;
        if card.stability_q != old || self.last_card_event_seq(card_id) != Some(prior) {
            return Err(invalid(
                "score changed after the referenced adjustment; no changes applied",
            ));
        }
        if old < strata::kernel::canonical::to_q32_32(strata::kernel::fsrs::S_MIN)
            || old > strata::kernel::canonical::to_q32_32(strata::kernel::fsrs::S_MAX)
        {
            return Err(invalid("current stability is outside kernel bounds"));
        }
        if let Some(original_id) = undo_of {
            let (original, seq) = self
                .backfill_history
                .iter()
                .find(|(receipt, _)| receipt.receipt_id == original_id)
                .ok_or_else(|| StoreError::NotFound(original_id.to_string()))?;
            if original.undo_of.is_some()
                || *seq != prior
                || original.memory_id != adjustment.memory_id
                || original.trigger_id != adjustment.trigger_id
                || original.shared_entity != adjustment.shared_entity
                || original.old_stability_q != adjustment.new_stability_q
                || original.new_stability_q != old
            {
                return Err(invalid(
                    "undo does not exactly restore its original adjustment",
                ));
            }
            if self
                .backfill_history
                .iter()
                .any(|(receipt, _)| receipt.undo_of.as_deref() == Some(original_id))
            {
                return Err(invalid("the adjustment was already undone"));
            }
            return Ok(());
        }
        if !trigger.is_live() || target.created_at_ms > trigger.created_at_ms {
            return Err(invalid(
                "trigger must be live and target cannot be newer than trigger",
            ));
        }
        if let (Some(target_writes), Some(trigger_writes)) =
            (self.upserts.get(&target.id), self.upserts.get(&trigger.id))
            && target_writes.first().map(|write| write.0)
                >= trigger_writes.first().map(|write| write.0)
        {
            return Err(invalid("target must precede trigger in the log"));
        }
        if !records_entity(target, &adjustment.shared_entity)
            || !records_entity(trigger, &adjustment.shared_entity)
        {
            return Err(invalid(
                "shared entity is not recorded exactly on both memories",
            ));
        }
        // An attribute belongs to its explicitly recorded person. A shared
        // restaurant, food or topic cannot transfer Maya's health/preferences
        // to Alex. Require the actual join to name that person as well.
        if trigger.tags.iter().any(|tag| {
            [
                "allergy:",
                "preference:",
                "health:",
                "condition:",
                "medication:",
                "diet:",
            ]
            .iter()
            .any(|prefix| tag.starts_with(prefix))
        }) && !adjustment.shared_entity.starts_with("person:")
        {
            return Err(invalid(
                "health and preference attributes require the same explicit person identity",
            ));
        }
        if self
            .backfill_pairs
            .contains(&(adjustment.memory_id.clone(), adjustment.trigger_id.clone()))
        {
            return Err(invalid("target/trigger pair was already applied"));
        }
        if bounded_stability(old, adjustment.new_stability_q) != adjustment.new_stability_q {
            return Err(invalid(
                "adjustment exceeds the 1.5/+365 cap or reciprocal floor",
            ));
        }
        Ok(())
    }

    /// Replace `id` with a successor, then retire `id` under rule `edit`.
    ///
    /// Lands `UpsertNode` then `SupersedeNode` inside one tool call. The
    /// successor is a new ingest (its own FSRS card). The predecessor's card
    /// and bytes stay on the retired node.
    ///
    /// A context that is not exactly rule `edit` returns [`StoreError::Held`]
    /// and writes nothing. An upsert cannot be rolled back, so a RETIRE that
    /// would hold must not be preceded by a live successor.
    pub fn edit(
        &mut self,
        id: &str,
        content: &str,
        ctx: &AdmissionContext,
    ) -> Result<(String, RetireReceipt), StoreError> {
        if content.trim().is_empty() {
            return Err(StoreError::InvalidInput("content must not be empty".into()));
        }
        let old = self.require_node(id)?.clone();
        if old.superseded_by.is_some() {
            return Err(StoreError::InvalidInput(format!(
                "node {id} is already superseded"
            )));
        }
        if named_retire_rule(ctx.rule_id.as_deref(), ctx.confirm, true) != Some(RULE_EDIT) {
            return Err(StoreError::Held {
                propose_seq: self.gate_log.gate_frame_count(),
            });
        }
        let prior_anchors = self.anchors_for(id);
        let fallback_source = old.source.clone().or_else(|| {
            self.strict_provenance.then(|| super::types::SourceKey {
                system: "system:edit".to_string(),
                project: old.scope.clone(),
                id: id.to_string(),
            })
        });
        let opened = !self.tool_call_open;
        if opened {
            self.begin_tool_call();
        }
        let result = (|| {
            let input = IngestInput {
                content: content.to_string(),
                source: fallback_source,
                source_updated_at_ms: old.source_updated_at_ms,
                node_type: old.node_type.clone(),
                tags: old.tags.clone(),
                created_at_ms: Some(old.created_at_ms),
                valid_from_ms: Some(old.valid_from_ms),
                valid_until_ms: Some(old.valid_until_ms),
            };
            let successor = self.ingest_in_scope(input, &old.scope)?;
            let receipt = self.retire(id, &successor, ctx)?;
            if !prior_anchors.is_empty() {
                let moved = prior_anchors
                    .into_iter()
                    .map(|anchor| AnchorRecord {
                        node_id: successor.clone(),
                        ..anchor
                    })
                    .collect();
                self.record_anchors(moved)?;
            }
            Ok((successor, receipt))
        })();
        if opened {
            self.end_tool_call();
        }
        result
    }

    // Review events in fold order (imported cards left out). The kernel
    // test replays these independently.

    /// Every node, intention and code-anchor effect proved from the log, in
    /// effect-seq order.
    ///
    /// The log read is strict: every segment's hash chain and every sealed
    /// segment's signed trailer is checked, and damage anywhere is an error
    /// rather than a shorter answer. Each effect must cite an Allow gate and
    /// a data frame with the same payload digest.
    pub fn prove_effects(&self) -> Result<Vec<EffectProof>, StoreError> {
        self.log.verify_tail()?;
        let frames = self.log.read_frames(1)?;
        let mut propose_at: HashMap<u64, Propose> = HashMap::new();
        let mut gates_for: HashMap<u64, Vec<(u64, GateRecord)>> = HashMap::new();
        let mut pending: HashMap<[u8; 32], VecDeque<(u64, Option<&'static str>)>> = HashMap::new();
        let mut handles: HashMap<u64, String> = HashMap::new();
        let mut proofs = Vec::new();
        let mut gate_seq_counter: u64 = 0;

        for frame in frames {
            if frame.payload_blake3 != strata::payload_blake3(frame.kind, &frame.payload) {
                return Err(StoreError::Verify(format!(
                    "frame {} payload blake3 does not match its bytes",
                    frame.seq
                )));
            }
            if let Some(kind) = RecordKind::from_u8(frame.kind) {
                let gseq = gate_seq_counter;
                gate_seq_counter += 1;
                match kind {
                    RecordKind::Propose => {
                        if let Ok(propose) = Propose::try_from_slice(&frame.payload) {
                            propose_at.insert(gseq, propose);
                        }
                    }
                    RecordKind::Gate => {
                        if let Ok(gate) = GateRecord::try_from_slice(&frame.payload) {
                            gates_for
                                .entry(gate.propose_seq)
                                .or_default()
                                .push((gseq, gate));
                        }
                    }
                    RecordKind::Effect => {
                        if let Ok(effect) = EffectRecord::try_from_slice(&frame.payload) {
                            let covering = propose_at
                                .get(&effect.propose_seq)
                                .is_some_and(|propose| propose.action_hash == effect.action_hash);
                            let allowed = gates_for.get(&effect.propose_seq).is_some_and(|gates| {
                                gates.iter().any(|(gate_seq, gate)| {
                                    *gate_seq == effect.gate_seq
                                        && gate.verdict == Verdict::Allow
                                        && *gate_seq < gseq
                                })
                            });
                            if covering && allowed && effect.action_hash == effect.payload_digest {
                                let rule = propose_at
                                    .get(&effect.propose_seq)
                                    .and_then(|propose| retire_rule_id(&propose.params_hash));
                                pending
                                    .entry(effect.payload_digest)
                                    .or_default()
                                    .push_back((gseq, rule));
                            }
                        }
                    }
                    _ => {}
                }
            } else if frame.kind == KIND_STORE_WRITE {
                let digest = hash32(&frame.payload);
                let Some((effect_seq, rule)) =
                    pending.get_mut(&digest).and_then(VecDeque::pop_front)
                else {
                    // Not an admitted write: an imported v3 node is still a
                    // card later reviews may name (promote/demote on it).
                    if let Some(node) = migration_node(&frame.payload) {
                        handles.insert(handle_of(&node.legacy_id), node.legacy_id);
                    }
                    continue;
                };
                let Some(op) = StoreOp::try_from_slice(&frame.payload).ok() else {
                    return Err(StoreError::Verify(format!(
                        "admitted frame {} is not a StoreOp",
                        frame.seq
                    )));
                };
                proofs.extend(effect_proofs_for_op(
                    &op,
                    effect_seq,
                    frame.seq,
                    digest,
                    rule,
                    &mut handles,
                )?);
            }
        }
        Ok(proofs)
    }

    /// The proved effect at `effect_seq`, if the log admits one.
    ///
    /// Answered from the effect index built when the log was replayed and
    /// extended by each admitted write, so the cost does not grow with the
    /// log. [`StrataStore::prove_effects`] is the full re-verifying scan.
    pub fn effect_by_seq(&self, effect_seq: u64) -> Result<Option<EffectProof>, StoreError> {
        self.effect_index.check()?;
        Ok(self
            .effect_index
            .by_seq
            .get(&effect_seq)
            .and_then(|&idx| self.effect_index.proofs.get(idx).cloned()))
    }

    /// Every proof that cites `effect_seq`, in the order the op lists them:
    /// one for a single write, one per row for a batch (intentions, anchors,
    /// edges). Empty when the log admits no such effect.
    ///
    /// Answered from the effect index, like [`StrataStore::effect_by_seq`].
    pub fn effects_by_seq(&self, effect_seq: u64) -> Result<Vec<EffectProof>, StoreError> {
        self.effect_index.check()?;
        let Some(&first) = self.effect_index.by_seq.get(&effect_seq) else {
            return Ok(Vec::new());
        };
        // The proofs of one op are pushed together, so they are adjacent.
        Ok(self
            .effect_index
            .proofs
            .get(first..)
            .unwrap_or(&[])
            .iter()
            .take_while(|proof| proof.effect_seq == effect_seq)
            .cloned()
            .collect())
    }

    /// The latest proved effect for `node_id` (a node or an intention id).
    ///
    /// Answered from the effect index, like [`StrataStore::effect_by_seq`].
    pub fn latest_effect(&self, node_id: &str) -> Result<Option<EffectProof>, StoreError> {
        self.effect_index.check()?;
        Ok(self
            .effect_index
            .latest
            .get(node_id)
            .and_then(|&idx| self.effect_index.proofs.get(idx).cloned()))
    }

    /// Every proved effect in log order (oldest first), each with the clock
    /// its op recorded (see [`op_clock_ms`]), borrowed from the effect index.
    ///
    /// Answered from the index like [`StrataStore::effect_by_seq`]: no log
    /// read, and `.rev()` walks newest first, so a caller that wants the
    /// latest few effects stops early.
    pub fn indexed_effects(
        &self,
    ) -> Result<impl DoubleEndedIterator<Item = (&EffectProof, Option<i64>)> + '_, StoreError> {
        self.effect_index.check()?;
        Ok(self
            .effect_index
            .proofs
            .iter()
            .zip(self.effect_index.clocks.iter().copied()))
    }

    /// Borrow one node record by id, without the clone [`Self::get_node`]
    /// makes.
    pub fn node_record(&self, id: &str) -> Option<&NodeRecord> {
        self.nodes.get(id)
    }

    /// Review clock recorded on the latest explicit review of `id`.
    pub fn reviewed_at_ms(&self, id: &str) -> Option<i64> {
        self.reviewed_at.get(&handle_of(id)).copied()
    }

    /// Current FSRS scheduling card for a node (derived state, cloned).
    pub fn card_state(&self, id: &str) -> Option<strata::kernel::fsrs::CardState> {
        self.fsrs.cards.get(&handle_of(id)).cloned()
    }

    /// Retrievability of a node at the log head clock — derived on read,
    /// never stored, and reads append nothing (v1).
    ///
    /// The clock is [`Self::head_clock_ms`]: the greatest `created_at_ms` or
    /// explicit review clock on this head. It is not the process wall clock,
    /// so an unchanged store returns the same value on a later day.
    ///
    /// An explicit review with `reviewed_at_ms` measures elapsed whole days
    /// from that timestamp; a card still at its ingest review measures from
    /// the node's creation time. Otherwise sequence distance from `last_seq`
    /// to the log head is used. A caller with its own frame passes that
    /// frame to [`Self::retrievability_at`].
    pub fn retrievability(&self, id: &str) -> Result<Option<f64>, StoreError> {
        self.retrievability_at(id, self.head_clock_ms())
    }

    /// [`Self::retrievability`] evaluated at `as_of_ms` instead of the head clock.
    pub fn retrievability_at(&self, id: &str, as_of_ms: i64) -> Result<Option<f64>, StoreError> {
        let handle = handle_of(id);
        let Some(card) = self.fsrs.cards.get(&handle) else {
            return Ok(None);
        };
        // A card still at its ingest review has no explicit review clock;
        // the node's recorded creation time stands in, so retention follows
        // elapsed time rather than log writes. A node with no recorded
        // creation time (0) keeps the sequence-distance fallback.
        let clock = self.reviewed_at.get(&handle).copied().or_else(|| {
            (card.review_count <= 1)
                .then(|| self.nodes.get(id).map(|record| record.created_at_ms))
                .flatten()
                .filter(|ms| *ms > 0)
        });
        if self.algo_version == strata::kernel::fsrs::ALGO_V4 {
            let current = match clock {
                Some(at) => card
                    .last_seq
                    .saturating_add(FsrsFold::elapsed_review_days(at, as_of_ms)),
                None => self.log.head().last_acked_seq,
            };
            let s_short_q = self.fsrs.short_stability_q.get(&handle).copied();
            return Ok(Some(FsrsFold::retrievability_v4(card, s_short_q, current)));
        }
        FsrsFold::retrievability_at_review(
            card,
            clock,
            as_of_ms,
            self.log.head().last_acked_seq,
            self.algo_version,
        )
        .map(Some)
        .map_err(|e| StoreError::Verify(e.to_string()))
    }

    /// Does the stored node read like a failure? (`None` if the id is
    /// unknown.) Compatible with vestige-core's marker heuristic.
    pub fn is_failure_memory(&self, id: &str) -> Option<bool> {
        self.nodes
            .get(id)
            .map(|r| crate::store::types::looks_like_failure(&r.content, &r.tags))
    }

    /// Never-composed pairs: live node pairs in a scope with NO edge between
    /// them in either direction, (a, b) ordered by id, up to `limit`.
    ///
    /// This is the store-side query behind the graph tool's
    /// `never_composed` fusion candidates.
    pub fn get_never_composed(&self, scope: &str, limit: usize) -> Vec<(String, String)> {
        if limit == 0 {
            return Vec::new();
        }
        let ids: Vec<&str> = self
            .nodes
            .values()
            .filter(|r| r.is_live() && r.scope == scope)
            .map(|r| r.id.as_str())
            .collect();
        let mut pairs = Vec::with_capacity(limit.min(ids.len()));
        let mut linked_to_a: HashSet<&str> = HashSet::new();
        'outer: for (i, &a) in ids.iter().enumerate() {
            linked_to_a.clear();
            if let Some(out) = self.forward.get(a) {
                for &idx in out {
                    if let Some(edge) = self.edges.get(idx) {
                        linked_to_a.insert(edge.target_id.as_str());
                    }
                }
            }
            if let Some(inc) = self.reverse.get(a) {
                for &idx in inc {
                    if let Some(edge) = self.edges.get(idx) {
                        linked_to_a.insert(edge.source_id.as_str());
                    }
                }
            }
            for &b in ids.iter().skip(i + 1) {
                if !linked_to_a.contains(b) {
                    pairs.push((a.to_string(), b.to_string()));
                    if pairs.len() >= limit {
                        break 'outer;
                    }
                }
            }
        }
        pairs
    }

    // ------------------------------------------------------------------
    // Checkpoints, verification, backup
    // ------------------------------------------------------------------

    /// Seal an FSRS checkpoint over the current fold and anchor its hash in
    /// `store.meta`. No-op (returns the existing head) when no new reviews
    /// landed since the last seal.
    pub fn seal_checkpoint(&mut self) -> Result<Checkpoint, StoreError> {
        let log_seq = self.fsrs.applied_seq;
        if let Some(last) = self.checkpoints.last()
            && log_seq <= last.log_seq
        {
            return Ok(*last);
        }
        let prev = self.checkpoints.last().map_or([0u8; 32], checkpoint_hash);
        let cp = Checkpoint::seal(self.algo_version, log_seq, prev, &self.fsrs);
        let payload = borsh_vec(&cp)?;
        // Stage a durable pending anchor before appending to the log so a crash
        // during the very first checkpoint (before `store.meta` exists) can recover
        // safely without relaxing fail-closed detection of a deleted `store.meta`.
        self.stage_pending_anchor(&cp)?;
        self.log
            .append_batch(vec![(KIND_STORE_CHECKPOINT, payload)])?;
        // Push immediately once durable in the append-only log so a transient anchor
        // write error cannot leave `self.checkpoints` stale and cause a duplicate `prev` on retry.
        self.checkpoints.push(cp);
        self.write_anchor(&cp)?;
        Ok(cp)
    }

    fn meta_path(&self) -> PathBuf {
        self.dir.join(META_NAME)
    }

    fn pending_meta_path(&self) -> PathBuf {
        self.dir.join(format!("{META_NAME}.pending"))
    }

    fn stage_pending_anchor(&self, cp: &Checkpoint) -> Result<(), StoreError> {
        let meta = StoreMeta {
            magic: *b"STRSTME1",
            head_checkpoint_hash: checkpoint_hash(cp),
            head_log_seq: cp.log_seq,
        };
        let bytes = borsh_vec(&meta)?;
        let tmp = self
            .dir
            .join(format!("{META_NAME}.pending.{}.tmp", std::process::id()));
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, self.pending_meta_path())?;
        sync_dir(&self.dir)?;
        Ok(())
    }

    fn write_anchor(&self, cp: &Checkpoint) -> Result<(), StoreError> {
        let meta = StoreMeta {
            magic: *b"STRSTME1",
            head_checkpoint_hash: checkpoint_hash(cp),
            head_log_seq: cp.log_seq,
        };
        let bytes = borsh_vec(&meta)?;
        let tmp = self
            .dir
            .join(format!("{META_NAME}.{}.tmp", std::process::id()));
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, self.meta_path())?;
        let _ = std::fs::remove_file(self.pending_meta_path());
        sync_dir(&self.dir)?;
        Ok(())
    }

    fn read_meta_from(path: &Path) -> Option<StoreMeta> {
        let bytes = std::fs::read(path).ok()?;
        let meta = StoreMeta::try_from_slice(&bytes).ok()?;
        (meta.magic == *b"STRSTME1").then_some(meta)
    }

    fn read_meta(&self) -> Option<StoreMeta> {
        Self::read_meta_from(&self.meta_path())
    }

    fn read_pending_meta(&self) -> Option<StoreMeta> {
        Self::read_meta_from(&self.pending_meta_path())
    }

    /// Crash-safe open recovery for the narrow window where `seal_checkpoint` durably
    /// appended one checkpoint frame to the log and crashed before renaming `store.meta`.
    /// Recovers when:
    /// 1) `store.meta` exists and matches `checkpoints[len - 2]` (1-behind), OR
    /// 2) This was the very first checkpoint (`checkpoints.len() == 1`, genesis prev hash)
    ///    and a matching `store.meta.pending` marker survived from `seal_checkpoint`.
    ///
    /// A deleted `store.meta` with no matching pending marker still fails closed.
    fn recover_and_verify_checkpoint_chain(&self) -> Result<(), StoreError> {
        if self.checkpoints.is_empty() && self.pending_meta_path().exists() {
            let _ = std::fs::remove_file(self.pending_meta_path());
        }
        let recoverable_head = match (self.checkpoints.last(), self.read_meta()) {
            (Some(head), Some(meta))
                if self.checkpoints.len() >= 2
                    && meta.head_log_seq != head.log_seq
                    && self
                        .checkpoints
                        .get(self.checkpoints.len() - 2)
                        .is_some_and(|prev| {
                            prev.log_seq == meta.head_log_seq
                                && checkpoint_hash(prev) == meta.head_checkpoint_hash
                        }) =>
            {
                Some(*head)
            }
            (Some(head), None)
                if self.checkpoints.len() == 1
                    && head.prev_checkpoint == [0u8; 32]
                    && self.read_pending_meta().is_some_and(|pending| {
                        pending.head_log_seq == head.log_seq
                            && pending.head_checkpoint_hash == checkpoint_hash(head)
                    }) =>
            {
                Some(*head)
            }
            _ => None,
        };
        if let Some(head) = recoverable_head {
            let events = self
                .review_events
                .iter()
                .filter(|(seq, _, _)| *seq <= head.log_seq)
                .copied();
            verify_with_head(&self.checkpoints, Some(checkpoint_hash(&head)), events)
                .map_err(StoreError::from)?;
            self.write_anchor(&head)?;
        }
        self.verify_checkpoint_chain()
    }

    /// Verify the checkpoint chain (and the folded roots it commits) with the
    /// strata-kernel verifier, anchored by `store.meta`. Runs on every open.
    /// A log that already has frames and no anchor file is an error.
    pub fn verify_checkpoint_chain(&self) -> Result<(), StoreError> {
        let anchor = match (self.checkpoints.last(), self.read_meta()) {
            (None, None) => return Ok(()),
            (None, Some(_)) => {
                return Err(StoreError::Verify(
                    "store.meta exists but the log carries no checkpoint".into(),
                ));
            }
            (Some(_), None) => {
                return Err(StoreError::Verify(
                    "store.meta is missing but the log has frames".into(),
                ));
            }
            (Some(head), Some(meta)) => {
                if meta.head_log_seq != head.log_seq {
                    return Err(StoreError::Verify(format!(
                        "anchor log_seq {} does not match head checkpoint log_seq {}",
                        meta.head_log_seq, head.log_seq
                    )));
                }
                Some(meta.head_checkpoint_hash)
            }
        };
        let last_log_seq = self.checkpoints.last().map_or(0, |head| head.log_seq);
        let events = self
            .review_events
            .iter()
            .filter(|(seq, _, _)| *seq <= last_log_seq)
            .copied();
        verify_with_head(&self.checkpoints, anchor, events).map_err(StoreError::from)
    }

    /// Back the store up: verify every segment, seal the active segment
    /// (signed trailer; a fresh active segment is rolled so the live store
    /// keeps appending), then copy the sealed segments plus `head.state`, the
    /// signing key, and the anchor file into `dest`. The copy opens as a
    /// store via [`StrataStore::open`].
    ///
    /// A log that fails verification is not backed up: the call fails before
    /// anything is sealed or copied.
    ///
    /// The copy is made and synced under a staging name and only then moved
    /// to `dest`, so a copy that fails, or a power loss during it, never
    /// leaves a short backup under the final name. The staging directory is
    /// removed on failure.
    ///
    /// `strata.lock` is deliberately NOT copied (it names this process).
    pub fn backup_to(&self, dest: impl AsRef<Path>) -> Result<(), StoreError> {
        let dest = dest.as_ref();
        self.log.verify_log()?;
        self.log.seal()?;
        // A new `dest` is staged beside it and renamed into place whole. An
        // existing directory is staged inside it (the same filesystem even
        // when `dest` is a mount point) and the files are moved in.
        let dest_is_new = match std::fs::metadata(dest) {
            Ok(_) => false,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => true,
            Err(err) => return Err(err.into()),
        };
        let staging = if dest_is_new {
            let name = dest.file_name().ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("backup destination {} has no name", dest.display()),
                )
            })?;
            let mut staged = std::ffi::OsString::from(".");
            staged.push(name);
            staged.push(format!(".partial-{}", std::process::id()));
            dest.with_file_name(staged)
        } else {
            dest.join(format!(".partial-{}", std::process::id()))
        };
        let published = self
            .stage_backup(&staging)
            .and_then(|()| publish_backup(&staging, dest, dest_is_new));
        if published.is_err() {
            let _ = std::fs::remove_dir_all(&staging);
        }
        Ok(published?)
    }

    /// Copy the log (minus its lock) and the anchor file into `staging`,
    /// syncing every file and both directories.
    fn stage_backup(&self, staging: &Path) -> std::io::Result<()> {
        // A leftover from an interrupted backup by a process with this pid.
        if std::fs::symlink_metadata(staging).is_ok() {
            std::fs::remove_dir_all(staging)?;
        }
        let staging_log = staging.join(LOG_DIR);
        create_private_dir_all(&staging_log)?;
        set_private_dir(staging)?;
        for entry in std::fs::read_dir(&self.log_dir)? {
            let path = entry?.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name == "strata.lock" {
                continue;
            }
            copy_private_file(&path, &staging_log.join(name))?;
        }
        if self.meta_path().exists() {
            copy_private_file(&self.meta_path(), &staging.join(META_NAME))?;
        }
        // Idempotency travels with the data: without its intent table a
        // restored backup would re-admit every already-intented write. It
        // is staged with the log, so it is published or dropped with it.
        let intent_index_path = self.dir.join(INTENT_INDEX_FILE);
        if intent_index_path.exists() {
            copy_private_file(&intent_index_path, &staging.join(INTENT_INDEX_FILE))?;
        }
        let intent_log_path = self.dir.join(INTENT_INDEX_LOG);
        if intent_log_path.exists() {
            copy_private_file(&intent_log_path, &staging.join(INTENT_INDEX_LOG))?;
        }
        sync_dir(&staging_log)?;
        sync_dir(staging)
    }

    // ------------------------------------------------------------------
    // Gate introspection + derived-state digest
    // ------------------------------------------------------------------

    /// Structural sweep over the gate log (orphan effects, dangling reads,
    /// duty-seq holes).
    pub fn sweep(&self) -> Vec<strata::gate::record::GapRecord> {
        GateRuntime::new(self.gate_log.clone(), self.policy.clone()).sweep()
    }

    /// Re-derive every recorded gate verdict under the currently pinned
    /// policy.
    pub fn rederive_verdicts(&self) -> Result<Vec<(u64, Verdict)>, StoreError> {
        GateRuntime::new(self.gate_log.clone(), self.policy.clone())
            .rederive_verdicts()
            .map_err(|e| StoreError::Gate(e.to_string()))
    }

    /// blake3 digest over the canonical projection of every derived map
    /// (nodes, origins, edges, FSRS state root, checkpoint hashes, orphan
    /// count, explicit review clocks, intentions, code anchors). Two stores
    /// replaying the same log produce the same digest.
    pub fn state_digest(&self) -> [u8; 32] {
        let digest = StateDigest {
            nodes: self.nodes.iter().map(|(k, v)| (k.as_str(), v)).collect(),
            origins: self.origins.iter().map(|(k, v)| (k.as_str(), *v)).collect(),
            edges: &self.edges,
            fsrs_root: strata::kernel::checkpoint::state_root(&self.fsrs),
            checkpoints: self.checkpoints.iter().map(checkpoint_hash).collect(),
            orphan_writes: self.orphan_writes,
            reviewed_at: {
                let mut v: Vec<(u64, i64)> =
                    self.reviewed_at.iter().map(|(k, v)| (*k, *v)).collect();
                v.sort_unstable_by_key(|&(k, _)| k);
                v
            },
            intentions: self
                .intentions
                .iter()
                .map(|(id, record)| (id.as_str(), record))
                .collect(),
            anchors: self.anchors.iter().collect(),
        };
        #[expect(
            clippy::expect_used,
            reason = "StateDigest is an internal borsh-derived struct; in-memory Vec encoding cannot fail"
        )]
        let bytes = borsh_vec(&digest).expect("state digest serialization is infallible");
        hash32(&bytes)
    }

    /// Re-read the log, refuse a broken frame, and fold a fresh copy of the
    /// derived maps. Does not append, truncate, or seal. The fold is the same
    /// `replay` live admits use, so intentions, review clocks, and imported
    /// frames stay in the digest.
    pub fn refold(&self) -> Result<Refold, StoreError> {
        self.log.verify_log()?;
        self.verify_segments()?;
        self.log.verify_tail()?;
        let frames = self.log.read_frames(1)?;
        let frame_count = frames.len() as u64;
        let gate_mismatches = gate_verdict_mismatches(self, &frames)?;
        let mut scratch = Self {
            dir: self.dir.clone(),
            log_dir: self.log_dir.clone(),
            log: self.log.clone(),
            gate_log: self.gate_log.clone(),
            policy: self.policy.clone(),
            nodes: BTreeMap::new(),
            origins: BTreeMap::new(),
            intentions: BTreeMap::new(),
            edges: Vec::new(),
            forward: HashMap::new(),
            reverse: HashMap::new(),
            fsrs: State::default(),
            review_events: Vec::new(),
            last_card_event: HashMap::new(),
            reviewed_at: HashMap::new(),
            checkpoints: Vec::new(),
            orphan_writes: 0,
            tool_call_open: false,
            call_admitted: HashSet::new(),
            retire_rules: HashMap::new(),
            upserts: BTreeMap::new(),
            anchors: AnchorIndex::default(),
            effect_index: EffectIndex::default(),
            node_canonical_index: HashMap::new(),
            // Replay cannot re-derive caller intent ids; the scratch copy
            // only needs the log-derived maps Refold reports.
            intent_index: HashMap::new(),
            intent_log_len: 0,
            echo_index: HashMap::new(),
            backfill_history: Vec::new(),
            backfill_pairs: HashSet::new(),
            mesh: mesh::MeshSide::default(),
            head_clock_ms_cache: 0,
            tag_index: HashMap::new(),
            algo_version: self.algo_version,
            strict_provenance: false,
        };
        scratch.replay_frames(frames)?;
        let mut retrievability = BTreeMap::new();
        for id in scratch.nodes.keys() {
            if let Some(score) = scratch.retrievability(id)? {
                retrievability.insert(id.clone(), score);
            }
        }
        let gaps = self.sweep().iter().map(gap_label).collect::<Vec<_>>();
        let mesh_digest = scratch.mesh_digest();
        Ok(Refold {
            frames: frame_count,
            state_digest: scratch.state_digest(),
            mesh_digest,
            nodes: scratch.nodes,
            origins: scratch.origins,
            retrievability,
            gate_mismatches,
            gaps,
        })
    }

    /// Strict read of every segment. A torn frame, blake3 miss, or broken
    /// chain is an error.
    fn verify_segments(&self) -> Result<(), StoreError> {
        let mut paths = Vec::new();
        for entry in std::fs::read_dir(&self.log_dir)? {
            let path = entry?.path();
            let hidden = path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with('.'));
            if !hidden && path.extension().and_then(|ext| ext.to_str()) == Some("seg") {
                paths.push(path);
            }
        }
        paths.sort();
        if paths.is_empty() {
            return Err(StoreError::Verify("log has no segments".into()));
        }
        let mut expected_prev = strata::GENESIS_PREV_SEGMENT_HASH;
        for (i, path) in paths.iter().enumerate() {
            let is_last = i + 1 == paths.len();
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("segment");
            let bytes = std::fs::read(path)?;
            let scanned = scan_segment(&bytes, name)?;
            if scanned.header.prev_segment_hash != expected_prev {
                return Err(StoreError::Verify(format!(
                    "{name}: segment chain link mismatch"
                )));
            }
            if !is_last && scanned.trailer.is_none() {
                return Err(StoreError::Verify(format!(
                    "{name}: sealed segment is missing its trailer"
                )));
            }
            if !is_last {
                expected_prev = hash32(&bytes);
            }
        }
        Ok(())
    }

    /// The pinned policy.
    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    /// The durable log handle.
    pub fn log(&self) -> &StrataLog {
        &self.log
    }

    /// Every node record, in id order (includes superseded).
    pub fn nodes(&self) -> Vec<NodeRecord> {
        self.nodes.values().cloned().collect()
    }

    /// Ids of nodes (native and imported) that satisfy `keep`, in id order.
    /// Borrows each record instead of cloning its content.
    pub fn node_ids_where(&self, keep: impl Fn(&NodeRecord) -> bool) -> Vec<String> {
        self.nodes
            .values()
            .filter(|record| keep(record))
            .map(|record| record.id.clone())
            .collect()
    }

    /// Every typed edge, in landing order.
    pub fn edges(&self) -> Vec<ConnectionRecord> {
        self.edges.clone()
    }

    /// The node registry, borrowed (zero-clone read path).
    pub fn node_map(&self) -> &BTreeMap<String, NodeRecord> {
        &self.nodes
    }

    /// Total stored node entries (live + superseded) in O(1) without cloning.
    pub fn total_node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Every edge in landing order, borrowed (zero-clone read path).
    pub fn edge_list(&self) -> &[ConnectionRecord] {
        &self.edges
    }

    /// Exact-tag lookup in O(1) returning live node ids in sorted id order.
    pub fn live_node_ids_with_tag(&self, tag: &str) -> Vec<String> {
        let Some(ids) = self.tag_index.get(tag) else {
            return Vec::new();
        };
        ids.iter()
            .filter(|id| self.nodes.get(id.as_str()).is_some_and(NodeRecord::is_live))
            .cloned()
            .collect()
    }

    /// Unique/bounded id-prefix lookup via `BTreeMap::range` in O(log N + K).
    pub fn live_node_ids_with_prefix(&self, prefix: &str, limit: usize) -> Vec<String> {
        if prefix.is_empty() || limit == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (id, record) in self.nodes.range::<str, _>((
            std::ops::Bound::Included(prefix),
            std::ops::Bound::Unbounded,
        )) {
            if !id.starts_with(prefix) {
                break;
            }
            if record.is_live() {
                out.push(id.clone());
                if out.len() >= limit {
                    break;
                }
            }
        }
        out
    }

    fn update_tag_index_for_upsert(&mut self, prev: Option<&NodeRecord>, next: &NodeRecord) {
        if let Some(old) = prev
            && old.is_live()
        {
            self.remove_node_from_tag_index(&old.id, &old.tags);
        }
        if next.is_live() {
            for tag in &next.tags {
                self.tag_index
                    .entry(tag.clone())
                    .or_default()
                    .insert(next.id.clone());
            }
        }
    }

    fn remove_node_from_tag_index(&mut self, id: &str, tags: &[String]) {
        for tag in tags {
            if let Some(set) = self.tag_index.get_mut(tag) {
                set.remove(id);
                if set.is_empty() {
                    self.tag_index.remove(tag);
                }
            }
        }
    }

    fn recompute_head_clock_ms(&mut self) {
        self.head_clock_ms_cache = self
            .nodes
            .values()
            .map(|record| record.created_at_ms)
            .chain(self.reviewed_at.values().copied())
            .max()
            .unwrap_or(0);
    }

    /// The latest clock the log records: the greatest node `created_at_ms`
    /// or explicit review clock. Derived from the log alone in O(1) time.
    pub fn head_clock_ms(&self) -> i64 {
        self.head_clock_ms_cache
    }

    /// Number of live nodes (any scope).
    pub fn node_count(&self) -> usize {
        self.nodes.values().filter(|r| r.is_live()).count()
    }

    /// Number of typed edges.
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Data frames ignored at replay (no admitting effect).
    pub fn orphan_write_count(&self) -> u64 {
        self.orphan_writes
    }

    /// Sealed checkpoints, in chain order.
    pub fn checkpoints(&self) -> &[Checkpoint] {
        &self.checkpoints
    }

    /// Card-fold events (reviews and imported v3 cards) retained for
    /// verification, in fold order.
    pub fn review_event_count(&self) -> usize {
        self.review_events.len()
    }

    /// Every admitted node upsert, oldest first.
    ///
    /// Rebuilt by replay. A compensating undo is itself an upsert (`write`
    /// restored, or `superseded_by = undo:<seq>` for a create), so the
    /// classification survives reopen without a new op kind.
    pub fn node_writes(&self) -> Vec<NodeWrite> {
        let mut out = Vec::new();
        for versions in self.upserts.values() {
            for (idx, (frame_seq, record)) in versions.iter().enumerate() {
                let (op_type, reverts_frame_seq) = classify_upsert(versions, idx);
                let status = if idx + 1 == versions.len() {
                    "applied"
                } else {
                    "reverted"
                };
                out.push(NodeWrite {
                    frame_seq: *frame_seq,
                    record: record.clone(),
                    op_type,
                    status,
                    reverts_frame_seq,
                });
            }
        }
        out.sort_by_key(|write| write.frame_seq);
        out
    }

    /// Append a compensating `UpsertNode` that reverses the admitted upsert at
    /// `frame_seq`.
    ///
    /// The target must be that node's latest upsert and must not itself be an
    /// undo. A later `SupersedeNode` (the map record diverges from the upsert
    /// history) is a conflict and appends nothing. The returned seq is the new
    /// data frame. The prior frames stay in the log.
    pub fn undo_node_write(&mut self, frame_seq: u64) -> Result<u64, StoreError> {
        let (id, idx) = self
            .upserts
            .iter()
            .find_map(|(id, versions)| {
                versions
                    .iter()
                    .position(|(seq, _)| *seq == frame_seq)
                    .map(|idx| (id.clone(), idx))
            })
            .ok_or_else(|| StoreError::NotFound(format!("operation op-{frame_seq:016x}")))?;
        let Some(versions) = self.upserts.get(&id).cloned() else {
            return Err(StoreError::NotFound(format!(
                "operation op-{frame_seq:016x}"
            )));
        };
        if idx + 1 != versions.len() {
            return Err(StoreError::InvalidInput(
                "undo conflicts with later memory changes; no changes applied".into(),
            ));
        }
        let (op_type, _) = classify_upsert(&versions, idx);
        if op_type == "undo" {
            return Err(StoreError::InvalidInput(
                "cannot undo an undo operation".into(),
            ));
        }
        let Some(history_tip) = versions.get(idx).map(|(_, record)| record.clone()) else {
            return Err(StoreError::NotFound(format!(
                "operation op-{frame_seq:016x}"
            )));
        };
        let current = self.require_node(&id)?.clone();
        if current != history_tip {
            return Err(StoreError::InvalidInput(
                "undo conflicts with later memory changes; no changes applied".into(),
            ));
        }
        if let Some((_, prior)) = idx.checked_sub(1).and_then(|prev| versions.get(prev)) {
            let record = prior.clone();
            let context = self.context_for(&[&id]);
            let (_effect_seq, data_seq) =
                self.admit_write(StoreOp::UpsertNode { record }, action_kind::WRITE, context)?;
            return Ok(data_seq);
        }
        // Undoing the first upsert of a node retires it. When that node was
        // the successor of an edit, the versions it retired come back live
        // and the code anchors that moved with the edit move back, so the
        // undo leaves the pre-edit memory rather than no memory at all.
        let restores: Vec<NodeRecord> = self
            .nodes
            .values()
            .filter(|node| node.superseded_by.as_deref() == Some(id.as_str()))
            .map(|node| {
                let mut restored = node.clone();
                restored.superseded_by = None;
                restored
            })
            .collect();
        let moved_anchors = self.anchors.rows_of(&id);
        let mut tomb = history_tip;
        tomb.superseded_by = Some(format!("undo:{frame_seq:016x}"));
        let context = self.context_for(&[&id]);
        let (_effect_seq, data_seq) = self.admit_write(
            StoreOp::UpsertNode { record: tomb },
            action_kind::WRITE,
            context,
        )?;
        for record in &restores {
            let context = self.context_for(&[&record.id]);
            self.admit_write(
                StoreOp::UpsertNode {
                    record: record.clone(),
                },
                action_kind::WRITE,
                context,
            )?;
        }
        if let Some(restored) = restores.first()
            && !moved_anchors.is_empty()
        {
            let rows = moved_anchors
                .into_iter()
                .map(|anchor| AnchorRecord {
                    node_id: restored.id.clone(),
                    ..anchor
                })
                .collect();
            self.record_anchors(rows)?;
        }
        Ok(data_seq)
    }
}

/// Marker prefix on `superseded_by` for an undo of a node's first upsert.
///
/// The node stays in the log and in the derived map, and [`NodeRecord::is_live`]
/// is false, so reads that honor liveness do not return it.
const UNDO_MARKER_PREFIX: &str = "undo:";

/// `superseded_by` marker on an imported memory that v3 had suppressed.
/// Like the undo marker it names no node; [`NodeRecord::is_live`] is false.
const IMPORTED_SUPPRESSED_MARKER: &str = "v3:suppressed";

/// One admitted `UpsertNode`, classified for the reversible operation log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeWrite {
    /// Log sequence of the data frame.
    pub frame_seq: u64,
    /// Record exactly as that frame admitted it.
    pub record: NodeRecord,
    /// `write` for a caller mutation, `undo` for a compensating record.
    pub op_type: &'static str,
    /// `applied` when this frame is the node's latest upsert, otherwise `reverted`.
    pub status: &'static str,
    /// Data-frame seq this undo reverses, when [`Self::op_type`] is `undo`.
    pub reverts_frame_seq: Option<u64>,
}

fn undo_marker(record: &NodeRecord) -> Option<u64> {
    let marker = record.superseded_by.as_deref()?;
    let rest = marker.strip_prefix(UNDO_MARKER_PREFIX)?;
    u64::from_str_radix(rest, 16).ok()
}

fn classify_upsert(versions: &[(u64, NodeRecord)], idx: usize) -> (&'static str, Option<u64>) {
    let Some((_, record)) = versions.get(idx) else {
        return ("write", None);
    };
    if let Some(seq) = undo_marker(record) {
        return ("undo", Some(seq));
    }
    let prev1 = idx.checked_sub(1).and_then(|at| versions.get(at));
    let prev2 = idx.checked_sub(2).and_then(|at| versions.get(at));
    // A compensating restore is an exact copy of the version before the one
    // it reverses. Caller edits that happen to land on an older body are
    // indistinguishable and treated as undo; the only writer of an exact
    // prior body today is `undo_node_write`.
    if let (Some((_, older)), Some((prev_seq, newer))) = (prev2, prev1)
        && record == older
        && record != newer
    {
        return ("undo", Some(*prev_seq));
    }
    // A version re-admitted unchanged after its retirement was undone: the
    // record matches the one before it exactly, which no caller edit yields.
    if let Some((_, newer)) = prev1
        && record == newer
    {
        return ("undo", None);
    }
    ("write", None)
}

/// Hops in the undirected supersession component of `id`, in log order.
fn supersede_component(hops: &[SupersedeHop], id: &str) -> Vec<SupersedeHop> {
    let mut adj: HashMap<&str, Vec<&str>> = HashMap::new();
    for hop in hops {
        adj.entry(hop.id.as_str())
            .or_default()
            .push(hop.superseded_by.as_str());
        adj.entry(hop.superseded_by.as_str())
            .or_default()
            .push(hop.id.as_str());
    }
    let mut visited: HashSet<&str> = HashSet::new();
    let mut queue = VecDeque::new();
    visited.insert(id);
    queue.push_back(id);
    while let Some(curr) = queue.pop_front() {
        if let Some(nbrs) = adj.get(curr) {
            for &nxt in nbrs {
                if visited.insert(nxt) {
                    queue.push_back(nxt);
                }
            }
        }
    }
    hops.iter()
        .filter(|hop| {
            visited.contains(hop.id.as_str()) && visited.contains(hop.superseded_by.as_str())
        })
        .cloned()
        .collect()
}

/// Fresh fold of one log. Receipt replay compares this to the live maps.
pub struct Refold {
    /// Frames the refold read.
    pub frames: u64,
    /// State digest of the refolded copy.
    pub state_digest: [u8; 32],
    /// Mesh digest of the refolded copy. Equal to the live mesh digest when
    /// the merged fold is a pure function of the recorded chains.
    pub mesh_digest: [u8; 32],
    /// Refolded node registry.
    pub nodes: BTreeMap<String, NodeRecord>,
    /// Refolded origin seq per node.
    pub origins: BTreeMap<String, u64>,
    /// FSRS retrievability per node in the refolded copy.
    pub retrievability: BTreeMap<String, f64>,
    /// Gate verdicts the refold could not re-derive.
    pub gate_mismatches: Vec<String>,
    /// Admission gaps the sweep found.
    pub gaps: Vec<String>,
}

struct ScannedSegment {
    header: strata::SegmentHeader,
    trailer: Option<strata::SegmentTrailer>,
}

fn scan_segment(bytes: &[u8], name: &str) -> Result<ScannedSegment, StoreError> {
    let Some(header_bytes) = bytes.get(..strata::HEADER_WIRE_SIZE) else {
        return Err(StoreError::Verify(format!(
            "{name}: segment header unreadable"
        )));
    };
    let header: strata::SegmentHeader = borsh::from_slice(header_bytes)
        .map_err(|_| StoreError::Verify(format!("{name}: segment header unreadable")))?;
    if header.magic != strata::SEGMENT_MAGIC || header.version != strata::SEGMENT_VERSION {
        return Err(StoreError::Verify(format!(
            "{name}: segment header unreadable"
        )));
    }
    let mut prev = strata::header_hash(&header);
    let mut off = strata::HEADER_WIRE_SIZE;
    let mut leaves = Vec::new();
    let mut frames = 0u64;
    loop {
        let rem = bytes.len() - off;
        if rem == 0 {
            return Ok(ScannedSegment {
                header,
                trailer: None,
            });
        }
        let tail = bytes.get(off..).unwrap_or(&[]);
        if rem == strata::TRAILER_WIRE_SIZE {
            // A 35-byte-payload frame is also 104 bytes; a frame that parses,
            // hashes and chains is a frame, as in strata's own recovery.
            let chained = match strata::parse_frame(tail) {
                Ok((frame, used))
                    if used <= rem
                        && frame.payload_blake3
                            == strata::payload_blake3(frame.kind, &frame.payload)
                        && frame.prev_frame_hash == prev =>
                {
                    Some((frame, used))
                }
                _ => None,
            };
            if let Some((frame, used)) = chained {
                prev = strata::frame_hash(&frame);
                leaves.push(frame.payload_blake3);
                frames += 1;
                off += used;
                continue;
            }
            let trailer: strata::SegmentTrailer = borsh::from_slice(tail).map_err(|_| {
                StoreError::Verify(format!("{name}: trailer-sized tail failed to parse"))
            })?;
            if trailer.frame_count != frames {
                return Err(StoreError::Verify(format!(
                    "{name}: trailer frame_count {} != scanned {frames}",
                    trailer.frame_count
                )));
            }
            if trailer.merkle_root != strata::merkle_root(&leaves) {
                return Err(StoreError::Verify(format!(
                    "{name}: trailer merkle root mismatch"
                )));
            }
            return Ok(ScannedSegment {
                header,
                trailer: Some(trailer),
            });
        }
        if rem < strata::FRAME_FIXED_WIRE_SIZE {
            return Err(StoreError::Verify(format!(
                "{name}: short frame header at offset {off}"
            )));
        }
        let (frame, used) = strata::parse_frame(tail).map_err(|e| {
            StoreError::Verify(format!("{name}: frame parse failed at offset {off}: {e}"))
        })?;
        if frame.payload_blake3 != strata::payload_blake3(frame.kind, &frame.payload) {
            return Err(StoreError::Verify(format!(
                "{name}: payload blake3 mismatch at offset {off}"
            )));
        }
        if frame.prev_frame_hash != prev {
            return Err(StoreError::Verify(format!(
                "{name}: frame chain link mismatch at offset {off}"
            )));
        }
        prev = strata::frame_hash(&frame);
        leaves.push(frame.payload_blake3);
        frames += 1;
        off += used;
    }
}

fn gate_verdict_mismatches(
    store: &StrataStore,
    frames: &[strata::FrameRecord],
) -> Result<Vec<String>, StoreError> {
    let recomputed = store.rederive_verdicts()?;
    let mut stored = Vec::new();
    let mut gate_seq = 0u64;
    for frame in frames {
        let Some(kind) = RecordKind::from_u8(frame.kind) else {
            continue;
        };
        let gseq = gate_seq;
        gate_seq += 1;
        if kind != RecordKind::Gate {
            continue;
        }
        let gate = GateRecord::try_from_slice(&frame.payload).map_err(|error| {
            StoreError::Verify(format!("malformed gate record at seq {gseq}: {error}"))
        })?;
        stored.push((gseq, gate.verdict));
    }
    let mut out = Vec::new();
    if stored.len() != recomputed.len() {
        out.push("gate:count".into());
    }
    for (left, right) in stored.iter().zip(recomputed.iter()) {
        if left != right {
            out.push(format!("gate:{}", left.0));
        }
    }
    Ok(out)
}

fn gap_label(gap: &strata::gate::record::GapRecord) -> String {
    use strata::gate::record::GapDetail;
    match &gap.detail {
        GapDetail::OrphanEffect { effect_seq, .. } => format!("gap:orphan_effect:{effect_seq}"),
        GapDetail::ReadNoReceipt { reader_seq, .. } => {
            format!("gap:read_no_receipt:{reader_seq}")
        }
        GapDetail::DutySeqGap {
            source,
            expected,
            found,
        } => format!("gap:duty_seq_gap:{source}:{expected}:{found}"),
    }
}
