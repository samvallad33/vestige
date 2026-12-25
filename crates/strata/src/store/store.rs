//! `StrataStore` — the STRATA-native memory store over [`strata::StrataLog`].

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::io::Write;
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
use crate::store::gate_log::{StagedGateLog, StrataEventLog};
use crate::store::op::{KIND_STORE_CHECKPOINT, KIND_STORE_WRITE, StoreOp};
use crate::store::types::{
    AnchorRecord, ConnectionRecord, EdgeDirection, EdgeKind, IngestInput, IntentionRecord,
    NodeRecord, VALID_FOREVER_MS,
};

#[path = "mesh.rs"]
pub(crate) mod mesh;

const LOG_DIR: &str = "log";
const META_NAME: &str = "store.meta";
const INTENT_INDEX_FILE: &str = "intent-index";
const INTENT_INDEX_LOG: &str = "intent-index.log";
const INTENT_LOG_CHECKSUM_LEN: usize = 16;
const MAX_INTENT_FRAME: usize = 64 * 1024;
const SIDE_FILES: [&str; 3] = [META_NAME, INTENT_INDEX_FILE, INTENT_INDEX_LOG];
const INGEST_RATING: u8 = 3;
const DEFAULT_NODE_TYPE: &str = "fact";
const RETIRE_RULE_DOMAIN: &[u8] = b"strata.retire.v1\0";
const MESH_GRANT_DOMAIN: &[u8] = b"strata.mesh.grant.v1\0";
const UNDO_MARKER_PREFIX: &str = "undo:";
const IMPORTED_SUPPRESSED_MARKER: &str = "v3:suppressed";

/// Named RETIRE rule: successor was admitted in this tool call.
pub const RULE_EDIT: &str = "edit";
/// Named RETIRE rule: suppression.
pub const RULE_SUPPRESS: &str = "suppress";
/// Named RETIRE rule: intention update.
pub const RULE_INTENTIONS: &str = "intentions";
/// Named RETIRE rule: purge (requires [`AdmissionContext::confirm`]).
pub const RULE_PURGE: &str = "purge";
/// Named GRANT rule requiring human-confirmed CLI admission.
pub const RULE_MESH_GRANT: &str = "mesh-grant";
/// Maximum live echo nodes kept per original memory.
pub const MAX_LIVE_ECHOES_PER_ORIGINAL: usize = 16;

const NAMED_RETIRE_RULES: [&str; 4] = [RULE_EDIT, RULE_SUPPRESS, RULE_INTENTIONS, RULE_PURGE];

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

fn publish_backup(staging: &Path, dest: &Path, dest_is_new: bool) -> std::io::Result<()> {
    if dest_is_new {
        std::fs::rename(staging, dest)?;
        return match dest.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => sync_dir(parent),
            _ => sync_dir(Path::new(".")),
        };
    }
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
    for side in SIDE_FILES {
        let staged_file = staging.join(side);
        if staged_file.exists() {
            std::fs::rename(&staged_file, dest.join(side))?;
        }
    }
    sync_dir(dest)?;
    let _ = std::fs::remove_dir_all(staging);
    Ok(())
}

#[derive(BorshSerialize, BorshDeserialize, Debug, Clone, PartialEq, Eq)]
pub(crate) struct IntentIndexEntry {
    pub(crate) node_id: String,
    pub(crate) effect_seq: u64,
    pub(crate) response_digest: String,
}

#[derive(BorshSerialize, BorshDeserialize, Debug, Clone, PartialEq, Eq)]
struct IntentLogRecord {
    scope: String,
    intent_id: String,
    node_id: String,
    effect_seq: u64,
    response_digest: String,
}

struct IntentDurable {
    index: HashMap<String, HashMap<String, IntentIndexEntry>>,
    log_len: u64,
}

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

fn load_intent_state(dir: &Path) -> Result<IntentDurable, StoreError> {
    let mut index: HashMap<String, HashMap<String, IntentIndexEntry>> = HashMap::new();
    for ((scope, intent_id), entry) in load_intent_index(dir)? {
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
        let Some(len_arr) = bytes
            .get(offset..offset + 4)
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
        else {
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
        let (Some(payload), Some(checksum)) = (
            bytes.get(offset + 4..offset + 4 + len),
            bytes.get(offset + 4 + len..offset + total),
        ) else {
            break;
        };
        if blake3::hash(payload)
            .as_bytes()
            .get(..INTENT_LOG_CHECKSUM_LEN)
            != Some(checksum)
        {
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
    if bytes.len() > offset {
        let file = std::fs::OpenOptions::new().write(true).open(&path)?;
        file.set_len(offset as u64)?;
        file.sync_all()?;
    }
    Ok(IntentDurable {
        index,
        log_len: offset as u64,
    })
}

fn append_intent_record(
    dir: &Path,
    valid_len: u64,
    record: &IntentLogRecord,
) -> Result<u64, StoreError> {
    let payload = borsh_vec(record)?;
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
    let valid_usize = usize::try_from(valid_len)
        .map_err(|_| StoreError::Verify("intent log prefix overflows usize".into()))?;
    let existing = match std::fs::read(&path) {
        Ok(bytes) => {
            if bytes.len() < valid_usize {
                return Err(StoreError::Verify(
                    "intent log is shorter than its last durable prefix".into(),
                ));
            }
            bytes
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if valid_len > 0 {
                return Err(StoreError::Verify(
                    "intent log disappeared after recording durable entries".into(),
                ));
            }
            Vec::new()
        }
        Err(err) => return Err(StoreError::Io(err)),
    };
    let prefix = existing.get(..valid_usize).unwrap_or(&[]);
    let tmp_path = dir.join(format!(
        "{INTENT_INDEX_LOG}.{}.{valid_len}.tmp",
        std::process::id()
    ));
    let mut options = std::fs::OpenOptions::new();
    options.create(true).truncate(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let written = (|| -> std::io::Result<()> {
        let mut tmp_file = options.open(&tmp_path)?;
        tmp_file.write_all(prefix)?;
        tmp_file.write_all(&frame)?;
        tmp_file.sync_all()?;
        drop(tmp_file);
        std::fs::rename(&tmp_path, &path)?;
        sync_dir(dir)
    })();
    if let Err(err) = written {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(StoreError::Io(err));
    }
    Ok(valid_len + frame.len() as u64)
}

#[derive(BorshSerialize, BorshDeserialize)]
struct StoreMeta {
    magic: [u8; 8],
    head_checkpoint_hash: [u8; 32],
    head_log_seq: u64,
}

/// Policy that admits `RETIRE` (supersede) as well as writes.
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

/// Caller authorization context for a RETIRE or mesh GRANT proposal.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AdmissionContext {
    /// Exact rule id: `edit`, `suppress`, `intentions`, `purge`, or `mesh-grant`.
    pub rule_id: Option<String>,
    /// Confirmation flag required for `purge`.
    pub confirm: bool,
    /// Human-confirmed CLI flag required for `mesh-grant`.
    pub human_confirmed: bool,
}

/// Receipt for an admitted RETIRE.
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

fn domain_hash(domain: &[u8], tag: &str) -> [u8; 32] {
    let mut body = Vec::with_capacity(domain.len() + tag.len());
    body.extend_from_slice(domain);
    body.extend_from_slice(tag.as_bytes());
    hash32(&body)
}

fn prefix8(hash: &[u8; 32]) -> [u8; 8] {
    let mut prefix = [0u8; 8];
    if let Some(s) = hash.get(..8) {
        prefix.copy_from_slice(s);
    }
    prefix
}

fn rule_id_hash(rule_id: &str) -> [u8; 32] {
    domain_hash(RETIRE_RULE_DOMAIN, rule_id)
}

fn rule_id_prefix(rule_id: &str) -> [u8; 8] {
    prefix8(&rule_id_hash(rule_id))
}

/// Rule id encoded in `params_hash`, or `None` when not one of the named retire rules.
pub fn retire_rule_id(params_hash: &[u8; 32]) -> Option<&'static str> {
    let prefix = params_hash.get(..8)?;
    NAMED_RETIRE_RULES
        .into_iter()
        .find(|id| prefix == rule_id_prefix(id))
}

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
    domain_hash(MESH_GRANT_DOMAIN, RULE_MESH_GRANT)
}

pub(crate) fn mesh_grant_params(ctx: &AdmissionContext) -> Option<[u8; 32]> {
    (ctx.human_confirmed && ctx.rule_id.as_deref() == Some(RULE_MESH_GRANT)).then(mesh_grant_hash)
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

/// Default pinned policy: four named RETIRE allows, hold other RETIRE/GRANTs, allow writes under blast-radius cap.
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
                match_params_hash_prefix: prefix8(&mesh_grant_hash()),
                max_blast_radius: u32::MAX,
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
                max_blast_radius: u32::MAX,
                forbid_forgotten_lessons: false,
                require_human: false,
                verdict: Verdict::Allow,
            },
        ],
    }
}

/// Classification of an admitted effect derived from the log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectAction {
    /// First upsert of a node (ingest).
    Create,
    /// Later upsert of an existing node.
    Rewrite,
    /// Successor admitted under the `edit` RETIRE rule.
    Edit,
    /// Explicit FSRS review (`rating` 1..=4).
    Review,
    /// Intention row inserted or replaced.
    Intention,
    /// Code anchor recorded or replaced.
    Anchor,
    /// Anchor verification verdict cached.
    AnchorVerdict,
    /// Typed edge admitted.
    Edge,
    /// Exact stability adjustment or compensating undo.
    Backfill,
    /// Remote writer granted under mesh-grant rule.
    Grant,
    /// Range of a granted chain admitted.
    Merge,
    /// Claim-slot contradiction recorded.
    Conflict,
    /// Claim asserted.
    Claim,
    /// Writer equivocation recorded.
    Equivocation,
    /// Peer presented a different mesh policy hash.
    PolicyMismatch,
    /// Segment index hint mismatch recorded.
    IndexMismatch,
    /// Data key destruction receipt.
    Tombstone,
    /// Peer range refused as a whole.
    DenyRange,
    /// New writer chain recorded fork genesis.
    Fork,
    /// Memory purged.
    Purge,
}

/// Proved effect linking an Allow gate, EFFECT frame, and matching `StoreOp` data frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectProof {
    /// Gate-space seq of the EFFECT record (`eff-` receipt id).
    pub effect_seq: u64,
    /// Log seq of the `STORE_WRITE` frame.
    pub data_seq: u64,
    /// Target entity id (node, intention, anchor, or writer did).
    pub node_id: String,
    /// Mutation action kind.
    pub action: EffectAction,
    /// BLAKE3 of the `StoreOp` payload (`EFFECT.payload_digest`).
    pub payload_digest: [u8; 32],
    /// Review rating when `action` is [`EffectAction::Review`].
    pub rating: Option<u8>,
    /// `(target_id, link_type)` when `action` is [`EffectAction::Edge`].
    pub edge: Option<(String, String)>,
}

/// Stable u64 card handle for a node id: first 8 bytes of `blake3(id)` LE.
pub fn handle_of(id: &str) -> u64 {
    u64::from_le_bytes(prefix8(blake3::hash(id.as_bytes()).as_bytes()))
}

pub(crate) fn hash32(bytes: &[u8]) -> [u8; 32] {
    *blake3::hash(bytes).as_bytes()
}

fn is_duplicate_echo(record: &NodeRecord) -> bool {
    record
        .source
        .as_ref()
        .is_some_and(|key| key.system == DUPLICATE_SOURCE)
}

#[derive(Clone, Debug)]
struct EchoSlot {
    id: String,
    content: String,
    tags: Vec<String>,
}

fn echo_original(content: &str) -> Option<&str> {
    let id = content.lines().next()?.strip_prefix("duplicate of ")?;
    (!id.is_empty() && !id.contains(char::is_whitespace)).then_some(id)
}

fn borsh_vec<T: BorshSerialize>(value: &T) -> Result<Vec<u8>, StoreError> {
    borsh::to_vec(value).map_err(|e| StoreError::Encode(e.to_string()))
}

fn admission_now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

#[derive(BorshSerialize)]
struct StateDigest<'a> {
    nodes: Vec<(&'a str, &'a NodeRecord)>,
    origins: Vec<(&'a str, u64)>,
    edges: &'a [ConnectionRecord],
    fsrs_root: [u8; 32],
    checkpoints: Vec<[u8; 32]>,
    orphan_writes: u64,
    reviewed_at: Vec<(u64, i64)>,
    intentions: Vec<(&'a str, &'a IntentionRecord)>,
    anchors: Vec<&'a AnchorRecord>,
}

pub(crate) fn decode_exact<T: BorshDeserialize + BorshSerialize>(payload: &[u8]) -> Option<T> {
    let value = T::try_from_slice(payload).ok()?;
    (borsh::to_vec(&value).ok()? == payload).then_some(value)
}

#[derive(Debug)]
pub(crate) enum WritePayload {
    StoreOp(StoreOp),
    ImportedNode(strata::migrate::NodeRecord),
    Neither,
}

#[derive(Debug)]
pub(crate) enum CheckpointPayload {
    Checkpoint(Checkpoint),
    ImportedEdge(strata::migrate::EdgeRecord),
    Neither,
}

pub(crate) fn migration_node(payload: &[u8]) -> Option<strata::migrate::NodeRecord> {
    decode_exact::<strata::migrate::NodeRecord>(payload)
        .filter(|node| node.record_version == strata::migrate::RECORD_VERSION)
}

pub(crate) fn migration_edge(payload: &[u8]) -> Option<strata::migrate::EdgeRecord> {
    decode_exact::<strata::migrate::EdgeRecord>(payload)
        .filter(|edge| edge.record_version == strata::migrate::RECORD_VERSION)
}

/// Shared gate-admission tracker across store replay, origin lookup, effect proof, and mesh fold.
#[derive(Clone, Default)]
pub(crate) struct GateAdmissionTracker {
    propose_at: HashMap<u64, Propose>,
    gates_for: HashMap<u64, Vec<(u64, GateRecord)>>,
    propose_log: HashMap<u64, u64>,
    gate_log: HashMap<u64, u64>,
    gate_seq: u64,
}

pub(crate) struct AdmittedGateEffect {
    pub(crate) effect_gate_seq: u64,
    pub(crate) effect_log_seq: u64,
    pub(crate) propose_log_seq: Option<u64>,
    pub(crate) gate_log_seq: Option<u64>,
    pub(crate) payload_digest: [u8; 32],
    pub(crate) retire_rule: Option<&'static str>,
    pub(crate) action_matches_digest: bool,
}

impl GateAdmissionTracker {
    pub(crate) fn observe(
        &mut self,
        kind: RecordKind,
        log_seq: u64,
        payload: &[u8],
    ) -> Option<AdmittedGateEffect> {
        let gseq = self.gate_seq;
        self.gate_seq += 1;
        match kind {
            RecordKind::Propose => {
                self.propose_log.insert(gseq, log_seq);
                if let Ok(p) = Propose::try_from_slice(payload) {
                    self.propose_at.insert(gseq, p);
                }
                None
            }
            RecordKind::Gate => {
                self.gate_log.insert(gseq, log_seq);
                match GateRecord::try_from_slice(payload) {
                    Ok(g) => {
                        self.gates_for
                            .entry(g.propose_seq)
                            .or_default()
                            .push((gseq, g));
                    }
                    Err(_) => {
                        return None;
                    }
                }
                None
            }
            RecordKind::Effect => {
                let Ok(effect) = EffectRecord::try_from_slice(payload) else {
                    return None;
                };
                let propose = self.propose_at.get(&effect.propose_seq)?;
                if propose.action_hash != effect.action_hash {
                    return None;
                }
                let allowed = self.gates_for.get(&effect.propose_seq).is_some_and(|gs| {
                    gs.iter()
                        .filter(|(gsq, _)| *gsq < gseq)
                        .max_by_key(|(gsq, _)| *gsq)
                        .is_some_and(|(gsq, g)| {
                            *gsq == effect.gate_seq && g.verdict == Verdict::Allow
                        })
                });
                allowed.then(|| AdmittedGateEffect {
                    effect_gate_seq: gseq,
                    effect_log_seq: log_seq,
                    propose_log_seq: self.propose_log.get(&effect.propose_seq).copied(),
                    gate_log_seq: self.gate_log.get(&effect.gate_seq).copied(),
                    payload_digest: effect.payload_digest,
                    retire_rule: retire_rule_id(&propose.params_hash),
                    action_matches_digest: effect.action_hash == effect.payload_digest,
                })
            }
            _ => None,
        }
    }
}

fn effect_proofs_for_op(
    op: &StoreOp,
    effect_seq: u64,
    data_seq: u64,
    digest: [u8; 32],
    rule: Option<&'static str>,
    handles: &mut HashMap<u64, String>,
) -> Result<Vec<EffectProof>, StoreError> {
    let mk = |node_id: String, action, rating, edge| EffectProof {
        effect_seq,
        data_seq,
        node_id,
        action,
        payload_digest: digest,
        rating,
        edge,
    };
    let single =
        |node_id: String, action, rating, edge| Ok(vec![mk(node_id, action, rating, edge)]);
    match op {
        StoreOp::UpsertNode { record } => {
            let handle = handle_of(&record.id);
            let action = if handles.insert(handle, record.id.clone()).is_some() {
                EffectAction::Rewrite
            } else {
                EffectAction::Create
            };
            single(record.id.clone(), action, None, None)
        }
        StoreOp::SupersedeNode { superseded_by, .. } if rule == Some(RULE_EDIT) => {
            single(superseded_by.clone(), EffectAction::Edit, None, None)
        }
        StoreOp::ReviewNode {
            card_id, rating, ..
        } => {
            let node_id = handles.get(card_id).cloned().ok_or_else(|| {
                StoreError::Verify(format!("review effect {effect_seq} names an unknown card"))
            })?;
            single(node_id, EffectAction::Review, Some(*rating), None)
        }
        StoreOp::AdjustSalience { adjustment, .. } => single(
            adjustment.memory_id.clone(),
            EffectAction::Backfill,
            None,
            None,
        ),
        StoreOp::UpsertIntentions { records } => Ok(records
            .iter()
            .map(|r| mk(r.id.clone(), EffectAction::Intention, None, None))
            .collect()),
        StoreOp::RecordAnchors { anchors } | StoreOp::ReplaceAnchors { anchors, .. } => Ok(anchors
            .iter()
            .map(|a| mk(a.id.clone(), EffectAction::Anchor, None, None))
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
        StoreOp::SaveEdges { edges } => Ok(edges
            .iter()
            .map(|e| {
                mk(
                    e.source_id.clone(),
                    EffectAction::Edge,
                    None,
                    Some((e.target_id.clone(), e.link_type.clone())),
                )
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

fn op_clock_ms(op: &StoreOp) -> Option<i64> {
    match op {
        StoreOp::UpsertNode { record } => Some(record.created_at_ms),
        StoreOp::SaveEdge { edge } => Some(edge.created_at_ms),
        StoreOp::SaveEdges { edges } => edges.first().map(|edge| edge.created_at_ms),
        StoreOp::ReviewNode { reviewed_at_ms, .. } => *reviewed_at_ms,
        StoreOp::RecordAnchorVerdict { checked_at_ms, .. } => Some(*checked_at_ms),
        StoreOp::AdjustSalience { adjustment, .. } => Some(adjustment.timestamp_ms),
        _ => None,
    }
}

#[derive(Default)]
struct EffectIndex {
    proofs: Vec<EffectProof>,
    clocks: Vec<Option<i64>>,
    by_seq: HashMap<u64, usize>,
    latest: HashMap<String, usize>,
    handles: HashMap<u64, String>,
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
        self.poisoned
            .as_ref()
            .map_or(Ok(()), |msg| Err(StoreError::Verify(msg.clone())))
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

/// The STRATA-native memory store.
pub struct StrataStore {
    dir: PathBuf,
    log_dir: PathBuf,
    log: StrataLog,
    gate_log: StrataEventLog,
    policy: Policy,
    nodes: BTreeMap<String, NodeRecord>,
    origins: BTreeMap<String, u64>,
    intentions: BTreeMap<String, IntentionRecord>,
    edges: Vec<ConnectionRecord>,
    forward: HashMap<String, Vec<usize>>,
    reverse: HashMap<String, Vec<usize>>,
    fsrs: State,
    review_events: Vec<(u64, [u8; 32], CardEvent)>,
    last_card_event: HashMap<u64, u64>,
    reviewed_at: HashMap<u64, i64>,
    checkpoints: Vec<Checkpoint>,
    orphan_writes: u64,
    tool_call_open: bool,
    call_admitted: HashSet<String>,
    retire_rules: HashMap<u64, &'static str>,
    upserts: BTreeMap<String, Vec<(u64, NodeRecord)>>,
    anchors: AnchorIndex,
    effect_index: EffectIndex,
    node_canonical_index: HashMap<String, HashMap<[u8; 32], String>>,
    intent_index: HashMap<String, HashMap<String, IntentIndexEntry>>,
    intent_log_len: u64,
    echo_index: HashMap<String, HashMap<String, Vec<EchoSlot>>>,
    backfill_history: Vec<(BackfillReceipt, u64)>,
    backfill_pairs: HashSet<(String, String)>,
    mesh: mesh::MeshSide,
    head_clock_ms_cache: i64,
    tag_index: HashMap<String, BTreeSet<String>>,
    algo_version: u32,
    strict_provenance: bool,
    replay_tracker: GateAdmissionTracker,
    replay_pending: HashMap<[u8; 32], VecDeque<u64>>,
    replay_imported_ids: HashMap<u64, String>,
    checkpoint_segments: Vec<(u64, u32)>,
    last_replayed_seq: u64,
}

struct StagedOpItem {
    op: StoreOp,
    action_kind_code: u8,
    context: Vec<u64>,
    params_hash: Option<[u8; 32]>,
    skip_live_validation: bool,
}

struct PlannedOp {
    op: StoreOp,
    action_hash: [u8; 32],
    effect_seq: u64,
    rule: Option<&'static str>,
    data_idx: usize,
    fresh_id: Option<String>,
}

impl StrataStore {
    fn empty_shell(
        dir: PathBuf,
        log_dir: PathBuf,
        log: StrataLog,
        gate_log: StrataEventLog,
        policy: Policy,
        algo_version: u32,
    ) -> Self {
        Self {
            dir,
            log_dir,
            log,
            gate_log,
            policy,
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
            intent_index: HashMap::new(),
            intent_log_len: 0,
            echo_index: HashMap::new(),
            backfill_history: Vec::new(),
            backfill_pairs: HashSet::new(),
            mesh: mesh::MeshSide::default(),
            head_clock_ms_cache: 0,
            tag_index: HashMap::new(),
            algo_version,
            strict_provenance: false,
            replay_tracker: GateAdmissionTracker::default(),
            replay_pending: HashMap::new(),
            replay_imported_ids: HashMap::new(),
            checkpoint_segments: Vec::new(),
            last_replayed_seq: 0,
        }
    }

    /// Active FSRS kernel algorithm version.
    pub fn algo_version(&self) -> u32 {
        self.algo_version
    }

    /// Enable strict store-boundary provenance and graph-referential enforcement on live writes.
    pub fn enable_strict_provenance(&mut self) {
        self.strict_provenance = true;
    }

    /// Whether strict store-boundary provenance enforcement is active.
    pub fn is_strict_provenance(&self) -> bool {
        self.strict_provenance
    }

    /// Open (or create) a store under `dir` with [`default_policy`].
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, StoreError> {
        Self::open_with_policy(dir, default_policy())
    }

    /// Open (or create) a store under `dir` with a caller-pinned policy.
    pub fn open_with_policy(dir: impl AsRef<Path>, policy: Policy) -> Result<Self, StoreError> {
        let dir = dir.as_ref();
        Self::open_log_with_policy(dir, mesh::active_log_dir(dir), policy)
    }

    /// Open a store whose log lives at `log_dir` while side metadata lives in `dir`.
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
        let intents = load_intent_state(&dir)?;
        let mut store = Self::empty_shell(dir, log_dir, log, gate_log, policy, ALGO_V4);
        store.intent_index = intents.index;
        store.intent_log_len = intents.log_len;
        store.replay_frames(frames)?;
        store.recover_and_verify_checkpoint_chain()?;
        Ok(store)
    }

    /// Refresh in-memory snapshot state from any new frames appended by sibling processes.
    pub fn refresh(&mut self) -> Result<u64, StoreError> {
        let delta = self
            .log
            .read_frames(self.last_replayed_seq.saturating_add(1))?;
        if !delta.is_empty() {
            self.gate_log.extend_from_frames(&delta);
            self.replay_frames(delta)?;
        }
        self.refresh_intent_state_if_changed()?;
        Ok(self.last_replayed_seq)
    }

    fn refresh_intent_state_if_changed(&mut self) -> Result<(), StoreError> {
        let disk_len = match std::fs::metadata(self.dir.join(INTENT_INDEX_LOG)) {
            Ok(meta) => meta.len(),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => 0,
            Err(err) => return Err(StoreError::Io(err)),
        };
        if disk_len != self.intent_log_len
            || (self.intent_index.is_empty() && self.dir.join(INTENT_INDEX_FILE).exists())
        {
            let intents = load_intent_state(&self.dir)?;
            self.intent_index = intents.index;
            self.intent_log_len = intents.log_len;
        }
        Ok(())
    }

    fn catch_up_locked(&mut self) -> Result<u64, StoreError> {
        let disk_total = self.log.sync_with_disk()?;
        if disk_total > self.last_replayed_seq {
            let delta = self
                .log
                .read_frames(self.last_replayed_seq.saturating_add(1))?;
            if !delta.is_empty() {
                self.gate_log.extend_from_frames(&delta);
                self.replay_frames(delta)?;
            }
        }
        self.refresh_intent_state_if_changed()?;
        Ok(self.last_replayed_seq)
    }

    pub(crate) fn begin_write_tx(&mut self) -> Result<crate::log::LogExclusiveGuard, StoreError> {
        self.log.ensure_writable()?;
        let already_locked = self.log.is_exclusively_locked();
        let guard = self.log.acquire_exclusive()?;
        if !already_locked {
            self.catch_up_locked()?;
        }
        Ok(guard)
    }

    fn replay_frames(&mut self, frames: Vec<strata::FrameRecord>) -> Result<(), StoreError> {
        let initial_open = self.last_replayed_seq == 0;
        let mut inferred_existing_algo: Option<u32> = None;

        for f in &frames {
            if f.kind == KIND_STORE_CHECKPOINT {
                if let CheckpointPayload::Checkpoint(cp) = classify_checkpoint_payload(&f.payload) {
                    self.checkpoint_segments.push((cp.log_seq, cp.algo_version));
                    inferred_existing_algo = Some(cp.algo_version);
                }
            } else if initial_open && f.kind == KIND_STORE_WRITE {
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
            } else if initial_open
                && (f.kind == strata::migrate::records::KIND_FSRS_REVIEW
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
            if frame.seq <= self.last_replayed_seq {
                continue;
            }
            self.algo_version = self
                .checkpoint_segments
                .iter()
                .find(|(cp_seq, _)| *cp_seq >= frame.seq)
                .map_or(default_tail_algo, |(_, ver)| *ver);
            let seq = frame.seq;
            if let Some(kind) = RecordKind::from_u8(frame.kind) {
                if let Some(adm) = self.replay_tracker.observe(kind, seq, &frame.payload) {
                    if let Some(rule) = adm.retire_rule {
                        self.retire_rules.insert(adm.effect_gate_seq, rule);
                    }
                    self.replay_pending
                        .entry(adm.payload_digest)
                        .or_default()
                        .push_back(adm.effect_gate_seq);
                }
            } else if frame.kind == KIND_STORE_WRITE {
                match classify_write_payload(&frame.payload) {
                    WritePayload::StoreOp(op) => {
                        let digest = hash32(&frame.payload);
                        if let Some(gseq) = self
                            .replay_pending
                            .get_mut(&digest)
                            .and_then(VecDeque::pop_front)
                        {
                            self.apply_op(&op, gseq, seq)?;
                            let rule = self.retire_rules.get(&gseq).copied();
                            self.effect_index.record(&op, gseq, seq, digest, rule);
                        } else {
                            self.orphan_writes += 1;
                        }
                    }
                    WritePayload::ImportedNode(node) => {
                        self.replay_imported_ids
                            .insert(node.kernel_id, node.legacy_id.clone());
                        self.effect_index.note_imported(&node.legacy_id);
                        self.apply_imported_node(&node);
                    }
                    WritePayload::Neither => self.orphan_writes += 1,
                }
            } else if frame.kind == KIND_STORE_CHECKPOINT {
                match classify_checkpoint_payload(&frame.payload) {
                    CheckpointPayload::Checkpoint(cp) => self.checkpoints.push(cp),
                    CheckpointPayload::ImportedEdge(edge) => self.apply_imported_edge(&edge),
                    CheckpointPayload::Neither => {}
                }
            } else if frame.kind == strata::migrate::records::KIND_SUPERSESSION {
                if let Ok(link) = strata::migrate::records::decode_supersession(&frame.payload) {
                    self.apply_imported_supersession(&link);
                }
            } else if frame.kind == strata::migrate::records::KIND_FSRS_REVIEW {
                let imported_snapshot = self.replay_imported_ids.clone();
                self.apply_imported_review(&frame.payload, seq, &imported_snapshot)?;
            } else if frame.kind == strata::migrate::records::KIND_FSRS_STATE
                && let Ok(record) = strata::migrate::records::decode_fsrs_state(&frame.payload)
            {
                self.apply_imported_fsrs_state(&record, seq)?;
            }
            self.last_replayed_seq = seq;
        }
        Ok(())
    }

    fn update_reviewed_clock(&mut self, card_id: u64, reviewed_at_ms: Option<i64>) {
        match reviewed_at_ms {
            Some(ms) => {
                let prev = self.reviewed_at.insert(card_id, ms);
                if ms > self.head_clock_ms_cache {
                    self.head_clock_ms_cache = ms;
                } else if prev == Some(self.head_clock_ms_cache) && ms < self.head_clock_ms_cache {
                    self.recompute_head_clock_ms();
                }
            }
            None => {
                if self.reviewed_at.remove(&card_id) == Some(self.head_clock_ms_cache) {
                    self.recompute_head_clock_ms();
                }
            }
        }
    }

    fn retire_node_in_registry(&mut self, id: &str, superseded_by: String) {
        let removed_tags = self.nodes.get_mut(id).and_then(|record| {
            let was_live = record.is_live();
            record.superseded_by = Some(superseded_by);
            was_live.then(|| record.tags.clone())
        });
        if let Some(tags) = removed_tags {
            self.remove_node_from_tag_index(id, &tags);
        }
    }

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
                    if !is_duplicate_echo(record) {
                        let chash = canonical_hash(&record.content);
                        let held_by_live = self
                            .node_canonical_index
                            .get(&record.scope)
                            .and_then(|by_hash| by_hash.get(&chash))
                            .and_then(|id| self.nodes.get(id))
                            .is_some_and(NodeRecord::is_live);
                        if !held_by_live {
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
                self.retire_node_in_registry(id, superseded_by.clone());
            }
            StoreOp::ReviewNode {
                card_id,
                rating,
                reviewed_at_ms,
            } => {
                self.fold_review(*card_id, *rating, self.algo_version, frame_seq)?;
                self.update_reviewed_clock(*card_id, *reviewed_at_ms);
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

    fn apply_imported_node(&mut self, node: &strata::migrate::NodeRecord) {
        let legacy = |column: &str| {
            let qualified = format!("knowledge_nodes.{column}");
            node.legacy
                .iter()
                .find(|(key, _)| *key == qualified)
                .map(|(_, value)| value.as_str())
        };
        let scope = legacy("scope")
            .map(str::trim)
            .filter(|scope| !scope.is_empty() && *scope != "NULL")
            .unwrap_or("user")
            .to_string();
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
        let prev = self.nodes.insert(record.id.clone(), record.clone());
        self.update_tag_index_for_upsert(prev.as_ref(), &record);
        if created_ms > self.head_clock_ms_cache {
            self.head_clock_ms_cache = created_ms;
        }
    }

    fn apply_imported_supersession(&mut self, link: &strata::migrate::records::SupersessionRecord) {
        if self.nodes.contains_key(&link.superseded_by_legacy_id) {
            self.retire_node_in_registry(
                &link.superseded_legacy_id,
                link.superseded_by_legacy_id.clone(),
            );
        }
    }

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
        self.index_edge(&ConnectionRecord {
            source_id: edge.source_legacy_id.clone(),
            target_id: edge.target_legacy_id.clone(),
            strength_milli,
            link_type: edge.link_type.clone(),
            meta_sha: None,
            created_at_ms: edge.created_ms,
            activation_count: i64::from(edge.activation_count),
        });
    }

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
        self.update_reviewed_clock(handle, reviewed_at_ms);
        Ok(())
    }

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

    fn admit_write(
        &mut self,
        op: StoreOp,
        action_kind_code: u8,
        context: Vec<u64>,
    ) -> Result<(u64, u64), StoreError> {
        self.admit_write_with_params(op, action_kind_code, context, None)
    }

    pub(crate) fn admit_write_with_params(
        &mut self,
        op: StoreOp,
        action_kind_code: u8,
        context: Vec<u64>,
        params_hash: Option<[u8; 32]>,
    ) -> Result<(u64, u64), StoreError> {
        let results = self.admit_ops_atomic(vec![StagedOpItem {
            op,
            action_kind_code,
            context,
            params_hash,
            skip_live_validation: false,
        }])?;
        results
            .into_iter()
            .next()
            .ok_or_else(|| StoreError::Verify("atomic batch returned no op ack".into()))
    }

    fn record_gate_only_wal(
        &mut self,
        gate_events: Vec<strata::gate::record::GateEvent>,
        acks: &[strata::SeqAck],
    ) {
        for (ev, ack) in gate_events.iter().zip(acks.iter()) {
            let _ = self.replay_tracker.observe(ev.kind, ack.seq, &ev.payload);
        }
        self.gate_log.push_committed_events(gate_events);
        if let Some(last) = acks.last() {
            self.last_replayed_seq = self.last_replayed_seq.max(last.seq);
        }
    }

    /// Plant a canary record in the durable gate log, returning its gate-space sequence number.
    pub fn plant_canary(&mut self, canary_id: u64) -> Result<u64, StoreError> {
        let _tx = self.begin_write_tx()?;
        let staged = StagedGateLog::new(self.gate_log.clone());
        let mut runtime = GateRuntime::new(staged, self.policy.clone());
        let ack = runtime.commit_canary(canary_id);
        let (gate_events, wal_frames) = runtime.into_inner().into_parts();
        let wal_acks = self.log.append_batch(wal_frames)?;
        self.record_gate_only_wal(gate_events, &wal_acks);
        Ok(ack.seq)
    }

    /// Acknowledge active canary alerts (`Some(canary_id)` for a single canary, or `None` for all),
    /// returning the `AlertAck` gate-space sequence number.
    pub fn acknowledge_canary_alerts(&mut self, canary_id: Option<u64>) -> Result<u64, StoreError> {
        let _tx = self.begin_write_tx()?;
        let staged = StagedGateLog::new(self.gate_log.clone());
        let mut runtime = GateRuntime::new(staged, self.policy.clone());
        let ack = runtime.acknowledge_canary_alerts(canary_id);
        let (gate_events, wal_frames) = runtime.into_inner().into_parts();
        let wal_acks = self.log.append_batch(wal_frames)?;
        self.record_gate_only_wal(gate_events, &wal_acks);
        Ok(ack.seq)
    }

    fn admit_ops_atomic(
        &mut self,
        items: Vec<StagedOpItem>,
    ) -> Result<Vec<(u64, u64)>, StoreError> {
        let _tx = self.begin_write_tx()?;
        for item in &items {
            if !item.skip_live_validation {
                self.validate_live_op(&item.op)?;
            }
        }
        let mut staged = StagedGateLog::new(self.gate_log.clone());
        let mut planned: Vec<PlannedOp> = Vec::with_capacity(items.len());

        for item in items {
            let fresh_id = match &item.op {
                StoreOp::UpsertNode { record }
                    if self.tool_call_open && !self.nodes.contains_key(&record.id) =>
                {
                    Some(record.id.clone())
                }
                _ => None,
            };
            let op_bytes = borsh_vec(&item.op)?;
            let action_hash = hash32(&op_bytes);
            let params_hash = item.params_hash.unwrap_or(action_hash);

            let mut runtime = GateRuntime::new(staged, self.policy.clone());
            let propose = Propose {
                action_hash,
                action_kind: item.action_kind_code,
                params_hash,
                context: item.context,
            };
            let propose_ack = runtime.commit_propose(propose);
            let gate_ack = runtime
                .commit_gate(propose_ack.seq)
                .map_err(|e| StoreError::Gate(e.to_string()))?;
            let Some((_, verdict)) = runtime.latest_gate(propose_ack.seq) else {
                return Err(StoreError::Gate(
                    "commit_gate did not record a gate verdict".into(),
                ));
            };
            match verdict {
                Verdict::Allow => {}
                Verdict::Deny => {
                    if planned.is_empty() {
                        let (gate_events, wal_frames) = runtime.into_inner().into_parts();
                        let wal_acks = self.log.append_batch(wal_frames)?;
                        self.record_gate_only_wal(gate_events, &wal_acks);
                    }
                    return Err(StoreError::Denied {
                        propose_seq: propose_ack.seq,
                    });
                }
                Verdict::Hold => {
                    if planned.is_empty() {
                        let (gate_events, wal_frames) = runtime.into_inner().into_parts();
                        let wal_acks = self.log.append_batch(wal_frames)?;
                        self.record_gate_only_wal(gate_events, &wal_acks);
                    }
                    return Err(StoreError::Held {
                        propose_seq: propose_ack.seq,
                    });
                }
            }

            let effect = EffectRecord {
                propose_seq: propose_ack.seq,
                gate_seq: gate_ack.seq,
                action_hash,
                payload_digest: action_hash,
            };
            let effect_ack: SeqAck = runtime
                .commit_effect(effect)
                .map_err(|r| StoreError::Rejected(r.to_string()))?;
            staged = runtime.into_inner();
            let data_idx = staged.push_store_frame(KIND_STORE_WRITE, op_bytes);
            let rule = retire_rule_id(&params_hash);
            planned.push(PlannedOp {
                op: item.op,
                action_hash,
                effect_seq: effect_ack.seq,
                rule,
                data_idx,
                fresh_id,
            });
        }

        let (gate_events, wal_frames) = staged.into_parts();
        let acks = self.log.append_batch(wal_frames)?;
        let mut gate_iter = gate_events.iter();
        let mut plan_cursor = 0usize;
        for (idx, ack) in acks.iter().enumerate() {
            if planned.get(plan_cursor).is_some_and(|p| p.data_idx == idx) {
                plan_cursor += 1;
            } else if let Some(ev) = gate_iter.next() {
                let _ = self.replay_tracker.observe(ev.kind, ack.seq, &ev.payload);
            }
        }
        self.gate_log.push_committed_events(gate_events);
        if let Some(last) = acks.last() {
            self.last_replayed_seq = self.last_replayed_seq.max(last.seq);
        }

        let mut out = Vec::with_capacity(planned.len());
        for PlannedOp {
            op,
            action_hash,
            effect_seq,
            rule,
            data_idx,
            fresh_id,
        } in planned
        {
            let data_seq = acks.get(data_idx).map(|ack| ack.seq).ok_or_else(|| {
                StoreError::Verify("append_batch returned no ack for the data frame".into())
            })?;
            if let Some(r) = rule {
                self.retire_rules.insert(effect_seq, r);
            }
            self.apply_op(&op, effect_seq, data_seq)?;
            self.effect_index
                .record(&op, effect_seq, data_seq, action_hash, rule);
            if let Some(id) = fresh_id {
                self.call_admitted.insert(id);
            }
            out.push((effect_seq, data_seq));
        }
        Ok(out)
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
                if records
                    .iter()
                    .any(|rec| rec.id.trim().is_empty() || rec.content.trim().is_empty())
                {
                    return Err(StoreError::InvalidInput(
                        "intention id and content must not be empty".into(),
                    ));
                }
                Ok(())
            }
            StoreOp::RecordAnchors { anchors } | StoreOp::ReplaceAnchors { anchors, .. } => {
                self.validate_anchor_records(anchors, true)
            }
            StoreOp::RecordAnchorVerdict { status, .. } => {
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
        if !(0..=1000).contains(&connection.strength_milli) {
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
            let Some(next) = self
                .nodes
                .get(cursor)
                .and_then(|node| node.superseded_by.as_deref())
            else {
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

    /// Ingest a memory into the default scope (`""`), returning its id.
    pub fn ingest(&mut self, input: IngestInput) -> Result<String, StoreError> {
        self.ingest_in_scope(input, "")
    }

    /// Ingest a memory into a named scope, returning its deterministic id.
    pub fn ingest_in_scope(
        &mut self,
        input: IngestInput,
        scope: &str,
    ) -> Result<String, StoreError> {
        self.ingest_in_scope_with_receipt(input, scope)
            .map(|(id, _)| id)
    }

    /// Ingest a memory into `scope`, returning `(id, admitting_effect_seq)`.
    pub fn ingest_in_scope_with_receipt(
        &mut self,
        input: IngestInput,
        scope: &str,
    ) -> Result<(String, u64), StoreError> {
        if input.content.trim().is_empty() {
            return Err(StoreError::InvalidInput("content must not be empty".into()));
        }
        let _tx = self.begin_write_tx()?;
        let id = format!("mem-{:016x}", self.log.head().next_seq);
        let created_at_ms = input.created_at_ms.unwrap_or(0);
        let mut tags = input.tags;
        tags.sort_unstable();
        tags.dedup();
        let source = match input.source {
            Some(sk) => Some(sk),
            None if self.strict_provenance => Some(crate::store::types::SourceKey {
                system: "strata:first-party".to_string(),
                project: scope.to_string(),
                id: id.clone(),
            }),
            None => None,
        };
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
            source,
            source_updated_at_ms: input.source_updated_at_ms,
        };
        let (effect_seq, _) = self.admit_write(
            StoreOp::UpsertNode { record },
            action_kind::WRITE,
            Vec::new(),
        )?;
        Ok((id, effect_seq))
    }

    /// First live regular node ingested in `scope` whose canonical content hash equals `hash`.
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

    /// Recorded first write `(node_id, effect_seq, response_digest)` for `(scope, intent_id)`.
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

    /// Record `(scope, intent_id) -> (node_id, effect_seq, response_digest)` (first write wins).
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
        let _tx = self.begin_write_tx()?;
        if self
            .intent_index
            .get(scope)
            .is_some_and(|by_id| by_id.contains_key(intent_id))
        {
            return Ok(());
        }
        let record = IntentLogRecord {
            scope: scope.to_string(),
            intent_id: intent_id.to_string(),
            node_id: node_id.to_string(),
            effect_seq,
            response_digest: response_digest.to_string(),
        };
        self.intent_log_len = append_intent_record(&self.dir, self.intent_log_len, &record)?;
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

    /// Find a live duplicate echo to reuse for `original`, or `None` when a new echo should be written.
    pub fn reuse_duplicate_echo(
        &self,
        scope: &str,
        original: &str,
        content: &str,
        tags: &[String],
    ) -> Option<String> {
        let slots = self.echo_index.get(scope)?.get(original)?;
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
        (live.len() >= MAX_LIVE_ECHOES_PER_ORIGINAL)
            .then(|| live.first().map(|slot| slot.id.clone()))
            .flatten()
    }

    /// Insert or replace intentions through one admitted write.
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
                return Err(StoreError::InvalidInput(format!(
                    "duplicate intention id {}",
                    record.id
                )));
            }
        }
        let _tx = self.begin_write_tx()?;
        let ids: Vec<&str> = records.iter().map(|r| r.id.as_str()).collect();
        let context = self.context_for(&ids);
        self.admit_write(
            StoreOp::UpsertIntentions { records },
            action_kind::WRITE,
            context,
        )
        .map(|(seq, _)| seq)
    }

    /// Fetch one intention by id.
    pub fn get_intention(&self, id: &str) -> Option<IntentionRecord> {
        self.intentions.get(id).cloned()
    }

    /// Every intention, in id order.
    pub fn intentions(&self) -> Vec<IntentionRecord> {
        self.intentions.values().cloned().collect()
    }

    fn require_live_node(&self, id: &str) -> Result<&NodeRecord, StoreError> {
        let record = self.require_node(id)?;
        if !record.is_live() {
            return Err(StoreError::InvalidInput(format!("node {id} is retired")));
        }
        Ok(record)
    }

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
                return Err(StoreError::InvalidInput(format!(
                    "duplicate anchor id {}",
                    anchor.id
                )));
            }
            self.require_live_node(&anchor.node_id)?;
        }
        Ok(())
    }

    /// Insert or replace code anchors by anchor id through one admitted write.
    pub fn record_anchors(&mut self, anchors: Vec<AnchorRecord>) -> Result<u64, StoreError> {
        let _tx = self.begin_write_tx()?;
        self.check_anchor_batch(&anchors)?;
        let nodes: BTreeSet<&str> = anchors.iter().map(|a| a.node_id.as_str()).collect();
        let context = self.context_for(&nodes.into_iter().collect::<Vec<_>>());
        self.admit_write(
            StoreOp::RecordAnchors { anchors },
            action_kind::WRITE,
            context,
        )
        .map(|(seq, _)| seq)
    }

    /// Replace every anchor of `node_id` with `anchors` through one admitted write.
    pub fn replace_anchors(
        &mut self,
        node_id: &str,
        anchors: Vec<AnchorRecord>,
    ) -> Result<u64, StoreError> {
        let _tx = self.begin_write_tx()?;
        self.require_live_node(node_id)?;
        self.check_anchor_batch(&anchors)?;
        if anchors.iter().any(|anchor| anchor.node_id != node_id) {
            return Err(StoreError::InvalidInput(format!(
                "every replacement anchor must name node {node_id}"
            )));
        }
        let context = self.context_for(&[node_id]);
        self.admit_write(
            StoreOp::ReplaceAnchors {
                node_id: node_id.to_string(),
                anchors,
            },
            action_kind::WRITE,
            context,
        )
        .map(|(seq, _)| seq)
    }

    /// Cache one anchor's latest verdict, or `Ok(None)` if the anchor is unknown/retired.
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
        let _tx = self.begin_write_tx()?;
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

    /// Fetch one anchor by id when its node is live.
    pub fn anchor(&self, anchor_id: &str) -> Option<AnchorRecord> {
        let row = self.anchors.get(anchor_id)?;
        self.nodes
            .get(&row.node_id)
            .is_some_and(NodeRecord::is_live)
            .then(|| row.clone())
    }

    /// Gate-space effect seq of the write that admitted `id`.
    pub fn origin_seq(&self, id: &str) -> Option<u64> {
        self.origins.get(id).copied()
    }

    /// First admitted `UpsertNode` frame and connected supersession hops for `id`.
    pub fn recorded_origin(&self, id: &str) -> Result<Option<RecordedOrigin>, StoreError> {
        let frames = self.log.read_frames(1)?;
        let mut tracker = GateAdmissionTracker::default();
        let mut pending: HashMap<[u8; 32], VecDeque<AdmittedGateEffect>> = HashMap::new();
        let mut origin: Option<RecordedOrigin> = None;
        let mut hops: Vec<SupersedeHop> = Vec::new();

        for frame in &frames {
            let seq = frame.seq;
            if let Some(kind) = RecordKind::from_u8(frame.kind) {
                if let Some(adm) = tracker.observe(kind, seq, &frame.payload) {
                    pending
                        .entry(adm.payload_digest)
                        .or_default()
                        .push_back(adm);
                }
                continue;
            }
            if frame.kind != KIND_STORE_WRITE {
                continue;
            }
            let digest = hash32(&frame.payload);
            let Some(admitted) = pending.get_mut(&digest).and_then(VecDeque::pop_front) else {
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
                        propose_frame_seq: admitted.propose_log_seq,
                        gate_frame_seq: admitted.gate_log_seq,
                        effect_frame_seq: Some(admitted.effect_log_seq),
                        record,
                        supersede_chain: Vec::new(),
                    });
                }
                StoreOp::SupersedeNode {
                    id: sid,
                    superseded_by,
                } => hops.push(SupersedeHop {
                    id: sid,
                    superseded_by,
                    frame_seq: seq,
                    frame_hash: frame.frame_hash,
                    recorded_as: "SupersedeNode",
                }),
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

        Ok(origin.map(|mut orig| {
            orig.supersede_chain = supersede_component(&hops, id);
            orig
        }))
    }

    /// Every node/intention id and its admitting effect seq, in id order.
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

    /// All live nodes in `scope`, ordered by id.
    pub fn get_all_nodes_in_scope(&self, scope: &str) -> Vec<NodeRecord> {
        self.nodes
            .values()
            .filter(|r| r.scope == scope && r.is_live())
            .cloned()
            .collect()
    }

    /// Rewrite a node's creation time without folding a new review.
    pub fn set_created_at(&mut self, id: &str, created_at_ms: i64) -> Result<(), StoreError> {
        let _tx = self.begin_write_tx()?;
        let mut record = self.require_node(id)?.clone();
        record.created_at_ms = created_at_ms;
        let context = self.context_for(&[id]);
        self.admit_write(StoreOp::UpsertNode { record }, action_kind::WRITE, context)?;
        Ok(())
    }

    fn precheck_edge_and_extend_context(
        &self,
        connection: &ConnectionRecord,
        context: &mut Vec<u64>,
    ) -> Result<(), StoreError> {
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
        Ok(())
    }

    /// Append one vocabulary-validated typed edge.
    pub fn save_connection(&mut self, connection: &ConnectionRecord) -> Result<u64, StoreError> {
        let _tx = self.begin_write_tx()?;
        let mut context = Vec::new();
        self.precheck_edge_and_extend_context(connection, &mut context)?;
        context.sort_unstable();
        context.dedup();
        self.admit_write(
            StoreOp::SaveEdge {
                edge: connection.clone(),
            },
            action_kind::WRITE,
            context,
        )
        .map(|(seq, _)| seq)
    }

    /// Append several typed edges as one atomic admitted batch.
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
        let _tx = self.begin_write_tx()?;
        let mut context = Vec::new();
        for connection in connections {
            self.precheck_edge_and_extend_context(connection, &mut context)?;
        }
        context.sort_unstable();
        context.dedup();
        self.admit_write(
            StoreOp::SaveEdges {
                edges: connections.to_vec(),
            },
            action_kind::WRITE,
            context,
        )
        .map(|(seq, _)| seq)
    }

    /// All edges touching `memory_id`: outgoing first, then incoming.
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
        let mut out = Vec::new();
        let mut push_from = |map: &HashMap<String, Vec<usize>>| {
            if let Some(idxs) = map.get(node_id) {
                for &i in idxs {
                    if let Some(edge) = self.edges.get(i)
                        && kind.is_none_or(|k| edge.link_type == k.as_str())
                    {
                        out.push(edge.clone());
                    }
                }
            }
        };
        if matches!(direction, EdgeDirection::Outgoing | EdgeDirection::Both) {
            push_from(&self.forward);
        }
        if matches!(direction, EdgeDirection::Incoming | EdgeDirection::Both) {
            push_from(&self.reverse);
        }
        out
    }

    /// Open a tool call window tracking fresh successor admissions for rule `edit`.
    pub fn begin_tool_call(&mut self) {
        self.tool_call_open = true;
        self.call_admitted.clear();
    }

    /// Close the tool call window and clear the successor set.
    pub fn end_tool_call(&mut self) {
        self.tool_call_open = false;
        self.call_admitted.clear();
    }

    /// Mark `id` as superseded by `superseded_by` under first-party [`RULE_SUPPRESS`] authority.
    pub fn supersede(&mut self, id: &str, superseded_by: &str) -> Result<(), StoreError> {
        let ctx = AdmissionContext {
            rule_id: Some(RULE_SUPPRESS.to_string()),
            ..AdmissionContext::default()
        };
        self.admit_supersede(id, superseded_by, &ctx).map(|_| ())
    }

    /// RETIRE `id` in favor of `superseded_by` under `ctx`.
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

    /// Receipt for an allowed RETIRE at `effect_seq`.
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
        let _tx = self.begin_write_tx()?;
        let current = self.require_node(id)?;
        self.require_node(superseded_by)?;
        if id == superseded_by {
            return Err(StoreError::InvalidInput(
                "a node cannot supersede itself".into(),
            ));
        }
        if current.superseded_by.is_some() {
            return Err(StoreError::InvalidInput(format!(
                "node {id} is already superseded"
            )));
        }
        let rule = named_retire_rule(
            ctx.rule_id.as_deref(),
            ctx.confirm,
            self.call_admitted.contains(superseded_by),
        );
        let context = self.context_for(&[id, superseded_by]);
        let (effect_seq, _) = self.admit_write_with_params(
            StoreOp::SupersedeNode {
                id: id.to_string(),
                superseded_by: superseded_by.to_string(),
            },
            action_kind::RETIRE,
            context,
            rule.map(rule_id_hash),
        )?;
        Ok((effect_seq, rule))
    }

    /// All `(superseded, superseder)` pairs, ordered by superseded id.
    pub fn supersession_pairs(&self) -> Vec<(String, String)> {
        self.nodes
            .iter()
            .filter_map(|(id, r)| r.superseded_by.clone().map(|by| (id.clone(), by)))
            .collect()
    }

    /// Fold an explicit FSRS review for `id` (`rating` 1..=4) stamped with the admission clock.
    pub fn review(&mut self, id: &str, rating: u8) -> Result<u64, StoreError> {
        self.review_at(id, rating, Some(admission_now_ms()))
    }

    /// Fold an explicit FSRS review for `id` (`rating` 1..=4) with a caller-supplied clock.
    pub fn review_at(
        &mut self,
        id: &str,
        rating: u8,
        reviewed_at_ms: Option<i64>,
    ) -> Result<u64, StoreError> {
        let _tx = self.begin_write_tx()?;
        self.require_node(id)?;
        if !(1..=4).contains(&rating) {
            return Err(StoreError::InvalidInput("rating must be 1..=4".into()));
        }
        let context = self.context_for(&[id]);
        self.admit_write(
            StoreOp::ReviewNode {
                card_id: handle_of(id),
                rating,
                reviewed_at_ms,
            },
            action_kind::WRITE,
            context,
        )
        .map(|(seq, _)| seq)
    }

    /// Apply a backward-only, exact-entity salience adjustment atomically.
    pub fn apply_backfill(
        &mut self,
        mut adjustment: BackfillAdjustment,
    ) -> Result<Option<BackfillReceipt>, StoreError> {
        let _tx = self.begin_write_tx()?;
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

    /// Restore an adjustment's exact prior stability with a compensating admitted write.
    pub fn undo_backfill(
        &mut self,
        receipt_id: &str,
        timestamp_ms: i64,
    ) -> Result<BackfillReceipt, StoreError> {
        let _tx = self.begin_write_tx()?;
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

    /// Every admitted salience adjustment and undo, in log order.
    pub fn backfill_receipts(&self) -> Vec<BackfillReceipt> {
        self.backfill_history
            .iter()
            .map(|(receipt, _)| receipt.clone())
            .collect()
    }

    fn last_card_event_seq(&self, card_id: u64) -> Option<u64> {
        self.last_card_event.get(&card_id).copied()
    }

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
            && target_writes.first().map(|w| w.0) >= trigger_writes.first().map(|w| w.0)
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
        let strict_medical = ["allergy:", "medication:", "diet:", "medical:", "diagnosis:"];
        let personal_context_only = ["preference:", "health:", "condition:"];
        let is_personal_entity = adjustment.shared_entity.starts_with("place:")
            || adjustment.shared_entity.starts_with("food:");
        let requires_person = trigger.tags.iter().any(|tag| {
            strict_medical.iter().any(|prefix| tag.starts_with(prefix))
                || (is_personal_entity
                    && personal_context_only
                        .iter()
                        .any(|prefix| tag.starts_with(prefix)))
        });
        if requires_person && !adjustment.shared_entity.starts_with("person:") {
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

    /// Replace `id` with a newly ingested successor and retire `id` under rule `edit`
    /// in a single atomic WAL batch.
    pub fn edit(
        &mut self,
        id: &str,
        content: &str,
        ctx: &AdmissionContext,
    ) -> Result<(String, RetireReceipt), StoreError> {
        if content.trim().is_empty() {
            return Err(StoreError::InvalidInput("content must not be empty".into()));
        }
        let _tx = self.begin_write_tx()?;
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
        let successor = format!("mem-{:016x}", self.log.head().next_seq);
        let fallback_source = old.source.clone().or_else(|| {
            self.strict_provenance.then(|| super::types::SourceKey {
                system: "system:edit".to_string(),
                project: old.scope.clone(),
                id: id.to_string(),
            })
        });
        let mut tags = old.tags.clone();
        tags.sort_unstable();
        tags.dedup();
        let successor_record = NodeRecord {
            id: successor.clone(),
            kernel_id: self.algo_version,
            scope: old.scope.clone(),
            content: content.to_string(),
            node_type: if old.node_type.is_empty() {
                DEFAULT_NODE_TYPE.to_string()
            } else {
                old.node_type.clone()
            },
            tags,
            created_at_ms: old.created_at_ms,
            valid_from_ms: old.valid_from_ms,
            valid_until_ms: old.valid_until_ms,
            superseded_by: None,
            source: fallback_source,
            source_updated_at_ms: old.source_updated_at_ms,
        };
        let successor_effect_seq = self.gate_log.gate_frame_count() + 2;
        let mut retire_context = self.context_for(&[id]);
        retire_context.push(successor_effect_seq);

        let mut items = Vec::with_capacity(3);
        items.push(StagedOpItem {
            op: StoreOp::UpsertNode {
                record: successor_record,
            },
            action_kind_code: action_kind::WRITE,
            context: Vec::new(),
            params_hash: None,
            skip_live_validation: false,
        });
        items.push(StagedOpItem {
            op: StoreOp::SupersedeNode {
                id: id.to_string(),
                superseded_by: successor.clone(),
            },
            action_kind_code: action_kind::RETIRE,
            context: retire_context,
            params_hash: Some(rule_id_hash(RULE_EDIT)),
            skip_live_validation: false,
        });
        if !prior_anchors.is_empty() {
            let moved: Vec<AnchorRecord> = prior_anchors
                .into_iter()
                .map(|anchor| AnchorRecord {
                    node_id: successor.clone(),
                    ..anchor
                })
                .collect();
            self.validate_anchor_records(&moved, false)?;
            items.push(StagedOpItem {
                op: StoreOp::RecordAnchors { anchors: moved },
                action_kind_code: action_kind::WRITE,
                context: vec![successor_effect_seq],
                params_hash: None,
                skip_live_validation: true,
            });
        }

        let opened = !self.tool_call_open;
        if opened {
            self.begin_tool_call();
        }
        let batch_res = self.admit_ops_atomic(items);
        if opened {
            self.end_tool_call();
        }
        let acks = batch_res?;
        let retire_effect_seq = acks
            .get(1)
            .map(|(eff_seq, _)| *eff_seq)
            .ok_or_else(|| StoreError::Verify("edit batch missing retire effect ack".into()))?;
        Ok((
            successor,
            RetireReceipt {
                receipt_id: effect_receipt_id(retire_effect_seq),
                rule_id: Some(RULE_EDIT),
                effect_seq: retire_effect_seq,
            },
        ))
    }

    /// Re-verify the log from disk and return every proved effect in effect-seq order.
    pub fn prove_effects(&self) -> Result<Vec<EffectProof>, StoreError> {
        self.log.verify_tail()?;
        let frames = self.log.read_frames(1)?;
        let mut tracker = GateAdmissionTracker::default();
        let mut pending: HashMap<[u8; 32], VecDeque<(u64, Option<&'static str>)>> = HashMap::new();
        let mut handles: HashMap<u64, String> = HashMap::new();
        let mut proofs = Vec::new();

        for frame in frames {
            if frame.payload_blake3 != strata::payload_blake3(frame.kind, &frame.payload) {
                return Err(StoreError::Verify(format!(
                    "frame {} payload blake3 does not match its bytes",
                    frame.seq
                )));
            }
            if let Some(kind) = RecordKind::from_u8(frame.kind) {
                if let Some(adm) = tracker.observe(kind, frame.seq, &frame.payload)
                    && adm.action_matches_digest
                {
                    pending
                        .entry(adm.payload_digest)
                        .or_default()
                        .push_back((adm.effect_gate_seq, adm.retire_rule));
                }
            } else if frame.kind == KIND_STORE_WRITE {
                let digest = hash32(&frame.payload);
                let Some((effect_seq, rule)) =
                    pending.get_mut(&digest).and_then(VecDeque::pop_front)
                else {
                    if let Some(node) = migration_node(&frame.payload) {
                        handles.insert(handle_of(&node.legacy_id), node.legacy_id);
                    }
                    continue;
                };
                let op = StoreOp::try_from_slice(&frame.payload).map_err(|_| {
                    StoreError::Verify(format!("admitted frame {} is not a StoreOp", frame.seq))
                })?;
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

    /// First proved effect at `effect_seq` from the derived effect index.
    pub fn effect_by_seq(&self, effect_seq: u64) -> Result<Option<EffectProof>, StoreError> {
        self.effect_index.check()?;
        Ok(self
            .effect_index
            .by_seq
            .get(&effect_seq)
            .and_then(|&idx| self.effect_index.proofs.get(idx).cloned()))
    }

    /// Every proof citing `effect_seq` in batch order.
    pub fn effects_by_seq(&self, effect_seq: u64) -> Result<Vec<EffectProof>, StoreError> {
        self.effect_index.check()?;
        let Some(&first) = self.effect_index.by_seq.get(&effect_seq) else {
            return Ok(Vec::new());
        };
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

    /// Latest proved non-edge effect for `node_id`.
    pub fn latest_effect(&self, node_id: &str) -> Result<Option<EffectProof>, StoreError> {
        self.effect_index.check()?;
        Ok(self
            .effect_index
            .latest
            .get(node_id)
            .and_then(|&idx| self.effect_index.proofs.get(idx).cloned()))
    }

    /// Every proved effect in log order paired with its op clock.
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

    /// Borrow one node record by id without cloning.
    pub fn node_record(&self, id: &str) -> Option<&NodeRecord> {
        self.nodes.get(id)
    }

    /// Review clock recorded on the latest explicit review of `id`.
    pub fn reviewed_at_ms(&self, id: &str) -> Option<i64> {
        self.reviewed_at.get(&handle_of(id)).copied()
    }

    /// Current FSRS scheduling card for `id`.
    pub fn card_state(&self, id: &str) -> Option<strata::kernel::fsrs::CardState> {
        self.fsrs.cards.get(&handle_of(id)).cloned()
    }

    /// Retrievability of `id` evaluated at [`Self::head_clock_ms`].
    pub fn retrievability(&self, id: &str) -> Result<Option<f64>, StoreError> {
        self.retrievability_at(id, self.head_clock_ms())
    }

    /// Retrievability of `id` evaluated at `as_of_ms`.
    pub fn retrievability_at(&self, id: &str, as_of_ms: i64) -> Result<Option<f64>, StoreError> {
        let handle = handle_of(id);
        let Some(card) = self.fsrs.cards.get(&handle) else {
            return Ok(None);
        };
        let clock = self.reviewed_at.get(&handle).copied().or_else(|| {
            (card.review_count <= 1)
                .then(|| self.nodes.get(id).map(|record| record.created_at_ms))
                .flatten()
                .filter(|ms| *ms > 0)
        });
        if self.algo_version == ALGO_V4 {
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

    /// Whether `id` carries a recorded failure tag (`None` if unknown).
    pub fn is_failure_memory(&self, id: &str) -> Option<bool> {
        self.nodes
            .get(id)
            .map(|r| crate::store::types::looks_like_failure(&r.content, &r.tags))
    }

    /// Live node pairs in `scope` with no edge between them in either direction, up to `limit`.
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

    /// Seal an FSRS checkpoint over the current fold and anchor its hash in `store.meta`.
    pub fn seal_checkpoint(&mut self) -> Result<Checkpoint, StoreError> {
        let _tx = self.begin_write_tx()?;
        let log_seq = self.fsrs.applied_seq;
        if let Some(last) = self.checkpoints.last()
            && log_seq <= last.log_seq
        {
            return Ok(*last);
        }
        let prev = self.checkpoints.last().map_or([0u8; 32], checkpoint_hash);
        let cp = Checkpoint::seal(self.algo_version, log_seq, prev, &self.fsrs);
        let payload = borsh_vec(&cp)?;
        self.write_meta_atomic(&cp, &self.pending_meta_path(), "pending")?;
        let acks = self
            .log
            .append_batch(vec![(KIND_STORE_CHECKPOINT, payload)])?;
        if let Some(last_ack) = acks.last() {
            self.last_replayed_seq = self.last_replayed_seq.max(last_ack.seq);
        }
        self.checkpoint_segments.push((cp.log_seq, cp.algo_version));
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

    fn write_meta_atomic(
        &self,
        cp: &Checkpoint,
        target: &Path,
        tag: &str,
    ) -> Result<(), StoreError> {
        let meta = StoreMeta {
            magic: *b"STRSTME1",
            head_checkpoint_hash: checkpoint_hash(cp),
            head_log_seq: cp.log_seq,
        };
        let bytes = borsh_vec(&meta)?;
        let tmp = self
            .dir
            .join(format!("{META_NAME}.{tag}.{}.tmp", std::process::id()));
        {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, target)?;
        if tag == "live" {
            let _ = std::fs::remove_file(self.pending_meta_path());
        }
        sync_dir(&self.dir)?;
        Ok(())
    }

    fn write_anchor(&self, cp: &Checkpoint) -> Result<(), StoreError> {
        self.write_meta_atomic(cp, &self.meta_path(), "live")
    }

    fn read_meta_checked(path: &Path) -> Result<Option<StoreMeta>, StoreError> {
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(StoreError::Verify(format!(
                    "store.meta unreadable ({}): {e}",
                    path.display()
                )));
            }
        };
        let meta = StoreMeta::try_from_slice(&bytes).map_err(|e| {
            StoreError::Verify(format!("store.meta corrupt ({}): {e}", path.display()))
        })?;
        if meta.magic != *b"STRSTME1" {
            return Err(StoreError::Verify(format!(
                "store.meta magic is not STRSTME1 ({})",
                path.display()
            )));
        }
        Ok(Some(meta))
    }

    fn read_meta_from(path: &Path) -> Option<StoreMeta> {
        Self::read_meta_checked(path).ok().flatten() // SILENT-OK: callers that must see the error use read_meta_checked
    }

    fn read_meta(&self) -> Option<StoreMeta> {
        Self::read_meta_from(&self.meta_path())
    }

    fn read_pending_meta(&self) -> Option<StoreMeta> {
        Self::read_meta_from(&self.pending_meta_path())
    }

    fn recover_and_verify_checkpoint_chain(&self) -> Result<(), StoreError> {
        if self.checkpoints.is_empty() {
            if self.pending_meta_path().exists()
                && let Ok(_lock) = self.log.acquire_exclusive()
            {
                let _ = std::fs::remove_file(self.pending_meta_path());
            }
            return self.verify_checkpoint_chain();
        }
        let recoverable_head = if let Some(head) = self.checkpoints.last() {
            let head_hash = checkpoint_hash(head);
            let pending_matches_head = self.read_pending_meta().is_some_and(|pending| {
                pending.head_log_seq == head.log_seq && pending.head_checkpoint_hash == head_hash
            });
            match self.read_meta() {
                Some(meta)
                    if meta.head_log_seq == head.log_seq
                        && meta.head_checkpoint_hash == head_hash =>
                {
                    if self.pending_meta_path().exists()
                        && let Ok(_lock) = self.log.acquire_exclusive()
                    {
                        let _ = std::fs::remove_file(self.pending_meta_path());
                    }
                    None
                }
                Some(meta) if self.checkpoints.len() >= 2 && meta.head_log_seq < head.log_seq => {
                    let prior_slice = self
                        .checkpoints
                        .get(..self.checkpoints.len() - 1)
                        .unwrap_or(&[]);
                    let meta_matches_ancestor = prior_slice.iter().any(|cp| {
                        cp.log_seq == meta.head_log_seq
                            && checkpoint_hash(cp) == meta.head_checkpoint_hash
                    });
                    (meta_matches_ancestor || pending_matches_head).then_some(*head)
                }
                None if pending_matches_head => Some(*head),
                _ => None,
            }
        } else {
            None
        };
        if let Some(head) = recoverable_head {
            let _lock = self.log.acquire_exclusive()?;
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

    /// Verify the checkpoint chain and folded roots anchored by `store.meta`.
    pub fn verify_checkpoint_chain(&self) -> Result<(), StoreError> {
        let meta_opt = Self::read_meta_checked(&self.meta_path())?;
        let anchor = match (self.checkpoints.last(), meta_opt) {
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

    /// Verify, seal, and atomically back up the store into `dest`.
    pub fn backup_to(&self, dest: impl AsRef<Path>) -> Result<(), StoreError> {
        let dest = dest.as_ref();
        self.log.verify_log()?;
        self.log.seal()?;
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

    fn stage_backup(&self, staging: &Path) -> std::io::Result<()> {
        if std::fs::symlink_metadata(staging).is_ok() {
            std::fs::remove_dir_all(staging)?;
        }
        let staging_log = staging.join(LOG_DIR);
        create_private_dir_all(&staging_log)?;
        set_private_dir(staging)?;
        for entry in std::fs::read_dir(&self.log_dir)? {
            let path = entry?.path();
            if let Some(name) = path.file_name().and_then(|n| n.to_str())
                && name != "strata.lock"
            {
                copy_private_file(&path, &staging_log.join(name))?;
            }
        }
        for side in SIDE_FILES {
            let src = self.dir.join(side);
            if src.exists() {
                copy_private_file(&src, &staging.join(side))?;
            }
        }
        sync_dir(&staging_log)?;
        sync_dir(staging)
    }

    /// Structural sweep over the gate log.
    pub fn sweep(&self) -> Vec<strata::gate::record::GapRecord> {
        GateRuntime::new(self.gate_log.clone(), self.policy.clone()).sweep()
    }

    /// Re-derive every recorded gate verdict under the currently pinned policy.
    pub fn rederive_verdicts(&self) -> Result<Vec<(u64, Verdict)>, StoreError> {
        GateRuntime::new(self.gate_log.clone(), self.policy.clone())
            .rederive_verdicts()
            .map_err(|e| StoreError::Gate(e.to_string()))
    }

    /// BLAKE3 digest over the canonical projection of every derived map.
    pub fn state_digest(&self) -> [u8; 32] {
        let mut reviewed_at: Vec<(u64, i64)> =
            self.reviewed_at.iter().map(|(k, v)| (*k, *v)).collect();
        reviewed_at.sort_unstable_by_key(|&(k, _)| k);
        let digest = StateDigest {
            nodes: self.nodes.iter().map(|(k, v)| (k.as_str(), v)).collect(),
            origins: self.origins.iter().map(|(k, v)| (k.as_str(), *v)).collect(),
            edges: &self.edges,
            fsrs_root: strata::kernel::checkpoint::state_root(&self.fsrs),
            checkpoints: self.checkpoints.iter().map(checkpoint_hash).collect(),
            orphan_writes: self.orphan_writes,
            reviewed_at,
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

    /// Re-read and verify the log from disk, folding a fresh scratch projection.
    pub fn refold(&self) -> Result<Refold, StoreError> {
        self.log.verify_log()?;
        self.verify_segments()?;
        self.log.verify_tail()?;
        let frames = self.log.read_frames(1)?;
        let frame_count = frames.len() as u64;
        let gate_mismatches = gate_verdict_mismatches(self, &frames)?;
        let mut scratch = Self::empty_shell(
            self.dir.clone(),
            self.log_dir.clone(),
            self.log.clone(),
            self.gate_log.clone(),
            self.policy.clone(),
            self.algo_version,
        );
        scratch.replay_frames(frames)?;
        let mut retrievability = BTreeMap::new();
        for id in scratch.nodes.keys() {
            if let Some(score) = scratch.retrievability(id)? {
                retrievability.insert(id.clone(), score);
            }
        }
        let gaps = self.sweep().iter().map(gap_label).collect();
        Ok(Refold {
            frames: frame_count,
            state_digest: scratch.state_digest(),
            mesh_digest: scratch.mesh_digest(),
            nodes: scratch.nodes,
            origins: scratch.origins,
            retrievability,
            gate_mismatches,
            gaps,
        })
    }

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
            let (header, has_trailer) = scan_segment(&bytes, name)?;
            if header.prev_segment_hash != expected_prev {
                return Err(StoreError::Verify(format!(
                    "{name}: segment chain link mismatch"
                )));
            }
            if !is_last && !has_trailer {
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

    /// The pinned gate policy.
    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    /// The durable log handle.
    pub fn log(&self) -> &StrataLog {
        &self.log
    }

    /// Every node record in id order (includes superseded).
    pub fn nodes(&self) -> Vec<NodeRecord> {
        self.nodes.values().cloned().collect()
    }

    /// Ids of nodes satisfying `keep`, in id order.
    pub fn node_ids_where(&self, keep: impl Fn(&NodeRecord) -> bool) -> Vec<String> {
        self.nodes
            .values()
            .filter(|record| keep(record))
            .map(|record| record.id.clone())
            .collect()
    }

    /// Every typed edge in landing order.
    pub fn edges(&self) -> Vec<ConnectionRecord> {
        self.edges.clone()
    }

    /// Borrowed node registry map.
    pub fn node_map(&self) -> &BTreeMap<String, NodeRecord> {
        &self.nodes
    }

    /// Total stored node entries (live + superseded).
    pub fn total_node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Borrowed slice of edges in landing order.
    pub fn edge_list(&self) -> &[ConnectionRecord] {
        &self.edges
    }

    /// Live node ids carrying exact `tag`, in sorted id order.
    pub fn live_node_ids_with_tag(&self, tag: &str) -> Vec<String> {
        self.tag_index.get(tag).map_or_else(Vec::new, |ids| {
            ids.iter()
                .filter(|id| self.nodes.get(id.as_str()).is_some_and(NodeRecord::is_live))
                .cloned()
                .collect()
        })
    }

    /// Live node ids matching `prefix`, up to `limit`, in sorted id order.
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

    /// Maximum recorded node `created_at_ms` or explicit review clock.
    pub fn head_clock_ms(&self) -> i64 {
        self.head_clock_ms_cache
    }

    /// Number of live nodes across all scopes.
    pub fn node_count(&self) -> usize {
        self.nodes.values().filter(|r| r.is_live()).count()
    }

    /// Number of typed edges.
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Data frames ignored at replay due to no admitting effect.
    pub fn orphan_write_count(&self) -> u64 {
        self.orphan_writes
    }

    /// Sealed checkpoints in chain order.
    pub fn checkpoints(&self) -> &[Checkpoint] {
        &self.checkpoints
    }

    /// Number of card-fold events retained for verification.
    pub fn review_event_count(&self) -> usize {
        self.review_events.len()
    }

    /// Every admitted node upsert, oldest first, classified for undo history.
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

    /// Append a compensating `UpsertNode` reversing the admitted upsert at `frame_seq`.
    pub fn undo_node_write(&mut self, frame_seq: u64) -> Result<u64, StoreError> {
        let _tx = self.begin_write_tx()?;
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
        let versions = self
            .upserts
            .get(&id)
            .cloned()
            .ok_or_else(|| StoreError::NotFound(format!("operation op-{frame_seq:016x}")))?;
        if idx + 1 != versions.len() {
            return Err(StoreError::InvalidInput(
                "undo conflicts with later memory changes; no changes applied".into(),
            ));
        }
        if classify_upsert(&versions, idx).0 == "undo" {
            return Err(StoreError::InvalidInput(
                "cannot undo an undo operation".into(),
            ));
        }
        let history_tip = versions
            .get(idx)
            .map(|(_, record)| record.clone())
            .ok_or_else(|| StoreError::NotFound(format!("operation op-{frame_seq:016x}")))?;
        if *self.require_node(&id)? != history_tip {
            return Err(StoreError::InvalidInput(
                "undo conflicts with later memory changes; no changes applied".into(),
            ));
        }
        if let Some((_, prior)) = idx.checked_sub(1).and_then(|prev| versions.get(prev)) {
            let context = self.context_for(&[&id]);
            return self
                .admit_write(
                    StoreOp::UpsertNode {
                        record: prior.clone(),
                    },
                    action_kind::WRITE,
                    context,
                )
                .map(|(_, data_seq)| data_seq);
        }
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
        let mut items = Vec::with_capacity(1 + restores.len() + 1);
        items.push(StagedOpItem {
            op: StoreOp::UpsertNode { record: tomb },
            action_kind_code: action_kind::WRITE,
            context: self.context_for(&[&id]),
            params_hash: None,
            skip_live_validation: false,
        });
        for record in &restores {
            items.push(StagedOpItem {
                op: StoreOp::UpsertNode {
                    record: record.clone(),
                },
                action_kind_code: action_kind::WRITE,
                context: self.context_for(&[&record.id]),
                params_hash: None,
                skip_live_validation: false,
            });
        }
        if let Some(restored) = restores.first()
            && !moved_anchors.is_empty()
        {
            let rows: Vec<AnchorRecord> = moved_anchors
                .into_iter()
                .map(|anchor| AnchorRecord {
                    node_id: restored.id.clone(),
                    ..anchor
                })
                .collect();
            self.validate_anchor_records(&rows, false)?;
            items.push(StagedOpItem {
                op: StoreOp::RecordAnchors { anchors: rows },
                action_kind_code: action_kind::WRITE,
                context: self.context_for(&[&restored.id]),
                params_hash: None,
                skip_live_validation: true,
            });
        }
        let acks = self.admit_ops_atomic(items)?;
        acks.first()
            .map(|(_, data_seq)| *data_seq)
            .ok_or_else(|| StoreError::Verify("undo batch returned no op ack".into()))
    }
}

/// One admitted `UpsertNode`, classified for the reversible operation log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeWrite {
    /// Log sequence of the data frame.
    pub frame_seq: u64,
    /// Record exactly as that frame admitted it.
    pub record: NodeRecord,
    /// `write` for a caller mutation, `undo` for a compensating record.
    pub op_type: &'static str,
    /// `applied` when latest upsert for this node, otherwise `reverted`.
    pub status: &'static str,
    /// Data-frame seq this undo reverses, when `op_type` is `undo`.
    pub reverts_frame_seq: Option<u64>,
}

fn undo_marker(record: &NodeRecord) -> Option<u64> {
    record
        .superseded_by
        .as_deref()?
        .strip_prefix(UNDO_MARKER_PREFIX)
        .and_then(|rest| u64::from_str_radix(rest, 16).ok())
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
    if let (Some((_, older)), Some((prev_seq, newer))) = (prev2, prev1)
        && record == older
        && record != newer
    {
        return ("undo", Some(*prev_seq));
    }
    if prev1.is_some_and(|(_, newer)| record == newer) {
        return ("undo", None);
    }
    ("write", None)
}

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
    let mut visited: HashSet<&str> = HashSet::from([id]);
    let mut queue = VecDeque::from([id]);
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

/// Fresh fold of one log used by receipt verification.
pub struct Refold {
    /// Frames read during the refold.
    pub frames: u64,
    /// State digest of the refolded copy.
    pub state_digest: [u8; 32],
    /// Mesh digest of the refolded copy.
    pub mesh_digest: [u8; 32],
    /// Refolded node registry.
    pub nodes: BTreeMap<String, NodeRecord>,
    /// Refolded origin seq per node.
    pub origins: BTreeMap<String, u64>,
    /// FSRS retrievability per node in the refolded copy.
    pub retrievability: BTreeMap<String, f64>,
    /// Gate verdicts the refold could not re-derive.
    pub gate_mismatches: Vec<String>,
    /// Admission gaps found by the sweep.
    pub gaps: Vec<String>,
}

fn scan_segment(bytes: &[u8], name: &str) -> Result<(strata::SegmentHeader, bool), StoreError> {
    let header = crate::log::parse_header(bytes)
        .ok_or_else(|| StoreError::Verify(format!("{name}: segment header unreadable")))?;
    let (stop, st) = crate::log::scan_frames(bytes, strata::header_hash(&header));
    match stop {
        crate::log::TailStop::Clean => Ok((header, false)),
        crate::log::TailStop::Trailer { trailer, .. } => {
            if trailer.magic != strata::TRAILER_MAGIC {
                return Err(StoreError::Verify(format!(
                    "{name}: trailer magic mismatch"
                )));
            }
            if trailer.frame_count != st.frame_count {
                return Err(StoreError::Verify(format!(
                    "{name}: trailer frame_count {} != scanned {}",
                    trailer.frame_count, st.frame_count
                )));
            }
            if trailer.merkle_root != strata::merkle_root(&st.leaves) {
                return Err(StoreError::Verify(format!(
                    "{name}: trailer merkle root mismatch"
                )));
            }
            Ok((header, true))
        }
        crate::log::TailStop::Torn { offset, reason } => Err(StoreError::Verify(format!(
            "{name}: {reason} at offset {offset}"
        ))),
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
        if kind == RecordKind::Gate {
            let gate = GateRecord::try_from_slice(&frame.payload).map_err(|error| {
                StoreError::Verify(format!("malformed gate record at seq {gseq}: {error}"))
            })?;
            stored.push((gseq, gate.verdict));
        }
    }
    let mut out = Vec::new();
    if stored.len() != recomputed.len() {
        out.push("gate:count".into());
    }
    for (left, right) in stored.iter().zip(&recomputed) {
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
        GapDetail::ReadNoReceipt { reader_seq, .. } => format!("gap:read_no_receipt:{reader_seq}"),
        GapDetail::DutySeqGap {
            source,
            expected,
            found,
        } => format!("gap:duty_seq_gap:{source}:{expected}:{found}"),
    }
}
