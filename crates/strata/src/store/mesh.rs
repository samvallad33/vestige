//! Deterministic merge fold across per-writer chains.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use borsh::{BorshDeserialize, BorshSerialize};
use ed25519_dalek::VerifyingKey;
use strata::gate::log::EventLog;
use strata::gate::record::{GateEvent, GateRecord, RecordKind, Verdict, action_kind};
use strata::gate::{Policy, rederive_verdicts, sweep};
use strata::kernel::event::ReviewEvent;
use strata::kernel::fsrs::ALGO_V4;
use strata::kernel::kernel::Kernel;
use strata::kernel::state::State;
use strata::{
    FrameRecord, ReplicaLog, SignedHead, consistency_proof, merkle_root, verify_consistency,
    verify_head,
};

use super::{
    AdmissionContext, GateAdmissionTracker, INGEST_RATING, StoreError, StrataStore, WritePayload,
    classify_write_payload, handle_of, hash32, mesh_grant_params,
};
use crate::store::canonical::canonical_hash;
use crate::store::card::CardEvent;
use crate::store::op::{ClaimRef, FrameFail, StoreOp, is_mesh_receipt};

const MANIFEST: &str = "chain.manifest";
const KEY_FILE: &str = "strata.key";
const ACTIVE_WRITER: &str = "mesh/active-writer";
const DATA_KEY_DOMAIN: &[u8] = b"vestige.mesh.data-key.v1\0";
const B58_ALPHABET: &[u8; 58] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
const ED25519_MULTICODEC_PREFIX: [u8; 2] = [0xED, 0x01];

pub(crate) fn active_log_dir(dir: &Path) -> PathBuf {
    let Ok(text) = fs::read_to_string(dir.join(ACTIVE_WRITER)) else {
        return dir.join(super::LOG_DIR);
    };
    let rel = text.trim();
    if rel.is_empty() || rel.starts_with('/') || rel.contains("..") || rel.contains('\\') {
        return dir.join(super::LOG_DIR);
    }
    dir.join(rel)
}

/// `did:key` encoding of a 32-byte Ed25519 log verifying key.
pub fn writer_did(verifying_key: &[u8; 32]) -> String {
    let mut payload = Vec::with_capacity(34);
    payload.extend_from_slice(&ED25519_MULTICODEC_PREFIX);
    payload.extend_from_slice(verifying_key);
    format!("did:key:z{}", base58btc_encode(&payload))
}

/// BLAKE3 hex fingerprint of a 32-byte Ed25519 verifying key.
pub fn fingerprint(verifying_key: &[u8; 32]) -> String {
    blake3::hash(verifying_key).to_hex().to_string()
}

/// Canonical handle of a record living on one writer's chain.
pub fn canonical_handle(writer_did: &str, id: &str) -> String {
    format!("{writer_did}/{id}")
}

/// Human-confirmed mesh grant admission context.
pub fn mesh_grant_context() -> AdmissionContext {
    AdmissionContext {
        rule_id: Some(super::RULE_MESH_GRANT.to_string()),
        confirm: false,
        human_confirmed: true,
    }
}

fn base58btc_encode(bytes: &[u8]) -> String {
    let zeros = bytes.iter().take_while(|&&b| b == 0).count();
    let mut digits: Vec<u8> = Vec::with_capacity(bytes.len() * 138 / 100 + 1);
    for &byte in bytes.get(zeros..).unwrap_or(&[]) {
        let mut carry = u32::from(byte);
        for digit in &mut digits {
            carry += u32::from(*digit) * 256;
            *digit = (carry % 58) as u8;
            carry /= 58;
        }
        while carry > 0 {
            digits.push((carry % 58) as u8);
            carry /= 58;
        }
    }
    let mut out = String::with_capacity(zeros + digits.len());
    out.extend(std::iter::repeat_n('1', zeros));
    for digit in digits.iter().rev() {
        out.push(
            B58_ALPHABET
                .get(usize::from(*digit))
                .copied()
                .unwrap_or(b'1') as char,
        );
    }
    out
}

#[derive(Debug, Default)]
pub(crate) struct MeshSide {
    grants: BTreeMap<String, PinnedGrant>,
    merges: Vec<MergeNote>,
    conflicts: Vec<ConflictNote>,
    quarantined: BTreeSet<String>,
    tombstones: Vec<String>,
    forks: Vec<ForkNote>,
    policy_mismatches: Vec<([u8; 32], [u8; 32])>,
    denies: Vec<(String, Vec<FrameFail>)>,
    index_mismatches: Vec<(String, u64, String)>,
}

#[derive(Debug, Clone)]
struct PinnedGrant {
    verifying_key: [u8; 32],
    policy_hash: [u8; 32],
    scopes: Vec<String>,
    endpoint_binding: Vec<u8>,
}

#[derive(Debug, Clone)]
struct MergeNote {
    writer_did: String,
    from_seq: u64,
    to_seq: u64,
    effect_seq: u64,
    signed_head: Vec<u8>,
}

#[derive(Debug, Clone)]
struct ConflictNote {
    subject_id: String,
    field_id: String,
    left: ClaimRef,
    right: ClaimRef,
    effect_seq: u64,
}

#[derive(Debug, Clone)]
#[expect(
    clippy::struct_field_names,
    reason = "fork genesis log record uses explicit derived_from_* provenance fields"
)]
struct ForkNote {
    derived_from_did: String,
    derived_from_seq: u64,
    derived_from_frame: [u8; 32],
}

impl MeshSide {
    pub(crate) fn observe(&mut self, dir: &Path, op: &StoreOp) {
        match op {
            StoreOp::GrantWriter {
                writer_did,
                verifying_key,
                policy_hash,
                scopes,
                endpoint_binding,
            } => {
                self.grants.insert(
                    writer_did.clone(),
                    PinnedGrant {
                        verifying_key: *verifying_key,
                        policy_hash: *policy_hash,
                        scopes: scopes.clone(),
                        endpoint_binding: endpoint_binding.clone(),
                    },
                );
            }
            StoreOp::MergeChain {
                writer_did,
                from_seq,
                to_seq,
                signed_head,
                ..
            } => self.merges.push(MergeNote {
                writer_did: writer_did.clone(),
                from_seq: *from_seq,
                to_seq: *to_seq,
                effect_seq: 0,
                signed_head: signed_head.clone(),
            }),
            StoreOp::ConflictRecord {
                subject_id,
                field_id,
                left,
                right,
            } => self.conflicts.push(ConflictNote {
                subject_id: subject_id.clone(),
                field_id: field_id.clone(),
                left: left.clone(),
                right: right.clone(),
                effect_seq: 0,
            }),
            StoreOp::Equivocation { writer_did, .. } => {
                self.quarantined.insert(writer_did.clone());
            }
            StoreOp::PolicyMismatch {
                local_hash,
                peer_hash,
            } => self.policy_mismatches.push((*local_hash, *peer_hash)),
            StoreOp::IndexMismatch {
                sender_did,
                segment,
                handle,
            } => self
                .index_mismatches
                .push((sender_did.clone(), *segment, handle.clone())),
            StoreOp::DenyRange {
                writer_did,
                failures,
            } => self.denies.push((writer_did.clone(), failures.clone())),
            StoreOp::ForkGenesis {
                derived_from_did,
                derived_from_seq,
                derived_from_frame,
            } => self.forks.push(ForkNote {
                derived_from_did: derived_from_did.clone(),
                derived_from_seq: *derived_from_seq,
                derived_from_frame: *derived_from_frame,
            }),
            StoreOp::TombstoneReceipt { memory_id, .. } | StoreOp::PurgeTombstone { memory_id } => {
                destroy_data_key(dir, memory_id);
                self.tombstones.push(memory_id.clone());
            }
            _ => {}
        }
    }
}

/// One open claim-slot contradiction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenConflict {
    /// Subject the claims share.
    pub subject_id: String,
    /// Field the claims share.
    pub field_id: String,
    /// Claim with the lower frame hash.
    pub left: ClaimRef,
    /// Claim with the higher frame hash.
    pub right: ClaimRef,
}

/// Later write of identical canonical content kept as a reinforcement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reinforcement {
    /// Qualified id of the kept node.
    pub kept: String,
    /// Writer of the later effect.
    pub later_writer: String,
    /// Data-frame seq of the later effect.
    pub later_seq: u64,
    /// Frame hash of the earlier effect.
    pub earlier_frame: [u8; 32],
    /// Frame hash of the later effect.
    pub later_frame: [u8; 32],
}

/// Merged projection across local and granted peer chains.
#[derive(Debug, Clone)]
pub struct MeshProjection {
    /// BLAKE3 of the canonical projection.
    pub digest: [u8; 32],
    /// Writer did -> last included frame seq.
    pub frontier: BTreeMap<String, u64>,
    /// Qualified id -> canonical content hash for live nodes.
    pub nodes: BTreeMap<String, [u8; 32]>,
    /// Reinforcements in digest order.
    pub reinforcements: Vec<Reinforcement>,
    /// Open conflicts in digest order.
    pub conflicts: Vec<OpenConflict>,
    /// Review count per merged card handle.
    pub review_counts: HashMap<u64, u32>,
}

/// Public half of an admitted writer grant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedWriter {
    /// 32-byte Ed25519 verifying key.
    pub verifying_key: [u8; 32],
    /// Pinned policy hash.
    pub policy_hash: [u8; 32],
    /// Permitted scope names (empty means whole store).
    pub scopes: Vec<String>,
    /// Transport endpoint binding bytes.
    pub endpoint_binding: Vec<u8>,
}

/// Result of importing one peer chain directory.
#[derive(Debug, Clone)]
pub struct ImportReport {
    /// Effect seq of the merge, denial, or mismatch receipt, when written.
    pub receipt_seq: Option<u64>,
    /// Mesh digest after the import.
    pub mesh_digest: [u8; 32],
    /// True when new frames were receipts only.
    pub receipt_only: bool,
    /// True when the range was denied as a whole.
    pub denied: bool,
    /// True when the peer's policy hash mismatched.
    pub policy_mismatch: bool,
    /// True when writer equivocation was detected.
    pub equivocation: bool,
}

/// Public chain manifest exported beside segment files.
#[derive(Debug, Clone, BorshSerialize, BorshDeserialize)]
pub struct ChainManifest {
    /// Manifest format version (`1`).
    pub version: u32,
    /// `did:key` of `verifying_key`.
    pub writer_did: String,
    /// 32-byte Ed25519 verifying key.
    pub verifying_key: [u8; 32],
    /// Policy hash the chain was written under.
    pub policy_hash: [u8; 32],
    /// Borsh-encoded signed head.
    pub signed_head: Vec<u8>,
    /// Requested grant scopes (empty means whole store).
    pub scopes: Vec<String>,
    /// Optional transport endpoint binding.
    pub endpoint_binding: Vec<u8>,
}

#[derive(BorshSerialize, BorshDeserialize)]
struct HeadWire {
    seq: u64,
    frame_hash: [u8; 32],
    merkle_root: [u8; 32],
    signature: [u8; 64],
}

#[derive(BorshSerialize)]
struct ProjectionBytes<'a> {
    nodes: Vec<(&'a str, [u8; 32])>,
    edges: &'a [(String, String, String)],
    fsrs_root: [u8; 32],
    reviewed_at: Vec<(u64, i64)>,
    intentions: Vec<(String, [u8; 32])>,
    anchors: Vec<(String, [u8; 32])>,
    conflicts: Vec<([u8; 32], [u8; 32])>,
    reinforcements: Vec<(String, [u8; 32], [u8; 32])>,
}

struct ChainIn {
    writer: String,
    frames: Vec<FrameRecord>,
    admitted_to: u64,
}

struct EffectIn {
    writer: String,
    op: StoreOp,
    data_seq: u64,
    frame_hash: [u8; 32],
}

struct ReadLog<'a> {
    events: &'a [GateEvent],
}

impl EventLog for ReadLog<'_> {
    fn events_before(&self, bound: u64) -> Vec<GateEvent> {
        self.events
            .iter()
            .take_while(|event| event.seq < bound)
            .cloned()
            .collect()
    }

    fn visit_events_before(&self, bound: u64, visit: &mut dyn FnMut(&GateEvent) -> bool) {
        for event in self.events.iter().take_while(|event| event.seq < bound) {
            if !visit(event) {
                break;
            }
        }
    }

    #[expect(
        clippy::panic,
        reason = "read-only EventLog view during peer chain rederivation never appends"
    )]
    fn append(&mut self, _kind: RecordKind, _payload: Vec<u8>) -> strata::gate::SeqAck {
        panic!("a mesh re-derivation log is read-only");
    }
}

/// Re-derive a peer range under `policy`, returning any failing `(writer, seq)` records.
pub fn check_peer_range<S: std::hash::BuildHasher>(
    events: &[GateEvent],
    policy: &Policy,
    writer: &str,
    log_seq_of_gate: &HashMap<u64, u64, S>,
) -> Vec<FrameFail> {
    let log = ReadLog { events };
    let gate_events_by_seq: HashMap<u64, &GateEvent> = events
        .iter()
        .filter(|event| event.kind == RecordKind::Gate)
        .map(|event| (event.seq, event))
        .collect();
    let fail_at = |gate_seq: u64| FrameFail {
        writer_did: writer.to_string(),
        seq: log_seq_of_gate.get(&gate_seq).copied().unwrap_or(gate_seq),
    };
    let mut failures = Vec::new();
    match rederive_verdicts(&log, policy) {
        Ok(derived) => {
            for (seq, verdict) in derived {
                let Some(event) = gate_events_by_seq.get(&seq).copied() else {
                    continue;
                };
                let Ok(stored) = GateRecord::try_from_slice(&event.payload) else {
                    failures.push(fail_at(seq));
                    continue;
                };
                if stored.verdict != verdict || stored.policy_hash != policy.policy_hash() {
                    failures.push(fail_at(seq));
                }
            }
        }
        Err(_) => failures.push(FrameFail {
            writer_did: writer.to_string(),
            seq: 0,
        }),
    }
    for gap in sweep(&log) {
        failures.push(fail_at(gap_seq(&gap)));
    }
    failures.sort_by(|a, b| a.seq.cmp(&b.seq).then(a.writer_did.cmp(&b.writer_did)));
    failures.dedup();
    failures
}

fn gap_seq(gap: &strata::gate::record::GapRecord) -> u64 {
    use strata::gate::record::GapDetail;
    match &gap.detail {
        GapDetail::DutySeqGap { found, .. } => *found,
        GapDetail::ReadNoReceipt { reader_seq, .. } => *reader_seq,
        GapDetail::OrphanEffect { effect_seq, .. } => *effect_seq,
    }
}

fn read_replica_entry(path: &Path) -> Option<(String, Vec<FrameRecord>)> {
    let key_bytes = match fs::read(path.join("writer.pub")) {
        Ok(b) => b,
        Err(err) => {
            eprintln!(
                "strata-mesh: unreadable writer.pub in {}: {err}",
                path.display()
            );
            return None;
        }
    };
    let key: [u8; 32] = match key_bytes.try_into() {
        Ok(k) => k,
        Err(_) => {
            eprintln!(
                "strata-mesh: invalid writer.pub length in {}",
                path.display()
            );
            return None;
        }
    };
    let verifying = match VerifyingKey::from_bytes(&key) {
        Ok(v) => v,
        Err(err) => {
            eprintln!(
                "strata-mesh: invalid Ed25519 writer.pub in {}: {err}",
                path.display()
            );
            return None;
        }
    };
    let frames = match strata::read_replica_frames(path, &verifying) {
        Ok(f) => f,
        Err(err) => {
            eprintln!(
                "strata-mesh: replica read/verify failed for {}: {err}",
                path.display()
            );
            return None;
        }
    };
    Some((writer_did(&key), frames))
}

impl StrataStore {
    /// Sign `message` with this store's log key.
    pub fn sign_bytes(&self, message: &[u8]) -> [u8; 64] {
        self.log.sign_bytes(message)
    }

    /// 32-byte Ed25519 verifying key of this store's log.
    pub fn verifying_key_bytes(&self) -> [u8; 32] {
        self.log.verifying_key().to_bytes()
    }

    /// Last acked `(seq, frame_hash)` of a replica, if present.
    pub fn replica_head(
        &self,
        verifying_key: [u8; 32],
    ) -> Result<Option<(u64, [u8; 32])>, StoreError> {
        let dir = self.chain_dir(&fingerprint(&verifying_key));
        if !dir.exists() {
            return Ok(None);
        }
        let key = VerifyingKey::from_bytes(&verifying_key)
            .map_err(|_| StoreError::InvalidInput("verifying key is not ed25519".into()))?;
        let frames = strata::read_replica_frames(&dir, &key)?;
        Ok(frames.last().map(|frame| (frame.seq, frame.frame_hash)))
    }

    /// `did:key` of this store's log verifying key.
    pub fn writer_did(&self) -> String {
        writer_did(&self.log.verifying_key().to_bytes())
    }

    /// Writer-qualified mesh handle for `id`.
    pub fn canonical_handle(&self, id: &str) -> String {
        canonical_handle(&self.writer_did(), id)
    }

    /// Data directory the store was opened from.
    pub fn data_dir(&self) -> &Path {
        &self.dir
    }

    /// BLAKE3 digest of the merged mesh fold.
    pub fn mesh_digest(&self) -> [u8; 32] {
        self.project().digest
    }

    /// Admitted live `UpsertNode` contents across this writer and granted replicas.
    pub fn mesh_upsert_contents(&self) -> Vec<String> {
        let mut out = Vec::new();
        for chain in self.chains(None) {
            for effect in owned_included(&chain) {
                if let StoreOp::UpsertNode { record } = effect.op
                    && record.is_live()
                {
                    out.push(record.content);
                }
            }
        }
        out
    }

    /// Writer -> last included frame seq frontier.
    pub fn mesh_frontier(&self) -> BTreeMap<String, u64> {
        self.project().frontier
    }

    /// Full merged projection across chains.
    pub fn mesh_projection(&self) -> MeshProjection {
        self.project()
    }

    /// Conflict receipts appended by this device.
    pub fn mesh_conflict_receipts(&self) -> Vec<OpenConflict> {
        self.mesh
            .conflicts
            .iter()
            .map(|note| OpenConflict {
                subject_id: note.subject_id.clone(),
                field_id: note.field_id.clone(),
                left: note.left.clone(),
                right: note.right.clone(),
            })
            .collect()
    }

    /// Granted writer DIDs.
    pub fn mesh_grants(&self) -> Vec<String> {
        self.mesh.grants.keys().cloned().collect()
    }

    /// Pinned public key and policy for `writer_did`.
    pub fn pinned_writer(&self, writer_did: &str) -> Option<PinnedWriter> {
        self.mesh.grants.get(writer_did).map(|grant| PinnedWriter {
            verifying_key: grant.verifying_key,
            policy_hash: grant.policy_hash,
            scopes: grant.scopes.clone(),
            endpoint_binding: grant.endpoint_binding.clone(),
        })
    }

    /// Admitted merge ranges `(writer_did, from_seq, to_seq, effect_seq)`.
    pub fn mesh_merges(&self) -> Vec<(String, u64, u64, u64)> {
        self.mesh
            .merges
            .iter()
            .map(|m| (m.writer_did.clone(), m.from_seq, m.to_seq, m.effect_seq))
            .collect()
    }

    /// Memory ids whose local data keys were destroyed.
    pub fn mesh_tombstones(&self) -> Vec<String> {
        self.mesh.tombstones.clone()
    }

    /// True when `writer` is quarantined for equivocation.
    pub fn mesh_quarantined(&self, writer: &str) -> bool {
        self.mesh.quarantined.contains(writer)
    }

    /// Policy-mismatch receipts `(local_hash, peer_hash)`.
    pub fn mesh_policy_mismatches(&self) -> Vec<([u8; 32], [u8; 32])> {
        self.mesh.policy_mismatches.clone()
    }

    /// Range denials recorded by this device.
    pub fn mesh_denials(&self) -> Vec<(String, Vec<FrameFail>)> {
        self.mesh.denies.clone()
    }

    /// Index-mismatch receipts `(sender_did, segment, handle)`.
    pub fn mesh_index_mismatches(&self) -> Vec<(String, u64, String)> {
        self.mesh.index_mismatches.clone()
    }

    /// Fork genesis records `(derived_from_did, derived_from_seq, derived_from_frame)`.
    pub fn mesh_forks(&self) -> Vec<(String, u64, [u8; 32])> {
        self.mesh
            .forks
            .iter()
            .map(|f| {
                (
                    f.derived_from_did.clone(),
                    f.derived_from_seq,
                    f.derived_from_frame,
                )
            })
            .collect()
    }

    /// Resolve a bare id across local records and unambiguous foreign chains.
    pub fn resolve_bare_id(&self, id: &str) -> Result<String, StoreError> {
        if self.nodes.contains_key(id) || self.effect_index_has_receipt(id) {
            return Ok(id.to_string());
        }
        let found = self.foreign_ids(id);
        match found.as_slice() {
            [] => Err(StoreError::NotFound(format!("no record {id}"))),
            [single] => Ok(single.clone()),
            _ => Err(StoreError::InvalidInput(format!(
                "bare id {id} is ambiguous: {}",
                found.join(", ")
            ))),
        }
    }

    /// Admit a remote writer grant (held unless `ctx` is human-confirmed `mesh-grant`).
    pub fn grant_writer(
        &mut self,
        verifying_key: [u8; 32],
        scopes: Vec<String>,
        endpoint_binding: Vec<u8>,
        ctx: &AdmissionContext,
    ) -> Result<u64, StoreError> {
        let op = StoreOp::GrantWriter {
            writer_did: writer_did(&verifying_key),
            verifying_key,
            policy_hash: self.policy.policy_hash(),
            scopes,
            endpoint_binding,
        };
        self.admit_mesh(op, action_kind::GRANT, ctx)
    }

    /// Assert one claim slot.
    pub fn assert_claim(
        &mut self,
        subject_id: &str,
        field_id: &str,
        value: &[u8],
        valid_from_ms: i64,
        valid_until_ms: i64,
    ) -> Result<u64, StoreError> {
        self.admit_mesh_write(StoreOp::AssertClaim {
            subject_id: subject_id.to_string(),
            field_id: field_id.to_string(),
            value: value.to_vec(),
            valid_from_ms,
            valid_until_ms,
        })
    }

    /// Bind a local data-key file for `memory_id`.
    pub fn bind_data_key(&self, memory_id: &str) -> Result<(), StoreError> {
        let path = data_key_path(&self.dir, memory_id)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut material = Vec::with_capacity(DATA_KEY_DOMAIN.len() + 32 + memory_id.len());
        material.extend_from_slice(DATA_KEY_DOMAIN);
        material.extend_from_slice(&self.log.verifying_key().to_bytes());
        material.extend_from_slice(memory_id.as_bytes());
        write_private(&path, blake3::hash(&material).as_bytes())
    }

    /// True when the data-key file for `memory_id` is still on disk.
    pub fn data_key_present(&self, memory_id: &str) -> bool {
        data_key_path(&self.dir, memory_id).is_ok_and(|path| path.is_file())
    }

    /// Destroy the local data key and append a purge plus tombstone receipt.
    pub fn purge_local(&mut self, memory_id: &str) -> Result<u64, StoreError> {
        let purge = self.admit_mesh_write(StoreOp::PurgeTombstone {
            memory_id: memory_id.to_string(),
        })?;
        self.admit_mesh_write(StoreOp::TombstoneReceipt {
            memory_id: memory_id.to_string(),
            writer_did: self.writer_did(),
            peer_seq: 0,
        })?;
        Ok(purge)
    }

    fn open_peer_replica(
        &self,
        verifying_key: [u8; 32],
        src: &Path,
    ) -> Result<ReplicaLog, StoreError> {
        if src.join(KEY_FILE).exists() {
            return Err(StoreError::InvalidInput(
                "replica refused a source that contains strata.key".into(),
            ));
        }
        let key = VerifyingKey::from_bytes(&verifying_key)
            .map_err(|_| StoreError::InvalidInput("verifying key is not ed25519".into()))?;
        Ok(ReplicaLog::open(
            self.chain_dir(&fingerprint(&verifying_key)),
            key,
        )?)
    }

    /// Copy peer segment bytes into the replica without admitting them.
    pub fn replicate_from(&self, verifying_key: [u8; 32], src: &Path) -> Result<u64, StoreError> {
        let mut replica = self.open_peer_replica(verifying_key, src)?;
        replica.sync_from_dir(src)?;
        Ok(replica.last_acked_seq()?)
    }

    /// Copy at most one new peer frame into the replica, returning its ack or `None` if caught up.
    pub fn replicate_frame(
        &self,
        verifying_key: [u8; 32],
        src: &Path,
    ) -> Result<Option<(u64, [u8; 32])>, StoreError> {
        let mut replica = self.open_peer_replica(verifying_key, src)?;
        for _ in 0..8 {
            let step = replica.sync_frames(src, 1)?;
            if step.last_ack.is_some() {
                return Ok(step.last_ack);
            }
            if step.caught_up {
                return Ok(None);
            }
        }
        Err(StoreError::InvalidInput(
            "replica made no progress copying the peer chain".into(),
        ))
    }

    /// Export this writer's segments and a public manifest to `dest` without `strata.key`.
    pub fn export_chain(&self, dest: &Path) -> Result<(), StoreError> {
        if dest.join(KEY_FILE).exists() {
            return Err(StoreError::InvalidInput(
                "export destination already contains strata.key".into(),
            ));
        }
        fs::create_dir_all(dest)?;
        for path in seg_files(self.log.directory())? {
            let name = path
                .file_name()
                .ok_or_else(|| StoreError::InvalidInput("segment has no name".into()))?;
            fs::copy(&path, dest.join(name))?;
        }
        for sidecar in ["head.state", "head.sig"] {
            let side_src = self.log.directory().join(sidecar);
            if side_src.is_file() {
                fs::copy(&side_src, dest.join(sidecar))?;
            }
        }
        let head = self.log.sign_mesh_head()?;
        let key = self.log.verifying_key().to_bytes();
        let manifest = ChainManifest {
            version: 1,
            writer_did: writer_did(&key),
            verifying_key: key,
            policy_hash: self.policy.policy_hash(),
            signed_head: borsh::to_vec(&HeadWire {
                seq: head.seq,
                frame_hash: head.frame_hash,
                merkle_root: head.merkle_root,
                signature: head.signature,
            })
            .map_err(|err| StoreError::Encode(err.to_string()))?,
            scopes: Vec::new(),
            endpoint_binding: Vec::new(),
        };
        fs::write(
            dest.join(MANIFEST),
            borsh::to_vec(&manifest).map_err(|err| StoreError::Encode(err.to_string()))?,
        )?;
        fs::write(dest.join("writer.pub"), key)?;
        if dest.join(KEY_FILE).exists() {
            return Err(StoreError::InvalidInput(
                "export wrote strata.key; that file must not leave the writer".into(),
            ));
        }
        Ok(())
    }

    /// Verify peer chain `src` and fold any newly admitted range.
    pub fn import_chain(
        &mut self,
        src: &Path,
        ctx: &AdmissionContext,
    ) -> Result<ImportReport, StoreError> {
        let _tx = self.begin_write_tx()?;
        if src.join(KEY_FILE).exists() {
            return Err(StoreError::InvalidInput(
                "import refused: source contains strata.key, which a replica never reads".into(),
            ));
        }
        let manifest = read_manifest(src)?;
        if writer_did(&manifest.verifying_key) != manifest.writer_did {
            return Err(StoreError::InvalidInput(
                "manifest writer did does not match the verifying key".into(),
            ));
        }
        let key = VerifyingKey::from_bytes(&manifest.verifying_key).map_err(|_| {
            StoreError::InvalidInput("manifest verifying key is not ed25519".into())
        })?;
        if manifest.writer_did == self.writer_did() {
            return Err(StoreError::InvalidInput(
                "this store's writer key already matches the source; run vestige mesh fork-identity"
                    .into(),
            ));
        }
        let local_policy = self.policy.policy_hash();
        if manifest.policy_hash != local_policy {
            let seq = self.admit_mesh_write(StoreOp::PolicyMismatch {
                local_hash: local_policy,
                peer_hash: manifest.policy_hash,
            })?;
            return Ok(self.report(Some(seq), false, false, true, false));
        }
        if !self.mesh.grants.contains_key(&manifest.writer_did) {
            self.grant_writer(
                manifest.verifying_key,
                manifest.scopes.clone(),
                manifest.endpoint_binding.clone(),
                ctx,
            )?;
        }
        if self.mesh.quarantined.contains(&manifest.writer_did) {
            return Err(StoreError::InvalidInput(format!(
                "writer {} is quarantined",
                manifest.writer_did
            )));
        }
        let replica_dir = self.chain_dir(&fingerprint(&manifest.verifying_key));
        let mut replica = ReplicaLog::open(&replica_dir, key)?;
        if let Err(err) = replica.sync_from_dir(src) {
            if err.to_string().contains("equivocation") {
                let seq = self.record_equivocation(&manifest)?;
                return Ok(self.report(Some(seq), false, false, false, true));
            }
            return Err(err.into());
        }
        let frames = replica.read_frames()?;
        Self::verify_signed_head(&manifest, &frames)?;
        let (events, gate_seqs) = gate_events_of(&frames);
        let failures = check_peer_range(&events, &self.policy, &manifest.writer_did, &gate_seqs);
        if !failures.is_empty() {
            let seq = self.admit_mesh_write(StoreOp::DenyRange {
                writer_did: manifest.writer_did.clone(),
                failures,
            })?;
            return Ok(self.report(Some(seq), false, true, false, false));
        }
        let previous = self
            .mesh
            .merges
            .iter()
            .filter(|merge| merge.writer_did == manifest.writer_did)
            .map(|merge| merge.to_seq)
            .max()
            .unwrap_or(0);
        let head = frames.last().map_or(0, |frame| frame.seq);
        if head <= previous {
            return Ok(self.report(None, true, false, false, false));
        }
        let effects = admitted_effects(&manifest.writer_did, &frames);
        if effects
            .iter()
            .filter(|effect| effect.data_seq > previous)
            .all(|effect| is_mesh_receipt(&effect.op))
        {
            return Ok(self.report(None, true, false, false, false));
        }
        let hashes: Vec<[u8; 32]> = frames.iter().map(|frame| frame.payload_blake3).collect();
        let prev_count = usize::try_from(previous)
            .unwrap_or(usize::MAX)
            .min(hashes.len());
        let proof = consistency_proof(&hashes, prev_count);
        let old_root = merkle_root(hashes.get(..prev_count).unwrap_or(&hashes));
        let new_root = merkle_root(&hashes);
        if prev_count > 0
            && !verify_consistency(prev_count, hashes.len(), &old_root, &new_root, &proof)
        {
            let seq = self.record_equivocation(&manifest)?;
            return Ok(self.report(Some(seq), false, false, false, true));
        }
        let proof_hash = hash_nodes(&proof);
        let rederive_hash = hash32(
            &rederive_verdicts(&ReadLog { events: &events }, &self.policy)
                .map_err(|err| StoreError::Gate(err.to_string()))?
                .iter()
                .flat_map(|(seq, verdict)| {
                    let mut bytes = seq.to_le_bytes().to_vec();
                    bytes.push(verdict_byte(*verdict));
                    bytes
                })
                .collect::<Vec<_>>(),
        );
        let projected = self.project_with(Some(&(manifest.writer_did.clone(), head)));
        let conflicts: Vec<ClaimRef> = projected
            .conflicts
            .iter()
            .flat_map(|conflict| [conflict.left.clone(), conflict.right.clone()])
            .collect();
        let seq = self.admit_mesh_write(StoreOp::MergeChain {
            writer_did: manifest.writer_did.clone(),
            from_seq: previous.saturating_add(1),
            to_seq: head,
            signed_head: manifest.signed_head.clone(),
            consistency_proof_hash: proof_hash,
            rederive_hash,
            mesh_digest_after: projected.digest,
            conflicts,
        })?;
        self.record_new_conflicts(&projected)?;
        self.fold_peer_purges(&manifest.writer_did, &effects, previous)?;
        Ok(self.report(Some(seq), false, false, false, false))
    }

    /// Fork a new writer identity chain recording the current chain tail as fork genesis,
    /// atomically activating `mesh/fork-log` and swapping this live store handle onto it.
    pub fn fork_identity(&mut self) -> Result<String, StoreError> {
        let old_lock = self.begin_write_tx()?;
        let old_did = self.writer_did();
        let was_strict = self.strict_provenance;
        let frames = self.log.read_frames(1)?;
        let (seq, frame) = frames
            .last()
            .map_or((0, [0u8; 32]), |frame| (frame.seq, frame.frame_hash));
        let new_log = self.dir.join("mesh/fork-log");
        if new_log.exists() {
            return Err(StoreError::InvalidInput(
                "mesh/fork-log already exists".into(),
            ));
        }
        let export_dir = self.dir.join("mesh/fork-export");
        let _ = fs::remove_dir_all(&export_dir);
        self.export_chain(&export_dir)?;

        let meta_live = self.dir.join(super::META_NAME);
        let meta_pending = self.dir.join(format!("{}.pending", super::META_NAME));
        let meta_backup = self.dir.join("mesh/pre-fork-store.meta");
        if let Some(parent) = meta_backup.parent() {
            fs::create_dir_all(parent)?;
        }
        let had_meta = meta_live.exists();
        if had_meta {
            fs::rename(&meta_live, &meta_backup)?;
        }
        let _ = fs::remove_file(&meta_pending);

        let forked = (|| -> Result<StrataStore, StoreError> {
            let mut fresh =
                StrataStore::open_log_with_policy(&self.dir, &new_log, self.policy.clone())?;
            fresh.admit_mesh_write(StoreOp::ForkGenesis {
                derived_from_did: old_did,
                derived_from_seq: seq,
                derived_from_frame: frame,
            })?;
            fresh.import_chain(&export_dir, &mesh_grant_context())?;
            let active_path = self.dir.join(ACTIVE_WRITER);
            if let Some(parent) = active_path.parent() {
                fs::create_dir_all(parent)?;
            }
            let tmp_active = self
                .dir
                .join(format!("mesh/active-writer.{}.tmp", std::process::id()));
            write_private(&tmp_active, b"mesh/fork-log\n")?;
            fs::rename(&tmp_active, &active_path)?;
            if let Some(parent) = active_path.parent() {
                super::sync_dir(parent)?;
            }
            super::sync_dir(&self.dir)?;
            fresh.strict_provenance = was_strict;
            Ok(fresh)
        })();

        let _ = fs::remove_dir_all(&export_dir);
        match forked {
            Ok(fresh) => {
                let _ = fs::remove_file(&meta_backup);
                let new_did = fresh.writer_did();
                drop(old_lock);
                *self = fresh;
                Ok(new_did)
            }
            Err(err) => {
                let _ = fs::remove_dir_all(&new_log);
                if had_meta && meta_backup.exists() {
                    let _ = fs::rename(&meta_backup, &meta_live);
                }
                Err(err)
            }
        }
    }

    /// Record that a peer range failed re-derivation without folding it.
    pub fn deny_range(
        &mut self,
        writer_did: &str,
        failures: Vec<FrameFail>,
    ) -> Result<u64, StoreError> {
        self.admit_mesh_write(StoreOp::DenyRange {
            writer_did: writer_did.to_string(),
            failures,
        })
    }

    /// Record a scheduling index mismatch receipt.
    pub fn record_index_mismatch(
        &mut self,
        sender_did: &str,
        segment: u64,
        handle: &str,
    ) -> Result<u64, StoreError> {
        self.admit_mesh_write(StoreOp::IndexMismatch {
            sender_did: sender_did.to_string(),
            segment,
            handle: handle.to_string(),
        })
    }

    fn effect_index_has_receipt(&self, id: &str) -> bool {
        id.strip_prefix("eff-")
            .and_then(|rest| u64::from_str_radix(rest, 16).ok())
            .and_then(|seq| self.effect_by_seq(seq).ok().flatten())
            .is_some()
    }

    fn foreign_ids(&self, id: &str) -> Vec<String> {
        let mut found = Vec::new();
        let Ok(dirs) = fs::read_dir(self.dir.join("mesh/chains")) else {
            return found;
        };
        for entry in dirs.flatten() {
            let Some((did, frames)) = read_replica_entry(&entry.path()) else {
                continue;
            };
            if self.mesh.grants.contains_key(&did)
                && admitted_effects(&did, &frames)
                    .iter()
                    .any(|effect| effect_names(&effect.op, id))
            {
                found.push(canonical_handle(&did, id));
            }
        }
        found.sort();
        found.dedup();
        found
    }

    fn report(
        &self,
        receipt_seq: Option<u64>,
        receipt_only: bool,
        denied: bool,
        policy_mismatch: bool,
        equivocation: bool,
    ) -> ImportReport {
        ImportReport {
            receipt_seq,
            mesh_digest: self.mesh_digest(),
            receipt_only,
            denied,
            policy_mismatch,
            equivocation,
        }
    }

    fn record_equivocation(&mut self, manifest: &ChainManifest) -> Result<u64, StoreError> {
        let previous = self
            .mesh
            .merges
            .iter()
            .rev()
            .find(|merge| merge.writer_did == manifest.writer_did)
            .map_or_else(Vec::new, |merge| merge.signed_head.clone());
        self.admit_mesh_write(StoreOp::Equivocation {
            writer_did: manifest.writer_did.clone(),
            head_a: previous,
            head_b: manifest.signed_head.clone(),
        })
    }

    fn verify_signed_head(
        manifest: &ChainManifest,
        frames: &[FrameRecord],
    ) -> Result<(), StoreError> {
        let wire = HeadWire::try_from_slice(&manifest.signed_head).map_err(|err| {
            StoreError::InvalidInput(format!("signed head does not decode: {err}"))
        })?;
        let head = SignedHead {
            seq: wire.seq,
            frame_hash: wire.frame_hash,
            merkle_root: wire.merkle_root,
            signature: wire.signature,
        };
        let key = VerifyingKey::from_bytes(&manifest.verifying_key)
            .map_err(|_| StoreError::InvalidInput("verifying key is not ed25519".into()))?;
        if !verify_head(&key, &head) {
            return Err(StoreError::InvalidInput(
                "signed head does not verify under the pinned key".into(),
            ));
        }
        let hashes: Vec<[u8; 32]> = frames.iter().map(|frame| frame.payload_blake3).collect();
        if merkle_root(&hashes) != head.merkle_root {
            return Err(StoreError::InvalidInput(
                "signed head merkle root does not match the frames".into(),
            ));
        }
        let (seq, frame_hash) = frames
            .last()
            .map_or((0, [0u8; 32]), |f| (f.seq, f.frame_hash));
        if head.seq != seq || head.frame_hash != frame_hash {
            return Err(StoreError::InvalidInput(
                "signed head does not name the chain tail".into(),
            ));
        }
        Ok(())
    }

    fn record_new_conflicts(&mut self, projected: &MeshProjection) -> Result<(), StoreError> {
        for conflict in &projected.conflicts {
            let already = self.mesh.conflicts.iter().any(|note| {
                note.left.frame_hash == conflict.left.frame_hash
                    && note.right.frame_hash == conflict.right.frame_hash
            });
            if !already {
                self.admit_mesh_write(StoreOp::ConflictRecord {
                    subject_id: conflict.subject_id.clone(),
                    field_id: conflict.field_id.clone(),
                    left: conflict.left.clone(),
                    right: conflict.right.clone(),
                })?;
            }
        }
        Ok(())
    }

    fn fold_peer_purges(
        &mut self,
        writer: &str,
        effects: &[EffectIn],
        previous: u64,
    ) -> Result<(), StoreError> {
        for effect in effects.iter().filter(|e| e.data_seq > previous) {
            if let StoreOp::PurgeTombstone { memory_id } = &effect.op {
                self.admit_mesh_write(StoreOp::TombstoneReceipt {
                    memory_id: memory_id.clone(),
                    writer_did: writer.to_string(),
                    peer_seq: effect.data_seq,
                })?;
            }
        }
        Ok(())
    }

    fn admit_mesh_write(&mut self, op: StoreOp) -> Result<u64, StoreError> {
        self.admit_mesh(op, action_kind::WRITE, &AdmissionContext::default())
    }

    fn admit_mesh(
        &mut self,
        op: StoreOp,
        kind: u8,
        ctx: &AdmissionContext,
    ) -> Result<u64, StoreError> {
        let params = (kind == action_kind::GRANT)
            .then(|| mesh_grant_params(ctx))
            .flatten();
        let (effect_seq, _) = self.admit_write_with_params(op, kind, Vec::new(), params)?;
        if let Some(note) = self.mesh.merges.last_mut()
            && note.effect_seq == 0
        {
            note.effect_seq = effect_seq;
        }
        if let Some(note) = self.mesh.conflicts.last_mut()
            && note.effect_seq == 0
        {
            note.effect_seq = effect_seq;
        }
        Ok(effect_seq)
    }

    fn chain_dir(&self, fp: &str) -> PathBuf {
        self.dir.join("mesh/chains").join(fp)
    }

    fn project(&self) -> MeshProjection {
        self.project_with(None)
    }

    fn project_with(&self, extra: Option<&(String, u64)>) -> MeshProjection {
        fold_chains(&self.chains(extra))
    }

    fn chains(&self, extra: Option<&(String, u64)>) -> Vec<ChainIn> {
        let local_frames = match self.log.read_frames(1) {
            Ok(f) => f,
            Err(err) => {
                eprintln!("strata-mesh: local durable log read failed in chains(): {err}");
                Vec::new()
            }
        };
        let mut chains = vec![ChainIn {
            writer: self.writer_did(),
            frames: local_frames,
            admitted_to: u64::MAX,
        }];
        if let Ok(entries) = fs::read_dir(self.dir.join("mesh/chains")) {
            for entry in entries.flatten() {
                let Some((did, frames)) = read_replica_entry(&entry.path()) else {
                    continue;
                };
                if !self.mesh.grants.contains_key(&did) || self.mesh.quarantined.contains(&did) {
                    continue;
                }
                let mut admitted = self
                    .mesh
                    .merges
                    .iter()
                    .filter(|merge| merge.writer_did == did)
                    .map(|merge| merge.to_seq)
                    .max()
                    .unwrap_or(0);
                if let Some((writer, to)) = extra
                    && writer == &did
                {
                    admitted = admitted.max(*to);
                }
                chains.push(ChainIn {
                    writer: did,
                    frames,
                    admitted_to: admitted,
                });
            }
        }
        chains
    }
}

fn effect_names(op: &StoreOp, id: &str) -> bool {
    match op {
        StoreOp::UpsertNode { record } => record.id == id,
        StoreOp::AssertClaim { subject_id, .. } => subject_id == id,
        _ => false,
    }
}

fn read_manifest(src: &Path) -> Result<ChainManifest, StoreError> {
    ChainManifest::try_from_slice(&fs::read(src.join(MANIFEST))?)
        .map_err(|err| StoreError::InvalidInput(format!("chain manifest does not decode: {err}")))
}

fn seg_files(dir: &Path) -> Result<Vec<PathBuf>, StoreError> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("seg") {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

fn data_key_path(dir: &Path, memory_id: &str) -> Result<PathBuf, StoreError> {
    if memory_id.is_empty()
        || !memory_id
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || ch == '.')
    {
        return Err(StoreError::InvalidInput(
            "memory id is not a safe data-key filename".into(),
        ));
    }
    Ok(dir.join("mesh/keys").join(memory_id))
}

fn destroy_data_key(dir: &Path, memory_id: &str) {
    if let Ok(path) = data_key_path(dir, memory_id) {
        let _ = fs::remove_file(path);
    }
}

fn write_private(path: &Path, bytes: &[u8]) -> Result<(), StoreError> {
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn hash_nodes(nodes: &[[u8; 32]]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    for node in nodes {
        hasher.update(node);
    }
    *hasher.finalize().as_bytes()
}

fn verdict_byte(verdict: Verdict) -> u8 {
    match verdict {
        Verdict::Allow => 0,
        Verdict::Deny => 1,
        Verdict::Hold => 2,
    }
}

fn gate_events_of(frames: &[FrameRecord]) -> (Vec<GateEvent>, HashMap<u64, u64>) {
    let mut events = Vec::new();
    let mut log_seq = HashMap::new();
    let mut gate_seq = 0u64;
    for frame in frames {
        let Some(kind) = RecordKind::from_u8(frame.kind) else {
            continue;
        };
        log_seq.insert(gate_seq, frame.seq);
        events.push(GateEvent {
            seq: gate_seq,
            kind,
            payload: frame.payload.clone(),
        });
        gate_seq += 1;
    }
    (events, log_seq)
}

fn admitted_effects(writer: &str, frames: &[FrameRecord]) -> Vec<EffectIn> {
    let mut tracker = GateAdmissionTracker::default();
    let mut pending: HashMap<[u8; 32], VecDeque<u64>> = HashMap::new();
    let mut out = Vec::new();
    for frame in frames {
        if let Some(kind) = RecordKind::from_u8(frame.kind) {
            if let Some(adm) = tracker.observe(kind, frame.seq, &frame.payload) {
                pending
                    .entry(adm.payload_digest)
                    .or_default()
                    .push_back(adm.effect_gate_seq);
            }
        } else if frame.kind == crate::store::KIND_STORE_WRITE
            && let WritePayload::StoreOp(op) = classify_write_payload(&frame.payload)
            && pending
                .get_mut(&hash32(&frame.payload))
                .and_then(VecDeque::pop_front)
                .is_some()
        {
            out.push(EffectIn {
                writer: writer.to_string(),
                op,
                data_seq: frame.seq,
                frame_hash: frame.frame_hash,
            });
        }
    }
    out
}

fn owned_included(chain: &ChainIn) -> Vec<EffectIn> {
    let effects = admitted_effects(&chain.writer, &chain.frames);
    let head = effects.last().map_or(0, |effect| effect.data_seq);
    let through = if chain.admitted_to == u64::MAX
        || effects
            .iter()
            .filter(|effect| effect.data_seq > chain.admitted_to)
            .all(|effect| is_mesh_receipt(&effect.op))
    {
        head
    } else {
        chain.admitted_to
    };
    effects
        .into_iter()
        .filter(|effect| effect.data_seq <= through)
        .collect()
}

struct Ready {
    frame: [u8; 32],
    writer: String,
    seq: u64,
    index: usize,
}

impl PartialEq for Ready {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Ready {}
impl PartialOrd for Ready {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Ready {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .frame
            .cmp(&self.frame)
            .then(other.writer.cmp(&self.writer))
            .then(other.seq.cmp(&self.seq))
            .then(other.index.cmp(&self.index))
    }
}

fn fold_chains(chains: &[ChainIn]) -> MeshProjection {
    let mut effects = Vec::new();
    let mut frontier = BTreeMap::new();
    for chain in chains {
        let included = owned_included(chain);
        if let Some(last) = included.last() {
            frontier.insert(chain.writer.clone(), last.data_seq);
        } else if chain.admitted_to == u64::MAX {
            frontier.insert(chain.writer.clone(), 0);
        }
        effects.extend(included);
    }
    let (order, forward) = linearize(&effects);
    let mut nodes: BTreeMap<String, [u8; 32]> = BTreeMap::new();
    let mut live: HashMap<String, bool> = HashMap::new();
    let mut by_content: HashMap<(String, [u8; 32]), (String, [u8; 32])> = HashMap::new();
    let mut cards: HashMap<(String, u64), String> = HashMap::new();
    let mut reinforcements = Vec::new();
    let mut edges = Vec::new();
    let mut intentions = BTreeMap::new();
    let mut anchors = BTreeMap::new();
    let mut claims = Vec::new();
    let mut edge_items = Vec::new();
    let mut fsrs = State::default();
    let mut reviewed_at: HashMap<u64, i64> = HashMap::new();
    let mut review_counts: HashMap<u64, u32> = HashMap::new();
    let mut ordinal = 0u64;

    for &index in &order {
        let Some(effect) = effects.get(index) else {
            continue;
        };
        if is_mesh_receipt(&effect.op) {
            continue;
        }
        ordinal += 1;
        match &effect.op {
            StoreOp::UpsertNode { record } => {
                let qualified = canonical_handle(&effect.writer, &record.id);
                let chash = canonical_hash(&record.content);
                if nodes.contains_key(&qualified) {
                    nodes.insert(qualified.clone(), chash);
                    live.insert(qualified, record.is_live());
                } else if let Some((kept, earlier)) = by_content
                    .get(&(record.scope.clone(), chash))
                    .filter(|(kept, _)| live.get(kept).copied().unwrap_or(false))
                    .cloned()
                {
                    reinforcements.push(Reinforcement {
                        kept: kept.clone(),
                        later_writer: effect.writer.clone(),
                        later_seq: effect.data_seq,
                        earlier_frame: earlier,
                        later_frame: effect.frame_hash,
                    });
                    cards.insert((effect.writer.clone(), handle_of(&record.id)), kept.clone());
                    fold_mesh_review(
                        &mut fsrs,
                        &mut review_counts,
                        handle_of(&kept),
                        INGEST_RATING,
                        ordinal,
                        record.kernel_id,
                    );
                } else {
                    nodes.insert(qualified.clone(), chash);
                    live.insert(qualified.clone(), record.is_live());
                    by_content.insert(
                        (record.scope.clone(), chash),
                        (qualified.clone(), effect.frame_hash),
                    );
                    cards.insert(
                        (effect.writer.clone(), handle_of(&record.id)),
                        qualified.clone(),
                    );
                    fold_mesh_review(
                        &mut fsrs,
                        &mut review_counts,
                        handle_of(&qualified),
                        INGEST_RATING,
                        ordinal,
                        record.kernel_id,
                    );
                }
            }
            StoreOp::ReviewNode {
                card_id,
                rating,
                reviewed_at_ms,
            } => {
                if let Some(kept) = cards.get(&(effect.writer.clone(), *card_id)) {
                    let handle = handle_of(kept);
                    fold_mesh_review(
                        &mut fsrs,
                        &mut review_counts,
                        handle,
                        *rating,
                        ordinal,
                        ALGO_V4,
                    );
                    if let Some(ms) = reviewed_at_ms {
                        reviewed_at.insert(handle, *ms);
                    }
                }
            }
            StoreOp::SaveEdge { edge } => {
                let source = qualify(&effect.writer, &edge.source_id, &cards);
                let target = qualify(&effect.writer, &edge.target_id, &cards);
                edges.push((source, target, edge.link_type.clone()));
                edge_items.push((
                    index,
                    edge.link_type.clone(),
                    edge.source_id.clone(),
                    edge.target_id.clone(),
                ));
            }
            StoreOp::SaveEdges { edges: batch } => {
                for edge in batch {
                    let source = qualify(&effect.writer, &edge.source_id, &cards);
                    let target = qualify(&effect.writer, &edge.target_id, &cards);
                    edges.push((source, target, edge.link_type.clone()));
                    edge_items.push((
                        index,
                        edge.link_type.clone(),
                        edge.source_id.clone(),
                        edge.target_id.clone(),
                    ));
                }
            }
            StoreOp::AssertClaim {
                subject_id,
                field_id,
                value,
                valid_from_ms,
                valid_until_ms,
            } => claims.push(ClaimAt {
                index,
                writer: effect.writer.clone(),
                seq: effect.data_seq,
                frame: effect.frame_hash,
                subject: subject_id.clone(),
                field: field_id.clone(),
                value: value.clone(),
                from: *valid_from_ms,
                until: *valid_until_ms,
            }),
            StoreOp::UpsertIntentions { records } => {
                for record in records {
                    intentions.insert(
                        canonical_handle(&effect.writer, &record.id),
                        hash32(&borsh_bytes(record)),
                    );
                }
            }
            StoreOp::RecordAnchors { anchors: rows }
            | StoreOp::ReplaceAnchors { anchors: rows, .. } => {
                for anchor in rows {
                    anchors.insert(
                        canonical_handle(&effect.writer, &anchor.id),
                        hash32(&borsh_bytes(anchor)),
                    );
                }
            }
            StoreOp::SupersedeNode { id, .. } => {
                live.insert(canonical_handle(&effect.writer, id), false);
            }
            StoreOp::PurgeTombstone { memory_id } => {
                let qualified = canonical_handle(&effect.writer, memory_id);
                nodes.remove(&qualified);
                live.insert(qualified, false);
            }
            _ => {}
        }
    }

    let conflicts = open_conflicts(&claims, &edge_items, &forward);
    reinforcements.sort_by(|a, b| {
        a.kept
            .cmp(&b.kept)
            .then(a.later_frame.cmp(&b.later_frame))
            .then(a.earlier_frame.cmp(&b.earlier_frame))
    });
    let mut reviewed_vec: Vec<(u64, i64)> = reviewed_at.into_iter().collect();
    reviewed_vec.sort_unstable_by_key(|&(k, _)| k);
    let projection = ProjectionBytes {
        nodes: nodes
            .iter()
            .filter(|(id, _)| live.get(*id).copied().unwrap_or(true))
            .map(|(id, hash)| (id.as_str(), *hash))
            .collect(),
        edges: &edges,
        fsrs_root: strata::kernel::checkpoint::state_root(&fsrs),
        reviewed_at: reviewed_vec,
        intentions: intentions.into_iter().collect(),
        anchors: anchors.into_iter().collect(),
        conflicts: conflicts
            .iter()
            .map(|c| (c.left.frame_hash, c.right.frame_hash))
            .collect(),
        reinforcements: reinforcements
            .iter()
            .map(|item| (item.kept.clone(), item.earlier_frame, item.later_frame))
            .collect(),
    };
    let digest = hash32(&borsh_bytes(&projection));
    MeshProjection {
        digest,
        frontier,
        nodes,
        reinforcements,
        conflicts,
        review_counts,
    }
}

struct ClaimAt {
    index: usize,
    writer: String,
    seq: u64,
    frame: [u8; 32],
    subject: String,
    field: String,
    value: Vec<u8>,
    from: i64,
    until: i64,
}

fn qualify(writer: &str, id: &str, cards: &HashMap<(String, u64), String>) -> String {
    if let Some(kept) = cards.get(&(writer.to_string(), handle_of(id))) {
        return kept.clone();
    }
    if id.contains('/') {
        id.to_string()
    } else {
        canonical_handle(writer, id)
    }
}

fn fold_mesh_review(
    state: &mut State,
    counts: &mut HashMap<u64, u32>,
    card: u64,
    rating: u8,
    ordinal: u64,
    algo_version: u32,
) {
    let event = CardEvent::Review(ReviewEvent {
        card_id: card,
        rating,
        event_seq: ordinal,
    });
    let ver = if strata::kernel::fsrs::is_known_algo_version(algo_version) {
        algo_version
    } else {
        ALGO_V4
    };
    if let Ok(kernel) = Kernel::<CardEvent>::for_version(ver) {
        kernel.apply(state, &event);
        *counts.entry(card).or_default() += 1;
    }
}

fn open_conflicts(
    claims: &[ClaimAt],
    edges: &[(usize, String, String, String)],
    forward: &[Vec<usize>],
) -> Vec<OpenConflict> {
    let mut out = Vec::new();
    let mut by_key: HashMap<(&str, &str), Vec<&ClaimAt>> = HashMap::new();
    for c in claims {
        by_key
            .entry((c.subject.as_str(), c.field.as_str()))
            .or_default()
            .push(c);
    }
    let closing_by_idx: Vec<&(usize, String, String, String)> = edges
        .iter()
        .filter(|(_, kind, _, _)| kind == "corrects" || kind == "supersedes")
        .collect();

    for ((subject, _), group) in by_key {
        if group.len() < 2 {
            continue;
        }
        let subject_edges: Vec<usize> = closing_by_idx
            .iter()
            .filter(|(_, _, source, target)| mentions(subject, source) || mentions(subject, target))
            .map(|(index, _, _, _)| *index)
            .collect();
        for (i, &left) in group.iter().enumerate() {
            for &right in group.iter().skip(i + 1) {
                if left.value == right.value
                    || !(left.from <= right.until && right.from <= left.until)
                    || reaches(left.index, right.index, forward)
                    || reaches(right.index, left.index, forward)
                    || subject_edges.iter().any(|&idx| {
                        reaches(left.index, idx, forward) && reaches(right.index, idx, forward)
                    })
                {
                    continue;
                }
                let (first, second) = if left.frame <= right.frame {
                    (left, right)
                } else {
                    (right, left)
                };
                out.push(OpenConflict {
                    subject_id: left.subject.clone(),
                    field_id: left.field.clone(),
                    left: ClaimRef {
                        writer_did: first.writer.clone(),
                        seq: first.seq,
                        frame_hash: first.frame,
                    },
                    right: ClaimRef {
                        writer_did: second.writer.clone(),
                        seq: second.seq,
                        frame_hash: second.frame,
                    },
                });
            }
        }
    }
    out.sort_by(|a, b| {
        a.left
            .frame_hash
            .cmp(&b.left.frame_hash)
            .then(a.right.frame_hash.cmp(&b.right.frame_hash))
    });
    out
}

fn mentions(subject: &str, endpoint: &str) -> bool {
    endpoint == subject
        || endpoint
            .strip_suffix(subject)
            .is_some_and(|prefix| prefix.ends_with('/'))
}

fn reaches(from: usize, to: usize, forward: &[Vec<usize>]) -> bool {
    let mut seen = vec![false; forward.len()];
    let mut stack = vec![from];
    while let Some(node) = stack.pop() {
        if node == to {
            return true;
        }
        if seen.get(node).copied().unwrap_or(true) {
            continue;
        }
        if let Some(slot) = seen.get_mut(node) {
            *slot = true;
        }
        if let Some(next) = forward.get(node) {
            stack.extend(next);
        }
    }
    false
}

fn linearize(effects: &[EffectIn]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut forward = vec![Vec::new(); effects.len()];
    let mut indegree = vec![0usize; effects.len()];
    let mut last_of: HashMap<&str, usize> = HashMap::new();
    let mut by_writer: HashMap<&str, Vec<(u64, usize)>> = HashMap::new();
    for (index, effect) in effects.iter().enumerate() {
        let writer = effect.writer.as_str();
        if let Some(prev) = last_of.insert(writer, index) {
            if let Some(adj) = forward.get_mut(prev) {
                adj.push(index);
            }
            if let Some(deg) = indegree.get_mut(index) {
                *deg += 1;
            }
        }
        by_writer
            .entry(writer)
            .or_default()
            .push((effect.data_seq, index));
    }
    for (index, effect) in effects.iter().enumerate() {
        if let StoreOp::MergeChain {
            writer_did,
            from_seq,
            to_seq,
            ..
        } = &effect.op
            && let Some(list) = by_writer.get(writer_did.as_str())
        {
            for &(data_seq, other) in list {
                if data_seq >= *from_seq && data_seq <= *to_seq && other != index {
                    if let Some(adj) = forward.get_mut(other) {
                        adj.push(index);
                    }
                    if let Some(deg) = indegree.get_mut(index) {
                        *deg += 1;
                    }
                }
            }
        }
    }
    let mut heap = BinaryHeap::new();
    for (index, effect) in effects.iter().enumerate() {
        if indegree.get(index).copied() == Some(0) {
            heap.push(Ready {
                frame: effect.frame_hash,
                writer: effect.writer.clone(),
                seq: effect.data_seq,
                index,
            });
        }
    }
    let mut order = Vec::with_capacity(effects.len());
    while let Some(ready) = heap.pop() {
        order.push(ready.index);
        for &next in forward
            .get(ready.index)
            .map_or([].as_slice(), Vec::as_slice)
        {
            if let Some(deg) = indegree.get_mut(next) {
                *deg = deg.saturating_sub(1);
                if *deg == 0
                    && let Some(effect) = effects.get(next)
                {
                    heap.push(Ready {
                        frame: effect.frame_hash,
                        writer: effect.writer.clone(),
                        seq: effect.data_seq,
                        index: next,
                    });
                }
            }
        }
    }
    if order.len() != effects.len() {
        let mut seen = vec![false; effects.len()];
        for &idx in &order {
            if let Some(slot) = seen.get_mut(idx) {
                *slot = true;
            }
        }
        order
            .extend((0..effects.len()).filter(|&index| !seen.get(index).copied().unwrap_or(false)));
    }
    (order, forward)
}

fn borsh_bytes<T: BorshSerialize>(value: &T) -> Vec<u8> {
    match borsh::to_vec(value) {
        Ok(bytes) => bytes,
        Err(err) => panic!("strata-mesh: borsh serialization failed: {err}"),
    }
}
