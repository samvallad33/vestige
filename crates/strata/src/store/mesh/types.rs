//! Shared mesh data structures, writer DID helpers, and manifest/projection types.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use borsh::{BorshDeserialize, BorshSerialize};

use crate::store::AdmissionContext;
use crate::store::op::{ClaimRef, FrameFail, StoreOp};

use super::peer::destroy_data_key;

pub(super) const MANIFEST: &str = "chain.manifest";
pub(super) const KEY_FILE: &str = "strata.key";
pub(super) const ACTIVE_WRITER: &str = "mesh/active-writer";
pub(super) const DATA_KEY_DOMAIN: &[u8] = b"vestige.mesh.data-key.v1\0";
const B58_ALPHABET: &[u8; 58] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
const ED25519_MULTICODEC_PREFIX: [u8; 2] = [0xED, 0x01];

pub(crate) fn active_log_dir(dir: &Path) -> PathBuf {
    let Ok(text) = fs::read_to_string(dir.join(ACTIVE_WRITER)) else {
        return dir.join(crate::store::store::LOG_DIR);
    };
    let rel = text.trim();
    if rel.is_empty() || rel.starts_with('/') || rel.contains("..") || rel.contains('\\') {
        return dir.join(crate::store::store::LOG_DIR);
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
        rule_id: Some(crate::store::RULE_MESH_GRANT.to_string()),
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
    pub(super) grants: BTreeMap<String, PinnedGrant>,
    pub(super) merges: Vec<MergeNote>,
    pub(super) conflicts: Vec<ConflictNote>,
    pub(super) quarantined: BTreeSet<String>,
    pub(super) tombstones: Vec<String>,
    pub(super) forks: Vec<ForkNote>,
    pub(super) policy_mismatches: Vec<([u8; 32], [u8; 32])>,
    pub(super) denies: Vec<(String, Vec<FrameFail>)>,
    pub(super) index_mismatches: Vec<(String, u64, String)>,
}

#[derive(Debug, Clone)]
pub(super) struct PinnedGrant {
    pub(super) verifying_key: [u8; 32],
    pub(super) policy_hash: [u8; 32],
    pub(super) scopes: Vec<String>,
    pub(super) endpoint_binding: Vec<u8>,
}

#[derive(Debug, Clone)]
pub(super) struct MergeNote {
    pub(super) writer_did: String,
    pub(super) from_seq: u64,
    pub(super) to_seq: u64,
    pub(super) effect_seq: u64,
    pub(super) signed_head: Vec<u8>,
}

#[derive(Debug, Clone)]
pub(super) struct ConflictNote {
    pub(super) subject_id: String,
    pub(super) field_id: String,
    pub(super) left: ClaimRef,
    pub(super) right: ClaimRef,
    pub(super) effect_seq: u64,
}

#[derive(Debug, Clone)]
#[expect(
    clippy::struct_field_names,
    reason = "fork genesis log record uses explicit derived_from_* provenance fields"
)]
pub(super) struct ForkNote {
    pub(super) derived_from_did: String,
    pub(super) derived_from_seq: u64,
    pub(super) derived_from_frame: [u8; 32],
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
    pub review_counts: std::collections::HashMap<u64, u32>,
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
pub(super) struct HeadWire {
    pub(super) seq: u64,
    pub(super) frame_hash: [u8; 32],
    pub(super) merkle_root: [u8; 32],
    pub(super) signature: [u8; 64],
}

#[derive(BorshSerialize)]
pub(super) struct ProjectionBytes<'a> {
    pub(super) nodes: Vec<(&'a str, [u8; 32])>,
    pub(super) edges: &'a [(String, String, String)],
    pub(super) fsrs_root: [u8; 32],
    pub(super) reviewed_at: Vec<(u64, i64)>,
    pub(super) intentions: Vec<(String, [u8; 32])>,
    pub(super) anchors: Vec<(String, [u8; 32])>,
    pub(super) conflicts: Vec<([u8; 32], [u8; 32])>,
    pub(super) reinforcements: Vec<(String, [u8; 32], [u8; 32])>,
}

pub(super) struct ChainIn {
    pub(super) writer: String,
    pub(super) frames: Vec<strata::FrameRecord>,
    pub(super) admitted_to: u64,
}

pub(super) struct EffectIn {
    pub(super) writer: String,
    pub(super) op: StoreOp,
    pub(super) data_seq: u64,
    pub(super) frame_hash: [u8; 32],
}
