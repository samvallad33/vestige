#![forbid(unsafe_code)]

//! Signed writer provenance frame verification and per-writer hash-chain folding.

use std::collections::BTreeMap;

use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};

use crate::did_key_from_ed25519_public_key;

/// 32-byte mesh digest type.
pub type Hash32 = [u8; 32];

/// Genesis predecessor hash (32 zero bytes).
pub const GENESIS_PREV_HASH: Hash32 = [0u8; 32];

const PAYLOAD_DOMAIN: &[u8] = b"strata.provenance.payload.v1\0";
const FRAME_DOMAIN: &[u8] = b"strata.provenance.signed-frame.v1\0";

/// 32-byte Ed25519 verifying key of one writer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WriterId(pub [u8; 32]);

impl WriterId {
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    pub fn did(self) -> String {
        did_key_from_ed25519_public_key(&self.0)
    }
}

/// Cryptographic verification failure reason for [`SignedWriterFrame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameVerifyError {
    pub reason: &'static str,
}

/// One signed provenance frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedWriterFrame {
    pub writer_id: WriterId,
    pub seq: u64,
    pub lamport: u64,
    pub timestamp_ms: u64,
    pub prev_hash: Hash32,
    pub payload_digest: Hash32,
    pub frame_digest: Hash32,
    pub signature: Vec<u8>,
    pub payload: Vec<u8>,
}

impl SignedWriterFrame {
    pub fn compute_payload_digest(payload: &[u8]) -> Hash32 {
        let mut hasher = blake3::Hasher::new();
        hasher.update(PAYLOAD_DOMAIN);
        hasher.update(payload);
        *hasher.finalize().as_bytes()
    }

    pub fn compute_frame_digest(
        writer_id: &WriterId,
        seq: u64,
        lamport: u64,
        timestamp_ms: u64,
        prev_hash: &Hash32,
        payload_digest: &Hash32,
    ) -> Hash32 {
        let mut hasher = blake3::Hasher::new();
        hasher.update(FRAME_DOMAIN);
        hasher.update(writer_id.as_bytes());
        hasher.update(&seq.to_le_bytes());
        hasher.update(&lamport.to_le_bytes());
        hasher.update(&timestamp_ms.to_le_bytes());
        hasher.update(prev_hash);
        hasher.update(payload_digest);
        *hasher.finalize().as_bytes()
    }

    pub fn verify_cryptography(&self) -> Result<(), FrameVerifyError> {
        if Self::compute_payload_digest(&self.payload) != self.payload_digest {
            return Err(FrameVerifyError {
                reason: "payload_digest",
            });
        }
        let expected_frame = Self::compute_frame_digest(
            &self.writer_id,
            self.seq,
            self.lamport,
            self.timestamp_ms,
            &self.prev_hash,
            &self.payload_digest,
        );
        if expected_frame != self.frame_digest {
            return Err(FrameVerifyError {
                reason: "frame_digest",
            });
        }
        let key =
            VerifyingKey::from_bytes(self.writer_id.as_bytes()).map_err(|_| FrameVerifyError {
                reason: "writer_id",
            })?;
        let sig_bytes: [u8; 64] =
            self.signature
                .as_slice()
                .try_into()
                .map_err(|_| FrameVerifyError {
                    reason: "signature_len",
                })?;
        key.verify(&self.frame_digest, &Signature::from_bytes(&sig_bytes))
            .map_err(|_| FrameVerifyError {
                reason: "signature",
            })
    }
}

/// Refused provenance frame receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EquivocationReceipt {
    pub writer_id: WriterId,
    pub seq: u64,
    pub frame_digest: Hash32,
    pub reason: String,
}

/// Last admitted provenance frame tip for one writer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriterChainTip {
    pub writer_id: WriterId,
    pub writer_did: String,
    pub seq: u64,
    pub frame_digest: Hash32,
}

/// Per-writer chain admission fold result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriterChainFold {
    pub admitted_frames: Vec<SignedWriterFrame>,
    pub equivocations: Vec<EquivocationReceipt>,
    pub tips: Vec<WriterChainTip>,
}

/// Admit frames whose signature verifies and whose `prev_hash` extends each writer's admitted tip.
pub fn fold_writer_chains(frames: &[SignedWriterFrame]) -> WriterChainFold {
    let mut by_writer: BTreeMap<WriterId, Vec<&SignedWriterFrame>> = BTreeMap::new();
    for frame in frames {
        by_writer.entry(frame.writer_id).or_default().push(frame);
    }

    let mut admitted_frames = Vec::new();
    let mut equivocations = Vec::new();
    let mut tips = Vec::new();

    for (writer_id, mut group) in by_writer {
        group.sort_by_key(|frame| (frame.seq, frame.frame_digest));
        let mut tip_hash = GENESIS_PREV_HASH;
        let mut admitted_here = Vec::new();
        for frame in group {
            if let Err(err) = frame.verify_cryptography() {
                equivocations.push(EquivocationReceipt {
                    writer_id,
                    seq: frame.seq,
                    frame_digest: frame.frame_digest,
                    reason: err.reason.to_owned(),
                });
                continue;
            }
            if frame.prev_hash != tip_hash {
                equivocations.push(EquivocationReceipt {
                    writer_id,
                    seq: frame.seq,
                    frame_digest: frame.frame_digest,
                    reason: "prev_hash does not extend the admitted tip".to_owned(),
                });
                continue;
            }
            admitted_here.push(frame.clone());
            tip_hash = frame.frame_digest;
        }
        if let Some(last) = admitted_here.last() {
            tips.push(WriterChainTip {
                writer_id,
                writer_did: writer_id.did(),
                seq: last.seq,
                frame_digest: last.frame_digest,
            });
        }
        admitted_frames.extend(admitted_here);
    }

    WriterChainFold {
        admitted_frames,
        equivocations,
        tips,
    }
}
