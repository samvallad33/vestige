//! Sub-millisecond content-defined Prolly/MST snapshots, L1/L2 succinct Rank/Select
//! and Elias-Fano edge compression, HeavyKeeper sketches, `t`-of-`n` Ed25519 quorum receipts,
//! and TPM 2.0 / ATECC608 hardware Root-of-Trust descriptor verification.

mod prolly;
mod quorum_rot;
mod succinct;

pub use prolly::{ProllyMergeResult, ProllyPage, ProllySnapshot, ProllyTree};
pub use quorum_rot::{
    FrostThresholdReceipt, HardwareRotDescriptor, HardwareRotKind, QuorumSignerShare,
};
pub use succinct::{EliasFano, HeavyKeeperTopK, SuccinctBitVec};

/// Errors emitted by `prolly_frost` verification and snapshot rollback operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProllyFrostError {
    /// Requested snapshot version does not exist in history.
    SnapshotNotFound(u64),
    /// Content-addressed page referenced by a snapshot is missing from the page store.
    MissingPage([u8; 32]),
    /// Signer threshold cannot be zero or exceed unique signers provided.
    InsufficientQuorum { required: usize, verified: usize },
    /// Duplicate signer index or verifying key rejected before threshold counting.
    DuplicateSigner,
    /// Invalid Ed25519 key or signature bytes or cryptographic verification failure.
    InvalidSignature,
    /// Unsorted sequence passed to monotone Elias-Fano encoder.
    UnsortedMonotoneSequence,
    /// Hardware RoT descriptor failed domain attestation.
    InvalidRotAttestation,
}
