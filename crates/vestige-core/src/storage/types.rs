//! Shared storage type definitions available in every build mode.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::memory::KnowledgeNode;
use crate::neuroscience::{DecayFunction, SynapticTag};
pub use crate::storage::receipt_attestation::{ChainEntry, DsseEnvelope, TrustedSigningKey};
use crate::storage::receipt_attestation::{
    DisclosureMapping, ReceiptAttestationV1, SignedReceiptAttestation, VerificationReport,
};
use crate::trace::{MemoryPr, Receipt};

#[path = "types/composition.rs"]
mod composition;
#[path = "types/portable.rs"]
mod portable;
#[path = "types/records.rs"]
mod records;
#[path = "types/replay.rs"]
mod replay;
pub use composition::*;
pub use portable::*;
pub use records::*;
pub use replay::*;

/// Storage error type.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum StorageError {
    #[error("Database error: {0}")]
    Database(String),
    #[error("Node not found: {0}")]
    NotFound(String),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid timestamp: {0}")]
    InvalidTimestamp(String),
    #[error("Initialization error: {0}")]
    Init(String),
    #[error("{0}")]
    Refused(String),
    #[error(
        "Refused to store probable credential(s): {kinds:?}. Secret bytes were not stored, logged, or returned. Redact the value or use an explicit allow-secrets override only when intentional."
    )]
    SecretDetected { kinds: Vec<String> },
    #[error("Invalid memory scope: {0}")]
    InvalidScope(String),
    #[error("Invalid typed edge: {0}")]
    InvalidEdge(String),
    #[error("Invalid embedding profile: {0}")]
    InvalidEmbeddingProfile(String),
    #[error(
        "v3 SQLite store at {path} (schema version {schema_version}) cannot be opened by 4.0. hint: {hint}"
    )]
    V3StoreNeedsMigration {
        path: String,
        schema_version: u32,
        hint: String,
    },
}

/// Storage result type.
pub type Result<T> = std::result::Result<T, StorageError>;
