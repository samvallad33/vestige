//! Offline-attenuable HMAC-BLAKE3 Subagent Passports, CSPRNG store key provisioning,
//! linearizable live revocation ledger, actor provenance, anchor staleness watch, and claim verification.

mod keys;
mod provenance;
mod verify;

pub use keys::{
    is_passport_revoked, revoke_passport, try_derive_store_passport_secret, try_is_passport_revoked,
};
pub use provenance::{
    AnchorWatchRegistry, ChildTrailEdge, GuardVerdict, GuardVerdictKind, ProvenanceRecord,
    StaleAnchorAlert, VoiceRole, check_claim_against_memories, fold_child_trail,
    verify_completion_claim, verify_supersession,
};
pub use verify::{CapabilityContext, Caveat, SubagentPassport};

pub const PASSPORT_ENV_VAR: &str = "VESTIGE_PASSPORT";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PassportKeyError {
    CreateDirFailed(String),
    IoError(String),
    TruncatedKey(String),
}

impl std::fmt::Display for PassportKeyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CreateDirFailed(msg) => write!(f, "passport create_dir_all failed: {msg}"),
            Self::IoError(msg) => write!(f, "passport key io error: {msg}"),
            Self::TruncatedKey(msg) => write!(f, "passport key truncated/invalid: {msg}"),
        }
    }
}

impl std::error::Error for PassportKeyError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RevocationError {
    IoError(String),
    CorruptJson(String),
    LockError(String),
}

impl std::fmt::Display for RevocationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::IoError(msg) => write!(f, "revocation ledger io error: {msg}"),
            Self::CorruptJson(msg) => write!(f, "revocation ledger corrupt json: {msg}"),
            Self::LockError(msg) => write!(f, "revocation lock error: {msg}"),
        }
    }
}

impl std::error::Error for RevocationError {}

pub(super) fn push_len_prefixed(buf: &mut Vec<u8>, field: &str) {
    let len = u32::try_from(field.len()).unwrap_or(u32::MAX);
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(field.as_bytes());
}

/// Loads or atomically provisions a 32-byte CSPRNG root secret inside `data_dir` on first boot.
/// Panics loudly on persistent provisioning failure rather than minting an ephemeral secret;
/// security gates must call [`try_derive_store_passport_secret`].
#[expect(
    clippy::expect_used,
    reason = "compat wrapper refuses ephemeral secret fallback; security gates use try_derive_store_passport_secret"
)]
pub fn derive_store_passport_secret(data_dir: &std::path::Path) -> [u8; 32] {
    try_derive_store_passport_secret(data_dir)
        .expect("OP-PASSPORT-KEY: fail-closed refusing ephemeral secret fallback")
}
