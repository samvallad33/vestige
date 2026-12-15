//! Actor provenance: Ed25519 `did:key` process identity, operator role policy, and neutral ranking.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::Digest;

/// Default effective role when no operator-granted role applies.
pub const UNATTRIBUTED_ROLE: &str = "unattributed";
/// Neutral weight for unknown or unregistered actors.
pub const NEUTRAL_WEIGHT: f64 = 1.0;
/// Maximum weight any single role may carry.
pub const MAX_ROLE_WEIGHT: f64 = 1.5;
/// Ceiling on aggregate independent endorsement weight per memory revision.
pub const MAX_AGGREGATE_ENDORSEMENT_WEIGHT: f64 = 10.0;
/// Seeded operator flat prior table (version 1).
pub const FLAT_POLICY_V1: &[(&str, f64)] = &[
    ("operator", 1.50),
    ("destructive-tester", 1.30),
    ("architect", 1.25),
    ("functional-tester", 1.15),
    ("qa", 1.10),
    ("dev", 1.00),
];
/// Initial policy version of a freshly seeded store.
pub const INITIAL_POLICY_VERSION: u64 = 1;
/// Actor key file persisted inside the active data directory.
pub const ACTOR_KEY_FILE: &str = "actor.key";
/// Multicodec prefix for an Ed25519 public key (`0xed01`).
pub const ED25519_MULTICODEC_PREFIX: [u8; 2] = [0xED, 0x01];

const B58_ALPHABET: &[u8; 58] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

/// Encode bytes using the Bitcoin base58btc alphabet.
pub fn base58btc_encode(bytes: &[u8]) -> String {
    let zeros = bytes.iter().take_while(|&&b| b == 0).count();
    let mut digits: Vec<u8> = Vec::with_capacity(bytes.len() * 138 / 100 + 1);
    for &byte in bytes.get(zeros..).unwrap_or(&[]) {
        let mut carry = u32::from(byte);
        for digit in &mut digits {
            carry += u32::from(*digit) * 256;
            *digit = u8::try_from(carry % 58).unwrap_or(0);
            carry /= 58;
        }
        while carry > 0 {
            digits.push(u8::try_from(carry % 58).unwrap_or(0));
            carry /= 58;
        }
    }
    let mut out = String::with_capacity(zeros + digits.len());
    out.extend(std::iter::repeat_n('1', zeros));
    for digit in digits.iter().rev() {
        if let Some(&b) = B58_ALPHABET.get(usize::from(*digit)) {
            out.push(b as char);
        }
    }
    out
}

/// Decode a base58btc string; returns `None` on invalid characters.
pub fn base58btc_decode(text: &str) -> Option<Vec<u8>> {
    let zeros = text.chars().take_while(|&c| c == '1').count();
    let mut bytes: Vec<u8> = Vec::with_capacity(text.len());
    for ch in text.chars().skip(zeros) {
        let index = B58_ALPHABET.iter().position(|&a| a as char == ch)?;
        let mut carry = u32::try_from(index).ok()?;
        for byte in &mut bytes {
            carry += u32::from(*byte) * 58;
            *byte = u8::try_from(carry & 0xFF).unwrap_or(0);
            carry >>= 8;
        }
        while carry > 0 {
            bytes.push(u8::try_from(carry & 0xFF).unwrap_or(0));
            carry >>= 8;
        }
    }
    let mut out = vec![0_u8; zeros];
    out.extend(bytes.into_iter().rev());
    Some(out)
}

/// Actor identity management and `did:key` parsing errors.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ActorIdentityError {
    #[error("IO error managing the actor key file: {0}")]
    Io(#[from] std::io::Error),
    #[error("actor key file is malformed: {0}")]
    Malformed(&'static str),
    #[error("actor key file permissions must not grant group/other access")]
    PermissiveKeyFile,
    #[error("not a valid Ed25519 did:key: {0}")]
    InvalidDid(String),
}

/// Serialize a 32-byte Ed25519 public key as `did:key:z...`.
pub fn did_key_from_ed25519_public_key(public_key: &[u8; 32]) -> String {
    let mut payload = [0_u8; 34];
    if let Some(head) = payload.get_mut(..2) {
        head.copy_from_slice(&ED25519_MULTICODEC_PREFIX);
    }
    if let Some(tail) = payload.get_mut(2..) {
        tail.copy_from_slice(public_key);
    }
    format!("did:key:z{}", base58btc_encode(&payload))
}

/// Parse an Ed25519 `did:key:z...` back to its 32-byte public key.
pub fn ed25519_public_key_from_did_key(did: &str) -> Result<[u8; 32], ActorIdentityError> {
    let encoded = did
        .strip_prefix("did:key:")
        .ok_or_else(|| ActorIdentityError::InvalidDid("missing did:key: prefix".into()))?;
    let payload =
        base58btc_decode(encoded.strip_prefix('z').ok_or_else(|| {
            ActorIdentityError::InvalidDid("multibase must be base58btc 'z'".into())
        })?)
        .ok_or_else(|| ActorIdentityError::InvalidDid("invalid base58btc payload".into()))?;
    let Some(tail) = payload.get(2..) else {
        return Err(ActorIdentityError::InvalidDid(
            "payload must be exactly the 0xed01 Ed25519 multicodec prefix plus 32 key bytes".into(),
        ));
    };
    if payload.get(..2) != Some(ED25519_MULTICODEC_PREFIX.as_slice()) || tail.len() != 32 {
        return Err(ActorIdentityError::InvalidDid(
            "payload must be exactly the 0xed01 Ed25519 multicodec prefix plus 32 key bytes".into(),
        ));
    }
    let mut public_key = [0_u8; 32];
    public_key.copy_from_slice(tail);
    Ok(public_key)
}

/// Stable Ed25519 process actor identity.
#[derive(Debug, Clone)]
pub struct ProcessActor {
    did: String,
    seed: [u8; 32],
}

impl ProcessActor {
    fn from_seed(seed: [u8; 32]) -> Self {
        let vk = ed25519_dalek::SigningKey::from_bytes(&seed).verifying_key();
        Self {
            did: did_key_from_ed25519_public_key(&vk.to_bytes()),
            seed,
        }
    }

    pub fn did(&self) -> &str {
        &self.did
    }

    pub fn verifying_key(&self) -> ed25519_dalek::VerifyingKey {
        ed25519_dalek::SigningKey::from_bytes(&self.seed).verifying_key()
    }

    pub fn sign(&self, message: &[u8]) -> [u8; 64] {
        use ed25519_dalek::Signer as _;
        ed25519_dalek::SigningKey::from_bytes(&self.seed)
            .sign(message)
            .to_bytes()
    }

    pub fn load_or_mint(path: &Path) -> Result<Self, ActorIdentityError> {
        if path.exists() {
            return Self::load(path);
        }
        let actor = Self::mint();
        Self::persist(path, &actor)?;
        Ok(actor)
    }

    pub fn mint() -> Self {
        let mut hasher = blake3::Hasher::new_derive_key("vestige.actor.identity-seed.v1");
        for _ in 0..4 {
            hasher.update(uuid::Uuid::new_v4().as_bytes());
        }
        let mut seed = [0_u8; 32];
        hasher.finalize_xof().fill(&mut seed);
        Self::from_seed(seed)
    }

    pub fn load(path: &Path) -> Result<Self, ActorIdentityError> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let metadata = std::fs::symlink_metadata(path)
                .map_err(|_| ActorIdentityError::Malformed("key file vanished during load"))?;
            if metadata.file_type().is_symlink() || !metadata.is_file() {
                return Err(ActorIdentityError::Malformed(
                    "actor key must be a regular non-symlink file",
                ));
            }
            if metadata.permissions().mode() & 0o077 != 0 {
                return Err(ActorIdentityError::PermissiveKeyFile);
            }
        }
        let seed: [u8; 32] = std::fs::read(path)?.try_into().map_err(|_| {
            ActorIdentityError::Malformed("actor key file must hold exactly 32 seed bytes")
        })?;
        Ok(Self::from_seed(seed))
    }

    fn persist(path: &Path, actor: &Self) -> Result<(), ActorIdentityError> {
        use std::io::Write;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let temporary = path.with_extension(format!("{}.tmp", uuid::Uuid::new_v4().simple()));
        #[cfg(unix)]
        let mut file = {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&temporary)?
        };
        #[cfg(not(unix))]
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        file.write_all(&actor.seed)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temporary, path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
        if let Some(parent) = path.parent()
            && let Ok(dir) = std::fs::File::open(parent)
        {
            let _ = dir.sync_all();
        }
        Ok(())
    }
}

/// Resolve the actor key path inside a data directory.
pub fn actor_key_path_for_data_dir(data_dir: &Path) -> PathBuf {
    data_dir.join(ACTOR_KEY_FILE)
}

/// Disposition of a claimed role resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResolutionDisposition {
    Unclaimed,
    Granted,
    UnregisteredClaim,
    UnknownRoleNeutral,
}

impl ResolutionDisposition {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unclaimed => "unclaimed",
            Self::Granted => "granted",
            Self::UnregisteredClaim => "unregistered_claim",
            Self::UnknownRoleNeutral => "unknown_role_neutral",
        }
    }
}

/// Resolved role decision recorded on receipts and endorsement events.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoleResolution {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub claimed_role: Option<String>,
    pub effective_role: String,
    pub resolved_weight: f64,
    pub disposition: ResolutionDisposition,
    pub policy_version: u64,
}

/// Frozen snapshot of operator-controlled role weights and actor memberships.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ActorPolicySnapshot {
    pub policy_version: u64,
    pub weights: BTreeMap<String, f64>,
    pub memberships: BTreeMap<String, BTreeSet<String>>,
}

impl ActorPolicySnapshot {
    pub fn flat_v1() -> Self {
        Self {
            policy_version: INITIAL_POLICY_VERSION,
            weights: FLAT_POLICY_V1
                .iter()
                .map(|(role, weight)| ((*role).to_string(), *weight))
                .collect(),
            memberships: BTreeMap::new(),
        }
    }

    pub fn resolve(&self, actor_did: &str, claimed_role: Option<&str>) -> RoleResolution {
        let neutral = |disposition, claimed: Option<&str>| RoleResolution {
            claimed_role: claimed.map(str::to_string),
            effective_role: UNATTRIBUTED_ROLE.to_string(),
            resolved_weight: NEUTRAL_WEIGHT,
            disposition,
            policy_version: self.policy_version,
        };
        let Some(claimed) = claimed_role.map(str::trim).filter(|r| !r.is_empty()) else {
            return neutral(ResolutionDisposition::Unclaimed, None);
        };
        if !self
            .memberships
            .get(actor_did)
            .is_some_and(|roles| roles.contains(claimed))
        {
            return neutral(ResolutionDisposition::UnregisteredClaim, Some(claimed));
        }
        match self.weights.get(claimed) {
            Some(&weight) => RoleResolution {
                claimed_role: Some(claimed.to_string()),
                effective_role: claimed.to_string(),
                resolved_weight: weight,
                disposition: ResolutionDisposition::Granted,
                policy_version: self.policy_version,
            },
            None => neutral(ResolutionDisposition::UnknownRoleNeutral, Some(claimed)),
        }
    }
}

/// Clamp positive finite independent endorsement weights to [`MAX_AGGREGATE_ENDORSEMENT_WEIGHT`].
pub fn bounded_aggregate(independent_priors: &[f64]) -> f64 {
    independent_priors
        .iter()
        .copied()
        .filter(|p| p.is_finite() && *p > 0.0)
        .sum::<f64>()
        .min(MAX_AGGREGATE_ENDORSEMENT_WEIGHT)
}

/// SHA-256 hex digest binding an endorsement to an exact content revision.
pub fn revision_digest(content: &str) -> String {
    let hash = sha2::Sha256::digest(content.as_bytes());
    let mut hex = String::with_capacity(hash.len() * 2);
    for byte in hash {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

/// Deterministic idempotent endorsement event ID.
pub fn endorsement_event_id(actor_did: &str, memory_id: &str, digest: &str, kind: &str) -> String {
    let mut hasher = sha2::Sha256::new();
    for part in [actor_did, memory_id, digest] {
        hasher.update(part.as_bytes());
        hasher.update([0]);
    }
    hasher.update(kind.as_bytes());
    let hash = hasher.finalize();
    let mut hex = String::with_capacity(32);
    for byte in hash.get(..16).unwrap_or(&hash) {
        let _ = write!(hex, "{byte:02x}");
    }
    format!("ae_{hex}")
}
