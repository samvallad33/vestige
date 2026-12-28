//! Privacy-safe, cryptographically verifiable decision-receipt attestations.
//!
//! Signs an immutable, identity-free predicate containing receipt-local evidence
//! slots and salted commitments while keeping deletable [`DisclosureMapping`]
//! records outside the signed envelope.

use std::collections::HashSet;
use std::fmt;

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD};
use chrono::{DateTime, SecondsFormat, Utc};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Number, Value};
use uuid::{Uuid, Version};

use crate::trace::{Receipt, ReceiptEvidence};

pub const RECEIPT_ATTESTATION_SCHEMA_V1: &str = "urn:vestige:receipt-attestation:v1";
pub const RECEIPT_ATTESTATION_PAYLOAD_TYPE_V1: &str =
    "application/vnd.vestige.receipt+json;version=1";
pub const RECEIPT_ATTESTATION_SIGNATURE_ALGORITHM_V1: &str = "ed25519";
pub const RECEIPT_ATTESTATION_VERSION_V1: u32 = 1;

const PAYLOAD_DIGEST_CONTEXT: &str = "vestige.receipt.payload.v1";
const DECISION_DIGEST_CONTEXT: &str = "vestige.receipt.decision.v1";
const ENTRY_DIGEST_CONTEXT: &str = "vestige.receipt.entry.v1";
const DISCLOSURE_COMMITMENT_CONTEXT: &str = "vestige.receipt.disclosure.v1";
const PUBLIC_KEY_FINGERPRINT_CONTEXT: &str = "vestige.receipt.ed25519-key.v1";
const DISCLOSURE_NONCE_CONTEXT: &str = "vestige.receipt.disclosure-nonce.v1";

pub const MAX_DSSE_PAYLOAD_BYTES: usize = 1_048_576;
pub const MAX_DSSE_SIGNATURES: usize = 64;
pub const MAX_TRUSTED_SIGNING_KEYS: usize = 1_024;
pub const MAX_ATTESTATION_EVIDENCE: usize = 1_024;
pub const MAX_CLOSED_CODE_BYTES: usize = 128;
pub const MAX_PRODUCER_FIELD_BYTES: usize = 128;
pub const MAX_PRIVATE_IDENTIFIER_BYTES: usize = 1_024;
pub const MAX_SAFE_CHAIN_SEQUENCE: u64 = 9_007_199_254_740_991;

macro_rules! opaque_id {
    ($name:ident, $prefix:literal) => {
        #[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            fn random() -> Self {
                Self(format!("{}_{}", $prefix, Uuid::new_v4().simple()))
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }

            fn validate(&self, field: &'static str) -> Result<(), AttestationError> {
                validate_opaque_v4_id(field, &self.0, $prefix)
            }
        }
    };
}

#[path = "receipt_attestation/chain.rs"]
mod chain;
#[path = "receipt_attestation/checks.rs"]
mod checks;
#[path = "receipt_attestation/envelope.rs"]
mod envelope;
#[path = "receipt_attestation/predicate.rs"]
mod predicate;
#[path = "receipt_attestation/projection.rs"]
mod projection;
#[path = "receipt_attestation/verify.rs"]
mod verify;
pub use chain::*;
pub use checks::*;
pub use envelope::*;
pub use predicate::*;
pub use projection::*;
pub use verify::*;

opaque_id!(OpaqueReceiptId, "ratt");
opaque_id!(OpaqueRunId, "run");
opaque_id!(OpaqueChainId, "chain");
opaque_id!(OpaqueEvidenceSlot, "slot");

mod normalized_utc {
    use super::{DateTime, Deserialize, Deserializer, SecondsFormat, Utc, de};

    pub fn serialize<S: serde::Serializer>(
        value: &DateTime<Utc>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&value.to_rfc3339_opts(SecondsFormat::AutoSi, true))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<DateTime<Utc>, D::Error> {
        let encoded = String::deserialize(deserializer)?;
        let parsed = DateTime::parse_from_rfc3339(&encoded)
            .map_err(de::Error::custom)?
            .with_timezone(&Utc);
        let normalized = parsed.to_rfc3339_opts(SecondsFormat::AutoSi, true);
        if encoded != normalized {
            return Err(de::Error::custom(format!(
                "timestamp must be normalized UTC: expected {normalized}"
            )));
        }
        Ok(parsed)
    }
}

mod decimal_u64 {
    use super::{Deserialize, Deserializer, de};

    #[allow(
        clippy::trivially_copy_pass_by_ref,
        reason = "serde(with = decimal_u64) serialize signature requires &u64"
    )]
    pub fn serialize<S: serde::Serializer>(value: &u64, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&value.to_string())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
        let encoded = String::deserialize(deserializer)?;
        if encoded.is_empty()
            || (encoded.len() > 1 && encoded.starts_with('0'))
            || !encoded.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(de::Error::custom(
                "sequence must be an unsigned decimal string without leading zeros",
            ));
        }
        encoded.parse().map_err(de::Error::custom)
    }
}
