//! The proof bundle: one in-toto Statement v1 in one DSSE envelope, written as
//! a single JSON line (`<tree>.intoto.jsonl`).
//!
//! The subject is the git tree the claims hold for, with `.vestige/proof` left
//! out. The predicate carries every witness envelope verbatim, the claims
//! those witnesses support, the Failure Pairing `closes` edges and the Operator
//! stops of the witnesses' sessions, each named by the memory that is its
//! Strata receipt.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::proof::claims::Claim;
use crate::proof::didkey::TrustedKey;
use crate::proof::dsse::{self, Envelope, INTOTO_PAYLOAD_TYPE};
use crate::proof::{ProofError, err};

pub const STATEMENT_TYPE: &str = "https://in-toto.io/Statement/v1";
pub const PREDICATE_TYPE: &str = "https://vestige.dev/attestations/proof-carrying-pr/v1";
/// The subject's name; its digest is `{"gitTree": <tree>}`.
pub const SUBJECT_NAME: &str = "git-tree";

/// What a bundle can and cannot show, carried inside every bundle.
pub const CLAIM_BOUNDARY: &str = concat!(
    "The signature shows these exact bytes were signed by the key named in keyid. ",
    "Each claim follows from a witness that key signed when the command finished, bound to this ",
    "tree because the tree was the same before and after the run. It does not show that the key ",
    "was out of an agent's reach, that the tests are meaningful, or that no other bundle was ",
    "signed for the same tree."
);

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Statement {
    #[serde(rename = "_type")]
    pub kind: String,
    pub subject: Vec<Subject>,
    #[serde(rename = "predicateType")]
    pub predicate_type: String,
    pub predicate: Predicate,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Subject {
    pub name: String,
    pub digest: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Predicate {
    /// The commit `prove` was asked about. The binding is the tree: a later
    /// commit that only adds this bundle has the same tree.
    pub commit: String,
    pub tree: String,
    pub claims: Vec<Claim>,
    /// The allowlist in force at that commit.
    pub allowlist: Vec<String>,
    pub witnesses: Vec<WitnessEntry>,
    pub pairings: Vec<Pairing>,
    pub stops: Vec<Stop>,
    pub sessions: Vec<String>,
    pub producer: String,
    pub generated_at: String,
    pub claim_boundary: String,
}

/// One witness as stored: the envelope its memory holds, verbatim.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct WitnessEntry {
    pub memory: String,
    /// The Strata payload digest of that memory's write.
    pub strata_digest: Option<String>,
    pub envelope: Envelope,
}

/// A Failure Pairing `closes` edge recorded in the log: `fix` closed `failure`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Pairing {
    pub failure: String,
    pub fix: String,
    /// The failure's signature tag, `fail-<16 hex>`.
    pub signature: Option<String>,
    pub session: String,
    pub failure_digest: Option<String>,
    pub fix_digest: Option<String>,
}

/// An Operator stop recorded in the log, and the resolution that closed it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Stop {
    pub memory: String,
    /// The gate receipt tag, `op-receipt-<16 hex>`.
    pub receipt: String,
    pub rule: String,
    pub session: String,
    pub closed_by: Option<String>,
    pub strata_digest: Option<String>,
}

impl Statement {
    pub fn new(predicate: Predicate) -> Self {
        Statement {
            kind: STATEMENT_TYPE.to_string(),
            subject: vec![Subject {
                name: SUBJECT_NAME.to_string(),
                digest: BTreeMap::from([("gitTree".to_string(), predicate.tree.clone())]),
            }],
            predicate_type: PREDICATE_TYPE.to_string(),
            predicate,
        }
    }

    #[allow(
        clippy::expect_used,
        reason = "Statement derives Serialize over deterministic maps/strings; JSON serialization is infallible"
    )]
    pub fn seal(&self, keyid: &str, sign: impl FnOnce(&[u8]) -> [u8; 64]) -> Envelope {
        let body = serde_json::to_vec(self).expect("a statement always serializes");
        dsse::seal(INTOTO_PAYLOAD_TYPE, &body, keyid, sign)
    }

    /// Seal this statement into a hybrid NIST FIPS 204 ML-DSA-65 + Ed25519 DSSE bundle.
    #[allow(
        clippy::expect_used,
        reason = "Statement derives Serialize over deterministic maps/strings; JSON serialization is infallible"
    )]
    pub fn seal_hybrid(
        &self,
        keyid: &str,
        ed25519_sign: impl FnOnce(&[u8]) -> [u8; 64],
        ml_dsa_pk: &fips204::ml_dsa_65::PublicKey,
        ml_dsa_sk: &fips204::ml_dsa_65::PrivateKey,
    ) -> Result<crate::proof::pq::HybridEnvelope, ProofError> {
        let body = serde_json::to_vec(self).expect("a statement always serializes");
        crate::proof::pq::seal_hybrid(
            INTOTO_PAYLOAD_TYPE,
            &body,
            keyid,
            ed25519_sign,
            ml_dsa_pk,
            ml_dsa_sk,
        )
    }

    /// Open and verify a hybrid NIST FIPS 204 ML-DSA-65 + Ed25519 statement bundle.
    pub fn open_hybrid(
        hybrid: &crate::proof::pq::HybridEnvelope,
        trusted_ed25519: &[TrustedKey],
        trusted_pq_fingerprints: &[String],
    ) -> Result<(Statement, String, String), ProofError> {
        let (body, did, pq_fp) = crate::proof::pq::open_hybrid(
            hybrid,
            trusted_ed25519,
            trusted_pq_fingerprints,
            INTOTO_PAYLOAD_TYPE,
        )?;
        let s = Self::validate_body(&body)?;
        Ok((s, did, pq_fp))
    }

    fn validate_body(body: &[u8]) -> Result<Statement, ProofError> {
        let s: Statement = serde_json::from_slice(body)
            .map_err(|e| ProofError(format!("the statement does not parse: {e}")))?;
        if s.kind != STATEMENT_TYPE {
            return err(format!(
                "_type is {:?}, expected {STATEMENT_TYPE:?}",
                s.kind
            ));
        }
        if s.predicate_type != PREDICATE_TYPE {
            return err(format!(
                "predicateType is {:?}, expected {PREDICATE_TYPE:?}",
                s.predicate_type
            ));
        }
        let [subject] = s.subject.as_slice() else {
            return err("the statement must name exactly one subject");
        };
        if subject.name != SUBJECT_NAME
            || subject.digest.len() != 1
            || subject.digest.get("gitTree") != Some(&s.predicate.tree)
        {
            return err("the subject is not this predicate's git tree");
        }
        if !crate::proof::is_object_id(&s.predicate.tree) {
            return err("the subject tree is not a git object id");
        }
        Ok(s)
    }

    /// The statement inside a bundle, after its signature checks out.
    pub fn open(env: &Envelope, trusted: &[TrustedKey]) -> Result<(Statement, String), ProofError> {
        let (body, did) = dsse::open(env, trusted, INTOTO_PAYLOAD_TYPE)?;
        let s = Self::validate_body(&body)?;
        Ok((s, did))
    }
}

/// A bundle file's text: the envelope as one JSON line.
#[allow(
    clippy::expect_used,
    reason = "Envelope derives Serialize over strings/base64; JSON serialization is infallible"
)]
pub fn bundle_text(env: &Envelope) -> String {
    let mut line = serde_json::to_string(env).expect("an envelope always serializes");
    line.push('\n');
    line
}

/// Parse a bundle file strictly: one JSON object, optionally followed by a
/// single newline, and nothing else.
/// Parse a hybrid ML-DSA-65 + Ed25519 bundle line strictly.
pub fn parse_hybrid_bundle(bytes: &[u8]) -> Result<crate::proof::pq::HybridEnvelope, ProofError> {
    let body = bytes.strip_suffix(b"\n").unwrap_or(bytes);
    if body.contains(&b'\n') || body.contains(&b'\r') {
        return err("a proof bundle must be a single JSON line");
    }
    serde_json::from_slice(body)
        .map_err(|e| ProofError(format!("the hybrid bundle is not a HybridEnvelope: {e}")))
}

pub fn parse_bundle(bytes: &[u8]) -> Result<Envelope, ProofError> {
    let body = bytes
        .strip_suffix(b"\r\n")
        .or_else(|| bytes.strip_suffix(b"\n"))
        .unwrap_or(bytes);
    if body.is_empty() || body.contains(&b'\n') || body.contains(&b'\r') {
        return err("a bundle is exactly one JSON line");
    }
    let env: Envelope = serde_json::from_slice(body)
        .map_err(|e| ProofError(format!("the bundle is not a DSSE envelope: {e}")))?;
    if bundle_text(&env).as_bytes() != [body, b"\n"].concat() {
        return err("the bundle is not in its canonical form");
    }
    Ok(env)
}
