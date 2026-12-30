//! `did:key` for Ed25519, the form a trusted key is pinned in: multibase
//! base58btc (a leading `z`) of the multicodec prefix `0xed 0x01` and the
//! 32-byte public key. The same encoding `vestige-core` gives the store's
//! actor, so a bundle's `keyid` is the store's own identity.

use crate::proof::{ProofError, err};

const ALPHABET: &[u8; 58] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
const ED25519_PREFIX: [u8; 2] = [0xed, 0x01];

fn base58_encode(bytes: &[u8]) -> String {
    let zeros = bytes.iter().take_while(|b| **b == 0).count();
    let mut digits: Vec<u8> = Vec::new();
    for &byte in bytes.get(zeros..).unwrap_or(&[]) {
        let mut carry = u32::from(byte);
        for d in &mut digits {
            carry += u32::from(*d) << 8;
            *d = (carry % 58) as u8;
            carry /= 58;
        }
        while carry > 0 {
            digits.push((carry % 58) as u8);
            carry /= 58;
        }
    }
    let mut out = String::with_capacity(zeros + digits.len());
    out.extend(std::iter::repeat_n('1', zeros));
    out.extend(
        digits
            .iter()
            .rev()
            .filter_map(|d| ALPHABET.get(usize::from(*d)).map(|&c| c as char)),
    );
    out
}

fn base58_decode(text: &str) -> Option<Vec<u8>> {
    let zeros = text.bytes().take_while(|b| *b == b'1').count();
    let mut bytes: Vec<u8> = Vec::new();
    for c in text.bytes().skip(zeros) {
        let pos = ALPHABET.iter().position(|a| *a == c)?;
        let mut carry = u32::try_from(pos).ok()?;
        for b in &mut bytes {
            carry += u32::from(*b) * 58;
            *b = (carry & 0xff) as u8;
            carry >>= 8;
        }
        while carry > 0 {
            bytes.push((carry & 0xff) as u8);
            carry >>= 8;
        }
    }
    let mut out = vec![0u8; zeros];
    out.extend(bytes.iter().rev());
    Some(out)
}

/// `did:key:z6Mk…` for an Ed25519 public key.
pub fn from_public_key(public_key: &[u8; 32]) -> String {
    let mut payload = ED25519_PREFIX.to_vec();
    payload.extend_from_slice(public_key);
    format!("did:key:z{}", base58_encode(&payload))
}

/// The Ed25519 public key a `did:key` names. Anything else is refused, and the
/// text must be the one canonical spelling of that key.
pub fn to_public_key(did: &str) -> Result<[u8; 32], ProofError> {
    let Some(body) = did.strip_prefix("did:key:z") else {
        return err(format!("{did:?} is not a base58btc did:key"));
    };
    let Some(payload) = base58_decode(body) else {
        return err(format!("{did:?} is not valid base58btc"));
    };
    let (Some(prefix), Some(rest)) = (payload.get(..2), payload.get(2..)) else {
        return err(format!("{did:?} is not an Ed25519 did:key"));
    };
    if prefix != ED25519_PREFIX || rest.len() != 32 {
        return err(format!("{did:?} is not an Ed25519 did:key"));
    }
    let mut key = [0u8; 32];
    key.copy_from_slice(rest);
    if from_public_key(&key) != did {
        return err(format!("{did:?} is not the canonical spelling of its key"));
    }
    Ok(key)
}

/// A key a verifier trusts, pinned by its `did:key`.
#[derive(Clone, Debug)]
pub struct TrustedKey {
    pub did: String,
    pub key: ed25519_dalek::VerifyingKey,
}

impl TrustedKey {
    pub fn parse(did: &str) -> Result<Self, ProofError> {
        let did = did.trim();
        let bytes = to_public_key(did)?;
        let key = ed25519_dalek::VerifyingKey::from_bytes(&bytes)
            .map_err(|e| ProofError(format!("{did:?} is not a valid Ed25519 point: {e}")))?;
        if key.is_weak() {
            return err(format!("{did:?} is a weak/small-order Ed25519 key"));
        }
        Ok(Self {
            did: did.to_string(),
            key,
        })
    }

    /// Keys from a text file: one `did:key` per line, `#` starts a comment.
    pub fn parse_list(text: &str) -> Result<Vec<Self>, ProofError> {
        text.lines()
            .map(|l| l.split('#').next().unwrap_or("").trim())
            .filter(|l| !l.is_empty())
            .map(Self::parse)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proof::dsse;

    #[test]
    fn rejects_small_order_ed25519_keys_and_neutral_r_forgery() {
        let weak_points: [[u8; 32]; 4] = [
            [0u8; 32],
            {
                let mut p = [0u8; 32];
                p[0] = 1;
                p
            },
            {
                let mut p = [0xffu8; 32];
                p[0] = 0xec;
                p[31] = 0x7f;
                p
            },
            [
                0xc7, 0x17, 0x6a, 0x70, 0x3d, 0x4d, 0xd8, 0x4f, 0xba, 0x3c, 0x0b, 0x76, 0x0d, 0x10,
                0x67, 0x0f, 0x2a, 0x20, 0x53, 0xfa, 0x2c, 0x39, 0xcc, 0xc6, 0x4e, 0xc7, 0xfd, 0x77,
                0x92, 0xac, 0x03, 0x7a,
            ],
        ];
        for bytes in weak_points {
            let did = from_public_key(&bytes);
            assert!(
                TrustedKey::parse(&did).is_err(),
                "small-order or weak Ed25519 key must be rejected: {did}"
            );
        }

        // Valid key must still reject forged signature with neutral R (order 1) and S = 0.
        let valid_seed = [42u8; 32];
        let sk = ed25519_dalek::SigningKey::from_bytes(&valid_seed);
        let did = from_public_key(sk.verifying_key().as_bytes());
        let trusted = TrustedKey::parse(&did).expect("valid Ed25519 key");
        let forged_env = dsse::seal(dsse::INTOTO_PAYLOAD_TYPE, b"{}", &did, |_| {
            let mut sig = [0u8; 64];
            sig[0] = 1;
            sig
        });
        assert!(dsse::open(&forged_env, &[trusted], dsse::INTOTO_PAYLOAD_TYPE).is_err());
    }
}
