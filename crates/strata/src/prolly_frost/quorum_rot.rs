//! Threshold Ed25519 quorum receipts and hardware Root-of-Trust attestation descriptors.

use std::collections::BTreeSet;

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};

use super::ProllyFrostError;

const QUORUM_MSG_DOMAIN: &[u8] = b"vestige:frost:quorum:v1";
const ROT_ATTEST_DOMAIN: &[u8] = b"vestige:rot:attest:v1";

/// One signer's share signature inside a threshold Subagent Passport quorum bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuorumSignerShare {
    /// Unique signer slot index inside the quorum.
    pub signer_id: u32,
    /// Signer Ed25519 verifying key bytes.
    pub verifying_key: [u8; 32],
    /// Strict Ed25519 signature over the domain-separated message digest.
    pub signature: [u8; 64],
}

/// Verified `t`-of-`n` multi-agent quorum receipt for `Subagent Passport` approvals.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrostThresholdReceipt {
    /// BLAKE3 digest of the authorized payload bytes.
    pub payload_digest: [u8; 32],
    /// Minimum unique signers required (`t`).
    pub threshold: usize,
    /// Collected signer shares verifying this action.
    pub shares: Vec<QuorumSignerShare>,
}

fn quorum_signing_message(
    payload_digest: &[u8; 32],
    threshold: usize,
    signer_id: u32,
    verifying_key: &[u8; 32],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(QUORUM_MSG_DOMAIN);
    h.update(payload_digest);
    h.update(&u64::try_from(threshold).unwrap_or(u64::MAX).to_le_bytes());
    h.update(&signer_id.to_le_bytes());
    h.update(verifying_key);
    *h.finalize().as_bytes()
}

impl FrostThresholdReceipt {
    /// Issues a signed threshold bundle from the supplied Ed25519 signing shares.
    pub fn sign_with_shares(
        payload: &[u8],
        threshold: usize,
        signers: &[(u32, &SigningKey)],
    ) -> Self {
        let payload_digest = *blake3::hash(payload).as_bytes();
        let shares = signers
            .iter()
            .map(|(id, sk)| {
                let verifying_key = sk.verifying_key().to_bytes();
                let msg = quorum_signing_message(&payload_digest, threshold, *id, &verifying_key);
                QuorumSignerShare {
                    signer_id: *id,
                    verifying_key,
                    signature: sk.sign(&msg).to_bytes(),
                }
            })
            .collect();
        Self {
            payload_digest,
            threshold,
            shares,
        }
    }

    /// Strictly verifies quorum against a trusted committee roster (`allowed_signers`)
    /// and minimum policy threshold (`min_threshold`).
    pub fn verify(
        &self,
        payload: &[u8],
        allowed_signers: &[[u8; 32]],
        min_threshold: usize,
    ) -> Result<(), ProllyFrostError> {
        let required = min_threshold.max(1);
        if self.threshold < required {
            return Err(ProllyFrostError::InsufficientQuorum {
                required,
                verified: 0,
            });
        }
        let actual_digest = *blake3::hash(payload).as_bytes();
        if actual_digest != self.payload_digest {
            return Err(ProllyFrostError::InvalidSignature);
        }
        let mut seen_ids = BTreeSet::new();
        let mut seen_keys = BTreeSet::new();
        let mut valid_count = 0_usize;

        for share in &self.shares {
            if !allowed_signers.contains(&share.verifying_key) {
                return Err(ProllyFrostError::InvalidSignature);
            }
            if !seen_ids.insert(share.signer_id) || !seen_keys.insert(share.verifying_key) {
                return Err(ProllyFrostError::DuplicateSigner);
            }
            let msg = quorum_signing_message(
                &self.payload_digest,
                self.threshold,
                share.signer_id,
                &share.verifying_key,
            );
            let vk = VerifyingKey::from_bytes(&share.verifying_key)
                .map_err(|_| ProllyFrostError::InvalidSignature)?;
            let sig = Signature::from_bytes(&share.signature);
            vk.verify_strict(&msg, &sig)
                .map_err(|_| ProllyFrostError::InvalidSignature)?;
            valid_count = valid_count.saturating_add(1);
        }

        if valid_count < self.threshold {
            return Err(ProllyFrostError::InsufficientQuorum {
                required: self.threshold,
                verified: valid_count,
            });
        }
        Ok(())
    }
}

/// Hardware Root-of-Trust family attested by `HardwareRotDescriptor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HardwareRotKind {
    /// Microchip ATECC608 secure element slot attestation.
    Atecc608 = 1,
    /// TPM 2.0 PCR-bound quote digest attestation.
    Tpm2 = 2,
}

/// Hardware Root-of-Trust attestation descriptor bound into `Vestige Seed` / `strata-verify`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HardwareRotDescriptor {
    /// Hardware RoT chip class.
    pub kind: HardwareRotKind,
    /// Unique hardware chip serial / device identifier.
    pub device_id: [u8; 16],
    /// Attested PCR / slot configuration measurement digest.
    pub pcr_digest: [u8; 32],
    /// Monotonic firmware epoch counter.
    pub fw_epoch: u32,
    /// Hardware attestation public key.
    pub rot_pubkey: [u8; 32],
    /// Strict Ed25519 signature binding kind, device ID, PCR measurement, epoch, and RoT key.
    pub signature: [u8; 64],
}

fn rot_attest_digest(
    kind: HardwareRotKind,
    device_id: &[u8; 16],
    pcr_digest: &[u8; 32],
    fw_epoch: u32,
    rot_pubkey: &[u8; 32],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(ROT_ATTEST_DOMAIN);
    h.update(&[kind as u8]);
    h.update(device_id);
    h.update(pcr_digest);
    h.update(&fw_epoch.to_le_bytes());
    h.update(rot_pubkey);
    *h.finalize().as_bytes()
}

impl HardwareRotDescriptor {
    /// Signs a hardware Root-of-Trust descriptor for tests or hardware provisioning harnesses.
    pub fn issue(
        kind: HardwareRotKind,
        device_id: [u8; 16],
        pcr_digest: [u8; 32],
        fw_epoch: u32,
        sk: &SigningKey,
    ) -> Self {
        let rot_pubkey = sk.verifying_key().to_bytes();
        let digest = rot_attest_digest(kind, &device_id, &pcr_digest, fw_epoch, &rot_pubkey);
        Self {
            kind,
            device_id,
            pcr_digest,
            fw_epoch,
            rot_pubkey,
            signature: sk.sign(&digest).to_bytes(),
        }
    }

    /// Verifies hardware attestation against expected PCR, pinned trusted RoT key, and min epoch.
    pub fn verify(
        &self,
        expected_pcr: &[u8; 32],
        trusted_rot_pubkey: &[u8; 32],
        min_fw_epoch: u32,
    ) -> Result<(), ProllyFrostError> {
        if &self.pcr_digest != expected_pcr
            || &self.rot_pubkey != trusted_rot_pubkey
            || self.fw_epoch < min_fw_epoch
        {
            return Err(ProllyFrostError::InvalidRotAttestation);
        }
        let digest = rot_attest_digest(
            self.kind,
            &self.device_id,
            &self.pcr_digest,
            self.fw_epoch,
            &self.rot_pubkey,
        );
        let vk = VerifyingKey::from_bytes(&self.rot_pubkey)
            .map_err(|_| ProllyFrostError::InvalidRotAttestation)?;
        let sig = Signature::from_bytes(&self.signature);
        vk.verify_strict(&digest, &sig)
            .map_err(|_| ProllyFrostError::InvalidRotAttestation)
    }
}
