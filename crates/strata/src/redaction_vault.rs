//! Cryptographically auditable redactable-yet-immutable Strata vault using
//! Ephemeral-Trapdoor Chameleon Commitments (`CHET`) and constant-size `O(k)`
//! punctured Bloom Filter Encryption (`BFE`) for single-use capabilities.

use std::sync::atomic::{Ordering, compiler_fence};

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};

const VAULT_COMMIT_DOMAIN: &[u8] = b"vestige:chet:leaf-commit:v1";
const VAULT_ADAPT_DOMAIN: &[u8] = b"vestige:chet:adapt-payload:v1";
const BFE_INDEX_DOMAIN: &[u8] = b"vestige:bfe:slot-index:v1";
const BFE_STREAM_DOMAIN: &[u8] = b"vestige:bfe:keystream:v1";
const BFE_MAC_DOMAIN: &[u8] = b"vestige:bfe:mac:v1";

/// Fixed Bloom slot count for `BloomFilterEncryption` (`16 KiB` total, zero growth across punctures).
pub const BFE_SLOT_COUNT: usize = 512;

/// Number of keyed Bloom slots punctured per capability token (`O(k)` per operation).
pub const BFE_K_SLOTS: usize = 5;

fn wipe_bytes_32(buf: &mut [u8; 32]) {
    for b in buf.iter_mut() {
        *b = 0;
    }
    compiler_fence(Ordering::SeqCst);
    let _ = std::hint::black_box(buf);
}

fn fill_random_32() -> Result<[u8; 32], &'static str> {
    let mut seed = [0_u8; 32];
    getrandom::fill(&mut seed).map_err(|_| "entropy_unavailable")?;
    Ok(seed)
}

/// Authority keypair governing `CHET` leaf commitments and authorized tombstone adaptation.
#[derive(Clone, Debug)]
pub struct ChetKeypair {
    sk_ch: [u8; 32],
    /// Public verification key bound into every leaf commitment.
    pub pk_ch: [u8; 32],
}

impl ChetKeypair {
    /// Generates a fresh authority keypair from OS cryptographic randomness.
    pub fn generate() -> Result<Self, &'static str> {
        let sk_ch = fill_random_32()?;
        let pk_hash = blake3::hash(&sk_ch);
        Ok(Self {
            sk_ch,
            pk_ch: *pk_hash.as_bytes(),
        })
    }

    /// Derives the keyholder tag used to authorize ephemeral trapdoor adaptation.
    fn authority_proof(&self, commitment: &[u8; 32]) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"vestige:chet:auth-proof:v1");
        h.update(&self.sk_ch);
        h.update(commitment);
        *h.finalize().as_bytes()
    }
}

/// Immutable-commitment leaf holding either redactable user data (`ephemeral_trapdoor` present)
/// or permanently frozen security records (`ephemeral_trapdoor` immediately zeroized).
#[derive(Clone, Debug)]
pub struct ChetLeaf {
    /// Active payload bytes (original content or post-adaptation tombstone).
    pub payload: Vec<u8>,
    /// Immutable leaf digest anchored inside downstream Merkle trees.
    pub commitment: [u8; 32],
    /// Public verification key matching the leaf's ephemeral signing trapdoor.
    pub etd_pub: [u8; 32],
    /// Public Ed25519 signature attesting payload continuity under immutable `commitment`.
    pub payload_sig: [u8; 64],
    /// Ephemeral trapdoor seed, zeroized permanently upon redaction or security freeze.
    ephemeral_trapdoor: Option<[u8; 32]>,
    auth_digest: [u8; 32],
    /// True once payload was replaced by a GDPR/secret tombstone.
    pub redacted: bool,
    /// True for immutable security records (Operator arrests, rule stops) with zeroized `etd`.
    pub frozen_security_record: bool,
}

fn sign_leaf_state(
    etd_sk: &SigningKey,
    commitment: &[u8; 32],
    payload: &[u8],
    redacted: bool,
) -> [u8; 64] {
    let payload_digest = blake3::hash(payload);
    let mut msg = [0_u8; 65];
    let domain_hash = blake3::hash(VAULT_ADAPT_DOMAIN);
    let mut h = blake3::Hasher::new();
    h.update(domain_hash.as_bytes());
    h.update(commitment);
    h.update(payload_digest.as_bytes());
    h.update(&[u8::from(redacted)]);
    let digest = h.finalize();
    for (dst, src) in msg.iter_mut().take(32).zip(digest.as_bytes().iter()) {
        *dst = *src;
    }
    for (dst, src) in msg.iter_mut().skip(32).take(32).zip(commitment.iter()) {
        *dst = *src;
    }
    if let Some(last) = msg.get_mut(64) {
        *last = u8::from(redacted);
    }
    etd_sk.sign(&msg).to_bytes()
}

fn verify_msg_for_state(commitment: &[u8; 32], payload: &[u8], redacted: bool) -> [u8; 65] {
    let payload_digest = blake3::hash(payload);
    let domain_hash = blake3::hash(VAULT_ADAPT_DOMAIN);
    let mut h = blake3::Hasher::new();
    h.update(domain_hash.as_bytes());
    h.update(commitment);
    h.update(payload_digest.as_bytes());
    h.update(&[u8::from(redacted)]);
    let digest = h.finalize();
    let mut msg = [0_u8; 65];
    for (dst, src) in msg.iter_mut().take(32).zip(digest.as_bytes().iter()) {
        *dst = *src;
    }
    for (dst, src) in msg.iter_mut().skip(32).take(32).zip(commitment.iter()) {
        *dst = *src;
    }
    if let Some(last) = msg.get_mut(64) {
        *last = u8::from(redacted);
    }
    msg
}

fn leaf_commitment_hash(pk_ch: &[u8; 32], etd_pub: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(VAULT_COMMIT_DOMAIN);
    h.update(pk_ch);
    h.update(etd_pub);
    *h.finalize().as_bytes()
}

impl ChetLeaf {
    /// Creates a redactable leaf retaining its ephemeral trapdoor for future GDPR/secret adaptation.
    pub fn new_redactable(kp: &ChetKeypair, payload: &[u8]) -> Result<Self, &'static str> {
        let etd_seed = fill_random_32()?;
        let etd_sk = SigningKey::from_bytes(&etd_seed);
        let etd_pub = etd_sk.verifying_key().to_bytes();
        let commitment = leaf_commitment_hash(&kp.pk_ch, &etd_pub);
        let payload_sig = sign_leaf_state(&etd_sk, &commitment, payload, false);
        let auth_digest = *blake3::hash(&kp.authority_proof(&commitment)).as_bytes();
        Ok(Self {
            payload: payload.to_vec(),
            commitment,
            etd_pub,
            payload_sig,
            ephemeral_trapdoor: Some(etd_seed),
            auth_digest,
            redacted: false,
            frozen_security_record: false,
        })
    }

    /// Creates a permanently frozen security leaf whose ephemeral trapdoor is zeroized immediately.
    pub fn new_frozen_security(kp: &ChetKeypair, payload: &[u8]) -> Result<Self, &'static str> {
        let mut etd_seed = fill_random_32()?;
        let etd_sk = SigningKey::from_bytes(&etd_seed);
        let etd_pub = etd_sk.verifying_key().to_bytes();
        let commitment = leaf_commitment_hash(&kp.pk_ch, &etd_pub);
        let payload_sig = sign_leaf_state(&etd_sk, &commitment, payload, false);
        let auth_digest = *blake3::hash(&kp.authority_proof(&commitment)).as_bytes();
        wipe_bytes_32(&mut etd_seed);
        drop(etd_sk);
        Ok(Self {
            payload: payload.to_vec(),
            commitment,
            etd_pub,
            payload_sig,
            ephemeral_trapdoor: None,
            auth_digest,
            redacted: false,
            frozen_security_record: true,
        })
    }

    /// Verifies cryptographic signature continuity between immutable `commitment` and current `payload`.
    pub fn verify(&self, pk_ch: &[u8; 32]) -> bool {
        if leaf_commitment_hash(pk_ch, &self.etd_pub) != self.commitment {
            return false;
        }
        let Ok(vk) = VerifyingKey::from_bytes(&self.etd_pub) else {
            return false;
        };
        let msg = verify_msg_for_state(&self.commitment, &self.payload, self.redacted);
        let sig = Signature::from_bytes(&self.payload_sig);
        vk.verify_strict(&msg, &sig).is_ok()
    }

    /// Adapts a redactable leaf payload into `tombstone`, preserving `commitment` while destroying `etd`.
    pub fn adapt_to_tombstone(
        &mut self,
        kp: &ChetKeypair,
        tombstone: &[u8],
    ) -> Result<[u8; 32], &'static str> {
        if self.frozen_security_record {
            return Err("frozen_security_leaf_immutable");
        }
        if self.redacted {
            return Err("leaf_already_redacted");
        }
        if *blake3::hash(&kp.authority_proof(&self.commitment)).as_bytes() != self.auth_digest {
            return Err("invalid_chameleon_authority");
        }
        let mut etd_seed = self
            .ephemeral_trapdoor
            .take()
            .ok_or("ephemeral_trapdoor_zeroized")?;
        let etd_sk = SigningKey::from_bytes(&etd_seed);
        if etd_sk.verifying_key().to_bytes() != self.etd_pub {
            wipe_bytes_32(&mut etd_seed);
            return Err("ephemeral_trapdoor_mismatch");
        }
        let new_sig = sign_leaf_state(&etd_sk, &self.commitment, tombstone, true);
        wipe_bytes_32(&mut etd_seed);
        drop(etd_sk);

        self.payload = tombstone.to_vec();
        self.payload_sig = new_sig;
        self.redacted = true;
        Ok(self.commitment)
    }
}

/// Append-only BLAKE3 Merkle tree computed strictly over immutable `CHET` leaf commitments.
#[derive(Clone, Debug, Default)]
pub struct ChetMerkleTree {
    /// Vault leaves stored in insertion order.
    pub leaves: Vec<ChetLeaf>,
}

impl ChetMerkleTree {
    /// Appends a leaf into the verifiable vault tree.
    pub fn push(&mut self, leaf: ChetLeaf) {
        self.leaves.push(leaf);
    }

    /// Computes deterministic BLAKE3 Merkle root over all leaf commitments.
    pub fn root(&self) -> [u8; 32] {
        if self.leaves.is_empty() {
            return *blake3::hash(b"vestige:chet:empty-merkle-root:v1").as_bytes();
        }
        let mut level: Vec<[u8; 32]> = self.leaves.iter().map(|l| l.commitment).collect();
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            let mut idx = 0_usize;
            while idx < level.len() {
                let left = level.get(idx).copied().unwrap_or([0_u8; 32]);
                let right = level.get(idx + 1).copied().unwrap_or(left);
                let mut h = blake3::Hasher::new();
                h.update(b"vestige:chet:merkle-inner:v1");
                h.update(&left);
                h.update(&right);
                next.push(*h.finalize().as_bytes());
                idx += 2;
            }
            level = next;
        }
        level.first().copied().unwrap_or([0_u8; 32])
    }

    /// Verifies both root match against `expected` and Ed25519 signature integrity on every leaf.
    pub fn verify_root_and_leaves(&self, pk_ch: &[u8; 32], expected: &[u8; 32]) -> bool {
        self.root() == *expected && self.leaves.iter().all(|leaf| leaf.verify(pk_ch))
    }
}

/// Fixed-memory `O(k)` puncturable Bloom Filter Encryption (`BFE`) engine for single-use capability tokens.
///
/// Key storage stays fixed at `BFE_SLOT_COUNT * 32` bytes regardless of how many tags are punctured.
#[derive(Clone, Debug)]
pub struct BloomFilterEncryption {
    key_slots: Vec<[u8; 32]>,
    puncture_count: u64,
}

impl BloomFilterEncryption {
    /// Initializes a fixed `512`-slot `BFE` vault populated with OS entropy.
    pub fn new() -> Result<Self, &'static str> {
        let mut key_slots = Vec::with_capacity(BFE_SLOT_COUNT);
        for _ in 0..BFE_SLOT_COUNT {
            let mut slot = fill_random_32()?;
            if slot == [0_u8; 32] {
                slot[0] = 1;
            }
            key_slots.push(slot);
        }
        Ok(Self {
            key_slots,
            puncture_count: 0,
        })
    }

    /// Physical secret key size in bytes (invariant across arbitrarily many punctures).
    pub fn key_byte_size(&self) -> usize {
        self.key_slots.len() * 32
    }

    /// Number of tag punctures performed.
    pub fn puncture_count(&self) -> u64 {
        self.puncture_count
    }

    fn tag_indices(tag: &[u8]) -> [usize; BFE_K_SLOTS] {
        let mut out = [0_usize; BFE_K_SLOTS];
        let mut used = [false; BFE_SLOT_COUNT];
        let mut nonce: u64 = 0;
        let mut found = 0_usize;
        while found < BFE_K_SLOTS {
            let mut h = blake3::Hasher::new();
            h.update(BFE_INDEX_DOMAIN);
            h.update(tag);
            h.update(&nonce.to_le_bytes());
            let d = h.finalize();
            let bytes = d.as_bytes();
            let lo = u16::from_le_bytes([
                bytes.first().copied().unwrap_or(0),
                bytes.get(1).copied().unwrap_or(0),
            ]);
            let idx = usize::from(lo) % BFE_SLOT_COUNT;
            if let Some(is_used) = used.get_mut(idx)
                && !*is_used
            {
                *is_used = true;
                if let Some(slot) = out.get_mut(found) {
                    *slot = idx;
                }
                found += 1;
            }
            nonce = nonce.saturating_add(1);
        }
        out
    }

    fn derive_tag_key(&self, tag: &[u8]) -> Result<[u8; 32], &'static str> {
        let indices = Self::tag_indices(tag);
        let mut h = blake3::Hasher::new();
        h.update(BFE_STREAM_DOMAIN);
        h.update(tag);
        for idx in indices {
            let slot = self.key_slots.get(idx).ok_or("bfe_slot_missing")?;
            if *slot == [0_u8; 32] {
                return Err("bfe_tag_punctured");
            }
            h.update(slot);
        }
        Ok(*h.finalize().as_bytes())
    }

    /// Encrypts and authenticates a capability payload under `tag`. Fails if `tag` is already punctured.
    pub fn encrypt_for_tag(&self, tag: &[u8], plaintext: &[u8]) -> Result<Vec<u8>, &'static str> {
        let tag_key = self.derive_tag_key(tag)?;
        let mut xof = blake3::Hasher::new_keyed(&tag_key);
        xof.update(tag);
        let mut stream = vec![0_u8; plaintext.len()];
        xof.finalize_xof().fill(&mut stream);

        let mut ciphertext: Vec<u8> = plaintext
            .iter()
            .zip(stream.iter())
            .map(|(&p, &s)| p ^ s)
            .collect();

        let mut mac_h = blake3::Hasher::new_keyed(&tag_key);
        mac_h.update(BFE_MAC_DOMAIN);
        mac_h.update(tag);
        mac_h.update(&ciphertext);
        let mac = mac_h.finalize();
        ciphertext.extend_from_slice(mac.as_bytes());
        Ok(ciphertext)
    }

    /// Decrypts and verifies a `BFE` capability token for `tag`. Fails once punctured.
    pub fn decrypt_for_tag(&self, tag: &[u8], sealed: &[u8]) -> Result<Vec<u8>, &'static str> {
        if sealed.len() < 32 {
            return Err("bfe_ciphertext_truncated");
        }
        let tag_key = self.derive_tag_key(tag)?;
        let split = sealed.len() - 32;
        let (ct, provided_mac) = sealed.split_at(split);

        let mut mac_h = blake3::Hasher::new_keyed(&tag_key);
        mac_h.update(BFE_MAC_DOMAIN);
        mac_h.update(tag);
        mac_h.update(ct);
        let expected_mac = mac_h.finalize();

        let mut diff: u8 = 0;
        for (&a, &b) in expected_mac.as_bytes().iter().zip(provided_mac.iter()) {
            diff |= a ^ b;
        }
        if diff != 0 {
            return Err("bfe_mac_verification_failed");
        }

        let mut xof = blake3::Hasher::new_keyed(&tag_key);
        xof.update(tag);
        let mut stream = vec![0_u8; ct.len()];
        xof.finalize_xof().fill(&mut stream);
        let plaintext = ct.iter().zip(stream.iter()).map(|(&c, &s)| c ^ s).collect();
        Ok(plaintext)
    }

    /// Punctures `BFE_K_SLOTS` slots for `tag` in `O(k)` time with zero key growth.
    pub fn puncture(&mut self, tag: &[u8]) {
        let indices = Self::tag_indices(tag);
        for idx in indices {
            if let Some(slot) = self.key_slots.get_mut(idx) {
                wipe_bytes_32(slot);
            }
        }
        self.puncture_count = self.puncture_count.saturating_add(1);
    }
}
