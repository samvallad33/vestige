//! Oblivious `PathOramVault` and Byzantine writer equivocation guard.

use std::collections::BTreeMap;

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};

use super::CryptoFrontierError;

const BFT_ROOT_DOMAIN: &[u8] = b"vestige:bft:root:v1";

#[derive(Clone, Debug)]
struct OramBlock {
    block_id: u64,
    leaf: usize,
    payload: [u8; 64],
}

/// Deterministic Path ORAM vault hiding access patterns for enclave nullifiers & passports.
#[derive(Clone, Debug)]
pub struct PathOramVault {
    depth: usize,
    num_leaves: usize,
    buckets: Vec<Vec<OramBlock>>,
    stash: Vec<OramBlock>,
    position_map: BTreeMap<u64, usize>,
    rng_state: u64,
}

fn bucket_index_for_leaf_level(leaf: usize, level: usize, depth: usize) -> usize {
    let shift = depth.saturating_sub(level);
    let prefix = leaf >> shift;
    ((1_usize << level).saturating_sub(1)).saturating_add(prefix)
}

impl PathOramVault {
    /// Creates an oblivious Path ORAM tree with `depth` levels (`2^depth` leaves, `Z=4` slots).
    pub fn new(depth: usize, seed: u64) -> Self {
        let clamped_depth = depth.clamp(1, 10);
        let num_buckets = (1_usize << (clamped_depth.saturating_add(1))).saturating_sub(1);
        let num_leaves = 1_usize << clamped_depth;
        Self {
            depth: clamped_depth,
            num_leaves,
            buckets: vec![Vec::new(); num_buckets],
            stash: Vec::new(),
            position_map: BTreeMap::new(),
            rng_state: seed ^ 0x517c_c1b7_2722_0a95,
        }
    }

    fn next_leaf(&mut self) -> usize {
        self.rng_state = self.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let leaves = u64::try_from(self.num_leaves).unwrap_or(1).max(1);
        usize::try_from((z ^ (z >> 31)) % leaves).unwrap_or(0)
    }

    /// Reads or writes `block_id` along a full leaf-to-root oblivious path and evicts greedily.
    pub fn access(&mut self, block_id: u64, write_payload: Option<[u8; 64]>) -> Option<[u8; 64]> {
        let known = self.position_map.contains_key(&block_id);
        let old_leaf = self
            .position_map
            .get(&block_id)
            .copied()
            .unwrap_or_else(|| self.next_leaf());
        let new_leaf = self.next_leaf();
        if known || write_payload.is_some() {
            self.position_map.insert(block_id, new_leaf);
        }

        for level in 0..=self.depth {
            let bidx = bucket_index_for_leaf_level(old_leaf, level, self.depth);
            if let Some(bucket) = self.buckets.get_mut(bidx) {
                self.stash.append(bucket);
            }
        }

        let mut found_idx = None;
        for (i, blk) in self.stash.iter().enumerate() {
            if blk.block_id == block_id {
                found_idx = Some(i);
                break;
            }
        }

        let out_payload = if let Some(idx) = found_idx {
            let existing = self.stash.get_mut(idx)?;
            existing.leaf = new_leaf;
            if let Some(new_val) = write_payload {
                existing.payload = new_val;
            }
            Some(existing.payload)
        } else if let Some(new_val) = write_payload {
            self.stash.push(OramBlock {
                block_id,
                leaf: new_leaf,
                payload: new_val,
            });
            Some(new_val)
        } else {
            None
        };

        for level in (0..=self.depth).rev() {
            let bidx = bucket_index_for_leaf_level(old_leaf, level, self.depth);
            let target_prefix = old_leaf >> self.depth.saturating_sub(level);
            let mut next_stash = Vec::with_capacity(self.stash.len());
            for blk in self.stash.drain(..) {
                let blk_prefix = blk.leaf >> self.depth.saturating_sub(level);
                let fits_bucket = self.buckets.get(bidx).is_some_and(|b| b.len() < 4);
                if fits_bucket && blk_prefix == target_prefix {
                    if let Some(bucket) = self.buckets.get_mut(bidx) {
                        bucket.push(blk);
                    }
                } else {
                    next_stash.push(blk);
                }
            }
            self.stash = next_stash;
        }

        out_payload
    }

    /// Returns current stash length bounded under oblivious access eviction.
    pub fn stash_len(&self) -> usize {
        self.stash.len()
    }
}

/// Signed BFT state announcement validated before ITC/CRDT merges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignedWriterRoot {
    /// Writer Ed25519 verifying key.
    pub writer_pk: [u8; 32],
    /// Monotonic writer sequence counter.
    pub seq: u64,
    /// Root state digest signed by the writer for this sequence number.
    pub root_digest: [u8; 32],
    /// Strict Ed25519 signature over `(writer_pk, seq, root_digest)`.
    pub signature: [u8; 64],
}

fn bft_root_msg(writer_pk: &[u8; 32], seq: u64, root_digest: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(BFT_ROOT_DOMAIN);
    h.update(writer_pk);
    h.update(&seq.to_le_bytes());
    h.update(root_digest);
    *h.finalize().as_bytes()
}

impl SignedWriterRoot {
    /// Signs a writer sequence root digest for BFT broadcast.
    pub fn sign(sk: &SigningKey, seq: u64, root_digest: [u8; 32]) -> Self {
        let writer_pk = sk.verifying_key().to_bytes();
        let msg = bft_root_msg(&writer_pk, seq, &root_digest);
        Self {
            writer_pk,
            seq,
            root_digest,
            signature: sk.sign(&msg).to_bytes(),
        }
    }
}

/// Rejects Byzantine equivocation when a writer signs conflicting digests at the same sequence.
#[derive(Clone, Debug, Default)]
pub struct BftEquivocationGuard {
    seen: BTreeMap<([u8; 32], u64), SignedWriterRoot>,
}

impl BftEquivocationGuard {
    /// Creates an empty equivocation guard.
    pub fn new() -> Self {
        Self::default()
    }

    /// Verifies signature and checks whether the writer equivocated at `(writer_pk, seq)`.
    pub fn admit(&mut self, msg: SignedWriterRoot) -> Result<(), CryptoFrontierError> {
        let digest = bft_root_msg(&msg.writer_pk, msg.seq, &msg.root_digest);
        let vk = VerifyingKey::from_bytes(&msg.writer_pk)
            .map_err(|_| CryptoFrontierError::InvalidSignature)?;
        let sig = Signature::from_bytes(&msg.signature);
        vk.verify_strict(&digest, &sig)
            .map_err(|_| CryptoFrontierError::InvalidSignature)?;

        let key = (msg.writer_pk, msg.seq);
        if let Some(prev) = self.seen.get(&key) {
            if prev.root_digest != msg.root_digest {
                return Err(CryptoFrontierError::ByzantineEquivocationDetected {
                    writer_id: msg.writer_pk,
                    seq: msg.seq,
                });
            }
            return Ok(());
        }
        self.seen.insert(key, msg);
        Ok(())
    }
}
