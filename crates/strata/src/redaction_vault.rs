//! Cryptographically auditable redactable-yet-immutable Strata vault using
//! Ephemeral-Trapdoor Chameleon Commitments (`CHET`) and constant-size `O(k)`
//! punctured Bloom Filter Encryption (`BFE`) for single-use capabilities.

use std::sync::atomic::{Ordering, compiler_fence};

mod bfe;
mod chet;

pub use bfe::BloomFilterEncryption;
pub use chet::{ChetKeypair, ChetLeaf, ChetMerkleTree};

/// Fixed Bloom slot count per epoch for `BloomFilterEncryption` (`65_536` slots, zero growth within epoch).
pub const BFE_SLOT_COUNT: usize = 65_536;

/// Number of keyed Bloom slots punctured per capability token (`O(k)` per operation).
pub const BFE_K_SLOTS: usize = 5;

pub(super) fn wipe_slice(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        *b = 0;
    }
    compiler_fence(Ordering::SeqCst);
    let _ = std::hint::black_box(buf);
}

pub(super) fn wipe_bytes_32(buf: &mut [u8; 32]) {
    wipe_slice(buf);
}

pub(super) fn wipe_slots(slots: &mut [[u8; 32]]) {
    for slot in slots {
        wipe_bytes_32(slot);
    }
}

pub(super) fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub(super) fn fill_random_32() -> Result<[u8; 32], &'static str> {
    let mut seed = [0_u8; 32];
    getrandom::fill(&mut seed).map_err(|_| "entropy_unavailable")?;
    Ok(seed)
}

pub(super) fn fill_random_16() -> Result<[u8; 16], &'static str> {
    let mut nonce = [0_u8; 16];
    getrandom::fill(&mut nonce).map_err(|_| "entropy_unavailable")?;
    Ok(nonce)
}
