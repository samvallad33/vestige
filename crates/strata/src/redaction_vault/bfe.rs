//! Fixed-memory `O(k)` puncturable Bloom Filter Encryption (`BFE`) for single-use capability tokens.

use super::{
    BFE_K_SLOTS, BFE_SLOT_COUNT, ct_eq_32, fill_random_16, fill_random_32, wipe_bytes_32,
    wipe_slice, wipe_slots,
};

const BFE_INDEX_DOMAIN: &[u8] = b"vestige:bfe:slot-index:v1";
const BFE_EPOCH_SEED_DOMAIN: &[u8] = b"vestige:bfe:epoch-seed:v1";
const BFE_WRAP_DOMAIN: &[u8] = b"vestige:bfe:slot-wrap:v1";
const BFE_STREAM_DOMAIN: &[u8] = b"vestige:bfe:keystream:v1";
const BFE_MAC_DOMAIN: &[u8] = b"vestige:bfe:mac:v1";
const BFE_NONCE_LEN: usize = 16;
const BFE_MAX_RETIRED_EPOCHS: usize = 3;

fn generate_epoch_slots(epoch: u32) -> Result<Vec<[u8; 32]>, &'static str> {
    let mut seed = fill_random_32()?;
    let mut xof = blake3::Hasher::new_keyed(&seed);
    xof.update(BFE_EPOCH_SEED_DOMAIN);
    xof.update(&epoch.to_le_bytes());
    let mut reader = xof.finalize_xof();
    wipe_bytes_32(&mut seed);

    let mut key_slots = Vec::with_capacity(BFE_SLOT_COUNT);
    for _ in 0..BFE_SLOT_COUNT {
        let mut slot = [0_u8; 32];
        reader.fill(&mut slot);
        if slot == [0_u8; 32] {
            slot[0] = 1;
        }
        key_slots.push(slot);
    }
    Ok(key_slots)
}

/// Fixed-memory `O(k)` puncturable Bloom Filter Encryption (`BFE`) engine for single-use capability tokens
/// with automatic epoch rollover before Bloom saturation.
///
/// Active key storage stays fixed at `BFE_SLOT_COUNT * 32` bytes regardless of how many tags are punctured.
#[derive(Clone, Debug)]
pub struct BloomFilterEncryption {
    epoch: u32,
    key_slots: Vec<[u8; 32]>,
    zeroed_slots: usize,
    retired_epochs: Vec<(u32, Vec<[u8; 32]>)>,
    puncture_count: u64,
}

impl Drop for BloomFilterEncryption {
    fn drop(&mut self) {
        wipe_slots(&mut self.key_slots);
        for (_, retired) in &mut self.retired_epochs {
            wipe_slots(retired);
        }
    }
}

fn bfe_slot_wrap_mask(slot: &[u8; 32], nonce: &[u8; BFE_NONCE_LEN], tag: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new_keyed(slot);
    h.update(BFE_WRAP_DOMAIN);
    h.update(nonce);
    h.update(tag);
    *h.finalize().as_bytes()
}

fn bfe_mac_tag(
    master_key: &[u8; 32],
    nonce: &[u8; BFE_NONCE_LEN],
    tag: &[u8],
    wrapped_slots: &[u8],
    ciphertext: &[u8],
) -> [u8; 32] {
    let mut mac_h = blake3::Hasher::new_keyed(master_key);
    mac_h.update(BFE_MAC_DOMAIN);
    mac_h.update(nonce);
    mac_h.update(&u64::try_from(tag.len()).unwrap_or(u64::MAX).to_le_bytes());
    mac_h.update(tag);
    mac_h.update(wrapped_slots);
    mac_h.update(ciphertext);
    *mac_h.finalize().as_bytes()
}

fn bfe_fill_stream(master_key: &[u8; 32], nonce: &[u8; BFE_NONCE_LEN], tag: &[u8], out: &mut [u8]) {
    let mut xof = blake3::Hasher::new_keyed(master_key);
    xof.update(BFE_STREAM_DOMAIN);
    xof.update(nonce);
    xof.update(tag);
    xof.finalize_xof().fill(out);
}

impl BloomFilterEncryption {
    /// Initializes a fixed `65_536`-slot `BFE` vault populated with CSPRNG entropy.
    pub fn new() -> Result<Self, &'static str> {
        let key_slots = generate_epoch_slots(0)?;
        Ok(Self {
            epoch: 0,
            key_slots,
            zeroed_slots: 0,
            retired_epochs: Vec::new(),
            puncture_count: 0,
        })
    }

    /// Physical active secret key size in bytes (invariant across arbitrarily many punctures).
    pub fn key_byte_size(&self) -> usize {
        self.key_slots.len() * 32
    }

    /// Number of tag punctures performed across all epochs.
    pub fn puncture_count(&self) -> u64 {
        self.puncture_count
    }

    /// Active minting epoch index (`0`-based, increments on saturation rollover).
    pub fn current_epoch(&self) -> u32 {
        self.epoch
    }

    /// Rotates active `BFE_SLOT_COUNT` slots into the bounded retired ring and mints fresh epoch slots.
    /// Existing unrevoked tokens sealed in recent epochs continue to decrypt until punctured.
    pub fn rollover_epoch(&mut self) -> Result<u32, &'static str> {
        let next_epoch = self.epoch.checked_add(1).ok_or("bfe_epoch_overflow")?;
        let fresh_slots = generate_epoch_slots(next_epoch)?;
        let prev_slots = std::mem::replace(&mut self.key_slots, fresh_slots);
        self.retired_epochs.push((self.epoch, prev_slots));
        while self.retired_epochs.len() > BFE_MAX_RETIRED_EPOCHS {
            let mut evicted = self.retired_epochs.remove(0);
            wipe_slots(&mut evicted.1);
        }
        self.epoch = next_epoch;
        self.zeroed_slots = 0;
        Ok(self.epoch)
    }

    fn tag_indices_for_epoch(epoch: u32, tag: &[u8]) -> [usize; BFE_K_SLOTS] {
        let mut out = [0_usize; BFE_K_SLOTS];
        let mut nonce: u64 = 0;
        let mut found = 0_usize;
        while found < BFE_K_SLOTS {
            let mut h = blake3::Hasher::new();
            h.update(BFE_INDEX_DOMAIN);
            if epoch > 0 {
                h.update(b":epoch:");
                h.update(&epoch.to_le_bytes());
            }
            h.update(tag);
            h.update(&nonce.to_le_bytes());
            let d = h.finalize();
            let bytes = d.as_bytes();
            let word = u32::from_le_bytes([
                bytes.first().copied().unwrap_or(0),
                bytes.get(1).copied().unwrap_or(0),
                bytes.get(2).copied().unwrap_or(0),
                bytes.get(3).copied().unwrap_or(0),
            ]);
            let idx = usize::try_from(word).unwrap_or(0) % BFE_SLOT_COUNT;
            let already_picked = out.get(..found).is_some_and(|picked| picked.contains(&idx));
            if !already_picked {
                if let Some(slot) = out.get_mut(found) {
                    *slot = idx;
                }
                found += 1;
            }
            nonce = nonce.saturating_add(1);
        }
        out
    }

    fn try_recover_with_slots(
        slots: &[[u8; 32]],
        epoch: u32,
        tag: &[u8],
        nonce: &[u8; BFE_NONCE_LEN],
        wrapped_slots: &[u8],
        ct: &[u8],
        provided_mac: &[u8; 32],
    ) -> Option<[u8; 32]> {
        let indices = Self::tag_indices_for_epoch(epoch, tag);
        for (slot_pos, &slot_idx) in indices.iter().enumerate() {
            let Some(slot) = slots.get(slot_idx) else {
                continue;
            };
            if *slot == [0_u8; 32] {
                continue;
            }
            let off = slot_pos * 32;
            let Some(wrapped_slice) = wrapped_slots.get(off..off + 32) else {
                continue;
            };
            let mask = bfe_slot_wrap_mask(slot, nonce, tag);
            let mut cand_key = [0_u8; 32];
            for (dst, (&w, &m)) in cand_key
                .iter_mut()
                .zip(wrapped_slice.iter().zip(mask.iter()))
            {
                *dst = w ^ m;
            }
            let expected_mac = bfe_mac_tag(&cand_key, nonce, tag, wrapped_slots, ct);
            if ct_eq_32(&expected_mac, provided_mac) {
                return Some(cand_key);
            }
            wipe_bytes_32(&mut cand_key);
        }
        None
    }

    /// Encrypts and authenticates a capability payload under `tag` with OR-slot encapsulation:
    /// decryption succeeds while at least one of the `BFE_K_SLOTS` slots remains non-zero.
    pub fn encrypt_for_tag(&self, tag: &[u8], plaintext: &[u8]) -> Result<Vec<u8>, &'static str> {
        let indices = Self::tag_indices_for_epoch(self.epoch, tag);
        let has_live_slot = indices
            .iter()
            .any(|&idx| self.key_slots.get(idx).is_some_and(|s| *s != [0_u8; 32]));
        if !has_live_slot {
            return Err("bfe_tag_punctured");
        }

        let mut master_key = fill_random_32()?;
        let nonce = fill_random_16()?;
        let mut wrapped_slots = Vec::with_capacity(BFE_K_SLOTS * 32);
        for idx in indices {
            if let Some(slot) = self.key_slots.get(idx)
                && *slot != [0_u8; 32]
            {
                let mut mask = bfe_slot_wrap_mask(slot, &nonce, tag);
                for (m, &k) in mask.iter_mut().zip(master_key.iter()) {
                    *m ^= k;
                }
                wrapped_slots.extend_from_slice(&mask);
                wipe_bytes_32(&mut mask);
            } else {
                wrapped_slots.extend_from_slice(&[0_u8; 32]);
            }
        }

        let mut stream = vec![0_u8; plaintext.len()];
        bfe_fill_stream(&master_key, &nonce, tag, &mut stream);
        let ciphertext: Vec<u8> = plaintext
            .iter()
            .zip(stream.iter())
            .map(|(&p, &s)| p ^ s)
            .collect();
        wipe_slice(&mut stream);

        let mac = bfe_mac_tag(&master_key, &nonce, tag, &wrapped_slots, &ciphertext);
        wipe_bytes_32(&mut master_key);

        let mut out =
            Vec::with_capacity(BFE_NONCE_LEN + wrapped_slots.len() + ciphertext.len() + 32);
        out.extend_from_slice(&nonce);
        out.extend_from_slice(&wrapped_slots);
        out.extend_from_slice(&ciphertext);
        out.extend_from_slice(&mac);
        Ok(out)
    }

    /// Decrypts and verifies a `BFE` capability token via any surviving non-zero slot. Fails once all `k` slots are punctured.
    pub fn decrypt_for_tag(&self, tag: &[u8], sealed: &[u8]) -> Result<Vec<u8>, &'static str> {
        let wrap_bytes = BFE_K_SLOTS * 32;
        let min_len = BFE_NONCE_LEN + wrap_bytes + 32;
        if sealed.len() < min_len {
            return Err("bfe_ciphertext_truncated");
        }
        let mut nonce = [0_u8; BFE_NONCE_LEN];
        for (dst, src) in nonce.iter_mut().zip(sealed.iter().take(BFE_NONCE_LEN)) {
            *dst = *src;
        }
        let wrapped_slots = sealed
            .get(BFE_NONCE_LEN..BFE_NONCE_LEN + wrap_bytes)
            .ok_or("bfe_ciphertext_truncated")?;
        let ct_end = sealed.len() - 32;
        let ct = sealed
            .get(BFE_NONCE_LEN + wrap_bytes..ct_end)
            .ok_or("bfe_ciphertext_truncated")?;
        let mut provided_mac = [0_u8; 32];
        for (dst, src) in provided_mac
            .iter_mut()
            .zip(sealed.get(ct_end..).unwrap_or(&[]).iter())
        {
            *dst = *src;
        }

        let mut recovered_key = Self::try_recover_with_slots(
            &self.key_slots,
            self.epoch,
            tag,
            &nonce,
            wrapped_slots,
            ct,
            &provided_mac,
        );
        if recovered_key.is_none() {
            for (ret_epoch, ret_slots) in self.retired_epochs.iter().rev() {
                recovered_key = Self::try_recover_with_slots(
                    ret_slots,
                    *ret_epoch,
                    tag,
                    &nonce,
                    wrapped_slots,
                    ct,
                    &provided_mac,
                );
                if recovered_key.is_some() {
                    break;
                }
            }
        }

        let Some(mut master_key) = recovered_key else {
            return Err("bfe_tag_punctured_or_invalid");
        };
        let mut stream = vec![0_u8; ct.len()];
        bfe_fill_stream(&master_key, &nonce, tag, &mut stream);
        let plaintext = ct.iter().zip(stream.iter()).map(|(&c, &s)| c ^ s).collect();
        wipe_slice(&mut stream);
        wipe_bytes_32(&mut master_key);
        Ok(plaintext)
    }

    /// Punctures `BFE_K_SLOTS` slots for `tag` in `O(k)` time across the active and retired epochs,
    /// triggering automatic epoch rollover if slot occupancy reaches 50%.
    pub fn puncture(&mut self, tag: &[u8]) {
        let indices = Self::tag_indices_for_epoch(self.epoch, tag);
        for idx in indices {
            if let Some(slot) = self.key_slots.get_mut(idx)
                && *slot != [0_u8; 32]
            {
                wipe_bytes_32(slot);
                self.zeroed_slots = self.zeroed_slots.saturating_add(1);
            }
        }
        for (ret_epoch, ret_slots) in &mut self.retired_epochs {
            let ret_indices = Self::tag_indices_for_epoch(*ret_epoch, tag);
            for idx in ret_indices {
                if let Some(slot) = ret_slots.get_mut(idx) {
                    wipe_bytes_32(slot);
                }
            }
        }
        self.puncture_count = self.puncture_count.saturating_add(1);
        if self.zeroed_slots.saturating_mul(2) >= BFE_SLOT_COUNT
            && let Err(_err) = self.rollover_epoch()
        {
            // Wipe state remains punctured; next key check fails closed.
            self.puncture_count = self.puncture_count.saturating_add(1);
        }
    }
}
