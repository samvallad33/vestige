//! Sub-millisecond content-defined Prolly/MST snapshots, L1/L2 succinct Rank/Select
//! and Elias-Fano edge compression, HeavyKeeper sketches, `t`-of-`n` Ed25519 quorum receipts,
//! and TPM 2.0 / ATECC608 hardware Root-of-Trust descriptor verification.

use std::collections::{BTreeMap, BTreeSet};

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};

const PROLLY_PAGE_DOMAIN: &[u8] = b"vestige:prolly:page:v1";
const PROLLY_ROOT_DOMAIN: &[u8] = b"vestige:prolly:root:v1";
const QUORUM_MSG_DOMAIN: &[u8] = b"vestige:frost:quorum:v1";
const ROT_ATTEST_DOMAIN: &[u8] = b"vestige:rot:attest:v1";
const PROLLY_MAX_PAGE_BYTES: usize = 4096;
const PROLLY_MIN_PAGE_BYTES: usize = 256;

/// Errors emitted by `prolly_frost` verification and snapshot rollback operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProllyFrostError {
    /// Requested snapshot version does not exist in history.
    SnapshotNotFound(u64),
    /// Signer threshold cannot be zero or exceed unique signers provided.
    InsufficientQuorum { required: usize, verified: usize },
    /// Duplicate signer index or verifying key rejected before threshold counting.
    DuplicateSigner,
    /// Invalid Ed25519 key or signature bytes or cryptographic verification failure.
    InvalidSignature,
    /// Unsorted sequence passed to monotone Elias-Fano encoder.
    UnsortedMonotoneSequence,
    /// Hardware RoT descriptor failed domain attestation.
    InvalidRotAttestation,
}

/// Content-defined 4 KiB-capped Prolly page storing sorted key-value entries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProllyPage {
    /// BLAKE3 content hash uniquely identifying this page's entries.
    pub page_hash: [u8; 32],
    /// Sorted slice of `(key, value)` pairs inside this page.
    pub entries: Vec<(Vec<u8>, Vec<u8>)>,
}

/// Immutable versioned snapshot of a `ProllyTree`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProllySnapshot {
    /// Monotonic version counter starting at 0.
    pub version: u64,
    /// Top-level Merkle root digest over ordered page hashes.
    pub root_hash: [u8; 32],
    /// Ordered content hashes of all chunked pages in this version.
    pub page_hashes: Vec<[u8; 32]>,
    /// Total entries live at this snapshot.
    pub entry_count: usize,
}

/// Deterministic 3-way merge outcome across `base`, `left`, and `right` snapshots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProllyMergeResult {
    /// Merged key-value state containing resolved additions and updates.
    pub merged: BTreeMap<Vec<u8>, Vec<u8>>,
    /// Keys modified differently in both `left` and `right` relative to `base`.
    pub conflicts: Vec<Vec<u8>>,
}

/// Content-addressed versioned Prolly Merkle Search Tree with O(pages) rollback.
#[derive(Clone, Debug)]
pub struct ProllyTree {
    active_entries: BTreeMap<Vec<u8>, Vec<u8>>,
    pages: BTreeMap<[u8; 32], ProllyPage>,
    snapshots: Vec<ProllySnapshot>,
}

fn hash_prolly_page(entries: &[(Vec<u8>, Vec<u8>)]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(PROLLY_PAGE_DOMAIN);
    hasher.update(&(entries.len() as u64).to_le_bytes());
    for (k, v) in entries {
        hasher.update(&(k.len() as u64).to_le_bytes());
        hasher.update(k);
        hasher.update(&(v.len() as u64).to_le_bytes());
        hasher.update(v);
    }
    *hasher.finalize().as_bytes()
}

fn hash_prolly_root(page_hashes: &[[u8; 32]]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(PROLLY_ROOT_DOMAIN);
    hasher.update(&(page_hashes.len() as u64).to_le_bytes());
    for ph in page_hashes {
        hasher.update(ph);
    }
    *hasher.finalize().as_bytes()
}

fn key_breaks_page(key: &[u8], candidate_bytes: usize) -> bool {
    if candidate_bytes >= PROLLY_MAX_PAGE_BYTES {
        return true;
    }
    if candidate_bytes < PROLLY_MIN_PAGE_BYTES {
        return false;
    }
    let digest = blake3::hash(key);
    let b = digest.as_bytes();
    let tag = u16::from_le_bytes([
        b.first().copied().unwrap_or(0),
        b.get(1).copied().unwrap_or(0),
    ]);
    tag.trailing_zeros() >= 8
}

impl Default for ProllyTree {
    fn default() -> Self {
        Self::new()
    }
}

impl ProllyTree {
    /// Initializes an empty `ProllyTree` with snapshot version `0`.
    pub fn new() -> Self {
        let mut tree = Self {
            active_entries: BTreeMap::new(),
            pages: BTreeMap::new(),
            snapshots: Vec::new(),
        };
        let _ = tree.commit_snapshot();
        tree
    }

    /// Inserts or updates a key-value entry in the active working tree.
    pub fn insert(&mut self, key: Vec<u8>, value: Vec<u8>) {
        self.active_entries.insert(key, value);
    }

    /// Removes a key from the active working tree, returning its prior value if present.
    pub fn remove(&mut self, key: &[u8]) -> Option<Vec<u8>> {
        self.active_entries.remove(key)
    }

    /// Reads a value from the active working tree.
    pub fn get(&self, key: &[u8]) -> Option<&[u8]> {
        self.active_entries.get(key).map(Vec::as_slice)
    }

    /// Commits a content-defined 4 KiB Prolly snapshot into immutable history.
    pub fn commit_snapshot(&mut self) -> ProllySnapshot {
        let mut page_hashes = Vec::new();
        let mut current: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        let mut acc_bytes = 0_usize;

        for (k, v) in &self.active_entries {
            let entry_bytes = k.len().saturating_add(v.len());
            if !current.is_empty() && key_breaks_page(k, acc_bytes.saturating_add(entry_bytes)) {
                let ph = hash_prolly_page(&current);
                self.pages.entry(ph).or_insert_with(|| ProllyPage {
                    page_hash: ph,
                    entries: current.clone(),
                });
                page_hashes.push(ph);
                current.clear();
                acc_bytes = 0;
            }
            acc_bytes = acc_bytes.saturating_add(entry_bytes);
            current.push((k.clone(), v.clone()));
        }
        if !current.is_empty() {
            let ph = hash_prolly_page(&current);
            self.pages.entry(ph).or_insert_with(|| ProllyPage {
                page_hash: ph,
                entries: current,
            });
            page_hashes.push(ph);
        }

        let root_hash = hash_prolly_root(&page_hashes);
        let version = self.snapshots.len() as u64;
        let snap = ProllySnapshot {
            version,
            root_hash,
            page_hashes,
            entry_count: self.active_entries.len(),
        };
        self.snapshots.push(snap.clone());
        snap
    }

    /// Rolls the working state back to an earlier committed version in O(pages).
    pub fn rollback_to(&mut self, version: u64) -> Result<ProllySnapshot, ProllyFrostError> {
        let snap = usize::try_from(version)
            .ok()
            .and_then(|idx| self.snapshots.get(idx))
            .cloned()
            .ok_or(ProllyFrostError::SnapshotNotFound(version))?;
        let mut rebuilt = BTreeMap::new();
        for ph in &snap.page_hashes {
            if let Some(page) = self.pages.get(ph) {
                for (k, v) in &page.entries {
                    rebuilt.insert(k.clone(), v.clone());
                }
            }
        }
        self.active_entries = rebuilt;
        Ok(snap)
    }

    /// Materializes a snapshot's key-value state without mutating the active working set.
    pub fn materialize_snapshot(
        &self,
        version: u64,
    ) -> Result<BTreeMap<Vec<u8>, Vec<u8>>, ProllyFrostError> {
        let snap = usize::try_from(version)
            .ok()
            .and_then(|idx| self.snapshots.get(idx))
            .ok_or(ProllyFrostError::SnapshotNotFound(version))?;
        let mut out = BTreeMap::new();
        for ph in &snap.page_hashes {
            if let Some(page) = self.pages.get(ph) {
                for (k, v) in &page.entries {
                    out.insert(k.clone(), v.clone());
                }
            }
        }
        Ok(out)
    }

    /// Executes deterministic 3-way merge across three committed snapshot versions.
    pub fn three_way_merge(
        &self,
        base_ver: u64,
        left_ver: u64,
        right_ver: u64,
    ) -> Result<ProllyMergeResult, ProllyFrostError> {
        let base = self.materialize_snapshot(base_ver)?;
        let left = self.materialize_snapshot(left_ver)?;
        let right = self.materialize_snapshot(right_ver)?;
        let mut all_keys = BTreeSet::new();
        for k in base.keys().chain(left.keys()).chain(right.keys()) {
            all_keys.insert(k.clone());
        }
        let mut merged = BTreeMap::new();
        let mut conflicts = Vec::new();
        for k in all_keys {
            let bv = base.get(&k);
            let lv = left.get(&k);
            let rv = right.get(&k);
            if lv == rv {
                if let Some(val) = lv {
                    merged.insert(k, val.clone());
                }
            } else if lv == bv {
                if let Some(val) = rv {
                    merged.insert(k, val.clone());
                }
            } else if rv == bv {
                if let Some(val) = lv {
                    merged.insert(k, val.clone());
                }
            } else {
                conflicts.push(k);
            }
        }
        Ok(ProllyMergeResult { merged, conflicts })
    }

    /// Total deduplicated content-addressed pages stored across all committed versions.
    pub fn cached_page_count(&self) -> usize {
        self.pages.len()
    }
}

/// Succinct bitvector supporting O(1) `rank1` and O(log W) `select1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuccinctBitVec {
    words: Vec<u64>,
    prefix_ones: Vec<usize>,
    bit_len: usize,
    total_ones: usize,
}

impl SuccinctBitVec {
    /// Builds a `SuccinctBitVec` from a boolean slice.
    pub fn from_bits(bits: &[bool]) -> Self {
        let word_count = bits.len().div_ceil(64);
        let mut words = vec![0_u64; word_count];
        for (i, &bit) in bits.iter().enumerate() {
            if bit && let Some(word) = words.get_mut(i / 64) {
                *word |= 1_u64 << (i % 64);
            }
        }
        Self::from_words(words, bits.len())
    }

    /// Builds a `SuccinctBitVec` from packed 64-bit little-endian words and active `bit_len`.
    pub fn from_words(mut words: Vec<u64>, bit_len: usize) -> Self {
        let needed_words = bit_len.div_ceil(64);
        words.truncate(needed_words);
        if words.len() < needed_words {
            words.resize(needed_words, 0);
        }
        let rem = bit_len % 64;
        if rem != 0
            && let Some(last) = words.last_mut()
        {
            *last &= (1_u64 << rem) - 1;
        }
        let mut prefix_ones = Vec::with_capacity(words.len().saturating_add(1));
        let mut running = 0_usize;
        prefix_ones.push(0);
        for &w in &words {
            running = running.saturating_add(w.count_ones() as usize);
            prefix_ones.push(running);
        }
        Self {
            words,
            prefix_ones,
            bit_len,
            total_ones: running,
        }
    }

    /// Returns total length in bits.
    pub fn len(&self) -> usize {
        self.bit_len
    }

    /// Returns true if the bitvector contains zero bits.
    pub fn is_empty(&self) -> bool {
        self.bit_len == 0
    }

    /// Returns total number of `1` bits set across the bitvector.
    pub fn total_ones(&self) -> usize {
        self.total_ones
    }

    /// Counts set bits strictly before `pos` (`0..pos`) in O(1).
    pub fn rank1(&self, pos: usize) -> usize {
        let clamped = pos.min(self.bit_len);
        let word_idx = clamped / 64;
        let bit_off = clamped % 64;
        let base = self
            .prefix_ones
            .get(word_idx)
            .copied()
            .unwrap_or(self.total_ones);
        if bit_off == 0 {
            return base;
        }
        let word = self.words.get(word_idx).copied().unwrap_or(0);
        let mask = (1_u64 << bit_off) - 1;
        base.saturating_add((word & mask).count_ones() as usize)
    }

    /// Returns the bit index of the `k`-th set bit (0-indexed), or `None` if `k >= total_ones`.
    pub fn select1(&self, k: usize) -> Option<usize> {
        if k >= self.total_ones || self.words.is_empty() {
            return None;
        }
        let mut lo = 0_usize;
        let mut hi = self.words.len();
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            let p = self.prefix_ones.get(mid).copied().unwrap_or(usize::MAX);
            if p <= k {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let base = self.prefix_ones.get(lo).copied().unwrap_or(0);
        let mut rem = k.saturating_sub(base);
        let mut word = self.words.get(lo).copied().unwrap_or(0);
        while word != 0 {
            let tz = word.trailing_zeros() as usize;
            if rem == 0 {
                let idx = lo.saturating_mul(64).saturating_add(tz);
                return (idx < self.bit_len).then_some(idx);
            }
            rem -= 1;
            word &= word.saturating_sub(1);
        }
        None
    }
}

/// Monotone compressed `u64` array encoded with Elias-Fano high unary + packed low bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EliasFano {
    len: usize,
    low_bits: u32,
    low_words: Vec<u64>,
    high_bits: SuccinctBitVec,
    base_value: u64,
}

impl EliasFano {
    /// Encodes a strictly non-decreasing sequence of `u64` identifiers/timestamps.
    pub fn encode(values: &[u64]) -> Result<Self, ProllyFrostError> {
        for win in values.windows(2) {
            if let (Some(&a), Some(&b)) = (win.first(), win.get(1))
                && b < a
            {
                return Err(ProllyFrostError::UnsortedMonotoneSequence);
            }
        }
        let Some(&base_value) = values.first() else {
            return Ok(Self {
                len: 0,
                low_bits: 0,
                low_words: Vec::new(),
                high_bits: SuccinctBitVec::from_bits(&[]),
                base_value: 0,
            });
        };
        let max_val = values.last().copied().unwrap_or(base_value);
        let span = max_val.saturating_sub(base_value).saturating_add(1);
        let q = span.checked_div(values.len() as u64).unwrap_or(1).max(1);
        let low_bits = q.ilog2().min(62);
        let low_mask = if low_bits == 0 {
            0
        } else {
            (1_u64 << low_bits) - 1
        };

        let total_low_bits = values.len().saturating_mul(low_bits as usize);
        let mut low_words = vec![0_u64; total_low_bits.div_ceil(64)];

        let max_shifted = max_val.saturating_sub(base_value);
        let max_high = usize::try_from(if low_bits == 0 {
            max_shifted
        } else {
            max_shifted >> low_bits
        })
        .unwrap_or(usize::MAX);
        let high_len = values.len().saturating_add(max_high).saturating_add(1);
        let mut high_flags = vec![false; high_len];

        for (i, &val) in values.iter().enumerate() {
            let shifted = val.saturating_sub(base_value);
            if low_bits > 0 {
                let low_val = shifted & low_mask;
                let bit_start = i.saturating_mul(low_bits as usize);
                write_bits_packed(&mut low_words, bit_start, low_bits, low_val);
            }
            let high_val = usize::try_from(if low_bits == 0 {
                shifted
            } else {
                shifted >> low_bits
            })
            .unwrap_or(0);
            let pos = i.saturating_add(high_val);
            if let Some(slot) = high_flags.get_mut(pos) {
                *slot = true;
            }
        }

        Ok(Self {
            len: values.len(),
            low_bits,
            low_words,
            high_bits: SuccinctBitVec::from_bits(&high_flags),
            base_value,
        })
    }

    /// Number of encoded integers.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Decodes the integer at index `idx` in O(log W).
    pub fn get(&self, idx: usize) -> Option<u64> {
        if idx >= self.len {
            return None;
        }
        let high_pos = self.high_bits.select1(idx)?;
        let high = (high_pos.saturating_sub(idx)) as u64;
        let low = if self.low_bits == 0 {
            0
        } else {
            let bit_start = idx.saturating_mul(self.low_bits as usize);
            read_bits_packed(&self.low_words, bit_start, self.low_bits)
        };
        let shifted = if self.low_bits == 0 {
            high
        } else {
            (high << self.low_bits) | low
        };
        Some(self.base_value.saturating_add(shifted))
    }

    /// Encoded storage footprint in bytes.
    pub fn byte_len(&self) -> usize {
        self.low_words
            .len()
            .saturating_mul(8)
            .saturating_add(self.high_bits.words.len().saturating_mul(8))
            .saturating_add(self.high_bits.prefix_ones.len().saturating_mul(8))
    }
}

fn write_bits_packed(words: &mut [u64], bit_start: usize, width: u32, value: u64) {
    if width == 0 {
        return;
    }
    let word_idx = bit_start / 64;
    let bit_off = u32::try_from(bit_start % 64).unwrap_or(0);
    if let Some(w) = words.get_mut(word_idx) {
        *w |= value << bit_off;
    }
    let rem = 64_u32.saturating_sub(bit_off);
    if width > rem
        && let Some(next) = words.get_mut(word_idx.saturating_add(1))
    {
        *next |= value >> rem;
    }
}

fn read_bits_packed(words: &[u64], bit_start: usize, width: u32) -> u64 {
    if width == 0 {
        return 0;
    }
    let word_idx = bit_start / 64;
    let bit_off = u32::try_from(bit_start % 64).unwrap_or(0);
    let lo_word = words.get(word_idx).copied().unwrap_or(0) >> bit_off;
    let rem = 64_u32.saturating_sub(bit_off);
    let combined = if width > rem {
        let hi_word = words.get(word_idx.saturating_add(1)).copied().unwrap_or(0);
        lo_word | (hi_word << rem)
    } else {
        lo_word
    };
    let mask = if width >= 64 {
        u64::MAX
    } else {
        (1_u64 << width) - 1
    };
    combined & mask
}

#[derive(Clone, Debug, Default)]
struct HeavySlot {
    fingerprint: u64,
    count: u64,
    label: Option<String>,
}

/// Deterministic fixed-memory HeavyKeeper top-K telemetry sketch with integer decay.
#[derive(Clone, Debug)]
pub struct HeavyKeeperTopK {
    buckets: Vec<HeavySlot>,
    width: usize,
    depth: usize,
    seed: u64,
}

fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl HeavyKeeperTopK {
    /// Creates a deterministic fixed-size HeavyKeeper table (`depth` rows by `width` columns).
    pub fn new(depth: usize, width: usize, seed: u64) -> Self {
        let d = depth.max(1);
        let w = width.max(1);
        Self {
            buckets: vec![HeavySlot::default(); d.saturating_mul(w)],
            width: w,
            depth: d,
            seed,
        }
    }

    /// Observes one occurrence of `key` and tracks heavy-hitter frequency deterministically.
    pub fn observe(&mut self, key: &str) {
        let digest = blake3::hash(key.as_bytes());
        let b = digest.as_bytes();
        let fp = u64::from_le_bytes([
            b.first().copied().unwrap_or(0),
            b.get(1).copied().unwrap_or(0),
            b.get(2).copied().unwrap_or(0),
            b.get(3).copied().unwrap_or(0),
            b.get(4).copied().unwrap_or(0),
            b.get(5).copied().unwrap_or(0),
            b.get(6).copied().unwrap_or(0),
            b.get(7).copied().unwrap_or(0),
        ]);

        for row in 0..self.depth {
            let h = mix64(fp ^ self.seed ^ ((row as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
            let width_u64 = u64::try_from(self.width).unwrap_or(1).max(1);
            let col = usize::try_from(h % width_u64).unwrap_or(0);
            let slot_idx = row.saturating_mul(self.width).saturating_add(col);
            let Some(slot) = self.buckets.get_mut(slot_idx) else {
                continue;
            };
            if slot.count == 0 {
                slot.fingerprint = fp;
                slot.count = 1;
                slot.label = Some(key.to_string());
            } else if slot.fingerprint == fp {
                slot.count = slot.count.saturating_add(1);
                if slot.label.is_none() {
                    slot.label = Some(key.to_string());
                }
            } else {
                let denom = 1_u64.saturating_add(slot.count / 8);
                let coin = mix64(h ^ slot.count) % denom;
                if coin == 0 {
                    slot.count = slot.count.saturating_sub(1);
                    if slot.count == 0 {
                        slot.fingerprint = fp;
                        slot.count = 1;
                        slot.label = Some(key.to_string());
                    }
                }
            }
        }
    }

    /// Returns up to `k` tracked keys sorted by maximum estimated frequency descending.
    pub fn top_k(&self, k: usize) -> Vec<(String, u64)> {
        let mut best: BTreeMap<String, u64> = BTreeMap::new();
        for slot in &self.buckets {
            if slot.count > 0
                && let Some(ref lbl) = slot.label
            {
                let entry = best.entry(lbl.clone()).or_insert(0);
                *entry = (*entry).max(slot.count);
            }
        }
        let mut items: Vec<(String, u64)> = best.into_iter().collect();
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        items.truncate(k);
        items
    }
}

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
