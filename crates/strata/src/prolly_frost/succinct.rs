//! Succinct Rank/Select bitvectors, Elias-Fano compression, and HeavyKeeper top-K sketches.

use std::collections::BTreeMap;

use super::ProllyFrostError;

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
