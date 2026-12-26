use super::*;

// ============================================================================
// 1. DETERMINISTIC Z-SET
// ============================================================================

/// Finite integer-weighted multiset (`BTreeMap<K, i32>`) with zero-weight pruning.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZSet<K: Ord> {
    pub(super) weights: BTreeMap<K, i32>,
}

impl<K: Ord + Clone> ZSet<K> {
    #[must_use]
    pub fn new() -> Self {
        Self {
            weights: BTreeMap::new(),
        }
    }

    /// Add `delta` to `key`, removing `key` if the resulting weight is `0`.
    pub fn insert(&mut self, key: K, delta: i32) {
        if delta == 0 {
            return;
        }
        let next = self
            .weights
            .get(&key)
            .copied()
            .unwrap_or(0)
            .saturating_add(delta);
        if next == 0 {
            self.weights.remove(&key);
        } else {
            self.weights.insert(key, next);
        }
    }

    /// Remove `key` completely and return its previous weight if any.
    pub fn remove(&mut self, key: &K) -> Option<i32> {
        self.weights.remove(key)
    }

    /// Pointwise addition of another `ZSet` delta.
    pub fn add_delta(&mut self, delta: &Self) {
        for (k, &w) in &delta.weights {
            self.insert(k.clone(), w);
        }
    }

    #[must_use]
    pub fn weight(&self, key: &K) -> i32 {
        self.weights.get(key).copied().unwrap_or(0)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&K, &i32)> {
        self.weights.iter()
    }
}

// ============================================================================
// 2. UNBOUNDED GROUP MASK (128-BIT INLINE + FIXEDBITSET SPILL)
// ============================================================================

/// Unbounded bitmask for query-term group membership.
/// Uses an inline `[u64; 2]` for groups `0..128` and spills to `FixedBitSet`
/// cleanly for `>= 128` groups without silently dropping high group indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GroupMask {
    Inline([u64; 2]),
    Spilled(FixedBitSet),
}

impl Default for GroupMask {
    fn default() -> Self {
        Self::new()
    }
}

impl GroupMask {
    #[must_use]
    pub const fn new() -> Self {
        Self::Inline([0, 0])
    }

    #[must_use]
    pub const fn from_u64(mask: u64) -> Self {
        Self::Inline([mask, 0])
    }

    #[must_use]
    pub fn with_capacity(bits: usize) -> Self {
        if bits <= 128 {
            Self::Inline([0, 0])
        } else {
            Self::Spilled(FixedBitSet::with_capacity(bits))
        }
    }

    /// Set bit `idx` (grows transparently beyond 128 bits).
    pub fn set(&mut self, idx: usize) {
        match self {
            Self::Inline(words) if idx < 128 => {
                if let Some(word) = words.get_mut(idx / 64) {
                    *word |= 1u64 << (idx % 64);
                }
            }
            Self::Inline(words) => {
                let mut fb = FixedBitSet::with_capacity(idx + 1);
                for bit in 0..64 {
                    if (words[0] & (1u64 << bit)) != 0 {
                        fb.insert(bit);
                    }
                    if (words[1] & (1u64 << bit)) != 0 {
                        fb.insert(64 + bit);
                    }
                }
                fb.insert(idx);
                *self = Self::Spilled(fb);
            }
            Self::Spilled(fb) => {
                if idx >= fb.len() {
                    fb.grow(idx + 1);
                }
                fb.insert(idx);
            }
        }
    }

    #[must_use]
    pub fn contains(&self, idx: usize) -> bool {
        match self {
            Self::Inline(words) => {
                if idx >= 128 {
                    false
                } else {
                    words
                        .get(idx / 64)
                        .is_some_and(|w| (*w & (1u64 << (idx % 64))) != 0)
                }
            }
            Self::Spilled(fb) => idx < fb.len() && fb.contains(idx),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Inline(words) => words[0] == 0 && words[1] == 0,
            Self::Spilled(fb) => fb.is_clear(),
        }
    }

    #[must_use]
    pub fn count_ones(&self) -> u32 {
        match self {
            Self::Inline(words) => words[0].count_ones() + words[1].count_ones(),
            Self::Spilled(fb) => u32::try_from(fb.count_ones(..)).unwrap_or(u32::MAX),
        }
    }

    #[must_use]
    pub fn bitand_count(&self, other: &Self) -> u32 {
        match (self, other) {
            (Self::Inline(a), Self::Inline(b)) => {
                (a[0] & b[0]).count_ones() + (a[1] & b[1]).count_ones()
            }
            (Self::Inline(a), Self::Spilled(b)) | (Self::Spilled(b), Self::Inline(a)) => {
                let mut count = 0u32;
                for bit in 0..64 {
                    if (a[0] & (1u64 << bit)) != 0 && bit < b.len() && b.contains(bit) {
                        count += 1;
                    }
                    if (a[1] & (1u64 << bit)) != 0 && (64 + bit) < b.len() && b.contains(64 + bit) {
                        count += 1;
                    }
                }
                count
            }
            (Self::Spilled(a), Self::Spilled(b)) => {
                u32::try_from(a.intersection(b).count()).unwrap_or(u32::MAX)
            }
        }
    }

    pub fn or_assign(&mut self, other: &Self) {
        match (self, other) {
            (Self::Inline(a), Self::Inline(b)) => {
                a[0] |= b[0];
                a[1] |= b[1];
            }
            (target, Self::Inline(b)) => {
                for bit in 0..64 {
                    if (b[0] & (1u64 << bit)) != 0 {
                        target.set(bit);
                    }
                    if (b[1] & (1u64 << bit)) != 0 {
                        target.set(64 + bit);
                    }
                }
            }
            (target, Self::Spilled(b)) => {
                for bit in b.ones() {
                    target.set(bit);
                }
            }
        }
    }

    /// Low 64 bits for backward compatibility with legacy 64-bit masks.
    #[must_use]
    pub fn to_u64_low(&self) -> u64 {
        match self {
            Self::Inline(words) => words[0],
            Self::Spilled(fb) => {
                let mut out = 0u64;
                for bit in 0..64 {
                    if bit < fb.len() && fb.contains(bit) {
                        out |= 1u64 << bit;
                    }
                }
                out
            }
        }
    }
}
