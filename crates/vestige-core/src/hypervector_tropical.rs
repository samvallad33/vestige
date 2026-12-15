//! Bitwise 10,240-bit hyperdimensional vectors (`Hypervector10k`), online linear-time
//! Sequitur hierarchical grammar induction, CTW integer surprise scoring, and exact
//! integer `TropicalQ16` semiring Kleene closure / Karp cycle-mean eigenvalues.

use std::collections::{BTreeMap, HashMap};

/// Fixed 64-bit word count for 10,240-bit binary hypervectors (`160 * 64 = 10_240`).
pub const HV_WORDS: usize = 160;
/// Bit dimension of `Hypervector10k`.
pub const HV_BITS: usize = 10_240;

/// 10,240-bit bitwise Vector Symbolic Architecture hypervector (`[u64; 160]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hypervector10k {
    /// Packed 64-bit lanes representing 10,240 bipolar components.
    pub words: [u64; HV_WORDS],
}

impl Hypervector10k {
    /// Zero hypervector.
    pub fn zero() -> Self {
        Self {
            words: [0_u64; HV_WORDS],
        }
    }

    /// Deterministically seeds a 10,240-bit hypervector using BLAKE3 XOF output.
    pub fn from_seed(domain: &[u8], label: &[u8]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(domain);
        h.update(&(label.len() as u64).to_le_bytes());
        h.update(label);
        let mut raw = [0_u8; HV_WORDS * 8];
        h.finalize_xof().fill(&mut raw);
        let mut words = [0_u64; HV_WORDS];
        for (i, w) in words.iter_mut().enumerate() {
            let off = i.saturating_mul(8);
            *w = u64::from_le_bytes([
                raw.get(off).copied().unwrap_or(0),
                raw.get(off + 1).copied().unwrap_or(0),
                raw.get(off + 2).copied().unwrap_or(0),
                raw.get(off + 3).copied().unwrap_or(0),
                raw.get(off + 4).copied().unwrap_or(0),
                raw.get(off + 5).copied().unwrap_or(0),
                raw.get(off + 6).copied().unwrap_or(0),
                raw.get(off + 7).copied().unwrap_or(0),
            ]);
        }
        Self { words }
    }

    /// Algebraic VSA bind operator via bitwise XOR.
    pub fn bind(&self, other: &Self) -> Self {
        let mut words = [0_u64; HV_WORDS];
        for (i, w) in words.iter_mut().enumerate() {
            let a = self.words.get(i).copied().unwrap_or(0);
            let b = other.words.get(i).copied().unwrap_or(0);
            *w = a ^ b;
        }
        Self { words }
    }

    /// Word-aligned cyclic permutation (`rho^shift`) breaking commutativity across role sequences.
    pub fn permute(&self, shift: usize) -> Self {
        let s = shift % HV_WORDS;
        let mut words = [0_u64; HV_WORDS];
        for (i, w) in words.iter_mut().enumerate() {
            let src = (i.saturating_add(HV_WORDS).saturating_sub(s)) % HV_WORDS;
            *w = self.words.get(src).copied().unwrap_or(0);
        }
        Self { words }
    }

    /// Majority-vote bundling across hypervectors with deterministic BLAKE3 tie breaking.
    pub fn bundle(items: &[&Self], tie_seed: u64) -> Self {
        if items.is_empty() {
            return Self::zero();
        }
        let n = items.len();
        let tie_hv = Self::from_seed(b"vestige:hv:bundle-tie:v1", &tie_seed.to_le_bytes());
        let mut words = [0_u64; HV_WORDS];

        for (w_idx, out_word) in words.iter_mut().enumerate() {
            let tie_word = tie_hv.words.get(w_idx).copied().unwrap_or(0);
            let mut acc_word = 0_u64;
            for bit in 0..64_u32 {
                let mask = 1_u64 << bit;
                let mut ones = 0_usize;
                for hv in items {
                    if (hv.words.get(w_idx).copied().unwrap_or(0) & mask) != 0 {
                        ones += 1;
                    }
                }
                let zeros = n.saturating_sub(ones);
                let set_one = match ones.cmp(&zeros) {
                    std::cmp::Ordering::Greater => true,
                    std::cmp::Ordering::Less => false,
                    std::cmp::Ordering::Equal => (tie_word & mask) != 0,
                };
                if set_one {
                    acc_word |= mask;
                }
            }
            *out_word = acc_word;
        }
        Self { words }
    }

    /// Exact Hamming distance across 10,240 bits.
    pub fn hamming_distance(&self, other: &Self) -> u32 {
        let mut dist = 0_u32;
        for i in 0..HV_WORDS {
            let a = self.words.get(i).copied().unwrap_or(0);
            let b = other.words.get(i).copied().unwrap_or(0);
            dist = dist.saturating_add((a ^ b).count_ones());
        }
        dist
    }

    /// Cosine-equivalent signed `Q16.16` similarity (`((10240 - 2 * popcnt) << 16) / 10240`).
    pub fn similarity_q16(&self, other: &Self) -> i32 {
        let popcnt = i64::from(self.hamming_distance(other));
        let num = (10_240_i64.saturating_sub(2_i64.saturating_mul(popcnt))) << 16;
        let scaled = (num / 10_240_i64).clamp(i64::from(i32::MIN), i64::from(i32::MAX));
        i32::try_from(scaled).unwrap_or(0)
    }
}

/// Non-terminal grammar rule emitted by online Sequitur induction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequiturRule {
    /// Non-terminal symbol identifier (`>= 0x8000_0000`).
    pub id: u32,
    /// Expansion sequence of terminal and/or non-terminal symbols.
    pub rhs: Vec<u32>,
    /// Active rule reference count in the grammar.
    pub usage: usize,
}

/// Compressed hierarchical Sequitur grammar preserving exact sequence reconstruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequiturGrammar {
    /// Top-level compressed sequence mixing terminals and non-terminal rule IDs.
    pub root: Vec<u32>,
    /// Non-terminal production rules keyed by `rule_id`.
    pub rules: BTreeMap<u32, SequiturRule>,
}

const NON_TERMINAL_BASE: u32 = 0x8000_0000;

fn inline_rule_symbol(symbols: &[u32], vid: u32, expansion: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(symbols.len().saturating_add(expansion.len()));
    for &sym in symbols {
        if sym == vid {
            out.extend_from_slice(expansion);
        } else {
            out.push(sym);
        }
    }
    out
}

impl SequiturGrammar {
    /// Compresses repetitive token sequences by folding repeated digrams and enforcing
    /// digram uniqueness and rule utility (`usage >= 2`).
    pub fn induce(tokens: &[u32]) -> Self {
        let reserved: std::collections::BTreeSet<u32> = tokens.iter().copied().collect();
        let mut seq = tokens.to_vec();
        let mut rules: BTreeMap<u32, SequiturRule> = BTreeMap::new();
        let mut next_rule_id = NON_TERMINAL_BASE;

        loop {
            let mut digram_counts: HashMap<(u32, u32), usize> = HashMap::new();
            for win in seq.windows(2) {
                if let (Some(&left_sym), Some(&right_sym)) = (win.first(), win.get(1)) {
                    *digram_counts.entry((left_sym, right_sym)).or_insert(0) += 1;
                }
            }

            let mut best_pair: Option<((u32, u32), usize)> = None;
            for (pair, count) in digram_counts {
                if count >= 2 {
                    match best_pair {
                        None => best_pair = Some((pair, count)),
                        Some((bp, bc)) if count > bc || (count == bc && pair < bp) => {
                            best_pair = Some((pair, count));
                        }
                        _ => {}
                    }
                }
            }
            let Some((pair, _)) = best_pair else {
                break;
            };

            while reserved.contains(&next_rule_id) || rules.contains_key(&next_rule_id) {
                next_rule_id = next_rule_id.wrapping_add(1);
            }
            let rid = next_rule_id;
            next_rule_id = next_rule_id.wrapping_add(1);

            let mut replaced = Vec::with_capacity(seq.len());
            let mut idx = 0_usize;
            let mut count_replaced = 0_usize;
            while idx < seq.len() {
                if idx + 1 < seq.len()
                    && seq.get(idx).copied() == Some(pair.0)
                    && seq.get(idx + 1).copied() == Some(pair.1)
                {
                    replaced.push(rid);
                    count_replaced += 1;
                    idx += 2;
                } else {
                    if let Some(&sym) = seq.get(idx) {
                        replaced.push(sym);
                    }
                    idx += 1;
                }
            }
            seq = replaced;
            rules.insert(
                rid,
                SequiturRule {
                    id: rid,
                    rhs: vec![pair.0, pair.1],
                    usage: count_replaced,
                },
            );
        }

        loop {
            let mut counts: HashMap<u32, usize> = HashMap::new();
            for &sym in &seq {
                if rules.contains_key(&sym) {
                    *counts.entry(sym).or_insert(0) += 1;
                }
            }
            for rule in rules.values() {
                for &sym in &rule.rhs {
                    if rules.contains_key(&sym) {
                        *counts.entry(sym).or_insert(0) += 1;
                    }
                }
            }
            let mut victim = None;
            for (&rid, rule) in &mut rules {
                let usage = counts.get(&rid).copied().unwrap_or(0);
                rule.usage = usage;
                if usage <= 1 && victim.is_none() {
                    victim = Some(rid);
                }
            }
            let Some(vid) = victim else {
                break;
            };
            let Some(vrule) = rules.remove(&vid) else {
                break;
            };
            seq = inline_rule_symbol(&seq, vid, &vrule.rhs);
            for rule in rules.values_mut() {
                rule.rhs = inline_rule_symbol(&rule.rhs, vid, &vrule.rhs);
            }
        }

        Self { root: seq, rules }
    }

    /// Deterministically expands the grammar back into exact original tokens.
    pub fn expand(&self) -> Vec<u32> {
        let mut out = Vec::new();
        let mut stack: Vec<u32> = self.root.iter().copied().rev().collect();
        while let Some(sym) = stack.pop() {
            if let Some(rule) = self.rules.get(&sym) {
                for &child in rule.rhs.iter().rev() {
                    stack.push(child);
                }
            } else {
                out.push(sym);
            }
        }
        out
    }
}

/// Deterministic integer algorithmic surprise (`delta K`) scorer using context byte counts
/// scaled into `Q16.16` bits-per-byte.
#[derive(Clone, Debug)]
pub struct CtwSurpriseScorer {
    depth: usize,
}

impl Default for CtwSurpriseScorer {
    fn default() -> Self {
        Self::new(4)
    }
}

fn integer_log2_q16(val: u64) -> u64 {
    if val <= 1 {
        return 0;
    }
    let k = val.ilog2();
    let rem = val.saturating_sub(1_u64 << k);
    let lin = u64::try_from((u128::from(rem) << 16) >> k).unwrap_or(u64::MAX);
    let sq_corr = (lin.saturating_mul(65_536_u64.saturating_sub(lin)) / 3) >> 16;
    let frac = lin.saturating_add(sq_corr);
    (u64::from(k) << 16).saturating_add(frac)
}

impl CtwSurpriseScorer {
    /// Creates an integer context-model surprise scorer with context length `depth`.
    pub fn new(depth: usize) -> Self {
        Self {
            depth: depth.clamp(1, 8),
        }
    }

    /// Scores `payload` in `Q16.16` bits per byte via hierarchical `0..=depth` CTW mixture.
    pub fn bits_per_byte_q16(&self, payload: &[u8]) -> u64 {
        if payload.is_empty() {
            return 0;
        }
        let mut ctx_counts: HashMap<(u8, u64), [u32; 256]> = HashMap::new();
        let mut ctx_totals: HashMap<(u8, u64), u32> = HashMap::new();
        let mut total_bits_q16 = 0_u64;

        for (i, &byte) in payload.iter().enumerate() {
            let max_d = self.depth.min(i);
            let mut p_mix_q24 = 65_536_u64;
            let mut ctx_packed = 0_u64;

            for d in 0..=max_d {
                if d > 0 {
                    let prev_b = payload.get(i - d).copied().unwrap_or(0);
                    ctx_packed |= u64::from(prev_b) << ((d - 1) * 8);
                }
                let key = (u8::try_from(d).unwrap_or(8), ctx_packed);
                let counts = ctx_counts.entry(key).or_insert([0_u32; 256]);
                let total = ctx_totals.entry(key).or_insert(0);
                let sym_cnt = counts.get(usize::from(byte)).copied().unwrap_or(0);

                let denom = 2_u64.saturating_mul(u64::from(*total)).saturating_add(256);
                let numer = 2_u64.saturating_mul(u64::from(sym_cnt)).saturating_add(1);
                let p_d_q24 = ((numer << 24).checked_div(denom).unwrap_or(65_536)).max(1);
                if d == 0 {
                    p_mix_q24 = p_d_q24;
                } else if *total > 0 {
                    p_mix_q24 = ((p_mix_q24.saturating_add(p_d_q24.saturating_mul(3))) / 4).max(1);
                }

                if let Some(slot) = counts.get_mut(usize::from(byte)) {
                    *slot = slot.saturating_add(1);
                }
                *total = total.saturating_add(1);
            }

            let neg_log2 = (24_u64 << 16).saturating_sub(integer_log2_q16(p_mix_q24));
            total_bits_q16 = total_bits_q16.saturating_add(neg_log2);
        }

        total_bits_q16
            .checked_div(u64::try_from(payload.len()).unwrap_or(u64::MAX).max(1))
            .unwrap_or(0)
    }

    /// Computes algorithmic surprise surge `delta K` relative to a baseline bits-per-byte score.
    pub fn delta_k_q16(&self, baseline_bpb_q16: u64, payload: &[u8]) -> i64 {
        let observed = i64::try_from(self.bits_per_byte_q16(payload)).unwrap_or(i64::MAX);
        let base = i64::try_from(baseline_bpb_q16).unwrap_or(i64::MAX);
        observed.saturating_sub(base)
    }
}

/// Exact integer `Q16.16` element of the min-plus tropical semiring (`i32::MAX` = `+infinity`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TropicalQ16(pub i32);

impl TropicalQ16 {
    /// Additive identity (`+infinity`) under `min`.
    pub const INF: Self = Self(i32::MAX);
    /// Multiplicative unit (`0`) under addition.
    pub const ZERO: Self = Self(0);

    /// Tropical addition: `min(self, other)`.
    pub fn tropical_add(self, other: Self) -> Self {
        Self(self.0.min(other.0))
    }

    /// Tropical multiplication: saturating `self + other` preserving `+INF` absorption without aliasing `INF`.
    pub fn tropical_mul(self, other: Self) -> Self {
        if self.0 == i32::MAX || other.0 == i32::MAX {
            return Self::INF;
        }
        Self(self.0.saturating_add(other.0).min(i32::MAX - 1))
    }
}

impl std::ops::Add for TropicalQ16 {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        self.tropical_add(other)
    }
}

impl std::ops::Mul for TropicalQ16 {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        self.tropical_mul(other)
    }
}

/// Computes exact all-pairs shortest path closure in the `TropicalQ16` min-plus semiring.
pub fn tropical_min_plus_closure_q16(n: usize, adj: &[Vec<TropicalQ16>]) -> Vec<Vec<TropicalQ16>> {
    let mut dist = vec![vec![TropicalQ16::INF; n]; n];
    for (i, row) in dist.iter_mut().enumerate().take(n) {
        if let Some(diag) = row.get_mut(i) {
            *diag = TropicalQ16::ZERO;
        }
        if let Some(src_row) = adj.get(i) {
            for (j, slot) in row.iter_mut().enumerate().take(n) {
                if let Some(&w) = src_row.get(j) {
                    *slot = *slot + w;
                }
            }
        }
    }

    for k in 0..n {
        for i in 0..n {
            let ik = dist
                .get(i)
                .and_then(|r| r.get(k).copied())
                .unwrap_or(TropicalQ16::INF);
            if ik == TropicalQ16::INF {
                continue;
            }
            for j in 0..n {
                let kj = dist
                    .get(k)
                    .and_then(|r| r.get(j).copied())
                    .unwrap_or(TropicalQ16::INF);
                let via = ik * kj;
                if let Some(cur) = dist.get_mut(i).and_then(|r| r.get_mut(j)) {
                    *cur = *cur + via;
                }
            }
        }
    }
    dist
}

/// Computes exact Karp maximum cycle mean eigenvalue in integer `Q16.16` (returns `None` on DAGs).
pub fn karp_max_cycle_mean_q16(n: usize, weights: &[Vec<Option<i32>>]) -> Option<i64> {
    if n == 0 {
        return None;
    }
    let mut dp: Vec<Vec<Option<i64>>> = vec![vec![None; n]; n + 1];
    for v in 0..n {
        if let Some(slot) = dp.get_mut(0).and_then(|r| r.get_mut(v)) {
            *slot = Some(0);
        }
    }

    for step in 0..n {
        for u in 0..n {
            let Some(cur) = dp.get(step).and_then(|r| r.get(u).copied()).flatten() else {
                continue;
            };
            let Some(row) = weights.get(u) else {
                continue;
            };
            for (v, &edge) in row.iter().enumerate().take(n) {
                if let Some(w) = edge {
                    let cand = cur.saturating_add(i64::from(w));
                    if let Some(target) = dp.get_mut(step + 1).and_then(|r| r.get_mut(v)) {
                        *target = Some(target.map_or(cand, |prev| prev.max(cand)));
                    }
                }
            }
        }
    }

    let mut best_max: Option<i64> = None;
    for v in 0..n {
        let Some(dn) = dp.get(n).and_then(|r| r.get(v).copied()).flatten() else {
            continue;
        };
        let mut vertex_min: Option<i64> = None;
        for m in 0..n {
            if let Some(dm) = dp.get(m).and_then(|r| r.get(v).copied()).flatten() {
                let len_diff = i64::try_from(n - m).unwrap_or(i64::MAX);
                let ratio = dn.saturating_sub(dm).div_euclid(len_diff.max(1));
                vertex_min = Some(vertex_min.map_or(ratio, |prev| prev.min(ratio)));
            }
        }
        if let Some(vm) = vertex_min {
            best_max = Some(best_max.map_or(vm, |prev| prev.max(vm)));
        }
    }
    best_max
}
