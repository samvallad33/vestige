//! Scratch buffers, spread-sampler slots, capped top-K ranking, and union-find helpers.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use super::types::{Kept, NO_PARENT};

#[derive(Debug, Clone, Copy)]
pub(super) struct Adj {
    pub(super) to: u32,
    pub(super) kind: u16,
    pub(super) forward: bool,
}

pub(super) struct Scratch {
    pub(super) stamp: Vec<u32>,
    pub(super) current: u32,
    pub(super) dist: Vec<u32>,
    pub(super) parent: Vec<(u32, u16, bool)>,
    pub(super) best: Vec<f64>,
}

impl Scratch {
    pub(super) fn new(n: usize) -> Self {
        Self {
            stamp: vec![0; n],
            current: 0,
            dist: vec![0; n],
            parent: vec![(NO_PARENT, 0, true); n],
            best: vec![0.0; n],
        }
    }

    pub(super) fn reset(&mut self) {
        self.current = self.current.wrapping_add(1);
        if self.current == 0 {
            self.stamp.fill(0);
            self.current = 1;
        }
    }

    pub(super) fn seen(&self, node: u32) -> bool {
        self.stamp
            .get(node as usize)
            .is_some_and(|&stamp| stamp == self.current)
    }

    pub(super) fn visit(&mut self, node: u32, dist: u32, parent: (u32, u16, bool)) {
        let at = node as usize;
        if let Some(slot) = self.stamp.get_mut(at) {
            *slot = self.current;
        }
        if let Some(slot) = self.dist.get_mut(at) {
            *slot = dist;
        }
        if let Some(slot) = self.parent.get_mut(at) {
            *slot = parent;
        }
    }

    pub(super) fn distance(&self, node: u32) -> Option<u32> {
        self.seen(node)
            .then(|| self.dist.get(node as usize).copied())
            .flatten()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Slot {
    pub(super) s: usize,
    pub(super) p: usize,
    pub(super) i: usize,
}

impl Slot {
    pub(super) const START: Slot = Slot { s: 1, p: 0, i: 0 };

    pub(super) fn normalize(mut self, n: usize) -> Option<Slot> {
        loop {
            if self.s == 0 || self.s >= n {
                return None;
            }
            let block = self.i / self.s;
            if block % 2 != self.p {
                self.i = (block + 1).checked_mul(self.s)?;
                continue;
            }
            if self.i.checked_add(self.s)? >= n {
                if self.p == 0 {
                    self.p = 1;
                    self.i = self.s;
                } else {
                    self.s += 1;
                    self.p = 0;
                    self.i = 0;
                }
                continue;
            }
            return Some(self);
        }
    }

    pub(super) fn next(self, n: usize) -> Option<Slot> {
        Slot {
            i: self.i + 1,
            ..self
        }
        .normalize(n)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Cursor {
    pub(super) window: usize,
    pub(super) measured_offset: usize,
    pub(super) slot: Option<Slot>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Ranked {
    pub(super) score: f64,
    pub(super) support: u32,
    pub(super) a: u32,
    pub(super) b: u32,
}

impl Eq for Ranked {}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then(other.support.cmp(&self.support))
            .then(self.a.cmp(&other.a))
            .then(self.b.cmp(&other.b))
    }
}

pub(super) trait PagePair: Copy + Ord {
    fn ends(&self) -> (u32, u32);
}

impl PagePair for Kept {
    fn ends(&self) -> (u32, u32) {
        (self.a, self.b)
    }
}

impl PagePair for Ranked {
    fn ends(&self) -> (u32, u32) {
        (self.a, self.b)
    }
}

pub(super) struct CappedTop<T: PagePair> {
    keep: usize,
    cap: usize,
    plain: BinaryHeap<T>,
    per: HashMap<u32, BinaryHeap<T>>,
}

impl<T: PagePair> CappedTop<T> {
    pub(super) fn new(picks: usize, cap: usize) -> Self {
        let keep = if cap == usize::MAX {
            picks
        } else {
            cap.saturating_add(2)
                .saturating_mul(picks)
                .saturating_add(1)
        };
        Self {
            keep,
            cap,
            plain: BinaryHeap::new(),
            per: HashMap::new(),
        }
    }

    pub(super) fn offer(&mut self, item: T) {
        if self.keep == 0 {
            return;
        }
        if self.cap == usize::MAX {
            self.plain.push(item);
            if self.plain.len() > self.keep {
                self.plain.pop();
            }
            return;
        }
        let (a, b) = item.ends();
        for member in [a, b] {
            let heap = self.per.entry(member).or_default();
            heap.push(item);
            if heap.len() > self.keep {
                heap.pop();
            }
        }
    }

    pub(super) fn candidates(self) -> Vec<T> {
        if self.cap == usize::MAX {
            return self.plain.into_sorted_vec();
        }
        let mut all: Vec<T> = self.per.into_values().flatten().collect();
        all.sort_unstable();
        all.dedup();
        all
    }
}

pub(super) fn select_with_fill<T: PagePair>(candidates: Vec<T>, k: usize, cap: usize) -> Vec<T> {
    let mut used: HashMap<u32, usize> = HashMap::new();
    let mut picks = Vec::with_capacity(k);
    let mut over = Vec::new();
    for item in candidates {
        if picks.len() >= k {
            break;
        }
        let (a, b) = item.ends();
        if used.get(&a).copied().unwrap_or(0) < cap && used.get(&b).copied().unwrap_or(0) < cap {
            *used.entry(a).or_default() += 1;
            *used.entry(b).or_default() += 1;
            picks.push(item);
        } else {
            over.push(item);
        }
    }
    let room = k - picks.len();
    picks.extend(over.into_iter().take(room));
    picks
}

pub(super) fn greedy_rounds<T: PagePair>(
    candidates: Vec<T>,
    cap: usize,
    need: usize,
) -> (Vec<T>, Vec<usize>) {
    let mut sequence = Vec::new();
    let mut round_ends = Vec::new();
    let mut left = candidates;
    while sequence.len() < need && !left.is_empty() {
        let mut used: HashMap<u32, usize> = HashMap::new();
        let mut rest = Vec::with_capacity(left.len());
        for item in left {
            let (a, b) = item.ends();
            if used.get(&a).copied().unwrap_or(0) < cap && used.get(&b).copied().unwrap_or(0) < cap
            {
                *used.entry(a).or_default() += 1;
                *used.entry(b).or_default() += 1;
                sequence.push(item);
            } else {
                rest.push(item);
            }
        }
        round_ends.push(sequence.len());
        left = rest;
    }
    (sequence, round_ends)
}

pub(super) struct LaneSlice {
    pub(super) pairs: Vec<Ranked>,
    pub(super) eligible: u64,
    pub(super) members: usize,
}

pub(super) fn find(parent: &mut [u32], mut node: u32) -> u32 {
    while let Some(&p) = parent.get(node as usize) {
        if p == node {
            break;
        }
        let up = parent.get(p as usize).copied().unwrap_or(p);
        if let Some(slot) = parent.get_mut(node as usize) {
            *slot = up;
        }
        node = up;
    }
    node
}

pub(super) fn union(parent: &mut [u32], a: u32, b: u32) {
    let (ra, rb) = (find(parent, a), find(parent, b));
    if ra != rb
        && let Some(slot) = parent.get_mut(ra.max(rb) as usize)
    {
        *slot = ra.min(rb);
    }
}

pub(super) fn intersect_count(a: &[u32], b: &[u32]) -> usize {
    let (mut i, mut j, mut count) = (0, 0, 0);
    while let (Some(av), Some(bv)) = (a.get(i), b.get(j)) {
        match av.cmp(bv) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                count += 1;
                i += 1;
                j += 1;
            }
        }
    }
    count
}

pub(super) fn pairs(n: u64) -> u64 {
    n * n.saturating_sub(1) / 2
}

pub(super) fn year_month(ms: i64) -> (i64, u32) {
    let z = ms.div_euclid(86_400_000) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, u32::try_from(month).unwrap_or(1))
}
