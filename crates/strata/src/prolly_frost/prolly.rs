//! Content-defined 4 KiB Prolly Merkle Search Tree snapshots with rollback and 3-way merge.

use std::collections::{BTreeMap, BTreeSet};

use super::ProllyFrostError;

const PROLLY_PAGE_DOMAIN: &[u8] = b"vestige:prolly:page:v1";
const PROLLY_ROOT_DOMAIN: &[u8] = b"vestige:prolly:root:v1";
const PROLLY_MAX_PAGE_BYTES: usize = 4096;
const PROLLY_MIN_PAGE_BYTES: usize = 256;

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
        tree.commit_snapshot();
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
            .ok() // SILENT-OK: None fails closed with SnapshotNotFound
            .and_then(|idx| self.snapshots.get(idx))
            .cloned()
            .ok_or(ProllyFrostError::SnapshotNotFound(version))?;
        let mut rebuilt = BTreeMap::new();
        for ph in &snap.page_hashes {
            let page = self
                .pages
                .get(ph)
                .ok_or(ProllyFrostError::MissingPage(*ph))?;
            for (k, v) in &page.entries {
                rebuilt.insert(k.clone(), v.clone());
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
            .ok() // SILENT-OK: None fails closed with SnapshotNotFound
            .and_then(|idx| self.snapshots.get(idx))
            .ok_or(ProllyFrostError::SnapshotNotFound(version))?;
        let mut out = BTreeMap::new();
        for ph in &snap.page_hashes {
            let page = self
                .pages
                .get(ph)
                .ok_or(ProllyFrostError::MissingPage(*ph))?;
            for (k, v) in &page.entries {
                out.insert(k.clone(), v.clone());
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
