//! Incremental Strata-synced retrieval primitives (Phase P2 / Module 2B).
//!
//! Provides:
//! 1. `ZSet<K>`: deterministic `BTreeMap<K, i32>` multiset (zero weights pruned).
//! 2. `GroupMask`: inline 128-bit mask with unbounded `FixedBitSet` overflow (eliminates 62-group truncation).
//! 3. `sessionize_timestamps_q16`: two-tier explicit-ID + 1D Q16.16 Otsu variance sessionizer.
//! 4. Reversible SIF (`SuppressionEvent`, `RestoreEvent`, `Rac1NeighborFade`, `reversible_sif_factor_q16`).
//! 5. `BitemporalIntervalIndex`: scope-partitioned augmented interval tree ($O(\log k + m)$ overlap),
//!    separating `Supersedes` interval clamping from `Contradicts` overlap detection.
//! 6. `MaterializedRetrievalView`: monotonic Strata `lsn`-synced raw-TF `ZSet` postings with
//!    128-doc Block-Max WAND Q16.16 BM25 scoring.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use fixedbitset::FixedBitSet;
use serde::{Deserialize, Serialize};

#[path = "materialized_view/algebra.rs"]
mod algebra;
#[path = "materialized_view/interval.rs"]
mod interval;
#[path = "materialized_view/sessions.rs"]
mod sessions;
#[path = "materialized_view/view.rs"]
mod view;
pub use algebra::*;
pub use interval::*;
pub use sessions::*;

/// Q16.16 representation of `1.0`.
pub const Q16_ONE: i32 = 65_536;

/// Maximum reversible SIF attenuation (`0.80` in Q16.16 = `52_429`), so suppressed
/// nodes always retain at least `0.20` (`13_107`) floor for recovery.
pub const SIF_PENALTY_CAP_Q16: i32 = 52_429;

/// 24-hour labile window (milliseconds) for newly suppressed memories.
pub const SIF_LABILE_WINDOW_MS: i64 = 86_400_000;

/// Block size for Block-Max WAND upper-bound skipping.
pub const BMW_BLOCK_SIZE: usize = 128;

// ============================================================================
// 6. MATERIALIZED RETRIEVAL VIEW (ZSET + 128-DOC BLOCK-MAX WAND Q16.16 BM25)
// ============================================================================

/// Incremental mutation delta synchronized to Strata's monotonic `lsn`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ViewDelta {
    Upsert {
        doc_id: String,
        scope: String,
        tokens: Vec<String>,
        created_at_ms: i64,
    },
    Delete {
        doc_id: String,
    },
}

/// Deterministic Q16.16 BM25 search hit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScoredDoc {
    pub doc_id: String,
    pub score_q16: i64,
}

#[derive(Debug, Clone)]
struct DocMeta {
    doc_id: String,
    scope: String,
    doc_len: u32,
    term_counts: BTreeMap<String, i32>,
}

#[derive(Debug, Clone)]
struct BmwBlock {
    max_ord: u32,
    max_tf: u32,
    min_doc_len: u32,
    postings: Vec<(u32, u32)>,
}

#[derive(Debug, Clone, Default)]
struct ScopeBmwPartition {
    doc_count: usize,
    total_doc_len: u64,
    /// Raw-TF ZSet keyed by `(term, doc_ord)` strictly within this scope.
    postings_zset: ZSet<(String, u32)>,
    /// Per-term postings sorted by `doc_ord` into 128-doc BMW blocks strictly within this scope.
    term_blocks: BTreeMap<String, Vec<BmwBlock>>,
    dirty_terms: BTreeSet<String>,
}

/// Strata-synced incremental retrieval view with exact per-scope Q16.16 BM25 and
/// 128-document Block-Max WAND upper-bound skipping.
#[derive(Debug, Clone, Default)]
pub struct MaterializedRetrievalView {
    lsn: u64,
    next_ord: u32,
    id_to_ord: BTreeMap<String, u32>,
    docs: BTreeMap<u32, DocMeta>,
    scope_partitions: BTreeMap<String, ScopeBmwPartition>,
}

fn expand_qualified_tokens(raw_tok: &str, mut emit: impl FnMut(String)) {
    let norm = raw_tok.trim().to_ascii_lowercase();
    if norm.is_empty() {
        return;
    }
    if norm.contains("::") {
        emit(norm.clone());
        for seg in norm.split("::") {
            let clean = seg.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
            if !clean.is_empty() && clean != norm {
                emit(clean.to_string());
            }
        }
    } else {
        emit(norm);
    }
}
