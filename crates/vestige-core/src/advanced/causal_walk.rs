//! Causal walk — backward graph traversal from explicit failure evidence handles to change records.

use std::collections::{BTreeSet, HashMap, HashSet};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use super::git_records;
use super::retroactive_backfill::{
    CHANGE_RECORD_BONUS, IdentifierTier, extract_entities, normalized_tier,
};

#[path = "causal_walk/storage.rs"]
mod storage;
#[path = "causal_walk/types.rs"]
mod types;
#[path = "causal_walk/walk.rs"]
mod walk;
pub use storage::*;
pub use types::*;

pub const EVIDENCE_LINK_TYPE: &str = "evidence_of";
pub const MAX_HOPS: usize = 2;
pub const DEFAULT_LOOKBACK_DAYS: i64 = 30;
pub const MAX_CAUSES: usize = 3;
pub const MAX_REJECTIONS: usize = 3;

pub const REQUIRED_START_POINTS: &[&str] = &[
    "failing_test {name}: a failing test whose file's co-touch commits become suspects",
    "stack_frame {frame: \"file:line\" or \"file\"}: blame the last pre-failure toucher",
    "ci_run {run_id}: the failure channel (vetoed claims / touched memories) of an agent-trace run",
    "logged_write {node_id}: a memory or tool-call record whose edges to walk",
    "version_range {worked_in, broke_in, repo}: restrict commit suspects to a tag range (pair with a failure start point)",
];

#[derive(Debug, Default, Clone)]
struct Seed {
    anchors: BTreeSet<String>,
    hops: Vec<PathHop>,
    via_edge: bool,
}

#[derive(Default)]
struct StartAnchors {
    entities: BTreeSet<String>,
    record_ids: BTreeSet<String>,
    time: Option<DateTime<Utc>>,
}
