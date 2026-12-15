//! Pure Fellegi-Sunter scoring, classification, and reversible merge/supersede plan models.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

/// Above this combined score -> automatic-eligible `Match`.
pub const DEFAULT_MATCH_THRESHOLD: f32 = 0.86;
/// Between thresholds -> `Possible` (surfaced for review); below -> `NonMatch`.
pub const DEFAULT_POSSIBLE_THRESHOLD: f32 = 0.72;

const W_TAGS: f32 = 0.40;
const W_TOKENS: f32 = 0.60;

/// Fellegi-Sunter three-way classification of a candidate pair/cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatchClass {
    Match,
    Possible,
    NonMatch,
}

impl MatchClass {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Match => "match",
            Self::Possible => "possible",
            Self::NonMatch => "non_match",
        }
    }
}

/// Per-merge-policy thresholds.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MergePolicy {
    pub match_threshold: f32,
    pub possible_threshold: f32,
    pub auto_apply: bool,
}

impl Default for MergePolicy {
    fn default() -> Self {
        Self {
            match_threshold: DEFAULT_MATCH_THRESHOLD,
            possible_threshold: DEFAULT_POSSIBLE_THRESHOLD,
            auto_apply: false,
        }
    }
}

impl MergePolicy {
    pub fn new(match_threshold: f32, possible_threshold: f32, auto_apply: bool) -> Self {
        let match_threshold = match_threshold.clamp(0.0, 1.0);
        let possible_threshold = possible_threshold.clamp(0.0, match_threshold);
        Self {
            match_threshold,
            possible_threshold,
            auto_apply,
        }
    }

    pub fn classify(&self, score: f32) -> MatchClass {
        if score >= self.match_threshold {
            MatchClass::Match
        } else if score >= self.possible_threshold {
            MatchClass::Possible
        } else {
            MatchClass::NonMatch
        }
    }
}

/// Signal breakdown behind a candidate's tie-breaker score.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchSignals {
    pub tag_overlap: f32,
    pub token_overlap: f32,
    pub combined_score: f32,
}

/// Compute tag and token Jaccard overlap score for an upstream-nominated pair.
pub fn score_pair(
    a_tags: &[String],
    b_tags: &[String],
    a_content: &str,
    b_content: &str,
) -> MatchSignals {
    let tag_overlap = jaccard(&tag_set(a_tags), &tag_set(b_tags));
    let token_overlap = jaccard(&token_set(a_content), &token_set(b_content));
    let combined_score = (W_TAGS * tag_overlap + W_TOKENS * token_overlap).clamp(0.0, 1.0);
    MatchSignals {
        tag_overlap,
        token_overlap,
        combined_score,
    }
}

fn tag_set(tags: &[String]) -> HashSet<String> {
    tags.iter().map(|t| t.to_lowercase()).collect()
}

fn token_set(content: &str) -> HashSet<String> {
    content
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() > 2)
        .map(str::to_lowercase)
        .collect()
}

fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f32 {
    let union_cnt = a.union(b).count();
    if union_cnt == 0 {
        return 0.0;
    }
    let inter = f32::from(u16::try_from(a.intersection(b).count()).unwrap_or(u16::MAX));
    let union = f32::from(u16::try_from(union_cnt).unwrap_or(u16::MAX));
    inter / union
}

/// A surfaced merge candidate cluster with signals and classification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MergeCandidate {
    pub member_ids: Vec<String>,
    pub previews: Vec<String>,
    pub survivor_id: String,
    pub confidence: f32,
    pub classification: MatchClass,
    pub signals: MatchSignals,
    pub has_protected_member: bool,
}

/// Kind of previewable merge/supersede/reconsolidation plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanKind {
    Merge,
    Supersede,
    Reconsolidation,
}

impl PlanKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Merge => "merge",
            Self::Supersede => "supersede",
            Self::Reconsolidation => "reconsolidation",
        }
    }
}

/// Reconsolidation-specific metadata carried by a [`PlanKind::Reconsolidation`] plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconsolidationMeta {
    pub target_memory_id: String,
    pub snapshot: super::reconsolidation::MemorySnapshot,
    pub window_expires_at: chrono::DateTime<chrono::Utc>,
    pub trigger: String,
}

/// Previewable diff plan before mutation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MergePlan {
    #[serde(default)]
    pub expected_state: BTreeMap<String, String>,
    pub id: String,
    pub kind: PlanKind,
    pub survivor_id: String,
    pub member_ids: Vec<String>,
    pub result_content: String,
    pub result_tags: Vec<String>,
    pub result_source: Option<String>,
    pub invalidated_ids: Vec<String>,
    pub confidence: f32,
    pub classification: MatchClass,
    pub signals: MatchSignals,
    pub explanation: String,
    #[serde(default)]
    pub reconsolidation: Option<ReconsolidationMeta>,
}

/// A recorded, reversible merge/supersede/undo operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MergeOperation {
    pub id: String,
    pub plan_id: Option<String>,
    pub op_type: String,
    pub status: String,
    pub created_at: String,
    pub reverted_at: Option<String>,
    pub reverts_op_id: Option<String>,
    pub survivor_id: Option<String>,
    pub affected_ids: Vec<String>,
    pub confidence: Option<f32>,
    pub signals: Option<serde_json::Value>,
    pub reason: Option<String>,
}

/// Compose merged content from ordered `(id, content)` members with provenance headers.
pub fn compose_merged_content(members: &[(String, String)]) -> String {
    let Some(((_, first_raw), rest)) = members.split_first() else {
        return String::new();
    };
    let norm = |s: &str| s.trim().to_lowercase();
    let first = first_raw.trim().to_string();
    let mut seen = HashSet::from([norm(&first)]);
    let mut out = first;
    for (id, content) in rest {
        let c = content.trim();
        if c.is_empty() || !seen.insert(norm(c)) {
            continue;
        }
        out.push_str("\n\n[merged from ");
        out.push_str(id);
        out.push_str("]\n");
        out.push_str(c);
    }
    out
}

/// Union member tag sets while preserving first-seen casing and order.
pub fn compose_merged_tags(member_tags: &[Vec<String>]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for tags in member_tags {
        for t in tags {
            if seen.insert(t.to_lowercase()) {
                out.push(t.clone());
            }
        }
    }
    out
}
