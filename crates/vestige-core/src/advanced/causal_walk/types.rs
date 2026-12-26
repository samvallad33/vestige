use super::{
    DEFAULT_LOOKBACK_DAYS, DateTime, Deserialize, HashMap, HashSet, MAX_CAUSES, MAX_REJECTIONS,
    Serialize, Utc,
};

/// Explicit start point for a causal walk.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StartPoint {
    FailingTest {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        node_id: Option<String>,
    },
    StackFrame {
        frame: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        node_id: Option<String>,
    },
    CiRun {
        run_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        node_id: Option<String>,
    },
    LoggedWrite {
        node_id: String,
    },
    VersionRange {
        worked_in: String,
        broke_in: String,
        repo: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        node_id: Option<String>,
    },
}

impl StartPoint {
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::FailingTest { .. } => "failing_test",
            Self::StackFrame { .. } => "stack_frame",
            Self::CiRun { .. } => "ci_run",
            Self::LoggedWrite { .. } => "logged_write",
            Self::VersionRange { .. } => "version_range",
        }
    }

    pub fn record_id(&self) -> Option<&str> {
        let raw = match self {
            Self::FailingTest { node_id, .. }
            | Self::StackFrame { node_id, .. }
            | Self::CiRun { node_id, .. }
            | Self::VersionRange { node_id, .. } => node_id.as_deref(),
            Self::LoggedWrite { node_id } => Some(node_id.as_str()),
        };
        raw.map(str::trim).filter(|id| !id.is_empty())
    }

    pub fn label(&self) -> String {
        match self {
            Self::FailingTest { name, .. } => format!("failing_test {name}"),
            Self::StackFrame { frame, .. } => format!("stack_frame {frame}"),
            Self::CiRun { run_id, .. } => format!("ci_run {run_id}"),
            Self::LoggedWrite { node_id } => format!("logged_write {node_id}"),
            Self::VersionRange {
                worked_in,
                broke_in,
                repo,
                ..
            } => {
                format!("version_range {worked_in}..{broke_in} in {repo}")
            }
        }
    }
}

/// Expand every `node_id` carried by a non-`logged_write` start point into an explicit `logged_write`.
pub fn normalize_start_points(starts: &[StartPoint]) -> Vec<StartPoint> {
    let mut seen: HashSet<String> = starts
        .iter()
        .filter(|s| matches!(s, StartPoint::LoggedWrite { .. }))
        .filter_map(|s| s.record_id().map(str::to_string))
        .collect();
    let mut out = Vec::with_capacity(starts.len());
    let mut appended = Vec::new();
    for start in starts {
        let mut kept = start.clone();
        match &mut kept {
            StartPoint::FailingTest { node_id, .. }
            | StartPoint::StackFrame { node_id, .. }
            | StartPoint::CiRun { node_id, .. }
            | StartPoint::VersionRange { node_id, .. } => *node_id = None,
            StartPoint::LoggedWrite { node_id } => *node_id = node_id.trim().to_string(),
        }
        if !matches!(start, StartPoint::LoggedWrite { .. })
            && let Some(id) = start.record_id()
            && seen.insert(id.to_string())
        {
            appended.push(StartPoint::LoggedWrite {
                node_id: id.to_string(),
            });
        }
        out.push(kept);
    }
    out.extend(appended);
    out
}

/// Resolved `git rev-list worked_in..broke_in` commit set.
#[derive(Debug, Clone)]
pub struct ResolvedRange {
    pub worked_in: String,
    pub broke_in: String,
    pub shas: HashSet<String>,
}

/// Failure-channel evidence harvested from one agent-trace run.
#[derive(Debug, Clone, Default)]
pub struct RunEvidence {
    pub entities: Vec<String>,
    pub referenced_ids: Vec<String>,
    pub last_event_at: Option<i64>,
}

/// Out-of-band context supplied to the pure walk engine.
#[derive(Debug, Default)]
pub struct WalkContext {
    pub now: DateTime<Utc>,
    pub runs: HashMap<String, RunEvidence>,
    pub edges: HashMap<String, Vec<String>>,
    pub ranges: HashMap<usize, Result<ResolvedRange, String>>,
    pub multiple_repos: bool,
}

/// Tuning parameters for causal walks.
#[derive(Debug, Clone)]
pub struct CausalWalkOptions {
    pub lookback_days: i64,
    pub max_causes: usize,
    pub max_rejections: usize,
}

impl Default for CausalWalkOptions {
    fn default() -> Self {
        Self {
            lookback_days: DEFAULT_LOOKBACK_DAYS,
            max_causes: MAX_CAUSES,
            max_rejections: MAX_REJECTIONS,
        }
    }
}

/// One hop on the trail from a start point to a suspect.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PathHop {
    pub via: String,
    pub hop: String,
}

/// Ranked suspect change record.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CausalCause {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha: Option<String>,
    pub score: f64,
    pub path: Vec<PathHop>,
    pub shared_anchors: Vec<String>,
    #[serde(skip)]
    pub evidence_to: Vec<String>,
}

/// Returned when a walk refuses due to missing or unanchored start points.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NeedsReport {
    pub missing: Vec<String>,
    pub required_start_points: Vec<String>,
}

/// Excluded candidate record with its rejection rule.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WalkRejection {
    pub id: String,
    pub reason: String,
    pub shared_anchors: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CausalWalkResult {
    pub causes: Vec<CausalCause>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub needs_report: Option<NeedsReport>,
    #[serde(default)]
    pub rejected: Vec<WalkRejection>,
}

/// Storage-agnostic record projection used by the pure walk engine.
#[derive(Debug, Clone)]
pub struct WalkRecord {
    pub id: String,
    pub content: String,
    pub entities: Vec<String>,
    pub created_at: DateTime<Utc>,
    pub stability: f64,
    pub is_commit: bool,
    pub sha: Option<String>,
    pub files: Vec<String>,
    pub symbols: Vec<String>,
}
