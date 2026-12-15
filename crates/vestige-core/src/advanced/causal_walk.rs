//! Causal walk — backward graph traversal from explicit failure evidence handles to change records.

use std::collections::{BTreeSet, HashMap, HashSet};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use super::git_records;
use super::retroactive_backfill::{
    CHANGE_RECORD_BONUS, IdentifierTier, extract_entities, normalized_tier,
};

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

fn commit_sha_of(content: &str) -> Option<String> {
    let mut words = content.split_whitespace();
    if words.next() != Some("commit") {
        return None;
    }
    let sha = words.next()?;
    (sha.len() >= 7 && sha.chars().all(|c| c.is_ascii_hexdigit())).then(|| sha.to_ascii_lowercase())
}

fn parse_prefixed_line(content: &str, prefix: &str) -> Vec<String> {
    content
        .lines()
        .find_map(|l| l.strip_prefix(prefix))
        .map_or_else(Vec::new, |rest| {
            rest.split(", ")
                .map(|p| match p.find(" (+") {
                    Some(i) => p.get(..i).unwrap_or(p).to_string(),
                    None => p.to_string(),
                })
                .filter(|p| !p.is_empty() && !p.starts_with('('))
                .collect()
        })
}

fn walk_record_of(
    id: &str,
    content: &str,
    tags: &[String],
    created_at: DateTime<Utc>,
    stability: f64,
) -> WalkRecord {
    let is_commit = tags.iter().any(|t| t == git_records::COMMIT_TAG);
    WalkRecord {
        id: id.to_string(),
        content: content.to_string(),
        entities: extract_entities(content, tags),
        created_at,
        stability,
        is_commit,
        sha: is_commit.then(|| commit_sha_of(content)).flatten(),
        files: if is_commit {
            parse_prefixed_line(content, "files: ")
        } else {
            Vec::new()
        },
        symbols: if is_commit {
            parse_prefixed_line(content, "symbols: ")
        } else {
            Vec::new()
        },
    }
}

fn normalized_anchors(raw: &str) -> Vec<String> {
    extract_entities(raw, &[])
}

fn path_matches(file: &str, anchor: &str) -> bool {
    let (f, a) = (file.to_lowercase(), anchor.to_lowercase());
    f == a || f.ends_with(&format!("/{a}")) || a.ends_with(&format!("/{f}"))
}

fn age_days_before(failure_time: DateTime<Utc>, created_at: DateTime<Utc>) -> f64 {
    let secs = (failure_time - created_at)
        .num_seconds()
        .clamp(i64::from(i32::MIN), i64::from(i32::MAX));
    f64::from(i32::try_from(secs).unwrap_or(0)) / 86_400.0
}

#[derive(Debug, Default, Clone)]
struct Seed {
    anchors: BTreeSet<String>,
    hops: Vec<PathHop>,
    via_edge: bool,
}

fn add_seed<'a>(
    seeds: &mut HashMap<&'a str, Seed>,
    record: &'a WalkRecord,
    anchors_shared: Vec<String>,
    hop: PathHop,
    via_edge: bool,
) {
    let entry = seeds.entry(record.id.as_str()).or_default();
    entry.anchors.extend(anchors_shared);
    entry.hops.push(hop);
    entry.via_edge |= via_edge;
}

#[derive(Default)]
struct StartAnchors {
    entities: BTreeSet<String>,
    record_ids: BTreeSet<String>,
    time: Option<DateTime<Utc>>,
}

impl CausalWalkOptions {
    pub fn walk(
        &self,
        starts: &[StartPoint],
        records: &[WalkRecord],
        ctx: &WalkContext,
    ) -> CausalWalkResult {
        let normalized = normalize_start_points(starts);
        let starts = normalized.as_slice();
        let now = if ctx.now.timestamp() == 0 {
            Utc::now()
        } else {
            ctx.now
        };
        let mut missing: Vec<String> = Vec::new();

        if starts.is_empty() {
            return CausalWalkResult {
                causes: Vec::new(),
                needs_report: Some(NeedsReport {
                    missing: vec![
                        "no start point given; causal_walk never guesses a failure origin"
                            .to_string(),
                    ],
                    required_start_points: REQUIRED_START_POINTS
                        .iter()
                        .copied()
                        .map(str::to_string)
                        .collect(),
                }),
                rejected: Vec::new(),
            };
        }
        if ctx.multiple_repos {
            missing.push(
                "single repo per call: multiple version_range start points name different repos"
                    .to_string(),
            );
        }

        let by_id: HashMap<&str, &WalkRecord> =
            records.iter().map(|r| (r.id.as_str(), r)).collect();
        let mut anchors: Vec<Option<StartAnchors>> = Vec::with_capacity(starts.len());
        for start in starts {
            let mut a = StartAnchors::default();
            match start {
                StartPoint::FailingTest { name, .. } => {
                    let name_anchors = normalized_anchors(name);
                    if name_anchors.is_empty() {
                        missing.push(format!(
                            "failing test '{name}' is not identifier-shaped; give the test's exact name"
                        ));
                    } else {
                        a.entities.extend(name_anchors.iter().cloned());
                    }
                    for r in records {
                        let lower = r.content.to_lowercase();
                        if name_anchors.iter().any(|n| lower.contains(n)) {
                            a.entities.extend(r.entities.iter().cloned());
                            a.record_ids.insert(r.id.clone());
                            a.time = a.time.max(Some(r.created_at));
                        }
                    }
                    if a.record_ids.is_empty() && !name_anchors.is_empty() {
                        missing.push(format!(
                            "no record in scope names failing test '{name}' — ingest the failing run's note or its test-file commits"
                        ));
                    }
                }
                StartPoint::StackFrame { frame, .. } => {
                    let file = frame.split(':').next().unwrap_or(frame).trim();
                    let file_anchors = normalized_anchors(file);
                    if file_anchors.is_empty() {
                        missing.push(format!(
                            "stack frame '{frame}' names no identifier-shaped file"
                        ));
                    } else {
                        a.entities.extend(file_anchors.iter().cloned());
                    }
                    for r in records {
                        if file_anchors.iter().any(|f| r.entities.contains(f)) {
                            a.time = a.time.max(Some(r.created_at));
                        }
                    }
                }
                StartPoint::CiRun { run_id, .. } => match ctx.runs.get(run_id) {
                    None => missing.push(format!(
                        "no agent trace for run '{run_id}' — the run recorded no events"
                    )),
                    Some(ev) => {
                        a.entities.extend(ev.entities.iter().cloned());
                        for id in &ev.referenced_ids {
                            if let Some(r) = by_id.get(id.as_str()) {
                                a.entities.extend(r.entities.iter().cloned());
                                a.record_ids.insert(r.id.clone());
                                a.time = a.time.max(Some(r.created_at));
                            }
                        }
                        if let Some(t) = ev.last_event_at.and_then(DateTime::from_timestamp_millis)
                        {
                            a.time = a.time.max(Some(t));
                        }
                    }
                },
                StartPoint::LoggedWrite { node_id } => match by_id.get(node_id.as_str()) {
                    None => {
                        missing.push(format!("logged write '{node_id}' not found in this scope"));
                    }
                    Some(r) => {
                        a.entities.extend(r.entities.iter().cloned());
                        a.record_ids.insert(r.id.clone());
                        a.time = Some(r.created_at);
                    }
                },
                StartPoint::VersionRange { .. } => {}
            }
            anchors.push((!a.entities.is_empty() || !a.record_ids.is_empty()).then_some(a));
        }

        let failure_time = anchors
            .iter()
            .flatten()
            .filter_map(|a| a.time)
            .max()
            .unwrap_or(now);
        let anchor_pool: HashSet<&str> = anchors
            .iter()
            .flatten()
            .flat_map(|a| a.entities.iter().map(String::as_str))
            .collect();
        let anchor_record_ids: HashSet<&str> = anchors
            .iter()
            .flatten()
            .flat_map(|a| a.record_ids.iter().map(String::as_str))
            .collect();

        let mut seeds: HashMap<&str, Seed> = HashMap::new();
        let mut rejections: Vec<WalkRejection> = Vec::new();

        for (idx, start) in starts.iter().enumerate() {
            match start {
                StartPoint::FailingTest { name, .. } => {
                    let Some(Some(a)) = anchors.get(idx) else {
                        continue;
                    };
                    if a.record_ids.is_empty() {
                        continue;
                    }
                    let name_anchors = normalized_anchors(name);
                    let test_files: Vec<&String> = a
                        .entities
                        .iter()
                        .filter(|e| normalized_tier(e) == IdentifierTier::Path)
                        .collect();
                    if test_files.is_empty() {
                        missing.push(format!(
                            "records naming failing test '{name}' carry no file path — ingest the failing run's note or its test-file commits"
                        ));
                        continue;
                    }
                    for r in records {
                        if anchor_record_ids.contains(r.id.as_str()) {
                            continue;
                        }
                        let touched: Vec<&String> = test_files
                            .iter()
                            .filter(|f| r.files.iter().any(|rf| path_matches(rf, f)))
                            .copied()
                            .collect();
                        if r.is_commit {
                            if let Some(&first_touched) = touched.first() {
                                let others: Vec<&str> = r
                                    .files
                                    .iter()
                                    .filter(|f| !test_files.iter().any(|t| path_matches(f, t)))
                                    .map(String::as_str)
                                    .collect();
                                let others_s = if others.is_empty() {
                                    "no other file".to_string()
                                } else {
                                    others.join(", ")
                                };
                                add_seed(
                                    &mut seeds,
                                    r,
                                    touched.into_iter().cloned().collect(),
                                    PathHop {
                                        via: "failing_test/co_touch".into(),
                                        hop: format!("{first_touched} -> {others_s}"),
                                    },
                                    false,
                                );
                            }
                        } else if test_files.iter().any(|f| r.entities.contains(f))
                            || name_anchors.iter().any(|n| r.entities.contains(n))
                        {
                            let joined_files = test_files
                                .iter()
                                .map(|f| f.as_str())
                                .collect::<Vec<_>>()
                                .join(", ");
                            rejections.push(WalkRejection {
                                id: r.id.clone(),
                                reason: format!(
                                    "report about the change, not a commit co-touching the test file(s) {joined_files}"
                                ),
                                shared_anchors: r
                                    .entities
                                    .iter()
                                    .filter(|e| anchor_pool.contains(e.as_str()))
                                    .count(),
                            });
                        }
                    }
                }
                StartPoint::StackFrame { frame, .. } => {
                    let Some(Some(a)) = anchors.get(idx) else {
                        continue;
                    };
                    let file = frame.split(':').next().unwrap_or(frame).trim();
                    let file_anchor = a.entities.iter().next().cloned().unwrap_or_default();
                    let mut touchers: Vec<&WalkRecord> = records
                        .iter()
                        .filter(|r| {
                            r.is_commit
                                && (r.files.iter().any(|f| path_matches(f, file))
                                    || r.symbols.iter().any(|s| {
                                        s.rsplit_once('/')
                                            .is_some_and(|(p, _)| path_matches(p, file))
                                    }))
                        })
                        .collect();
                    touchers.sort_by_key(|r| r.created_at);
                    if touchers.is_empty() {
                        missing.push(format!(
                            "no commit record's hunk spans cover '{file}' — ingest git history (`vestige ingest-git <repo>`)"
                        ));
                        continue;
                    }
                    let Some(&prime) = touchers.iter().rev().find(|r| r.created_at <= failure_time)
                    else {
                        missing.push(format!(
                            "every commit touching '{file}' postdates the failure anchor; nothing pre-failure to blame"
                        ));
                        continue;
                    };
                    add_seed(
                        &mut seeds,
                        prime,
                        vec![file_anchor],
                        PathHop {
                            via: "stack_frame/last_toucher".into(),
                            hop: frame.clone(),
                        },
                        false,
                    );
                    for earlier in touchers
                        .into_iter()
                        .filter(|e| e.created_at < prime.created_at)
                    {
                        rejections.push(WalkRejection {
                            id: earlier.id.clone(),
                            reason: format!(
                                "earlier toucher of {file}; the last pre-failure toucher is the prime suspect (SZZ-lite)"
                            ),
                            shared_anchors: earlier
                                .entities
                                .iter()
                                .filter(|e| anchor_pool.contains(e.as_str()))
                                .count(),
                        });
                    }
                }
                StartPoint::CiRun { run_id, .. } => {
                    let Some(Some(a)) = anchors.get(idx) else {
                        continue;
                    };
                    for r in records {
                        if anchor_record_ids.contains(r.id.as_str()) {
                            continue;
                        }
                        let shared: Vec<String> = r
                            .entities
                            .iter()
                            .filter(|e| a.entities.contains(*e))
                            .cloned()
                            .collect();
                        if let Some(hop_anchor) = shared.first().cloned() {
                            add_seed(
                                &mut seeds,
                                r,
                                shared,
                                PathHop {
                                    via: "ci_run/failed_calls".into(),
                                    hop: format!("run {run_id} via {hop_anchor}"),
                                },
                                false,
                            );
                        }
                    }
                }
                StartPoint::LoggedWrite { node_id } => {
                    let Some(Some(a)) = anchors.get(idx) else {
                        continue;
                    };
                    let neighbours = ctx.edges.get(node_id);
                    for r in records {
                        if r.id == *node_id || anchor_record_ids.contains(r.id.as_str()) {
                            continue;
                        }
                        let shared: Vec<String> = r
                            .entities
                            .iter()
                            .filter(|e| a.entities.contains(*e))
                            .cloned()
                            .collect();
                        if neighbours.is_some_and(|ns| ns.iter().any(|n| n == &r.id)) {
                            add_seed(
                                &mut seeds,
                                r,
                                shared.clone(),
                                PathHop {
                                    via: "logged_write/edge".into(),
                                    hop: format!("edge {node_id} -> {}", r.id),
                                },
                                true,
                            );
                        }
                        if let Some(hop_anchor) = shared.first().cloned() {
                            add_seed(
                                &mut seeds,
                                r,
                                shared,
                                PathHop {
                                    via: "logged_write/shared_anchor".into(),
                                    hop: hop_anchor,
                                },
                                false,
                            );
                        }
                    }
                }
                StartPoint::VersionRange {
                    worked_in,
                    broke_in,
                    ..
                } => match ctx.ranges.get(&idx) {
                    Some(Err(msg)) => missing.push(msg.clone()),
                    Some(Ok(range)) => {
                        for r in records.iter().filter(|r| {
                            r.is_commit && r.sha.as_ref().is_some_and(|s| range.shas.contains(s))
                        }) {
                            let overlapping: Vec<String> = r
                                .entities
                                .iter()
                                .filter(|e| anchor_pool.contains(e.as_str()))
                                .cloned()
                                .collect();
                            if let Some(hop_anchor) = overlapping.first().cloned() {
                                add_seed(
                                    &mut seeds,
                                    r,
                                    overlapping,
                                    PathHop {
                                        via: "version_range/rev_list".into(),
                                        hop: format!(
                                            "{worked_in}..{broke_in} ({}) via {hop_anchor}",
                                            range.shas.len()
                                        ),
                                    },
                                    false,
                                );
                            }
                        }
                    }
                    None => {}
                },
            }
        }

        let active_ranges: Vec<&ResolvedRange> = ctx
            .ranges
            .values()
            .filter_map(|r| r.as_ref().ok())
            .collect();
        let lookback_days_f64 = f64::from(
            i32::try_from(self.lookback_days.clamp(0, i64::from(i32::MAX))).unwrap_or(i32::MAX),
        );

        let mut candidates: Vec<(&WalkRecord, Seed)> = Vec::new();
        for (id, s) in &seeds {
            let Some(&r) = by_id.get(id) else { continue };
            let age_days = age_days_before(failure_time, r.created_at);
            let shared_n = s.anchors.len();
            if age_days <= 0.0 {
                rejections.push(WalkRejection {
                    id: r.id.clone(),
                    reason: "record is newer than the failure anchor".into(),
                    shared_anchors: shared_n,
                });
                continue;
            }
            if age_days > lookback_days_f64 {
                rejections.push(WalkRejection {
                    id: r.id.clone(),
                    reason: format!("outside the {}d lookback window", self.lookback_days),
                    shared_anchors: shared_n,
                });
                continue;
            }
            if shared_n == 0 && !s.via_edge {
                rejections.push(WalkRejection {
                    id: r.id.clone(),
                    reason: "shares no anchor with the start points".into(),
                    shared_anchors: 0,
                });
                continue;
            }
            if !active_ranges.is_empty() && r.is_commit {
                let in_any = r
                    .sha
                    .as_ref()
                    .is_some_and(|sha| active_ranges.iter().any(|rg| rg.shas.contains(sha)));
                if !in_any {
                    if let Some(first_range) = active_ranges.first() {
                        rejections.push(WalkRejection {
                            id: r.id.clone(),
                            reason: format!(
                                "outside version range {}..{}",
                                first_range.worked_in, first_range.broke_in
                            ),
                            shared_anchors: shared_n,
                        });
                    }
                    continue;
                }
            }
            candidates.push((r, s.clone()));
        }

        let n_f = f64::from(u32::try_from(candidates.len()).unwrap_or(u32::MAX));
        let mut df: HashMap<&str, usize> = HashMap::new();
        for (_, s) in &candidates {
            for a in &s.anchors {
                *df.entry(a.as_str()).or_default() += 1;
            }
        }
        let idf = |e: &str| -> f64 {
            let d = f64::from(u32::try_from(df.get(e).copied().unwrap_or(0)).unwrap_or(u32::MAX));
            ((1.0 + n_f) / (1.0 + d)).ln().max(0.0) * normalized_tier(e).weight()
        };

        let evidence_targets: Vec<String> = anchor_record_ids
            .iter()
            .copied()
            .map(str::to_string)
            .collect();

        let mut causes: Vec<CausalCause> = candidates
            .iter()
            .map(|(r, s)| {
                let age_days = age_days_before(failure_time, r.created_at);
                let entity_term: f64 = s.anchors.iter().map(|a| idf(a)).sum();
                let recency_term = 0.3 * (1.0 / (1.0 + age_days / lookback_days_f64));
                let change_term = if r.is_commit {
                    CHANGE_RECORD_BONUS
                } else {
                    0.0
                };
                let mut anchors_sorted: Vec<String> = s.anchors.iter().cloned().collect();
                anchors_sorted.sort_by(|a, b| idf(b).total_cmp(&idf(a)));
                CausalCause {
                    id: r.id.clone(),
                    sha: r.sha.clone(),
                    score: entity_term + recency_term + change_term,
                    path: s.hops.iter().take(MAX_HOPS).cloned().collect(),
                    shared_anchors: anchors_sorted,
                    evidence_to: evidence_targets.clone(),
                }
            })
            .collect();

        causes.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then(
                    by_id
                        .get(b.id.as_str())
                        .is_some_and(|r| r.is_commit)
                        .cmp(&by_id.get(a.id.as_str()).is_some_and(|r| r.is_commit)),
                )
                .then(
                    by_id
                        .get(a.id.as_str())
                        .map_or(failure_time, |r| r.created_at)
                        .cmp(
                            &by_id
                                .get(b.id.as_str())
                                .map_or(failure_time, |r| r.created_at),
                        ),
                )
        });
        causes.truncate(self.max_causes);

        rejections.sort_by(|a, b| {
            b.shared_anchors
                .cmp(&a.shared_anchors)
                .then(a.reason.cmp(&b.reason))
        });
        rejections.truncate(self.max_rejections);

        let needs_report = if causes.is_empty() {
            let mut required: Vec<String> = if starts
                .iter()
                .all(|s| matches!(s, StartPoint::VersionRange { .. }))
            {
                REQUIRED_START_POINTS
                    .get(..4)
                    .unwrap_or(REQUIRED_START_POINTS)
                    .iter()
                    .copied()
                    .map(str::to_string)
                    .collect()
            } else {
                starts
                    .iter()
                    .map(|s| {
                        format!(
                            "an anchor for {} (a record that resolves it in this scope)",
                            s.label()
                        )
                    })
                    .collect()
            };
            required.sort();
            required.dedup();
            if missing.is_empty() {
                missing.push(
                    "the start points anchored no candidate records in the lookback window".into(),
                );
            }
            Some(NeedsReport {
                missing,
                required_start_points: required,
            })
        } else {
            None
        };

        CausalWalkResult {
            causes,
            needs_report,
            rejected: rejections,
        }
    }
}

/// Request envelope for [`walk_storage`].
#[derive(Debug, Clone)]
pub struct CausalWalkRequest {
    pub scope: String,
    pub start_points: Vec<StartPoint>,
    pub lookback_days: i64,
    pub scan_limit: i32,
}

impl Default for CausalWalkRequest {
    fn default() -> Self {
        Self {
            scope: "user".to_string(),
            start_points: Vec::new(),
            lookback_days: DEFAULT_LOOKBACK_DAYS,
            scan_limit: 500,
        }
    }
}

/// Non-empty trimmed stdout lines of `git -C <repo> <args>`, or `None` on failure.
pub fn git_lines(repo: &str, git_args: &[&str]) -> Option<Vec<String>> {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(git_args)
        .output()
        .ok()?;
    out.status.success().then(|| {
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect()
    })
}

/// Assemble the scoped record pool and out-of-band evidence from `storage`, then run the walk.
pub fn walk_storage(
    storage: &crate::storage::Storage,
    req: &CausalWalkRequest,
) -> Result<CausalWalkResult, String> {
    let scope = req.scope.trim();
    if scope.is_empty() {
        return Err("scope must not be empty".into());
    }
    let scan_limit = req.scan_limit.clamp(10, 5000);
    let lookback = req.lookback_days.clamp(1, 365);

    let nodes = storage
        .get_all_nodes_in_scope(scope, scan_limit, 0)
        .map_err(|e| e.to_string())?;
    let records: Vec<WalkRecord> = nodes
        .iter()
        .map(|n| walk_record_of(&n.id, &n.content, &n.tags, n.created_at, n.stability))
        .collect();

    let mut ctx = WalkContext {
        now: Utc::now(),
        ..WalkContext::default()
    };
    let starts = normalize_start_points(&req.start_points);

    for start in &starts {
        if let StartPoint::CiRun { run_id, .. } = start {
            let events = storage.get_trace(run_id).map_err(|e| e.to_string())?;
            let mut ev = RunEvidence::default();
            for event in &events {
                use crate::trace::MemoryTraceEvent as E;
                match event {
                    E::SanhedrinVeto {
                        claim,
                        evidence_ids,
                        ..
                    } => {
                        ev.entities.extend(extract_entities(claim, &[]));
                        ev.referenced_ids.extend(evidence_ids.iter().cloned());
                    }
                    E::MemoryRetrieve { ids, .. } => ev.referenced_ids.extend(ids.iter().cloned()),
                    E::MemoryWrite { id, .. } => ev.referenced_ids.push(id.clone()),
                    _ => {}
                }
                ev.last_event_at = Some(ev.last_event_at.unwrap_or(i64::MIN).max(event.at()));
            }
            ev.entities.sort();
            ev.entities.dedup();
            ev.referenced_ids.sort();
            ev.referenced_ids.dedup();
            ctx.runs.insert(run_id.clone(), ev);
        }
    }

    for start in &starts {
        if let StartPoint::LoggedWrite { node_id } = start {
            let conns = storage
                .get_connections_for_memory(node_id)
                .map_err(|e| e.to_string())?;
            let neighbours: Vec<String> = conns
                .iter()
                .filter(|c| c.link_type != "legacy_inferred")
                .map(|c| {
                    if c.source_id == *node_id {
                        c.target_id.clone()
                    } else {
                        c.source_id.clone()
                    }
                })
                .collect();
            ctx.edges.insert(node_id.clone(), neighbours);
        }
    }

    let repos: HashSet<&str> = starts
        .iter()
        .filter_map(|s| match s {
            StartPoint::VersionRange { repo, .. } => Some(repo.as_str()),
            _ => None,
        })
        .collect();
    ctx.multiple_repos = repos.len() > 1;

    for (idx, start) in starts.iter().enumerate() {
        if let StartPoint::VersionRange {
            worked_in,
            broke_in,
            repo,
            ..
        } = start
        {
            let resolved = match git_lines(repo, &["rev-list", &format!("{worked_in}..{broke_in}")])
            {
                None => Err(format!(
                    "could not resolve the version range {worked_in}..{broke_in} in {repo} (tag missing or not fetched?)"
                )),
                Some(lines) if lines.is_empty() => Err(format!(
                    "version range {worked_in}..{broke_in} is empty — broke_in must come after worked_in"
                )),
                Some(lines) => Ok(ResolvedRange {
                    worked_in: worked_in.clone(),
                    broke_in: broke_in.clone(),
                    shas: git_records::parse_rev_list(&lines.join("\n")),
                }),
            };
            ctx.ranges.insert(idx, resolved);
        }
    }

    Ok(CausalWalkOptions {
        lookback_days: lookback,
        ..CausalWalkOptions::default()
    }
    .walk(&starts, &records, &ctx))
}

/// Persist promoted trail causes as `evidence_of` edges (cause -> evidence records).
pub fn persist_evidence_edges(
    storage: &crate::storage::Storage,
    result: &CausalWalkResult,
) -> Result<Vec<(String, String)>, String> {
    let mut written = Vec::new();
    for cause in &result.causes {
        let existing = storage
            .get_connections_for_memory(&cause.id)
            .map_err(|e| e.to_string())?;
        for target in &cause.evidence_to {
            if target == &cause.id
                || existing.iter().any(|c| {
                    c.source_id == cause.id
                        && c.target_id == *target
                        && c.link_type == EVIDENCE_LINK_TYPE
                })
            {
                continue;
            }
            let now = Utc::now();
            storage
                .save_connection(&crate::ConnectionRecord {
                    source_id: cause.id.clone(),
                    target_id: target.clone(),
                    strength: cause.score.clamp(0.0, 1.0),
                    link_type: EVIDENCE_LINK_TYPE.to_string(),
                    created_at: now,
                    last_activated: now,
                    activation_count: 0,
                })
                .map_err(|e| e.to_string())?;
            written.push((cause.id.clone(), target.clone()));
        }
    }
    Ok(written)
}
