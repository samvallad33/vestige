use super::{
    CausalWalkOptions, CausalWalkResult, DEFAULT_LOOKBACK_DAYS, DateTime, EVIDENCE_LINK_TYPE,
    HashMap, HashSet, PathHop, ResolvedRange, RunEvidence, Seed, StartPoint, Utc, WalkContext,
    WalkRecord, extract_entities, git_records, normalize_start_points,
};

pub(super) fn commit_sha_of(content: &str) -> Option<String> {
    let mut words = content.split_whitespace();
    if words.next() != Some("commit") {
        return None;
    }
    let sha = words.next()?;
    (sha.len() >= 7 && sha.chars().all(|c| c.is_ascii_hexdigit())).then(|| sha.to_ascii_lowercase())
}

pub(super) fn parse_prefixed_line(content: &str, prefix: &str) -> Vec<String> {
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

pub(super) fn walk_record_of(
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

pub(super) fn normalized_anchors(raw: &str) -> Vec<String> {
    extract_entities(raw, &[])
}

pub(super) fn path_matches(file: &str, anchor: &str) -> bool {
    let (f, a) = (file.to_lowercase(), anchor.to_lowercase());
    f == a || f.ends_with(&format!("/{a}")) || a.ends_with(&format!("/{f}"))
}

pub(super) fn age_days_before(failure_time: DateTime<Utc>, created_at: DateTime<Utc>) -> f64 {
    let secs = (failure_time - created_at)
        .num_seconds()
        .clamp(i64::from(i32::MIN), i64::from(i32::MAX));
    f64::from(i32::try_from(secs).unwrap_or(0)) / 86_400.0
}

pub(super) fn add_seed<'a>(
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
