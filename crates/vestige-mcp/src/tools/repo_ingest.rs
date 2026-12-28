//! `codebase action=ingest_repo`: local git commit history -> Strata change records,
//! self-verifying BLAKE3 code anchors, and recorded causal git edges.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::time::{Duration, Instant};

use chrono::Utc;
use serde_json::{Value, json};
use vestige_core::advanced::git_records::{self, GitCommit};
use vestige_core::codebase::{
    AnchorDraft, AnchorStatus, CodeAnchor, MAX_ANCHORED_FILE_BYTES, capture_anchor, symbol_handle,
    symbols_overlapping_lines,
};
use vestige_core::{ConnectionRecord, IngestInput, SourceEnvelope, Storage, StorageError};

#[path = "repo_ingest/claim_stats.rs"]
mod claim_stats;
#[path = "repo_ingest/commits.rs"]
mod commits;
#[path = "repo_ingest/edges.rs"]
mod edges;
#[path = "repo_ingest/git_run.rs"]
mod git_run;
#[path = "repo_ingest/history.rs"]
mod history;
pub use claim_stats::*;
use commits::{
    EdgeCtx, EdgeStats, is_exact_full_sha, is_nonzero_full_sha, note_known_commit_edge,
    read_commits, resolve_commit_sha,
};
use edges::record_git_edges;
use git_run::{
    Captured, Presence, capture_anchors, check_git_arg, check_label, check_top_of_work_tree,
    git_failure, presence_of, run_git, short, trimmed,
};
pub use history::*;

pub const DEFAULT_LIMIT: usize = 100;
pub const MAX_LIMIT: usize = 500;
pub const GIT_ROOT_PREFIX: &str = "git-root:";

const WRITE_BUDGET: Duration = Duration::from_secs(45);
const ANCHOR_BATCH: usize = 200;
const GIT_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_GIT_OUTPUT: u64 = 256 * 1024 * 1024;
const MAX_ANCHORS_PER_COMMIT: usize = 24;
const MAX_PULLED_COMMITS: usize = 64;
const SAMPLE_COMMITS: usize = 5;
const IDS_SHOWN: usize = 20;
const MAX_ARG_LEN: usize = 200;
const LOCK_FILES: [&str; 5] = [
    "Cargo.lock",
    "uv.lock",
    "poetry.lock",
    "package-lock.json",
    "go.sum",
];
const PARTIAL_CLONE_HINT: &str = "Git could not read objects this repository does not have on disk. A partial (blobless) clone keeps only some file contents locally, and this tool never fetches. Fetch the history first (for example `git -C <repo> backfill`, or `git -C <repo> fetch --refetch`), or clone without --filter, then ingest again: the commits already recorded are skipped.";

static ACTIVE_WRITES: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(Default::default);

pub struct Request {
    pub repo_path: PathBuf,
    pub codebase: Option<String>,
    pub scope: Option<String>,
    pub rev: Option<String>,
    pub since: Option<String>,
    pub until: Option<String>,
    pub limit: Option<usize>,
    pub dry_run: bool,
    pub budget: Option<Duration>,
}

pub async fn execute(storage: &Arc<Storage>, req: Request) -> Result<Value, String> {
    let storage = Arc::clone(storage);
    let background = crate::strata_memory::current_background();
    tokio::task::spawn_blocking(move || {
        crate::strata_memory::run_as_background(background, || run(&storage, &req))
    })
    .await
    .map_err(|e| format!("ingest_repo task failed: {e}"))?
}

fn strip_windows_verbatim(path: &Path) -> PathBuf {
    let text = path.to_string_lossy();
    if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    if let Some(rest) = text.strip_prefix(r"\\?\") {
        return PathBuf::from(rest);
    }
    path.to_path_buf()
}

fn git_null_config_path() -> &'static str {
    if cfg!(windows) { "NUL" } else { "/dev/null" }
}

fn run(storage: &Arc<Storage>, req: &Request) -> Result<Value, String> {
    let root = std::fs::canonicalize(&req.repo_path).map_err(|_| {
        format!(
            "repoPath '{}' is not an available directory",
            req.repo_path.display()
        )
    })?;
    if !root.is_dir() {
        return Err("repoPath must be a directory".into());
    }

    let codebase = match trimmed(req.codebase.as_deref()) {
        Some(name) => name.to_string(),
        None => root
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .filter(|name| !name.is_empty())
            .ok_or("could not derive a codebase name from repoPath; pass codebase")?,
    };
    check_label("codebase", &codebase)?;
    let scope = trimmed(req.scope.as_deref()).map_or_else(|| codebase.clone(), str::to_string);
    check_label("scope", &scope)?;
    let limit = req.limit.unwrap_or(DEFAULT_LIMIT).clamp(1, MAX_LIMIT);
    for (name, value) in [
        ("rev", &req.rev),
        ("since", &req.since),
        ("until", &req.until),
    ] {
        if let Some(value) = value {
            check_git_arg(name, value)?;
        }
    }
    check_top_of_work_tree(&root)?;
    let _claim = if req.dry_run {
        None
    } else {
        Some(claim_write(storage, &scope, &codebase)?)
    };

    let history = read_commits(&root, req, limit)?;
    let commits = history.commits;
    let stopped_early = history.stopped_early;
    let page_len = history.page_len;
    let head = run_git(&root, &["rev-parse".into(), "HEAD".into()])
        .ok()
        .filter(|run| run.failure.is_none())
        .map(|run| String::from_utf8_lossy(&run.stdout).trim().to_string())
        .filter(|sha| !sha.is_empty());

    let ingested = ingested_commits(storage, &scope, &codebase)?;
    let mut sha_to_id = ingested.clone();
    let fresh: Vec<&GitCommit> = commits
        .iter()
        .rev()
        .filter(|commit| !ingested.contains_key(&commit.sha))
        .collect();
    let already = commits.len() - fresh.len();

    let recorded: Vec<(&GitCommit, &String)> = commits
        .iter()
        .filter_map(|commit| ingested.get(&commit.sha).map(|id| (commit, id)))
        .collect();
    let anchored = if recorded.is_empty() {
        HashMap::new()
    } else {
        let ids: Vec<String> = recorded.iter().map(|(_, id)| (*id).clone()).collect();
        storage
            .code_anchors_for_nodes(&ids)
            .map_err(|e| format!("could not read the anchors already recorded: {e}"))?
    };
    let to_repair: Vec<(&GitCommit, &String)> = recorded
        .into_iter()
        .filter(|(_, id)| !anchored.contains_key(id.as_str()))
        .collect();

    let now = Utc::now();
    let started = Instant::now();
    let yielded_before = crate::strata_memory::background_yielded();
    let spent = || {
        started.elapsed().saturating_sub(
            crate::strata_memory::background_yielded().saturating_sub(yielded_before),
        )
    };
    let budget = req.budget.unwrap_or(WRITE_BUDGET);
    let mut stats = Stats::default();
    let mut node_ids: Vec<String> = Vec::new();
    let mut failures = Failures::default();
    let mut queue: Vec<CodeAnchor> = Vec::new();

    for commit in &fresh {
        if !req.dry_run && spent() >= budget {
            stats.stopped_by_budget = true;
            break;
        }
        if commit.time > now {
            stats.future_dates_clamped += 1;
        }
        let captured = capture_anchors(commit, &root, "");
        stats.note(&captured);
        if req.dry_run {
            stats.anchors.add(&captured.anchors);
            continue;
        }

        let input = change_record(commit, &codebase, &root, now);
        let node = match storage.ingest_in_scope(input, &scope) {
            Ok(node) => node,
            Err(StorageError::SecretDetected { .. }) => {
                stats.skipped_secret += 1;
                continue;
            }
            Err(e) => {
                failures.on_commit_refused(format!(
                    "stopped at commit {} ({}): {e}",
                    short(&commit.sha),
                    commit.subject
                ));
                break;
            }
        };
        stats.created += 1;
        sha_to_id.insert(commit.sha.clone(), node.id.clone());
        if node_ids.len() < IDS_SHOWN {
            node_ids.push(node.id.clone());
        }
        queue.extend(bind(captured.anchors, &node.id));
        if queue.len() >= ANCHOR_BATCH {
            flush_anchors(storage, &mut queue, &mut stats, &mut failures);
        }
    }

    for (commit, node_id) in &to_repair {
        if !req.dry_run && spent() >= budget {
            stats.stopped_by_budget = true;
            break;
        }
        let captured = capture_anchors(commit, &root, node_id);
        if captured.anchors.is_empty() {
            continue;
        }
        stats.anchors_repaired_commits += 1;
        if req.dry_run {
            stats.anchors.add(&captured.anchors);
            continue;
        }
        queue.extend(bind(captured.anchors, node_id));
        if queue.len() >= ANCHOR_BATCH {
            flush_anchors(storage, &mut queue, &mut stats, &mut failures);
        }
    }
    flush_anchors(storage, &mut queue, &mut stats, &mut failures);
    let edges = record_git_edges(
        &EdgeCtx {
            storage,
            root: &root,
            sha_to_id: &sha_to_id,
            dry_run: req.dry_run,
        },
        &commits,
        started,
        budget,
        &mut stats,
    );
    let remaining = if req.dry_run {
        0
    } else {
        fresh.len() - stats.created - stats.skipped_secret
    };

    let oldest = page_len
        .checked_sub(1)
        .and_then(|idx| commits.get(idx))
        .map(|c| c.sha.clone());
    let more = page_len >= limit && stopped_early.is_none();
    let sample: Vec<Value> = fresh
        .iter()
        .rev()
        .take(SAMPLE_COMMITS)
        .map(|c| {
            json!({
                "sha": short(&c.sha),
                "date": c.time.to_rfc3339(),
                "subject": c.subject,
                "files": c.files.len(),
                "symbols": c.symbols.len(),
            })
        })
        .collect();

    let count_key = if req.dry_run {
        "wouldRecord"
    } else {
        "recorded"
    };
    let anchors = json!({
        count_key: stats.anchors.total,
        "verifiable": stats.anchors.verifiable,
        "unverifiableKept": stats.anchors.total - stats.anchors.verifiable,
        "droppedUnverifiable": stats.dropped_unverifiable,
        "pathsNotInCheckout": stats.paths_not_in_checkout,
        "pathsOutsideCheckout": stats.paths_outside_checkout,
        "commitsWithTruncatedAnchors": stats.commits_with_truncated_anchors,
        "commitsGivenMissingAnchors": stats.anchors_repaired_commits,
        "anchorWriteErrors": stats.anchor_errors,
    });

    let next_step = suggest_next_step(&Outcome {
        ending: Ending::of(req.dry_run, stats.stopped_by_budget, &failures),
        to_write: fresh.len(),
        remaining,
        skipped_secret: stats.skipped_secret,
        budget,
        codebase: &codebase,
        scope: &scope,
        root: &root,
    });

    Ok(json!({
        "action": "ingest_repo",
        "dryRun": req.dry_run,
        "codebase": codebase,
        "scope": scope,
        "limit": limit,
        "repo": {
            "path": root.display().to_string(),
            "head": head,
            "rev": req.rev.as_deref().unwrap_or("HEAD"),
            "since": req.since,
            "until": req.until,
            "mergeCommits": if history.revert_merges == 0 { "skipped" } else { "revertTrailersKept" },
            "revertMerges": history.revert_merges,
        },
        "commits": {
            "seen": commits.len(),
            "alreadyIngested": already,
            "new": fresh.len(),
            "created": stats.created,
            "remaining": remaining,
            "stoppedByBudget": stats.stopped_by_budget,
            "skippedSecret": stats.skipped_secret,
            "futureDatesClamped": stats.future_dates_clamped,
            "pulledReverts": history.pulled_reverts,
            "pulledNamed": history.pulled_named,
        },
        "edges": {
            count_key: edges.total(),
            "touched": edges.touched,
            "symbols": edges.symbols,
            "parents": edges.parents,
            "reverts": edges.reverts,
            "packages": edges.packages,
            "upstream": edges.upstream,
            "cherryPicks": edges.cherry_picks,
            "fixes": edges.fixes,
            "patchIds": edges.patch_ids,
        },
        "anchors": anchors,
        "sample": sample,
        "nodeIds": node_ids,
        "nodeIdsTruncated": stats.created > IDS_SHOWN,
        "gitStoppedEarly": stopped_early.as_ref().map(|reason| json!({
            "commitsKept": commits.len(),
            "reason": reason,
            "hint": PARTIAL_CLONE_HINT,
        })),
        "more": more,
        "pageBackWith": if more { oldest.map(|sha| json!({"rev": format!("{sha}~1")})) } else { None },
        "partial": failures.first.is_some(),
        "error": failures.first,
        "nextStep": next_step,
    }))
}
