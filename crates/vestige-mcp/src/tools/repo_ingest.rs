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

struct WriteClaim {
    key: String,
}

impl Drop for WriteClaim {
    fn drop(&mut self) {
        ACTIVE_WRITES
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&self.key);
    }
}

fn claim_write(storage: &Arc<Storage>, scope: &str, codebase: &str) -> Result<WriteClaim, String> {
    let key = format!(
        "{}\u{0}{scope}\u{0}{codebase}",
        storage.data_dir().display()
    );
    let mut active = ACTIVE_WRITES.lock().unwrap_or_else(PoisonError::into_inner);
    if !active.insert(key.clone()) {
        return Err(format!(
            "an ingest of codebase '{codebase}' into scope '{scope}' is already running; run again when it finishes (recorded commits are skipped)"
        ));
    }
    Ok(WriteClaim { key })
}

#[derive(Default)]
struct Failures {
    first: Option<String>,
    commit_refused: bool,
    anchors_failed: bool,
}

impl Failures {
    fn on_commit_refused(&mut self, message: String) {
        self.commit_refused = true;
        self.first.get_or_insert(message);
    }

    fn on_anchors_failed(&mut self, message: String) {
        self.anchors_failed = true;
        self.first.get_or_insert(message);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ending {
    Preview,
    Budget,
    RefusedCommit,
    AnchorsMissing,
    Complete,
}

impl Ending {
    fn of(dry_run: bool, stopped_by_budget: bool, failures: &Failures) -> Self {
        if dry_run {
            Self::Preview
        } else if stopped_by_budget {
            Self::Budget
        } else if failures.commit_refused {
            Self::RefusedCommit
        } else if failures.anchors_failed {
            Self::AnchorsMissing
        } else {
            Self::Complete
        }
    }
}

struct Outcome<'a> {
    ending: Ending,
    to_write: usize,
    remaining: usize,
    skipped_secret: usize,
    budget: Duration,
    codebase: &'a str,
    scope: &'a str,
    root: &'a Path,
}

fn suggest_next_step(outcome: &Outcome<'_>) -> String {
    let Outcome {
        codebase, scope, ..
    } = outcome;
    match outcome.ending {
        Ending::Preview => format!(
            "Preview only: nothing was written. Call again with dryRun=false to record {} change records in scope '{scope}'. The log is append-only, so a bulk write cannot be undone.",
            outcome.to_write
        ),
        Ending::Budget => format!(
            "Stopped at the {}s write budget with {} commits left to write. Run the same call again to continue: the commits already recorded are skipped.",
            outcome.budget.as_secs(),
            outcome.remaining
        ),
        Ending::RefusedCommit => "The ingest stopped early. Nothing is lost: re-run with the same arguments and the commits already recorded are skipped.".to_string(),
        Ending::AnchorsMissing => {
            let recorded = match outcome.skipped_secret {
                0 => "Every commit was recorded".to_string(),
                refused => {
                    format!("Every commit except the {refused} the secret gate refused was recorded")
                }
            };
            format!(
                "{recorded}, but some of their anchors were not (see error). Run the same call again to add them: recorded commits are skipped and get their missing anchors."
            )
        }
        Ending::Complete => format!(
            "Check them against the checkout with codebase action='verify' codebase='{codebase}' scope='{scope}' repoPath='{}'. Find one commit with recall handle='commit:<sha>'.",
            outcome.root.display()
        ),
    }
}

#[derive(Default)]
struct Stats {
    created: usize,
    skipped_secret: usize,
    future_dates_clamped: usize,
    paths_not_in_checkout: usize,
    paths_outside_checkout: usize,
    commits_with_truncated_anchors: usize,
    dropped_unverifiable: usize,
    anchor_errors: usize,
    anchors_repaired_commits: usize,
    stopped_by_budget: bool,
    anchors: AnchorCounts,
}

impl Stats {
    fn note(&mut self, captured: &Captured) {
        self.paths_not_in_checkout += captured.not_in_checkout;
        self.paths_outside_checkout += captured.outside_checkout;
        self.dropped_unverifiable += captured.dropped_unverifiable;
        if captured.truncated {
            self.commits_with_truncated_anchors += 1;
        }
    }
}

#[derive(Default)]
struct AnchorCounts {
    total: usize,
    verifiable: usize,
}

impl AnchorCounts {
    fn add(&mut self, anchors: &[CodeAnchor]) {
        self.total += anchors.len();
        self.verifiable += anchors.iter().filter(|a| a.is_verifiable()).count();
    }
}

fn push_unique_handle(handles: &mut Vec<String>, h: String) {
    if !handles.contains(&h) && handles.len() < MAX_ANCHORS_PER_COMMIT {
        handles.push(h);
    }
}

fn commit_symbol_handles(commit: &GitCommit, root: &Path) -> Vec<String> {
    let mut handles: Vec<String> = Vec::new();
    for qualified in &commit.symbols {
        if let Some((file, sym)) = qualified.rsplit_once('/')
            && !file.is_empty()
            && !sym.is_empty()
        {
            push_unique_handle(&mut handles, symbol_handle(file, sym));
        }
    }
    let mut source_cache: HashMap<&str, Option<String>> = HashMap::new();
    for hunk in &commit.hunks {
        if handles.len() >= MAX_ANCHORS_PER_COMMIT || hunk.len == 0 {
            continue;
        }
        if let Some(ref sym) = hunk.symbol
            && !sym.is_empty()
        {
            push_unique_handle(&mut handles, symbol_handle(&hunk.file, sym));
        }
        let cached = source_cache.entry(hunk.file.as_str()).or_insert_with(|| {
            if presence_of(root, &hunk.file) != Presence::Present {
                return None;
            }
            let full = root.join(&hunk.file);
            let meta = std::fs::metadata(&full).ok()?;
            if !meta.is_file() || meta.len() > MAX_ANCHORED_FILE_BYTES {
                return None;
            }
            std::fs::read_to_string(full).ok()
        });
        if let Some(source) = cached.as_deref() {
            let end_line = hunk
                .start
                .saturating_add(hunk.len.saturating_sub(1))
                .max(hunk.start);
            for sym in symbols_overlapping_lines(&hunk.file, source, hunk.start, end_line) {
                push_unique_handle(&mut handles, sym.handle);
            }
        }
    }
    handles
}

fn change_record(
    commit: &GitCommit,
    codebase: &str,
    root: &Path,
    now: chrono::DateTime<Utc>,
) -> IngestInput {
    let content = git_records::record_content(commit);
    let mut envelope = SourceEnvelope::default();
    envelope.source_system = Some(git_records::SOURCE_SYSTEM.to_string());
    envelope.source_id = Some(commit.sha.clone());
    envelope.source_project = Some(codebase.to_string());
    envelope.source_type = Some("commit".to_string());
    envelope.content_hash = Some(strata::store::canonical::canonical_hash_hex(&content));
    envelope.source_updated_at = Some(commit.time);
    envelope.synced_at = Some(now);
    let mut tags = vec![
        git_records::COMMIT_TAG.to_string(),
        format!("codebase:{codebase}"),
        commit_tag(&commit.sha),
        format!(
            "{GIT_ROOT_PREFIX}{}",
            strip_windows_verbatim(root).display()
        ),
    ];
    for sym_tag in commit_symbol_handles(commit, root) {
        if !tags.contains(&sym_tag) {
            tags.push(sym_tag);
        }
    }
    IngestInput {
        content,
        node_type: "event".to_string(),
        source: Some(git_records::SOURCE_SYSTEM.to_string()),
        sentiment_score: 0.0,
        sentiment_magnitude: 0.0,
        tags,
        valid_from: Some(commit.time.min(now)),
        valid_until: None,
        validity_inferred: false,
        source_envelope: Some(envelope),
    }
}

pub fn commit_tag(sha: &str) -> String {
    format!("commit:{sha}")
}

pub fn file_anchor_id(path: &str) -> String {
    format!("file:{path}")
}

pub fn hunk_anchor_id(file: &str, start: u32, len: u32) -> String {
    format!("hunk:{file}:{start}+{len}")
}

fn ingested_commits(
    storage: &Arc<Storage>,
    scope: &str,
    codebase: &str,
) -> Result<HashMap<String, String>, String> {
    let tag = format!("codebase:{codebase}");
    let nodes = storage
        .current_code_context_nodes("event", Some(&tag), scope, i32::MAX)
        .map_err(|e| format!("could not list the commits already recorded: {e}"))?;
    let mut recorded = HashMap::new();
    for node in &nodes {
        for sha in node.tags.iter().filter_map(|t| t.strip_prefix("commit:")) {
            recorded.insert(sha.to_string(), node.id.clone());
        }
    }
    Ok(recorded)
}

fn bind(anchors: Vec<CodeAnchor>, node_id: &str) -> impl Iterator<Item = CodeAnchor> {
    let node_id = node_id.to_string();
    anchors.into_iter().map(move |mut anchor| {
        anchor.node_id.clone_from(&node_id);
        anchor
    })
}

fn flush_anchors(
    storage: &Arc<Storage>,
    queue: &mut Vec<CodeAnchor>,
    stats: &mut Stats,
    failures: &mut Failures,
) {
    if queue.is_empty() {
        return;
    }
    match storage.record_code_anchors(queue) {
        Ok(_) => stats.anchors.add(queue),
        Err(e) => {
            stats.anchor_errors += 1;
            failures.on_anchors_failed(format!(
                "{} anchors were not recorded ({e}); run again and they are added",
                queue.len()
            ));
        }
    }
    queue.clear();
}

struct History {
    commits: Vec<GitCommit>,
    page_len: usize,
    stopped_early: Option<String>,
    pulled_reverts: usize,
    pulled_named: usize,
    revert_merges: usize,
}

fn read_commits(root: &Path, req: &Request, limit: usize) -> Result<History, String> {
    let run = run_git(root, &log_args(req, limit, "--no-merges", false))?;
    let mut commits = git_records::parse_git_log(&String::from_utf8_lossy(&run.stdout));
    let stopped_early = if let Some(failure) = run.failure {
        commits.pop();
        if commits.is_empty() {
            return Err(git_failure(&failure));
        }
        Some(git_failure(&failure))
    } else {
        None
    };
    let page_len = commits.len();

    let mut revert_merges = 0usize;
    if let Ok(run) = run_git(root, &log_args(req, limit, "--merges", true))
        && run.failure.is_none()
    {
        for commit in git_records::parse_git_log(&String::from_utf8_lossy(&run.stdout)) {
            if commit.reverts.is_some() && !commits.iter().any(|seen| seen.sha == commit.sha) {
                revert_merges += 1;
                commits.push(commit);
            }
        }
    }

    let mut verified: HashSet<String> = HashSet::new();
    resolve_fix_shas(root, &mut commits, &mut verified);
    let mut pulled_reverts = 0usize;
    let mut pulled_named = 0usize;
    let mut revert_targets = HashSet::new();
    let mut named_targets = HashSet::new();
    for commit in &commits {
        if let Some(sha) = &commit.reverts {
            revert_targets.insert(sha.clone());
        }
        if let Some(sha) = &commit.cherry_picked_from {
            named_targets.insert(sha.clone());
        }
        named_targets.extend(commit.fixes.iter().cloned());
    }
    let mut pending: Vec<String> = revert_targets
        .iter()
        .chain(named_targets.iter())
        .filter(|sha| commits.iter().all(|seen| seen.sha != (*sha).as_str()))
        .cloned()
        .collect();
    pending.sort();
    pending.dedup();
    for sha in pending.into_iter().take(MAX_PULLED_COMMITS) {
        if !commit_object_exists(root, &sha) {
            continue;
        }
        let Some(commit) = read_one_commit(root, &sha) else {
            continue;
        };
        if commits.iter().any(|seen| seen.sha == commit.sha) {
            continue;
        }
        if revert_targets.contains(&sha) {
            pulled_reverts += 1;
        } else {
            pulled_named += 1;
        }
        commits.push(commit);
    }
    resolve_fix_shas(root, &mut commits, &mut verified);

    if let Some(rev) = req.rev.as_deref()
        && let Some(sha) = resolve_commit_sha(root, rev)
        && commits.iter().all(|seen| seen.sha != sha)
        && let Some(commit) = read_one_commit(root, &sha)
    {
        commits.push(commit);
    }

    Ok(History {
        commits,
        page_len,
        stopped_early,
        pulled_reverts,
        pulled_named,
        revert_merges,
    })
}

fn resolve_fix_shas(root: &Path, commits: &mut [GitCommit], verified: &mut HashSet<String>) {
    for commit in commits {
        let mut full = Vec::new();
        for token in commit.fixes.drain(..) {
            if !is_exact_full_sha(&token) {
                continue;
            }
            if !verified.contains(&token) {
                match resolve_commit_sha(root, &token) {
                    Some(sha) if sha == token => {
                        verified.insert(sha);
                    }
                    _ => continue,
                }
            }
            if token != commit.sha && !full.contains(&token) {
                full.push(token);
            }
        }
        commit.fixes = full;
    }
}

fn is_exact_full_sha(sha: &str) -> bool {
    sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_nonzero_full_sha(sha: &str) -> bool {
    is_exact_full_sha(sha) && sha.bytes().any(|b| b != b'0')
}

fn base_git_log_args(first_parent: bool) -> Vec<String> {
    let mut args = vec![
        "log".to_string(),
        "-p".into(),
        "--unified=0".into(),
        "--no-color".into(),
        "--no-ext-diff".into(),
        "--no-textconv".into(),
        "--no-show-signature".into(),
    ];
    if first_parent {
        args.push("-m".into());
        args.push("--first-parent".into());
    }
    args
}

fn log_args(req: &Request, limit: usize, merges: &str, first_parent: bool) -> Vec<String> {
    let mut args = base_git_log_args(first_parent);
    args.push(merges.to_string());
    args.push(format!("--pretty=format:{}", git_records::GIT_LOG_PRETTY));
    args.push("-n".into());
    args.push(limit.to_string());
    if let Some(since) = &req.since {
        args.push(format!("--since={since}"));
    }
    if let Some(until) = &req.until {
        args.push(format!("--until={until}"));
    }
    if let Some(rev) = &req.rev {
        args.push(rev.clone());
    }
    args
}

fn read_one_commit(root: &Path, sha: &str) -> Option<GitCommit> {
    let mut args = base_git_log_args(true);
    args.push("-1".into());
    args.push(format!("--pretty=format:{}", git_records::GIT_LOG_PRETTY));
    args.push(sha.to_string());
    let run = run_git(root, &args).ok()?;
    if run.failure.is_some() {
        return None;
    }
    git_records::parse_git_log(&String::from_utf8_lossy(&run.stdout))
        .into_iter()
        .next()
}

fn resolve_commit_sha(root: &Path, rev: &str) -> Option<String> {
    let run = run_git(
        root,
        &[
            "rev-parse".into(),
            "--verify".into(),
            format!("{rev}^{{commit}}"),
        ],
    )
    .ok()?;
    if run.failure.is_some() {
        return None;
    }
    let sha = String::from_utf8_lossy(&run.stdout)
        .trim()
        .to_ascii_lowercase();
    is_exact_full_sha(&sha).then_some(sha)
}

fn commit_object_exists(root: &Path, sha: &str) -> bool {
    run_git(
        root,
        &["cat-file".into(), "-e".into(), format!("{sha}^{{commit}}")],
    )
    .is_ok_and(|run| run.failure.is_none())
}

#[derive(Default)]
struct EdgeStats {
    touched: usize,
    symbols: usize,
    parents: usize,
    reverts: usize,
    packages: usize,
    upstream: usize,
    cherry_picks: usize,
    fixes: usize,
    patch_ids: usize,
}

impl EdgeStats {
    fn total(&self) -> usize {
        self.touched
            + self.symbols
            + self.parents
            + self.reverts
            + self.packages
            + self.upstream
            + self.cherry_picks
            + self.fixes
            + self.patch_ids
    }
}

struct EdgeCtx<'a> {
    storage: &'a Arc<Storage>,
    root: &'a Path,
    sha_to_id: &'a HashMap<String, String>,
    dry_run: bool,
}

fn note_known_commit_edge(
    ctx: &EdgeCtx<'_>,
    known: &HashSet<&str>,
    source: Option<&String>,
    target_sha: &str,
    kind: &str,
    count: &mut usize,
) {
    if !known.contains(target_sha) {
        return;
    }
    let target = ctx.sha_to_id.get(target_sha);
    if target.is_some() || ctx.dry_run {
        note_edge(
            ctx.storage,
            source,
            target.map_or(target_sha, String::as_str),
            kind,
            ctx.dry_run,
            count,
        );
    }
}

fn record_git_edges(
    ctx: &EdgeCtx<'_>,
    commits: &[GitCommit],
    started: Instant,
    budget: Duration,
    stats: &mut Stats,
) -> EdgeStats {
    let mut out = EdgeStats::default();
    let known: HashSet<&str> = commits
        .iter()
        .map(|commit| commit.sha.as_str())
        .chain(ctx.sha_to_id.keys().map(String::as_str))
        .collect();
    for commit in commits {
        if !ctx.dry_run && started.elapsed() >= budget {
            stats.stopped_by_budget = true;
            break;
        }
        let source = ctx.sha_to_id.get(&commit.sha);
        if source.is_none() && !ctx.dry_run {
            continue;
        }
        for file in &commit.files {
            note_edge(
                ctx.storage,
                source,
                &file_anchor_id(file),
                "touched",
                ctx.dry_run,
                &mut out.touched,
            );
        }
        for hunk in &commit.hunks {
            note_edge(
                ctx.storage,
                source,
                &hunk_anchor_id(&hunk.file, hunk.start, hunk.len),
                "touched",
                ctx.dry_run,
                &mut out.touched,
            );
        }
        for sym_handle in commit_symbol_handles(commit, ctx.root) {
            note_edge(
                ctx.storage,
                source,
                &sym_handle,
                "touched",
                ctx.dry_run,
                &mut out.symbols,
            );
        }
        for parent in &commit.parents {
            note_known_commit_edge(
                ctx,
                &known,
                source,
                parent,
                "derived_from",
                &mut out.parents,
            );
        }
        if let Some(reverted) = &commit.reverts {
            note_known_commit_edge(ctx, &known, source, reverted, "corrects", &mut out.reverts);
        }
        if let Some(original) = &commit.cherry_picked_from {
            note_known_commit_edge(
                ctx,
                &known,
                source,
                original,
                "derived_from",
                &mut out.cherry_picks,
            );
        }
        for fixed in &commit.fixes {
            note_known_commit_edge(ctx, &known, source, fixed, "corrects", &mut out.fixes);
        }
        for bump in &lock_bumps_with_context(ctx.root, commit) {
            if !ctx.dry_run && started.elapsed() >= budget {
                stats.stopped_by_budget = true;
                break;
            }
            let new_id =
                git_records::package_anchor_id(&bump.ecosystem, &bump.package, &bump.new_version);
            let old_id =
                git_records::package_anchor_id(&bump.ecosystem, &bump.package, &bump.old_version);
            note_edge(
                ctx.storage,
                source,
                &new_id,
                "touched",
                ctx.dry_run,
                &mut out.packages,
            );
            note_edge(
                ctx.storage,
                source,
                &old_id,
                "supersedes",
                ctx.dry_run,
                &mut out.packages,
            );
            if let Some(range) = upstream_range(ctx.root, commit, bump) {
                note_edge(
                    ctx.storage,
                    source,
                    &range,
                    "anchored_to",
                    ctx.dry_run,
                    &mut out.upstream,
                );
            }
        }
    }
    record_patch_identities(ctx, commits, &known, started, budget, stats, &mut out);
    out
}

struct PatchFacts {
    index: usize,
    forward: String,
    reverse: String,
}

fn record_patch_identities(
    ctx: &EdgeCtx<'_>,
    commits: &[GitCommit],
    known: &HashSet<&str>,
    started: Instant,
    budget: Duration,
    stats: &mut Stats,
    out: &mut EdgeStats,
) {
    let mut facts: Vec<PatchFacts> = Vec::new();
    for (index, commit) in commits.iter().enumerate() {
        if !ctx.dry_run && started.elapsed() >= budget {
            stats.stopped_by_budget = true;
            break;
        }
        if commit.parents.len() != 1 || commit.files.is_empty() {
            continue;
        }
        let Some(parent) = commit.parents.first() else {
            continue;
        };
        let (Some(forward), Some(reverse)) = (
            commit_patch_id(ctx.root, parent, &commit.sha),
            commit_patch_id(ctx.root, &commit.sha, parent),
        ) else {
            continue;
        };
        facts.push(PatchFacts {
            index,
            forward,
            reverse,
        });
    }
    for fact in &facts {
        let Some(commit) = commits.get(fact.index) else {
            continue;
        };
        if commit.reverts.is_some() {
            continue;
        }
        let source = ctx.sha_to_id.get(&commit.sha);
        if source.is_none() && !ctx.dry_run {
            continue;
        }
        for other in &facts {
            if other.index != fact.index
                && other.forward == fact.reverse
                && commit_is_newer(commits, fact.index, other.index)
                && let Some(older) = commits.get(other.index)
            {
                note_known_commit_edge(
                    ctx,
                    known,
                    source,
                    &older.sha,
                    "corrects",
                    &mut out.patch_ids,
                );
            }
        }
    }
    let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
    for fact in &facts {
        groups
            .entry(fact.forward.clone())
            .or_default()
            .push(fact.index);
    }
    for group in groups.values() {
        if group.len() < 2 {
            continue;
        }
        let Some(oldest) = group.iter().copied().min_by(|&left, &right| {
            if commit_is_newer(commits, left, right) {
                std::cmp::Ordering::Greater
            } else if commit_is_newer(commits, right, left) {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        }) else {
            continue;
        };
        let Some(older) = commits.get(oldest) else {
            continue;
        };
        for &index in group {
            if index != oldest
                && commit_is_newer(commits, index, oldest)
                && let Some(commit) = commits.get(index)
            {
                let source = ctx.sha_to_id.get(&commit.sha);
                if source.is_some() || ctx.dry_run {
                    note_known_commit_edge(
                        ctx,
                        known,
                        source,
                        &older.sha,
                        "derived_from",
                        &mut out.patch_ids,
                    );
                }
            }
        }
    }
}

fn commit_is_newer(commits: &[GitCommit], newer: usize, older: usize) -> bool {
    let (Some(left), Some(right)) = (commits.get(newer), commits.get(older)) else {
        return false;
    };
    if left.time == right.time {
        newer < older
    } else {
        left.time > right.time
    }
}

fn commit_patch_id(root: &Path, from: &str, to: &str) -> Option<String> {
    check_git_arg("from", from).ok()?;
    check_git_arg("to", to).ok()?;
    let run = run_git(
        root,
        &[
            "diff".into(),
            "--no-ext-diff".into(),
            "--no-textconv".into(),
            "--no-color".into(),
            from.into(),
            to.into(),
        ],
    )
    .ok()?;
    if run.failure.is_some() || !diff_has_change(&run.stdout) {
        return None;
    }
    patch_id_of(&run.stdout)
}

fn diff_has_change(diff: &[u8]) -> bool {
    String::from_utf8_lossy(diff).lines().any(|line| {
        (line.starts_with('+') || line.starts_with('-'))
            && !line.starts_with("+++")
            && !line.starts_with("---")
    })
}

fn patch_id_of(diff: &[u8]) -> Option<String> {
    let mut child = Command::new("git")
        .args([
            "--no-pager",
            "-c",
            "core.fsmonitor=false",
            "-c",
            "log.showSignature=false",
            "patch-id",
            "--stable",
        ])
        .env("GIT_CONFIG_GLOBAL", git_null_config_path())
        .env("GIT_CONFIG_SYSTEM", git_null_config_path())
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_NO_LAZY_FETCH", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    {
        let mut stdin = child.stdin.take()?;
        if std::io::Write::write_all(&mut stdin, diff).is_err() {
            drop(stdin);
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
    }
    let output = child.wait_with_output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let id = text.split_whitespace().next()?.to_ascii_lowercase();
    is_nonzero_full_sha(&id).then_some(id)
}

pub fn git_is_ancestor(root: &Path, ancestor: &str, descendant: &str) -> Result<bool, String> {
    check_git_arg("ancestor", ancestor)?;
    check_git_arg("descendant", descendant)?;
    if !root.is_dir() {
        return Err(format!(
            "git repo {} is not an available directory",
            root.display()
        ));
    }
    let run = run_git(
        root,
        &[
            "merge-base".into(),
            "--is-ancestor".into(),
            ancestor.into(),
            descendant.into(),
        ],
    )?;
    match run.failure {
        None => Ok(true),
        Some(err) if err.trim().is_empty() => Ok(false),
        Some(err) => Err(err),
    }
}

fn lock_bumps_with_context(root: &Path, commit: &GitCommit) -> Vec<git_records::LockBump> {
    if commit.extra_files == 0 && !commit.files.iter().any(|path| is_lock_path(path)) {
        return commit.lock_bumps.clone();
    }
    let Some(diff) = lockfile_diff(root, commit) else {
        return commit.lock_bumps.clone();
    };
    let parsed = git_records::lock_bumps_from_diff(&diff);
    if parsed.is_empty() {
        commit.lock_bumps.clone()
    } else {
        parsed
    }
}

fn is_lock_path(path: &str) -> bool {
    path.rsplit(['/', '\\'])
        .next()
        .is_some_and(|name| LOCK_FILES.contains(&name))
}

fn lockfile_diff(root: &Path, commit: &GitCommit) -> Option<String> {
    let mut args = vec![
        "diff".to_string(),
        "--unified=8".into(),
        "--no-ext-diff".into(),
        "--no-textconv".into(),
        "--no-color".into(),
    ];
    check_git_arg("rev", &commit.sha).ok()?;
    if let Some(parent) = commit.parents.first() {
        check_git_arg("parent", parent).ok()?;
        args.push(parent.clone());
    } else {
        args.push(format!("{}^", commit.sha));
    }
    args.push(commit.sha.clone());
    args.push("--".into());
    args.extend(LOCK_FILES.into_iter().map(str::to_string));
    let run = run_git(root, &args).ok()?;
    run.failure
        .is_none()
        .then(|| String::from_utf8_lossy(&run.stdout).into_owned())
}

fn upstream_range(root: &Path, commit: &GitCommit, bump: &git_records::LockBump) -> Option<String> {
    let parent = commit.parents.first()?;
    let new_sha = published_sha(root, &commit.sha, bump, &bump.new_version)?;
    let old_sha = published_sha(root, parent, bump, &bump.old_version)?;
    (new_sha != old_sha).then(|| format!("upstream:{old_sha}..{new_sha}"))
}

fn published_sha(
    root: &Path,
    rev: &str,
    bump: &git_records::LockBump,
    version: &str,
) -> Option<String> {
    let (path, key) = match bump.ecosystem.as_str() {
        "cargo" => (
            format!("vendor/{}-{version}/.cargo_vcs_info.json", bump.package),
            "sha1",
        ),
        "npm" => (
            format!("node_modules/{}/package.json", bump.package),
            "gitHead",
        ),
        _ => return None,
    };
    if path.starts_with('-') || path.contains('\0') {
        return None;
    }
    let text = git_show_path(root, rev, &path)?;
    let value: Value = serde_json::from_str(&text).ok()?;
    let sha = value.get(key)?.as_str()?.to_ascii_lowercase();
    is_exact_full_sha(&sha).then_some(sha)
}

fn git_show_path(root: &Path, rev: &str, path: &str) -> Option<String> {
    check_git_arg("rev", rev).ok()?;
    let run = run_git(root, &["show".into(), format!("{rev}:{path}")]).ok()?;
    run.failure
        .is_none()
        .then(|| String::from_utf8_lossy(&run.stdout).into_owned())
}

fn note_edge(
    storage: &Arc<Storage>,
    source: Option<&String>,
    target: &str,
    kind: &str,
    dry_run: bool,
    count: &mut usize,
) {
    let Some(source) = source else {
        *count += 1;
        return;
    };
    let already = storage
        .get_connections_for_memory(source)
        .is_ok_and(|edges| {
            edges
                .iter()
                .any(|e| e.source_id == *source && e.target_id == target && e.link_type == kind)
        });
    if already {
        return;
    }
    if dry_run {
        *count += 1;
        return;
    }
    let now = Utc::now();
    if storage
        .save_connection(&ConnectionRecord {
            source_id: source.clone(),
            target_id: target.to_string(),
            strength: 1.0,
            link_type: kind.to_string(),
            created_at: now,
            last_activated: now,
            activation_count: 0,
        })
        .is_ok()
    {
        *count += 1;
    }
}

pub struct FirstParentRange {
    pub good: String,
    pub bad: String,
    pub shas: HashSet<String>,
}

pub fn first_parent_rev_list(
    root: &Path,
    good: &str,
    bad: &str,
) -> Result<FirstParentRange, String> {
    check_git_arg("worked_in", good)?;
    check_git_arg("broke_in", bad)?;
    if !root.is_dir() {
        return Err(format!(
            "version range repo {} is not an available directory",
            root.display()
        ));
    }
    let good_sha = resolve_commit_sha(root, good).ok_or_else(|| {
        format!(
            "could not resolve worked_in `{good}` to a commit in {}",
            root.display()
        )
    })?;
    let bad_sha = resolve_commit_sha(root, bad).ok_or_else(|| {
        format!(
            "could not resolve broke_in `{bad}` to a commit in {}",
            root.display()
        )
    })?;
    let run = run_git(
        root,
        &[
            "rev-list".into(),
            "--first-parent".into(),
            format!("{good_sha}..{bad_sha}"),
        ],
    )?;
    if let Some(failure) = run.failure {
        return Err(format!("git rev-list --first-parent failed: {failure}"));
    }
    let shas = String::from_utf8_lossy(&run.stdout)
        .lines()
        .map(|l| l.trim().to_ascii_lowercase())
        .filter(|s| is_exact_full_sha(s))
        .collect();
    Ok(FirstParentRange {
        good: good_sha,
        bad: bad_sha,
        shas,
    })
}

pub fn blame_line(root: &Path, rev: &str, path: &str, line: u32) -> Result<Option<String>, String> {
    if line == 0 || path.is_empty() {
        return Ok(None);
    }
    check_git_arg("rev", rev)?;
    let run = run_git(
        root,
        &[
            "blame".into(),
            "--no-textconv".into(),
            "-L".into(),
            format!("{line},{line}"),
            "--porcelain".into(),
            rev.into(),
            "--".into(),
            path.into(),
        ],
    )?;
    if run.failure.is_some() {
        return Ok(None);
    }
    let text = String::from_utf8_lossy(&run.stdout);
    let Some(sha) = text
        .split_whitespace()
        .next()
        .map(str::to_ascii_lowercase)
        .filter(|s| is_nonzero_full_sha(s))
    else {
        return Ok(None);
    };
    Ok(Some(sha))
}

struct GitRun {
    stdout: Vec<u8>,
    failure: Option<String>,
}

fn run_git(root: &Path, args: &[String]) -> Result<GitRun, String> {
    let mut child = Command::new("git")
        .arg("-C")
        .arg(root)
        .args([
            "--no-pager",
            "-c",
            "core.quotepath=off",
            "-c",
            "log.showSignature=false",
            "-c",
            "core.fsmonitor=false",
        ])
        .args(args)
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_OPTIONAL_LOCKS", "0")
        .env("GIT_NO_LAZY_FETCH", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("could not run git (is it installed?): {e}"))?;
    let mut stdout = child.stdout.take().ok_or("git stdout was not captured")?;
    let mut stderr = child.stderr.take().ok_or("git stderr was not captured")?;

    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let read = (&mut stdout).take(MAX_GIT_OUTPUT + 1).read_to_end(&mut buf);
        let _ = tx.send(read.map(|_| buf));
    });
    let stderr_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = (&mut stderr).take(64 * 1024).read_to_end(&mut buf);
        buf
    });

    let out = match rx.recv_timeout(GIT_TIMEOUT) {
        Ok(Ok(buf)) => buf,
        Ok(Err(e)) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("reading git output failed: {e}"));
        }
        Err(_) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "git timed out after {}s; lower limit or narrow with since, until or rev",
                GIT_TIMEOUT.as_secs()
            ));
        }
    };
    if u64::try_from(out.len()).unwrap_or(u64::MAX) > MAX_GIT_OUTPUT {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!(
            "git output exceeded {} MiB; lower limit or narrow with since, until or rev",
            MAX_GIT_OUTPUT / (1024 * 1024)
        ));
    }
    let status = child
        .wait()
        .map_err(|e| format!("waiting for git failed: {e}"))?;
    let err = stderr_reader.join().unwrap_or_default();
    Ok(GitRun {
        stdout: out,
        failure: (!status.success()).then(|| String::from_utf8_lossy(&err).to_string()),
    })
}

fn check_top_of_work_tree(root: &Path) -> Result<(), String> {
    let run = run_git(root, &["rev-parse".into(), "--show-toplevel".into()])?;
    if let Some(stderr) = run.failure {
        if !stderr.contains("must be run in a work tree") {
            return Err(git_failure(&stderr));
        }
        let bare = run_git(root, &["rev-parse".into(), "--is-bare-repository".into()])
            .ok()
            .filter(|run| run.failure.is_none())
            .is_some_and(|run| String::from_utf8_lossy(&run.stdout).trim() == "true");
        return Err(if bare {
            "repoPath is a bare repository: it has no working tree, so there are no files to anchor. Ingest a checkout of it (a clone without --bare) and pass the top of that working tree.".to_string()
        } else {
            "repoPath is inside a .git directory, which has no files to anchor. Pass the top of the working tree (the directory that holds .git).".to_string()
        });
    }
    let shown = String::from_utf8_lossy(&run.stdout).trim().to_string();
    let top = std::fs::canonicalize(&shown).map_err(|e| {
        format!("git names '{shown}' as the top of the working tree, but it cannot be opened: {e}")
    })?;
    if top.as_path() != root {
        return Err(format!(
            "repoPath must be the top of the working tree: pass '{}'. git reports history paths from there, so anchoring from '{}' would point at the wrong files.",
            top.display(),
            root.display()
        ));
    }
    Ok(())
}

fn git_failure(stderr: &str) -> String {
    let first = stderr
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("git exited with an error");
    if stderr.contains("does not have any commits yet") {
        return "the repository has no commits yet".to_string();
    }
    if stderr.contains("not a git repository") {
        return "repoPath is not a git repository".to_string();
    }
    let missing_objects = [
        "promisor",
        "attempting to fetch",
        "unable to read",
        "bad object",
        "missing blob",
        "not in the object database",
        "could not fetch",
        "lazy",
    ]
    .iter()
    .any(|marker| stderr.contains(marker));
    if missing_objects {
        format!("git failed: {first}. {PARTIAL_CLONE_HINT}")
    } else {
        format!("git failed: {first}")
    }
}

struct Captured {
    anchors: Vec<CodeAnchor>,
    not_in_checkout: usize,
    outside_checkout: usize,
    dropped_unverifiable: usize,
    truncated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Presence {
    Present,
    Missing,
    Outside,
}

fn capture_anchors(commit: &GitCommit, root: &Path, node_id: &str) -> Captured {
    let presence: HashMap<&str, Presence> = commit
        .files
        .iter()
        .map(|file| (file.as_str(), presence_of(root, file)))
        .collect();
    let present = |file: &str| presence.get(file) == Some(&Presence::Present);

    let mut drafts: Vec<AnchorDraft> = Vec::new();
    let mut anchored_with_symbol: HashSet<&str> = HashSet::new();
    for qualified in &commit.symbols {
        if let Some((file, symbol)) = qualified.rsplit_once('/')
            && present(file)
        {
            drafts.push(AnchorDraft::new(file).with_symbol(symbol));
            anchored_with_symbol.insert(file);
        }
    }
    for file in &commit.files {
        if !anchored_with_symbol.contains(file.as_str()) && present(file) {
            drafts.push(AnchorDraft::new(file.as_str()));
        }
    }

    let mut anchors: Vec<CodeAnchor> = drafts
        .iter()
        .map(|draft| capture_anchor(node_id, root, draft))
        .collect();
    for anchor in anchors.iter_mut().filter(|a| a.is_verifiable()) {
        anchor.last_status = Some(AnchorStatus::Verified);
        anchor.last_verified_at = Some(anchor.captured_at);
    }
    let mut dropped_unverifiable = 0;
    if anchors.iter().any(CodeAnchor::is_verifiable) {
        let before = anchors.len();
        anchors.retain(CodeAnchor::is_verifiable);
        dropped_unverifiable = before - anchors.len();
    }
    let truncated = anchors.len() > MAX_ANCHORS_PER_COMMIT;
    anchors.truncate(MAX_ANCHORS_PER_COMMIT);

    let count = |wanted: Presence| presence.values().filter(|found| **found == wanted).count();
    Captured {
        anchors,
        not_in_checkout: count(Presence::Missing),
        outside_checkout: count(Presence::Outside),
        dropped_unverifiable,
        truncated,
    }
}

fn presence_of(root: &Path, file: &str) -> Presence {
    let relative = Path::new(file);
    if relative.is_absolute()
        || relative.components().any(|part| {
            matches!(
                part,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Presence::Outside;
    }
    match std::fs::canonicalize(root.join(relative)) {
        Ok(real) if !real.starts_with(root) => Presence::Outside,
        Ok(real) if real.is_file() => Presence::Present,
        _ => Presence::Missing,
    }
}

fn trimmed(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|v| !v.is_empty())
}

fn short(sha: &str) -> &str {
    sha.get(..12).unwrap_or(sha)
}

fn check_label(name: &str, value: &str) -> Result<(), String> {
    if value.trim().is_empty() || value.len() > MAX_ARG_LEN || value.chars().any(char::is_control) {
        return Err(format!(
            "{name} must be a non-empty identifier of at most {MAX_ARG_LEN} visible characters"
        ));
    }
    Ok(())
}

fn check_git_arg(name: &str, value: &str) -> Result<(), String> {
    let value = value.trim();
    if value.is_empty() {
        return Err(format!("{name} must not be empty"));
    }
    if value.starts_with('-') {
        return Err(format!("{name} must not start with '-'"));
    }
    if value.len() > MAX_ARG_LEN || value.chars().any(char::is_control) {
        return Err(format!(
            "{name} must be at most {MAX_ARG_LEN} characters with no control characters"
        ));
    }
    Ok(())
}
