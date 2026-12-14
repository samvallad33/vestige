//! `codebase action=ingest_repo`: the repo connector.
//!
//! Each commit of a local git checkout becomes one change record: an `event`
//! memory whose content is the commit's touched files, modules, hunk-header
//! symbols and changed-line identifiers (the same record format the legacy
//! `ingest-git` wrote, from `git_records::record_content`). What makes it a
//! record the log can reason about:
//!
//! * **Exact handles.** Tags `git-commit`, `codebase:<name>` and
//!   `commit:<sha>`, so a commit is found by `recall(handle="commit:<sha>")`
//!   and nothing is found by text.
//! * **Provenance.** The source envelope is `(git, <codebase>, <sha>)`, which
//!   is what `memory_status view=provenance` reports and what makes a re-run
//!   idempotent: a commit already in the scope is skipped, not duplicated.
//! * **Valid time.** `valid_from` is the commit's author time (clamped to now,
//!   so a future-dated commit is not hidden as "not yet valid"). The log's own
//!   write time stays the real write time.
//! * **Anchors.** Every hunk-header symbol the commit touched, and every
//!   touched file, that exists in the checkout is anchored with the same schema
//!   `remember_decision` uses, so `codebase action=verify` re-checks the change
//!   record against the working tree and reports drift for as long as it runs.
//!   A record's status is only "fresh" when *all* its anchors are, and a
//!   path-only anchor (or a symbol that no longer exists) can only ever read
//!   "unverifiable". So when a commit has any verifiable anchor, only the
//!   verifiable ones are recorded and the rest are counted, not recorded; a
//!   commit with none keeps its path-only anchors, so a deleted file still shows.
//!
//! `repoPath` must be the top of a working tree. git reports history paths
//! relative to that top while anchors resolve against `repoPath`, so a
//! subdirectory would anchor the wrong files; it is refused with the path to
//! pass instead, and so is a bare repository, which has no files to anchor.
//!
//! Git is run local-only: lazy fetching from a partial clone's remote is turned
//! off, so reading history never reaches the network. The checkout may be
//! untrusted, so settings in its own config that would make a read run a
//! program (a signature check's `gpg.program`, an fsmonitor hook, an external
//! diff or textconv) are overridden on the command line. If git dies partway
//! (a blobless clone whose older blobs are not on disk), the commits read
//! before the failure are kept and the stop is reported.
//!
//! Re-running is always safe and always continues: a commit already recorded is
//! skipped, and one whose anchors never landed (an interrupted run, a failed
//! anchor write) gets them on the next run. A write phase is bounded in time;
//! hitting the bound stops cleanly and says how much is left. Two writes of the
//! same codebase into the same scope would both read the recorded set before
//! either wrote, so a second one is refused while the first runs; previews are
//! never refused.
//!
//! Preview is the default. The log is append-only: a bulk write cannot be
//! undone, so the first call says what it would write and nothing else. The
//! records go to their own scope (the codebase name unless one is given), so a
//! third-party repository never lands in the shared `user` scope. Merge
//! commits are skipped unless the message carries git's own
//! `This reverts commit <sha>.` trailer, which is how a merge lands a revert.
//! The revision the caller named (`rev`) is recorded even when that commit is
//! a merge, so a failure can be `derived_from` the revision where it was observed.
//!
//! Each recorded commit also gets the causal edges git itself recorded:
//! `touched` to the file and hunk anchors it changed, `derived_from` to each
//! parent that is already in the scope, and `corrects` from a revert to the
//! commit named by that trailer. A reverted commit that is reachable locally
//! but outside this page is ingested too, so the edge has both ends.
//! `(cherry picked from commit <sha>)` is `derived_from` the named commit.
//! `Fixes: <40-hex sha>` is `corrects` only when that exact object is a
//! commit. A shorter hex token is not read and is not expanded.
//! A commit whose reverse diff has the same `git patch-id --stable` as an
//! older commit's diff `corrects` that commit, and two commits with the same
//! forward patch-id are the same change: the later `derived_from` the earlier.
//! Equality is exact. A missing object is skipped and never fetched.
//!
//! A lockfile diff (Cargo.lock, uv.lock, poetry.lock, package-lock.json,
//! go.sum) that moves one package from exactly one old version to exactly one
//! new version records `touched` on `pkg:<ecosystem>:<name>@<new>` and
//! `supersedes` on `pkg:<ecosystem>:<name>@<old>`. When that crate's
//! `.cargo_vcs_info.json` `sha1` or npm `gitHead` is already in the local
//! tree at both versions, the commit also gets `anchored_to`
//! `upstream:<oldsha>..<newsha>`. Nothing is fetched.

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

/// Commits read per call unless the caller says otherwise.
pub const DEFAULT_LIMIT: usize = 100;
/// Hard cap per call; page deeper with `rev` or `until`. Every record is one
/// durable log write (about 80 ms each), so a page stays well inside a client's
/// request timeout.
pub const MAX_LIMIT: usize = 500;
/// A write phase that runs past this stops cleanly; a rerun continues.
const WRITE_BUDGET: Duration = Duration::from_secs(45);
/// Anchors queued before one log write records them all.
const ANCHOR_BATCH: usize = 200;
const GIT_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_GIT_OUTPUT: u64 = 256 * 1024 * 1024;
/// Anchors kept per commit; the overflow is counted, not silently dropped.
const MAX_ANCHORS_PER_COMMIT: usize = 24;
/// Commits pulled from outside the page per call (revert, cherry-pick and
/// `Fixes:` targets). The trailers that name them are capped at parse time
/// (git_records `MAX_FIXES`), and this bounds the pulls whatever names them.
const MAX_PULLED_COMMITS: usize = 64;
const SAMPLE_COMMITS: usize = 5;
const IDS_SHOWN: usize = 20;
/// Longest value accepted for a ref, date or name handed to git or the log.
const MAX_ARG_LEN: usize = 200;

/// What to ingest and where it goes.
pub struct Request {
    pub repo_path: PathBuf,
    pub codebase: Option<String>,
    pub scope: Option<String>,
    pub rev: Option<String>,
    pub since: Option<String>,
    pub until: Option<String>,
    pub limit: Option<usize>,
    pub dry_run: bool,
    /// Write-phase time budget; `None` is [`WRITE_BUDGET`]. Tests shrink it.
    pub budget: Option<Duration>,
}

/// Ingest (or preview) the commits of `req.repo_path`. Blocking git and log
/// work runs off the async executor.
pub async fn execute(storage: &Arc<Storage>, req: Request) -> Result<Value, String> {
    let storage = Arc::clone(storage);
    // A background caller (gather) stays background on the blocking thread.
    let background = crate::strata_memory::current_background();
    tokio::task::spawn_blocking(move || {
        crate::strata_memory::run_as_background(background, || run(&storage, req))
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

#[allow(
    clippy::needless_pass_by_value,
    reason = "Request owns parsed ingest options"
)]
fn run(storage: &Arc<Storage>, req: Request) -> Result<Value, String> {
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
    // Held until this call returns. A preview writes nothing, so it is never
    // refused for a write in flight.
    let _claim = if req.dry_run {
        None
    } else {
        Some(claim_write(storage, &scope, &codebase)?)
    };

    let history = read_commits(&root, &req, limit)?;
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
    // git lists newest first; write oldest first so memory ids follow history.
    let fresh: Vec<&GitCommit> = commits
        .iter()
        .rev()
        .filter(|commit| !ingested.contains_key(&commit.sha))
        .collect();
    let already = commits.len() - fresh.len();

    // Commits recorded earlier whose anchors never landed: an interrupted run,
    // or an anchor write that failed. They get their anchors now.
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
    // Time spent yielding the store to foreground callers is not write time:
    // a background run fits the same commits in its budget as one alone.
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
        // Preview and write take the same path, so the preview's anchor
        // numbers are the numbers a write would produce.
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
        .map(|commit| {
            json!({
                "sha": short(&commit.sha),
                "date": commit.time.to_rfc3339(),
                "subject": commit.subject,
                "files": commit.files.len(),
                "symbols": commit.symbols.len(),
            })
        })
        .collect();

    let anchors = json!({
        (if req.dry_run { "wouldRecord" } else { "recorded" }): stats.anchors.total,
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
            "mergeCommits": if history.revert_merges == 0 {
                "skipped"
            } else {
                "revertTrailersKept"
            },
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
            (if req.dry_run { "wouldRecord" } else { "recorded" }): edges.touched
                + edges.symbols
                + edges.parents
                + edges.reverts
                + edges.packages
                + edges.upstream
                + edges.cherry_picks
                + edges.fixes
                + edges.patch_ids,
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

/// Write ingests running in this process, keyed by store, scope and codebase.
/// Every agent on a machine shares one server process, and two writes for the
/// same key would both read the recorded set before either writes, then both
/// write every commit.
static ACTIVE_WRITES: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(Default::default);

/// One write ingest's hold on its key. Dropping it, on any exit path, frees
/// the key.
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

/// Claim the right to write `codebase` into `scope` of this store, or refuse
/// while another write holds it. Labels carry no control characters, so NUL
/// separates the key's parts unambiguously.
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

/// What went wrong while writing. A commit the log refused stops the run; a
/// failed anchor write does not (its commits stay recorded, only their anchors
/// are missing), so the two lead to different next steps.
#[derive(Default)]
struct Failures {
    /// The first failure message, whichever kind came first.
    first: Option<String>,
    /// The log refused a commit, and the run stopped there.
    commit_refused: bool,
    /// An anchor write failed; its commits are recorded without anchors.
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

/// How a call ended, which decides the next step it suggests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ending {
    /// Nothing was written.
    Preview,
    /// The write budget ran out with commits left to write.
    Budget,
    /// The log refused a commit, so the run stopped there.
    RefusedCommit,
    /// Every commit was written, but some anchor writes failed.
    AnchorsMissing,
    /// Everything was written.
    Complete,
}

impl Ending {
    fn of(dry_run: bool, stopped_by_budget: bool, failures: &Failures) -> Self {
        if dry_run {
            Ending::Preview
        } else if stopped_by_budget {
            Ending::Budget
        } else if failures.commit_refused {
            Ending::RefusedCommit
        } else if failures.anchors_failed {
            Ending::AnchorsMissing
        } else {
            Ending::Complete
        }
    }
}

/// The facts a next step names.
struct Outcome<'a> {
    ending: Ending,
    /// New commits a preview would write.
    to_write: usize,
    /// Commits a budget stop left unwritten.
    remaining: usize,
    skipped_secret: usize,
    budget: Duration,
    codebase: &'a str,
    scope: &'a str,
    /// The canonical checkout, so the suggested `verify` call runs as written.
    root: &'a Path,
}

/// The `nextStep` of an ingest response.
fn suggest_next_step(outcome: &Outcome) -> String {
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

/// Extract canonical `symbol:<file>::<name>` handles touched by `commit` using both
/// git diff hunk-header contexts and deterministic AST span overlap on `commit.hunks`.
fn commit_symbol_handles(commit: &GitCommit, root: &Path) -> Vec<String> {
    fn push_unique(handles: &mut Vec<String>, h: String) {
        if !handles.contains(&h) && handles.len() < MAX_ANCHORS_PER_COMMIT {
            handles.push(h);
        }
    }

    let mut handles: Vec<String> = Vec::new();
    for qualified in &commit.symbols {
        if let Some((file, sym)) = qualified.rsplit_once('/')
            && !file.is_empty()
            && !sym.is_empty()
        {
            push_unique(&mut handles, symbol_handle(file, sym));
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
            push_unique(&mut handles, symbol_handle(&hunk.file, sym));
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
                push_unique(&mut handles, sym.handle);
            }
        }
    }
    handles
}

/// The change record for one commit.
fn change_record(
    commit: &GitCommit,
    codebase: &str,
    root: &Path,
    now: chrono::DateTime<Utc>,
) -> IngestInput {
    // non_exhaustive: default-then-mutate is the only cross-crate construction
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
        // A future author date would make the record "not yet valid" and hide it.
        valid_from: Some(commit.time.min(now)),
        valid_until: None,
        validity_inferred: false,
        source_envelope: Some(envelope),
    }
}

/// The exact tag that finds one commit record.
pub fn commit_tag(sha: &str) -> String {
    format!("commit:{sha}")
}

/// Tag prefix storing the checkout the commit was read from, so a later
/// blame can run against that tree without the caller passing a path.
pub const GIT_ROOT_PREFIX: &str = "git-root:";

/// Stable id of the touched-file anchor a commit edge points at.
pub fn file_anchor_id(path: &str) -> String {
    format!("file:{path}")
}

/// Stable id of one diff hunk anchor (`file:start+len` on the new side).
pub fn hunk_anchor_id(file: &str, start: u32, len: u32) -> String {
    format!("hunk:{file}:{start}+{len}")
}

/// Commits already recorded in `scope` for `codebase`, by exact `commit:` tag:
/// sha to the id of its change record.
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
        for sha in node
            .tags
            .iter()
            .filter_map(|tag| tag.strip_prefix("commit:"))
        {
            recorded.insert(sha.to_string(), node.id.clone());
        }
    }
    Ok(recorded)
}

/// Point captured anchors at their record.
fn bind(anchors: Vec<CodeAnchor>, node_id: &str) -> impl Iterator<Item = CodeAnchor> {
    let node_id = node_id.to_string();
    anchors.into_iter().map(move |mut anchor| {
        anchor.node_id.clone_from(&node_id);
        anchor
    })
}

/// Record every queued anchor in one log write. A commit's anchors are queued
/// together, so a failed write leaves whole commits without anchors, which a
/// rerun repairs.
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

/// One history read: the limited page, plus revert merges and any reverted
/// commit the page names that was not already on the page.
struct History {
    /// Newest page commit first, then kept merges and pulled revert targets.
    commits: Vec<GitCommit>,
    /// How many of `commits` came from the limited page (not extras).
    page_len: usize,
    stopped_early: Option<String>,
    pulled_reverts: usize,
    /// Cherry-pick and full-sha `Fixes:` targets pulled from outside the page.
    pulled_named: usize,
    revert_merges: usize,
}

/// Commits from `git log`, newest first, and why git stopped early if it did.
fn read_commits(root: &Path, req: &Request, limit: usize) -> Result<History, String> {
    let run = run_git(root, &log_args(req, limit, "--no-merges", false))?;
    let mut commits = git_records::parse_git_log(&String::from_utf8_lossy(&run.stdout));
    let stopped_early = if let Some(failure) = run.failure {
        // git streams commit by commit and died partway. The last record may
        // be cut mid-diff, so it is not trusted; everything before it is whole.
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
            if commit.reverts.is_none() || commits.iter().any(|seen| seen.sha == commit.sha) {
                continue;
            }
            revert_merges += 1;
            commits.push(commit);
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
        for sha in &commit.fixes {
            named_targets.insert(sha.clone());
        }
    }
    let mut pending: Vec<String> = revert_targets
        .iter()
        .chain(named_targets.iter())
        .filter(|sha| commits.iter().all(|seen| seen.sha != (*sha).as_str()))
        .cloned()
        .collect();
    pending.sort();
    pending.dedup();
    // A commit message names its targets; the page is what the caller asked
    // for. Pulls are a bonus, so they are bounded however many are named.
    for sha in pending.into_iter().take(MAX_PULLED_COMMITS) {
        if !commit_object_exists(root, &sha) {
            continue;
        }
        // One commit, even if it is a merge and even if it sits outside the
        // caller's rev/since/until window. `-m` gives a merge a diff.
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

    // The revision the caller named is the one a failure is observed at. A
    // release commit is often a merge, and `--no-merges` would drop it.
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

/// Keep a `Fixes:` token only when it is already a 40-hex sha and
/// `git rev-parse --verify <sha>^{commit}` returns that same sha.
/// A shorter token is dropped. It is never expanded, so a unique 12-hex
/// prefix cannot pull a commit that was outside the page. Nothing is fetched.
/// `verified` carries answers across commits and across the two passes of
/// [`read_commits`], so a page of messages naming the same targets asks git
/// once per distinct sha, not once per mention.
fn resolve_fix_shas(root: &Path, commits: &mut [GitCommit], verified: &mut HashSet<String>) {
    for commit in commits.iter_mut() {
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
                    // not a commit object, or not the commit it names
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

/// `git log -p` arguments. `merges` is `--no-merges` or `--merges`.
///
/// `--first-parent` is only for the merge pass. On the main log it would
/// hide commits that reached the branch through a merge's second parent.
fn log_args(req: &Request, limit: usize, merges: &str, first_parent: bool) -> Vec<String> {
    // Nothing the checkout's own config names may run: no external diff, no
    // textconv filter, and no signature check (log.showSignature would run
    // gpg.program, a path the repository chooses).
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

/// One commit by SHA, including a merge (`-m --first-parent` gives it a diff).
fn read_one_commit(root: &Path, sha: &str) -> Option<GitCommit> {
    let args = vec![
        "log".into(),
        "-1".into(),
        "-p".into(),
        "-m".into(),
        "--first-parent".into(),
        "--unified=0".into(),
        "--no-color".into(),
        "--no-ext-diff".into(),
        "--no-textconv".into(),
        "--no-show-signature".into(),
        format!("--pretty=format:{}", git_records::GIT_LOG_PRETTY),
        sha.to_string(),
    ];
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
    (sha.len() == 40 && sha.chars().all(|c| c.is_ascii_hexdigit())).then_some(sha)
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

struct EdgeCtx<'a> {
    storage: &'a Arc<Storage>,
    root: &'a Path,
    sha_to_id: &'a HashMap<String, String>,
    dry_run: bool,
}

/// Write (or, on a preview, count) the git-recorded edges for `commits`.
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
            if !known.contains(parent.as_str()) {
                continue;
            }
            let target = ctx.sha_to_id.get(parent);
            if target.is_none() && !ctx.dry_run {
                continue;
            }
            note_edge(
                ctx.storage,
                source,
                target.map_or(parent, String::as_str),
                "derived_from",
                ctx.dry_run,
                &mut out.parents,
            );
        }
        if let Some(reverted) = &commit.reverts {
            if !known.contains(reverted.as_str()) {
                continue;
            }
            let target = ctx.sha_to_id.get(reverted);
            if target.is_none() && !ctx.dry_run {
                continue;
            }
            note_edge(
                ctx.storage,
                source,
                target.map_or(reverted, String::as_str),
                "corrects",
                ctx.dry_run,
                &mut out.reverts,
            );
        }
        if let Some(original) = &commit.cherry_picked_from
            && known.contains(original.as_str())
        {
            let target = ctx.sha_to_id.get(original);
            if target.is_some() || ctx.dry_run {
                note_edge(
                    ctx.storage,
                    source,
                    target.map_or(original, String::as_str),
                    "derived_from",
                    ctx.dry_run,
                    &mut out.cherry_picks,
                );
            }
        }
        for fixed in &commit.fixes {
            if !known.contains(fixed.as_str()) {
                continue;
            }
            let target = ctx.sha_to_id.get(fixed);
            if target.is_none() && !ctx.dry_run {
                continue;
            }
            note_edge(
                ctx.storage,
                source,
                target.map_or(fixed, String::as_str),
                "corrects",
                ctx.dry_run,
                &mut out.fixes,
            );
        }
        let bumps = lock_bumps_with_context(ctx.root, commit);
        for bump in &bumps {
            // The budget is checked between commits; one commit's lockfile
            // churn must not run past it unexamined.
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
    record_patch_identities(ctx, commits, started, budget, stats, &mut out);
    out
}

/// Exact `git patch-id --stable` matches inside this page.
///
/// The reverse diff is `git diff SHA PARENT` (the change undone). When that
/// id equals an older commit's forward diff, the newer commit `corrects` the
/// older one. Two commits with the same forward id are the same change: the
/// later `derived_from` the earlier. A commit that already carries git's
/// revert trailer is left to that trailer. Merges and empty diffs are skipped.
fn record_patch_identities(
    ctx: &EdgeCtx<'_>,
    commits: &[GitCommit],
    started: Instant,
    budget: Duration,
    stats: &mut Stats,
    out: &mut EdgeStats,
) {
    struct PatchFacts {
        index: usize,
        forward: String,
        reverse: String,
    }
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
        let Some(forward) = commit_patch_id(ctx.root, parent, &commit.sha) else {
            continue;
        };
        let Some(reverse) = commit_patch_id(ctx.root, &commit.sha, parent) else {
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
            if other.index == fact.index || other.forward != fact.reverse {
                continue;
            }
            if !commit_is_newer(commits, fact.index, other.index) {
                continue;
            }
            let Some(older) = commits.get(other.index) else {
                continue;
            };
            if !known_sha(ctx, commits, &older.sha) {
                continue;
            }
            let target = ctx.sha_to_id.get(&older.sha);
            if target.is_none() && !ctx.dry_run {
                continue;
            }
            note_edge(
                ctx.storage,
                source,
                target.map_or(older.sha.as_str(), String::as_str),
                "corrects",
                ctx.dry_run,
                &mut out.patch_ids,
            );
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
        if !known_sha(ctx, commits, &older.sha) {
            continue;
        }
        let target = ctx.sha_to_id.get(&older.sha);
        if target.is_none() && !ctx.dry_run {
            continue;
        }
        for &index in group {
            if index == oldest {
                continue;
            }
            if !commit_is_newer(commits, index, oldest) {
                continue;
            }
            let Some(commit) = commits.get(index) else {
                continue;
            };
            let source = ctx.sha_to_id.get(&commit.sha);
            if source.is_none() && !ctx.dry_run {
                continue;
            }
            note_edge(
                ctx.storage,
                source,
                target.map_or(older.sha.as_str(), String::as_str),
                "derived_from",
                ctx.dry_run,
                &mut out.patch_ids,
            );
        }
    }
}

fn known_sha(ctx: &EdgeCtx<'_>, commits: &[GitCommit], sha: &str) -> bool {
    commits.iter().any(|commit| commit.sha == sha) || ctx.sha_to_id.contains_key(sha)
}

fn commit_is_newer(commits: &[GitCommit], newer: usize, older: usize) -> bool {
    let (Some(left), Some(right)) = (commits.get(newer), commits.get(older)) else {
        return false;
    };
    if left.time != right.time {
        return left.time > right.time;
    }
    newer < older
}

/// Stable patch-id of `git diff FROM TO`. `None` when the diff is empty or
/// git cannot read it. The id is the first token; a missing commit header
/// makes the second token zeros, which is not the id.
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
    (id.len() == 40 && id.chars().all(|c| c.is_ascii_hexdigit()) && id.chars().any(|c| c != '0'))
        .then_some(id)
}

/// `git merge-base --is-ancestor ANCESTOR DESCENDANT`. `Ok(false)` is a clean
/// "not an ancestor". `Err` means the objects are not available locally.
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

/// The history log is `--unified=0`, so a lockfile version line has no
/// `name =` context. Re-read just those paths with context. No network.
fn lock_bumps_with_context(root: &Path, commit: &GitCommit) -> Vec<git_records::LockBump> {
    if !touches_lockfile(commit) {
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

fn touches_lockfile(commit: &GitCommit) -> bool {
    commit.extra_files > 0 || commit.files.iter().any(|path| is_lock_path(path))
}

fn is_lock_path(path: &str) -> bool {
    matches!(
        path.rsplit(['/', '\\']).next(),
        Some("Cargo.lock" | "uv.lock" | "poetry.lock" | "package-lock.json" | "go.sum")
    )
}

fn lockfile_diff(root: &Path, commit: &GitCommit) -> Option<String> {
    let paths = [
        "Cargo.lock",
        "uv.lock",
        "poetry.lock",
        "package-lock.json",
        "go.sum",
    ];
    let mut args = vec![
        "diff".to_string(),
        "--unified=8".into(),
        "--no-ext-diff".into(),
        "--no-textconv".into(),
        "--no-color".into(),
    ];
    if let Some(parent) = commit.parents.first() {
        check_git_arg("parent", parent).ok()?;
        check_git_arg("rev", &commit.sha).ok()?;
        args.push(parent.clone());
        args.push(commit.sha.clone());
    } else {
        check_git_arg("rev", &commit.sha).ok()?;
        args.push(format!("{}^", commit.sha));
        args.push(commit.sha.clone());
    }
    args.push("--".into());
    args.extend(paths.into_iter().map(str::to_string));
    let run = run_git(root, &args).ok()?;
    if run.failure.is_some() {
        return None;
    }
    Some(String::from_utf8_lossy(&run.stdout).into_owned())
}

/// `upstream:<oldsha>..<newsha>` when both published commits are already in
/// the local tree. A missing file skips the edge; it is never fetched.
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
    let path = match bump.ecosystem.as_str() {
        "cargo" => format!("vendor/{}-{version}/.cargo_vcs_info.json", bump.package),
        "npm" => format!("node_modules/{}/package.json", bump.package),
        _ => return None,
    };
    if path.starts_with('-') || path.contains('\0') {
        return None;
    }
    let text = git_show_path(root, rev, &path)?;
    match bump.ecosystem.as_str() {
        "cargo" => json_sha(&text, "sha1"),
        "npm" => json_sha(&text, "gitHead"),
        _ => None,
    }
}

fn json_sha(text: &str, key: &str) -> Option<String> {
    let value: Value = serde_json::from_str(text).ok()?;
    let sha = value.get(key)?.as_str()?.to_ascii_lowercase();
    (sha.len() == 40 && sha.chars().all(|c| c.is_ascii_hexdigit())).then_some(sha)
}

fn git_show_path(root: &Path, rev: &str, path: &str) -> Option<String> {
    check_git_arg("rev", rev).ok()?;
    let run = run_git(root, &["show".into(), format!("{rev}:{path}")]).ok()?;
    if run.failure.is_some() {
        return None;
    }
    Some(String::from_utf8_lossy(&run.stdout).into_owned())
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
    if edge_recorded(storage, source, target, kind) {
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

fn edge_recorded(storage: &Arc<Storage>, source: &str, target: &str, kind: &str) -> bool {
    storage
        .get_connections_for_memory(source)
        .is_ok_and(|edges| {
            edges.iter().any(|edge| {
                edge.source_id == source && edge.target_id == target && edge.link_type == kind
            })
        })
}

/// Commits in `git rev-list --first-parent GOOD..BAD` (GOOD exclusive, BAD
/// inclusive). Both ends are resolved to full SHAs. Missing objects are an
/// error; nothing is fetched.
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
    let spec = format!("{good_sha}..{bad_sha}");
    let run = run_git(root, &["rev-list".into(), "--first-parent".into(), spec])?;
    if let Some(failure) = run.failure {
        return Err(format!("git rev-list --first-parent failed: {failure}"));
    }
    let mut shas = HashSet::new();
    for line in String::from_utf8_lossy(&run.stdout).lines() {
        let sha = line.trim().to_ascii_lowercase();
        if sha.len() == 40 && sha.chars().all(|c| c.is_ascii_hexdigit()) {
            shas.insert(sha);
        }
    }
    Ok(FirstParentRange {
        good: good_sha,
        bad: bad_sha,
        shas,
    })
}

/// Blame one line at `rev` in `root`. `Ok(None)` is an unresolvable line, not
/// a git failure the caller should guess past. The SHA is the porcelain header.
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
    let Some(sha) = text.split_whitespace().next() else {
        return Ok(None);
    };
    let sha = sha.to_ascii_lowercase();
    if sha.len() == 40
        && sha.chars().all(|c| c.is_ascii_hexdigit())
        && sha.chars().any(|c| c != '0')
    {
        Ok(Some(sha))
    } else {
        Ok(None)
    }
}

/// What a git run produced. A non-zero exit is `failure` (stderr), not an
/// error: git may have written whole commits before it died.
struct GitRun {
    stdout: Vec<u8>,
    failure: Option<String>,
}

/// Run git in `root`, local-only, bounded in time and output size, never
/// prompting. `Err` is for failing to run git at all, a timeout, or output
/// over the cap.
///
/// The checkout may be untrusted, and its `.git/config` can name programs for
/// git to run. Settings given with `-c` win over that file, so the ones that
/// would run a program on a read are pinned off here: `log.showSignature`
/// (which runs `gpg.program`) and `core.fsmonitor` (a hook command).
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
        // a partial clone must not fetch missing objects from its remote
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
    if out.len() as u64 > MAX_GIT_OUTPUT {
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

/// Refuse a `root` that is not the top of a working tree. git reports history
/// paths relative to the top, while anchors resolve against `root`, so from a
/// subdirectory every anchor would name the wrong file (in a monorepo, often a
/// file that exists). A bare repository has no files at all.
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

const PARTIAL_CLONE_HINT: &str = "Git could not read objects this repository does not have on disk. A partial (blobless) clone keeps only some file contents locally, and this tool never fetches. Fetch the history first (for example `git -C <repo> backfill`, or `git -C <repo> fetch --refetch`), or clone without --filter, then ingest again: the commits already recorded are skipped.";

/// A git failure in one line, with the common causes named.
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

/// The anchors one commit's record keeps, and what was left out and why.
struct Captured {
    anchors: Vec<CodeAnchor>,
    not_in_checkout: usize,
    outside_checkout: usize,
    /// Captured but not kept: unverifiable beside a verifiable anchor.
    dropped_unverifiable: usize,
    truncated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Presence {
    Present,
    Missing,
    Outside,
}

/// Capture the anchors a commit's record keeps. `node_id` is stamped on each;
/// pass an empty id when the node does not exist yet and bind it later.
fn capture_anchors(commit: &GitCommit, root: &Path, node_id: &str) -> Captured {
    // every touched file, looked at once
    let presence: HashMap<&str, Presence> = commit
        .files
        .iter()
        .map(|file| (file.as_str(), presence_of(root, file)))
        .collect();
    let present = |file: &str| presence.get(file) == Some(&Presence::Present);

    let mut drafts: Vec<AnchorDraft> = Vec::new();
    let mut anchored_with_symbol: HashSet<&str> = HashSet::new();
    // `<file>/<symbol>`: the symbol is one identifier, so the last `/` splits it
    for qualified in &commit.symbols {
        let Some((file, symbol)) = qualified.rsplit_once('/') else {
            continue;
        };
        if present(file) {
            drafts.push(AnchorDraft::new(file).with_symbol(symbol));
            anchored_with_symbol.insert(file);
        }
    }
    // a file with no symbol is anchored by path, so its removal still shows
    for file in &commit.files {
        if !anchored_with_symbol.contains(file.as_str()) && present(file) {
            drafts.push(AnchorDraft::new(file.as_str()));
        }
    }

    let mut anchors: Vec<CodeAnchor> = drafts
        .iter()
        .map(|draft| capture_anchor(node_id, root, draft))
        .collect();
    // Hashed from the tree a moment ago, so it matches the tree: say so, and
    // the first `verify` has no verdict to write for it.
    for anchor in anchors.iter_mut().filter(|anchor| anchor.is_verifiable()) {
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

/// Is `file` a regular file inside the canonical checkout `root`? A path that
/// resolves outside it (a symlink, `..`) is never read.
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
    value.map(str::trim).filter(|value| !value.is_empty())
}

fn short(sha: &str) -> &str {
    &sha[..sha.len().min(12)]
}

/// A codebase or scope name: visible text the log accepts.
fn check_label(name: &str, value: &str) -> Result<(), String> {
    if value.trim().is_empty() || value.len() > MAX_ARG_LEN || value.chars().any(char::is_control) {
        return Err(format!(
            "{name} must be a non-empty identifier of at most {MAX_ARG_LEN} visible characters"
        ));
    }
    Ok(())
}

/// A value handed to git: no option injection, no control characters.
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
