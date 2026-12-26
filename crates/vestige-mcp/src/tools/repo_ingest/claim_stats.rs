use super::{
    ACTIVE_WRITES, Arc, Captured, CodeAnchor, Duration, GIT_ROOT_PREFIX, GitCommit, HashMap,
    IngestInput, MAX_ANCHORED_FILE_BYTES, MAX_ANCHORS_PER_COMMIT, Path, PoisonError, Presence,
    SourceEnvelope, Storage, Utc, git_records, presence_of, strip_windows_verbatim, symbol_handle,
    symbols_overlapping_lines,
};

pub(super) struct WriteClaim {
    pub(super) key: String,
}

impl Drop for WriteClaim {
    fn drop(&mut self) {
        ACTIVE_WRITES
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&self.key);
    }
}

pub(super) fn claim_write(
    storage: &Arc<Storage>,
    scope: &str,
    codebase: &str,
) -> Result<WriteClaim, String> {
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
pub(super) struct Failures {
    pub(super) first: Option<String>,
    pub(super) commit_refused: bool,
    pub(super) anchors_failed: bool,
}

impl Failures {
    pub(super) fn on_commit_refused(&mut self, message: String) {
        self.commit_refused = true;
        self.first.get_or_insert(message);
    }

    pub(super) fn on_anchors_failed(&mut self, message: String) {
        self.anchors_failed = true;
        self.first.get_or_insert(message);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Ending {
    Preview,
    Budget,
    RefusedCommit,
    AnchorsMissing,
    Complete,
}

impl Ending {
    pub(super) fn of(dry_run: bool, stopped_by_budget: bool, failures: &Failures) -> Self {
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

pub(super) struct Outcome<'a> {
    pub(super) ending: Ending,
    pub(super) to_write: usize,
    pub(super) remaining: usize,
    pub(super) skipped_secret: usize,
    pub(super) budget: Duration,
    pub(super) codebase: &'a str,
    pub(super) scope: &'a str,
    pub(super) root: &'a Path,
}

pub(super) fn suggest_next_step(outcome: &Outcome<'_>) -> String {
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
pub(super) struct Stats {
    pub(super) created: usize,
    pub(super) skipped_secret: usize,
    pub(super) future_dates_clamped: usize,
    pub(super) paths_not_in_checkout: usize,
    pub(super) paths_outside_checkout: usize,
    pub(super) commits_with_truncated_anchors: usize,
    pub(super) dropped_unverifiable: usize,
    pub(super) anchor_errors: usize,
    pub(super) anchors_repaired_commits: usize,
    pub(super) stopped_by_budget: bool,
    pub(super) anchors: AnchorCounts,
}

impl Stats {
    pub(super) fn note(&mut self, captured: &Captured) {
        self.paths_not_in_checkout += captured.not_in_checkout;
        self.paths_outside_checkout += captured.outside_checkout;
        self.dropped_unverifiable += captured.dropped_unverifiable;
        if captured.truncated {
            self.commits_with_truncated_anchors += 1;
        }
    }
}

#[derive(Default)]
pub(super) struct AnchorCounts {
    pub(super) total: usize,
    pub(super) verifiable: usize,
}

impl AnchorCounts {
    pub(super) fn add(&mut self, anchors: &[CodeAnchor]) {
        self.total += anchors.len();
        self.verifiable += anchors.iter().filter(|a| a.is_verifiable()).count();
    }
}

pub(super) fn push_unique_handle(handles: &mut Vec<String>, h: String) {
    if !handles.contains(&h) && handles.len() < MAX_ANCHORS_PER_COMMIT {
        handles.push(h);
    }
}

pub(super) fn commit_symbol_handles(commit: &GitCommit, root: &Path) -> Vec<String> {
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

pub(super) fn change_record(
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

pub(super) fn ingested_commits(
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

pub(super) fn bind(anchors: Vec<CodeAnchor>, node_id: &str) -> impl Iterator<Item = CodeAnchor> {
    let node_id = node_id.to_string();
    anchors.into_iter().map(move |mut anchor| {
        anchor.node_id.clone_from(&node_id);
        anchor
    })
}

pub(super) fn flush_anchors(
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

pub(super) struct History {
    pub(super) commits: Vec<GitCommit>,
    pub(super) page_len: usize,
    pub(super) stopped_early: Option<String>,
    pub(super) pulled_reverts: usize,
    pub(super) pulled_named: usize,
    pub(super) revert_merges: usize,
}
