use super::{
    Arc, GitCommit, HashMap, HashSet, History, MAX_PULLED_COMMITS, Path, Request, Storage,
    git_failure, git_records, note_edge, run_git,
};

pub(super) fn read_commits(root: &Path, req: &Request, limit: usize) -> Result<History, String> {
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

pub(super) fn resolve_fix_shas(
    root: &Path,
    commits: &mut [GitCommit],
    verified: &mut HashSet<String>,
) {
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

pub(super) fn is_exact_full_sha(sha: &str) -> bool {
    sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(super) fn is_nonzero_full_sha(sha: &str) -> bool {
    is_exact_full_sha(sha) && sha.bytes().any(|b| b != b'0')
}

pub(super) fn base_git_log_args(first_parent: bool) -> Vec<String> {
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

pub(super) fn log_args(
    req: &Request,
    limit: usize,
    merges: &str,
    first_parent: bool,
) -> Vec<String> {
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

pub(super) fn read_one_commit(root: &Path, sha: &str) -> Option<GitCommit> {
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

pub(super) fn resolve_commit_sha(root: &Path, rev: &str) -> Option<String> {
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

pub(super) fn commit_object_exists(root: &Path, sha: &str) -> bool {
    run_git(
        root,
        &["cat-file".into(), "-e".into(), format!("{sha}^{{commit}}")],
    )
    .is_ok_and(|run| run.failure.is_none())
}

#[derive(Default)]
pub(super) struct EdgeStats {
    pub(super) touched: usize,
    pub(super) symbols: usize,
    pub(super) parents: usize,
    pub(super) reverts: usize,
    pub(super) packages: usize,
    pub(super) upstream: usize,
    pub(super) cherry_picks: usize,
    pub(super) fixes: usize,
    pub(super) patch_ids: usize,
}

impl EdgeStats {
    pub(super) fn total(&self) -> usize {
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

pub(super) struct EdgeCtx<'a> {
    pub(super) storage: &'a Arc<Storage>,
    pub(super) root: &'a Path,
    pub(super) sha_to_id: &'a HashMap<String, String>,
    pub(super) dry_run: bool,
}

pub(super) fn note_known_commit_edge(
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
