use super::{
    Arc, Command, ConnectionRecord, GitCommit, HashSet, LOCK_FILES, Path, Stdio, Storage, Utc,
    Value, check_git_arg, git_null_config_path, git_records, is_exact_full_sha,
    is_nonzero_full_sha, resolve_commit_sha, run_git,
};

pub(super) fn commit_is_newer(commits: &[GitCommit], newer: usize, older: usize) -> bool {
    let (Some(left), Some(right)) = (commits.get(newer), commits.get(older)) else {
        return false;
    };
    if left.time == right.time {
        newer < older
    } else {
        left.time > right.time
    }
}

pub(super) fn commit_patch_id(root: &Path, from: &str, to: &str) -> Option<String> {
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

pub(super) fn diff_has_change(diff: &[u8]) -> bool {
    String::from_utf8_lossy(diff).lines().any(|line| {
        (line.starts_with('+') || line.starts_with('-'))
            && !line.starts_with("+++")
            && !line.starts_with("---")
    })
}

pub(super) fn patch_id_of(diff: &[u8]) -> Option<String> {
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

pub(super) fn lock_bumps_with_context(
    root: &Path,
    commit: &GitCommit,
) -> Vec<git_records::LockBump> {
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

pub(super) fn is_lock_path(path: &str) -> bool {
    path.rsplit(['/', '\\'])
        .next()
        .is_some_and(|name| LOCK_FILES.contains(&name))
}

pub(super) fn lockfile_diff(root: &Path, commit: &GitCommit) -> Option<String> {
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

pub(super) fn upstream_range(
    root: &Path,
    commit: &GitCommit,
    bump: &git_records::LockBump,
) -> Option<String> {
    let parent = commit.parents.first()?;
    let new_sha = published_sha(root, &commit.sha, bump, &bump.new_version)?;
    let old_sha = published_sha(root, parent, bump, &bump.old_version)?;
    (new_sha != old_sha).then(|| format!("upstream:{old_sha}..{new_sha}"))
}

pub(super) fn published_sha(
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

pub(super) fn git_show_path(root: &Path, rev: &str, path: &str) -> Option<String> {
    check_git_arg("rev", rev).ok()?;
    let run = run_git(root, &["show".into(), format!("{rev}:{path}")]).ok()?;
    run.failure
        .is_none()
        .then(|| String::from_utf8_lossy(&run.stdout).into_owned())
}

pub(super) fn note_edge(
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

pub(super) struct GitRun {
    pub(super) stdout: Vec<u8>,
    pub(super) failure: Option<String>,
}
