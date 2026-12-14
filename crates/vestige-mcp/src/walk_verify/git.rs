//! Isolated `git` invocation helpers and temporary worktree/scratch cleanup for `prove`.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

use anyhow::Context;

use super::text::{head, stop, strip, write_stderr};

pub(super) const CONFIG_ENV: &str = "GIT_CONFIG_PARAMETERS";

pub(super) const REPO_ENV: [&str; 8] = [
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_PREFIX",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
];

#[cfg(not(windows))]
const NO_HOOKS: &str = "core.hooksPath=/dev/null";
#[cfg(windows)]
const NO_HOOKS: &str = "core.hooksPath=NUL";

pub(super) const PLAIN_DIFF: [&str; 12] = [
    "-c",
    "core.quotePath=false",
    "diff",
    "--no-color",
    "--no-ext-diff",
    "--no-textconv",
    "--binary",
    "-M",
    "-U3",
    "--inter-hunk-context=0",
    "--src-prefix=a/",
    "--dst-prefix=b/",
];

pub(super) fn git_command(dir: &Path) -> Command {
    let mut command = Command::new("git");
    command
        .args(["-c", NO_HOOKS])
        .arg("-C")
        .arg(dir)
        .stdin(Stdio::null());
    for name in REPO_ENV {
        command.env_remove(name);
    }
    command
}

fn failure(args: &[&str], output: &Output) -> String {
    let said = String::from_utf8_lossy(&output.stderr);
    let said = strip(&said);
    format!(
        "git {} failed{}{}",
        args.join(" "),
        if said.is_empty() { "" } else { ": " },
        head(said, 400)
    )
}

pub(super) fn git_bytes(dir: &Path, args: &[&str]) -> anyhow::Result<Vec<u8>> {
    let output = git_command(dir)
        .args(args)
        .output()
        .context("cannot run git; is it installed and on PATH?")?;
    anyhow::ensure!(output.status.success(), failure(args, &output));
    Ok(output.stdout)
}

pub(super) fn git_out(dir: &Path, args: &[&str]) -> anyhow::Result<String> {
    let stdout = git_bytes(dir, args)?;
    Ok(strip(&String::from_utf8_lossy(&stdout)).to_string())
}

pub(super) fn git_test(dir: &Path, args: &[&str]) -> anyhow::Result<bool> {
    let output = git_command(dir)
        .args(args)
        .output()
        .context("cannot run git; is it installed and on PATH?")?;
    match output.status.code() {
        Some(0) => Ok(true),
        Some(1) => Ok(false),
        _ => Err(anyhow::anyhow!(failure(args, &output))),
    }
}

pub(super) fn git_ok(dir: &Path, args: &[&str]) -> bool {
    git_command(dir)
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

pub(super) fn git_fed(dir: &Path, args: &[&str], input: &[u8]) -> anyhow::Result<bool> {
    let mut child = git_command(dir)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("cannot run git; is it installed and on PATH?")?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(input);
    }
    Ok(child.wait().context("cannot wait for git")?.success())
}

pub(super) fn is_sha(text: &str) -> bool {
    matches!(text.len(), 40 | 64)
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub(super) fn resolve_commit(repo: &Path, revision: &str) -> Option<String> {
    if revision.is_empty() || revision.starts_with('-') {
        return None;
    }
    let output = git_command(repo)
        .args([
            "rev-parse",
            "--verify",
            "--quiet",
            &format!("{revision}^{{commit}}"),
        ])
        .stderr(Stdio::null())
        .output()
        .ok()?;
    let sha = strip(&String::from_utf8_lossy(&output.stdout)).to_string();
    (output.status.success() && is_sha(&sha)).then_some(sha)
}

pub(super) fn parents_of(repo: &Path, commit: &str) -> anyhow::Result<Vec<String>> {
    Ok(git_out(
        repo,
        &[
            "rev-list",
            "--parents",
            "-n",
            "1",
            "--end-of-options",
            commit,
        ],
    )?
    .split_whitespace()
    .skip(1)
    .map(str::to_string)
    .collect())
}

pub(super) fn commit_field(repo: &Path, commit: &str, format: &str) -> anyhow::Result<String> {
    git_out(
        repo,
        &[
            "show",
            "-s",
            "--no-show-signature",
            &format!("--format={format}"),
            commit,
        ],
    )
}

pub(super) fn subject_of(repo: &Path, commit: &str) -> String {
    commit_field(repo, commit, "%s").unwrap_or_default()
}

pub(super) fn first_bad_logged(log: &str) -> Option<String> {
    log.lines().rev().find_map(|line| {
        let rest = line
            .strip_prefix("# first bad commit: [")
            .or_else(|| line.strip_prefix("# first 'bad' commit: ["))?;
        let (sha, _) = rest.split_once(']')?;
        is_sha(sha).then(|| sha.to_string())
    })
}

pub(super) fn first_bad_named(line: &str) -> Option<String> {
    let sha = line
        .strip_suffix(" is the first bad commit")
        .or_else(|| line.strip_suffix(" is the first 'bad' commit"))?;
    is_sha(sha).then(|| sha.to_string())
}

struct Scratch {
    repo: PathBuf,
    dir: PathBuf,
    worktree: Option<PathBuf>,
}

static SCRATCH: Mutex<Option<Scratch>> = Mutex::new(None);
static INTERRUPTED: AtomicBool = AtomicBool::new(false);

pub(super) fn remove_worktree() {
    let taken = SCRATCH
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_mut()
        .and_then(|s| Some((s.repo.clone(), s.worktree.take()?)));
    let Some((repo, worktree)) = taken else {
        return;
    };
    let removed = git_command(&repo)
        .args(["worktree", "remove", "--force"])
        .arg(&worktree)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if !removed || worktree.exists() {
        let _ = fs::remove_dir_all(&worktree);
        git_ok(&repo, &["worktree", "prune"]);
    }
    if worktree.exists() {
        write_stderr(&format!(
            "warning: could not remove the temporary worktree {}; delete it and run `git worktree prune` in {}",
            worktree.display(),
            repo.display()
        ));
    }
}

fn remove_scratch() {
    remove_worktree();
    if let Some(scratch) = SCRATCH
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take()
    {
        let _ = fs::remove_dir_all(&scratch.dir);
    }
}

pub(super) struct ScratchGuard;

impl ScratchGuard {
    pub fn arm(repo: PathBuf, dir: PathBuf) -> Self {
        *SCRATCH.lock().unwrap_or_else(PoisonError::into_inner) = Some(Scratch {
            repo,
            dir,
            worktree: None,
        });
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            remove_scratch();
            previous(info);
        }));
        watch_signals();
        ScratchGuard
    }

    pub fn worktree_added(worktree: &Path) {
        if let Some(scratch) = SCRATCH
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_mut()
        {
            scratch.worktree = Some(worktree.to_path_buf());
        }
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        remove_scratch();
    }
}

#[cfg(unix)]
extern "C" fn on_signal(_signal: libc::c_int) {
    INTERRUPTED.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
#[allow(
    unsafe_code,
    reason = "POSIX signal(2) FFI registers an async-signal-safe interrupt flag"
)]
pub(super) fn watch_signals() {
    let handler = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
    for sig in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        // SAFETY: `on_signal` only stores to an `AtomicBool`, which is async-signal-safe.
        unsafe {
            libc::signal(sig, handler);
        }
    }
}

#[cfg(not(unix))]
pub(super) fn watch_signals() {}

pub(super) fn interrupted() -> anyhow::Result<()> {
    if INTERRUPTED.load(Ordering::SeqCst) {
        return Err(stop(
            130,
            "interrupted; the temporary worktree was removed.",
        ));
    }
    Ok(())
}
