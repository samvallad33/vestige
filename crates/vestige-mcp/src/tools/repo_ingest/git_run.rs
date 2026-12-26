use super::{
    AnchorDraft, AnchorStatus, CodeAnchor, Command, Component, GIT_TIMEOUT, GitCommit, GitRun,
    HashMap, HashSet, MAX_ANCHORS_PER_COMMIT, MAX_ARG_LEN, MAX_GIT_OUTPUT, PARTIAL_CLONE_HINT,
    Path, Read, Stdio, capture_anchor, mpsc,
};

pub(super) fn run_git(root: &Path, args: &[String]) -> Result<GitRun, String> {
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

pub(super) fn check_top_of_work_tree(root: &Path) -> Result<(), String> {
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

pub(super) fn git_failure(stderr: &str) -> String {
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

pub(super) struct Captured {
    pub(super) anchors: Vec<CodeAnchor>,
    pub(super) not_in_checkout: usize,
    pub(super) outside_checkout: usize,
    pub(super) dropped_unverifiable: usize,
    pub(super) truncated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Presence {
    Present,
    Missing,
    Outside,
}

pub(super) fn capture_anchors(commit: &GitCommit, root: &Path, node_id: &str) -> Captured {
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

pub(super) fn presence_of(root: &Path, file: &str) -> Presence {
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

pub(super) fn trimmed(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|v| !v.is_empty())
}

pub(super) fn short(sha: &str) -> &str {
    sha.get(..12).unwrap_or(sha)
}

pub(super) fn check_label(name: &str, value: &str) -> Result<(), String> {
    if value.trim().is_empty() || value.len() > MAX_ARG_LEN || value.chars().any(char::is_control) {
        return Err(format!(
            "{name} must be a non-empty identifier of at most {MAX_ARG_LEN} visible characters"
        ));
    }
    Ok(())
}

pub(super) fn check_git_arg(name: &str, value: &str) -> Result<(), String> {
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
