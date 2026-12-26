use super::{
    Arc, Context, DateTime, Duration, Entry, FixedOffset, Lead, MAX_FIXED_RUNS, Path, PathBuf,
    ProveArgs, Stop, Storage, Strength, Why, abspath, count_of, expand_user, file_name, fs,
    git_out, git_test, head, is_sha, prove_inner, resolve_commit, sha256_hex, stop, text_of, utf8,
    write_stdout,
};

pub(super) fn contradictions(
    repo: &Path,
    entries: &[Entry],
    first_bad: &str,
) -> anyhow::Result<Vec<String>> {
    let mut found = Vec::new();
    let ancestor =
        |older: &str, newer: &str| git_test(repo, &["merge-base", "--is-ancestor", older, newer]);
    for entry in entries {
        let commit = text_of(entry, "commit");
        if !is_sha(commit) || commit == first_bad {
            continue;
        }
        let (run, short) = (count_of(entry, "n"), head(commit, 10));
        match text_of(entry, "verdict") {
            "bad" if ancestor(commit, first_bad)? => found.push(format!(
                "run {run}: {short} tested BAD but comes before the named commit"
            )),
            "good" if ancestor(first_bad, commit)? => found.push(format!(
                "run {run}: {short} tested GOOD but contains the named commit"
            )),
            _ => {}
        }
    }
    Ok(found)
}

pub(super) fn tail(s: &str, n: usize) -> String {
    let count = s.chars().count();
    s.chars().skip(count.saturating_sub(n)).collect()
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Flaky {
    pub(super) alpha: f64,
    pub(super) max_runs: u64,
    pub(super) baseline_max: u64,
    pub(super) strength_runs: u64,
}

pub(super) struct Plan {
    pub(super) failure: String,
    pub(super) repo: PathBuf,
    pub(super) store: PathBuf,
    pub(super) out: PathBuf,
    pub(super) patch_out: PathBuf,
    pub(super) good_ref: String,
    pub(super) bad_ref: String,
    pub(super) good: String,
    pub(super) bad: String,
    pub(super) window: u64,
    pub(super) good_is_ancestor: bool,
    pub(super) reported_at: String,
    pub(super) reported: DateTime<FixedOffset>,
    pub(super) slug: String,
    pub(super) flaky: Option<Flaky>,
    pub(super) timeout: Option<Duration>,
    pub(super) also_hashed: Vec<(String, PathBuf, String)>,
}

pub(super) fn refuse<T>(message: impl Into<String>) -> anyhow::Result<T> {
    Err(stop(1, message))
}

pub(super) fn patch_path(out: &Path) -> anyhow::Result<PathBuf> {
    let text = utf8(out)?;
    Ok(PathBuf::from(match text.strip_suffix(".json") {
        Some(stem) => format!("{stem}.undo.patch"),
        None => format!("{text}.undo.patch"),
    }))
}

pub(super) fn sha256_of_file(path: &Path, what: &str) -> anyhow::Result<String> {
    match fs::read(path) {
        Ok(bytes) => Ok(sha256_hex(&bytes)),
        Err(err) => refuse(format!("cannot read {what} {}: {err}", path.display())),
    }
}

pub(super) fn flaky_settings(args: &ProveArgs) -> anyhow::Result<Option<Flaky>> {
    if !args.flaky {
        return Ok(None);
    }
    if !(args.alpha > 0.0 && args.alpha < 0.5) {
        return refuse(format!(
            "--alpha is the accepted chance of a wrong verdict on one commit: more than 0 and less than 0.5, not {}",
            args.alpha
        ));
    }
    if args.max_runs == 0 {
        return refuse("--max-runs must be at least 1");
    }
    for (flag, value) in [
        ("--baseline-max", args.baseline_max),
        ("--strength-runs", args.strength_runs),
    ] {
        if !(1..=MAX_FIXED_RUNS).contains(&value) {
            return refuse(format!(
                "{flag} must be from 1 to {MAX_FIXED_RUNS}, not {value}"
            ));
        }
    }
    Ok(Some(Flaky {
        alpha: args.alpha,
        max_runs: args.max_runs,
        baseline_max: args.baseline_max,
        strength_runs: args.strength_runs,
    }))
}

pub(super) fn plan(data_dir: &Path, args: &ProveArgs) -> anyhow::Result<Plan> {
    let (Some(failure), Some(repo), Some(good_ref), Some(bad_ref), Some(reported_at), Some(report)) = (
        args.logged_write.as_deref(),
        args.repo.as_deref(),
        args.good.as_deref(),
        args.bad.as_deref(),
        args.reported_at.as_deref(),
        args.report.as_deref(),
    ) else {
        anyhow::bail!(
            "prove needs --logged-write, --repo, --good, --bad, --reported-at and --report, or --check <report>"
        );
    };
    let slug = args.slug.trim();
    if slug.is_empty() || slug.contains(',') {
        return refuse(
            "--slug becomes one tag on every memory of the run: it cannot be empty or hold a comma",
        );
    }
    let Ok(reported) = DateTime::parse_from_rfc3339(reported_at) else {
        return refuse(format!(
            "--reported-at wants RFC 3339, like 2026-04-06T19:21:50Z, not {reported_at}"
        ));
    };
    let flaky = flaky_settings(args)?;

    let out = abspath(&expand_user(report))?;
    let patch_out = patch_path(&out)?;
    for path in [&out, &patch_out] {
        if path.exists() {
            return refuse(format!("refusing to overwrite {}", path.display()));
        }
    }
    if !out.parent().is_some_and(Path::is_dir) {
        return refuse(format!(
            "the directory for --report does not exist: {}",
            out.display()
        ));
    }

    let repo = abspath(&expand_user(repo))?;
    if !repo.is_dir() {
        return refuse(format!("--repo is not a directory: {}", repo.display()));
    }
    if let Err(err) = git_out(&repo, &["rev-parse", "--git-dir"]) {
        return refuse(format!(
            "--repo is not a git repository: {} ({err:#})",
            repo.display()
        ));
    }
    let (Some(good), Some(bad)) = (
        resolve_commit(&repo, good_ref),
        resolve_commit(&repo, bad_ref),
    ) else {
        return refuse("cannot resolve --good/--bad");
    };
    let window: u64 = git_out(&repo, &["rev-list", "--count", &format!("{good}..{bad}")])?
        .parse()
        .context("git rev-list --count did not print a number")?;
    if window == 0 {
        return refuse(format!(
            "there is no commit in {good_ref}..{bad_ref}: --bad must hold commits --good does not. Are the two the wrong way round?"
        ));
    }
    let good_is_ancestor = git_test(&repo, &["merge-base", "--is-ancestor", &good, &bad])?;

    let mut also_hashed: Vec<(String, PathBuf, String)> = Vec::new();
    for file in &args.also_hash {
        let path = abspath(&expand_user(file))?;
        let name = file_name(&path);
        if name.is_empty() || also_hashed.iter().any(|(known, _, _)| *known == name) {
            return refuse(format!(
                "--also-hash files are recorded by file name, and {} has none or one already given",
                path.display()
            ));
        }
        let sha256 = sha256_of_file(&path, "the --also-hash file")?;
        also_hashed.push((name, path, sha256));
    }
    also_hashed.sort();

    Ok(Plan {
        failure: failure.to_string(),
        repo,
        store: abspath(data_dir)?,
        out,
        patch_out,
        good_ref: good_ref.to_string(),
        bad_ref: bad_ref.to_string(),
        good,
        bad,
        window,
        good_is_ancestor,
        reported_at: reported_at.to_string(),
        reported,
        slug: slug.to_string(),
        flaky,
        timeout: (args.timeout > 0).then(|| Duration::from_secs(args.timeout)),
        also_hashed,
    })
}

pub(super) fn test_script(args: &ProveArgs, scratch: &Path) -> anyhow::Result<PathBuf> {
    if let Some(command) = &args.test {
        if command.trim().is_empty() {
            return refuse("--test is empty; give the one command that tests the bug");
        }
        let script = scratch.join("test-command.sh");
        fs::write(&script, format!("#!/bin/sh\n{command}\n"))
            .context("cannot write the test script")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&script, fs::Permissions::from_mode(0o755))
                .context("cannot make the test script executable")?;
        }
        return Ok(script);
    }
    let Some(script) = &args.oracle else {
        return refuse("give --test 'one command' or --oracle script");
    };
    let script = abspath(&expand_user(script))?;
    let Ok(meta) = fs::metadata(&script) else {
        return refuse(format!("there is no test script at {}", script.display()));
    };
    if !meta.is_file() {
        return refuse(format!(
            "the test script is not a file: {}",
            script.display()
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o111 == 0 {
            return refuse(format!(
                "the test script is not executable: {} (chmod +x it)",
                script.display()
            ));
        }
    }
    Ok(script)
}

pub(super) struct Tested {
    pub(super) boundary: Option<Lead>,
    pub(super) runs_before_bisect: usize,
    pub(super) first_bad: Option<String>,
    pub(super) parents: Vec<String>,
    pub(super) aborted: Option<String>,
    pub(super) plain_runs: Option<u64>,
    pub(super) why: Option<Why>,
    pub(super) strength: Option<Strength>,
}

pub fn prove(storage: &Arc<Storage>, data_dir: &Path, args: &ProveArgs) -> anyhow::Result<i32> {
    match prove_inner(storage, data_dir, args) {
        Ok(code) => Ok(code),
        Err(err) => match err.downcast::<Stop>() {
            Ok(stop) => {
                write_stdout(&stop.message);
                Ok(stop.code)
            }
            Err(err) => Err(err),
        },
    }
}
