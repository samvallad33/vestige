//! Real `vestige prove`, end to end and offline, from the walk to the check.
//!
//! Every test builds a small git repository in which one commit breaks a
//! shell test, and a fresh Strata store that is filled only the way a user
//! fills one: `vestige ingest`, once per commit and once for the failure
//! report, with the files each one names as its tags. The edges the walk
//! follows are the ones ingest writes by itself when two memories record
//! the same file; no test writes an edge. Then the built binary runs
//! `vestige prove` and `vestige prove --check`. The flow re-invokes the
//! binary through `git bisect run`, so it can only be tested against the
//! real `vestige`.
#![allow(
    clippy::pedantic,
    clippy::redundant_clone,
    clippy::nonminimal_bool,
    clippy::large_stack_arrays,
    clippy::format_collect,
    clippy::format_push_string,
    clippy::unused_async,
    clippy::unused_self,
    clippy::used_underscore_binding,
    clippy::case_sensitive_file_extension_comparisons,
    clippy::map_unwrap_or,
    clippy::redundant_closure,
    clippy::manual_assert,
    clippy::unnecessary_debug_formatting,
    clippy::unreadable_literal,
    clippy::needless_continue,
    clippy::overly_complex_bool_expr,
    dead_code,
    reason = "integration test suite style allowances"
)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::print_stderr,
    clippy::needless_pass_by_value,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "integration test harness helpers panic on assertion failure"
)]
#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tempfile::TempDir;
use vestige_mcp::walk_verify::stats::{Stats, Wald};

#[path = "walk_verify_cli/walk_flaky.rs"]
mod walk_flaky;
#[path = "walk_verify_cli/walk_history.rs"]
mod walk_history;
#[path = "walk_verify_cli/walk_leads.rs"]
mod walk_leads;
#[path = "walk_verify_cli/walk_report.rs"]
mod walk_report;

struct Ran {
    ok: bool,
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

impl Ran {
    fn text(&self) -> String {
        format!("{}\n{}", self.stdout, self.stderr)
    }
}

/// Git that reads no user or system configuration, with a fixed identity
/// and commit date, so the fixture and the run are the same everywhere.
fn hermetic_git(command: &mut Command, date: &str) {
    command
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_AUTHOR_NAME", "Walk Verify")
        .env("GIT_AUTHOR_EMAIL", "walk-verify@example.com")
        .env("GIT_COMMITTER_NAME", "Walk Verify")
        .env("GIT_COMMITTER_EMAIL", "walk-verify@example.com")
        .env("GIT_AUTHOR_DATE", date)
        .env("GIT_COMMITTER_DATE", date)
        .env("LC_ALL", "C");
}

/// After every commit of the fixture.
const NOW: &str = "2026-02-01T12:00:00+00:00";

fn git(repo: &Path, date: &str, args: &[&str]) -> String {
    let mut command = Command::new("git");
    command.arg("-C").arg(repo).args(args);
    hermetic_git(&mut command, date);
    let output = command.output().expect("spawn git");
    assert!(
        output.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

/// The `vestige` under test, pointed at `data_dir` and nothing else.
fn vestige_command(binary: &Path, data_dir: &Path) -> Command {
    let mut command = Command::new(binary);
    command
        .arg("--data-dir")
        .arg(data_dir)
        .env("NO_COLOR", "1")
        .env("CLICOLOR", "0")
        .env_remove("FORCE_COLOR")
        // Belt and braces: the flag already names the store, and the
        // variable makes sure nothing can fall back to a real one.
        .env("VESTIGE_DATA_DIR", data_dir);
    hermetic_git(&mut command, NOW);
    command
}

fn ran(mut command: Command) -> Ran {
    let output = command.output().expect("spawn vestige");
    Ran {
        ok: output.status.success(),
        code: output.status.code(),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

fn vestige(data_dir: &Path, args: &[&str]) -> Ran {
    let mut command = vestige_command(Path::new(env!("CARGO_BIN_EXE_vestige")), data_dir);
    command.args(args);
    ran(command)
}

fn path_arg(path: &Path) -> &str {
    path.to_str().expect("utf-8 temp path")
}

/// `vestige ingest`, returning the new memory's id.
fn ingest(store: &Path, content: &str, tags: &str) -> String {
    let ran = vestige(
        store,
        &[
            "ingest",
            content,
            "--tags",
            tags,
            "--node-type",
            "event",
            "--source",
            "git-log",
        ],
    );
    assert!(ran.ok, "{}", ran.text());
    ran.stdout
        .lines()
        .find_map(|line| line.strip_prefix("Node ID: "))
        .unwrap_or_else(|| panic!("no node id in: {}", ran.text()))
        .trim()
        .to_string()
}

/// The tags of a memory about these files: each file's name and its stem,
/// the exact identities ingest joins two memories on.
fn file_tags(files: &[&str]) -> String {
    let mut tags: Vec<&str> = Vec::new();
    for file in files {
        let stem = file.rsplit_once('.').map_or(*file, |(stem, _)| stem);
        for tag in [*file, stem] {
            if !tags.contains(&tag) {
                tags.push(tag);
            }
        }
    }
    tags.join(",")
}

const README: &str = "# tinyproj\nA tiny calculator.\nStatus: stable\n";

/// `calc.sh`: a header, twelve filler lines, the sum. Its edit sites are
/// far enough apart to be separate hunks.
fn calc(header: &str, operator: &str, spelled: &[u32]) -> String {
    const WORDS: [&str; 13] = [
        "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve",
    ];
    let mut text = format!("#!/bin/sh\n# {header}\n# usage: sh calc.sh A B\na=\"$1\"\nb=\"$2\"\n");
    for n in 1..=12u32 {
        if spelled.contains(&n) {
            text.push_str(&format!("# filler {}\n", WORDS[n as usize]));
        } else {
            text.push_str(&format!("# filler {n}\n"));
        }
    }
    text.push_str(&format!("sum=$((a {operator} b))\necho \"$sum\"\n"));
    text
}

fn notes(count: usize) -> String {
    let mut text = String::from("notes\n");
    for n in 1..=count {
        text.push_str(&format!("note {n}\n"));
    }
    text
}

struct Fixture {
    dir: TempDir,
    repo: PathBuf,
    store: PathBuf,
    /// c0 (tagged v1) to c12 (tagged v2).
    commits: Vec<String>,
    failure: String,
}

/// The commit that breaks the test.
const BREAKING: usize = 5;

struct Plan {
    /// c7 rewrites the README line c5 changed, so reverting all of c5 on
    /// v2 conflicts.
    later_commit_conflicts: bool,
    /// c7 rewrites the very line c5 broke (and leaves it broken), so
    /// neither the whole commit nor that line can be undone on v2.
    later_commit_rewrites_the_line: bool,
    /// The commits that get a memory.
    remembered: Vec<usize>,
    /// The file the failure report names.
    failure_names: &'static str,
    /// Prefix of the temp directory everything lives in.
    dir_prefix: &'static str,
}

impl Default for Plan {
    fn default() -> Self {
        Self {
            later_commit_conflicts: false,
            later_commit_rewrites_the_line: false,
            remembered: (0..=12).collect(),
            failure_names: "calc.sh",
            dir_prefix: "walk-verify-",
        }
    }
}

/// Thirteen commits on `main`, v1 = c0 and v2 = c12, plus a tag `side` on a
/// branch that leaves `main` at c2.
///
/// c5 makes four changes (a new file, a README line and two hunks of
/// calc.sh) of which one, the second calc.sh hunk, turns the sum into a
/// difference. c3, c10 and c12 make harmless edits to calc.sh; c12 is
/// committed after the failure was reported.
///
/// The store gets one memory per remembered commit ("Commit <sha>: subject.
/// Touched: files", tagged with those files), one for a commit of some
/// other repository that also touched calc.sh, and last the failure report,
/// tagged with the file it names. A failure that names calc.sh is therefore
/// one recorded link from c0, c3, c5, c10 and c12, and two links from the
/// older commits that share a file with one of those.
fn fixture(plan: &Plan) -> Fixture {
    let dir = tempfile::Builder::new()
        .prefix(plan.dir_prefix)
        .tempdir()
        .expect("temp dir");
    let repo = dir.path().join("tinyproj");
    let store = dir.path().join("store");
    std::fs::create_dir_all(&repo).unwrap();
    let day = |n: u32| format!("2026-01-{n:02}T12:00:00+00:00");
    git(&repo, &day(1), &["init", "-q", "-b", "main"]);

    let write = |name: &str, text: &str| std::fs::write(repo.join(name), text).unwrap();
    let mut commits: Vec<String> = Vec::new();
    let mut touched: Vec<Vec<&str>> = Vec::new();
    let mut commit = |date: &str, subject: &str, files: &[&'static str]| {
        git(&repo, date, &["add", "-A"]);
        git(&repo, date, &["commit", "-q", "-m", subject]);
        commits.push(git(&repo, date, &["rev-parse", "HEAD"]));
        touched.push(files.to_vec());
    };
    let adds = "calc.sh adds two numbers";
    let integers = "calc.sh adds two integers";
    // How the broken line reads from c7 on.
    let late = if plan.later_commit_rewrites_the_line {
        "- 0 -"
    } else {
        "-"
    };

    write("calc.sh", &calc(adds, "+", &[]));
    write("README.md", README);
    write("notes.txt", &notes(0));
    commit(
        &day(1),
        "Add the calculator",
        &["calc.sh", "README.md", "notes.txt"],
    );
    git(&repo, &day(1), &["tag", "v1"]);

    write("notes.txt", &notes(1));
    commit(&day(2), "Take a note", &["notes.txt"]);
    write("README.md", &format!("{README}More docs.\n"));
    commit(&day(3), "Document more", &["README.md"]);
    write("calc.sh", &calc(adds, "+", &[6]));
    commit(&day(4), "Spell out a filler line", &["calc.sh"]);
    write("notes.txt", &notes(2));
    commit(&day(5), "Take a second note", &["notes.txt"]);

    write("calc.sh", &calc(integers, "-", &[6]));
    write(
        "README.md",
        "# tinyproj\nA tiny calculator.\nStatus: reworked\nMore docs.\n",
    );
    write("CHANGES.txt", "reworked the calculator\n");
    commit(
        &day(6),
        "Rework the calculator",
        &["calc.sh", "README.md", "CHANGES.txt"],
    );

    write("notes.txt", &notes(3));
    commit(&day(7), "Take a third note", &["notes.txt"]);
    if plan.later_commit_conflicts {
        write(
            "README.md",
            "# tinyproj\nA tiny calculator.\nStatus: reworked twice\nMore docs.\n",
        );
        commit(&day(8), "Update the status line", &["README.md"]);
    } else if plan.later_commit_rewrites_the_line {
        write("calc.sh", &calc(integers, late, &[6]));
        commit(&day(8), "Subtract nothing as well", &["calc.sh"]);
    } else {
        write("notes.txt", &notes(4));
        commit(&day(8), "Take a fourth note", &["notes.txt"]);
    }
    write("extra.txt", "extra\n");
    commit(&day(9), "Add an extra file", &["extra.txt"]);
    write("extra.txt", "extra\nmore\n");
    commit(&day(10), "Extend the extra file", &["extra.txt"]);
    write("notes.txt", &notes(5));
    write("calc.sh", &calc(integers, late, &[6, 9]));
    commit(
        &day(11),
        "Take a fifth note, spell out another filler",
        &["notes.txt", "calc.sh"],
    );
    write("notes.txt", &notes(6));
    commit(&day(12), "Take a sixth note", &["notes.txt"]);
    write("extra.txt", "extra\nmore\nand more\n");
    write("calc.sh", &calc(integers, late, &[3, 6, 9]));
    commit(
        &day(20),
        "Extend the extra file again, spell out a third filler",
        &["extra.txt", "calc.sh"],
    );
    git(&repo, &day(20), &["tag", "v2"]);
    assert_eq!(commits.len(), 13);

    // A branch that leaves main at c2: its tip passes the test and is not
    // an ancestor of v2.
    git(
        &repo,
        &day(4),
        &["checkout", "-q", "-b", "side-branch", &commits[2]],
    );
    std::fs::write(repo.join("side.txt"), "side\n").unwrap();
    git(&repo, &day(4), &["add", "-A"]);
    git(&repo, &day(4), &["commit", "-q", "-m", "A side note"]);
    git(&repo, &day(4), &["tag", "side"]);
    git(&repo, &day(4), &["checkout", "-q", "main"]);

    for &index in &plan.remembered {
        let sha = &commits[index];
        let subject = git(&repo, NOW, &["show", "-s", "--format=%s", sha]);
        ingest(
            &store,
            &format!(
                "Commit {}: {subject}. Touched: {}",
                &sha[..10],
                touched[index].join(" ")
            ),
            &file_tags(&touched[index]),
        );
    }
    ingest(
        &store,
        "Commit deadbeef99: a commit from some other repository. Touched: calc.sh",
        &file_tags(&["calc.sh"]),
    );
    let failure = ingest(
        &store,
        &format!(
            "Failure report: sh {} 2 3 prints -1 on v2, it printed 5 on v1",
            plan.failure_names
        ),
        &format!("failure,{}", file_tags(&[plan.failure_names])),
    );
    Fixture {
        dir,
        repo,
        store,
        commits,
        failure,
    }
}

impl Fixture {
    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    /// The arguments of a `prove` on v1..v2 that writes `report`.
    fn prove_args(&self, report: &Path) -> Vec<String> {
        [
            "prove",
            "--logged-write",
            &self.failure,
            "--repo",
            path_arg(&self.repo),
            "--good",
            "v1",
            "--bad",
            "v2",
            "--reported-at",
            REPORTED_AT,
            "--slug",
            "tinyproj",
            "--report",
            path_arg(report),
        ]
        .map(str::to_string)
        .to_vec()
    }

    /// `prove` on v1..v2 with the one-line test and `extra` arguments.
    fn prove(&self, report: &Path, extra: &[&str]) -> Ran {
        let mut args = self.prove_args(report);
        args.extend(["--test", TEST].map(str::to_string));
        args.extend(extra.iter().map(|arg| (*arg).to_string()));
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        vestige(&self.store, &args)
    }

    fn check(&self, report: &Path) -> Ran {
        vestige(&self.store, &["prove", "--check", path_arg(report)])
    }

    fn short(&self, index: usize) -> &str {
        &self.commits[index][..10]
    }

    /// One worktree: the user's own. Nothing of a run is left registered.
    fn assert_no_worktree_left(&self) {
        assert_eq!(
            git(&self.repo, NOW, &["worktree", "list"]).lines().count(),
            1
        );
        assert!(!self.repo.join(".git/BISECT_LOG").exists());
        assert!(!self.repo.join(".git/BISECT_START").exists());
    }
}

/// Passes while calc.sh adds, fails once it subtracts.
const TEST: &str = r#"out=$(sh calc.sh 2 3); echo "2+3=$out"; test "$out" = 5"#;

/// The failure was reported between c11 and c12.
const REPORTED_AT: &str = "2026-01-15T00:00:00Z";

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).expect("read report")).expect("report json")
}

/// `(rung, holds)` of each row of a report's verdict card.
fn rungs(report: &Value) -> Vec<(String, bool)> {
    report["verdict_card"]
        .as_array()
        .expect("a verdict card")
        .iter()
        .map(|rung| {
            (
                rung["rung"].as_str().unwrap().to_string(),
                rung["holds"] == true,
            )
        })
        .collect()
}

fn rung<'a>(report: &'a Value, name: &str) -> &'a Value {
    report["verdict_card"]
        .as_array()
        .expect("a verdict card")
        .iter()
        .find(|rung| rung["rung"] == name)
        .unwrap_or_else(|| panic!("no {name} rung"))
}

/// The probe on one commit.
fn probe_on<'a>(report: &'a Value, commit: &str) -> &'a Value {
    report["probes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|probe| probe["commit"] == commit)
        .unwrap_or_else(|| panic!("no run on {commit}"))
}

fn phases(report: &Value) -> Vec<&str> {
    report["probes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|probe| probe["phase"].as_str().unwrap())
        .collect()
}

/// One cause of `vestige causal-walk`: its rank, memory, depth, and the
/// commit its content line names.
#[derive(Debug, PartialEq)]
struct Cause {
    rank: u64,
    memory: String,
    depth: u64,
    sha: Option<String>,
}

/// The causes plain `vestige causal-walk --logged-write` prints, read from
/// its text the way a person reads it: `#3 mem-... depth 1`, then the line
/// with the memory's content.
fn walk_printed(store: &Path, failure: &str) -> Vec<Cause> {
    let ran = vestige(store, &["causal-walk", "--logged-write", failure]);
    assert!(ran.ok, "{}", ran.text());
    let mut causes = Vec::new();
    let mut lines = ran.stdout.lines();
    while let Some(line) = lines.next() {
        let Some(rest) = line.strip_prefix('#') else {
            continue;
        };
        let fields: Vec<&str> = rest.split_whitespace().collect();
        let [rank, memory, "depth", depth] = fields.as_slice() else {
            panic!("unexpected walk line: {line}");
        };
        let content = lines.next().unwrap_or_default().trim();
        let sha = content.strip_prefix("Commit ").map(|rest| {
            rest.chars()
                .take_while(char::is_ascii_hexdigit)
                .collect::<String>()
        });
        causes.push(Cause {
            rank: rank.parse().unwrap(),
            memory: (*memory).to_string(),
            depth: depth.parse().unwrap(),
            sha,
        });
    }
    assert!(
        !causes.is_empty(),
        "the walk printed no cause: {}",
        ran.text()
    );
    causes
}

/// Everything that identifies the state of the user's checkout.
fn checkout_state(repo: &Path) -> Vec<String> {
    vec![
        git(repo, NOW, &["rev-parse", "HEAD"]),
        git(repo, NOW, &["branch", "--show-current"]),
        git(repo, NOW, &["status", "--porcelain"]),
        git(repo, NOW, &["for-each-ref"]),
        git(repo, NOW, &["stash", "list"]),
        git(repo, NOW, &["diff"]),
        git(repo, NOW, &["diff", "--cached"]),
    ]
}

fn write_script(path: &Path, body: &str) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::write(path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}
