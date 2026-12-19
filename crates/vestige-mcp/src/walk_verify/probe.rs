//! Single probe execution, process-group timeout management, and hash-chained probe session log.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::time::{Duration, Instant};

use anyhow::Context;
use serde_json::{Value, json};

use super::git::REPO_ENV;
use super::json::{Entry, ZERO_HASH, chain_hash};
use super::stats::{Stats, Wald};
use super::text::{head, last_line, now_stamp};

pub(super) const CANNOT_TEST: i64 = 125;
const MAX_SKIPS: u32 = 5;
const KEPT_OUTPUT: usize = 1 << 20;

pub(super) fn verdict_of(exit: i64) -> &'static str {
    match exit {
        0 => "good",
        CANNOT_TEST => "skip",
        _ => "bad",
    }
}

fn exit_of(verdict: &str) -> i64 {
    match verdict {
        "good" => 0,
        "bad" => 1,
        _ => CANNOT_TEST,
    }
}

pub(super) struct Session {
    path: PathBuf,
    pub entries: Vec<Entry>,
}

impl Session {
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            entries: Vec::new(),
        }
    }

    pub fn read(path: &Path) -> Vec<Entry> {
        let Ok(text) = fs::read_to_string(path) else {
            return Vec::new();
        };
        text.lines()
            .filter(|line| !line.trim().is_empty())
            .filter_map(|line| serde_json::from_str::<Entry>(line).ok())
            .collect()
    }

    pub fn cached(&self, commit: &str) -> Option<&Entry> {
        self.entries
            .iter()
            .find(|e| e.get("commit").and_then(Value::as_str) == Some(commit))
    }

    pub fn append(&mut self, mut entry: Entry) -> anyhow::Result<Entry> {
        let prev = self
            .entries
            .last()
            .and_then(|last| last.get("hash"))
            .and_then(Value::as_str)
            .unwrap_or(ZERO_HASH)
            .to_string();
        entry.insert("n".to_string(), json!(self.entries.len() + 1));
        entry.insert("prev".to_string(), json!(prev));
        entry.remove("hash");
        let hash = chain_hash(&prev, &entry);
        entry.insert("hash".to_string(), json!(hash));
        append_line(&self.path, &Value::Object(entry.clone()))
            .with_context(|| format!("cannot write the probe log {}", self.path.display()))?;
        self.entries.push(entry.clone());
        Ok(entry)
    }
}

pub(super) fn append_line(path: &Path, value: &Value) -> std::io::Result<()> {
    let mut line = serde_json::to_string(value).map_err(std::io::Error::other)?;
    line.push('\n');
    fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?
        .write_all(line.as_bytes())
}

pub(super) fn text_of<'a>(entry: &'a Entry, key: &str) -> &'a str {
    entry.get(key).and_then(Value::as_str).unwrap_or("")
}

pub(super) fn count_of(entry: &Entry, key: &str) -> u64 {
    entry.get(key).and_then(Value::as_u64).unwrap_or(0)
}

#[derive(Debug, Clone)]
pub(super) struct Test {
    pub oracle: PathBuf,
    pub worktree: PathBuf,
    pub timeout: Option<Duration>,
}

pub(super) struct TestRun {
    pub exit: i64,
    pub said: String,
    pub at: String,
}

#[cfg(unix)]
fn signal_of(status: ExitStatus) -> i64 {
    use std::os::unix::process::ExitStatusExt;
    i64::from(status.signal().unwrap_or(1))
}

#[cfg(not(unix))]
fn signal_of(_status: ExitStatus) -> i64 {
    1
}

fn exit_code(status: ExitStatus) -> i64 {
    status
        .code()
        .map_or_else(|| 128_i64.saturating_add(signal_of(status)), i64::from)
}

#[cfg(unix)]
fn own_group(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    command.process_group(0);
}

#[cfg(not(unix))]
fn own_group(_command: &mut Command) {}

#[cfg(unix)]
fn kill_group(child: &mut std::process::Child) {
    let pid = child.id();
    if pid > 1 {
        let _ = Command::new("kill")
            .args(["-s", "KILL", "--", &format!("-{pid}")])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
}

#[cfg(not(unix))]
fn kill_group(child: &mut std::process::Child) {
    let _ = Command::new("taskkill")
        .args(["/F", "/T", "/PID", &child.id().to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let _ = child.kill();
}

fn tail_reader(mut pipe: impl Read + Send + 'static) -> (Arc<Mutex<Vec<u8>>>, mpsc::Receiver<()>) {
    let kept = Arc::new(Mutex::new(Vec::new()));
    let writer = Arc::clone(&kept);
    let (done, ended) = mpsc::channel();
    std::thread::spawn(move || {
        let mut chunk = [0u8; 8192];
        while let Ok(read) = pipe.read(&mut chunk) {
            if read == 0 {
                break;
            }
            let Some(bytes) = chunk.get(..read) else {
                break;
            };
            let mut buffer = writer.lock().unwrap_or_else(PoisonError::into_inner);
            buffer.extend_from_slice(bytes);
            if buffer.len() > KEPT_OUTPUT {
                let extra = buffer.len() - KEPT_OUTPUT;
                buffer.drain(..extra);
            }
        }
        let _ = done.send(());
    });
    (kept, ended)
}

fn cannot_test(why: &str, at: String) -> TestRun {
    TestRun {
        exit: CANNOT_TEST,
        said: head(why, 160).to_string(),
        at,
    }
}

pub(super) fn run_test(test: &Test) -> anyhow::Result<TestRun> {
    let at = now_stamp();
    let mut command = Command::new(&test.oracle);
    command.current_dir(&test.worktree).stdin(Stdio::null());
    for name in REPO_ENV {
        command.env_remove(name);
    }
    own_group(&mut command);
    let (reader, writer) = std::io::pipe().context("cannot open a pipe for the test")?;
    let writer_err = writer
        .try_clone()
        .context("cannot duplicate the test output pipe")?;
    command
        .stdout(Stdio::from(writer))
        .stderr(Stdio::from(writer_err));

    let (mut child, output) = match retry_while_busy(|| command.spawn()) {
        Ok(child) => (child, reader),
        Err(err) => {
            return Ok(cannot_test(
                &format!("the test could not be started: {err}"),
                at,
            ));
        }
    };
    drop(command);
    let (kept, ended) = tail_reader(output);

    let started = Instant::now();
    let mut pause = Duration::from_millis(1);
    let mut timed_out = false;
    let status = loop {
        if let Some(status) = child.try_wait().context("cannot wait for the test")? {
            break status;
        }
        if super::git::interrupted().is_err() {
            kill_group(&mut child);
            let _ = child.wait();
            super::git::interrupted()?;
        }
        if test.timeout.is_some_and(|limit| started.elapsed() >= limit) {
            kill_group(&mut child);
            timed_out = true;
            break child.wait().context("cannot wait for the test")?;
        }
        std::thread::sleep(pause);
        pause = (pause * 2).min(Duration::from_millis(50));
    };
    super::git::interrupted()?;
    if timed_out {
        let limit = test.timeout.unwrap_or_default().as_secs();
        return Ok(cannot_test(
            &format!("timed out after {limit} seconds, counted as cannot test"),
            at,
        ));
    }

    let _ = ended.recv_timeout(Duration::from_secs(2));
    let output = std::mem::take(&mut *kept.lock().unwrap_or_else(PoisonError::into_inner));
    let mut last = last_line(&output);
    let exit = exit_code(status);
    // Unix signal terminations (`status.code().is_none()` -> `128 + sig`, or shell `128..=255`
    // such as SIGSEGV=139 / SIGABRT=134) MUST count as BAD/failure rather than `125` skip.
    if (128..=255).contains(&exit) || exit < 0 {
        let sig = if exit >= 128 { exit - 128 } else { -exit };
        if last.is_empty() {
            last = format!("terminated by signal {sig} (exit {exit})");
        }
    }
    Ok(TestRun {
        exit,
        said: last,
        at,
    })
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Mode<'a> {
    Once,
    Sequential(&'a Stats),
    Fixed(u64),
}

pub(super) struct Outcome {
    pub verdict: &'static str,
    pub exit: i64,
    pub said: String,
    pub at: String,
    pub counts: Option<(u64, u64)>,
}

impl Outcome {
    pub fn counted(verdict: &'static str, exit: i64, runs: u64, fails: u64, at: String) -> Self {
        Self {
            verdict,
            exit,
            said: format!("failed {fails} of {runs} runs"),
            at,
            counts: Some((runs, fails)),
        }
    }
}

pub(super) fn measure(test: &Test, mode: Mode<'_>) -> anyhow::Result<Outcome> {
    let at = now_stamp();
    let (limit, mut wald) = match mode {
        Mode::Once => {
            let run = run_test(test)?;
            return Ok(Outcome {
                verdict: verdict_of(run.exit),
                exit: run.exit,
                said: run.said,
                at: run.at,
                counts: None,
            });
        }
        Mode::Sequential(stats) => (stats.max_runs, Some(Wald::new(stats))),
        Mode::Fixed(runs) => (runs, None),
    };
    let (mut runs, mut fails, mut skips) = (0u64, 0u64, 0u32);
    let (mut last_failure, mut last_skip) = (String::new(), String::new());
    let mut decided = None;
    while runs < limit && skips < MAX_SKIPS {
        let run = run_test(test)?;
        let failed = match verdict_of(run.exit) {
            "skip" => {
                skips += 1;
                last_skip = run.said;
                continue;
            }
            v => v == "bad",
        };
        runs += 1;
        if failed {
            fails += 1;
            last_failure = run.said;
        }
        if let Some(wald) = wald.as_mut() {
            decided = wald.observe(failed);
            if decided.is_some() {
                break;
            }
        }
    }
    let verdict = match wald {
        Some(_) => decided.unwrap_or("skip"),
        None if fails > 0 => "bad",
        None => "good",
    };
    let mut said = format!("failed {fails} of {runs} runs");
    if !last_failure.is_empty() {
        said.push_str(", e.g. ");
        said.push_str(&last_failure);
    } else if runs == 0 && !last_skip.is_empty() {
        said.push_str(", ");
        said.push_str(&last_skip);
    }
    Ok(Outcome {
        verdict,
        exit: exit_of(verdict),
        said: head(&said, 160).to_string(),
        at,
        counts: Some((runs, fails)),
    })
}

pub(super) fn new_entry(
    commit: &str,
    subject: &str,
    outcome: &Outcome,
    oracle_sha256: &str,
    phase: &str,
) -> Entry {
    let mut entry = Entry::from_iter([
        ("commit".to_string(), json!(commit)),
        ("subject".to_string(), json!(head(subject, 120))),
        ("verdict".to_string(), json!(outcome.verdict)),
        ("exit".to_string(), json!(outcome.exit)),
        ("oracle_said".to_string(), json!(outcome.said)),
        ("oracle_sha256".to_string(), json!(oracle_sha256)),
        ("phase".to_string(), json!(phase)),
        ("at".to_string(), json!(outcome.at)),
    ]);
    if let Some((runs, fails)) = outcome.counts {
        entry.insert("runs".to_string(), json!(runs));
        entry.insert("fails".to_string(), json!(fails));
    }
    entry
}

pub(super) fn probe_text(entry: &Entry, on_commit: bool) -> String {
    let what = if on_commit {
        format!("Commit {}", head(text_of(entry, "commit"), 10))
    } else {
        text_of(entry, "commit").to_string()
    };
    format!(
        "Oracle probe: {what} ({}) tested {}. Repro script exit code {}, result: {}. Script sha256 {}, run at {}, phase {}. A tested result for this one state, not a claim about any other.",
        head(text_of(entry, "subject"), 100),
        text_of(entry, "verdict").to_uppercase(),
        entry.get("exit").and_then(Value::as_i64).unwrap_or(0),
        text_of(entry, "oracle_said"),
        head(text_of(entry, "oracle_sha256"), 16),
        text_of(entry, "at"),
        text_of(entry, "phase"),
    )
}

fn retry_while_busy<T>(mut spawn: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    const ETXTBSY: i32 = 26;
    let mut attempt = 0u64;
    loop {
        match spawn() {
            Err(err) if err.raw_os_error() == Some(ETXTBSY) && attempt < 5 => {
                attempt += 1;
                std::thread::sleep(Duration::from_millis(10 * attempt));
            }
            other => return other,
        }
    }
}
