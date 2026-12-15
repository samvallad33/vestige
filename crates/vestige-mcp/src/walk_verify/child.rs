//! Hidden `_prove` subcommand processes invoked by `git bisect run`.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Context;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::CHILD_COMMAND;
use super::git::{git_ok, git_out, git_test, subject_of, watch_signals};
use super::probe::{Mode, Session, Test, append_line, measure, new_entry, text_of};
use super::stats::Stats;
use super::text::write_stderr;

pub(super) const CHILD_FAILED: i32 = 255;
const _: () = assert!(CHILD_FAILED >= 128);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct ChildConfig {
    pub repo: PathBuf,
    pub worktree: PathBuf,
    pub oracle: PathBuf,
    pub oracle_sha256: String,
    pub timeout_seconds: Option<u64>,
    pub session: PathBuf,
    pub pending: PathBuf,
    pub stats: Option<StatsBits>,
    pub replay: Option<Replay>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct StatsBits {
    p0: u64,
    p1: u64,
    p1_point_estimate: u64,
    alpha: u64,
    beta: u64,
    max_runs: u64,
}

impl From<Stats> for StatsBits {
    fn from(stats: Stats) -> Self {
        Self {
            p0: stats.p0.to_bits(),
            p1: stats.p1.to_bits(),
            p1_point_estimate: stats.p1_point_estimate.to_bits(),
            alpha: stats.alpha.to_bits(),
            beta: stats.beta.to_bits(),
            max_runs: stats.max_runs,
        }
    }
}

impl From<StatsBits> for Stats {
    fn from(bits: StatsBits) -> Self {
        Self {
            p0: f64::from_bits(bits.p0),
            p1: f64::from_bits(bits.p1),
            p1_point_estimate: f64::from_bits(bits.p1_point_estimate),
            alpha: f64::from_bits(bits.alpha),
            beta: f64::from_bits(bits.beta),
            max_runs: bits.max_runs,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Replay {
    pub first_bad: String,
    pub counter: PathBuf,
}

impl ChildConfig {
    pub fn write(&self, path: &Path) -> anyhow::Result<()> {
        let text = serde_json::to_string(self).context("cannot write the run configuration")?;
        fs::write(path, text)
            .with_context(|| format!("cannot write the run configuration {}", path.display()))
    }

    fn read(path: &Path) -> anyhow::Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("cannot read the run configuration {}", path.display()))?;
        serde_json::from_str(&text)
            .with_context(|| format!("bad run configuration {}", path.display()))
    }

    fn test(&self) -> Test {
        Test {
            oracle: self.oracle.clone(),
            worktree: self.worktree.clone(),
            timeout: self.timeout_seconds.map(Duration::from_secs),
        }
    }
}

pub fn child(mode: &str, cfg: &Path) -> i32 {
    watch_signals();
    match std::panic::catch_unwind(|| {
        ChildConfig::read(cfg).and_then(|cfg| match mode {
            "probe" => child_probe(&cfg),
            "sim" => child_sim(&cfg),
            other => anyhow::bail!("unknown mode {other}"),
        })
    }) {
        Ok(Ok(code)) => code,
        Ok(Err(err)) => {
            write_stderr(&format!("vestige {CHILD_COMMAND} {mode} failed: {err:#}"));
            CHILD_FAILED
        }
        Err(_) => {
            write_stderr(&format!(
                "vestige {CHILD_COMMAND} {mode} failed: it panicked"
            ));
            CHILD_FAILED
        }
    }
}

fn code_of(verdict: &str) -> anyhow::Result<i32> {
    match verdict {
        "good" => Ok(0),
        "bad" => Ok(1),
        "skip" => Ok(125),
        other => anyhow::bail!("a recorded verdict reads {other:?}"),
    }
}

fn child_probe(cfg: &ChildConfig) -> anyhow::Result<i32> {
    let sha = git_out(&cfg.worktree, &["rev-parse", "HEAD"])?;
    if let Some(hit) = Session::read(&cfg.session)
        .iter()
        .find(|entry| text_of(entry, "commit") == sha)
    {
        let code = code_of(text_of(hit, "verdict"))?;
        append_line(
            &cfg.pending,
            &json!({"reused": hit.get("n"), "commit": sha}),
        )
        .context("cannot hand the reused verdict back")?;
        return Ok(code);
    }
    for line in fs::read_to_string(&cfg.pending).unwrap_or_default().lines() {
        if let Ok(record) = serde_json::from_str::<Value>(line)
            && let Some(entry) = record.get("entry").and_then(Value::as_object)
            && text_of(entry, "commit") == sha
        {
            return code_of(text_of(entry, "verdict"));
        }
    }

    let stats: Option<Stats> = cfg.stats.map(Stats::from);
    let mode = stats.as_ref().map_or(Mode::Once, Mode::Sequential);
    let outcome = measure(&cfg.test(), mode)?;
    git_ok(&cfg.worktree, &["reset", "-q", "--hard"]);
    let code = code_of(outcome.verdict)?;
    let entry = new_entry(
        &sha,
        &subject_of(&cfg.repo, &sha),
        &outcome,
        &cfg.oracle_sha256,
        "bisect",
    );
    append_line(&cfg.pending, &json!({"entry": entry})).context("cannot hand the result back")?;
    Ok(code)
}

fn child_sim(cfg: &ChildConfig) -> anyhow::Result<i32> {
    let replay = cfg
        .replay
        .as_ref()
        .context("the run configuration has no replay")?;
    fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&replay.counter)
        .and_then(|mut counter| counter.write_all(b"x"))
        .with_context(|| format!("cannot count in {}", replay.counter.display()))?;
    let bad = git_test(
        &cfg.worktree,
        &["merge-base", "--is-ancestor", &replay.first_bad, "HEAD"],
    )?;
    Ok(i32::from(bad))
}
