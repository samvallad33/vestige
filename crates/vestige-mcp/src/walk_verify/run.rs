//! `vestige prove` execution pipeline: walk, time gate, frozen protocol, bisect, ddmin, report.

use std::cell::Cell;
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use chrono::{DateTime, FixedOffset};
use serde_json::{Map, Value, json};
use vestige_core::{IngestInput, SecretPolicy, Storage};

use super::card::{CardFacts, Rung, Side, Strength, Why, verdict_card};
use super::child::{ChildConfig, Replay};
use super::git::{
    PLAIN_DIFF, ScratchGuard, commit_field, first_bad_logged, first_bad_named, git_bytes,
    git_command, git_fed, git_ok, git_out, git_test, interrupted, is_sha, parents_of,
    remove_worktree, resolve_commit, subject_of,
};
use super::hunks::{Unit, ddmin, names_of, patch_of, split_hunks};
use super::json::{Entry, pretty_json, protocol_hash, sha256_hex};
use super::probe::{
    Mode, Outcome, Session, Test, count_of, measure, new_entry, probe_text, run_test, text_of,
    verdict_of,
};
use super::stats::{BASELINE_P, MAX_FIXED_RUNS, REPEATED_P, Stats, fisher_p};
use super::text::{
    Palette, Stop, abspath, expand_user, file_name, format_g, head, now_stamp, opt_display,
    py_display, stop, strip, utf8, write_stderr, write_stdout,
};
use super::{CHILD_COMMAND, ProveArgs};

const TOOL: &str = "vestige prove (walk-verify 8)";
const PROTOCOL_RULE: &str = "exit 0 good, 125 cannot test, any other code bad";
const READING: &str = "walk candidates are recorded links (leads). probes and first_bad_commit are tested results of this repro script. why.minimal_failing_changes is tested too: those changes alone, applied to the parent, fail it.";
const BASELINE_BATCH: u64 = 10;
const KEPT_TRANSCRIPT: usize = 8192;

#[derive(Debug, Clone)]
pub(super) struct Lead {
    pub rank: usize,
    pub memory: String,
    pub depth: u64,
    short: String,
    commit: Option<String>,
    pub held: bool,
}

fn parse_hex_sha_prefix(raw: &str) -> Option<String> {
    let lower = raw.trim_start();
    let sha: String = lower
        .chars()
        .map(|c| c.to_ascii_lowercase())
        .take_while(|c| c.is_ascii_digit() || ('a'..='f').contains(c))
        .collect();
    if !(7..=40).contains(&sha.len()) {
        return None;
    }
    match lower.get(sha.len()..).and_then(|tail| tail.chars().next()) {
        None | Some(':' | ' ' | '\n' | '\r' | ')' | ',' | '.') => Some(sha),
        _ => None,
    }
}

fn commit_named(content: &str) -> Option<String> {
    let trimmed = content.trim_start();
    if let Some(rest) = trimmed.strip_prefix("Commit ")
        && let Some(sha) = parse_hex_sha_prefix(rest)
    {
        return Some(sha);
    }
    if trimmed.starts_with("COMMIT RECEIPT") {
        for line in trimmed.lines() {
            if let Some(rest) = line.trim().strip_prefix("SHA:")
                && let Some(sha) = parse_hex_sha_prefix(rest)
            {
                return Some(sha);
            }
        }
    }
    for line in trimmed.lines() {
        if let Some(rest) = line.trim().strip_prefix("commit:")
            && let Some(sha) = parse_hex_sha_prefix(rest)
        {
            return Some(sha);
        }
    }
    None
}

fn commit_from_lead(lead: &Value) -> Option<String> {
    if let Some(content) = lead.get("content").and_then(Value::as_str)
        && let Some(sha) = commit_named(content)
    {
        return Some(sha);
    }
    if let Some(tags) = lead.get("tags").and_then(Value::as_array) {
        for tag in tags.iter().filter_map(Value::as_str) {
            if let Some(rest) = tag.trim().strip_prefix("commit:")
                && let Some(sha) = parse_hex_sha_prefix(rest)
            {
                return Some(sha);
            }
        }
    }
    None
}

fn leads_of(walk: &Value) -> Vec<Lead> {
    let causes = walk
        .get("causes")
        .and_then(Value::as_array)
        .map_or(&[] as &[Value], Vec::as_slice);
    let held = walk
        .get("not_followed")
        .and_then(|nf| nf.get("held"))
        .and_then(Value::as_array)
        .map_or(&[] as &[Value], Vec::as_slice);
    causes
        .iter()
        .map(|c| (c, "id", false))
        .chain(held.iter().map(|l| (l, "memory", true)))
        .enumerate()
        .filter_map(|(index, (lead, id_key, held))| {
            Some(Lead {
                rank: index + 1,
                memory: lead.get(id_key).and_then(Value::as_str)?.to_string(),
                depth: lead.get("depth").and_then(Value::as_u64).unwrap_or(0),
                short: commit_from_lead(lead)?,
                commit: None,
                held,
            })
        })
        .collect()
}

fn walk_from(storage: &Arc<Storage>, failure: &str) -> anyhow::Result<Value> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .context("cannot start the runtime for the walk")?;
    let walk = runtime
        .block_on(crate::tools::causal_walk::execute(
            storage,
            Some(json!({
                "scope": vestige_core::DEFAULT_MEMORY_SCOPE,
                "start_points": [{"kind": "logged_write", "node_id": failure}],
            })),
        ))
        .map_err(|err| stop(1, format!("The walk could not run from {failure}: {err}")))?;
    if let Some(refusal) = walk.get("needs_report").and_then(Value::as_object) {
        let detail = refusal
            .get("detail")
            .and_then(Value::as_str)
            .unwrap_or("it gave no reason");
        return Err(stop(
            1,
            format!(
                "The walk could not start from {failure}: {detail}. Check --logged-write and the data directory; nothing was tested."
            ),
        ));
    }
    Ok(walk)
}

fn remember(storage: &Storage, text: &str, tags: &[&str]) -> Result<String, String> {
    let input = IngestInput {
        content: text.to_string(),
        node_type: "event".to_string(),
        source: Some("walk-verify".to_string()),
        tags: tags.iter().map(|tag| (*tag).to_string()).collect(),
        ..Default::default()
    };
    let node = storage
        .ingest_with_secret_policy(input, SecretPolicy::Reject)
        .map_err(|err| err.to_string())?;
    if let Err(err) = crate::auto_connect::auto_connect_new_memory(
        storage,
        &node.id,
        vestige_core::DEFAULT_MEMORY_SCOPE,
        &node.content,
        &node.tags,
    ) {
        write_stderr(&format!("  (auto-connect skipped for {}: {err})", node.id));
    }
    Ok(node.id)
}

struct ChildFiles {
    cfg: PathBuf,
    pending: PathBuf,
    errors: PathBuf,
    counter: PathBuf,
}

struct Bisected {
    first_bad: Option<String>,
    aborted: Option<String>,
}

struct Cap {
    most: usize,
    spent: usize,
    reached: bool,
}

struct Prover<'a> {
    storage: &'a Storage,
    pal: Palette,
    repo: PathBuf,
    test: Test,
    oracle_sha256: String,
    slug: String,
    session: Session,
    stats: Option<Stats>,
    unsaved: usize,
}

impl Prover<'_> {
    fn admit(&mut self, mut entry: Entry, on_commit: bool) -> anyhow::Result<Entry> {
        let Palette { y, o, .. } = self.pal;
        let text = probe_text(&entry, on_commit);
        let verdict_tag = format!("probe-{}", text_of(&entry, "verdict"));
        let tags = ["oracle-probe", verdict_tag.as_str(), self.slug.as_str()];
        let memory = match remember(self.storage, &text, &tags) {
            Ok(id) => Value::String(id),
            Err(err) => {
                self.unsaved += 1;
                write_stdout(&format!(
                    "  {y}warning: this run could not be saved as a memory ({err}); it is still in the report{o}"
                ));
                Value::Null
            }
        };
        entry.insert("memory".to_string(), memory);
        self.session.append(entry)
    }

    fn print_tested(&self, entry: &Entry) {
        let Palette { b, d, o, .. } = self.pal;
        let verdict = text_of(entry, "verdict");
        write_stdout(&format!(
            "  {b}[tested]{o} {} {}{:<4}{o} {}  {d}-> {}{o}",
            head(text_of(entry, "commit"), 10),
            self.pal.verdict(verdict),
            verdict.to_uppercase(),
            text_of(entry, "oracle_said"),
            py_display(entry.get("memory")),
        ));
    }

    fn print_reused(&self, entry: &Entry) {
        let Palette { d, o, .. } = self.pal;
        let verdict = text_of(entry, "verdict");
        write_stdout(&format!(
            "  {d}[tested]{o} {} {}{:<4}{o} {d}reused probe {}{o}",
            head(text_of(entry, "commit"), 10),
            self.pal.verdict(verdict),
            verdict.to_uppercase(),
            py_display(entry.get("n")),
        ));
    }

    fn show(&self, what: &str, entry: &Entry) {
        let Palette { b, d, o, .. } = self.pal;
        let verdict = text_of(entry, "verdict");
        write_stdout(&format!(
            "  {b}[tested]{o} {what}: {}{:<4}{o} {}  {d}-> {}{o}",
            self.pal.verdict(verdict),
            verdict.to_uppercase(),
            text_of(entry, "oracle_said"),
            py_display(entry.get("memory")),
        ));
    }

    fn mode(&self) -> Mode<'_> {
        self.stats.as_ref().map_or(Mode::Once, Mode::Sequential)
    }

    fn checkout(&self, commit: &str) -> anyhow::Result<()> {
        let output = git_command(&self.test.worktree)
            .args(["checkout", "-q", "--detach", "-f", commit])
            .output()
            .context("cannot run git")?;
        if !output.status.success() {
            return Err(stop(
                2,
                format!(
                    "checkout of {} failed: {}",
                    head(commit, 10),
                    head(strip(&String::from_utf8_lossy(&output.stderr)), 200)
                ),
            ));
        }
        if self.test.worktree.join(".gitmodules").is_file() {
            git_ok(
                &self.test.worktree,
                &["submodule", "update", "--init", "--recursive", "--force"],
            );
        }
        Ok(())
    }

    fn probe(&mut self, sha: &str, phase: &str) -> anyhow::Result<Entry> {
        if let Some(hit) = self.session.cached(sha) {
            return Ok(hit.clone());
        }
        self.checkout(sha)?;
        let outcome = measure(&self.test, self.mode())?;
        let subject = subject_of(&self.repo, sha);
        let entry = new_entry(sha, &subject, &outcome, &self.oracle_sha256, phase);
        let entry = self.admit(entry, true)?;
        self.print_tested(&entry);
        Ok(entry)
    }

    fn probe_within(
        &mut self,
        cap: &mut Cap,
        sha: &str,
        phase: &str,
    ) -> anyhow::Result<Option<Entry>> {
        if self.session.cached(sha).is_none() {
            if cap.spent >= cap.most {
                cap.reached = true;
                return Ok(None);
            }
            cap.spent += 1;
        }
        self.probe(sha, phase).map(Some)
    }

    fn bisect_leads(&mut self, ordered: &[Lead], most: usize) -> anyhow::Result<Option<Lead>> {
        let Palette { d, g, y, o, .. } = self.pal;
        let mut depths: Vec<u64> = ordered.iter().map(|lead| lead.depth).collect();
        depths.sort_unstable();
        depths.dedup();
        let mut cap = Cap {
            most,
            spent: 0,
            reached: false,
        };
        let mut boundary = None;
        'tiers: for depth in &depths {
            let mut line_up: Vec<&Lead> =
                ordered.iter().filter(|lead| lead.depth <= *depth).collect();
            if depths.len() > 1 {
                write_stdout(&format!(
                    "  {d}leads within {depth} link{} of the report: {}{o}",
                    if *depth == 1 { "" } else { "s" },
                    line_up.len()
                ));
            }
            let (mut low, mut high) = (0usize, line_up.len());
            let mut earliest_bad: Option<&Lead> = None;
            while low < high {
                let slice_len = high - low;
                let weights: Vec<u64> = (low..high)
                    .map(|idx| {
                        super::biscepter::score_commit_prior_q16(
                            &super::biscepter::CommitRiskSignals {
                                age_from_bad: (line_up.len() - 1).saturating_sub(idx),
                                touches_failing_anchor: line_up
                                    .get(idx)
                                    .is_some_and(|lead| lead.depth <= 1),
                                ..Default::default()
                            },
                        )
                    })
                    .collect();
                let rel = super::biscepter::weighted_median_pivot(&weights)
                    .unwrap_or((slice_len - 1) / 2)
                    .min(slice_len - 1);
                let middle = low + rel;
                let Some(lead) = line_up.get(middle).copied() else {
                    break;
                };
                let commit = lead.commit.as_deref().unwrap_or_default();
                let Some(entry) = self.probe_within(&mut cap, commit, "candidate")? else {
                    break 'tiers;
                };
                match text_of(&entry, "verdict") {
                    "bad" => {
                        earliest_bad = Some(lead);
                        high = middle;
                    }
                    "good" => low = middle + 1,
                    _ => {
                        line_up.remove(middle);
                        high -= 1;
                    }
                }
            }
            let Some(lead) = earliest_bad else {
                continue;
            };
            let commit = lead.commit.as_deref().unwrap_or_default();
            let Some(parent) = parents_of(&self.repo, commit)?.into_iter().next() else {
                continue;
            };
            let Some(on_parent) = self.probe_within(&mut cap, &parent, "parent")? else {
                break 'tiers;
            };
            if text_of(&on_parent, "verdict") == "good" {
                write_stdout(&format!(
                    "  {g}{} fails and its parent passes.{o}",
                    lead.short
                ));
                boundary = Some(lead.clone());
                break 'tiers;
            }
        }
        if cap.reached {
            write_stdout(&format!(
                "  {y}the cap of {most} test runs on leads is reached; the full git bisect takes over{o}"
            ));
        } else if boundary.is_none() {
            write_stdout(&format!(
                "  {y}The first bad commit is not among the leads; the full git bisect takes over.{o}"
            ));
        }
        Ok(boundary)
    }

    fn probe_state(
        &mut self,
        label: &str,
        subject: &str,
        phase: &str,
        fixed: Option<u64>,
    ) -> anyhow::Result<Entry> {
        let mode = fixed.map_or_else(|| self.mode(), Mode::Fixed);
        let outcome = measure(&self.test, mode)?;
        let entry = new_entry(label, subject, &outcome, &self.oracle_sha256, phase);
        self.admit(entry, false)
    }

    fn flaky_baseline(
        &mut self,
        good: (&str, &str),
        bad: (&str, &str),
        baseline_max: u64,
        alpha: f64,
        max_runs: u64,
    ) -> anyhow::Result<f64> {
        let Palette { b, d, r, o, .. } = self.pal;
        let started = now_stamp();
        let (mut on_bad, mut on_good) = ((0u64, 0u64), (0u64, 0u64));
        let mut p_value = 1.0;
        while on_bad.1 < baseline_max {
            for ((commit, name), counts) in [(bad, &mut on_bad), (good, &mut on_good)] {
                self.checkout(commit)?;
                let before = counts.1;
                for _ in 0..BASELINE_BATCH {
                    let run = run_test(&self.test)?;
                    match verdict_of(run.exit) {
                        "skip" => {}
                        verdict => {
                            counts.1 += 1;
                            counts.0 += u64::from(verdict == "bad");
                        }
                    }
                }
                if counts.1 == before {
                    return Err(stop(
                        1,
                        format!(
                            "{r}The test could not be run on {name}: {BASELINE_BATCH} runs in a row ended as cannot test (exit 125 or timed out), so nothing can be decided with it.{o}"
                        ),
                    ));
                }
            }
            p_value = fisher_p(on_bad.0, on_bad.1, on_good.0, on_good.1);
            if p_value < BASELINE_P {
                break;
            }
        }
        let decided = p_value < BASELINE_P;
        for ((commit, _), (fails, runs), end) in [(good, on_good, "good"), (bad, on_bad, "bad")] {
            let verdict = if decided { end } else { "skip" };
            let outcome = Outcome::counted(
                verdict,
                i64::from(end == "bad"),
                runs,
                fails,
                started.clone(),
            );
            let entry = new_entry(
                commit,
                &subject_of(&self.repo, commit),
                &outcome,
                &self.oracle_sha256,
                "baseline",
            );
            let entry = self.admit(entry, true)?;
            write_stdout(&format!(
                "  {b}[tested]{o} {} {}{:<4}{o} failed {fails} of {runs} runs  {d}-> {}{o}",
                head(commit, 10),
                self.pal.verdict(end),
                end.to_uppercase(),
                py_display(entry.get("memory")),
            ));
        }
        self.stats = Some(Stats::measured(on_good, on_bad, alpha, max_runs));
        Ok(p_value)
    }

    fn take_handed_back(&mut self, pending: &Path, taken: &mut usize) -> anyhow::Result<()> {
        let Ok(text) = fs::read_to_string(pending) else {
            return Ok(());
        };
        let complete = text
            .rfind('\n')
            .and_then(|end| text.get(..=end))
            .unwrap_or("");
        for line in complete.lines().skip(*taken) {
            *taken += 1;
            let Ok(record) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            if let Some(n) = record.get("reused").and_then(Value::as_u64) {
                if let Some(hit) = usize::try_from(n)
                    .ok()
                    .and_then(|n| n.checked_sub(1))
                    .and_then(|idx| self.session.entries.get(idx))
                    .cloned()
                {
                    self.print_reused(&hit);
                }
            } else if let Some(entry) = record.get("entry").and_then(Value::as_object) {
                let entry = self.admit(entry.clone(), true)?;
                self.print_tested(&entry);
            }
        }
        Ok(())
    }

    fn bisect_start(&self, good: &str, bad: &str) -> Result<(), String> {
        git_ok(&self.test.worktree, &["reset", "-q", "--hard"]);
        git_ok(&self.test.worktree, &["clean", "-fdq"]);
        let output = git_command(&self.test.worktree)
            .args(["bisect", "start", bad, good])
            .output()
            .map_err(|err| format!("cannot run git: {err}"))?;
        if output.status.success() {
            return Ok(());
        }
        git_ok(&self.test.worktree, &["bisect", "reset"]);
        Err(format!(
            "git bisect start failed: {}",
            head(strip(&String::from_utf8_lossy(&output.stderr)), 400)
        ))
    }

    fn bisect(&mut self, files: &ChildFiles, good: &str, bad: &str) -> anyhow::Result<Bisected> {
        let exe = std::env::current_exe().context("cannot find this executable")?;
        if let Err(why) = self.bisect_start(good, bad) {
            return Ok(Bisected {
                first_bad: None,
                aborted: Some(why),
            });
        }
        let errors = fs::File::create(&files.errors).context("cannot create the bisect log")?;
        let mut run = git_command(&self.test.worktree)
            .args(["bisect", "run"])
            .arg(&exe)
            .args([CHILD_COMMAND, "probe"])
            .arg(&files.cfg)
            .stdout(Stdio::piped())
            .stderr(Stdio::from(errors))
            .spawn()
            .context("cannot run git bisect")?;
        let mut transcript = String::new();
        let mut named = None;
        let mut taken = 0usize;
        let mut read = || -> anyhow::Result<()> {
            let Some(stdout) = run.stdout.take() else {
                return Ok(());
            };
            for line in BufReader::new(stdout).split(b'\n') {
                let line = String::from_utf8_lossy(&line?).into_owned();
                self.take_handed_back(&files.pending, &mut taken)?;
                if let Some(sha) = first_bad_named(&line) {
                    named = Some(sha);
                }
                transcript.push_str(&line);
                transcript.push('\n');
                if transcript.len() > 2 * KEPT_TRANSCRIPT {
                    let cut = transcript.len() - KEPT_TRANSCRIPT;
                    let cut = (cut..transcript.len())
                        .find(|&at| transcript.is_char_boundary(at))
                        .unwrap_or(transcript.len());
                    transcript.drain(..cut);
                }
            }
            Ok(())
        };
        let outcome = read();
        if outcome.is_err() {
            let _ = run.kill();
        }
        let finished = run.wait();
        let outcome = outcome.and_then(|()| self.take_handed_back(&files.pending, &mut taken));
        let log = git_out(&self.test.worktree, &["bisect", "log"]).unwrap_or_default();
        git_ok(&self.test.worktree, &["bisect", "reset"]);
        outcome?;
        interrupted()?;
        let first_bad = first_bad_logged(&log).or(named);
        let aborted = first_bad.is_none().then(|| {
            let said = fs::read_to_string(&files.errors).unwrap_or_default();
            let how = match finished {
                Ok(status) => format!("git bisect run ended with {status}"),
                Err(err) => format!("git bisect run could not be waited for: {err}"),
            };
            format!(
                "{}\n{}\n{how}",
                tail(strip(&transcript), 600),
                tail(strip(&said), 400)
            )
        });
        Ok(Bisected { first_bad, aborted })
    }

    fn replay_plain_bisect(
        &mut self,
        files: &ChildFiles,
        good: &str,
        bad: &str,
        first_bad: &str,
    ) -> anyhow::Result<Option<u64>> {
        let Palette { y, o, .. } = self.pal;
        let exe = std::env::current_exe().context("cannot find this executable")?;
        let unreported = |why: &str| -> anyhow::Result<Option<u64>> {
            write_stdout(&format!(
                "  {y}The replay of plain git bisect did not finish, so the number of runs it needs is not reported: {why}{o}"
            ));
            Ok(None)
        };
        if files.counter.exists() {
            fs::remove_file(&files.counter).context("cannot reset the replay counter")?;
        }
        if let Err(why) = self.bisect_start(good, bad) {
            return unreported(&why);
        }
        let run = git_command(&self.test.worktree)
            .args(["bisect", "run"])
            .arg(&exe)
            .args([CHILD_COMMAND, "sim"])
            .arg(&files.cfg)
            .output();
        let log = git_out(&self.test.worktree, &["bisect", "log"]).unwrap_or_default();
        git_ok(&self.test.worktree, &["bisect", "reset"]);
        interrupted()?;
        let run = match run {
            Ok(run) => run,
            Err(err) => return unreported(&format!("cannot run git: {err}")),
        };
        let replayed = first_bad_logged(&log).or_else(|| {
            String::from_utf8_lossy(&run.stdout)
                .lines()
                .find_map(first_bad_named)
        });
        if replayed.as_deref() != Some(first_bad) {
            let said = String::from_utf8_lossy(&run.stderr);
            return unreported(&format!(
                "git bisect run ended with {}. {}",
                run.status,
                tail(strip(&said), 400)
            ));
        }
        Ok(fs::read(&files.counter)
            .ok()
            .map(|marks| u64::try_from(marks.len()).unwrap_or(u64::MAX)))
    }

    fn reset_to(&self, commit: &str) -> anyhow::Result<()> {
        let worktree = &self.test.worktree;
        git_ok(worktree, &["revert", "--abort"]);
        self.checkout(commit)?;
        git_out(worktree, &["reset", "-q", "--hard"])?;
        git_out(worktree, &["clean", "-fdq"])?;
        Ok(())
    }

    fn apply(&self, patch: &[u8], reverse: bool) -> anyhow::Result<bool> {
        for three_way in [false, true] {
            let mut args = vec!["apply", "--whitespace=nowarn", "--index"];
            if reverse {
                args.push("-R");
            }
            if three_way {
                args.push("--3way");
            }
            args.push("-");
            if git_fed(&self.test.worktree, &args, patch)? {
                return Ok(true);
            }
            git_out(&self.test.worktree, &["reset", "-q", "--hard"])?;
        }
        Ok(false)
    }

    fn staged_diff(&self) -> Option<Vec<u8>> {
        let mut args = PLAIN_DIFF.to_vec();
        args.extend(["--cached", "HEAD"]);
        git_bytes(&self.test.worktree, &args)
            .ok()
            .filter(|patch| !patch.is_empty())
    }

    fn explain(
        &mut self,
        bad: &str,
        first_bad: &str,
        parents: &[String],
        max_line_runs: u32,
        bad_name: &str,
    ) -> anyhow::Result<Why> {
        let Palette { d, o, .. } = self.pal;
        let short = head(first_bad, 10).to_string();
        let mut why = Why::default();
        match parents.first() {
            None => {
                why.root = true;
                write_stdout(&format!(
                    "  {d}{short} is a root commit: it has no parent to apply its changes to, so the search inside it is skipped{o}"
                ));
            }
            Some(parent) => {
                if parents.len() > 1 {
                    write_stdout(&format!(
                        "  {d}{short} is a merge: its changes are read against its first parent {}{o}",
                        head(parent, 10)
                    ));
                }
                self.search_changes(parent, first_bad, max_line_runs, &mut why)?;
            }
        }
        self.undo(bad, first_bad, parents.len() > 1, bad_name, &mut why)?;
        self.reset_to(bad)?;
        Ok(why)
    }

    fn search_changes(
        &mut self,
        parent: &str,
        first_bad: &str,
        max_line_runs: u32,
        why: &mut Why,
    ) -> anyhow::Result<()> {
        let mut args = PLAIN_DIFF.to_vec();
        args.extend([parent, first_bad]);
        let units = split_hunks(&git_bytes(&self.repo, &args)?);
        let total = units.len();
        let pick = |indexes: &[usize]| -> Vec<&Unit> {
            indexes.iter().filter_map(|&i| units.get(i)).collect()
        };

        let budget = Cell::new(i64::from(max_line_runs));
        let mut cache: HashMap<Vec<usize>, bool> = HashMap::new();
        let mut failure: Option<anyhow::Error> = None;
        let all: Vec<usize> = (0..total).collect();
        let minimal = if total >= 2 {
            ddmin(all.clone(), &budget, |subset| {
                let mut key = subset.to_vec();
                key.sort_unstable();
                if let Some(&known) = cache.get(&key) {
                    return known;
                }
                let ordered = pick(&key);
                let mut test = || -> anyhow::Result<bool> {
                    self.reset_to(parent)?;
                    if !self.apply(&patch_of(&ordered), false)? {
                        return Ok(false);
                    }
                    budget.set(budget.get() - 1);
                    let label = format!(
                        "{} + {} of {total} changes",
                        head(parent, 10),
                        ordered.len()
                    );
                    let entry = self.probe_state(&label, &names_of(&ordered), "lines", None)?;
                    self.show(
                        &format!("parent + {:2} of {total} changes", ordered.len()),
                        &entry,
                    );
                    Ok(text_of(&entry, "verdict") == "bad")
                };
                match test() {
                    Ok(fails) => {
                        cache.insert(key, fails);
                        fails
                    }
                    Err(err) => {
                        failure.get_or_insert(err);
                        budget.set(0);
                        false
                    }
                }
            })
        } else {
            all.clone()
        };
        if let Some(err) = failure {
            return Err(err);
        }
        why.units = total;
        why.minimal = minimal
            .iter()
            .filter_map(|&i| units.get(i).cloned())
            .collect();
        why.complete = budget.get() > 0;

        let rest: Vec<usize> = all.into_iter().filter(|i| !minimal.contains(i)).collect();
        if !minimal.is_empty() && !rest.is_empty() {
            self.reset_to(parent)?;
            if self.apply(&patch_of(&pick(&rest)), false)? {
                let entry = self.probe_state(
                    &format!("{} + the other {} changes", head(parent, 10), rest.len()),
                    &format!("the commit without: {}", names_of(&pick(&minimal))),
                    "without",
                    None,
                )?;
                why.without = Some(text_of(&entry, "verdict").to_string());
                self.show(
                    &format!(
                        "parent + the other {} changes, without the {} found",
                        rest.len(),
                        minimal.len()
                    ),
                    &entry,
                );
            } else {
                why.without = Some("does not apply".to_string());
            }
        }
        Ok(())
    }

    fn undo(
        &mut self,
        bad: &str,
        first_bad: &str,
        is_merge: bool,
        bad_name: &str,
        why: &mut Why,
    ) -> anyhow::Result<()> {
        let Palette { d, o, .. } = self.pal;
        let short = head(first_bad, 10);
        self.reset_to(bad)?;
        let mut revert = vec!["revert", "--no-commit", "--no-edit"];
        if is_merge {
            revert.extend(["-m", "1"]);
        }
        revert.push(first_bad);
        if git_ok(&self.test.worktree, &revert) {
            why.undo_patch = self.staged_diff();
            let entry = self.probe_state(
                &format!("{} with {short} undone", head(bad, 10)),
                &format!("undo of the whole first bad commit on {bad_name}"),
                "undo",
                None,
            )?;
            why.revert = Some(text_of(&entry, "verdict").to_string());
            why.undo_how = Some("whole commit");
            self.show(&format!("{bad_name} with the whole commit undone"), &entry);
            return Ok(());
        }
        self.reset_to(bad)?;
        let found: Vec<&Unit> = why.minimal.iter().collect();
        if !found.is_empty() && self.apply(&patch_of(&found), true)? {
            why.undo_patch = self.staged_diff();
            let entry = self.probe_state(
                &format!(
                    "{} with {} found change(s) of {short} undone",
                    head(bad, 10),
                    found.len()
                ),
                &format!("undo of: {}", names_of(&found)),
                "undo",
                None,
            )?;
            why.revert = Some(text_of(&entry, "verdict").to_string());
            why.undo_how = Some("found lines only");
            write_stdout(&format!(
                "  {d}the whole commit no longer undoes cleanly on {bad_name} (later commits touched other parts of it), so only the lines found are undone{o}"
            ));
            self.show(&format!("{bad_name} with only those lines undone"), &entry);
        } else {
            why.revert = Some("rewritten".to_string());
            write_stdout(&format!(
                "  {d}later commits rewrote these exact lines, so they cannot be undone mechanically on {bad_name}{o}"
            ));
        }
        Ok(())
    }

    fn strength(&mut self, first_bad: &str, parent: &str, runs: u64) -> anyhow::Result<Strength> {
        let Palette { b, d, o, .. } = self.pal;
        let mut sides = Vec::with_capacity(2);
        for (name, commit) in [("with", first_bad), ("without", parent)] {
            self.checkout(commit)?;
            let entry = self.probe_state(
                &format!("{} x{runs}", head(commit, 10)),
                &format!("fixed-size run {name} the first bad commit"),
                "strength",
                Some(runs),
            )?;
            let side = Side {
                fails: count_of(&entry, "fails"),
                runs: count_of(&entry, "runs"),
                probe: count_of(&entry, "n"),
            };
            write_stdout(&format!(
                "  {b}[tested]{o} {name} the commit ({}): failed {b}{} of {}{o} runs  {d}-> {}{o}",
                head(commit, 10),
                side.fails,
                side.runs,
                py_display(entry.get("memory")),
            ));
            sides.push(side);
        }
        match sides.as_slice() {
            [with, without] => Ok(Strength::measured(*with, *without)),
            _ => anyhow::bail!("the strength runs did not give two sides"),
        }
    }
}

fn contradictions(repo: &Path, entries: &[Entry], first_bad: &str) -> anyhow::Result<Vec<String>> {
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

fn tail(s: &str, n: usize) -> String {
    let count = s.chars().count();
    s.chars().skip(count.saturating_sub(n)).collect()
}

#[derive(Debug, Clone, Copy)]
struct Flaky {
    alpha: f64,
    max_runs: u64,
    baseline_max: u64,
    strength_runs: u64,
}

struct Plan {
    failure: String,
    repo: PathBuf,
    store: PathBuf,
    out: PathBuf,
    patch_out: PathBuf,
    good_ref: String,
    bad_ref: String,
    good: String,
    bad: String,
    window: u64,
    good_is_ancestor: bool,
    reported_at: String,
    reported: DateTime<FixedOffset>,
    slug: String,
    flaky: Option<Flaky>,
    timeout: Option<Duration>,
    also_hashed: Vec<(String, PathBuf, String)>,
}

fn refuse<T>(message: impl Into<String>) -> anyhow::Result<T> {
    Err(stop(1, message))
}

fn patch_path(out: &Path) -> anyhow::Result<PathBuf> {
    let text = utf8(out)?;
    Ok(PathBuf::from(match text.strip_suffix(".json") {
        Some(stem) => format!("{stem}.undo.patch"),
        None => format!("{text}.undo.patch"),
    }))
}

fn sha256_of_file(path: &Path, what: &str) -> anyhow::Result<String> {
    match fs::read(path) {
        Ok(bytes) => Ok(sha256_hex(&bytes)),
        Err(err) => refuse(format!("cannot read {what} {}: {err}", path.display())),
    }
}

fn flaky_settings(args: &ProveArgs) -> anyhow::Result<Option<Flaky>> {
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

fn plan(data_dir: &Path, args: &ProveArgs) -> anyhow::Result<Plan> {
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

fn test_script(args: &ProveArgs, scratch: &Path) -> anyhow::Result<PathBuf> {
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

struct Tested {
    boundary: Option<Lead>,
    runs_before_bisect: usize,
    first_bad: Option<String>,
    parents: Vec<String>,
    aborted: Option<String>,
    plain_runs: Option<u64>,
    why: Option<Why>,
    strength: Option<Strength>,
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

fn prove_inner(storage: &Arc<Storage>, data_dir: &Path, args: &ProveArgs) -> anyhow::Result<i32> {
    let pal = Palette::detect();
    let Palette {
        b,
        d,
        c,
        g,
        r,
        y,
        o,
    } = pal;
    let plan = plan(data_dir, args)?;
    let Plan {
        failure,
        repo,
        good_ref,
        bad_ref,
        good,
        bad,
        window,
        ..
    } = &plan;

    let tmp = tempfile::Builder::new()
        .prefix("walk-verify-")
        .tempdir()
        .context("cannot create a temporary directory")?
        .keep();
    let scratch = ScratchGuard::arm(repo.clone(), tmp.clone());

    let oracle = test_script(args, &tmp)?;
    let oracle_sha256 = sha256_of_file(&oracle, "the test script")?;
    let worktree = tmp.join("checkout");
    let files = ChildFiles {
        cfg: tmp.join("cfg.json"),
        pending: tmp.join("handed-back.jsonl"),
        errors: tmp.join("bisect.stderr"),
        counter: tmp.join("sim.count"),
    };
    let session_path = tmp.join("probes.jsonl");
    let mut child_config = ChildConfig {
        repo: repo.clone(),
        worktree: worktree.clone(),
        oracle: oracle.clone(),
        oracle_sha256: oracle_sha256.clone(),
        timeout_seconds: plan.timeout.map(|limit| limit.as_secs()),
        session: session_path.clone(),
        pending: files.pending.clone(),
        stats: None,
        replay: None,
    };
    child_config.write(&files.cfg)?;

    write_stdout(&format!(
        "\n{b}Step 1. The walk proposes{o}  {d}$ vestige causal-walk --logged-write {failure}{o}"
    ));
    let walk = walk_from(storage, failure)?;
    let mut leads = leads_of(&walk);
    let held_count = leads.iter().filter(|lead| lead.held).count();
    write_stdout(&format!(
        "  {window} commits between {good_ref} and {bad_ref}. The walk reaches {} of them over recorded links{}.",
        leads.len() - held_count,
        if held_count == 0 {
            String::new()
        } else {
            format!(" and holds {held_count} more one touched edge beyond those, unfollowed")
        }
    ));
    if leads.is_empty()
        && let Some(reason) = walk.get("emptyBecause").and_then(Value::as_str)
    {
        write_stdout(&format!("  {d}{reason}{o}"));
    }
    if !plan.good_is_ancestor {
        write_stdout(&format!(
            "  {d}{good_ref} is not an ancestor of {bad_ref}: git bisect tests their merge base first, and stops if the test already fails there{o}"
        ));
    }

    let mut kept: Vec<Lead> = Vec::new();
    let mut dropped: Vec<(Lead, String)> = Vec::new();
    for lead in &mut leads {
        let Some(full) = resolve_commit(repo, &lead.short) else {
            dropped.push((lead.clone(), "not a commit in this repo".to_string()));
            continue;
        };
        lead.commit = Some(full.clone());
        let when = commit_field(repo, &full, "%cI")?;
        let Ok(committed) = DateTime::parse_from_rfc3339(&when) else {
            dropped.push((
                lead.clone(),
                "its commit date could not be read".to_string(),
            ));
            continue;
        };
        if committed > plan.reported {
            dropped.push((
                lead.clone(),
                format!("committed {}, after the report", head(&when, 10)),
            ));
            continue;
        }
        let in_bad = git_test(repo, &["merge-base", "--is-ancestor", &full, bad])?;
        let in_good = git_test(repo, &["merge-base", "--is-ancestor", &full, good])?;
        if !in_bad || in_good {
            dropped.push((lead.clone(), format!("outside {good_ref}..{bad_ref}")));
            continue;
        }
        kept.push(lead.clone());
    }
    write_stdout(&format!(
        "\n{b}Step 2. Time gate{o}  a cause cannot come after its effect"
    ));
    for (lead, reason) in &dropped {
        write_stdout(&format!("  {d}dropped {}: {reason}{o}", lead.short));
    }
    write_stdout(&format!(
        "  {} candidate(s) kept, {} dropped.",
        kept.len(),
        dropped.len()
    ));
    for lead in kept.iter().take(args.show) {
        let commit = lead.commit.as_deref().unwrap_or(&lead.short);
        write_stdout(&format!(
            "  {d}[{}]{o} #{} depth {}  {c}{} {}{o}",
            if lead.held {
                "held link"
            } else {
                "recorded link"
            },
            lead.rank,
            lead.depth,
            lead.short,
            head(&subject_of(repo, commit), 86)
        ));
    }
    if kept.len() > args.show {
        write_stdout(&format!("  {d}... and {} more{o}", kept.len() - args.show));
    }

    let order = git_out(
        repo,
        &[
            "rev-list",
            "--topo-order",
            "--reverse",
            &format!("{good}..{bad}"),
        ],
    )?;
    let position: HashMap<&str, usize> = order
        .split_whitespace()
        .enumerate()
        .map(|(index, sha)| (sha, index))
        .collect();

    let added = git_command(repo)
        .args(["worktree", "add", "-q", "--detach"])
        .arg(&worktree)
        .arg(bad)
        .output()
        .context("cannot run git")?;
    if !added.status.success() {
        return refuse(format!(
            "worktree failed: {}",
            strip(&String::from_utf8_lossy(&added.stderr))
        ));
    }
    ScratchGuard::worktree_added(&worktree);

    let kept_commits: Vec<&str> = kept
        .iter()
        .filter_map(|lead| lead.commit.as_deref())
        .collect();
    let also_hashed: Map<String, Value> = plan
        .also_hashed
        .iter()
        .map(|(name, _, sha256)| (name.clone(), json!(sha256)))
        .collect();
    let mut protocol = json!({
        "slug": plan.slug,
        "failure_memory": failure,
        "good": good,
        "bad": bad,
        "oracle_sha256": oracle_sha256,
        "rule": PROTOCOL_RULE,
        "candidates": kept_commits,
        "max_candidates": args.max_candidates,
        "max_line_runs": args.max_line_runs,
        "also_hashed": also_hashed,
        "flaky": plan.flaky.map(|flaky| json!({
            "alpha": flaky.alpha,
            "max_runs_per_commit": flaky.max_runs,
            "baseline_max": flaky.baseline_max,
            "strength_runs": flaky.strength_runs,
        })),
        "frozen_at": now_stamp(),
    });
    let protocol_sha256 = protocol.as_object().map_or_default(protocol_hash);
    let protocol_text = format!(
        "Protocol ({}), frozen before any test run: failure {failure}, good {}, bad {}, repro script sha256 {}, rule: {PROTOCOL_RULE}. {} candidates in walk order: {}. Protocol sha256 {protocol_sha256}. Nothing in this protocol may change after the first test.",
        plan.slug,
        head(good, 10),
        head(bad, 10),
        head(&oracle_sha256, 16),
        kept.len(),
        kept_commits
            .iter()
            .map(|commit| head(commit, 10))
            .collect::<Vec<_>>()
            .join(" "),
    );
    let protocol_memory = match remember(
        storage.as_ref(),
        &protocol_text,
        &["oracle-protocol", plan.slug.as_str()],
    ) {
        Ok(id) => Some(id),
        Err(err) => {
            write_stdout(&format!(
                "\n  {y}warning: the protocol was not saved as a memory: {err}. Its sha256 is still written to the report.{o}"
            ));
            None
        }
    };
    write_stdout(&format!(
        "\n{b}Protocol frozen before any test{o}  the script, the two ends and the {} candidates are on record  {d}-> {}  sha256 {}{o}",
        kept.len(),
        opt_display(protocol_memory.as_deref()),
        head(&protocol_sha256, 16)
    ));
    if let Some(obj) = protocol.as_object_mut() {
        obj.insert("sha256".to_string(), json!(protocol_sha256));
        obj.insert("memory".to_string(), json!(protocol_memory));
    }

    let mut prover = Prover {
        storage: storage.as_ref(),
        pal,
        repo: repo.clone(),
        test: Test {
            oracle: oracle.clone(),
            worktree,
            timeout: plan.timeout,
        },
        oracle_sha256: oracle_sha256.clone(),
        slug: plan.slug.clone(),
        session: Session::new(session_path),
        stats: None,
        unsaved: 0,
    };

    let mut steps = || -> anyhow::Result<Option<Tested>> {
        write_stdout(&format!(
            "\n{b}Step 3. The repro script must tell the two ends apart{o}  {d}{}{o}",
            file_name(&oracle)
        ));
        if let Some(flaky) = plan.flaky {
            let p_value = prover.flaky_baseline(
                (good.as_str(), good_ref.as_str()),
                (bad.as_str(), bad_ref.as_str()),
                flaky.baseline_max,
                flaky.alpha,
                flaky.max_runs,
            )?;
            let beyond_chance = p_value < BASELINE_P;
            let separates = prover.stats.is_some_and(|stats| stats.separates());
            if beyond_chance && !separates {
                write_stdout(&format!(
                    "{r}The test fails on {good_ref} itself more than two times in three, too often to judge single commits against it, so nothing can be decided with this test.{o}"
                ));
                return Ok(None);
            }
            if !beyond_chance {
                write_stdout(&format!(
                    "{r}After {} runs on each end the failure rates are not clearly different (p = {}), so nothing can be decided with this test.{o}",
                    flaky.baseline_max,
                    format_g(p_value, 3)
                ));
                return Ok(None);
            }
            child_config.stats = prover.stats.map(Into::into);
            child_config.write(&files.cfg)?;
            write_stdout(&format!(
                "  {d}The two ends differ beyond chance (p = {}). Each commit is now tested repeatedly until the evidence is decisive at {}.{o}",
                format_g(p_value, 2),
                format_g(flaky.alpha, 6)
            ));
        } else {
            let on_good = prover.probe(good, "baseline")?;
            let on_bad = prover.probe(bad, "baseline")?;
            if text_of(&on_good, "verdict") != "good" || text_of(&on_bad, "verdict") != "bad" {
                write_stdout(&format!(
                    "{r}The script does not pass on {good_ref} and fail on {bad_ref}, so nothing can be decided with it.{o}"
                ));
                return Ok(None);
            }
        }

        write_stdout(&format!(
            "\n{b}Step 4. Bisect the leads, closest links first, then test the parent{o}"
        ));
        let mut ordered: Vec<(usize, Lead)> = kept
            .iter()
            .filter_map(|lead| Some((*position.get(lead.commit.as_deref()?)?, lead.clone())))
            .collect();
        ordered.sort_by_key(|(at, _)| *at);
        let ordered: Vec<Lead> = ordered.into_iter().map(|(_, lead)| lead).collect();
        let boundary = prover.bisect_leads(&ordered, args.max_candidates)?;
        let runs_before_bisect = prover.session.entries.len();

        write_stdout(&format!(
            "\n{b}Step 5. Confirm with stock git bisect over all {window} commits{o}  {d}$ git bisect run{o}"
        ));
        let Bisected { first_bad, aborted } = prover.bisect(&files, good, bad)?;
        let mut tested = Tested {
            boundary,
            runs_before_bisect,
            first_bad: None,
            parents: Vec::new(),
            aborted,
            plain_runs: None,
            why: None,
            strength: None,
        };
        let Some(first_bad) = first_bad else {
            return Ok(Some(tested));
        };
        tested.parents = parents_of(repo, &first_bad)?;
        child_config.replay = Some(Replay {
            first_bad: first_bad.clone(),
            counter: files.counter.clone(),
        });
        child_config.write(&files.cfg)?;
        tested.plain_runs = prover.replay_plain_bisect(&files, good, bad, &first_bad)?;
        if !args.no_why {
            write_stdout(&format!(
                "\n{b}Step 6. Why: find the lines, test the commit without them, undo them on the broken version{o}"
            ));
            tested.why = Some(prover.explain(
                bad,
                &first_bad,
                &tested.parents,
                args.max_line_runs,
                bad_ref,
            )?);
        }
        if let Some(flaky) = plan.flaky {
            let runs = flaky.strength_runs;
            write_stdout(&format!(
                "\n{b}Step 7. How strong: {runs} runs with the commit, {runs} runs without{o}"
            ));
            match tested.parents.first() {
                Some(parent) => {
                    tested.strength = Some(prover.strength(&first_bad, parent, runs)?);
                }
                None => write_stdout(&format!(
                    "  {d}{} is a root commit: there is no version without it to compare against{o}",
                    head(&first_bad, 10)
                )),
            }
        }
        tested.first_bad = Some(first_bad);
        Ok(Some(tested))
    };
    let tested = steps();
    remove_worktree();
    let Some(tested) = tested? else {
        return Ok(1);
    };
    let entries = prover.session.entries.clone();
    let unsaved = prover.unsaved;
    let stats = prover.stats;
    let Tested {
        boundary,
        runs_before_bisect,
        first_bad,
        parents,
        aborted,
        plain_runs,
        why,
        strength,
    } = tested;

    let mut frozen = vec![("the test script", oracle.clone(), oracle_sha256.clone())];
    frozen.extend(
        plan.also_hashed
            .iter()
            .map(|(_, path, sha256)| ("the --also-hash file", path.clone(), sha256.clone())),
    );
    for (what, path, sha256) in &frozen {
        if fs::read(path).ok().map(|bytes| sha256_hex(&bytes)).as_ref() != Some(sha256) {
            return refuse(format!(
                "{r}{what} {} changed while the run was in progress, so its runs are not runs of the frozen protocol. No report was written.{o}",
                path.display()
            ));
        }
    }

    write_stdout(&format!("\n{b}Result{o}"));
    let mut subject = String::new();
    if let Some(first_bad) = &first_bad {
        subject = subject_of(repo, first_bad);
        let when = commit_field(repo, first_bad, "%cs").unwrap_or_default();
        write_stdout(&format!(
            "  {b}[tested]{o} git bisect: {g}{}{o} is the first bad commit",
            head(first_bad, 10)
        ));
        write_stdout(&format!(
            "           {b}{}{o}  {d}({when}){o}",
            head(&subject, 100)
        ));
    } else {
        write_stdout(&format!(
            "  {r}git bisect did not name a first bad commit.{o} Its output:\n{}",
            aborted.as_deref().unwrap_or_default()
        ));
    }
    let contradictions = match &first_bad {
        Some(first_bad) => contradictions(repo, &entries, first_bad)?,
        None => Vec::new(),
    };
    for line in &contradictions {
        write_stdout(&format!("  {r}{line}{o}"));
    }
    if !contradictions.is_empty() {
        write_stdout(&format!(
            "  {r}The recorded verdicts contradict each other, so this commit is NOT confirmed. With an intermittent bug, rerun with a smaller --alpha.{o}"
        ));
    }
    let agree = boundary
        .as_ref()
        .is_some_and(|lead| first_bad.is_some() && lead.commit == first_bad);
    let reached = first_bad.as_ref().and_then(|first_bad| {
        leads
            .iter()
            .find(|lead| lead.commit.as_ref() == Some(first_bad))
    });
    if let Some(lead) = boundary.as_ref().filter(|_| agree) {
        write_stdout(&format!(
            "  The walk had this commit as lead #{} of {}. git bisect, run on its own, names the same commit.",
            lead.rank,
            leads.len()
        ));
    } else if let Some(lead) = reached {
        write_stdout(&format!(
            "  The walk reached this commit as lead #{} of {} (depth {}).",
            lead.rank,
            leads.len(),
            lead.depth
        ));
    } else if first_bad.is_some() {
        write_stdout(&format!(
            "  {y}The walk did not reach this commit. The tested result stands; the walk missed it.{o}"
        ));
    }
    let found_in = runs_before_bisect.saturating_sub(2);
    if agree && let Some(plain) = plain_runs.filter(|plain| *plain > 0) {
        let what = if plan.flaky.is_some() {
            format!("{found_in} commits tested")
        } else {
            format!("{found_in} test runs")
        };
        write_stdout(&format!(
            "  Found in {b}{what}{o} on the walk's {} leads. Plain git bisect needs {plain} on the same {window} commits {d}(replayed against the tested answer){o}.",
            kept.len()
        ));
    }
    if let Some(strength) = &strength {
        write_stdout(&format!(
            "  {b}[tested]{o} With this commit the test fails {b}{} of {}{o} times. Without it, {b}{} of {}{o}.",
            strength.with.fails, strength.with.runs, strength.without.fails, strength.without.runs
        ));
        if strength.fisher_p < REPEATED_P {
            write_stdout(&format!(
                "  {b}[tested]{o} Chance of that split if the commit made no difference: {b}{}{o}. Failure is at least {b}{:.1} times{o} more likely with it {d}(95% confidence, exact binomial bounds){o}.",
                format_g(strength.fisher_p, 2),
                strength.at_least_times.unwrap_or(0.0)
            ));
        } else {
            write_stdout(&format!(
                "  {r}[tested] That split could easily be chance (p = {}). The named commit did NOT hold up under repeated runs; do not rely on it.{o}",
                format_g(strength.fisher_p, 2)
            ));
        }
    }
    if let Some(why) = &why {
        let count = why.minimal.len();
        let that = if count == 1 {
            "that change"
        } else {
            "those changes"
        };
        if count > 0 && why.units > 1 {
            write_stdout(&format!(
                "  {b}[tested]{o} Of its {} changes, {b}{count} {} enough to cause it{o}{}:",
                why.units,
                if count == 1 { "is" } else { "are" },
                if why.complete {
                    ""
                } else {
                    " (run budget reached, may shrink further)"
                }
            ));
            for unit in &why.minimal {
                write_stdout(&format!("    {c}{} line {}{o}", unit.file, unit.start));
                for line in unit.added.iter().take(8) {
                    write_stdout(&format!("      {g}+ {}{o}", head(line, 110)));
                }
            }
        }
        match why.without.as_deref() {
            Some("good") => write_stdout(&format!(
                "  {b}[tested]{o} The rest of the commit, without {that}, passes."
            )),
            Some("bad") => write_stdout(&format!(
                "  {b}[tested]{o} The rest of the commit still fails without {that}, so more than one part of it carries the bug."
            )),
            _ => {}
        }
        match (why.revert.as_deref(), why.undo_how) {
            (Some("good"), Some("whole commit")) => write_stdout(&format!(
                "  {b}[tested]{o} Undo this one commit on {bad_ref} and the bug is gone."
            )),
            (Some("good"), _) => write_stdout(&format!(
                "  {b}[tested]{o} Undo just {that} on {bad_ref} and the bug is gone."
            )),
            (Some("bad"), _) => write_stdout(&format!(
                "  {b}[tested]{o} Undoing it on {bad_ref} does not fix it; something later also carries the bug."
            )),
            _ => {}
        }
    }
    let total_runs: u64 = entries
        .iter()
        .map(|entry| entry.get("runs").and_then(Value::as_u64).unwrap_or(1))
        .sum();
    if plan.flaky.is_some() {
        write_stdout(&format!(
            "  {d}{} results recorded from {total_runs} test runs, including the two ends, the git bisect confirmation and the line search.{o}",
            entries.len()
        ));
    } else {
        write_stdout(&format!(
            "  {d}{} runs recorded in total, including the two ends, the git bisect confirmation and the line search.{o}",
            entries.len()
        ));
    }

    let mut card: Vec<Rung> = Vec::new();
    if let Some(first_bad) = &first_bad {
        card = verdict_card(&CardFacts {
            entries: &entries,
            first_bad,
            parent: parents.first().map(String::as_str),
            lead: reached.map(|lead| (lead.rank, leads.len(), lead.memory.as_str(), lead.held)),
            window: *window,
            contradictions: contradictions.len(),
            bad_ref,
            why: why.as_ref(),
            strength: strength.as_ref(),
        });
        let newest_first = position.len() - position.get(first_bad.as_str()).copied().unwrap_or(0);
        let held = card.iter().filter(|rung| rung.holds).count();
        write_stdout(&format!(
            "\n{b}Verdict{o}  commit {g}{}{o}  {b}{held} of {} rungs hold{o}",
            head(first_bad, 10),
            card.len()
        ));
        for rung in &card {
            write_stdout(&format!(
                "  {}{:<9}{o} {}  {}  {d}{}{o}",
                if rung.holds { g } else { y },
                rung.name,
                if rung.holds { "yes" } else { "no " },
                rung.statement,
                rung.proof
            ));
        }
        write_stdout(&format!(
            "  {d}In plain git log order this is commit {newest_first} of {window}. Protocol {} was frozen before the first test.{o}",
            opt_display(protocol_memory.as_deref())
        ));
        write_stdout(&format!(
            "  {d}Not claimed: why the authors made the change, whether other inputs fail too, or what the right fix is.{o}"
        ));
    }

    let saved = entries.len() - unsaved.min(entries.len());
    let mut result_memory = None;
    let mut result_unsaved = false;
    if let Some(first_bad) = &first_bad {
        let walk_said = match reached {
            Some(lead) => format!("had reached this commit as lead #{}", lead.rank),
            None => "had not reached this commit".to_string(),
        };
        let lines_said = match &why {
            Some(why) => {
                let changes = why
                    .minimal
                    .iter()
                    .map(|unit| format!("{} line {}", unit.file, unit.start))
                    .collect::<Vec<_>>()
                    .join("; ");
                format!(
                    "Undo on the bad ref ({}) tested {}; the commit without the minimal changes tested {}. Minimal failing changes: {}.",
                    opt_display(why.undo_how),
                    opt_display(why.revert.as_deref()).to_uppercase(),
                    opt_display(why.without.as_deref()).to_uppercase(),
                    if changes.is_empty() {
                        "not narrowed"
                    } else {
                        &changes
                    }
                )
            }
            None => "Lines not searched.".to_string(),
        };
        let recorded = if unsaved == 0 {
            "each recorded as its own memory tagged oracle-probe".to_string()
        } else {
            format!("{saved} of them recorded as memories tagged oracle-probe")
        };
        let text = format!(
            "Tested result ({}): Commit {} ({}) is the first bad commit between {good_ref} and {bad_ref} according to git bisect run with repro script sha256 {}. {} probes, {recorded}. The causal walk from {failure} {walk_said}. This says which commit first makes the repro script fail. {lines_said}",
            plan.slug,
            head(first_bad, 10),
            head(&subject, 100),
            head(&oracle_sha256, 16),
            entries.len(),
        );
        match remember(
            storage.as_ref(),
            &text,
            &["oracle-result", plan.slug.as_str()],
        ) {
            Ok(id) => result_memory = Some(id),
            Err(err) => {
                result_unsaved = true;
                write_stdout(&format!(
                    "  {y}warning: the result was not saved as a memory: {err}{o}"
                ));
            }
        }
    }

    let mut why_report = Value::Null;
    let mut undo_patch: Option<&[u8]> = None;
    if let Some(why) = &why {
        why_report = json!({
            "undo_on_bad": why.revert,
            "undo_how": why.undo_how,
            "commit_without_minimal": why.without,
            "changes_in_commit": why.units,
            "search_complete": why.complete,
            "minimal_failing_changes": why.minimal.iter().map(|unit| json!({
                "file": unit.file,
                "line": unit.start,
                "added": unit.added,
            })).collect::<Vec<_>>(),
        });
        if let Some(patch) = why.undo_patch.as_deref()
            && why.revert.as_deref() == Some("good")
        {
            if let Some(obj) = why_report.as_object_mut() {
                obj.insert(
                    "undo_patch".to_string(),
                    json!({
                        "file": file_name(&plan.patch_out),
                        "applies_to": bad_ref,
                        "sha256": sha256_hex(patch),
                    }),
                );
            }
            undo_patch = Some(patch);
        }
    }
    let flaky_report = match plan.flaky {
        Some(_) => json!({
            "stats": stats.map(|s| json!({
                "p0": s.p0,
                "p1": s.p1,
                "p1_point_estimate": s.p1_point_estimate,
                "alpha": s.alpha,
                "beta": s.beta,
                "max_runs": s.max_runs,
            })),
            "strength": strength.as_ref().map(Strength::json),
            "test_runs_total": total_runs,
        }),
        None => Value::Null,
    };
    let report = json!({
        "tool": TOOL,
        "slug": plan.slug,
        "repo": utf8(repo)?,
        "good": {"ref": good_ref, "commit": good},
        "bad": {"ref": bad_ref, "commit": bad},
        "window_commits": window,
        "failure_memory": failure,
        "reported_at": plan.reported_at,
        "store": utf8(&plan.store)?,
        "oracle": {"file": file_name(&oracle), "sha256": oracle_sha256},
        "walk": {
            "reached": leads.len(),
            "kept": kept.len(),
            "dropped": dropped.iter().map(|(lead, reason)| json!({"commit": lead.short, "why": reason})).collect::<Vec<_>>(),
            "candidates": kept.iter().map(|lead| json!({
                "rank": lead.rank,
                "depth": lead.depth,
                "commit": lead.commit,
                "memory": lead.memory,
                "held": lead.held,
            })).collect::<Vec<_>>(),
        },
        "flaky": flaky_report,
        "contradictions": contradictions,
        "protocol": protocol,
        "verdict_card": card.iter().map(Rung::json).collect::<Vec<_>>(),
        "probes": entries,
        "first_bad_commit": first_bad,
        "walk_lead_rank": reached.map(|lead| lead.rank),
        "plain_bisect_runs_replayed": plain_runs,
        "found_in_runs": found_in,
        "why": why_report,
        "why_skipped": why.is_none(),
        "result_memory": result_memory,
        "chain_head": entries.last().map(|entry| text_of(entry, "hash")),
        "reading": READING,
    });
    write_new(&plan.out, pretty_json(&report).as_bytes())?;
    if let Some(patch) = undo_patch {
        if let Err(err) = write_new(&plan.patch_out, patch) {
            let _ = fs::remove_file(&plan.out);
            return Err(err);
        }
        write_stdout(&format!(
            "  The undo that was tested, as a patch on {bad_ref}: {b}{}{o}",
            plan.patch_out.display()
        ));
    }
    let memories = if unsaved == 0 {
        "Every run is a memory in the store".to_string()
    } else {
        format!(
            "{saved} of {} runs were saved as memories in the store",
            entries.len()
        )
    };
    let result = match (&result_memory, result_unsaved) {
        (Some(id), _) => format!(", result {id}"),
        (None, true) => ", the result was not".to_string(),
        (None, false) => String::new(),
    };
    write_stdout(&format!(
        "\n  {memories}{result}. Report: {b}{}{o}",
        plan.out.display()
    ));
    write_stdout(&format!(
        "  {d}Anyone can re-check the report offline: vestige prove --check {}{o}\n",
        file_name(&plan.out)
    ));
    drop(scratch);
    Ok(i32::from(first_bad.is_none()))
}

fn write_new(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    let mut file = match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
    {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            return refuse(format!(
                "refusing to overwrite {}, which appeared while the run was in progress",
                path.display()
            ));
        }
        Err(err) => {
            return Err(err).with_context(|| format!("cannot write {}", path.display()));
        }
    };
    file.write_all(bytes)
        .with_context(|| format!("cannot write {}", path.display()))
}
