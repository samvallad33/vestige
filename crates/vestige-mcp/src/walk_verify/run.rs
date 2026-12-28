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

#[path = "run/admit.rs"]
mod admit;
#[path = "run/apply.rs"]
mod apply;
#[path = "run/bisect.rs"]
mod bisect;
#[path = "run/plan.rs"]
mod plan;
pub use plan::*;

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

impl Prover<'_> {}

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
