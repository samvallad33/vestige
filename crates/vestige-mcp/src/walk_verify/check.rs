//! `vestige prove --check`: offline hash-chain, protocol, verdict-card, and undo-patch verification.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::Context;
use chrono::DateTime;
use serde_json::Value;

use super::git::{git_test, is_sha, parents_of};
use super::json::{ZERO_HASH, chain_hash, protocol_hash, sha256_hex};
use super::stats::{REPEATED_P, fisher_p};
use super::text::{Palette, abspath, head, py_display, write_stdout};

const MOST_RUNS: u64 = 100_000;

fn is_verdict(text: &str) -> bool {
    matches!(text, "good" | "bad" | "skip")
}

fn last_verdict_in_phase<'a>(probes: &'a [Value], phase: &str) -> Option<&'a str> {
    probes
        .iter()
        .rev()
        .find(|p| p.get("phase").and_then(Value::as_str) == Some(phase))
        .and_then(|p| p.get("verdict").and_then(Value::as_str))
}

fn backed(rung: &str, rep: &Value, probes: &[Value]) -> Option<bool> {
    match rung {
        "BOUNDARY" => {
            let first_bad = rep.get("first_bad_commit").and_then(Value::as_str)?;
            Some(probes.iter().any(|p| {
                p.get("commit").and_then(Value::as_str) == Some(first_bad)
                    && p.get("verdict").and_then(Value::as_str) == Some("bad")
            }))
        }
        "ISOLATED"
            if rep
                .get("why")
                .and_then(|w| w.get("changes_in_commit"))
                .and_then(Value::as_u64)
                == Some(1) =>
        {
            None
        }
        "ISOLATED" => Some(
            last_verdict_in_phase(probes, "without") == Some("good")
                && rep
                    .get("why")
                    .and_then(|w| w.get("search_complete"))
                    .and_then(Value::as_bool)
                    != Some(false),
        ),
        "REVERSED" => Some(last_verdict_in_phase(probes, "undo") == Some("good")),
        "REPEATED" => {
            let sides: Vec<(u64, u64)> = probes
                .iter()
                .filter(|p| p.get("phase").and_then(Value::as_str) == Some("strength"))
                .filter_map(|p| {
                    Some((
                        p.get("fails").and_then(Value::as_u64)?,
                        p.get("runs").and_then(Value::as_u64)?,
                    ))
                })
                .collect();
            match sides.as_slice() {
                [(_, n1), (_, n0)] if *n1 > MOST_RUNS || *n0 > MOST_RUNS => None,
                [(f1, n1), (f0, n0)] if f1 <= n1 && f0 <= n0 => {
                    let p = fisher_p(*f1, *n1, *f0, *n0);
                    (!p.is_nan()).then_some(p < REPEATED_P)
                }
                _ => Some(false),
            }
        }
        _ => None,
    }
}

fn not_after(first: &str, second: &str) -> bool {
    match (
        DateTime::parse_from_rfc3339(first),
        DateTime::parse_from_rfc3339(second),
    ) {
        (Ok(a), Ok(b)) => a <= b,
        _ => first <= second,
    }
}

pub fn check(report: &Path) -> anyhow::Result<i32> {
    let Palette { r, o, .. } = Palette::detect();
    let text =
        fs::read_to_string(report).with_context(|| format!("cannot read {}", report.display()))?;
    let rep: Value =
        serde_json::from_str(&text).with_context(|| format!("{} is not JSON", report.display()))?;
    let probes = rep
        .get("probes")
        .and_then(Value::as_array)
        .with_context(|| format!("{} has no probes", report.display()))?;

    let mut prev = ZERO_HASH.to_string();
    for probe in probes {
        let entry = probe.as_object();
        let want = entry.map(|e| chain_hash(&prev, e));
        let linked =
            entry.and_then(|e| e.get("prev")).and_then(Value::as_str) == Some(prev.as_str());
        let hashed = entry.and_then(|e| e.get("hash")).and_then(Value::as_str) == want.as_deref();
        let Some(want) = want.filter(|_| linked && hashed) else {
            write_stdout(&format!(
                "{r}probe {}: hash does not match. The report was changed after it was written.{o}",
                py_display(probe.get("n"))
            ));
            return Ok(1);
        };
        prev = want;
    }
    if rep.get("chain_head").and_then(Value::as_str) != Some(prev.as_str()) {
        write_stdout(&format!("{r}chain head does not match the last probe.{o}"));
        return Ok(1);
    }
    let verdicts: HashMap<&str, &str> = probes
        .iter()
        .filter_map(|p| {
            Some((
                p.get("commit").and_then(Value::as_str)?,
                p.get("verdict").and_then(Value::as_str)?,
            ))
        })
        .collect();
    write_stdout(&format!(
        "{} probes, hash chain intact, head {}",
        probes.len(),
        head(&prev, 16)
    ));

    let mut sound = true;
    let mut fail = |message: &str| {
        write_stdout(&format!("{r}{message}{o}"));
        sound = false;
    };
    if let Some(first_bad) = rep.get("first_bad_commit").and_then(Value::as_str) {
        let verdict = verdicts.get(first_bad).copied().unwrap_or("MISSING");
        write_stdout(&format!(
            "first bad commit {}: recorded verdict {verdict}",
            head(first_bad, 10)
        ));
        if verdict != "bad" {
            fail("the first bad commit is not recorded as bad by a probe.");
        }
        if !is_sha(first_bad) {
            fail("the first bad commit is not a full commit name.");
        }
        let parents = rep
            .get("repo")
            .and_then(Value::as_str)
            .map(Path::new)
            .filter(|repo| repo.is_dir() && is_sha(first_bad))
            .and_then(|repo| Some((repo, parents_of(repo, first_bad).ok()?)));
        match parents {
            Some((repo, parents)) => {
                for parent in &parents {
                    let verdict = verdicts.get(parent.as_str()).copied();
                    write_stdout(&format!(
                        "  its parent {}: recorded verdict {}",
                        head(parent, 10),
                        verdict.unwrap_or("not probed")
                    ));
                    match verdict {
                        Some("good") => {}
                        Some(_) => {
                            fail("a parent of the first bad commit is not recorded as good.");
                        }
                        None => {
                            let implied = verdicts.iter().find(|(commit, v)| {
                                **v == "good"
                                    && is_sha(commit)
                                    && git_test(
                                        repo,
                                        &["merge-base", "--is-ancestor", parent, commit],
                                    )
                                    .unwrap_or(false)
                            });
                            match implied {
                                Some((commit, _)) => write_stdout(&format!(
                                    "    it is an ancestor of {}, which is recorded good",
                                    head(commit, 10)
                                )),
                                None => fail(
                                    "a parent of the first bad commit has no good verdict behind it.",
                                ),
                            }
                        }
                    }
                }
            }
            None => write_stdout(&format!(
                "  its parent: not looked up, the repo {} with this commit is not on this machine",
                py_display(rep.get("repo"))
            )),
        }
    } else {
        write_stdout("this report names no first bad commit");
    }

    if let Some(protocol) = rep.get("protocol").and_then(Value::as_object) {
        let matches = protocol.get("sha256").and_then(Value::as_str)
            == Some(protocol_hash(protocol).as_str());
        let frozen_at = protocol
            .get("frozen_at")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let first_at = probes
            .first()
            .and_then(|p| p.get("at").and_then(Value::as_str))
            .unwrap_or_default();
        write_stdout(&format!(
            "protocol {}: {}, frozen {frozen_at}, first test {first_at}",
            py_display(protocol.get("memory")),
            if matches {
                "hash matches"
            } else {
                "HASH DOES NOT MATCH"
            }
        ));
        if !matches {
            fail("the protocol is not the one that was hashed.");
        }
        if !first_at.is_empty() && !not_after(frozen_at, first_at) {
            fail("the protocol was frozen after the first test had run.");
        }
        for (name, sha256) in protocol
            .get("also_hashed")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            write_stdout(&format!(
                "  also frozen: {name} sha256 {}",
                head(sha256.as_str().unwrap_or_default(), 16)
            ));
        }
    }

    let contradictions = rep.get("contradictions").and_then(Value::as_array);
    let listed_contradictions = contradictions.is_some_and(|lines| !lines.is_empty());
    for line in contradictions.into_iter().flatten() {
        write_stdout(&format!("  contradiction, {}", py_display(Some(line))));
    }
    let contradicted = rep
        .get("first_bad_commit")
        .and_then(Value::as_str)
        .filter(|fb| is_sha(fb))
        .zip(
            rep.get("repo")
                .and_then(Value::as_str)
                .map(Path::new)
                .filter(|r| r.is_dir()),
        )
        .map(|(first_bad, repo)| {
            let ancestor = |older: &str, newer: &str| {
                git_test(repo, &["merge-base", "--is-ancestor", older, newer]).unwrap_or(false)
            };
            probes
                .iter()
                .filter(|p| {
                    let commit = p.get("commit").and_then(Value::as_str).unwrap_or_default();
                    is_sha(commit)
                        && commit != first_bad
                        && match p.get("verdict").and_then(Value::as_str) {
                            Some("bad") => ancestor(commit, first_bad),
                            Some("good") => ancestor(first_bad, commit),
                            _ => false,
                        }
                })
                .count()
        });

    for rung in rep
        .get("verdict_card")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let name = py_display(rung.get("rung"));
        let holds = rung.get("holds").and_then(Value::as_bool) == Some(true);
        write_stdout(&format!(
            "  {name:<9} {}  {}",
            if holds { "yes" } else { "no " },
            py_display(rung.get("statement"))
        ));
        if holds && backed(&name, &rep, probes) == Some(false) {
            fail(&format!(
                "the card says {name} holds, but the recorded runs do not back it."
            ));
        }
        if holds && name == "CONFIRMED" {
            match contradicted {
                _ if listed_contradictions => fail(
                    "the card says CONFIRMED holds, but the report lists runs that contradict it.",
                ),
                Some(0) => {}
                Some(count) => fail(&format!(
                    "the card says CONFIRMED holds, but {count} recorded verdict(s) contradict the first bad commit."
                )),
                None => write_stdout(
                    "    CONFIRMED not rechecked: the report's repo is not on this machine to answer the ancestry",
                ),
            }
        }
    }

    if let Some(why) = rep.get("why").and_then(Value::as_object) {
        for change in why
            .get("minimal_failing_changes")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            write_stdout(&format!(
                "minimal failing change: {} line {}",
                py_display(change.get("file")),
                py_display(change.get("line"))
            ));
        }
        let without = why.get("commit_without_minimal").and_then(Value::as_str);
        let changes = why.get("changes_in_commit").and_then(Value::as_u64);
        match without {
            _ if changes == Some(1) => {
                write_stdout("the commit is a single change, covered by the parent run");
            }
            None if changes == Some(0) => write_stdout("the commit's changes were not searched"),
            Some(verdict) => write_stdout(&format!(
                "the commit without it: recorded verdict {verdict}"
            )),
            None => write_stdout("the commit without it: not tested"),
        }
        if let Some(verdict) = without.filter(|v| is_verdict(v))
            && last_verdict_in_phase(probes, "without") != Some(verdict)
        {
            fail("no recorded run gives that verdict for the commit without it.");
        }
        let bad_ref = py_display(rep.get("bad").and_then(|b| b.get("ref")));
        let undo = why.get("undo_on_bad").and_then(Value::as_str);
        match (undo, why.get("undo_how").and_then(Value::as_str)) {
            (Some(verdict), Some(how)) => {
                write_stdout(&format!(
                    "undo on {bad_ref} ({how}): recorded verdict {verdict}"
                ));
            }
            (Some("rewritten"), None) => {
                write_stdout(&format!(
                    "undo on {bad_ref}: none applies, later commits rewrote these lines"
                ));
            }
            (verdict, _) => write_stdout(&format!(
                "undo on {bad_ref}: recorded verdict {}",
                verdict.unwrap_or("None")
            )),
        }
        if let Some(verdict) = undo.filter(|v| is_verdict(v))
            && last_verdict_in_phase(probes, "undo") != Some(verdict)
        {
            fail("no recorded run gives that verdict for the undo.");
        }
        if let Some(patch) = why.get("undo_patch").and_then(Value::as_object) {
            let name = patch
                .get("file")
                .and_then(Value::as_str)
                .and_then(|f| Path::new(f).file_name())
                .map_or_default(|n| n.to_string_lossy().into_owned());
            let beside = abspath(report)?
                .parent()
                .map_or_default(|dir| dir.join(&name));
            match fs::read(&beside) {
                Ok(bytes) => {
                    let same = Some(sha256_hex(&bytes).as_str())
                        == patch.get("sha256").and_then(Value::as_str);
                    write_stdout(&format!(
                        "undo patch {name}: {}",
                        if same {
                            "sha256 matches the report"
                        } else {
                            "DOES NOT MATCH the report"
                        }
                    ));
                    if !same {
                        fail("the undo patch beside the report is not the one that was tested.");
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    write_stdout(&format!("undo patch {name}: MISSING beside the report"));
                    fail("the undo patch named by the report is missing beside the report.");
                }
                Err(err) => {
                    write_stdout(&format!("undo patch {name}: cannot be read ({err})"));
                    fail("the undo patch beside the report could not be checked.");
                }
            }
        }
    }
    let oracle = rep.get("oracle");
    write_stdout(&format!(
        "script sha256 {} ({})",
        head(
            oracle
                .and_then(|o| o.get("sha256"))
                .and_then(Value::as_str)
                .unwrap_or_default(),
            16
        ),
        py_display(oracle.and_then(|o| o.get("file")))
    ));
    Ok(i32::from(!sound))
}
