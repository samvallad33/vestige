use super::{
    BASELINE_BATCH, BASELINE_P, Bisected, BufRead, BufReader, CHILD_COMMAND, ChildFiles, Context,
    Entry, KEPT_TRANSCRIPT, Mode, Outcome, Palette, Path, Prover, Stats, Stdio, Value,
    first_bad_logged, first_bad_named, fisher_p, fs, git_command, git_ok, git_out, head,
    interrupted, measure, new_entry, now_stamp, py_display, run_test, stop, strip, subject_of,
    tail, verdict_of, write_stdout,
};

impl Prover<'_> {
    pub(super) fn probe_state(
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

    pub(super) fn flaky_baseline(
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

    pub(super) fn take_handed_back(
        &mut self,
        pending: &Path,
        taken: &mut usize,
    ) -> anyhow::Result<()> {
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

    pub(super) fn bisect_start(&self, good: &str, bad: &str) -> Result<(), String> {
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

    pub(super) fn bisect(
        &mut self,
        files: &ChildFiles,
        good: &str,
        bad: &str,
    ) -> anyhow::Result<Bisected> {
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

    pub(super) fn replay_plain_bisect(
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
}
