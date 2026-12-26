use super::{
    Cap, Context, Entry, Lead, Mode, Palette, Prover, Value, git_command, git_ok, head, measure,
    new_entry, parents_of, probe_text, py_display, remember, stop, strip, subject_of, text_of,
    write_stdout,
};

impl Prover<'_> {
    pub(super) fn admit(&mut self, mut entry: Entry, on_commit: bool) -> anyhow::Result<Entry> {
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

    pub(super) fn print_tested(&self, entry: &Entry) {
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

    pub(super) fn print_reused(&self, entry: &Entry) {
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

    pub(super) fn show(&self, what: &str, entry: &Entry) {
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

    pub(super) fn mode(&self) -> Mode<'_> {
        self.stats.as_ref().map_or(Mode::Once, Mode::Sequential)
    }

    pub(super) fn checkout(&self, commit: &str) -> anyhow::Result<()> {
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

    pub(super) fn probe(&mut self, sha: &str, phase: &str) -> anyhow::Result<Entry> {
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

    pub(super) fn probe_within(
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

    pub(super) fn bisect_leads(
        &mut self,
        ordered: &[Lead],
        most: usize,
    ) -> anyhow::Result<Option<Lead>> {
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
                        super::super::biscepter::score_commit_prior_q16(
                            &super::super::biscepter::CommitRiskSignals {
                                age_from_bad: (line_up.len() - 1).saturating_sub(idx),
                                touches_failing_anchor: line_up
                                    .get(idx)
                                    .is_some_and(|lead| lead.depth <= 1),
                                ..Default::default()
                            },
                        )
                    })
                    .collect();
                let rel = super::super::biscepter::weighted_median_pivot(&weights)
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
}
