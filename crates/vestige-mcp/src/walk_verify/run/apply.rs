use super::{
    Cell, HashMap, PLAIN_DIFF, Palette, Prover, Side, Strength, Unit, Why, count_of, ddmin,
    git_bytes, git_fed, git_ok, git_out, head, names_of, patch_of, py_display, split_hunks,
    text_of, write_stdout,
};

impl Prover<'_> {
    pub(super) fn reset_to(&self, commit: &str) -> anyhow::Result<()> {
        let worktree = &self.test.worktree;
        git_ok(worktree, &["revert", "--abort"]);
        self.checkout(commit)?;
        git_out(worktree, &["reset", "-q", "--hard"])?;
        git_out(worktree, &["clean", "-fdq"])?;
        Ok(())
    }

    pub(super) fn apply(&self, patch: &[u8], reverse: bool) -> anyhow::Result<bool> {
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

    pub(super) fn staged_diff(&self) -> Option<Vec<u8>> {
        let mut args = PLAIN_DIFF.to_vec();
        args.extend(["--cached", "HEAD"]);
        git_bytes(&self.test.worktree, &args)
            .ok()
            .filter(|patch| !patch.is_empty())
    }

    pub(super) fn explain(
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

    pub(super) fn search_changes(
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

    pub(super) fn undo(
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

    pub(super) fn strength(
        &mut self,
        first_bad: &str,
        parent: &str,
        runs: u64,
    ) -> anyhow::Result<Strength> {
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
