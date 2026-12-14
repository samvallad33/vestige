//! Verdict card rungs (`LEAD`, `BOUNDARY`, `CONFIRMED`, `ISOLATED`, `REVERSED`, `REPEATED`).

use serde_json::{Value, json};

use super::hunks::Unit;
use super::json::Entry;
use super::probe::text_of;
use super::stats::{REPEATED_P, fisher_p, rate_lower, rate_upper};
use super::text::{format_g, py_display};

#[derive(Debug, Default)]
pub(super) struct Why {
    pub revert: Option<String>,
    pub undo_how: Option<&'static str>,
    pub without: Option<String>,
    pub units: usize,
    pub minimal: Vec<Unit>,
    pub complete: bool,
    pub undo_patch: Option<Vec<u8>>,
    pub root: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Side {
    pub fails: u64,
    pub runs: u64,
    pub probe: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Strength {
    pub with: Side,
    pub without: Side,
    pub fisher_p: f64,
    pub rate_with_at_least: f64,
    pub rate_without_at_most: f64,
    pub at_least_times: Option<f64>,
}

impl Strength {
    pub fn measured(with: Side, without: Side) -> Self {
        let lower = rate_lower(with.fails, with.runs);
        let upper = rate_upper(without.fails, without.runs);
        Self {
            with,
            without,
            fisher_p: fisher_p(with.fails, with.runs, without.fails, without.runs),
            rate_with_at_least: lower,
            rate_without_at_most: upper,
            at_least_times: (upper > 0.0).then(|| lower / upper),
        }
    }

    pub fn json(&self) -> Value {
        let side = |s: &Side| json!({"fails": s.fails, "runs": s.runs, "probe": s.probe});
        json!({
            "with": side(&self.with),
            "without": side(&self.without),
            "fisher_p": self.fisher_p,
            "rate_with_at_least": self.rate_with_at_least,
            "rate_without_at_most": self.rate_without_at_most,
            "at_least_times": self.at_least_times,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Rung {
    pub name: &'static str,
    pub holds: bool,
    pub statement: String,
    pub proof: String,
}

impl Rung {
    fn new(
        name: &'static str,
        holds: bool,
        statement: impl Into<String>,
        proof: impl Into<String>,
    ) -> Self {
        Self {
            name,
            holds,
            statement: statement.into(),
            proof: proof.into(),
        }
    }

    pub fn json(&self) -> Value {
        json!({
            "rung": self.name,
            "holds": self.holds,
            "statement": self.statement,
            "proof": self.proof,
        })
    }
}

pub(super) struct CardFacts<'a> {
    pub entries: &'a [Entry],
    pub first_bad: &'a str,
    pub parent: Option<&'a str>,
    pub lead: Option<(usize, usize, &'a str, bool)>,
    pub window: u64,
    pub contradictions: usize,
    pub bad_ref: &'a str,
    pub why: Option<&'a Why>,
    pub strength: Option<&'a Strength>,
}

fn runs(backing: &[&Entry]) -> String {
    if backing.is_empty() {
        return "no run".to_string();
    }
    let numbers: Vec<String> = backing.iter().map(|e| py_display(e.get("n"))).collect();
    format!("runs {}", numbers.join(","))
}

fn isolated(why: &Why, boundary: (bool, &str), searched: String) -> Rung {
    let (count, total) = (why.minimal.len(), why.units);
    let it = if count == 1 { "it" } else { "them" };
    let found = format!("{count} of its {total} changes alone causes it");
    let (holds, statement, proof) = if why.root {
        (
            false,
            "a root commit has no parent to apply its changes to, so they were not searched"
                .to_string(),
            searched,
        )
    } else if total == 0 {
        (
            false,
            "the commit changes nothing against its parent, so there was nothing to search"
                .to_string(),
            searched,
        )
    } else if total == 1 {
        (
            boundary.0,
            "the commit is one change, and the commit before it passes".to_string(),
            boundary.1.to_string(),
        )
    } else if count < total {
        if why.without.as_deref() == Some("good") {
            (
                true,
                format!("{found}, and the rest passes without {it}"),
                searched,
            )
        } else {
            (
                false,
                format!("{found}, but the rest was not shown to pass without {it}"),
                searched,
            )
        }
    } else if why.complete {
        (
            false,
            format!("no smaller part of its {total} changes causes it alone"),
            searched,
        )
    } else {
        (
            false,
            format!("its {total} changes were not narrowed down before the run budget ran out"),
            searched,
        )
    };
    Rung::new("ISOLATED", holds, statement, proof)
}

fn reversed(why: &Why, bad_ref: &str, undone: String) -> Rung {
    let what = if why.undo_how == Some("whole commit") {
        "the whole commit"
    } else {
        "just those lines"
    };
    match why.revert.as_deref() {
        Some("good") => Rung::new(
            "REVERSED",
            true,
            format!("undoing {what} on {bad_ref} makes the test pass again"),
            undone,
        ),
        Some("bad") => Rung::new(
            "REVERSED",
            false,
            format!(
                "undoing {what} on {bad_ref} does not make the test pass; something later also carries it"
            ),
            undone,
        ),
        Some("skip") => Rung::new(
            "REVERSED",
            false,
            format!("undoing {what} on {bad_ref} could not be tested"),
            undone,
        ),
        _ => Rung::new(
            "REVERSED",
            false,
            format!("later commits rewrote these lines on {bad_ref}; there is no mechanical undo"),
            "no run",
        ),
    }
}

pub(super) fn verdict_card(facts: &CardFacts<'_>) -> Vec<Rung> {
    let in_phase = |phase: &str| -> Vec<&Entry> {
        facts
            .entries
            .iter()
            .filter(|e| text_of(e, "phase") == phase)
            .collect()
    };
    let first_on = |commit: &str| -> Vec<&Entry> {
        facts
            .entries
            .iter()
            .filter(|e| text_of(e, "commit") == commit)
            .take(1)
            .collect()
    };
    let recorded = |on: &[&Entry], v: &str| on.first().is_some_and(|e| text_of(e, "verdict") == v);

    let lead_rung = match facts.lead {
        Some((rank, leads, memory, false)) => Rung::new(
            "LEAD",
            true,
            format!("the walk reached it over recorded links (lead {rank} of {leads})"),
            format!("recorded link {memory}"),
        ),
        Some((rank, leads, memory, true)) => Rung::new(
            "LEAD",
            true,
            format!(
                "the walk held it one touched edge beyond a memory it reached, unfollowed (lead {rank} of {leads})"
            ),
            format!("held link {memory}"),
        ),
        None => Rung::new(
            "LEAD",
            false,
            "the walk reached it over recorded links",
            "the walk did not reach it",
        ),
    };

    let on_first_bad = first_on(facts.first_bad);
    let on_parent = facts.parent.map_or_default(first_on);
    let boundary_holds = recorded(&on_first_bad, "bad") && recorded(&on_parent, "good");
    let both: Vec<&Entry> = on_first_bad.iter().chain(&on_parent).copied().collect();
    let boundary_runs = runs(&both);

    let bisected = in_phase("bisect");
    let bisect_runs = if bisected.is_empty() {
        "reused runs".to_string()
    } else {
        runs(&bisected)
    };
    let confirmed_rung = if facts.contradictions == 0 {
        Rung::new(
            "CONFIRMED",
            true,
            format!(
                "stock git bisect over all {} commits names it",
                facts.window
            ),
            bisect_runs,
        )
    } else {
        Rung::new(
            "CONFIRMED",
            false,
            format!(
                "git bisect names it, but {} recorded verdict{} contradict it",
                facts.contradictions,
                if facts.contradictions == 1 { "" } else { "s" }
            ),
            "see the runs listed above",
        )
    };

    let mut card = vec![
        lead_rung,
        Rung::new(
            "BOUNDARY",
            boundary_holds,
            "it fails the test and the commit before it passes",
            boundary_runs.clone(),
        ),
        confirmed_rung,
    ];

    if let Some(why) = facts.why {
        let searched: Vec<&Entry> = in_phase("lines")
            .into_iter()
            .chain(in_phase("without"))
            .collect();
        card.push(isolated(
            why,
            (boundary_holds, &boundary_runs),
            runs(&searched),
        ));
        card.push(reversed(why, facts.bad_ref, runs(&in_phase("undo"))));
    }

    if let Some(strength) = facts.strength {
        card.push(Rung::new(
            "REPEATED",
            strength.fisher_p < REPEATED_P,
            format!(
                "it fails {} of {} times with the commit and {} of {} without (p = {})",
                strength.with.fails,
                strength.with.runs,
                strength.without.fails,
                strength.without.runs,
                format_g(strength.fisher_p, 2)
            ),
            format!("runs {},{}", strength.with.probe, strength.without.probe),
        ));
    }
    card
}
