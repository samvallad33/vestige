//! The verdict card: what was established about the first bad commit, one
//! rung at a time, each with whether it holds and the runs that back it.
//!
//! * LEAD: the walk had reached the commit over recorded links.
//! * BOUNDARY: the commit fails the test and its parent passes.
//! * CONFIRMED: stock `git bisect` over the whole range names it.
//! * ISOLATED: a part of the commit alone causes the failure and the rest
//!   passes without it (or the commit is a single change).
//! * REVERSED: undoing it on the bad ref makes the test pass again.
//! * REPEATED (`--flaky`): it fails more often with the commit than
//!   without, beyond chance.
//!
//! A rung's statement follows what happened: a rung that does not hold says
//! what was found instead, never the claim it failed to make.

use serde_json::{Value, json};

use super::hunks::Unit;
use super::json::Entry;
use super::probe::text_of;
use super::stats::{REPEATED_P, fisher_p, rate_lower, rate_upper};
use super::text::{format_g, py_display};

/// What the search inside the first bad commit found.
#[derive(Debug, Default)]
pub(super) struct Why {
    /// Verdict of the undo on the bad ref, or `rewritten` when nothing applied.
    pub revert: Option<String>,
    pub undo_how: Option<&'static str>,
    /// Verdict of the commit without the minimal set, or `does not apply`.
    pub without: Option<String>,
    /// How many independently applicable changes the commit makes.
    pub units: usize,
    /// The smallest set of them found to fail on the parent.
    pub minimal: Vec<Unit>,
    /// Whether the search ended on its own, not on the run budget.
    pub complete: bool,
    /// The undo that was tested, as a patch on the bad ref.
    pub undo_patch: Option<Vec<u8>>,
    /// The commit has no parent, so its changes were not searched.
    pub root: bool,
}

/// One side of the fixed-size strength runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Side {
    pub fails: u64,
    pub runs: u64,
    /// The number of the probe that holds these runs.
    pub probe: u64,
}

/// `--flaky`: how much more often the test fails with the first bad commit
/// than without it.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Strength {
    pub with: Side,
    pub without: Side,
    /// One-sided Fisher exact p of that split.
    pub fisher_p: f64,
    /// Exact 97.5% lower bound on the failure rate with the commit.
    pub rate_with_at_least: f64,
    /// Exact 97.5% upper bound on the failure rate without it.
    pub rate_without_at_most: f64,
    /// The first bound over the second.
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
        let side =
            |side: &Side| json!({"fails": side.fails, "runs": side.runs, "probe": side.probe});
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

/// One rung of the card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Rung {
    pub name: &'static str,
    pub holds: bool,
    pub statement: String,
    /// The runs, or the recorded link, the rung rests on.
    pub proof: String,
}

impl Rung {
    pub fn json(&self) -> Value {
        json!({
            "rung": self.name,
            "holds": self.holds,
            "statement": self.statement,
            "proof": self.proof,
        })
    }
}

/// Everything the card is read from.
pub(super) struct CardFacts<'a> {
    pub entries: &'a [Entry],
    pub first_bad: &'a str,
    /// The first parent of the first bad commit; `None` for a root commit.
    pub parent: Option<&'a str>,
    /// The lead that named the commit: its rank, the number of leads, and
    /// the memory that is the recorded link.
    /// `(rank, leads, memory, held)`: `held` when the walk listed the memory
    /// behind a touched edge it did not follow, instead of reaching it.
    pub lead: Option<(usize, usize, &'a str, bool)>,
    /// Commits in `good..bad`.
    pub window: u64,
    /// How many recorded verdicts contradict this being the first bad
    /// commit: bad on a commit before it, or good on one that contains it.
    pub contradictions: usize,
    pub bad_ref: &'a str,
    pub why: Option<&'a Why>,
    pub strength: Option<&'a Strength>,
}

/// `runs 6,7`, or `no run`.
fn runs(backing: &[&Entry]) -> String {
    if backing.is_empty() {
        return "no run".to_string();
    }
    let numbers: Vec<String> = backing
        .iter()
        .map(|entry| py_display(entry.get("n")))
        .collect();
    format!("runs {}", numbers.join(","))
}

fn isolated(why: &Why, boundary: (bool, &str), searched: String) -> Rung {
    let count = why.minimal.len();
    let total = why.units;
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
        // Nothing to take away from one change: what isolates it is that
        // the commit fails and the commit before it passes, so the rung
        // holds exactly when those two runs say so.
        (
            boundary.0,
            "the commit is one change, and the commit before it passes".to_string(),
            boundary.1.to_string(),
        )
    } else if count < total {
        match why.without.as_deref() {
            Some("good") => (
                true,
                format!("{found}, and the rest passes without {it}"),
                searched,
            ),
            _ => (
                false,
                format!("{found}, but the rest was not shown to pass without {it}"),
                searched,
            ),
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
    Rung {
        name: "ISOLATED",
        holds,
        statement,
        proof,
    }
}

fn reversed(why: &Why, bad_ref: &str, undone: String) -> Rung {
    let what = if why.undo_how == Some("whole commit") {
        "the whole commit"
    } else {
        "just those lines"
    };
    let (holds, statement, proof) = match why.revert.as_deref() {
        Some("good") => (
            true,
            format!("undoing {what} on {bad_ref} makes the test pass again"),
            undone,
        ),
        Some("bad") => (
            false,
            format!(
                "undoing {what} on {bad_ref} does not make the test pass; something later also carries it"
            ),
            undone,
        ),
        Some("skip") => (
            false,
            format!("undoing {what} on {bad_ref} could not be tested"),
            undone,
        ),
        _ => (
            false,
            format!("later commits rewrote these lines on {bad_ref}; there is no mechanical undo"),
            "no run".to_string(),
        ),
    };
    Rung {
        name: "REVERSED",
        holds,
        statement,
        proof,
    }
}

/// The card for a first bad commit.
pub(super) fn verdict_card(facts: &CardFacts<'_>) -> Vec<Rung> {
    let in_phase = |phase: &str| -> Vec<&Entry> {
        facts
            .entries
            .iter()
            .filter(|entry| text_of(entry, "phase") == phase)
            .collect()
    };
    let first_on = |commit: &str| -> Vec<&Entry> {
        facts
            .entries
            .iter()
            .filter(|entry| text_of(entry, "commit") == commit)
            .take(1)
            .collect()
    };
    let recorded = |on: &[&Entry], verdict: &str| {
        on.first()
            .is_some_and(|entry| text_of(entry, "verdict") == verdict)
    };

    let mut card = Vec::new();
    card.push(match facts.lead {
        Some((rank, leads, memory, false)) => Rung {
            name: "LEAD",
            holds: true,
            statement: format!("the walk reached it over recorded links (lead {rank} of {leads})"),
            proof: format!("recorded link {memory}"),
        },
        Some((rank, leads, memory, true)) => Rung {
            name: "LEAD",
            holds: true,
            statement: format!(
                "the walk held it one touched edge beyond a memory it reached, unfollowed (lead {rank} of {leads})"
            ),
            proof: format!("held link {memory}"),
        },
        None => Rung {
            name: "LEAD",
            holds: false,
            statement: "the walk reached it over recorded links".to_string(),
            proof: "the walk did not reach it".to_string(),
        },
    });

    let on_first_bad = first_on(facts.first_bad);
    let on_parent = facts.parent.map_or_default(first_on);
    let boundary_holds = recorded(&on_first_bad, "bad") && recorded(&on_parent, "good");
    let both: Vec<&Entry> = on_first_bad.iter().chain(&on_parent).copied().collect();
    let boundary_runs = runs(&both);
    card.push(Rung {
        name: "BOUNDARY",
        holds: boundary_holds,
        statement: "it fails the test and the commit before it passes".to_string(),
        proof: boundary_runs.clone(),
    });

    let bisected = in_phase("bisect");
    let named = format!(
        "stock git bisect over all {} commits names it",
        facts.window
    );
    let bisect_runs = if bisected.is_empty() {
        "reused runs".to_string()
    } else {
        runs(&bisected)
    };
    card.push(if facts.contradictions == 0 {
        Rung {
            name: "CONFIRMED",
            holds: true,
            statement: named,
            proof: bisect_runs,
        }
    } else {
        // git bisect names a commit whatever the other runs say; the rung
        // only holds when none of them says otherwise.
        Rung {
            name: "CONFIRMED",
            holds: false,
            statement: format!(
                "git bisect names it, but {} recorded verdict{} contradict it",
                facts.contradictions,
                if facts.contradictions == 1 { "" } else { "s" }
            ),
            proof: "see the runs listed above".to_string(),
        }
    });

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
        card.push(Rung {
            name: "REPEATED",
            holds: strength.fisher_p < REPEATED_P,
            statement: format!(
                "it fails {} of {} times with the commit and {} of {} without (p = {})",
                strength.with.fails,
                strength.with.runs,
                strength.without.fails,
                strength.without.runs,
                format_g(strength.fisher_p, 2)
            ),
            proof: format!("runs {},{}", strength.with.probe, strength.without.probe),
        });
    }
    card
}
