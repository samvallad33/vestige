//! Claims follow from witnesses and from nothing else.
//!
//! For one tree, each command gets exactly one claim. A command with a witness
//! bound to that tree is judged by its newest such witness. A command that is
//! on the allowlist but has no bound witness is `unwitnessed`. Prose never
//! enters: the same witnesses and allowlist always give the same claims, so a
//! verifier recomputes them and refuses a bundle whose claims differ.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::proof::witness::WitnessRecord;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// Exit code 0, and the runner did not report an empty run.
    Green,
    /// A non-zero exit code, or a failure the host reported without one.
    Red,
    /// Exit code 0, but the runner's JSON or junit said no test ran.
    ZeroTests,
    /// On the allowlist, with no witness bound to this tree.
    Unwitnessed,
}

impl Status {
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Green => "green",
            Status::Red => "red",
            Status::ZeroTests => "zero_tests",
            Status::Unwitnessed => "unwitnessed",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Claim {
    pub command: String,
    pub status: Status,
    /// The memory holding the newest bound witness, the claim's receipt.
    pub witness: Option<String>,
    pub exit: Option<i64>,
    /// Tests the runner said it collected, when it said so.
    pub tests: Option<u64>,
    /// Bound witnesses of this command at this tree, newest included.
    pub runs: u32,
}

/// The status one witness supports.
pub fn status_of(r: &WitnessRecord) -> Status {
    match (r.exit, &r.tests) {
        (Some(0), Some(t)) if t.ran_none() => Status::ZeroTests,
        (Some(0), _) => Status::Green,
        _ => Status::Red,
    }
}

fn rfc3339_sort_key(ts: &str) -> (&str, u32, &str) {
    let bytes = ts.as_bytes();
    if bytes.len() >= 20
        && bytes.get(4) == Some(&b'-')
        && bytes.get(7) == Some(&b'-')
        && matches!(bytes.get(10), Some(b'T' | b't' | b' '))
        && bytes.get(13) == Some(&b':')
        && bytes.get(16) == Some(&b':')
        && matches!(bytes.last(), Some(b'Z' | b'z'))
        && let Some(prefix) = ts.get(..19)
        && let Some(mid) = ts.get(19..ts.len() - 1)
    {
        if mid.is_empty() {
            return (prefix, 0, "");
        }
        if let Some(frac) = mid.strip_prefix('.')
            && !frac.is_empty()
            && frac.bytes().all(|b| b.is_ascii_digit())
        {
            let mut nanos: u32 = 0;
            let mut mult: u32 = 100_000_000;
            for b in frac.bytes().take(9) {
                nanos += u32::from(b - b'0') * mult;
                mult /= 10;
            }
            return (prefix, nanos, "");
        }
    }
    (ts, 0, ts)
}

/// The claims `witnesses` (memory id, record) support at `tree`, sorted by
/// command. Witnesses not bound to `tree` are ignored.
pub fn derive(
    tree: &str,
    witnesses: &[(String, WitnessRecord)],
    allowlist: &[String],
) -> Vec<Claim> {
    let mut newest: BTreeMap<&str, (&String, &WitnessRecord, u32)> = BTreeMap::new();
    for (memory, r) in witnesses.iter().filter(|(_, r)| r.bound_to(tree)) {
        newest
            .entry(r.command.as_str())
            .and_modify(|(m, best, runs)| {
                *runs += 1;
                if (rfc3339_sort_key(&r.ended_at), memory.as_str())
                    > (rfc3339_sort_key(&best.ended_at), m.as_str())
                {
                    *m = memory;
                    *best = r;
                }
            })
            .or_insert((memory, r, 1));
    }
    let mut claims: BTreeMap<String, Claim> = newest
        .into_iter()
        .map(|(command, (memory, r, runs))| {
            (
                command.to_string(),
                Claim {
                    command: command.to_string(),
                    status: status_of(r),
                    witness: Some(memory.clone()),
                    exit: r.exit,
                    tests: r.tests.as_ref().map(|t| t.collected),
                    runs,
                },
            )
        })
        .collect();
    for command in allowlist {
        claims.entry(command.clone()).or_insert_with(|| Claim {
            command: command.clone(),
            status: Status::Unwitnessed,
            witness: None,
            exit: None,
            tests: None,
            runs: 0,
        });
    }
    claims.into_values().collect()
}
