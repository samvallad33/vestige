//! The offline verifier. It reads a bundle's bytes and nothing else: no
//! store, no network. Every check must pass for a bundle to verify:
//!
//! 1. The file is one DSSE envelope in canonical form, signed by exactly one
//!    pinned key, whose keyid is that key's `did:key`.
//! 2. It holds an in-toto Statement v1 with the proof-carrying-pr predicate
//!    and exactly one subject, the git tree, which must be the tree asked for.
//! 3. Every witness envelope inside opens against a pinned key and is bound
//!    to that tree.
//! 4. The claims equal what the witnesses and the allowlist give through
//!    `claims::derive`. A signer that writes a claim no witness supports fails
//!    here.
//! 5. The policy holds: at least one green claim, none red and none with zero
//!    tests, every `--require`d command green, and with `--strict` every
//!    allowlisted command green.

use std::collections::BTreeSet;

use serde::Serialize;

use crate::proof::claims::{self, Claim, Status};
use crate::proof::didkey::TrustedKey;
use crate::proof::statement::{Statement, parse_bundle, parse_hybrid_bundle};
use crate::proof::witness::WitnessRecord;

/// What the bundle must show beyond verifying.
#[derive(Clone, Debug, Default)]
pub struct Policy {
    /// Commands that must each have a green claim.
    pub require: Vec<String>,
    /// Every allowlisted command must be green.
    pub strict: bool,
    /// Trusted ML-DSA-65 public-key BLAKE3 fingerprints (when non-empty, requires a verified `HybridEnvelope`).
    pub trusted_pq_fingerprints: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Report {
    pub ok: bool,
    pub tree: Option<String>,
    pub commit: Option<String>,
    pub signer: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pq_signer_fingerprint: Option<String>,
    pub claims: Vec<Claim>,
    pub witnesses: usize,
    pub pairings: usize,
    pub stops: usize,
    pub sessions: usize,
    /// Every reason the bundle failed, in the order found.
    pub failures: Vec<String>,
    pub claim_boundary: Option<String>,
}

impl Report {
    fn fail(mut self, why: impl Into<String>) -> Report {
        self.failures.push(why.into());
        self.ok = false;
        self
    }
}

/// Verify one bundle's bytes against the pinned keys, for `expect_tree`.
pub fn verify_bundle(
    bytes: &[u8],
    trusted: &[TrustedKey],
    expect_tree: Option<&str>,
    policy: &Policy,
) -> Report {
    let report = Report::default();
    if trusted.is_empty() {
        return report.fail("no trusted key was given");
    }
    let (statement, signer, pq_fp) = if let Ok(hybrid) = parse_hybrid_bundle(bytes) {
        if policy.trusted_pq_fingerprints.is_empty() {
            return report
                .fail("hybrid ML-DSA-65 bundle requires at least one --trust-pq fingerprint");
        }
        match Statement::open_hybrid(&hybrid, trusted, &policy.trusted_pq_fingerprints) {
            Ok((s, did, fp)) => (s, did, Some(fp)),
            Err(e) => return report.fail(e.0),
        }
    } else {
        if !policy.trusted_pq_fingerprints.is_empty() {
            return report.fail("policy requires ML-DSA-65 post-quantum co-signature (--trust-pq), but bundle has only classical DSSE");
        }
        let env = match parse_bundle(bytes) {
            Ok(e) => e,
            Err(e) => return report.fail(e.0),
        };
        match Statement::open(&env, trusted) {
            Ok((s, did)) => (s, did, None),
            Err(e) => return report.fail(e.0),
        }
    };
    let p = statement.predicate;
    let mut report = Report {
        ok: true,
        tree: Some(p.tree.clone()),
        commit: Some(p.commit.clone()),
        signer: Some(signer),
        pq_signer_fingerprint: pq_fp,
        claims: p.claims.clone(),
        witnesses: p.witnesses.len(),
        pairings: p.pairings.len(),
        stops: p.stops.len(),
        sessions: p.sessions.len(),
        failures: Vec::new(),
        claim_boundary: Some(p.claim_boundary.clone()),
    };
    if let Some(want) = expect_tree
        && want != p.tree
    {
        report = report.fail(format!(
            "the bundle proves tree {}, not the tree asked for, {want}",
            p.tree
        ));
    }

    let mut records: Vec<(String, WitnessRecord)> = Vec::new();
    let mut seen = BTreeSet::new();
    for w in &p.witnesses {
        if !seen.insert(w.memory.clone()) {
            report = report.fail(format!("witness {} appears twice", w.memory));
            continue;
        }
        match WitnessRecord::open(&w.envelope, trusted) {
            Ok((r, _)) if r.bound_to(&p.tree) => records.push((w.memory.clone(), r)),
            Ok(_) => {
                report = report.fail(format!(
                    "witness {} is not bound to tree {}",
                    w.memory, p.tree
                ));
            }
            Err(e) => report = report.fail(format!("witness {}: {e}", w.memory)),
        }
    }
    let derived = claims::derive(&p.tree, &records, &p.allowlist);
    if derived != p.claims {
        report = report.fail("the claims do not follow from the witnesses in the bundle");
        report.claims = derived;
    }

    let claims = report.claims.clone();
    if !claims.iter().any(|c| c.status == Status::Green) {
        report = report.fail(format!("no green witness at tree {}", p.tree));
    }
    for c in &claims {
        if matches!(c.status, Status::Red | Status::ZeroTests) {
            report = report.fail(format!(
                "`{}` is {} at this tree",
                c.command,
                c.status.as_str()
            ));
        }
    }
    for cmd in &policy.require {
        let status = claims
            .iter()
            .find(|c| c.command == *cmd)
            .map_or(Status::Unwitnessed, |c| c.status);
        if status != Status::Green {
            report = report.fail(format!(
                "required `{cmd}` is {} at this tree",
                status.as_str()
            ));
        }
    }
    if policy.strict {
        for c in claims.iter().filter(|c| c.status == Status::Unwitnessed) {
            report = report.fail(format!("`{}` is unwitnessed at this tree", c.command));
        }
    }
    report
}

/// The report as plain lines.
pub fn render_text(r: &Report) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let short = |s: &Option<String>| s.as_deref().map(|t| t.chars().take(12).collect::<String>());
    let _ = writeln!(
        &mut out,
        "vestige-verify-proof: {}  tree {}  commit {}  signer {}",
        if r.ok { "PASS" } else { "FAIL" },
        short(&r.tree).unwrap_or_else(|| "-".into()),
        short(&r.commit).unwrap_or_else(|| "-".into()),
        r.signer.as_deref().unwrap_or("-"),
    );
    for c in &r.claims {
        let _ = write!(&mut out, "  {:<12} {}", c.status.as_str(), c.command);
        if let Some(w) = c.witness.as_deref() {
            let _ = write!(&mut out, "  witness {w}");
        }
        if let Some(t) = c.tests {
            let _ = write!(&mut out, "  {t} tests");
        }
        out.push('\n');
    }
    let _ = writeln!(
        &mut out,
        "  {} witnesses, {} Failure Pairing closes edges, {} Operator stops, {} sessions",
        r.witnesses, r.pairings, r.stops, r.sessions
    );
    for f in &r.failures {
        let _ = writeln!(&mut out, "  why: {f}");
    }
    out
}

/// The report as a Markdown job summary.
pub fn render_markdown(r: &Report) -> String {
    use std::fmt::Write as _;
    let mut out = format!(
        "### Proof-carrying PR: {}\n\nTree `{}`, commit `{}`, signed by `{}`.\n\n| Status | Command | Witness | Tests |\n|---|---|---|---|\n",
        if r.ok { "verified" } else { "not verified" },
        r.tree.as_deref().unwrap_or("-"),
        r.commit.as_deref().unwrap_or("-"),
        r.signer.as_deref().unwrap_or("-"),
    );
    for c in &r.claims {
        let _ = writeln!(
            &mut out,
            "| {} | `{}` | {} | {} |",
            c.status.as_str(),
            c.command.replace('|', "\\|"),
            c.witness.as_deref().unwrap_or("none"),
            c.tests
                .map_or_else(|| "not reported".to_string(), |t| t.to_string()),
        );
    }
    let _ = writeln!(
        &mut out,
        "\n{} witnesses, {} Failure Pairing closes edges, {} Operator stops.",
        r.witnesses, r.pairings, r.stops
    );
    if !r.failures.is_empty() {
        out.push('\n');
        for f in &r.failures {
            let _ = writeln!(&mut out, "- {f}");
        }
    }
    if let Some(b) = &r.claim_boundary {
        let _ = writeln!(&mut out, "\n{b}");
    }
    out
}
