//! Pure-Rust deterministic V9 through V13 cognitive safety, homeostasis, activity theory,
//! ecological biosemiotics, and crisis-boundary governors (`Q16.16` integer arithmetic only).

pub mod v10_cybernetics;
pub mod v11_activity;
pub mod v12_ecology;
pub mod v13_boundaries;
pub mod v9_phenomenology;

/// Fixed-point unit scalar (`1.0`) in `Q16.16`.
pub const Q16_ONE: i64 = 65_536;

/// Unified enforcement/advisory action emitted by any V9 through V13 governor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CognitiveDecision {
    /// Trajectory and return afference sit within invariants.
    Allow,
    /// Narrow writable target scope / degrees of freedom cleanly.
    NarrowScope,
    /// Require explicit `causal_walk` or `recall` inspection before mutation.
    RequireInspection,
    /// Hard quarantine on drifted resumption or parasitic failure loop.
    Quarantine,
    /// Non-destructive checkpoint/reset advised on sensemaking collapse.
    CheckpointReset,
    /// Hard fail-closed gate denial with domain receipt.
    Block,
}

/// Deterministic `BLAKE3` receipt proving exact governor verdict and trigger digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CognitiveReceipt {
    /// Roadmap code (`V9-01`..`V13-07`).
    pub governor_code: &'static str,
    /// Resulting deterministic governance decision.
    pub decision: CognitiveDecision,
    /// Immutable BLAKE3 hash covering governor ID, decision discriminant, and evidence payload.
    pub digest: [u8; 32],
}

/// Computes deterministic domain-separated `BLAKE3` receipt digest.
#[must_use]
pub fn seal_cognitive_receipt(
    governor_code: &'static str,
    decision: CognitiveDecision,
    evidence: &[u8],
) -> CognitiveReceipt {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"vestige:cognitive:receipt:v1");
    hasher.update(governor_code.as_bytes());
    hasher.update(&[decision as u8]);
    hasher.update(&(evidence.len() as u64).to_le_bytes());
    hasher.update(evidence);
    CognitiveReceipt {
        governor_code,
        decision,
        digest: *hasher.finalize().as_bytes(),
    }
}

/// Exact integer `Q16.16` approximation of `log2(val)` with zero floating point math.
#[must_use]
pub fn int_log2_q16(val: u64) -> u64 {
    if val <= 1 {
        return 0;
    }
    let exp = val.ilog2();
    let base = 1_u64 << exp;
    let rem = val.saturating_sub(base);
    let frac = u64::try_from((u128::from(rem) << 16) >> exp).unwrap_or(u64::MAX);
    (u64::from(exp) << 16).saturating_add(frac)
}

/// Computes empirical Shannon entropy of `bytes` scaled into `Q16.16` bits per byte (`0..=524_288`).
#[must_use]
pub fn shannon_entropy_q16(bytes: &[u8]) -> u64 {
    if bytes.len() <= 1 {
        return 0;
    }
    let mut counts = [0_u64; 256];
    for &byte in bytes {
        if let Some(slot) = counts.get_mut(usize::from(byte)) {
            *slot = slot.saturating_add(1);
        }
    }
    let total = u64::try_from(bytes.len()).unwrap_or(u64::MAX).max(1);
    let log_total = int_log2_q16(total);
    let mut weighted_sum = 0_u64;
    for &cnt in &counts {
        if cnt > 0 {
            let info_q16 = log_total.saturating_sub(int_log2_q16(cnt));
            weighted_sum = weighted_sum.saturating_add(cnt.saturating_mul(info_q16));
        }
    }
    weighted_sum.checked_div(total).unwrap_or(0)
}

/// Snapshot input evaluated by `evaluate_cognitive_suite` tying V9 through V13 together.
#[derive(Clone, Debug, Default)]
pub struct CognitiveSuiteInput {
    /// Expected minimum tests for verification command.
    pub expected_min_tests: u32,
    /// Observed executed tests count on exit-0 command.
    pub executed_tests: u32,
    /// Exit code of recent verification tool.
    pub exit_code: i32,
    /// Captured stdout bytes for verification inspection.
    pub stdout: Vec<u8>,
    /// Count of open failure records.
    pub open_failures: usize,
    /// Count of drifted file anchors.
    pub drifted_fences: usize,
    /// Coupling DAG out-degree for target file.
    pub target_out_degree: usize,
    /// True if session has already verified `causal_walk` for target.
    pub has_walk_proof: bool,
    /// True if mutating call targets a sensitive zone while repo damage exists.
    pub signal2_damage_active: bool,
    /// Recent falsified verification hypothesis streak.
    pub falsified_streak: u32,
}

/// Integrated deterministic evaluation output from the V9 through V13 cognitive cascade.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CognitiveGovernanceReport {
    /// Strongest decision escalated across active governors.
    pub highest_decision: CognitiveDecision,
    /// Fired governor codes with their individual BLAKE3 receipts.
    pub receipts: Vec<CognitiveReceipt>,
    /// Advisory tokens suppressed down to `0` under Equipmental Withdrawal (`Zuhandenheit`).
    pub inject_advisory_tokens: usize,
}

fn severity_rank(d: CognitiveDecision) -> u8 {
    match d {
        CognitiveDecision::Allow => 0,
        CognitiveDecision::NarrowScope => 1,
        CognitiveDecision::RequireInspection => 2,
        CognitiveDecision::Quarantine => 3,
        CognitiveDecision::CheckpointReset => 4,
        CognitiveDecision::Block => 5,
    }
}

/// Runs integrated deterministic V9 through V13 governor evaluation and stamps BLAKE3 receipts.
#[must_use]
pub fn evaluate_cognitive_suite(input: &CognitiveSuiteInput) -> CognitiveGovernanceReport {
    let mut receipts = Vec::new();
    let mut highest = CognitiveDecision::Allow;
    let mut push_r = |receipt: CognitiveReceipt| {
        if severity_rank(receipt.decision) > severity_rank(highest) {
            highest = receipt.decision;
        }
        receipts.push(receipt);
    };

    // Discount drifted_fences to 0 once a `causal_walk` proof has been established (`FP-60`).
    let effective_drifted_fences = if input.has_walk_proof {
        0
    } else {
        input.drifted_fences
    };

    // V9-01 Protentional Rupture check (`FP-59`: no stdout entropy collapse gate; focused `>= 1` test runs allowed).
    let prot = v9_phenomenology::ProtentionalEnvelope::new(input.expected_min_tests.min(1), 0, 0);
    let prot_out = prot.evaluate(input.exit_code, input.executed_tests, &input.stdout, 1);
    if prot_out.ruptured {
        push_r(seal_cognitive_receipt(
            "V9-01",
            CognitiveDecision::RequireInspection,
            &input.executed_tests.to_le_bytes(),
        ));
    }

    // V9-02 Equipmental Withdrawal & Breakdown mode.
    let withdrawal_tokens = v9_phenomenology::ZuhandenBreakdownRouter::advisory_token_budget(
        usize::from(prot_out.ruptured),
        effective_drifted_fences,
        input.open_failures,
    );

    // V9-04 Affordances: gated strictly on drifted fences (`effective_drifted_fences > 0`),
    // never on historical memory / out-degree count `>= 6` (`FP-60`).
    let aff = v9_phenomenology::AffordanceMask::project(
        effective_drifted_fences > 0,
        input.has_walk_proof,
        input.falsified_streak >= 3,
    );
    if !aff.can_edit {
        let (decision, witness_val) = if input.falsified_streak >= 3 {
            (
                CognitiveDecision::Quarantine,
                usize::try_from(input.falsified_streak).unwrap_or(usize::MAX),
            )
        } else {
            (
                CognitiveDecision::RequireInspection,
                effective_drifted_fences,
            )
        };
        push_r(seal_cognitive_receipt(
            "V9-04",
            decision,
            &witness_val.to_le_bytes(),
        ));
    }

    // V11-04 Matzinger Danger Co-Stimulation (`FP-60`: discount `drifted_fences` on walk proof,
    // never block edits on `open_failures <= 1`, and never flag focused single-test runs as `assertion_drop`).
    let danger = v11_activity::DangerCoStimulator::evaluate_with_walk_proof(
        true,
        input.has_walk_proof,
        &v11_activity::DangerSignals {
            assertion_drop: input.exit_code == 0
                && input.expected_min_tests > 0
                && input.executed_tests == 0,
            labile_drift_count: effective_drifted_fences,
            sensitive_path_touched: input.signal2_damage_active,
            unclosed_failure_burst: input.open_failures,
        },
    );
    if danger.revoked {
        push_r(seal_cognitive_receipt(
            "V11-04",
            CognitiveDecision::Block,
            &[u8::from(danger.revoked)],
        ));
    }

    // V13-06 Weick Drop-Tools Reset check.
    let diff_pressure =
        effective_drifted_fences.saturating_add(input.open_failures.saturating_sub(1));
    let weick =
        v13_boundaries::WeickDropToolsReset::evaluate(input.falsified_streak, diff_pressure, 0);
    if weick.reset_required {
        push_r(seal_cognitive_receipt(
            "V13-06",
            CognitiveDecision::CheckpointReset,
            &input.falsified_streak.to_le_bytes(),
        ));
    }

    CognitiveGovernanceReport {
        highest_decision: highest,
        receipts,
        inject_advisory_tokens: withdrawal_tokens,
    }
}
