//! Track 1 Phenomenology of Pre-Reflective Intelligence (`V9-01` through `V9-04`):
//! Protentional Envelope, Equipmental Withdrawal / Tri-Modal Breakdown Router,
//! Maximal Grip Coupling Aperture + `I Can` Schema, and State-Gated Affordance Mask.

use crate::cognitive::shannon_entropy_q16;

/// Forward expectation template projected before verification or test commands run (`V9-01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProtentionalEnvelope {
    /// Expected minimum non-vacuous test / assertion executions.
    pub expected_min_tests: u32,
    /// Minimum Shannon entropy in `Q16.16` bits per byte (`65_536` = 1 bit/byte).
    pub min_entropy_q16: u64,
    /// Minimum touched files / witness artifacts expected.
    pub min_fanout: usize,
}

/// Evaluation verdict emitted after comparing tool output against `ProtentionalEnvelope`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProtentionalOutcome {
    /// True when exit-0 output violated its projected non-vacuous horizon.
    pub ruptured: bool,
    /// Machine reason classifying the rupture.
    pub reason: &'static str,
    /// Measured Shannon entropy of stdout in `Q16.16`.
    pub observed_entropy_q16: u64,
}

fn contains_bytes_ci(haystack: &[u8], needle_lower: &[u8]) -> bool {
    if needle_lower.is_empty() || haystack.len() < needle_lower.len() {
        return false;
    }
    let digit_start = needle_lower.first().is_some_and(u8::is_ascii_digit);
    haystack
        .windows(needle_lower.len())
        .enumerate()
        .any(|(idx, win)| {
            if digit_start && idx > 0 && haystack.get(idx - 1).is_some_and(u8::is_ascii_digit) {
                return false;
            }
            win.iter()
                .zip(needle_lower.iter())
                .all(|(&h, &n)| h.to_ascii_lowercase() == n)
        })
}

impl ProtentionalEnvelope {
    /// Creates a forward verification horizon envelope.
    #[must_use]
    pub const fn new(expected_min_tests: u32, min_entropy_q16: u64, min_fanout: usize) -> Self {
        Self {
            expected_min_tests,
            min_entropy_q16,
            min_fanout,
        }
    }

    /// Evaluates exit-0 verification outputs against projected test, entropy, and fanout bounds.
    #[must_use]
    pub fn evaluate(
        &self,
        exit_code: i32,
        executed_tests: u32,
        stdout: &[u8],
        observed_fanout: usize,
    ) -> ProtentionalOutcome {
        let observed_entropy_q16 = shannon_entropy_q16(stdout);
        if exit_code != 0 {
            return ProtentionalOutcome {
                ruptured: false,
                reason: "explicit_nonzero_failure",
                observed_entropy_q16,
            };
        }

        let vacuous_text = contains_bytes_ci(stdout, b"0 passed; 0 failed")
            || contains_bytes_ci(stdout, b"running 0 tests");
        if vacuous_text || (self.expected_min_tests > 0 && executed_tests == 0) {
            return ProtentionalOutcome {
                ruptured: true,
                reason: "vacuous_zero_tests_executed",
                observed_entropy_q16,
            };
        }
        if executed_tests < self.expected_min_tests {
            return ProtentionalOutcome {
                ruptured: true,
                reason: "assertion_count_below_horizon",
                observed_entropy_q16,
            };
        }
        if !stdout.is_empty() && observed_entropy_q16 < self.min_entropy_q16 {
            return ProtentionalOutcome {
                ruptured: true,
                reason: "stdout_entropy_collapse",
                observed_entropy_q16,
            };
        }
        if observed_fanout < self.min_fanout {
            return ProtentionalOutcome {
                ruptured: true,
                reason: "fanout_below_horizon",
                observed_entropy_q16,
            };
        }

        ProtentionalOutcome {
            ruptured: false,
            reason: "horizon_verified",
            observed_entropy_q16,
        }
    }
}

/// Heideggerian tri-modal equipmental state (`V9-02`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EquipmentalMode {
    /// Clean transparent flow (`Zuhandenheit`): suppress non-essential memory injections.
    ReadyToHand,
    /// Mutated node broke downstream verification: route to `causal_walk`.
    Conspicuous,
    /// Required upstream handle/symbol absent: route to `recall`.
    Obtrusive,
    /// Pinned invariant/fence blocks path: forbid identical retries and require reroute.
    Obstinate,
}

/// Deterministic router implementing Equipmental Withdrawal and Tri-Modal Breakdown routing.
pub struct ZuhandenBreakdownRouter;

impl ZuhandenBreakdownRouter {
    /// Returns injected advisory token budget (`0` during clean green flow).
    #[must_use]
    pub const fn advisory_token_budget(
        open_ruptures: usize,
        drifted_fences: usize,
        unresolved_failures: usize,
    ) -> usize {
        if open_ruptures == 0 && drifted_fences == 0 && unresolved_failures == 0 {
            0
        } else {
            let raw = open_ruptures
                .saturating_add(drifted_fences)
                .saturating_add(unresolved_failures)
                .saturating_mul(64);
            if raw > 512 { 512 } else { raw }
        }
    }

    /// Maps local breakdown signals cleanly into exact recovery mode + required next MCP tool.
    #[must_use]
    pub const fn route(
        has_downstream_failure: bool,
        missing_upstream_handle: bool,
        pinned_barrier: bool,
    ) -> (EquipmentalMode, &'static str) {
        if pinned_barrier {
            (EquipmentalMode::Obstinate, "curate_or_reroute")
        } else if has_downstream_failure {
            (EquipmentalMode::Conspicuous, "causal_walk")
        } else if missing_upstream_handle {
            (EquipmentalMode::Obtrusive, "recall")
        } else {
            (EquipmentalMode::ReadyToHand, "none")
        }
    }
}

/// Coupling-scaled inspection aperture tier (`V9-03`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApertureTier {
    /// Tight single-function leaf edit allowed without wide pre-reads.
    TightLeaf,
    /// Moderate multi-caller module requiring caller handles inspected first.
    ModerateCoupling,
    /// High-PPMI hub module requiring full transitive callers + DAG walk before edit.
    WideHub,
}

/// Compact boot-time capability boundary schema (`I Can / I Cannot`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ICanEnvelope {
    /// Paths open for direct bounded editing.
    pub writable_paths: Vec<String>,
    /// Fenced/locked paths requiring `causal_walk` proof first.
    pub fenced_paths: Vec<String>,
    /// Computed coupling tier governing pre-edit inspection requirement.
    pub aperture: ApertureTier,
    /// True if direct edit permission is granted immediately.
    pub write_unlocked: bool,
}

/// Maurice Merleau-Ponty Maximal Grip Coupling Aperture evaluator (`V9-03`).
pub struct MaximalGripAperture;

impl MaximalGripAperture {
    /// Classifies coupling aperture using fixed-point co-change PPMI (`Q16.16`) and DAG out-degree.
    #[must_use]
    pub fn classify(ppmi_q16: u64, out_degree: usize) -> ApertureTier {
        if ppmi_q16 >= 131_072 || out_degree >= 8 {
            ApertureTier::WideHub
        } else if ppmi_q16 >= 49_152 || out_degree >= 3 {
            ApertureTier::ModerateCoupling
        } else {
            ApertureTier::TightLeaf
        }
    }

    /// Projects exact `I Can / I Cannot` capability envelope for target path.
    #[must_use]
    pub fn build_envelope(
        target_path: &str,
        ppmi_q16: u64,
        out_degree: usize,
        callers_inspected: bool,
        is_fenced: bool,
    ) -> ICanEnvelope {
        let aperture = Self::classify(ppmi_q16, out_degree);
        let hub_blocked = !matches!(aperture, ApertureTier::TightLeaf) && !callers_inspected;
        let write_unlocked = !is_fenced && !hub_blocked;
        let mut writable_paths = Vec::new();
        let mut fenced_paths = Vec::new();
        if write_unlocked {
            writable_paths.push(target_path.to_string());
        } else {
            fenced_paths.push(target_path.to_string());
        }
        ICanEnvelope {
            writable_paths,
            fenced_paths,
            aperture,
            write_unlocked,
        }
    }
}

/// J.J. Gibson State-Gated Ecological Affordance surface (`V9-04`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LegalAffordanceSet {
    /// Read inspection allowed cleanly.
    pub can_read: bool,
    /// Causal proof traversal allowed.
    pub can_walk: bool,
    /// Source mutation allowed (masked when fenced without `causal_walk` proof or quarantined).
    pub can_edit: bool,
    /// Commit / completion allowed.
    pub can_commit: bool,
}

/// Projects state-gated legal action sets without passive prose nudges.
pub struct AffordanceMask;

impl AffordanceMask {
    /// Computes deterministic legal affordances from fence, causal proof, and quarantine state.
    #[must_use]
    pub const fn project(
        is_fenced: bool,
        has_causal_walk_proof: bool,
        is_quarantined: bool,
    ) -> LegalAffordanceSet {
        let can_edit = !is_quarantined && (!is_fenced || has_causal_walk_proof);
        LegalAffordanceSet {
            can_read: true,
            can_walk: true,
            can_edit,
            can_commit: !is_quarantined && (!is_fenced || has_causal_walk_proof),
        }
    }
}
