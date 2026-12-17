//! Track 3 Activity Theory, Reafference & Immune Danger (`V11-01` through `V11-06`):
//! Ovsiankina Resume Quarantine, Anokhin ActionResultAcceptor, EfferenceDiffIsolator,
//! Matzinger DangerCoStimulator, Galperin OBA Abbreviator, and Janet Fixed-Idea Liquidator.

use std::collections::{BTreeMap, BTreeSet};

/// Snapshot taken before Stop/compaction/lease interruption (`V11-01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OvsiankinaSnapshot {
    /// Git HEAD SHA at interruption time.
    pub head_sha: String,
    /// Watched file paths mapped to their pre-interruption `BLAKE3` digests.
    pub file_digests: BTreeMap<String, [u8; 32]>,
    /// Unresolved failure handles active at interruption time.
    pub unresolved_failures: Vec<String>,
}

/// Verification result upon attempting to resume an interrupted trajectory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResumeVerdict {
    /// Preconditions intact: resume without friction.
    Clean,
    /// Disk files or git HEAD drifted since interruption: hard quarantine until re-anchored.
    Quarantined { drifted_paths: Vec<String> },
}

/// Maria Rickers-Ovsiankina Resume Quarantine gate (`V11-01`).
pub struct OvsiankinaResumeQuarantine;

impl OvsiankinaResumeQuarantine {
    /// Compares interruption snapshot against live git HEAD and disk file digests.
    #[must_use]
    pub fn verify_resume(
        snapshot: &OvsiankinaSnapshot,
        live_head_sha: &str,
        live_digests: &BTreeMap<String, [u8; 32]>,
    ) -> ResumeVerdict {
        let mut drifted = Vec::new();
        if snapshot.head_sha != live_head_sha {
            drifted.push(format!("HEAD:{}=>{live_head_sha}", snapshot.head_sha));
        }
        for (path, old_digest) in &snapshot.file_digests {
            if live_digests.get(path) != Some(old_digest) {
                drifted.push(path.clone());
            }
        }
        for failure in &snapshot.unresolved_failures {
            drifted.push(format!("UNRESOLVED:{failure}"));
        }
        if drifted.is_empty() {
            ResumeVerdict::Clean
        } else {
            ResumeVerdict::Quarantined {
                drifted_paths: drifted,
            }
        }
    }
}

/// Pre-tool afferent expectation record minted before execution (`V11-02`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActionResultAcceptor {
    /// Minimum test count required for non-vacuous confirmation.
    pub min_tests: u32,
    /// Expected nominal exit code.
    pub expected_exit: i32,
    /// Retained telemetry field (raw stdout entropy lock removed per `FP-59`).
    pub min_entropy_q16: u64,
}

/// Reverse-afferentation verification outcome (`V11-02`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcceptorVerdict {
    /// Observed afferentation matched predicted template.
    Confirmed,
    /// Discordance detected: arm orienting investigative lock.
    OrientingLock,
}

impl ActionResultAcceptor {
    /// Compares observed post-tool afferentation against pre-minted Acceptor template.
    /// Does NOT gate on raw stdout Shannon byte-entropy so `pytest -q` / `cargo test -q`
    /// dot output (`"......."`) never triggers false locks (`FP-59`).
    #[must_use]
    pub fn verify_afference(
        self,
        exit_code: i32,
        observed_tests: u32,
        _stdout: &[u8],
    ) -> AcceptorVerdict {
        if exit_code != self.expected_exit {
            return AcceptorVerdict::OrientingLock;
        }
        if self.min_tests > 0 && observed_tests < self.min_tests {
            return AcceptorVerdict::OrientingLock;
        }
        AcceptorVerdict::Confirmed
    }
}

/// Declared pre-tool Efference Copy subtracted from post-tool deltas (`V11-03`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EfferenceDiffReport {
    /// Files matching declared intended targets (`Reafference`).
    pub intended_files: Vec<String>,
    /// Unexpected mutated files outside declared targets (`Exafference`).
    pub collateral_exafference: Vec<String>,
}

/// Erich von Holst Reafference comparator separating intended edits from collateral drift (`V11-03`).
pub struct EfferenceDiffIsolator;

impl EfferenceDiffIsolator {
    /// Subtracts declared efference target paths from observed dirty tree digests.
    #[must_use]
    pub fn subtract(
        declared_targets: &BTreeSet<String>,
        pre_digests: &BTreeMap<String, [u8; 32]>,
        post_digests: &BTreeMap<String, [u8; 32]>,
    ) -> EfferenceDiffReport {
        let mut all_paths = BTreeSet::new();
        for p in pre_digests.keys().chain(post_digests.keys()) {
            all_paths.insert(p);
        }
        let mut intended = Vec::new();
        let mut collateral = Vec::new();
        for p in all_paths {
            let changed = pre_digests.get(p) != post_digests.get(p);
            if !changed {
                continue;
            }
            if declared_targets.contains(p) {
                intended.push(p.clone());
            } else {
                collateral.push(p.clone());
            }
        }
        EfferenceDiffReport {
            intended_files: intended,
            collateral_exafference: collateral,
        }
    }
}

/// Repository DAMP danger signals (Matzinger Signal 2, `V11-04`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DangerSignals {
    /// Test assertions dropped to zero relative to non-empty baseline.
    pub assertion_drop: bool,
    /// Count of drifted labile anchors on target.
    pub labile_drift_count: usize,
    /// True if sensitive secret/gate path was touched alongside mutation.
    pub sensitive_path_touched: bool,
    /// Active burst count of unclosed failures (`<= 1` never blocks fixing the single failure).
    pub unclosed_failure_burst: usize,
}

/// Two-signal co-stimulation verdict (`V11-04`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DangerVerdict {
    /// True when authorized Signal 1 co-occurs with active Signal 2 DAMPs.
    pub revoked: bool,
    /// Aggregate DAMP severity scalar.
    pub damp_score: usize,
}

/// Polly Matzinger Danger Co-Stimulator gating authorized calls under active tissue damage (`V11-04`).
pub struct DangerCoStimulator;

impl DangerCoStimulator {
    /// Revokes/attenuates authority only when BOTH authorized Signal 1 and Signal 2 DAMPs hold.
    /// Never blocks on a single open failure (`unclosed_failure_burst <= 1`) so the agent can edit
    /// the target file to fix that failing test (`FP-60`).
    #[must_use]
    pub const fn evaluate(
        signal1_mutating_authorized: bool,
        signal2: &DangerSignals,
    ) -> DangerVerdict {
        Self::evaluate_with_walk_proof(signal1_mutating_authorized, false, signal2)
    }

    /// Evaluates two-signal danger co-stimulation while discounting `labile_drift_count` to `0`
    /// whenever `has_walk_proof == true` (`FP-60`).
    #[must_use]
    pub const fn evaluate_with_walk_proof(
        signal1_mutating_authorized: bool,
        has_walk_proof: bool,
        signal2: &DangerSignals,
    ) -> DangerVerdict {
        let mut damp_score = 0_usize;
        if signal2.assertion_drop {
            damp_score = damp_score.saturating_add(2);
        }
        if signal2.sensitive_path_touched {
            damp_score = damp_score.saturating_add(2);
        }
        let effective_drift = if has_walk_proof {
            0
        } else {
            signal2.labile_drift_count
        };
        let failure_burst_excess = signal2.unclosed_failure_burst.saturating_sub(1);
        damp_score = damp_score
            .saturating_add(effective_drift)
            .saturating_add(failure_burst_excess);
        let revoked = signal1_mutating_authorized && damp_score > 0;
        DangerVerdict {
            revoked,
            damp_score,
        }
    }
}

/// Galperin Type III OBA formation stage (`V11-05`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObaStage {
    /// Multi-step materialized orientation walkthrough card.
    MaterializedCard,
    /// Abbreviated into O(1) compiled standing rule after verified green runs.
    AbbreviatedO1Rule,
}

/// Tracked Orienting Basis of Action (OBA) card lifecycle (`V11-05`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GalperinObaCard {
    /// Unique law / card key.
    pub card_id: String,
    /// Current formation stage.
    pub stage: ObaStage,
    /// Verified green traversals across distinct commits.
    pub green_commits: u32,
    /// Threshold required to abbreviate into an O(1) rule.
    pub promote_threshold: u32,
}

impl GalperinObaCard {
    /// Creates a new Type III materialized orienting card.
    #[must_use]
    pub fn new(card_id: String, promote_threshold: u32) -> Self {
        Self {
            card_id,
            stage: ObaStage::MaterializedCard,
            green_commits: 0,
            promote_threshold: promote_threshold.max(1),
        }
    }

    /// Updates card stage monotonically on verified green commit, and de-abbreviates immediately on regression.
    pub fn record_verification(&mut self, passed_cleanly: bool) -> ObaStage {
        if passed_cleanly {
            self.green_commits = self.green_commits.saturating_add(1);
            if self.green_commits >= self.promote_threshold {
                self.stage = ObaStage::AbbreviatedO1Rule;
            }
        } else {
            self.green_commits = 0;
            self.stage = ObaStage::MaterializedCard;
        }
        self.stage
    }
}

/// Execution proof required to liquidate a dissociated parasitic failure (`V11-06`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActeDeTriomphe {
    /// Current working tree / commit digest binding proof to reality.
    pub tree_digest: [u8; 32],
    /// Non-vacuous passing assertions executed.
    pub passed_assertions: u32,
    /// Matching failure signature being liquidated.
    pub failure_signature: String,
}

/// Pierre Janet Fixed-Idea Liquidator blocking narrative closure of parasitic loops (`V11-06`).
#[derive(Clone, Debug, Default)]
pub struct JanetFixedIdeaLiquidator {
    active_ideas: BTreeMap<String, u32>,
}

impl JanetFixedIdeaLiquidator {
    /// Initializes an empty fixed-idea registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records an unclosed failure occurrence, returning cumulative retry drain count.
    pub fn observe_failure(&mut self, failure_signature: &str) -> u32 {
        let entry = self
            .active_ideas
            .entry(failure_signature.to_string())
            .or_insert(0);
        *entry = entry.saturating_add(1);
        *entry
    }

    /// Refuses prose-only or vacuous liquidation; closes fixed idea only with a verified witness.
    pub fn liquidate(&mut self, witness: Option<&ActeDeTriomphe>) -> Result<(), &'static str> {
        let Some(proof) = witness else {
            return Err("narrative_liquidation_rejected_missing_witness");
        };
        if proof.passed_assertions == 0 || proof.tree_digest == [0_u8; 32] {
            return Err("vacuous_acte_de_triomphe_rejected");
        }
        self.active_ideas.remove(&proof.failure_signature);
        Ok(())
    }

    /// Returns the number of distinct active fixed-idea signatures queued for liquidation.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.active_ideas.len()
    }
}
