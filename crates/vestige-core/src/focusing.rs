//! Deterministic Gendlin Focusing protocol, TAE facet crossing, Cornell untangling, and EXP 1-7 auditor.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Current Gendlin Focusing protocol algorithm version recorded in inventory outputs.
pub const FOCUSING_PROTOCOL_VERSION: &str = "gendlin-focusing-v1";

/// Honest epistemic boundary attached to structural Focusing diagnostics.
pub const FOCUSING_CLAIM_BOUNDARY: &str = "Focusing inventories and EXP stage assessments classify recorded graph handles, labile anchors, conflict slots, and execution receipts deterministically. They identify unresolved blockages and ungrounded claims without embeddings, LLMs, or causal certainty claims.";

/// Rational diminishing-returns half-saturation constant for workspace burden scaling (`FP-61`).
/// At `B = 3_600` (e.g. 9 stopped items), `clear_space_ratio_bps = 5_000` (not saturated);
/// 3 stopped items (`B = 1_200`) retain `7_500` bps (`75%` clear space), and saturation
/// (`< 4_000` bps) occurs strictly when total pre-truncation burden `B > 5_400`.
pub const BURDEN_HALF_SATURATION: u64 = 3_600;

/// Category of unresolved concern inventoried during *Clearing a Space*.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConcernKind {
    StoppedProcess,
    TangleConflict,
    OpenFeltCrux,
    DormantIntention,
}

impl ConcernKind {
    #[must_use]
    pub const fn triage_weight(self) -> u32 {
        match self {
            Self::StoppedProcess => 400,
            Self::TangleConflict => 300,
            Self::OpenFeltCrux => 200,
            Self::DormantIntention => 100,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StoppedProcess => "stopped_process",
            Self::TangleConflict => "tangle_conflict",
            Self::OpenFeltCrux => "open_felt_crux",
            Self::DormantIntention => "dormant_intention",
        }
    }
}

/// Candidate item evaluated for *Clearing a Space* externalization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpaceCandidate {
    pub handle: String,
    pub kind: ConcernKind,
    pub label: String,
    pub repeat_count: u32,
    pub anchors: Vec<String>,
    pub counterpart_handle: Option<String>,
}

/// One concern parked outside working focus with an explicit handle and recommended movement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParkedConcern {
    pub handle: String,
    pub kind: ConcernKind,
    pub priority_score: u32,
    pub distanced_label: String,
    pub repeat_count: u32,
    pub anchors: Vec<String>,
    pub counterpart_handle: Option<String>,
    pub next_step: String,
}

/// Read-only titrated result of Gendlin's Movement 1 (*Clearing a Space*).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClearingSpaceReport {
    pub total_unresolved: usize,
    pub lead_crux: Option<ParkedConcern>,
    pub parked: Vec<ParkedConcern>,
    pub deferred_count: usize,
    pub counts_by_kind: BTreeMap<String, usize>,
    pub clear_space_ratio_bps: u32,
    pub space_saturated: bool,
}

/// Deterministically park unresolved concerns outside immediate attention up to `titration_cap`.
/// Sums workspace burden **before** `truncate(titration_cap)` using monotonic diminishing-returns
/// rational scaling (`10_000 * K / (K + burden)`) so raising `titration_cap` never flips
/// `space_saturated` and 3 stopped items never prematurely saturate the workspace (`FP-61`).
#[must_use]
pub fn clear_a_space(candidates: &[SpaceCandidate], titration_cap: usize) -> ClearingSpaceReport {
    let cap = titration_cap.max(1);
    let mut deduped: BTreeMap<(String, ConcernKind), SpaceCandidate> = BTreeMap::new();
    for item in candidates {
        let trimmed = item.handle.trim();
        if trimmed.is_empty() {
            continue;
        }
        deduped
            .entry((trimmed.to_string(), item.kind))
            .and_modify(|existing| {
                if item.repeat_count > existing.repeat_count {
                    existing.repeat_count = item.repeat_count;
                    if !item.label.trim().is_empty() {
                        existing.label.clone_from(&item.label);
                    }
                }
                if existing.counterpart_handle.is_none() && item.counterpart_handle.is_some() {
                    existing
                        .counterpart_handle
                        .clone_from(&item.counterpart_handle);
                }
                existing.anchors.extend(item.anchors.iter().cloned());
            })
            .or_insert_with(|| SpaceCandidate {
                handle: trimmed.to_string(),
                ..item.clone()
            });
    }

    let mut counts_by_kind = BTreeMap::new();
    let mut ranked = Vec::with_capacity(deduped.len());

    for item in deduped.values() {
        *counts_by_kind
            .entry(item.kind.as_str().to_string())
            .or_insert(0) += 1;

        let repeat_bonus = item
            .repeat_count
            .saturating_sub(1)
            .min(10)
            .saturating_mul(25);
        let priority_score = item.kind.triage_weight().saturating_add(repeat_bonus);
        let anchors: Vec<String> = item
            .anchors
            .iter()
            .filter(|a| !a.trim().is_empty())
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        let h = &item.handle;
        let next_step = match item.kind {
            ConcernKind::StoppedProcess => format!(
                "Run causal_walk(action=\"walk\", from_handle=\"{h}\") before retrying to break the stopped leafing loop."
            ),
            ConcernKind::TangleConflict => match &item.counterpart_handle {
                Some(other) => format!(
                    "Inspect both poles with recall(handle=\"{h}\") and recall(handle=\"{other}\") to scope conditions instead of erasing either invariant."
                ),
                None => format!(
                    "Inspect conflicting invariant via recall(handle=\"{h}\") and isolate scope boundaries."
                ),
            },
            ConcernKind::OpenFeltCrux => format!(
                "Probe handle resonance against concrete test/file facets via recall(handle=\"{h}\") before sealing any claim."
            ),
            ConcernKind::DormantIntention => format!(
                "Leave deferred until context triggers or verify completion via session(action=\"complete_intention\", id=\"{h}\")."
            ),
        };

        ranked.push(ParkedConcern {
            handle: item.handle.clone(),
            kind: item.kind,
            priority_score,
            distanced_label: format!(
                "[{} parked @ distance] {}",
                item.kind.as_str(),
                compact_single_line(&item.label, 140)
            ),
            repeat_count: item.repeat_count.max(1),
            anchors,
            counterpart_handle: item.counterpart_handle.clone(),
            next_step,
        });
    }

    ranked.sort_by(|a, b| {
        b.priority_score
            .cmp(&a.priority_score)
            .then_with(|| a.handle.cmp(&b.handle))
    });

    // Compute total active burden across ALL unresolved non-dormant items BEFORE `truncate(cap)`.
    let weighted_burden: u64 = ranked
        .iter()
        .filter(|p| p.kind != ConcernKind::DormantIntention)
        .map(|p| u64::from(p.priority_score))
        .fold(0_u64, u64::saturating_add);
    let denom = BURDEN_HALF_SATURATION
        .saturating_add(weighted_burden)
        .max(1);
    let ratio_u64 = (10_000_u64.saturating_mul(BURDEN_HALF_SATURATION)) / denom;
    let clear_space_ratio_bps = u32::try_from(ratio_u64.min(10_000)).unwrap_or(10_000);

    let lead_crux = ranked
        .iter()
        .find(|p| p.kind != ConcernKind::DormantIntention)
        .or_else(|| ranked.first())
        .cloned();
    let total_unresolved = ranked.len();
    let deferred_count = total_unresolved.saturating_sub(cap);
    ranked.truncate(cap);

    ClearingSpaceReport {
        total_unresolved,
        lead_crux,
        parked: ranked,
        deferred_count,
        counts_by_kind,
        clear_space_ratio_bps,
        space_saturated: clear_space_ratio_bps < 4_000,
    }
}

/// Current phase of a Gendlin Focusing cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MovementState {
    ClearedSpace,
    DirectReferentAnchored,
    HandleProbing,
    Resonating,
    Asking,
    FeltShiftReceived,
    CarriedForward,
    StructureBoundLoop,
    PrematureClosureBlocked,
}

/// Direct Reference pointer holding an unresolved handle independently of provisional phrasing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectReferent {
    pub referent_handle: String,
    pub anchor_instance: String,
    pub crux_tension: String,
}

/// Concrete verifiable evidence item confirming or talking back against a candidate handle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceFacet {
    pub facet_id: String,
    pub observation: String,
    pub witness_handles: Vec<String>,
    pub supports: bool,
    pub reconciled: bool,
}

/// Candidate conceptual handle tested against the direct referent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandleCandidate {
    pub candidate_id: String,
    pub phrasing: String,
    pub rejection_reason: Option<String>,
}

/// Deterministic verdict of checking candidate handle resonance against concrete facets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResonanceVerdict {
    Resonates,
    TalksBack { resisting_facets: Vec<String> },
    Ungrounded,
    StructureBoundRepeat,
}

/// Errors returned when a Focusing invariant blocks premature closure or rejected handle reuse.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FocusingAuditError {
    PrematureClosure { reason: String },
    ReusedRejectedHandle { phrasing: String },
}

/// Proven outcome emitted when a Focusing loop achieves Carrying Forward.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CarryingForwardOutcome {
    pub referent_handle: String,
    pub winning_candidate_id: String,
    pub carried_forward_statement: String,
    pub verified_facet_handles: Vec<String>,
    pub rejected_candidate_ids: Vec<String>,
    pub execution_receipt: String,
    pub retroactive_affected_handles: Vec<String>,
}

/// Read-only diagnostic projection of an active [`FocusingProcess`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusingProcessSummary {
    pub state: MovementState,
    pub cleared_space_ratio_bps: Option<u32>,
    pub referent_handle: String,
    pub anchor_instance: String,
    pub crux_tension: String,
    pub active_handle: Option<HandleCandidate>,
    pub rejected_handles: Vec<HandleCandidate>,
    pub facets: Vec<EvidenceFacet>,
    pub supporting_facets_count: usize,
    pub resisting_facet_ids: Vec<String>,
    pub stagnant_probe_count: u32,
}

/// Stateful deterministic Focusing process linking a Direct Referent to a verified Felt Shift.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusingProcess {
    pub state: MovementState,
    #[serde(default)]
    pub cleared_space_ratio_bps: Option<u32>,
    pub referent: DirectReferent,
    pub active_handle: Option<HandleCandidate>,
    pub rejected_handles: Vec<HandleCandidate>,
    pub facets: Vec<EvidenceFacet>,
    pub stagnant_probe_count: u32,
}

fn normalize_phrasing(s: &str) -> String {
    s.chars()
        .filter(|&c| {
            c != '\0'
                && !matches!(
                    u32::from(c),
                    0x00AD
                        | 0x061C
                        | 0x180E
                        | 0x200B..=0x200F
                        | 0x202A..=0x202E
                        | 0x2060..=0x206F
                        | 0xFEFF
                        | 0xFFF9..=0xFFFB
                        | 0xE0000..=0xE007F
                )
        })
        .collect::<String>()
        .trim()
        .to_lowercase()
}

impl FocusingProcess {
    #[must_use]
    pub fn from_cleared_space(report: &ClearingSpaceReport, referent: DirectReferent) -> Self {
        Self {
            state: MovementState::ClearedSpace,
            cleared_space_ratio_bps: Some(report.clear_space_ratio_bps),
            referent,
            active_handle: None,
            rejected_handles: Vec::new(),
            facets: Vec::new(),
            stagnant_probe_count: 0,
        }
    }

    #[must_use]
    pub fn anchor(referent: DirectReferent) -> Self {
        Self {
            state: MovementState::DirectReferentAnchored,
            cleared_space_ratio_bps: None,
            referent,
            active_handle: None,
            rejected_handles: Vec::new(),
            facets: Vec::new(),
            stagnant_probe_count: 0,
        }
    }

    #[must_use]
    pub fn summary(&self) -> FocusingProcessSummary {
        let supporting_facets_count = self.facets.iter().filter(|f| f.supports).count();
        let resisting_facet_ids = self.sorted_resisting_facet_ids();
        FocusingProcessSummary {
            state: self.state,
            cleared_space_ratio_bps: self.cleared_space_ratio_bps,
            referent_handle: self.referent.referent_handle.clone(),
            anchor_instance: self.referent.anchor_instance.clone(),
            crux_tension: self.referent.crux_tension.clone(),
            active_handle: self.active_handle.clone(),
            rejected_handles: self.rejected_handles.clone(),
            facets: self.facets.clone(),
            supporting_facets_count,
            resisting_facet_ids,
            stagnant_probe_count: self.stagnant_probe_count,
        }
    }

    fn sorted_resisting_facet_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self
            .facets
            .iter()
            .filter(|f| !f.supports && !f.reconciled)
            .map(|f| f.facet_id.clone())
            .collect();
        ids.sort();
        ids
    }

    pub fn focus_referent(&mut self) {
        if self.state == MovementState::ClearedSpace {
            self.state = MovementState::DirectReferentAnchored;
        }
    }

    pub fn propose_handle(&mut self, candidate: HandleCandidate) -> Result<(), FocusingAuditError> {
        if candidate.candidate_id.trim().is_empty() || candidate.phrasing.trim().is_empty() {
            self.state = MovementState::PrematureClosureBlocked;
            return Err(FocusingAuditError::PrematureClosure {
                reason: "Candidate handle requires a non-empty candidate_id and phrasing."
                    .to_string(),
            });
        }
        let normalized = normalize_phrasing(&candidate.phrasing);
        if normalized.is_empty() {
            self.state = MovementState::PrematureClosureBlocked;
            return Err(FocusingAuditError::PrematureClosure {
                reason: "Candidate handle phrasing cannot consist solely of invisible characters."
                    .to_string(),
            });
        }
        if self
            .rejected_handles
            .iter()
            .any(|old| normalize_phrasing(&old.phrasing) == normalized)
        {
            self.state = MovementState::StructureBoundLoop;
            self.stagnant_probe_count = self.stagnant_probe_count.saturating_add(1);
            return Err(FocusingAuditError::ReusedRejectedHandle {
                phrasing: candidate.phrasing,
            });
        }

        // Re-proposing the identical already-active unrejected handle is idempotent (`FP-61`):
        // return `Ok(())` without incrementing `stagnant_probe_count` or locking into `StructureBoundLoop`.
        if let Some(prev) = self.active_handle.as_ref()
            && normalize_phrasing(&prev.phrasing) == normalized
        {
            return Ok(());
        }

        self.stagnant_probe_count = 0;
        self.state = MovementState::HandleProbing;
        self.active_handle = Some(candidate);
        Ok(())
    }

    pub fn reject_active_handle(&mut self, why_it_misses: impl Into<String>) {
        if let Some(mut current) = self.active_handle.take() {
            current.rejection_reason = Some(why_it_misses.into());
            self.rejected_handles.push(current);
        }
        self.stagnant_probe_count = 0;
        self.state = MovementState::DirectReferentAnchored;
    }

    pub fn attach_facet(&mut self, facet: EvidenceFacet) {
        if facet.facet_id.trim().is_empty() || facet.observation.trim().is_empty() {
            return;
        }
        let is_counter_talk_back = !facet.supports && !facet.reconciled;
        let progressed = if let Some(existing) = self
            .facets
            .iter_mut()
            .find(|f| f.facet_id == facet.facet_id)
        {
            let changed = (!existing.reconciled && facet.reconciled)
                || (!existing.supports && facet.supports)
                || is_counter_talk_back;
            *existing = facet;
            changed
        } else {
            self.facets.push(facet);
            true
        };

        if is_counter_talk_back {
            self.stagnant_probe_count = 0;
            if matches!(
                self.state,
                MovementState::Asking
                    | MovementState::FeltShiftReceived
                    | MovementState::StructureBoundLoop
                    | MovementState::PrematureClosureBlocked
            ) {
                self.state = MovementState::Resonating;
            }
        } else if self.state == MovementState::StructureBoundLoop && progressed {
            self.stagnant_probe_count = 0;
            self.state = MovementState::Resonating;
        }
    }

    #[must_use]
    pub fn check_resonance(&mut self) -> ResonanceVerdict {
        if self.state == MovementState::StructureBoundLoop {
            return ResonanceVerdict::StructureBoundRepeat;
        }
        if self.active_handle.is_none() {
            return ResonanceVerdict::Ungrounded;
        }

        let resisting = self.sorted_resisting_facet_ids();
        if !resisting.is_empty() {
            self.state = MovementState::Resonating;
            return ResonanceVerdict::TalksBack {
                resisting_facets: resisting,
            };
        }
        if !self.facets.iter().any(|f| f.supports) {
            self.state = MovementState::PrematureClosureBlocked;
            return ResonanceVerdict::Ungrounded;
        }

        self.state = MovementState::Asking;
        ResonanceVerdict::Resonates
    }

    pub fn receive_felt_shift(
        &mut self,
        execution_receipt: impl Into<String>,
    ) -> Result<String, FocusingAuditError> {
        let receipt = execution_receipt.into();
        if receipt.trim().is_empty() {
            self.state = MovementState::PrematureClosureBlocked;
            return Err(FocusingAuditError::PrematureClosure {
                reason: "Carrying Forward requires a non-empty execution receipt witnessing the felt shift."
                    .to_string(),
            });
        }

        match self.check_resonance() {
            ResonanceVerdict::Resonates => {
                self.state = MovementState::FeltShiftReceived;
                Ok(receipt)
            }
            ResonanceVerdict::TalksBack { resisting_facets } => {
                self.state = MovementState::PrematureClosureBlocked;
                Err(FocusingAuditError::PrematureClosure {
                    reason: format!(
                        "Responsive order talks back: unresolved falsifying facets {resisting_facets:?} still refute candidate."
                    ),
                })
            }
            ResonanceVerdict::Ungrounded => {
                self.state = MovementState::PrematureClosureBlocked;
                Err(FocusingAuditError::PrematureClosure {
                    reason: "No supporting concrete evidence facet verifies candidate handle."
                        .to_string(),
                })
            }
            ResonanceVerdict::StructureBoundRepeat => Err(FocusingAuditError::PrematureClosure {
                reason: "Stopped structure-bound repeat cannot be carried forward without new facet differentiation."
                    .to_string(),
            }),
        }
    }

    pub fn carry_forward(
        &mut self,
        execution_receipt: impl Into<String>,
        carried_forward_statement: impl Into<String>,
        retroactive_affected_handles: Vec<String>,
    ) -> Result<CarryingForwardOutcome, FocusingAuditError> {
        if self.state == MovementState::CarriedForward {
            return Err(FocusingAuditError::PrematureClosure {
                reason: "Focusing process has already been carried forward.".to_string(),
            });
        }
        let statement = carried_forward_statement.into();
        if statement.trim().is_empty() {
            self.state = MovementState::PrematureClosureBlocked;
            return Err(FocusingAuditError::PrematureClosure {
                reason: "Carrying Forward requires a non-empty carried_forward_statement."
                    .to_string(),
            });
        }
        let receipt = self.receive_felt_shift(execution_receipt)?;
        let winning_candidate_id = self
            .active_handle
            .as_ref()
            .map_or_default(|h| h.candidate_id.clone());
        let verified_facet_handles: Vec<String> = self
            .facets
            .iter()
            .filter(|f| f.supports && !f.facet_id.trim().is_empty())
            .map(|f| f.facet_id.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        let mut affected = BTreeSet::new();
        if !self.referent.referent_handle.trim().is_empty() {
            affected.insert(self.referent.referent_handle.clone());
        }
        for h in retroactive_affected_handles {
            let trimmed = h.trim();
            if !trimmed.is_empty() {
                affected.insert(trimmed.to_string());
            }
        }

        self.state = MovementState::CarriedForward;
        Ok(CarryingForwardOutcome {
            referent_handle: self.referent.referent_handle.clone(),
            winning_candidate_id,
            carried_forward_statement: statement,
            verified_facet_handles,
            rejected_candidate_ids: self
                .rejected_handles
                .iter()
                .map(|h| h.candidate_id.clone())
                .collect(),
            execution_receipt: receipt,
            retroactive_affected_handles: affected.into_iter().collect(),
        })
    }
}

/// Asymmetric crossing between two concrete facets (*TAE Steps 8 & 11*).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FacetCrossing {
    pub primary_facet_id: String,
    pub lens_facet_id: String,
    pub shared_anchors: Vec<String>,
    pub inherent_link: String,
    pub emergent_pattern: String,
}

/// Cross two concrete [`EvidenceFacet`] records by intersecting exact witness handles.
#[must_use]
pub fn cross_facets(
    primary: &EvidenceFacet,
    lens: &EvidenceFacet,
    inherent_link: impl Into<String>,
    emergent_pattern: impl Into<String>,
) -> FacetCrossing {
    let primary_set: BTreeSet<&str> = primary
        .witness_handles
        .iter()
        .map(|h| h.trim())
        .filter(|h| !h.is_empty())
        .collect();
    let shared_anchors: Vec<String> = lens
        .witness_handles
        .iter()
        .map(|h| h.trim())
        .filter(|h| !h.is_empty() && primary_set.contains(*h))
        .map(str::to_string)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    FacetCrossing {
        primary_facet_id: primary.facet_id.clone(),
        lens_facet_id: lens.facet_id.clone(),
        shared_anchors,
        inherent_link: inherent_link.into(),
        emergent_pattern: emergent_pattern.into(),
    }
}

/// Structural representation of an Ann Weiser Cornell *Tangle*.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CornellTangle {
    pub pole_a_handle: String,
    pub protective_concern_a: String,
    pub scope_a: String,
    pub pole_b_handle: String,
    pub protective_concern_b: String,
    pub scope_b: String,
}

/// Non-erasing synthesis generated by stepping into *Self-in-Presence*.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisidentifiedStance {
    pub disidentified_a: String,
    pub disidentified_b: String,
    pub synthesis_statement: String,
    pub preserved_handles: Vec<String>,
}

/// Untangle two colliding rules/constraints cleanly by scoping both protective concerns.
#[must_use]
pub fn untangle_conflict(tangle: &CornellTangle) -> DisidentifiedStance {
    let preserved_handles: Vec<String> = [tangle.pole_a_handle.trim(), tangle.pole_b_handle.trim()]
        .into_iter()
        .filter(|p| !p.is_empty())
        .map(str::to_string)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    DisidentifiedStance {
        disidentified_a: format!(
            "Notice without fusion ({}): within {}, it protects against: {}",
            tangle.pole_a_handle, tangle.scope_a, tangle.protective_concern_a
        ),
        disidentified_b: format!(
            "Notice without fusion ({}): within {}, it protects against: {}",
            tangle.pole_b_handle, tangle.scope_b, tangle.protective_concern_b
        ),
        synthesis_statement: format!(
            "Neither constraint is discarded: apply {} for {}; apply {} for {}.",
            tangle.pole_a_handle, tangle.scope_a, tangle.pole_b_handle, tangle.scope_b
        ),
        preserved_handles,
    }
}

/// 7-stage Wisconsin Experiencing (EXP) Scale mapped to deterministic graph and receipt observables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpStage {
    Stage1Detached,
    Stage2Intellectualized,
    Stage3EventBound,
    Stage4DirectCrux,
    Stage5PurposefulFocusing,
    Stage6FeltShift,
    Stage7IntegrativeSpringboard,
}

impl ExpStage {
    #[must_use]
    pub const fn level(self) -> u8 {
        match self {
            Self::Stage1Detached => 1,
            Self::Stage2Intellectualized => 2,
            Self::Stage3EventBound => 3,
            Self::Stage4DirectCrux => 4,
            Self::Stage5PurposefulFocusing => 5,
            Self::Stage6FeltShift => 6,
            Self::Stage7IntegrativeSpringboard => 7,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stage1Detached => "stage_1_detached",
            Self::Stage2Intellectualized => "stage_2_intellectualized",
            Self::Stage3EventBound => "stage_3_event_bound",
            Self::Stage4DirectCrux => "stage_4_direct_crux",
            Self::Stage5PurposefulFocusing => "stage_5_purposeful_focusing",
            Self::Stage6FeltShift => "stage_6_felt_shift",
            Self::Stage7IntegrativeSpringboard => "stage_7_integrative_springboard",
        }
    }
}

/// Strictly structural inputs for [`assess_exp_stage`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct StructuralProcessEvidence {
    pub handle: Option<String>,
    pub anchored_handles_count: usize,
    pub failure_handles_count: usize,
    pub crux_defined: bool,
    pub rejected_formulations_count: usize,
    pub facets_checked: usize,
    pub talk_back_resolved: bool,
    pub stopped_repeat_count: u32,
    pub felt_shift_verified: bool,
    pub execution_receipt_present: bool,
    pub cross_domain_generalized: bool,
    pub audit_verdict_ignored: bool,
    #[serde(default)]
    pub closure_claimed: bool,
}

/// Deterministic EXP assessment and risk diagnosis paired with a concrete deepening action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpAssessment {
    pub stage: ExpStage,
    pub stage_level: u8,
    pub premature_closure_risk: bool,
    pub structure_bound_loop: bool,
    pub enforcement_gap_risk: bool,
    pub focusing_alpha_present: bool,
    pub next_deepening_move: String,
}

/// Deterministically classify process depth on the Gendlin / Klein EXP 1-7 scale.
/// `premature_closure_risk` is gated strictly on `ev.closure_claimed == true` (`FP-61`)
/// so turn-1 read-only queries never emit false premature-closure alarms.
#[must_use]
pub fn assess_exp_stage(ev: &StructuralProcessEvidence) -> ExpAssessment {
    let structure_bound_loop = ev.stopped_repeat_count >= 2 && !ev.execution_receipt_present;
    let enforcement_gap_risk = ev.audit_verdict_ignored;

    let stage =
        if ev.anchored_handles_count == 0 && !ev.crux_defined && ev.failure_handles_count == 0 {
            ExpStage::Stage1Detached
        } else if structure_bound_loop {
            ExpStage::Stage3EventBound
        } else if ev.felt_shift_verified
            && ev.talk_back_resolved
            && ev.execution_receipt_present
            && ev.facets_checked >= 1
            && !enforcement_gap_risk
        {
            if ev.cross_domain_generalized || ev.facets_checked >= 2 {
                ExpStage::Stage7IntegrativeSpringboard
            } else {
                ExpStage::Stage6FeltShift
            }
        } else if ev.crux_defined
            && (ev.facets_checked >= 1 || ev.rejected_formulations_count >= 1)
            && (!ev.closure_claimed || ev.talk_back_resolved)
        {
            ExpStage::Stage5PurposefulFocusing
        } else if ev.crux_defined {
            ExpStage::Stage4DirectCrux
        } else if ev.failure_handles_count >= 1 {
            ExpStage::Stage3EventBound
        } else {
            ExpStage::Stage2Intellectualized
        };

    let unverified_closure_claim = ev.closure_claimed
        && (!ev.execution_receipt_present || !ev.talk_back_resolved || stage.level() <= 2);
    let premature_closure_risk = unverified_closure_claim;
    let focusing_alpha_present = stage.level() >= 5 && !unverified_closure_claim;

    let target = ev.handle.as_deref().unwrap_or("<target-handle>");
    let next_deepening_move = match stage {
        ExpStage::Stage1Detached | ExpStage::Stage2Intellectualized => format!(
            "Anchor {target} to concrete file/failure handles and run causal_walk before treating claim as settled."
        ),
        ExpStage::Stage3EventBound => format!(
            "Step back from repeated retries on {target}; name the exact paradoxical crux before choosing a fix."
        ),
        ExpStage::Stage4DirectCrux => format!(
            "Attach concrete test/file facets to {target} and check for falsifying talk-back."
        ),
        ExpStage::Stage5PurposefulFocusing => format!(
            "Resolve remaining talk-back checks on {target} and record the verified execution receipt via remember/curate."
        ),
        ExpStage::Stage6FeltShift => format!(
            "Cross verified facets of {target} via GhostLink (propose/weave) to test wider invariant generalization."
        ),
        ExpStage::Stage7IntegrativeSpringboard => format!(
            "Integrative invariant verified for {target}; monitor Anchor Watch for future drift."
        ),
    };

    ExpAssessment {
        stage,
        stage_level: stage.level(),
        premature_closure_risk,
        structure_bound_loop,
        enforcement_gap_risk,
        focusing_alpha_present,
        next_deepening_move,
    }
}

fn compact_single_line(input: &str, max_chars: usize) -> String {
    let collapsed = input.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        collapsed
    } else {
        let truncated: String = collapsed
            .chars()
            .take(max_chars.saturating_sub(3))
            .collect();
        format!("{truncated}...")
    }
}
