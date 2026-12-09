//! # Gendlin Focusing & Philosophy of the Implicit
//!
//! Deterministic, zero-vector cognitive process machinery grounded in Eugene T.
//! Gendlin's Philosophy of the Implicit, Focusing six-movement protocol,
//! *Experiencing and the Creation of Meaning* (1962), *A Process Model* (1997),
//! Thinking at the Edge (TAE, Gendlin & Hendricks 2004), and the Wisconsin
//! Experiencing (EXP) Scale (Klein, Mathieu, Gendlin, & Kiesler 1969/1986),
//! together with complementary clinical and cognitive work by Carl Rogers,
//! Mary Hendricks-Gendlin, Ann Weiser Cornell & Barbara McGavin, Akira Ikemi,
//! Claire Petitmengin & Francisco Varela, Michael Polanyi, Hubert Dreyfus &
//! Terry Winograd, Peter Levine, Martin Conway, and Endel Tulving.
//!
//! ## Why This Module Exists in Vestige
//!
//! Coding agents routinely fail in two predictable Gendlinian ways:
//!
//! 1. **Structure-bound stopped processes (*leafing*)**: when an expected
//!    environmental outcome fails to occur, the agent reiterates the same failed
//!    command or assertion over static representations instead of addressing the
//!    underlying blockage (`fail-*` without a `closed_by` edge).
//! 2. **Premature closure on ungrounded formulations**: fluent statistical text
//!    rushes to conceptual labels or closure claims without checking fit against
//!    concrete evidence facets that can "talk back" (the Responsive Order).
//!
//! This module operationalizes Gendlin's non-representational discipline strictly
//! using exact Strata handles, concrete evidence facets, structural graph counts,
//! and verified execution receipts, with zero vectors, zero embeddings, and zero
//! semantic guesswork.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Current Gendlin Focusing protocol algorithm version recorded in inventory outputs.
pub const FOCUSING_PROTOCOL_VERSION: &str = "gendlin-focusing-v1";

/// Honest epistemic boundary attached to structural Focusing diagnostics.
pub const FOCUSING_CLAIM_BOUNDARY: &str = "Focusing inventories and EXP stage assessments classify recorded graph handles, labile anchors, conflict slots, and execution receipts deterministically. They identify unresolved blockages and ungrounded claims without embeddings, LLMs, or causal certainty claims.";

// ============================================================================
// 1. CLEARING A SPACE (CAS) & CORNELL PARTS VS. FELT CRUXES
// ============================================================================

/// Category of unresolved concern inventoried during *Clearing a Space*.
///
/// Follows Ann Weiser Cornell & Barbara McGavin's distinction between
/// protective repeating patterns ("parts" / stopped loops / tangles) and
/// open holistic felt cruxes (`Labile` or uncomposed unresolved states), alongside
/// Peter Levine's titration principle and Masicampo & Baumeister's (2011)
/// plan-externalization discharge of Zeigarnik interference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConcernKind {
    /// Repeated stoppage without a `closed_by` resolution (Gendlin's *leafing*).
    StoppedProcess,
    /// Two protective rules or slots competing without non-erasing synthesis (Cornell *Tangle*).
    TangleConflict,
    /// Single open unresolved edge: `Labile` drifted anchor, unwoven hypothesis, or unverified claim.
    OpenFeltCrux,
    /// Deferred commitment parked outside active attention until context triggers it.
    DormantIntention,
}

impl ConcernKind {
    /// Deterministic triage weight matching Gendlin & Levine titration priority.
    #[must_use]
    pub const fn triage_weight(self) -> u32 {
        match self {
            Self::StoppedProcess => 400,
            Self::TangleConflict => 300,
            Self::OpenFeltCrux => 200,
            Self::DormantIntention => 100,
        }
    }

    /// Canonical snake_case identifier.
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
    /// Exact addressable handle in Strata (`mem-...`, `fail-...`, `hyp-...`, or intention id).
    pub handle: String,
    /// Structural classification of the concern.
    pub kind: ConcernKind,
    /// Compact label naming the edge at a safe distance ("something in me...").
    pub label: String,
    /// Exact recurrence count (`>= 1` for recurring stoppages; `1` otherwise).
    pub repeat_count: u32,
    /// Exact anchor paths or tags associated with this concern (sorted deterministically).
    pub anchors: Vec<String>,
    /// Optional conflict partner handle when `kind == ConcernKind::TangleConflict`.
    pub counterpart_handle: Option<String>,
}

/// One concern parked outside working focus with an explicit handle & recommended movement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParkedConcern {
    /// Exact addressable handle in Strata.
    pub handle: String,
    /// Concern category.
    pub kind: ConcernKind,
    /// Deterministic priority score (higher = inspect/untangle sooner).
    pub priority_score: u32,
    /// Distance-framed label separating self-in-presence from fused urgency.
    pub distanced_label: String,
    /// Underlying recurrence count.
    pub repeat_count: u32,
    /// Concrete file/symbol anchors attached to this item.
    pub anchors: Vec<String>,
    /// Conflicting partner handle if this item participates in a tangle.
    pub counterpart_handle: Option<String>,
    /// Suggested next deterministic Vestige call.
    pub next_step: String,
}

/// Read-only titrated result of Gendlin's Movement 1 (*Clearing a Space*).
///
/// Parking unresolved goals/stoppages at an external addressable distance
/// prevents working-memory saturation without erasing any underlying record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClearingSpaceReport {
    /// Total unresolved items observed across categories.
    pub total_unresolved: usize,
    /// Highest-priority actionable concern selected for immediate Focusing attention
    /// (prefers non-dormant stoppages/tangles/open cruxes before dormant intentions).
    pub lead_crux: Option<ParkedConcern>,
    /// Number of items surfaced cleanly under the titration budget.
    pub parked: Vec<ParkedConcern>,
    /// Number of remaining lower-priority items left safely outside the window.
    pub deferred_count: usize,
    /// Counts by [`ConcernKind`] key (ordered deterministically via `BTreeMap`).
    pub counts_by_kind: BTreeMap<String, usize>,
    /// Fixed-point "clear space" availability in basis points (`0..=10_000`),
    /// where `10_000` indicates zero active stoppages/tangles/open cruxes.
    pub clear_space_ratio_bps: u32,
    /// Whether immediate grounding is needed before starting fresh synthesis.
    pub space_saturated: bool,
}

/// Deterministically park unresolved concerns outside immediate attention up to `titration_cap`.
///
/// Ordering is strictly deterministic: priority score descending (category triage weight
/// plus bounded repeat amplification), then ascending handle order so ties never depend
/// on hash randomization or storage insertion quirks.
#[must_use]
pub fn clear_a_space(candidates: &[SpaceCandidate], titration_cap: usize) -> ClearingSpaceReport {
    let cap = titration_cap.max(1);
    let mut deduped: BTreeMap<(String, ConcernKind), SpaceCandidate> = BTreeMap::new();
    for item in candidates {
        let trimmed_handle = item.handle.trim();
        if trimmed_handle.is_empty() {
            continue;
        }
        let key = (trimmed_handle.to_string(), item.kind);
        deduped
            .entry(key)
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
            .or_insert_with(|| {
                let mut cloned = item.clone();
                cloned.handle = trimmed_handle.to_string();
                cloned
            });
    }

    let mut counts_by_kind: BTreeMap<String, usize> = BTreeMap::new();
    let mut ranked: Vec<ParkedConcern> = Vec::with_capacity(deduped.len());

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

        let mut sorted_anchors: BTreeSet<String> = BTreeSet::new();
        for a in &item.anchors {
            if !a.trim().is_empty() {
                sorted_anchors.insert(a.clone());
            }
        }

        let next_step = match item.kind {
            ConcernKind::StoppedProcess => format!(
                "Run causal_walk(action=\"walk\", from_handle=\"{}\") before retrying to break the stopped leafing loop.",
                item.handle
            ),
            ConcernKind::TangleConflict => match &item.counterpart_handle {
                Some(other) => format!(
                    "Inspect both poles with recall(handle=\"{}\") and recall(handle=\"{other}\") to scope conditions instead of erasing either invariant.",
                    item.handle
                ),
                None => format!(
                    "Inspect conflicting invariant via recall(handle=\"{}\") and isolate scope boundaries.",
                    item.handle
                ),
            },
            ConcernKind::OpenFeltCrux => format!(
                "Probe handle resonance against concrete test/file facets via recall(handle=\"{}\") before sealing any claim.",
                item.handle
            ),
            ConcernKind::DormantIntention => format!(
                "Leave deferred until context triggers or verify completion via session(action=\"complete_intention\", id=\"{}\").",
                item.handle
            ),
        };

        let distanced_label = format!(
            "[{} parked @ distance] {}",
            item.kind.as_str(),
            compact_single_line(&item.label, 140)
        );

        ranked.push(ParkedConcern {
            handle: item.handle.clone(),
            kind: item.kind,
            priority_score,
            distanced_label,
            repeat_count: item.repeat_count.max(1),
            anchors: sorted_anchors.into_iter().collect(),
            counterpart_handle: item.counterpart_handle.clone(),
            next_step,
        });
    }

    ranked.sort_by(|a, b| {
        b.priority_score
            .cmp(&a.priority_score)
            .then_with(|| a.handle.cmp(&b.handle))
    });

    let lead_crux = ranked
        .iter()
        .find(|p| p.kind != ConcernKind::DormantIntention)
        .or_else(|| ranked.first())
        .cloned();
    let total_unresolved = ranked.len();
    let deferred_count = total_unresolved.saturating_sub(cap);
    ranked.truncate(cap);

    // Dormant intentions are explicitly deferred outside active attention and must not
    // saturate working space. Compute burden over the active working window (top `cap`
    // non-dormant concerns) against a 2_000-point attention ceiling.
    let weighted_burden: u64 = ranked
        .iter()
        .filter(|p| p.kind != ConcernKind::DormantIntention)
        .map(|p| u64::from(p.priority_score))
        .fold(0_u64, u64::saturating_add);
    let penalty_bps = (weighted_burden.saturating_mul(5)).min(10_000);
    let penalty_u32 = u32::try_from(penalty_bps).unwrap_or(10_000);
    let clear_space_ratio_bps = 10_000_u32.saturating_sub(penalty_u32);
    let space_saturated = clear_space_ratio_bps < 4_000;

    ClearingSpaceReport {
        total_unresolved,
        lead_crux,
        parked: ranked,
        deferred_count,
        counts_by_kind,
        clear_space_ratio_bps,
        space_saturated,
    }
}

// ============================================================================
// 2. SIX-MOVEMENT ZIG-ZAG RESONANCE & TAE PROTOCOL STATE MACHINE
// ============================================================================

/// Current phase of a Gendlin Focusing cycle (*Focusing* Ch. 4 + *TAE* Steps 1–14).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MovementState {
    /// Movement 1: Unresolved noise has been inventoried and set at a safe distance.
    ClearedSpace,
    /// Movement 2 (+ TAE Step 1): Anchored to a concrete unresolved handle & edge tension.
    DirectReferentAnchored,
    /// Movement 3 (+ TAE Steps 3–4): Testing candidate conceptual handles (prior rejected terms tracked).
    HandleProbing,
    /// Movement 4: Zig-zagging between handle formulation and independent evidence facets.
    Resonating,
    /// Movement 5: Resonance verified without unresolved talk-back; open question asked into edge.
    Asking,
    /// Movement 6: Palpable resolution confirmed by verifying evidence without suppression.
    FeltShiftReceived,
    /// *A Process Model* carrying-forward completed: new formulation linked without mutating old bytes.
    CarriedForward,
    /// Blocked in *leafing*: repeated candidate attempts without adding facets or altering crux.
    StructureBoundLoop,
    /// Refused attempted transition into resolution without supporting facet or unresolved talk-back.
    PrematureClosureBlocked,
}

/// *Direct Reference* pointer (*Experiencing and the Creation of Meaning*, pp. 91–100).
///
/// Holds an unresolved handle independently of provisional phrasing so failed guesses
/// can be rejected without losing the referent itself.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectReferent {
    /// Exact unresolved handle in Strata (`fail-...`, `mem-...`, or code anchor).
    pub referent_handle: String,
    /// Concrete real-life failure/observation instance (*TAE Step 1*).
    pub anchor_instance: String,
    /// Explicit paradox or tension where existing rules collide (*TAE Step 2: "x and also not x"*).
    pub crux_tension: String,
}

/// A concrete verifiable evidence item that can either confirm or "talk back" against a handle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceFacet {
    /// Exact handle or artifact identifier of the concrete instance (*TAE Step 6 Facet*).
    pub facet_id: String,
    /// Concrete observation summary (not an abstract opinion).
    pub observation: String,
    /// Exact handles touched by this observation (files, symbols, memory ids, receipt ids).
    pub witness_handles: Vec<String>,
    /// Whether this facet supports (`true`) or falsifies / talks back (`false`) to the active handle.
    pub supports: bool,
    /// Whether any prior talk-back discrepancy has been explicitly resolved (`true` if reconciled).
    pub reconciled: bool,
}

/// A candidate conceptual handle tested against the direct referent (*Movement 3 + TAE Step 3–4*).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandleCandidate {
    /// Identifier of this handle proposal.
    pub candidate_id: String,
    /// Provisional wording / diagnosis / architectural framing.
    pub phrasing: String,
    /// Optional explicit rejection note if this standard term failed to capture the referent (*TAE Step 3*).
    pub rejection_reason: Option<String>,
}

/// Deterministic verdict of checking candidate handle resonance against concrete facets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResonanceVerdict {
    /// At least one supporting facet confirms the handle AND zero active `talks_back` facets remain.
    Resonates,
    /// At least one concrete facet actively contradicts / *talks back* (`Gol 2157`: Responsive Order).
    TalksBack {
        /// Handles of facets refusing this formulation.
        resisting_facets: Vec<String>,
    },
    /// Insufficient concrete evidence attached yet (guards against premature closure).
    Ungrounded,
    /// Attempted repeat of an already-rejected formulation or identical unmutated retry (*leafing*).
    StructureBoundRepeat,
}

/// Errors returned when a Focusing invariant prevents premature closure or unanchored leaps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FocusingAuditError {
    /// Cannot jump to a Felt Shift without verified positive resonance and zero active talk-back.
    PrematureClosure {
        /// Exact explanation of missing evidence or unresolved counter-facet.
        reason: String,
    },
    /// Candidate wording matches a previously rejected handle without new evidence (*TAE Step 3*).
    ReusedRejectedHandle {
        /// The rejected formulation text.
        phrasing: String,
    },
}

/// Proven outcome emitted when a Focusing loop achieves *Carrying Forward* (*APM* Ch. IV-A).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CarryingForwardOutcome {
    /// Exact referent handle that was unclear/stuck.
    pub referent_handle: String,
    /// Winning handle id that passed zig-zag resonance.
    pub winning_candidate_id: String,
    /// Fresh formulation carried forward from the referent.
    pub carried_forward_statement: String,
    /// Supporting concrete facet handles establishing fit.
    pub verified_facet_handles: Vec<String>,
    /// Prior candidate handles explicitly rejected along the way (preserved for provenance).
    pub rejected_candidate_ids: Vec<String>,
    /// Execution receipt id witnessing the physical/deterministic shift (`closes` + `explicates`).
    pub execution_receipt: String,
    /// Handles whose retroactive significance changes in the `theta`-chain (*APM* pp. 72–73).
    pub retroactive_affected_handles: Vec<String>,
}

/// Read-only diagnostic projection of an active [`FocusingProcess`] exposing every
/// Direct Referent, handle proposal/rejection, and concrete evidence facet field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusingProcessSummary {
    /// Current state in the 6-movement cycle.
    pub state: MovementState,
    /// Cleared-space basis-point ratio captured at Movement 1 entry when started via [`FocusingProcess::from_cleared_space`].
    pub cleared_space_ratio_bps: Option<u32>,
    /// Exact unresolved handle in Strata.
    pub referent_handle: String,
    /// Concrete failure/observation instance (*TAE Step 1*).
    pub anchor_instance: String,
    /// Explicit paradox or tension (*TAE Step 2*).
    pub crux_tension: String,
    /// Active candidate phrasing under resonance testing.
    pub active_handle: Option<HandleCandidate>,
    /// Explicitly rejected formulations with recorded insufficiency reasons (*TAE Step 3*).
    pub rejected_handles: Vec<HandleCandidate>,
    /// Concrete supporting and resisting facets with observations and witness handles (*TAE Step 6*).
    pub facets: Vec<EvidenceFacet>,
    /// Count of supporting concrete facets currently attached.
    pub supporting_facets_count: usize,
    /// Handles of unreconciled falsifying facets currently talking back.
    pub resisting_facet_ids: Vec<String>,
    /// Consecutive stagnant retries without facet differentiation.
    pub stagnant_probe_count: u32,
}

/// Stateful deterministic Focusing process linking a Direct Referent to a verified Felt Shift.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusingProcess {
    /// Current state in the 6-movement cycle.
    pub state: MovementState,
    /// Cleared-space availability recorded when transitioned from Movement 1.
    #[serde(default)]
    pub cleared_space_ratio_bps: Option<u32>,
    /// Direct referent anchored in Strata.
    pub referent: DirectReferent,
    /// Active candidate handle currently being resonated.
    pub active_handle: Option<HandleCandidate>,
    /// Explicitly rejected formulations (*TAE Step 3*: prevents semantic snapping).
    pub rejected_handles: Vec<HandleCandidate>,
    /// Concrete facets attached to test fit and permit *talk-back* (*TAE Step 6*).
    pub facets: Vec<EvidenceFacet>,
    /// Consecutive un-evidenced handle retries without facet progression.
    pub stagnant_probe_count: u32,
}

impl FocusingProcess {
    /// Movement 1 -> 2 bridge: begin a Focusing process from a completed *Clearing a Space*
    /// inventory with a chosen Direct Referent ready for attention.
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

    /// Anchor a new Focusing process directly to an unresolved handle & factual tension.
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

    /// Produce a deterministic read-only diagnostic projection of this process.
    #[must_use]
    pub fn summary(&self) -> FocusingProcessSummary {
        let supporting_facets_count = self.facets.iter().filter(|f| f.supports).count();
        let mut resisting_facet_ids: Vec<String> = self
            .facets
            .iter()
            .filter(|f| !f.supports && !f.reconciled)
            .map(|f| f.facet_id.clone())
            .collect();
        resisting_facet_ids.sort();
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

    /// Transition from `ClearedSpace` (Movement 1) to `DirectReferentAnchored` (Movement 2).
    pub fn focus_referent(&mut self) {
        if self.state == MovementState::ClearedSpace {
            self.state = MovementState::DirectReferentAnchored;
        }
    }

    /// Movement 3 / TAE Step 3: propose a candidate handle. Rejecting a prior standard term
    /// records its insufficiency explicitly and forbids re-submitting identical rejected text.
    pub fn propose_handle(&mut self, candidate: HandleCandidate) -> Result<(), FocusingAuditError> {
        if candidate.candidate_id.trim().is_empty() || candidate.phrasing.trim().is_empty() {
            self.state = MovementState::PrematureClosureBlocked;
            return Err(FocusingAuditError::PrematureClosure {
                reason: "Candidate handle requires a non-empty candidate_id and phrasing."
                    .to_string(),
            });
        }
        let normalized = candidate.phrasing.trim().to_ascii_lowercase();
        if self
            .rejected_handles
            .iter()
            .any(|old| old.phrasing.trim().to_ascii_lowercase() == normalized)
        {
            self.state = MovementState::StructureBoundLoop;
            self.stagnant_probe_count = self.stagnant_probe_count.saturating_add(1);
            return Err(FocusingAuditError::ReusedRejectedHandle {
                phrasing: candidate.phrasing,
            });
        }

        if let Some(prev) = self.active_handle.as_ref()
            && prev.phrasing.trim().to_ascii_lowercase() == normalized
        {
            self.stagnant_probe_count = self.stagnant_probe_count.saturating_add(1);
            if self.stagnant_probe_count >= 2 {
                self.state = MovementState::StructureBoundLoop;
            }
        } else {
            self.stagnant_probe_count = 0;
            self.state = MovementState::HandleProbing;
        }
        self.active_handle = Some(candidate);
        Ok(())
    }

    /// Explicitly reject the active candidate handle (*TAE Step 3: "that's not what I meant"*),
    /// returning attention to the referent blank (`...`).
    pub fn reject_active_handle(&mut self, why_it_misses: impl Into<String>) {
        if let Some(mut current) = self.active_handle.take() {
            current.rejection_reason = Some(why_it_misses.into());
            self.rejected_handles.push(current);
        }
        self.stagnant_probe_count = 0;
        self.state = MovementState::DirectReferentAnchored;
    }

    /// Attach a concrete factual facet (*TAE Step 6*).
    ///
    /// Genuine new evidence (a new `facet_id`, a newly supporting facet, a newly reconciled
    /// counter-facet, or fresh falsifying talk-back) unwedges `StructureBoundLoop` into
    /// `Resonating`, and any unreconciled counter-facet revokes premature `Asking` or
    /// `FeltShiftReceived` certainty immediately.
    pub fn attach_facet(&mut self, facet: EvidenceFacet) {
        if facet.facet_id.trim().is_empty() {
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

    /// Movement 4: test Handle <-> Felt-Sense resonance via concrete facets.
    ///
    /// Enforces Gendlin's Responsive Order (`gol_2157.html`) and blocks quick conceptual
    /// answers (`arXiv:2605.15000`): a handle NEVER resonates if any unreconciled facet talks back,
    /// nor if zero concrete verifying facets support it.
    #[must_use]
    pub fn check_resonance(&mut self) -> ResonanceVerdict {
        if self.active_handle.is_none() || self.state == MovementState::StructureBoundLoop {
            return if self.state == MovementState::StructureBoundLoop {
                ResonanceVerdict::StructureBoundRepeat
            } else {
                ResonanceVerdict::Ungrounded
            };
        }

        let mut resisting: Vec<String> = self
            .facets
            .iter()
            .filter(|f| !f.supports && !f.reconciled)
            .map(|f| f.facet_id.clone())
            .collect();
        resisting.sort();

        if !resisting.is_empty() {
            self.state = MovementState::Resonating;
            return ResonanceVerdict::TalksBack {
                resisting_facets: resisting,
            };
        }

        let has_supporting = self.facets.iter().any(|f| f.supports);
        if !has_supporting {
            self.state = MovementState::PrematureClosureBlocked;
            return ResonanceVerdict::Ungrounded;
        }

        self.state = MovementState::Asking;
        ResonanceVerdict::Resonates
    }

    /// Movement 6: receive and verify the palpable *Felt Shift* once resonance holds and an
    /// execution receipt witnesses resolution without suppressing counter-evidence.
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

    /// Movements 5–6 -> Carrying Forward: verify execution receipt + concrete fit and seal
    /// a non-destructive retroactive outcome.
    pub fn carry_forward(
        &mut self,
        execution_receipt: impl Into<String>,
        carried_forward_statement: impl Into<String>,
        retroactive_affected_handles: Vec<String>,
    ) -> Result<CarryingForwardOutcome, FocusingAuditError> {
        let statement = carried_forward_statement.into();
        if statement.trim().is_empty() {
            self.state = MovementState::PrematureClosureBlocked;
            return Err(FocusingAuditError::PrematureClosure {
                reason: "Carrying Forward requires a non-empty carried_forward_statement."
                    .to_string(),
            });
        }
        let receipt = self.receive_felt_shift(execution_receipt)?;

        let winning_id = self
            .active_handle
            .as_ref()
            .map_or_default(|h| h.candidate_id.clone());
        let mut verified_facet_handles: BTreeSet<String> = BTreeSet::new();
        for f in &self.facets {
            if f.supports && !f.facet_id.trim().is_empty() {
                verified_facet_handles.insert(f.facet_id.clone());
            }
        }
        let mut affected: BTreeSet<String> = BTreeSet::new();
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
            winning_candidate_id: winning_id,
            carried_forward_statement: statement,
            verified_facet_handles: verified_facet_handles.into_iter().collect(),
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

// ============================================================================
// 3. TAE FACET CROSSING & INHERENT SHARED-MIDDLE EXTRACTION
// ============================================================================

/// Asymmetric crossing between two concrete facets (*TAE Steps 8 & 11*, *APM* `gol_2166.html`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FacetCrossing {
    /// First facet viewed through the lens of the second.
    pub primary_facet_id: String,
    /// Second facet acting as the lens.
    pub lens_facet_id: String,
    /// Exact shared anchor handles bridging the two facets structurally (never fuzzy terms).
    pub shared_anchors: Vec<String>,
    /// Inherent shared middle explaining *why* A implies/connects with B (*TAE Step 11*).
    pub inherent_link: String,
    /// Fresh pattern revealed only when viewing `primary` as an instance of `lens`.
    pub emergent_pattern: String,
}

/// Cross two concrete [`EvidenceFacet`] records by intersecting exact witness handles
/// (zero fuzzy similarity, zero embeddings) and anchoring the explicit TAE Step 11 middle term.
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

// ============================================================================
// 4. CORNELL INNER RELATIONSHIP FOCUSING — DISIDENTIFICATION & UNTANGLING
// ============================================================================

/// Structural representation of an Ann Weiser Cornell *Tangle* (`Tip #1004`), where two
/// protective positions collide until unblended into *Self-in-Presence*.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CornellTangle {
    /// Exact handle of protective constraint A.
    pub pole_a_handle: String,
    /// What protective invariant pole A guards against losing.
    pub protective_concern_a: String,
    /// Exact boundary/scope in which pole A governs cleanly.
    pub scope_a: String,
    /// Exact handle of opposing protective constraint B.
    pub pole_b_handle: String,
    /// What protective invariant pole B guards against losing.
    pub protective_concern_b: String,
    /// Exact boundary/scope in which pole B governs cleanly.
    pub scope_b: String,
}

/// Non-erasing synthesis generated by stepping out of fused winner-take-all conflict
/// into Cornell's *Self-in-Presence* observer stance (`Tips #499, #1003, #1004`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisidentifiedStance {
    /// Relational reframing for pole A ("something in [scope_a] protects...").
    pub disidentified_a: String,
    /// Relational reframing for pole B ("something in [scope_b] protects...").
    pub disidentified_b: String,
    /// Preserved co-governing synthesis keeping both invariants intact across distinct scopes.
    pub synthesis_statement: String,
    /// Exact handles preserved without erasing either historical record.
    pub preserved_handles: Vec<String>,
}

/// Untangle two colliding rules/constraints cleanly by scoping both protective concerns.
#[must_use]
pub fn untangle_conflict(tangle: &CornellTangle) -> DisidentifiedStance {
    let mut preserved = BTreeSet::new();
    let pole_a = tangle.pole_a_handle.trim();
    let pole_b = tangle.pole_b_handle.trim();
    if !pole_a.is_empty() {
        preserved.insert(pole_a.to_string());
    }
    if !pole_b.is_empty() {
        preserved.insert(pole_b.to_string());
    }

    let disidentified_a = format!(
        "Notice without fusion ({}): within {}, it protects against: {}",
        tangle.pole_a_handle, tangle.scope_a, tangle.protective_concern_a
    );
    let disidentified_b = format!(
        "Notice without fusion ({}): within {}, it protects against: {}",
        tangle.pole_b_handle, tangle.scope_b, tangle.protective_concern_b
    );
    let synthesis_statement = format!(
        "Neither constraint is discarded: apply {} for {}; apply {} for {}.",
        tangle.pole_a_handle, tangle.scope_a, tangle.pole_b_handle, tangle.scope_b
    );

    DisidentifiedStance {
        disidentified_a,
        disidentified_b,
        synthesis_statement,
        preserved_handles: preserved.into_iter().collect(),
    }
}

// ============================================================================
// 5. KLEIN-MATHIEU-GENDLIN-KIESLER EXP SCALE (STAGES 1-7) STRUCTURAL AUDITOR
// ============================================================================

/// The 7-stage Wisconsin Experiencing (EXP) Scale (Klein, Mathieu, Gendlin, & Kiesler,
/// 1969/1986), mapped strictly to deterministic graph & receipt observables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpStage {
    /// Impersonal / detached statement with zero addressable handle anchors.
    Stage1Detached,
    /// Intellectualized claim asserting conclusions without crux exploration or facet tests.
    Stage2Intellectualized,
    /// Event/symptom note touching a failure handle without formulating the crux or comparing facets.
    Stage3EventBound,
    /// Direct internal crux named cleanly with handle anchors, prior to systematic testing.
    Stage4DirectCrux,
    /// Purposeful Focusing: crux named + concrete facets explored (`focusing-alpha`).
    Stage5PurposefulFocusing,
    /// Verified Felt Shift: resonance verified, talk-back resolved, execution receipt on log.
    Stage6FeltShift,
    /// Integrative Springboard: Stage 6 shift generalized across `>= 2` facets or reusable invariant.
    Stage7IntegrativeSpringboard,
}

impl ExpStage {
    /// Numeric 1..=7 stage matching the clinical research literature.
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

    /// Canonical snake_case label.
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

/// Strictly structural inputs for [`assess_exp_stage`] (zero open-class text parsing).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct StructuralProcessEvidence {
    /// Target memory/decision/event handle being audited (if present).
    pub handle: Option<String>,
    /// Number of exact codebase/memory handles anchored (`files`, `derived_from`, `closes`).
    pub anchored_handles_count: usize,
    /// Number of failure/stoppage handles directly addressed.
    pub failure_handles_count: usize,
    /// Whether an explicit unresolved crux / paradox / target edge is defined.
    pub crux_defined: bool,
    /// Number of inadequate provisional labels explicitly rejected (*TAE Step 3*).
    pub rejected_formulations_count: usize,
    /// Number of concrete verifying facets checked (*TAE Step 6*).
    pub facets_checked: usize,
    /// Whether potential counter-evidence / talk-back checks were resolved cleanly.
    pub talk_back_resolved: bool,
    /// Consecutive identical failure or retry count without progression (*leafing*).
    pub stopped_repeat_count: u32,
    /// Whether a resonance-verified *Felt Shift* has occurred.
    pub felt_shift_verified: bool,
    /// Whether an execution/verification receipt exists on the hash-chained log.
    pub execution_receipt_present: bool,
    /// Whether a resolution spans `>= 2` crossed facets or produces a reusable law/invariant.
    pub cross_domain_generalized: bool,
    /// Whether an audit warning was detected yet skipped in control flow (`arXiv:2609.15293`).
    pub audit_verdict_ignored: bool,
    /// Whether the record asserts a settled decision or rule closure rather than an open inquiry.
    #[serde(default)]
    pub closure_claimed: bool,
}

/// Deterministic EXP assessment & risk diagnosis paired with a concrete deepening action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpAssessment {
    /// Classified EXP stage (`1..=7`).
    pub stage: ExpStage,
    /// Numeric level `1..=7`.
    pub stage_level: u8,
    /// True when high-level closure or decision was claimed without facet verification or receipt.
    pub premature_closure_risk: bool,
    /// True when the record exhibits repetitive stopped *leafing* (`stopped_repeat_count >= 2`).
    pub structure_bound_loop: bool,
    /// True when an upstream audit warning existed without execution enforcement (`Wang 2026`).
    pub enforcement_gap_risk: bool,
    /// True when active inner-referent Focusing (`EXP >= 5`) is present.
    pub focusing_alpha_present: bool,
    /// Concrete Sachse (1990) deepening proposal keyed to the handle.
    pub next_deepening_move: String,
}

/// Deterministically classify process depth on the Gendlin / Klein EXP 1–7 scale
/// using only structural graph handles, facet counts, repeat counters, and receipts.
#[must_use]
pub fn assess_exp_stage(ev: &StructuralProcessEvidence) -> ExpAssessment {
    let structure_bound_loop = ev.stopped_repeat_count >= 2 && !ev.execution_receipt_present;
    let enforcement_gap_risk = ev.audit_verdict_ignored;
    let unverified_closure_claim =
        ev.closure_claimed && (!ev.execution_receipt_present || !ev.talk_back_resolved);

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

    let premature_closure_risk = unverified_closure_claim
        || (stage.level() <= 2
            && !ev.execution_receipt_present
            && !ev.talk_back_resolved
            && !ev.crux_defined);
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
    let collapsed: String = input.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        return collapsed;
    }
    let truncated: String = collapsed
        .chars()
        .take(max_chars.saturating_sub(3))
        .collect();
    format!("{truncated}...")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clear_a_space_prioritizes_stopped_loops_and_tangles_deterministically() {
        let items = vec![
            SpaceCandidate {
                handle: "int-1".into(),
                kind: ConcernKind::DormantIntention,
                label: "Update docs later".into(),
                repeat_count: 1,
                anchors: vec!["docs/README.md".into()],
                counterpart_handle: None,
            },
            SpaceCandidate {
                handle: "mem-fail-b".into(),
                kind: ConcernKind::StoppedProcess,
                label: "Retrying missing flag on CLI".into(),
                repeat_count: 4,
                anchors: vec!["src/cli.rs".into()],
                counterpart_handle: None,
            },
            SpaceCandidate {
                handle: "mem-tangle".into(),
                kind: ConcernKind::TangleConflict,
                label: "Cache vs strict fresh read".into(),
                repeat_count: 1,
                anchors: vec!["src/cache.rs".into()],
                counterpart_handle: Some("mem-strict".into()),
            },
            SpaceCandidate {
                handle: "mem-fail-a".into(),
                kind: ConcernKind::StoppedProcess,
                label: "Retrying missing env".into(),
                repeat_count: 4,
                anchors: vec!["src/env.rs".into()],
                counterpart_handle: None,
            },
        ];

        let report = clear_a_space(&items, 3);
        assert_eq!(report.total_unresolved, 4);
        assert_eq!(report.parked.len(), 3);
        assert_eq!(report.deferred_count, 1);
        // Same score tie breaks deterministically ascending by handle ID.
        assert_eq!(
            report.lead_crux.as_ref().map(|c| c.handle.as_str()),
            Some("mem-fail-a")
        );
        assert_eq!(report.parked[0].handle, "mem-fail-a");
        assert_eq!(report.parked[1].handle, "mem-fail-b");
        assert_eq!(report.parked[2].handle, "mem-tangle");
        assert_eq!(report.counts_by_kind.get("stopped_process"), Some(&2));
    }

    #[test]
    fn focusing_blocks_premature_closure_until_talk_back_clears_and_receipt_exists() {
        let mut proc = FocusingProcess::anchor(DirectReferent {
            referent_handle: "fail-123".into(),
            anchor_instance: "Cargo check failed after refactor without edits".into(),
            crux_tension: "Build claims stale target while files on disk match HEAD".into(),
        });

        proc.propose_handle(HandleCandidate {
            candidate_id: "h-1".into(),
            phrasing: "Maybe clear network proxy".into(),
            rejection_reason: None,
        })
        .expect("first handle proposal succeeds");

        // Ungrounded handle cannot pass check_resonance.
        assert_eq!(proc.check_resonance(), ResonanceVerdict::Ungrounded);
        assert_eq!(proc.state, MovementState::PrematureClosureBlocked);

        // Reject inadequacy explicitly (TAE Step 3) and assert reusing rejected text fails.
        proc.reject_active_handle("No network dependency exists during offline check");
        let reuse = proc.propose_handle(HandleCandidate {
            candidate_id: "h-dup".into(),
            phrasing: "maybe clear network proxy".into(),
            rejection_reason: None,
        });
        assert!(matches!(
            reuse,
            Err(FocusingAuditError::ReusedRejectedHandle { .. })
        ));

        // Propose better handle + falsifying facet (Responsive Order talk-back).
        proc.propose_handle(HandleCandidate {
            candidate_id: "h-2".into(),
            phrasing: "Stale shared CARGO_TARGET_DIR lock across parallel worktrees".into(),
            rejection_reason: None,
        })
        .expect("fresh non-rejected proposal succeeds");

        proc.attach_facet(EvidenceFacet {
            facet_id: "facet-dir-lock".into(),
            observation: "Both worktrees point to same default target/ directory".into(),
            witness_handles: vec!["Cargo.toml".into(), "mem-worktree".into()],
            supports: true,
            reconciled: true,
        });
        proc.attach_facet(EvidenceFacet {
            facet_id: "facet-counter".into(),
            observation: "Single-thread cargo test also failed with missing env".into(),
            witness_handles: vec!["mem-env".into()],
            supports: false,
            reconciled: false,
        });

        let talk_back = proc.check_resonance();
        assert!(matches!(talk_back, ResonanceVerdict::TalksBack { .. }));
        assert!(
            proc.carry_forward("rcpt-1", "Split CARGO_TARGET_DIR", vec![])
                .is_err()
        );

        // Reconcile counter-facet once verified, then carry forward with receipt.
        proc.attach_facet(EvidenceFacet {
            facet_id: "facet-counter".into(),
            observation: "Single-thread run failed earlier on an unrelated dirty branch".into(),
            witness_handles: vec!["mem-env".into()],
            supports: false,
            reconciled: true,
        });
        assert_eq!(proc.check_resonance(), ResonanceVerdict::Resonates);

        let outcome = proc
            .carry_forward(
                "mem-0000000000099999",
                "Assign isolated CARGO_TARGET_DIR per worktree",
                vec!["mem-worktree".into()],
            )
            .expect("verified resonance + receipt carries forward cleanly");
        assert_eq!(proc.state, MovementState::CarriedForward);
        assert_eq!(outcome.winning_candidate_id, "h-2");
        assert_eq!(
            outcome.retroactive_affected_handles,
            vec!["fail-123".to_string(), "mem-worktree".to_string()]
        );
    }

    #[test]
    fn tae_crossing_and_cornell_untangling_preserve_both_constraints() {
        let f1 = EvidenceFacet {
            facet_id: "f1".into(),
            observation: "Capsule must stay byte-stable across startups".into(),
            witness_handles: vec!["capsule.rs".into(), "compact.rs".into()],
            supports: true,
            reconciled: true,
        };
        let f2 = EvidenceFacet {
            facet_id: "f2".into(),
            observation: "Hook packet stays read-only".into(),
            witness_handles: vec!["capsule.rs".into(), "memory_packet.rs".into()],
            supports: true,
            reconciled: true,
        };
        let cross = cross_facets(
            &f1,
            &f2,
            "Both depend on zero-side-effect snapshot projection",
            "Read-only invariance preserves capsule hash parity",
        );
        assert_eq!(cross.shared_anchors, vec!["capsule.rs".to_string()]);

        let stance = untangle_conflict(&CornellTangle {
            pole_a_handle: "mem-fast".into(),
            protective_concern_a: "Sub-5ms hook latency budget".into(),
            scope_a: "PreToolUse hooks".into(),
            pole_b_handle: "mem-deep".into(),
            protective_concern_b: "Full workspace verification before tagging".into(),
            scope_b: "Release gate runs".into(),
        });
        assert_eq!(
            stance.preserved_handles,
            vec!["mem-deep".to_string(), "mem-fast".to_string()]
        );
        assert!(stance.synthesis_statement.contains("PreToolUse hooks"));
        assert!(stance.synthesis_statement.contains("Release gate runs"));
    }

    #[test]
    fn exp_scale_separates_premature_closure_from_carried_forward_stages() {
        let unverified = assess_exp_stage(&StructuralProcessEvidence {
            handle: Some("mem-claim".into()),
            anchored_handles_count: 1,
            ..Default::default()
        });
        assert_eq!(unverified.stage, ExpStage::Stage2Intellectualized);
        assert!(unverified.premature_closure_risk);
        assert!(!unverified.focusing_alpha_present);

        let stopped = assess_exp_stage(&StructuralProcessEvidence {
            handle: Some("fail-loop".into()),
            anchored_handles_count: 1,
            failure_handles_count: 1,
            stopped_repeat_count: 3,
            ..Default::default()
        });
        assert_eq!(stopped.stage, ExpStage::Stage3EventBound);
        assert!(stopped.structure_bound_loop);

        let carried = assess_exp_stage(&StructuralProcessEvidence {
            handle: Some("mem-fix".into()),
            anchored_handles_count: 2,
            failure_handles_count: 1,
            crux_defined: true,
            facets_checked: 2,
            talk_back_resolved: true,
            felt_shift_verified: true,
            execution_receipt_present: true,
            cross_domain_generalized: true,
            closure_claimed: true,
            ..Default::default()
        });
        assert_eq!(carried.stage, ExpStage::Stage7IntegrativeSpringboard);
        assert!(!carried.premature_closure_risk);
        assert!(carried.focusing_alpha_present);
    }

    #[test]
    fn full_six_movement_cycle_traverses_cleared_space_and_felt_shift_and_rejects_blanks() {
        let report = clear_a_space(&[], 8);
        assert_eq!(report.clear_space_ratio_bps, 10_000);
        assert!(!report.space_saturated);

        let mut proc = FocusingProcess::from_cleared_space(
            &report,
            DirectReferent {
                referent_handle: "fail-blank-guard".into(),
                anchor_instance: "Snapshot digest mismatched after parallel run".into(),
                crux_tension: "Pure read path drifted without write mutation".into(),
            },
        );
        assert_eq!(proc.state, MovementState::ClearedSpace);
        assert_eq!(proc.cleared_space_ratio_bps, Some(10_000));
        proc.focus_referent();
        assert_eq!(proc.state, MovementState::DirectReferentAnchored);
        let snap = proc.summary();
        assert_eq!(snap.referent_handle, "fail-blank-guard");
        assert_eq!(
            snap.anchor_instance,
            "Snapshot digest mismatched after parallel run"
        );
        assert_eq!(
            snap.crux_tension,
            "Pure read path drifted without write mutation"
        );

        // Blank candidate_id or phrasing must fail closed.
        assert!(
            proc.propose_handle(HandleCandidate {
                candidate_id: "   ".into(),
                phrasing: "Valid text".into(),
                rejection_reason: None,
            })
            .is_err()
        );
        assert_eq!(proc.state, MovementState::PrematureClosureBlocked);
        assert!(
            proc.propose_handle(HandleCandidate {
                candidate_id: "h-empty".into(),
                phrasing: "   ".into(),
                rejection_reason: None,
            })
            .is_err()
        );

        // Consecutive identical retries without facet progress trigger StructureBoundLoop.
        for _ in 0..3 {
            proc.propose_handle(HandleCandidate {
                candidate_id: "h-repeat".into(),
                phrasing: "Retry unchanged guess".into(),
                rejection_reason: None,
            })
            .expect("identical active handle increments stagnant counter");
        }
        assert_eq!(proc.state, MovementState::StructureBoundLoop);
        assert_eq!(
            proc.check_resonance(),
            ResonanceVerdict::StructureBoundRepeat
        );

        // Proposing a distinct handle with a concrete supporting facet reaches FeltShiftReceived.
        proc.propose_handle(HandleCandidate {
            candidate_id: "h-grounded".into(),
            phrasing: "Clock timestamp leaked into canonical digest".into(),
            rejection_reason: None,
        })
        .expect("distinct handle clears stagnant counter");
        proc.attach_facet(EvidenceFacet {
            facet_id: "facet-digest".into(),
            observation: "Removing wall-clock field made digest deterministic across runs".into(),
            witness_handles: vec!["src/digest.rs".into(), "   ".into()],
            supports: true,
            reconciled: true,
        });

        let receipt = proc
            .receive_felt_shift("eff-0000000000000777")
            .expect("grounded handle + receipt enters FeltShiftReceived");
        assert_eq!(receipt, "eff-0000000000000777");
        assert_eq!(proc.state, MovementState::FeltShiftReceived);

        // Blank carried_forward_statement must fail closed.
        assert!(
            proc.carry_forward("eff-0000000000000777", "   ", vec![])
                .is_err()
        );
        assert_eq!(proc.state, MovementState::PrematureClosureBlocked);

        let outcome = proc
            .carry_forward(
                "eff-0000000000000777",
                "Exclude wall-clock timestamp from canonical digest input",
                vec!["  mem-digest-1  ".into(), "   ".into()],
            )
            .expect("non-empty statement + receipt carries forward");
        assert_eq!(proc.state, MovementState::CarriedForward);
        assert_eq!(
            outcome.retroactive_affected_handles,
            vec!["fail-blank-guard".to_string(), "mem-digest-1".to_string()]
        );
    }

    #[test]
    fn exp_scale_covers_all_seven_stages_and_catches_unverified_closure_claims() {
        // Stage 1: completely detached
        let s1 = assess_exp_stage(&StructuralProcessEvidence::default());
        assert_eq!(s1.stage, ExpStage::Stage1Detached);
        assert!(s1.premature_closure_risk);

        // Stage 3: single open failure event is NOT premature closure
        let s3 = assess_exp_stage(&StructuralProcessEvidence {
            failure_handles_count: 1,
            stopped_repeat_count: 1,
            ..Default::default()
        });
        assert_eq!(s3.stage, ExpStage::Stage3EventBound);
        assert!(!s3.premature_closure_risk);
        assert!(!s3.structure_bound_loop);

        // Structure-bound loop stays capped at Stage 3 even if crux/facets were touched
        let loop_capped = assess_exp_stage(&StructuralProcessEvidence {
            anchored_handles_count: 2,
            failure_handles_count: 1,
            crux_defined: true,
            facets_checked: 1,
            stopped_repeat_count: 2,
            ..Default::default()
        });
        assert_eq!(loop_capped.stage, ExpStage::Stage3EventBound);
        assert!(loop_capped.structure_bound_loop);
        assert!(!loop_capped.focusing_alpha_present);

        // Stage 4: conflicted decision claiming closure without receipt or talk-back resolution
        let premature_decision = assess_exp_stage(&StructuralProcessEvidence {
            handle: Some("mem-unverified-decision".into()),
            anchored_handles_count: 2,
            crux_defined: true,
            facets_checked: 1,
            talk_back_resolved: false,
            execution_receipt_present: false,
            closure_claimed: true,
            ..Default::default()
        });
        assert_eq!(premature_decision.stage, ExpStage::Stage4DirectCrux);
        assert!(premature_decision.premature_closure_risk);
        assert!(!premature_decision.focusing_alpha_present);

        // Stage 5: open hypothesis exploring crux + facets without claiming premature closure
        let open_inquiry = assess_exp_stage(&StructuralProcessEvidence {
            handle: Some("mem-open-hypothesis".into()),
            anchored_handles_count: 2,
            crux_defined: true,
            facets_checked: 1,
            closure_claimed: false,
            ..Default::default()
        });
        assert_eq!(open_inquiry.stage, ExpStage::Stage5PurposefulFocusing);
        assert!(!open_inquiry.premature_closure_risk);
        assert!(open_inquiry.focusing_alpha_present);

        // Stage 6: single-facet verified Felt Shift with receipt
        let s6 = assess_exp_stage(&StructuralProcessEvidence {
            handle: Some("mem-single-fix".into()),
            anchored_handles_count: 1,
            crux_defined: true,
            facets_checked: 1,
            talk_back_resolved: true,
            felt_shift_verified: true,
            execution_receipt_present: true,
            closure_claimed: true,
            ..Default::default()
        });
        assert_eq!(s6.stage, ExpStage::Stage6FeltShift);
        assert!(!s6.premature_closure_risk);
        assert!(s6.focusing_alpha_present);

        // Saturation threshold check (< 4_000 bps saturates working space)
        let heavy: Vec<SpaceCandidate> = (0..5)
            .map(|idx| SpaceCandidate {
                handle: format!("fail-heavy-{idx}"),
                kind: ConcernKind::StoppedProcess,
                label: "Repeated crash".into(),
                repeat_count: 4,
                anchors: vec!["src/lib.rs".into()],
                counterpart_handle: None,
            })
            .collect();
        let sat = clear_a_space(&heavy, 8);
        assert!(sat.clear_space_ratio_bps < 4_000);
        assert!(sat.space_saturated);

        // Dormant intentions are parked outside active attention and never saturate space.
        let dormant_only: Vec<SpaceCandidate> = (0..15)
            .map(|idx| SpaceCandidate {
                handle: format!("intent-{idx}"),
                kind: ConcernKind::DormantIntention,
                label: "Deferred roadmap task".into(),
                repeat_count: 1,
                anchors: Vec::new(),
                counterpart_handle: None,
            })
            .collect();
        let clear = clear_a_space(&dormant_only, 8);
        assert_eq!(clear.clear_space_ratio_bps, 10_000);
        assert!(!clear.space_saturated);
    }

    #[test]
    fn attach_facet_unwedges_structure_bound_loop_and_fresh_talk_back_revokes_felt_shift() {
        let mut proc = FocusingProcess::anchor(DirectReferent {
            referent_handle: "fail-wedge".into(),
            anchor_instance: "Repeated retries on same hypothesis without new facets".into(),
            crux_tension: "Build passes locally but fails under isolated worktree target".into(),
        });
        for _ in 0..3 {
            proc.propose_handle(HandleCandidate {
                candidate_id: "h-loop".into(),
                phrasing: "Shared target dir lock contention".into(),
                rejection_reason: None,
            })
            .expect("repeat probe increments stagnant counter");
        }
        assert_eq!(proc.state, MovementState::StructureBoundLoop);
        assert_eq!(
            proc.check_resonance(),
            ResonanceVerdict::StructureBoundRepeat
        );

        // Blank facet_id is ignored safely without mutating state.
        proc.attach_facet(EvidenceFacet {
            facet_id: "   ".into(),
            observation: "ignored".into(),
            witness_handles: vec![],
            supports: true,
            reconciled: true,
        });
        assert_eq!(proc.state, MovementState::StructureBoundLoop);

        // Attaching a genuine new concrete facet unwedges StructureBoundLoop -> Resonating.
        proc.attach_facet(EvidenceFacet {
            facet_id: "facet-isolated-target".into(),
            observation: "Setting CARGO_TARGET_DIR per worktree resolved lock failure".into(),
            witness_handles: vec!["Cargo.toml".into()],
            supports: true,
            reconciled: true,
        });
        assert_eq!(proc.state, MovementState::Resonating);
        assert_eq!(proc.check_resonance(), ResonanceVerdict::Resonates);

        // Enter Movement 6 (FeltShiftReceived), then inject fresh counter-evidence talk-back.
        proc.receive_felt_shift("eff-0000000000000888")
            .expect("grounded handle enters FeltShiftReceived");
        assert_eq!(proc.state, MovementState::FeltShiftReceived);

        proc.attach_facet(EvidenceFacet {
            facet_id: "facet-reopened".into(),
            observation: "Windows symlink check failed even with split CARGO_TARGET_DIR".into(),
            witness_handles: vec!["src/fs.rs".into()],
            supports: false,
            reconciled: false,
        });
        assert_eq!(proc.state, MovementState::Resonating);
        assert!(
            proc.carry_forward("eff-0000000000000888", "Should block on talk-back", vec![])
                .is_err()
        );
        assert_eq!(proc.state, MovementState::PrematureClosureBlocked);

        // clear_a_space ignores empty handles and merges duplicate anchors/counterparts cleanly.
        let report = clear_a_space(
            &[
                SpaceCandidate {
                    handle: "   ".into(),
                    kind: ConcernKind::StoppedProcess,
                    label: "blank".into(),
                    repeat_count: 5,
                    anchors: vec![],
                    counterpart_handle: None,
                },
                SpaceCandidate {
                    handle: "mem-dup".into(),
                    kind: ConcernKind::TangleConflict,
                    label: "Conflict A".into(),
                    repeat_count: 1,
                    anchors: vec!["a.rs".into()],
                    counterpart_handle: None,
                },
                SpaceCandidate {
                    handle: "mem-dup".into(),
                    kind: ConcernKind::TangleConflict,
                    label: "Conflict A detail".into(),
                    repeat_count: 1,
                    anchors: vec!["b.rs".into()],
                    counterpart_handle: Some("mem-other".into()),
                },
            ],
            8,
        );
        assert_eq!(report.total_unresolved, 1);
        assert_eq!(
            report.parked[0].anchors,
            vec!["a.rs".to_string(), "b.rs".to_string()]
        );
        assert_eq!(
            report.parked[0].counterpart_handle.as_deref(),
            Some("mem-other")
        );
    }
}
