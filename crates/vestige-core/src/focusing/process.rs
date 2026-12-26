use super::{BTreeSet, ClearingSpaceReport, Deserialize, Serialize};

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

pub(super) fn normalize_phrasing(s: &str) -> String {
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

    pub(super) fn sorted_resisting_facet_ids(&self) -> Vec<String> {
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
