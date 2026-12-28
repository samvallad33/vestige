use super::{
    BTreeMap, BTreeSet, BURDEN_HALF_SATURATION, Deserialize, Serialize, compact_single_line,
};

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
