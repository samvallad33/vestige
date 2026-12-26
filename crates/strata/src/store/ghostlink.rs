//! GhostLink over the recorded graph: bridge and divergent composition lenses.

use crate::store::store::StrataStore;

mod bridge;
mod divergent;
mod rank;
mod snapshot;
mod types;

pub use snapshot::GhostSnapshot;
pub use types::{
    ADMITTING_KINDS, BEYOND_RADIUS, BRIDGE_MAX_HOPS, BridgeCandidate, BridgeReport,
    COMPOSITION_NODE_TYPE, CONDUCTANCE_Q16_ONE, CompositionRecord, DEFAULT_PER_MEMORY_CAP,
    DIVERGENT_RADIUS, DivergentEval, DivergentPage, DivergentSummary, GHOSTLINK_TAG,
    HYPOTHESIS_NODE_TYPE, HYPOTHESIS_SOURCE_PREFIX, HYPOTHESIS_TAG, LEGACY_INFERRED,
    LENS_TAG_PREFIX, Lane, MEASURED_MEMBER_CAP, OUTCOME_MULTIPLIER_MAX_Q16,
    OUTCOME_MULTIPLIER_MIN_Q16, OUTCOME_TAG_PREFIX, OutcomeConductanceEdge, PathStep, PathVia,
    PoolFilter, W_CLOSED_BY, W_DERIVED_FROM, W_TOUCHED_ARTIFACT, W_TOUCHED_ASSOCIATION,
    WEAVE_SOURCE_PREFIX, WEAVE_TAG, apply_outcome_conductance_q16, composition_pair,
    hypothesis_record, outcome_conductance_delta_q16, outcome_conductance_multiplier_q16,
    parse_weave_source, series_resistance_from_conductance_q16, weave_source,
};

impl StrataStore {
    /// Build a GhostLink snapshot of the recorded graph filtered by `filter`.
    pub fn ghost_snapshot(&self, filter: PoolFilter) -> GhostSnapshot<'_> {
        GhostSnapshot::new(self, filter)
    }
}
