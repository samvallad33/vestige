//! Card fold over FSRS reviews, imported v3 card states, and exact stability adjustments.

use borsh::{BorshDeserialize, BorshSerialize};
use strata::kernel::canonical::to_q32_32;
use strata::kernel::event::{ReviewEvent, StrataEvent};
use strata::kernel::fsrs::{
    ALGO_V1, ALGO_V2, ALGO_V3, ALGO_V4, CardPhase, CardState, D_MAX, D_MIN, S_MAX, S_MIN, fold_v1,
    fold_v2, fold_v3, fold_v4,
};
use strata::kernel::kernel::{KernelTableEntry, VersionedFold};
use strata::kernel::state::State;

/// Imported v3 card state keyed by the store's card handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub(crate) struct ImportedCard {
    pub card_id: u64,
    pub event_seq: u64,
    pub stability_q: i64,
    pub difficulty_q: i64,
    pub review_count: u32,
    pub lapse_count: u32,
    pub phase: CardPhase,
}

/// One event on the store's card fold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub(crate) enum CardEvent {
    Review(ReviewEvent),
    Import(ImportedCard),
    AdjustStability {
        card_id: u64,
        event_seq: u64,
        stability_q: i64,
    },
}

impl CardEvent {
    pub(crate) fn card_id(&self) -> u64 {
        match self {
            Self::Review(event) => event.card_id,
            Self::Import(card) => card.card_id,
            Self::AdjustStability { card_id, .. } => *card_id,
        }
    }
}

impl StrataEvent for CardEvent {
    fn seq(&self) -> u64 {
        match self {
            CardEvent::Review(event) => event.event_seq,
            CardEvent::Import(card) => card.event_seq,
            CardEvent::AdjustStability { event_seq, .. } => *event_seq,
        }
    }
}

fn fold_card_with(state: &mut State, event: &CardEvent, review_fn: fn(&mut State, &ReviewEvent)) {
    match event {
        CardEvent::Review(review) => review_fn(state, review),
        CardEvent::Import(card) => {
            state.applied_seq = state.applied_seq.max(card.event_seq);
            state
                .cards
                .entry(card.card_id)
                .or_insert_with(|| CardState {
                    stability_q: card.stability_q.clamp(to_q32_32(S_MIN), to_q32_32(S_MAX)),
                    difficulty_q: card.difficulty_q.clamp(to_q32_32(D_MIN), to_q32_32(D_MAX)),
                    last_seq: card.event_seq,
                    review_count: card.review_count,
                    lapse_count: card.lapse_count.min(card.review_count),
                    phase: card.phase,
                });
        }
        CardEvent::AdjustStability {
            card_id,
            event_seq,
            stability_q,
        } => {
            state.applied_seq = state.applied_seq.max(*event_seq);
            if let Some(card) = state.cards.get_mut(card_id) {
                card.stability_q = *stability_q;
            }
        }
    }
}

fn fold_card_v1(state: &mut State, event: &CardEvent) {
    fold_card_with(state, event, fold_v1);
}
fn fold_card_v2(state: &mut State, event: &CardEvent) {
    fold_card_with(state, event, fold_v2);
}
fn fold_card_v3(state: &mut State, event: &CardEvent) {
    fold_card_with(state, event, fold_v3);
}
fn fold_card_v4(state: &mut State, event: &CardEvent) {
    fold_card_with(state, event, fold_v4);
}

impl VersionedFold for CardEvent {
    fn kernel_table() -> &'static [KernelTableEntry<Self>] {
        &[
            (ALGO_V1, fold_card_v1 as fn(&mut State, &CardEvent)),
            (ALGO_V2, fold_card_v2 as fn(&mut State, &CardEvent)),
            (ALGO_V3, fold_card_v3 as fn(&mut State, &CardEvent)),
            (ALGO_V4, fold_card_v4 as fn(&mut State, &CardEvent)),
        ]
    }
}
