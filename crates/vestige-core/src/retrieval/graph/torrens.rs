//! Wave 19 (#746) Torrens Live Title Register + Functional Multi-Hop Chain Deduction + Physical Conservation-of-Possession Spatial Automaton.

use std::collections::BTreeMap;

use crate::retrieval::graph::ghostlink_dgs::Q16;
use crate::retrieval::index::{Index, TurnIx};
use crate::retrieval::stem;

#[path = "torrens/chain.rs"]
mod chain;
#[path = "torrens/events.rs"]
mod events;
#[path = "torrens/parse.rs"]
mod parse;
#[path = "torrens/possession.rs"]
mod possession;
pub(in crate::retrieval) use chain::*;
pub(in crate::retrieval) use events::*;
pub(in crate::retrieval) use parse::*;
pub(in crate::retrieval) use possession::*;

/// A compiled functional `(Subject, Predicate) -> Value` assertion in the Torrens register.
#[derive(Clone, Debug)]
pub(in crate::retrieval) struct TorrensRecord {
    pub(in crate::retrieval) turn: usize,
    pub(in crate::retrieval) key_hash: u64,
    pub(in crate::retrieval) subj_phrase: String,
    pub(in crate::retrieval) pred_stems: Vec<String>,
    pub(in crate::retrieval) pred_raw: Vec<String>,
    pub(in crate::retrieval) val_phrase: String,
}

/// Pre-indexed closed-class spatial movement, compass relation, ditransitive transfer, or transitive object interaction event.
#[derive(Clone, Debug)]
pub(in crate::retrieval) enum SpatialEvent {
    Move {
        turn: usize,
        agent: String,
        place: String,
    },
    Interact {
        turn: usize,
        agent: String,
        obj: String,
        explicit_release: bool,
        explicit_acquire: bool,
    },
    Compass {
        turn: usize,
        lhs: String,
        dir: String,
        rhs: String,
    },
    Transfer {
        turn: usize,
        giver: String,
        obj: String,
        recipient: String,
    },
}
