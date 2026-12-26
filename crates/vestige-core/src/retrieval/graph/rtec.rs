//! Discourse-Stack Obligation Automaton, Passive FSRS-7 Dual-Stability Working-Memory Gate, Incremental Run-Time Event Calculus (RTEC) Fluent Interval Clipping, and Canonical Difference Bound Matrix (DBM) Temporal Reasoning.

use super::bitemporal_heideltime::compile_ingest_timex_anchors;
use super::supersession::turn_is_superseded;
use crate::retrieval::DetHashSet;
use crate::retrieval::context::RankCtx;
use crate::retrieval::index::Index;
use crate::retrieval::query::dates::{inline_date_tokens, parse_date};
use crate::retrieval::query::tokens::{is_content, raw_tokens};
use crate::retrieval::rank::genesis_spine_q16::{
    TemporalQueryPolarity, detect_temporal_query_polarity,
};

#[path = "rtec/activation.rs"]
mod activation;
#[path = "rtec/apply.rs"]
mod apply;
#[path = "rtec/closed.rs"]
mod closed;
#[path = "rtec/dbm.rs"]
mod dbm;
#[path = "rtec/discourse.rs"]
mod discourse;
#[path = "rtec/fluents.rs"]
mod fluents;
pub(in crate::retrieval) use activation::*;
pub(in crate::retrieval) use apply::*;
use closed::*;
pub(in crate::retrieval) use dbm::*;
pub(in crate::retrieval) use discourse::*;
pub(in crate::retrieval) use fluents::*;

/// Fixed-point unit `1.0` in signed `Q16.16`.
pub(in crate::retrieval) const ONE: i64 = 65_536;

/// Overflow-safe tropical `(min, +)` infinity for Difference Bound Matrices.
const DBM_INF: i64 = i64::MAX / 4;

/// Seconds per Gregorian civil day.
const SECS_PER_DAY: i64 = 86_400;

/// Fixed-point `ln(2)` in `Q16.16` (`round(0.69314718 * 65536)`).
const LN2_Q16: i64 = 45_426;

/// Minimum stability floor in `Q16.16` days (`~1 minute = 1 / 1440` day).
const MIN_STABILITY_DAYS_Q16: i64 = 46;

/// Default working-memory fast stability (`30 minutes = 1_800 s`).
const DEFAULT_S_FAST_SEC: u64 = 1_800;

/// Default consolidated slow stability (`30 days`).
const DEFAULT_S_SLOW_SEC: u64 = 30 * 86_400;

/// AGM Epistemic Entrenchment levels in `Q16.16`.
pub(in crate::retrieval) const ENTRENCH_SUGGESTION_Q16: i64 = ONE;
pub(in crate::retrieval) const ENTRENCH_ASSERTION_Q16: i64 = 2 * ONE;
pub(in crate::retrieval) const ENTRENCH_TOOL_MUTATION_Q16: i64 = 3 * ONE;
pub(in crate::retrieval) const ENTRENCH_CORRECTION_Q16: i64 = 4 * ONE;

/// Precomputed `round(2^(k/16) * 65536)` for `k = 0..=16` (piecewise-linear `exp2` LUT).
const EXP2_LUT_16: [u32; 17] = [
    65_536, 68_438, 71_468, 74_632, 77_936, 81_386, 84_990, 88_752, 92_682, 96_785, 101_070,
    105_545, 110_218, 115_098, 120_194, 125_515, 131_072,
];

/// Precomputed `round(log2(1 + k/16) * 65536)` for `k = 0..=16` (piecewise-linear `log2` LUT).
const LOG2_LUT_16: [i32; 17] = [
    0, 5_732, 11_136, 16_248, 21_098, 25_711, 30_109, 34_312, 38_336, 42_196, 45_904, 49_472,
    52_911, 56_229, 59_434, 62_534, 65_536,
];
