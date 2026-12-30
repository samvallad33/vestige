//! Demand over cost. A hint can reorder a transfer. It cannot change admission.

use std::cmp::Ordering;

use crate::format::header_hash;
use crate::log::{parse_header, scan_frames_with};

/// One missing contiguous range on a writer. Cost includes the prefix that
/// has to arrive before the range can fold.
#[derive(Debug, Clone)]
pub struct MissingRange {
    /// Writer did.
    pub writer: String,
    /// First missing seq.
    pub from_seq: u64,
    /// Last missing seq.
    pub to_seq: u64,
    /// Segment number the sender named.
    pub segment: u64,
    /// Bytes in the range.
    pub bytes: u64,
    /// Missing bytes earlier on this writer's chain.
    pub prefix_bytes: u64,
}

/// A recorded local reference into a missing range.
#[derive(Debug, Clone)]
pub struct Demand {
    /// Record that names the handle. This is the proof.
    pub record: String,
    /// Qualified handle whose origin is in some missing range.
    pub handle: String,
    /// Writer the handle belongs to.
    pub writer: String,
}

/// A sender's claim that `handle` lives in `segment`.
#[derive(Debug, Clone)]
pub struct IndexHint {
    /// Sender did.
    pub sender: String,
    /// Segment number.
    pub segment: u64,
    /// Handle the sender placed in that segment.
    pub handle: String,
}

/// One scheduling choice and the records that justified it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduleDecision {
    /// Writer did.
    pub writer: String,
    /// Segment number.
    pub segment: u64,
    /// demand / cost, scaled by the other side's cost so it stays integral.
    pub score: u128,
    /// Referencing records, in the order they were given.
    pub proof: Vec<String>,
}

/// Rank missing ranges by demand / (range bytes + prefix bytes).
/// Ties break by writer did bytes, then segment number.
pub fn schedule(
    ranges: &[MissingRange],
    demand: &[Demand],
    pulls: &[String],
) -> Vec<ScheduleDecision> {
    let mut ranked: Vec<ScheduleDecision> = ranges
        .iter()
        .map(|range| {
            let proof: Vec<String> = demand
                .iter()
                .filter(|item| item.writer == range.writer && range_contains(range, &item.handle))
                .map(|item| item.record.clone())
                .chain(
                    pulls
                        .iter()
                        .filter(|handle| range_contains(range, handle))
                        .cloned(),
                )
                .collect();
            let demand_n = u128::from(proof.len() as u64);
            let cost = u128::from(range.bytes.saturating_add(range.prefix_bytes).max(1));
            ScheduleDecision {
                writer: range.writer.clone(),
                segment: range.segment,
                score: demand_n.saturating_mul(1_000_000) / cost,
                proof,
            }
        })
        .collect();
    ranked.sort_by(cmp_decision);
    ranked
}

fn range_contains(range: &MissingRange, handle: &str) -> bool {
    handle.contains(&range.writer)
}

/// `true` when non-empty `handle` occurs inside a verified Borsh frame payload of `segment`.
pub fn segment_contains(segment: &[u8], handle: &str) -> bool {
    let needle = handle.as_bytes();
    if needle.is_empty() {
        return false;
    }
    let Some(header) = parse_header(segment) else {
        return false;
    };
    let mut found = false;
    let (stop, _state) = scan_frames_with(segment, header_hash(&header), |frame, _| {
        if !found
            && frame
                .payload
                .windows(needle.len())
                .any(|window| window == needle)
        {
            found = true;
        }
    });
    if matches!(stop, crate::log::TailStop::Torn { .. }) {
        return false;
    }
    found
}

/// A hint that names a handle the segment does not contain.
pub fn index_lies(hint: &IndexHint, segment: &[u8]) -> bool {
    !segment_contains(segment, &hint.handle)
}

/// Compare two scores the way the sort does, for tests that want the raw order.
pub fn cmp_decision(left: &ScheduleDecision, right: &ScheduleDecision) -> Ordering {
    right
        .score
        .cmp(&left.score)
        .then_with(|| left.writer.as_bytes().cmp(right.writer.as_bytes()))
        .then(left.segment.cmp(&right.segment))
}
