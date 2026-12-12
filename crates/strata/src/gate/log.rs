//! Integration shims for the two externally-owned shapes this crate references
//! by name: `SeqAck` and the generic `EventLog` trait.
//!
//! These local trait shims mirror the integration types field-for-field. When
//! the strata kernel lands, wire its log in as another `EventLog` impl (or
//! re-export its types here); nothing else in this crate changes.

use crate::gate::record::{GateEvent, RecordKind};

/// Append acknowledgement: the sequence number of the appended frame plus the
/// hash of the serialized frame (kind byte || seq LE || payload).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeqAck {
    pub seq: u64,
    pub frame_hash: [u8; 32],
}

/// Minimal append-only log view the gate runtime needs.
///
/// Contract: seqs are allocated densely in append order starting at 0;
/// `events_before(bound)` returns every event with `seq < bound` in seq order.
pub trait EventLog {
    /// All events with `seq < bound`, in seq order.
    fn events_before(&self, bound: u64) -> Vec<GateEvent>;

    /// Append a frame; returns its ack.
    ///
    /// Invariant enforced by [`crate::gate::GateRuntime`]: this is never called with
    /// an `EFFECT` frame except through [`crate::gate::GateRuntime::commit_effect`],
    /// which runs [`crate::gate::admit`] first.
    fn append(&mut self, kind: RecordKind, payload: Vec<u8>) -> SeqAck;

    /// First unallocated seq (provided method; O(n) default, integrations may
    /// override with an O(1) tip counter).
    fn tip(&self) -> u64 {
        u64::try_from(self.events_before(u64::MAX).len()).unwrap_or(u64::MAX)
    }

    /// O(1) point lookup when `seq` indexes densely from 0 (default falls back
    /// to scanning `events_before(seq + 1)`).
    fn event_at(&self, seq: u64) -> Option<GateEvent> {
        self.events_before(seq.saturating_add(1))
            .into_iter()
            .find(|e| e.seq == seq)
    }

    /// Visit events with `seq < bound` in ascending order without cloning the
    /// underlying log buffer. Return `false` from `visitor` to stop early.
    fn visit_events_before(&self, bound: u64, visitor: &mut dyn FnMut(&GateEvent) -> bool) {
        for ev in &self.events_before(bound) {
            if !visitor(ev) {
                break;
            }
        }
    }
}

/// In-memory `EventLog` used by tests and as a wiring example.
///
/// Frame hash recipe (byte-exact): `blake3(kind_u8 || seq_le_8 || payload)`.
#[derive(Debug, Default, Clone)]
pub struct MemLog {
    events: Vec<GateEvent>,
}

impl MemLog {
    pub fn new() -> Self {
        Self::default()
    }

    /// All events, in seq order.
    pub fn all(&self) -> &[GateEvent] {
        &self.events
    }
}

impl EventLog for MemLog {
    fn events_before(&self, bound: u64) -> Vec<GateEvent> {
        self.events
            .iter()
            .take_while(|e| e.seq < bound)
            .cloned()
            .collect()
    }

    fn append(&mut self, kind: RecordKind, payload: Vec<u8>) -> SeqAck {
        #[allow(
            clippy::expect_used,
            reason = "in-memory log length cannot exhaust u64::MAX"
        )]
        let seq = u64::try_from(self.events.len()).expect("seq space exhausted");
        let mut hasher = blake3::Hasher::new();
        hasher.update(&[kind.to_u8()]);
        hasher.update(&seq.to_le_bytes());
        hasher.update(&payload);
        let frame_hash: [u8; 32] = *hasher.finalize().as_bytes();
        self.events.push(GateEvent { seq, kind, payload });
        SeqAck { seq, frame_hash }
    }

    fn tip(&self) -> u64 {
        self.events.len() as u64
    }

    fn event_at(&self, seq: u64) -> Option<GateEvent> {
        let idx = usize::try_from(seq).ok()?;
        let ev = self.events.get(idx)?;
        (ev.seq == seq).then(|| ev.clone())
    }

    fn visit_events_before(&self, bound: u64, visitor: &mut dyn FnMut(&GateEvent) -> bool) {
        for ev in &self.events {
            if ev.seq >= bound || !visitor(ev) {
                break;
            }
        }
    }
}

/// blake3 helper shared across the crate.
pub(crate) fn hash32(bytes: &[u8]) -> [u8; 32] {
    *blake3::hash(bytes).as_bytes()
}
