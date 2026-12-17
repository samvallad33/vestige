//! The strata-gate `EventLog` adapter over a `StrataLog`, plus [`StagedGateLog`]
//! for single-batch atomic WAL admission.
//!
//! The gate runtime sees ONLY gate-record frames (`RecordKind`, kinds 1..=8);
//! store data frames (32/33) are invisible to it. Because store frames interleave
//! with gate frames in the log, the adapter maintains its OWN dense, 0-based seq
//! space over gate frames alone — matching the contract `EventLog` documents
//! ("seqs are allocated densely in append order starting at 0"). All gate
//! invariants (propose < gate < effect windows, blast-radius fact ids,
//! `ReadNoReceipt` duty checks) are consistent within that space.

use std::sync::{Arc, Mutex};

use strata::gate::record::{GateEvent, RecordKind};
use strata::gate::{EventLog, SeqAck};
use strata::{StrataError, StrataLog};

/// `EventLog` implementation backed by a durable `StrataLog`.
#[derive(Debug, Clone)]
pub struct StrataEventLog {
    log: StrataLog,
    /// Gate frames only, in append order; index == gate seq.
    cache: Arc<Mutex<Vec<GateEvent>>>,
    /// The first append refused for lack of space since the last
    /// [`Self::take_refusal`]. `EventLog::append` cannot return an error, so
    /// a refusal is parked here and the store checks it after each gate step.
    refusal: Arc<Mutex<Option<StrataError>>>,
}

impl StrataEventLog {
    /// Build the adapter view over an opened log, caching existing gate
    /// frames once.
    pub fn new(log: StrataLog) -> Result<Self, strata::StrataError> {
        let frames = log.read_frames(1)?;
        Ok(Self::from_frames(log, &frames))
    }

    /// Build the adapter view from frames already read by the caller (eliminates
    /// double disk read + double Borsh decode on `StrataStore::open`).
    pub fn from_frames(log: StrataLog, frames: &[strata::FrameRecord]) -> Self {
        let mut cache = frames
            .iter()
            .filter_map(|f| {
                let kind = RecordKind::from_u8(f.kind)?;
                Some(GateEvent {
                    seq: 0,
                    kind,
                    payload: f.payload.clone(),
                })
            })
            .collect::<Vec<_>>();
        for (idx, ev) in cache.iter_mut().enumerate() {
            ev.seq = idx as u64;
        }
        Self {
            log,
            cache: Arc::new(Mutex::new(cache)),
            refusal: Arc::new(Mutex::new(None)),
        }
    }

    #[expect(
        clippy::panic,
        reason = "EventLog trait is infallible; mutex poison triggers fail-stop panic"
    )]
    fn cache(&self) -> std::sync::MutexGuard<'_, Vec<GateEvent>> {
        self.cache
            .lock()
            .unwrap_or_else(|e| panic!("strata-store: gate cache poisoned: {e}"))
    }

    /// Append delta frames read from disk during multi-process catch-up.
    pub(crate) fn extend_from_frames(&self, frames: &[strata::FrameRecord]) {
        let mut cache = self.cache();
        for f in frames {
            if let Some(kind) = RecordKind::from_u8(f.kind) {
                let seq = cache.len() as u64;
                cache.push(GateEvent {
                    seq,
                    kind,
                    payload: f.payload.clone(),
                });
            }
        }
    }

    /// Commit staged gate events into the shared cache after durable WAL batch flush.
    pub(crate) fn push_committed_events(&self, events: Vec<GateEvent>) {
        let mut cache = self.cache();
        for mut ev in events {
            ev.seq = cache.len() as u64;
            cache.push(ev);
        }
    }

    /// Take the pending storage-full refusal, if an append was refused since
    /// the last call. A refused append leaves no frame and no cache entry.
    #[expect(
        clippy::panic,
        reason = "mutex poison triggers fail-stop panic matching gate cache invariant"
    )]
    pub fn take_refusal(&self) -> Option<StrataError> {
        self.refusal
            .lock()
            .unwrap_or_else(|e| panic!("strata-store: gate refusal slot poisoned: {e}"))
            .take()
    }

    /// The underlying durable log (shared handle).
    pub fn log(&self) -> &StrataLog {
        &self.log
    }

    /// Number of gate frames visible to the gate runtime.
    pub fn gate_frame_count(&self) -> u64 {
        self.cache().len() as u64
    }
}

impl EventLog for StrataEventLog {
    fn events_before(&self, bound: u64) -> Vec<GateEvent> {
        self.cache()
            .iter()
            .take_while(|e| e.seq < bound)
            .cloned()
            .collect()
    }

    #[expect(
        clippy::panic,
        reason = "EventLog::append is infallible; non-storage-full durable write errors fail-stop"
    )]
    fn append(&mut self, kind: RecordKind, payload: Vec<u8>) -> SeqAck {
        let ack = match self.log.append(kind.to_u8(), &payload) {
            Ok(ack) => ack,
            Err(e) if e.is_storage_full() => {
                let mut slot = self
                    .refusal
                    .lock()
                    .unwrap_or_else(|p| panic!("strata-store: gate refusal slot poisoned: {p}"));
                slot.get_or_insert(e);
                return SeqAck {
                    seq: self.gate_frame_count(),
                    frame_hash: [0u8; 32],
                };
            }
            Err(e) => panic!("strata-store: durable append failed (fail-stop): {e}"),
        };
        let mut cache = self.cache();
        let gate_seq = cache.len() as u64;
        cache.push(GateEvent {
            seq: gate_seq,
            kind,
            payload,
        });
        SeqAck {
            seq: gate_seq,
            frame_hash: ack.frame_hash,
        }
    }

    fn tip(&self) -> u64 {
        self.cache().len() as u64
    }

    fn event_at(&self, seq: u64) -> Option<GateEvent> {
        let idx = usize::try_from(seq).ok()?;
        let cache = self.cache();
        let ev = cache.get(idx)?;
        (ev.seq == seq).then(|| ev.clone())
    }

    fn visit_events_before(&self, bound: u64, visitor: &mut dyn FnMut(&GateEvent) -> bool) {
        let cache = self.cache();
        for ev in cache.iter() {
            if ev.seq >= bound || !visitor(ev) {
                break;
            }
        }
    }
}

/// In-memory staging overlay over [`StrataEventLog`] so `[PROPOSE, (ALERT...), GATE, EFFECT, STORE_WRITE]`
/// (and multi-step compound edits/undos) commit in a single atomic `StrataLog::append_batch`.
pub(crate) struct StagedGateLog {
    base: StrataEventLog,
    base_len: u64,
    staged_events: Vec<GateEvent>,
    wal_frames: Vec<(u8, Vec<u8>)>,
}

impl StagedGateLog {
    pub(crate) fn new(base: StrataEventLog) -> Self {
        let base_len = base.gate_frame_count();
        Self {
            base,
            base_len,
            staged_events: Vec::with_capacity(4),
            wal_frames: Vec::with_capacity(5),
        }
    }

    /// Stage a store data frame (e.g. `KIND_STORE_WRITE`) in exact WAL order, returning its index.
    pub(crate) fn push_store_frame(&mut self, kind: u8, payload: Vec<u8>) -> usize {
        let idx = self.wal_frames.len();
        self.wal_frames.push((kind, payload));
        idx
    }

    /// Consume the overlay into `(staged_gate_events, wal_batch_frames)`.
    pub(crate) fn into_parts(self) -> (Vec<GateEvent>, Vec<(u8, Vec<u8>)>) {
        (self.staged_events, self.wal_frames)
    }
}

impl EventLog for StagedGateLog {
    fn events_before(&self, bound: u64) -> Vec<GateEvent> {
        let mut out = self.base.events_before(bound.min(self.base_len));
        if bound > self.base_len {
            out.extend(
                self.staged_events
                    .iter()
                    .take_while(|ev| ev.seq < bound)
                    .cloned(),
            );
        }
        out
    }

    fn append(&mut self, kind: RecordKind, payload: Vec<u8>) -> SeqAck {
        let seq = self.base_len + self.staged_events.len() as u64;
        let frame_hash = strata::payload_blake3(kind.to_u8(), &payload);
        self.wal_frames.push((kind.to_u8(), payload.clone()));
        self.staged_events.push(GateEvent { seq, kind, payload });
        SeqAck { seq, frame_hash }
    }

    fn tip(&self) -> u64 {
        self.base_len + self.staged_events.len() as u64
    }

    fn event_at(&self, seq: u64) -> Option<GateEvent> {
        if seq < self.base_len {
            return self.base.event_at(seq);
        }
        let rel = usize::try_from(seq - self.base_len).ok()?;
        let ev = self.staged_events.get(rel)?;
        (ev.seq == seq).then(|| ev.clone())
    }

    fn visit_events_before(&self, bound: u64, visitor: &mut dyn FnMut(&GateEvent) -> bool) {
        let mut keep_going = true;
        self.base
            .visit_events_before(bound.min(self.base_len), &mut |ev| {
                keep_going = visitor(ev);
                keep_going
            });
        if keep_going && bound > self.base_len {
            for ev in &self.staged_events {
                if ev.seq >= bound || !visitor(ev) {
                    break;
                }
            }
        }
    }
}
