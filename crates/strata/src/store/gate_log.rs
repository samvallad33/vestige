//! The strata-gate `EventLog` adapter over a `StrataLog`.
//!
//! The gate runtime sees ONLY gate-record frames (kinds 1..=7); store data
//! frames (32/33) are invisible to it. Because store frames interleave with
//! gate frames in the log, the adapter maintains its OWN dense, 0-based seq
//! space over gate frames alone — exactly the contract `EventLog` documents
//! ("seqs are allocated densely in append order starting at 0"). All gate
//! invariants (propose < gate < effect windows, blast-radius fact ids,
//! `ReadNoReceipt` duty checks) are consistent within that space.
//!
//! The frame cache is shared across clones (single-writer v1), so a runtime
//! constructed per mutation sees every prior append without re-reading the
//! log. The cache is `Arc<Mutex>`-backed so `StrataStore` is `Send` and the
//! MCP runtime can hold it. Callers still admit one write at a time.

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
                // Log seqs are 1-based; gate seqs are dense from 0.
                Some(GateEvent {
                    seq: 0,
                    kind,
                    payload: f.payload.clone(),
                })
            })
            .collect::<Vec<_>>();
        // Assign the dense gate seqs after filtering (store frames must not
        // open holes in the gate seq space).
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
                // The log refused the frame and kept nothing of it. Park the
                // error for the store, which stops the write before it uses
                // this placeholder ack.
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
