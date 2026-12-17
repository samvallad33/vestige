//! `GateRuntime` — the writer. The ONLY append path for effects is
//! [`GateRuntime::commit_effect`], which runs [`crate::gate::admit`] first.

use std::collections::{BTreeSet, HashSet};

use borsh::BorshSerialize;

use crate::gate::admit::{Rejected, admit};
use crate::gate::inputs::compute_inputs;
use crate::gate::log::{EventLog, SeqAck};
use crate::gate::policy::{Policy, gate_verdict};
use crate::gate::record::{
    AlertAckRecord, CanaryRecord, EffectRecord, GateError, GateRecord, LessonAlarmRecord, Propose,
    RecordKind, Verdict,
};

/// Deterministic gate runtime over an arbitrary [`EventLog`].
///
/// The runtime owns the pinned policy (`pin_policy` rotates it; a GATE's
/// recorded `policy_hash` pins the policy it was decided under, so rotating
/// the policy retro-stales earlier Allow gates — admission then rejects with
/// [`Rejected::GateStale`]).
pub struct GateRuntime<L: EventLog> {
    log: L,
    pinned: Policy,
}

#[allow(
    clippy::expect_used,
    reason = "borsh serialization of fixed gate records to Vec<u8> is infallible"
)]
fn to_vec<T: BorshSerialize>(value: &T) -> Vec<u8> {
    borsh::to_vec(value).expect("borsh serialization of gate records is infallible")
}

impl<L: EventLog> GateRuntime<L> {
    pub fn new(log: L, pinned: Policy) -> Self {
        Self { log, pinned }
    }

    /// Read-only log view.
    pub fn log(&self) -> &L {
        &self.log
    }

    /// Consume the runtime, handing the log back to the integrator.
    pub fn into_inner(self) -> L {
        self.log
    }

    /// Rotate the pinned policy. Earlier Allow gates become stale at
    /// admission (their recorded policy_hash no longer matches).
    pub fn pin_policy(&mut self, policy: Policy) {
        self.pinned = policy;
    }

    pub fn pinned(&self) -> &Policy {
        &self.pinned
    }

    /// Append a PROPOSE. If its context references any planted canary id, the
    /// runtime appends an ALERT per tripped canary (sorted by canary id)
    /// immediately after; later causal descendants then see `canary_hits > 0` and
    /// Allow-verdicts are clamped to Hold ([`crate::gate::policy::gate_verdict`]).
    #[allow(
        clippy::needless_pass_by_value,
        reason = "public event-commit API takes ownership of Propose by value"
    )]
    pub fn commit_propose(&mut self, propose: Propose) -> SeqAck {
        let mut tripped: BTreeSet<u64> = BTreeSet::new();
        if !propose.context.is_empty() {
            let ctx: HashSet<u64> = propose.context.iter().copied().collect();
            self.log.visit_events_before(u64::MAX, &mut |e| {
                if e.kind == RecordKind::Canary
                    && let Some(c) = e.canary()
                    && ctx.contains(&c.canary_id)
                {
                    tripped.insert(c.canary_id);
                }
                true
            });
        }

        let ack = self.log.append(RecordKind::Propose, to_vec(&propose));
        for canary_id in tripped {
            let alert = crate::gate::record::AlertRecord {
                canary_id,
                reader_seq: ack.seq,
            };
            self.log.append(RecordKind::Alert, to_vec(&alert));
        }
        ack
    }

    /// Evaluate the pinned policy over the prefix before `propose_seq` and
    /// append the GATE record (change+verdict land as one signed record).
    pub fn commit_gate(&mut self, propose_seq: u64) -> Result<SeqAck, GateError> {
        let propose = load_propose(&self.log, propose_seq)?;
        let gate_inputs = compute_inputs(&self.log, propose_seq)?;
        let verdict = gate_verdict(&self.pinned, &propose, &gate_inputs);
        let record = GateRecord {
            propose_seq,
            verdict,
            policy_hash: self.pinned.policy_hash(),
            inputs: gate_inputs,
        };
        Ok(self.log.append(RecordKind::Gate, to_vec(&record)))
    }

    /// The ONLY append path for effects: [`admit`] first, append second. A
    /// write with no approving verdict before it in the log never lands.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "public event-commit API takes ownership of EffectRecord by value"
    )]
    pub fn commit_effect(&mut self, effect: EffectRecord) -> Result<SeqAck, Rejected> {
        admit(&self.log, &effect, &self.pinned)?;
        Ok(self.log.append(RecordKind::Effect, to_vec(&effect)))
    }

    /// Pure admission check (no append).
    pub fn admit(&self, effect: &EffectRecord) -> Result<SeqAck, Rejected> {
        admit(&self.log, effect, &self.pinned)
    }

    #[allow(
        clippy::needless_pass_by_value,
        reason = "public event-commit API takes ownership of LessonAlarmRecord by value"
    )]
    pub fn commit_lesson_alarm(&mut self, alarm: LessonAlarmRecord) -> SeqAck {
        self.log.append(RecordKind::LessonAlarm, to_vec(&alarm))
    }

    /// Plant a canary. Any later record referencing `canary_id` (via a
    /// PROPOSE context) trips an ALERT and auto-holds causal descendants.
    pub fn commit_canary(&mut self, canary_id: u64) -> SeqAck {
        let record = CanaryRecord { canary_id };
        self.log.append(RecordKind::Canary, to_vec(&record))
    }

    /// Acknowledge active canary alerts (`Some(canary_id)` for a single canary,
    /// or `None` to clear all active canary alerts up to the current log tip).
    pub fn acknowledge_canary_alerts(&mut self, canary_id: Option<u64>) -> SeqAck {
        let up_to_seq = self.log.tip().saturating_sub(1);
        let record = AlertAckRecord {
            canary_id,
            up_to_seq,
        };
        self.log.append(RecordKind::AlertAck, to_vec(&record))
    }

    /// Append a GAP record (sweep results land in the log via this path).
    #[allow(
        clippy::needless_pass_by_value,
        reason = "public event-commit API takes ownership of GapRecord by value"
    )]
    pub fn commit_gap(&mut self, gap: crate::gate::record::GapRecord) -> SeqAck {
        self.log.append(RecordKind::Gap, to_vec(&gap))
    }

    /// Convenience: the latest recorded gate verdict for a proposal, if any.
    pub fn latest_gate(&self, propose_seq: u64) -> Option<(u64, Verdict)> {
        let tip = self.log.tip();
        for seq in (0..tip).rev() {
            if let Some(ev) = self.log.event_at(seq)
                && ev.kind == RecordKind::Gate
                && let Some(g) = ev.gate()
                && g.propose_seq == propose_seq
            {
                return Some((ev.seq, g.verdict));
            }
        }
        None
    }

    /// Re-derive every GATE's verdict under the pinned policy (see
    /// [`crate::gate::rederive_verdicts`]).
    pub fn rederive_verdicts(
        &self,
    ) -> Result<Vec<(u64, Verdict)>, crate::gate::rederive::RederiveError> {
        crate::gate::rederive::rederive_verdicts(&self.log, &self.pinned)
    }

    /// Structural sweep (see [`crate::gate::sweep`]).
    pub fn sweep(&self) -> Vec<crate::gate::record::GapRecord> {
        crate::gate::sweep::sweep(&self.log)
    }
}

fn load_propose(log: &dyn EventLog, propose_seq: u64) -> Result<Propose, GateError> {
    let ev = log
        .event_at(propose_seq)
        .filter(|e| e.kind == RecordKind::Propose)
        .ok_or(GateError::UnknownProposal { seq: propose_seq })?;
    ev.decode()
}
