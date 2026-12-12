//! Re-derivation: replay the log, re-evaluate every GATE with its pinned
//! policy over the prefix, return the verdicts. The sibling kernel's
//! `verify()` compares these bit-for-bit with the stored verdicts.

use std::collections::HashMap;

use crate::gate::inputs::{GateInputs, PrefixTracker, compute_inputs};
use crate::gate::log::EventLog;
use crate::gate::policy::{Policy, gate_verdict};
use crate::gate::record::{GateError, Propose, RecordKind, Verdict};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RederiveError {
    /// A GATE cites a proposal seq that holds no PROPOSE.
    UnknownProposal { gate_seq: u64, propose_seq: u64 },
    /// A payload failed to decode.
    Malformed(GateError),
}

impl core::fmt::Display for RederiveError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            RederiveError::UnknownProposal {
                gate_seq,
                propose_seq,
            } => {
                write!(
                    f,
                    "GATE at seq {gate_seq} cites missing proposal {propose_seq}"
                )
            }
            RederiveError::Malformed(e) => write!(f, "malformed record: {e}"),
        }
    }
}

impl std::error::Error for RederiveError {}

/// Re-derive every GATE's verdict under `pinned`, in log order. Uses exactly
/// the same pure path that produced the stored verdicts
/// ([`crate::gate::policy::gate_verdict`] over [`crate::gate::inputs::compute_inputs`]),
/// so for any gate decided under `pinned` the re-derived verdict is
/// bit-for-bit equal to the stored one. Gates recorded under an older policy
/// (their `policy_hash` differs from `pinned`'s) are still re-evaluated under
/// `pinned`; the verdict (and hash) mismatch against the stored record is
/// precisely what `verify()` reports.
///
/// The runtime-bound form is [`crate::gate::GateRuntime::rederive_verdicts`], which
/// supplies the pinned policy the runtime holds; policy content is not
/// embedded in the log (GATE records carry `policy_hash` only), so the
/// standalone function takes the pinned policy explicitly.
pub fn rederive_verdicts(
    log: &dyn EventLog,
    pinned: &Policy,
) -> Result<Vec<(u64, Verdict)>, RederiveError> {
    let mut out = Vec::new();
    let mut err: Option<RederiveError> = None;
    let mut propose_data: HashMap<u64, (Propose, GateInputs)> = HashMap::new();
    let mut tracker = PrefixTracker::new();

    log.visit_events_before(u64::MAX, &mut |ev| {
        if ev.kind == RecordKind::Propose {
            if let Some(propose) = ev.propose() {
                let inputs = tracker.snapshot_inputs(&propose.context);
                propose_data.insert(ev.seq, (propose, inputs));
            }
        } else if ev.kind == RecordKind::Gate {
            let Some(gate) = ev.gate() else {
                err = Some(RederiveError::Malformed(GateError::MalformedRecord {
                    seq: ev.seq,
                }));
                return false;
            };
            if let Some((propose, inputs)) = propose_data.get(&gate.propose_seq) {
                out.push((ev.seq, gate_verdict(pinned, propose, inputs)));
            } else {
                // Pathological out-of-order log fallback
                let Some(propose_ev) = log
                    .event_at(gate.propose_seq)
                    .filter(|e| e.kind == RecordKind::Propose)
                else {
                    err = Some(RederiveError::UnknownProposal {
                        gate_seq: ev.seq,
                        propose_seq: gate.propose_seq,
                    });
                    return false;
                };
                let Some(propose) = propose_ev.propose() else {
                    err = Some(RederiveError::Malformed(GateError::MalformedRecord {
                        seq: propose_ev.seq,
                    }));
                    return false;
                };
                match compute_inputs(log, gate.propose_seq) {
                    Ok(inputs) => out.push((ev.seq, gate_verdict(pinned, &propose, &inputs))),
                    Err(e) => {
                        err = Some(RederiveError::Malformed(e));
                        return false;
                    }
                }
            }
        }
        tracker.observe(ev);
        true
    });

    if let Some(e) = err {
        return Err(e);
    }
    Ok(out)
}
