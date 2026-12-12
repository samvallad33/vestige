//! GAP sweep — structural violations over the log. Returns the GAP records;
//! the integrator (or [`crate::gate::GateRuntime::commit_gap`]) lands them.

use std::collections::{HashMap, HashSet};

use crate::gate::admit::{Rejected, admission_check};
use crate::gate::inputs::{GateInputs, PrefixTracker};
use crate::gate::log::EventLog;
use crate::gate::record::{
    ActionKindCode, DutyKind, GapDetail, GapRecord, GateRecord, Propose, RecordKind, Verdict,
};

/// Sweep the log for structural violations in a single streaming O(E) pass:
///
/// - **OrphanEffect** — an EFFECT whose admission check over the window
///   before it fails (no covering proposal, no admitting gate, non-Allow
///   latest gate, or inputs drift). Policy staleness is deliberately NOT
///   re-checked here: a policy rotation retro-stales gates at admission
///   time, and re-flagging historically admitted effects would be
///   anachronistic.
/// - **ReadNoReceipt** — a PROPOSE context id referencing a fact with no
///   producing WRITE effect earlier in the log (fact ids are WRITE-effect
///   seqs).
/// - **DutySeqGap** — a hole in the duty sequence counters. Source 0 is the
///   single append path; the expected counter is dense 0,1,2,...
pub fn sweep(log: &dyn EventLog) -> Vec<GapRecord> {
    let mut seq_gaps = Vec::new();
    let mut work_gaps = Vec::new();

    let mut expected: u64 = 0;
    let mut created: HashSet<u64> = HashSet::new();
    let mut proposes: HashMap<u64, Propose> = HashMap::new();
    let mut propose_inputs: HashMap<u64, GateInputs> = HashMap::new();
    let mut latest_gates: HashMap<u64, (u64, GateRecord)> = HashMap::new();
    let mut tracker = PrefixTracker::new();

    log.visit_events_before(u64::MAX, &mut |ev| {
        if ev.seq != expected {
            seq_gaps.push(GapRecord {
                duty: DutyKind::DutySeqGap,
                detail: GapDetail::DutySeqGap {
                    source: 0,
                    expected,
                    found: ev.seq,
                },
            });
        }
        expected = ev.seq.saturating_add(1);

        match ev.kind {
            RecordKind::Propose => {
                if let Some(p) = ev.propose() {
                    let inputs = tracker.snapshot_inputs(&p.context);
                    for id in &p.context {
                        if !created.contains(id) {
                            work_gaps.push(GapRecord {
                                duty: DutyKind::ReadNoReceipt,
                                detail: GapDetail::ReadNoReceipt {
                                    reader_seq: ev.seq,
                                    dangling_id: *id,
                                },
                            });
                        }
                    }
                    propose_inputs.insert(ev.seq, inputs);
                    proposes.insert(ev.seq, p);
                }
            }
            RecordKind::Gate => {
                if let Some(gate) = ev.gate()
                    && ev.seq > gate.propose_seq
                {
                    latest_gates.insert(gate.propose_seq, (ev.seq, gate));
                }
            }
            RecordKind::Effect => {
                let mut admitted_effect = false;
                if let Some(effect) = ev.effect() {
                    let check_res = if effect.propose_seq >= ev.seq {
                        admission_check(log, &effect, ev.seq, None)
                    } else {
                        match proposes.get(&effect.propose_seq) {
                            None => Err(Rejected::NoProposal),
                            Some(p) if p.action_hash != effect.action_hash => {
                                Err(Rejected::NoProposal)
                            }
                            Some(_) => match latest_gates.get(&effect.propose_seq) {
                                None => Err(Rejected::NoGate),
                                Some((gate_seq, _)) if *gate_seq != effect.gate_seq => {
                                    Err(Rejected::NoGate)
                                }
                                Some((_, gate)) if gate.verdict != Verdict::Allow => {
                                    Err(Rejected::GateDenied)
                                }
                                Some((_, gate)) => match propose_inputs.get(&effect.propose_seq) {
                                    Some(recomputed) if *recomputed == gate.inputs => Ok(()),
                                    _ => Err(Rejected::InputsDrift),
                                },
                            },
                        }
                    };
                    if let Err(reason) = check_res {
                        work_gaps.push(GapRecord {
                            duty: DutyKind::OrphanEffect,
                            detail: GapDetail::OrphanEffect {
                                effect_seq: ev.seq,
                                propose_seq: effect.propose_seq,
                                reason: reason.code(),
                            },
                        });
                    } else {
                        admitted_effect = true;
                        if proposes
                            .get(&effect.propose_seq)
                            .is_some_and(|p| p.action_kind == ActionKindCode::WRITE)
                        {
                            created.insert(ev.seq);
                        }
                    }
                } else {
                    work_gaps.push(GapRecord {
                        duty: DutyKind::OrphanEffect,
                        detail: GapDetail::OrphanEffect {
                            effect_seq: ev.seq,
                            propose_seq: 0,
                            reason: Rejected::NoProposal.code(),
                        },
                    });
                }
                if !admitted_effect {
                    return true;
                }
            }
            _ => {}
        }
        tracker.observe(ev);
        true
    });

    seq_gaps.extend(work_gaps);
    seq_gaps
}
