//! Kernel/gate store layout verification routines.

use std::path::Path;
use std::time::Instant;

use strata::gate::log::{EventLog, MemLog};
use strata::gate::record::{GateRecord, RecordKind};
use strata::gate::{Policy, rederive_verdicts, sweep};
use strata::kernel::checkpoint::{Checkpoint, MAGIC, checkpoint_hash, state_root};
use strata::kernel::event::{ReviewEvent, StrataEvent};
use strata::kernel::kernel::kernel_for;
use strata::kernel::state::State;
use strata::kernel::verify::{VerifyError, verify_with_head};

use super::layout::{
    decode_gate_frames, decode_kernel_records, gate_frame_hash, read_bytes_exact_32, store_paths,
};
use super::report::{GapKind, VerifyFailure, VerifyReport};

fn read_raw(path: &Path, file: &'static str, failures: &mut Vec<VerifyFailure>) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| {
        failures.push(VerifyFailure::Io {
            file,
            error: e.to_string(),
        });
        Vec::new()
    })
}

fn read_anchor(
    path: &Path,
    file: &'static str,
    failures: &mut Vec<VerifyFailure>,
) -> Option<[u8; 32]> {
    match read_bytes_exact_32(path) {
        Ok(h) => Some(h),
        Err(error) => {
            failures.push(VerifyFailure::Io { file, error });
            None
        }
    }
}

/// Verify the strata store rooted at `dir` (see [`super::layout`] for the file contract).
pub fn verify_store(dir: &Path) -> VerifyReport {
    let started = Instant::now();
    let mut failures: Vec<VerifyFailure> = Vec::new();
    let paths = store_paths(dir);

    let kernel_bytes = read_raw(&paths.kernel_log, "kernel.log", &mut failures);
    let kernel_records = decode_kernel_records(&kernel_bytes).unwrap_or_else(|(seq, what)| {
        failures.push(VerifyFailure::Malformed {
            file: "kernel.log",
            seq,
            what,
        });
        Vec::new()
    });

    let checkpoint_bytes = read_raw(
        &paths.kernel_checkpoints,
        "kernel.checkpoints",
        &mut failures,
    );
    let checkpoints: Vec<Checkpoint> = borsh::from_slice(&checkpoint_bytes).unwrap_or_else(|e| {
        failures.push(VerifyFailure::Malformed {
            file: "kernel.checkpoints",
            seq: None,
            what: format!("borsh Vec<Checkpoint>: {e}"),
        });
        Vec::new()
    });

    let kernel_head = read_anchor(&paths.kernel_head, "kernel.head", &mut failures);

    let gate_bytes = read_raw(&paths.gate_log, "gate.log", &mut failures);
    let gate_frames = decode_gate_frames(&gate_bytes).unwrap_or_else(|(seq, what)| {
        failures.push(VerifyFailure::Malformed {
            file: "gate.log",
            seq,
            what,
        });
        Vec::new()
    });

    let policy_bytes = read_raw(&paths.gate_policy, "gate.policy", &mut failures);
    let policy: Policy = borsh::from_slice(&policy_bytes).unwrap_or_else(|e| {
        failures.push(VerifyFailure::Malformed {
            file: "gate.policy",
            seq: None,
            what: format!("borsh Policy: {e}"),
        });
        Policy::default()
    });

    let gate_head = read_anchor(&paths.gate_head, "gate.head", &mut failures);

    let mut checkpoint_chain_ok = !checkpoints.is_empty();
    if checkpoint_chain_ok {
        let mut prev_hash = [0u8; 32];
        let mut prev_log_seq: Option<u64> = None;
        for (index, cp) in checkpoints.iter().enumerate() {
            let broken = |what: &'static str| VerifyFailure::CheckpointChain {
                index,
                log_seq: cp.log_seq,
                what,
            };
            if cp.magic != MAGIC {
                failures.push(broken("bad magic"));
                checkpoint_chain_ok = false;
            }
            if !strata::kernel::fsrs::is_known_algo_version(cp.algo_version) {
                failures.push(broken("unknown algorithm version"));
                checkpoint_chain_ok = false;
            }
            if prev_log_seq.is_some_and(|pls| cp.log_seq <= pls) {
                failures.push(broken("log_seq not strictly increasing"));
                checkpoint_chain_ok = false;
            }
            if cp.prev_checkpoint != prev_hash {
                failures.push(broken("prev_checkpoint != recomputed hash of predecessor"));
                checkpoint_chain_ok = false;
            }
            prev_hash = checkpoint_hash(cp);
            prev_log_seq = Some(cp.log_seq);
        }
        if let Some(anchor) = kernel_head {
            if checkpoints.last().map_or([0; 32], checkpoint_hash) != anchor {
                failures.push(VerifyFailure::KernelHeadAnchorMismatch);
                checkpoint_chain_ok = false;
            }
        } else {
            checkpoint_chain_ok = false;
        }
    } else {
        failures.push(VerifyFailure::Malformed {
            file: "kernel.checkpoints",
            seq: None,
            what: "no checkpoints (at least a genesis checkpoint is required)".to_string(),
        });
    }

    let mut state_root_matches = !checkpoints.is_empty() && !kernel_records.is_empty();
    {
        let mut state = State::default();
        let mut record_iter = kernel_records.iter().peekable();
        let mut last_applied: Option<u64> = None;
        for (index, cp) in checkpoints.iter().enumerate() {
            let Ok(apply) = kernel_for::<ReviewEvent>(cp.algo_version) else {
                state_root_matches = false;
                continue;
            };
            while let Some(record) = record_iter.peek() {
                if record.seq > cp.log_seq {
                    break;
                }
                let seq = record.seq;
                let event: ReviewEvent = match borsh::from_slice::<ReviewEvent>(&record.payload) {
                    Ok(e) if e.seq() == seq => e,
                    Ok(e) => {
                        failures.push(VerifyFailure::Malformed {
                            file: "kernel.log",
                            seq: Some(seq),
                            what: format!("event.seq() {} != frame seq", e.seq()),
                        });
                        state_root_matches = false;
                        record_iter.next();
                        continue;
                    }
                    Err(e) => {
                        failures.push(VerifyFailure::Malformed {
                            file: "kernel.log",
                            seq: Some(seq),
                            what: format!("borsh ReviewEvent: {e}"),
                        });
                        state_root_matches = false;
                        record_iter.next();
                        continue;
                    }
                };
                if *blake3::hash(&record.payload).as_bytes() != record.event_hash {
                    failures.push(VerifyFailure::Kernel(VerifyError::EventHashMismatch {
                        seq,
                    }));
                    state_root_matches = false;
                }
                if let Some(prev) = last_applied
                    && seq <= prev
                {
                    failures.push(VerifyFailure::Kernel(VerifyError::OutOfOrderEvent {
                        seq,
                        applied_seq: prev,
                    }));
                    state_root_matches = false;
                }
                apply(&mut state, &event);
                last_applied = Some(seq);
                record_iter.next();
            }
            let actual = state_root(&state);
            if actual != cp.state_root {
                failures.push(VerifyFailure::Kernel(VerifyError::StateRootMismatch {
                    index,
                    log_seq: cp.log_seq,
                    expected: cp.state_root,
                    actual,
                }));
                state_root_matches = false;
            }
        }
        if let Some(extra) = record_iter.peek() {
            failures.push(VerifyFailure::Kernel(VerifyError::TrailingEvents {
                first_extra_seq: extra.seq,
            }));
            state_root_matches = false;
        }
    }
    if kernel_records.is_empty()
        && let Some(cp) = checkpoints.first()
    {
        if cp.log_seq == 0 && cp.state_root == state_root(&State::default()) {
            state_root_matches = true;
        } else {
            failures.push(VerifyFailure::CheckpointChain {
                index: 0,
                log_seq: cp.log_seq,
                what: "empty log but genesis checkpoint is not the empty-state root",
            });
            state_root_matches = false;
        }
    }

    let events = kernel_records.iter().map(|record| {
        let event: ReviewEvent = borsh::from_slice(&record.payload).unwrap_or(ReviewEvent {
            card_id: 0,
            rating: 0,
            event_seq: 0,
        });
        (record.seq, record.event_hash, event)
    });
    let kernel_ok = match verify_with_head(&checkpoints, kernel_head, events) {
        Ok(()) => true,
        Err(e) => {
            let candidate = VerifyFailure::Kernel(e);
            if !failures.contains(&candidate) {
                failures.push(candidate);
            }
            false
        }
    };

    let mut gate_tail_ok = true;
    let mut expected: u64 = 0;
    for frame in &gate_frames {
        if frame.seq != expected {
            failures.push(VerifyFailure::GateSeqNotDense {
                seq: frame.seq,
                expected,
            });
            gate_tail_ok = false;
        }
        expected = frame.seq.saturating_add(1);
    }
    if let Some(anchor) = gate_head {
        let recomputed = gate_frames.last().map_or_else(
            || *blake3::hash(b"").as_bytes(),
            |f| gate_frame_hash(f.seq, f.kind, &f.payload),
        );
        if recomputed != anchor {
            failures.push(VerifyFailure::GateHeadAnchorMismatch);
            gate_tail_ok = false;
        }
    } else {
        gate_tail_ok = false;
    }

    let mut view = MemLog::new();
    for frame in &gate_frames {
        view.append(frame.kind, frame.payload.clone());
    }

    let mut gate_verdicts_rederived = true;
    let mut stored: Vec<(u64, strata::gate::Verdict)> = Vec::new();
    for f in gate_frames.iter().filter(|f| f.kind == RecordKind::Gate) {
        if let Ok(record) = borsh::from_slice::<GateRecord>(&f.payload) {
            stored.push((f.seq, record.verdict));
        } else {
            gate_verdicts_rederived = false;
            failures.push(VerifyFailure::VerdictMismatch { gate_seq: f.seq });
        }
    }
    match rederive_verdicts(&view, &policy) {
        Ok(rederived) => {
            if rederived != stored {
                let mut rd = rederived;
                let mut st = stored;
                rd.sort_by_key(|(seq, _)| *seq);
                st.sort_by_key(|(seq, _)| *seq);
                for (r, s) in rd.iter().zip(&st) {
                    if r != s {
                        failures.push(VerifyFailure::VerdictMismatch { gate_seq: r.0 });
                        gate_verdicts_rederived = false;
                    }
                }
                if rd.len() != st.len() {
                    gate_verdicts_rederived = false;
                }
            }
        }
        Err(e) => {
            failures.push(VerifyFailure::Rederive(e.to_string()));
            gate_verdicts_rederived = false;
        }
    }

    let mut gaps: Vec<GapKind> = Vec::new();
    for gap in sweep(&view) {
        let (kind, seq) = match &gap.detail {
            strata::gate::GapDetail::OrphanEffect { effect_seq, .. } => {
                (GapKind::OrphanEffect, *effect_seq)
            }
            strata::gate::GapDetail::ReadNoReceipt { reader_seq, .. } => {
                (GapKind::ReadNoReceipt, *reader_seq)
            }
            strata::gate::GapDetail::DutySeqGap {
                expected, found, ..
            } => {
                failures.push(VerifyFailure::GateSeqNotDense {
                    seq: *found,
                    expected: *expected,
                });
                (GapKind::DutySeqGap, *found)
            }
        };
        failures.push(VerifyFailure::StructuralGap { kind, seq });
        if !gaps.contains(&kind) {
            gaps.push(kind);
        }
    }

    VerifyReport {
        log_tail_ok: kernel_ok && gate_tail_ok,
        checkpoint_chain_ok,
        state_root_matches,
        gate_verdicts_rederived,
        gaps,
        duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        failures,
    }
}

/// Recompute-and-compare helper for callers holding already-decoded artifacts.
pub fn verify_decoded(
    checkpoints: &[Checkpoint],
    kernel_head: [u8; 32],
    records: &[(u64, [u8; 32], Vec<u8>)],
) -> Result<(), VerifyError> {
    let events = records.iter().map(|(seq, hash, payload)| {
        #[expect(
            clippy::expect_used,
            reason = "differential harness passes valid borsh ReviewEvent frame payloads"
        )]
        let event: ReviewEvent = borsh::from_slice(payload).expect("frame payload decodes");
        (*seq, *hash, event)
    });
    verify_with_head(checkpoints, Some(kernel_head), events)
}
