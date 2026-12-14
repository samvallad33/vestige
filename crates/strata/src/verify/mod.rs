//! # strata-verify — the determinism/parity gate for the SQLite→STRATA flip
//!
//! `verify_store(dir)` recomputes EVERYTHING a strata store claims about
//! itself and never trusts a single byte of stored summary state:
//!
//! * **kernel side** — `kernel.log` (framed `(seq, event_hash, borsh event)`
//!   records), `kernel.checkpoints` (`borsh(Vec<Checkpoint>)`), and
//!   `kernel.head` (the 32-byte external anchor of the head checkpoint) are
//!   re-read as raw bytes; the checkpoint chain links, the head anchor, every
//!   per-event hash, seq monotonicity, segment versioning, and the state root
//!   at every checkpoint boundary are all RECOMPUTED via
//!   `strata::kernel::verify::verify_with_head` plus an independent explicit
//!   fold pass.
//! * **gate side** — `gate.log` (framed `(seq, kind, payload)` records),
//!   `gate.policy` (`borsh(Policy)`), and `gate.head` (the 32-byte frame-hash
//!   anchor of the last gate frame) are re-read as raw bytes; frame seqs must
//!   be dense from 0, the last frame hash must equal the anchor, every stored
//!   GATE verdict must be re-derived bit-for-bit under the stored policy
//!   (`strata::gate::rederive_verdicts`), and the structural sweep
//!   (`strata::gate::sweep`) must come back empty.
//!
//! This store layout is the on-disk contract the sibling `strata-store` crate
//! must emit; until that crate merges, the differential harness
//! (`tests/differential` in the vestige repo) materializes the layout
//! directly from the gate/kernel crates, and this crate verifies it.
//!
//! Every failure names the offending `seq` (or checkpoint `log_seq` + index)
//! in its `Display`, so a tampered byte is reported against the exact record
//! that tampering broke.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod layout;
mod live;
pub mod migration;
mod pin;
mod readonly;

use std::fmt;
use std::path::Path;
use std::time::Instant;

use layout::{
    decode_gate_frames, decode_kernel_records, gate_frame_hash, read_bytes_exact_32, store_paths,
};
use serde::Serialize;
use strata::gate::Policy;
use strata::gate::log::{EventLog, MemLog};
use strata::gate::record::{GateRecord, RecordKind};
use strata::gate::rederive_verdicts;
use strata::gate::sweep;
use strata::kernel::checkpoint::{Checkpoint, MAGIC, checkpoint_hash, state_root};
use strata::kernel::event::{ReviewEvent, StrataEvent};
use strata::kernel::kernel::kernel_for;
use strata::kernel::state::State;
use strata::kernel::verify::{VerifyError, verify_with_head};

/// Structural violation kinds reported by the gate sweep, mirrored from
/// `strata::gate::record::DutyKind` so the report stays plain data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GapKind {
    /// An EFFECT whose admission check over the window before it fails
    /// (e.g. forged with no admitting GATE).
    OrphanEffect,
    /// A PROPOSE context id with no producing WRITE effect in the prefix.
    ReadNoReceipt,
    /// A hole in the frame sequence counters.
    DutySeqGap,
}

impl fmt::Display for GapKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GapKind::OrphanEffect => f.write_str("orphan_effect"),
            GapKind::ReadNoReceipt => f.write_str("read_no_receipt"),
            GapKind::DutySeqGap => f.write_str("duty_seq_gap"),
        }
    }
}

/// Why verification failed. Every variant names the offending seq (or the
/// checkpoint's `log_seq` plus its index) so tampering is pinpointed.
///
/// Serialized as its `Display` string (which always carries the seq) so the
/// CLI JSON report stays stable across internal refactors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyFailure {
    /// A store file could not be read.
    Io {
        /// File name within the store dir (e.g. `kernel.log`).
        file: &'static str,
        /// Lower-level error text.
        error: String,
    },
    /// A store file could not be decoded (truncated frame, bad borsh, wrong
    /// anchor length). `seq` is the offending record when known.
    Malformed {
        /// File name within the store dir.
        file: &'static str,
        /// Offending record seq, when the failure is frame-local.
        seq: Option<u64>,
        /// What failed to decode.
        what: String,
    },
    /// The kernel replay verifier failed; names the seq (or checkpoint
    /// log_seq + index) per its own `Display`.
    Kernel(VerifyError),
    /// An explicit checkpoint-chain recomputation failed.
    CheckpointChain {
        /// Index of the offending checkpoint.
        index: usize,
        /// Its claimed log position.
        log_seq: u64,
        /// What failed.
        what: &'static str,
    },
    /// The recomputed kernel head hash differs from the `kernel.head` anchor.
    KernelHeadAnchorMismatch,
    /// The recomputed last gate frame hash differs from the `gate.head` anchor.
    GateHeadAnchorMismatch,
    /// Gate frame seqs are not dense from 0.
    GateSeqNotDense {
        /// Offending frame seq.
        seq: u64,
        /// Expected dense seq at that position.
        expected: u64,
    },
    /// A stored GATE verdict differs from the re-derived one under the stored
    /// policy.
    VerdictMismatch {
        /// The GATE record's seq.
        gate_seq: u64,
    },
    /// Rederivation itself failed (unknown proposal / malformed record).
    Rederive(String),
    /// The structural sweep flagged a record (e.g. a forged EFFECT with no
    /// admitting GATE before it in the log).
    StructuralGap {
        /// The violation kind.
        kind: GapKind,
        /// The offending record's seq.
        seq: u64,
    },
}

impl fmt::Display for VerifyFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VerifyFailure::Io { file, error } => write!(f, "{file}: read failed: {error}"),
            VerifyFailure::Malformed { file, seq, what } => match seq {
                Some(seq) => write!(f, "{file}: malformed record at seq {seq}: {what}"),
                None => write!(f, "{file}: malformed: {what}"),
            },
            VerifyFailure::Kernel(e) => write!(f, "kernel replay: {e}"),
            VerifyFailure::CheckpointChain {
                index,
                log_seq,
                what,
            } => write!(f, "checkpoint[{index}] (log_seq {log_seq}): {what}"),
            VerifyFailure::KernelHeadAnchorMismatch => {
                write!(
                    f,
                    "kernel.head anchor != recomputed hash of head checkpoint"
                )
            }
            VerifyFailure::GateHeadAnchorMismatch => {
                write!(f, "gate.head anchor != recomputed hash of last gate frame")
            }
            VerifyFailure::GateSeqNotDense { seq, expected } => {
                write!(f, "gate log seq {seq}: not dense (expected {expected})")
            }
            VerifyFailure::VerdictMismatch { gate_seq } => write!(
                f,
                "GATE at seq {gate_seq}: stored verdict differs from re-derived verdict"
            ),
            VerifyFailure::Rederive(e) => write!(f, "rederive failed: {e}"),
            VerifyFailure::StructuralGap { kind, seq } => {
                write!(f, "gate log seq {seq}: structural violation {kind}")
            }
        }
    }
}

impl Serialize for VerifyFailure {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

/// The store verification report. Every boolean is the result of a
/// recomputation from raw bytes in this call — nothing is read from stored
/// "ok" flags or summaries.
#[derive(Debug, Clone, Serialize)]
pub struct VerifyReport {
    /// `true` when the kernel replay verifier passes end to end (event
    /// hashes, ordering, segment versions, no trailing events past the head
    /// checkpoint) AND the head checkpoint hash matches the `kernel.head`
    /// anchor AND the gate log frames are dense with the last frame hash
    /// matching the `gate.head` anchor. This is the strata-layer
    /// `verify_tail` concern.
    pub log_tail_ok: bool,
    /// `true` when the checkpoint chain recomputes cleanly: correct magic,
    /// known algorithm versions, strictly increasing `log_seq`s, and every
    /// `prev_checkpoint` equal to the recomputed hash of its predecessor.
    pub checkpoint_chain_ok: bool,
    /// `true` when the independent replay fold's `state_root` equals the
    /// stored root at EVERY checkpoint boundary, bit for bit.
    pub state_root_matches: bool,
    /// `true` when every stored GATE verdict is re-derived bit-for-bit under
    /// the stored policy over the same log prefix.
    pub gate_verdicts_rederived: bool,
    /// Structural violations found by the gate sweep (empty on a clean log).
    pub gaps: Vec<GapKind>,
    /// Wall time spent inside `verify_store`, milliseconds.
    pub duration_ms: u64,
    /// Every failure, each naming the offending seq / checkpoint position.
    /// Empty iff [`VerifyReport::ok`].
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<VerifyFailure>,
}

impl VerifyReport {
    /// All checks passed: every recomputed boolean is `true`, the sweep found
    /// no gaps, and no failure was recorded.
    pub fn ok(&self) -> bool {
        self.log_tail_ok
            && self.checkpoint_chain_ok
            && self.state_root_matches
            && self.gate_verdicts_rederived
            && self.gaps.is_empty()
            && self.failures.is_empty()
    }
}

/// Verify the strata store rooted at `dir` (see [`layout`] for the file
/// contract). Recomputes everything; never trusts stored summaries.
pub fn verify_store(dir: &Path) -> VerifyReport {
    let started = Instant::now();
    let mut failures: Vec<VerifyFailure> = Vec::new();
    let paths = store_paths(dir);

    // ---- Read + decode every artifact from raw bytes. ----------------------
    let kernel_bytes = match std::fs::read(&paths.kernel_log) {
        Ok(b) => b,
        Err(e) => {
            failures.push(VerifyFailure::Io {
                file: "kernel.log",
                error: e.to_string(),
            });
            Vec::new()
        }
    };
    let kernel_records = match decode_kernel_records(&kernel_bytes) {
        Ok(records) => records,
        Err((seq, what)) => {
            failures.push(VerifyFailure::Malformed {
                file: "kernel.log",
                seq,
                what,
            });
            Vec::new()
        }
    };

    let checkpoint_bytes = match std::fs::read(&paths.kernel_checkpoints) {
        Ok(b) => b,
        Err(e) => {
            failures.push(VerifyFailure::Io {
                file: "kernel.checkpoints",
                error: e.to_string(),
            });
            Vec::new()
        }
    };
    let checkpoints: Vec<Checkpoint> = match borsh::from_slice(&checkpoint_bytes) {
        Ok(cps) => cps,
        Err(e) => {
            failures.push(VerifyFailure::Malformed {
                file: "kernel.checkpoints",
                seq: None,
                what: format!("borsh Vec<Checkpoint>: {e}"),
            });
            Vec::new()
        }
    };

    let kernel_head = match read_bytes_exact_32(&paths.kernel_head) {
        Ok(h) => Some(h),
        Err(e) => {
            failures.push(VerifyFailure::Io {
                file: "kernel.head",
                error: e,
            });
            None
        }
    };

    let gate_bytes = match std::fs::read(&paths.gate_log) {
        Ok(b) => b,
        Err(e) => {
            failures.push(VerifyFailure::Io {
                file: "gate.log",
                error: e.to_string(),
            });
            Vec::new()
        }
    };
    let gate_frames = match decode_gate_frames(&gate_bytes) {
        Ok(frames) => frames,
        Err((seq, what)) => {
            failures.push(VerifyFailure::Malformed {
                file: "gate.log",
                seq,
                what,
            });
            Vec::new()
        }
    };

    let policy_bytes = match std::fs::read(&paths.gate_policy) {
        Ok(b) => b,
        Err(e) => {
            failures.push(VerifyFailure::Io {
                file: "gate.policy",
                error: e.to_string(),
            });
            Vec::new()
        }
    };
    let policy: Policy = match borsh::from_slice(&policy_bytes) {
        Ok(p) => p,
        Err(e) => {
            failures.push(VerifyFailure::Malformed {
                file: "gate.policy",
                what: format!("borsh Policy: {e}"),
                seq: None,
            });
            Policy::default()
        }
    };

    let gate_head = match read_bytes_exact_32(&paths.gate_head) {
        Ok(h) => Some(h),
        Err(e) => {
            failures.push(VerifyFailure::Io {
                file: "gate.head",
                error: e,
            });
            None
        }
    };

    // ---- Checkpoint chain: recomputed from the checkpoint bytes alone. -----
    let mut checkpoint_chain_ok = !checkpoints.is_empty();
    if checkpoint_chain_ok {
        let mut prev_hash: [u8; 32] = [0; 32];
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
            if let Some(pls) = prev_log_seq
                && cp.log_seq <= pls
            {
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
        // Head anchor: the externally stored hash of the head checkpoint.
        if let Some(anchor) = kernel_head {
            let recomputed = checkpoints.last().map_or([0; 32], checkpoint_hash);
            if recomputed != anchor {
                failures.push(VerifyFailure::KernelHeadAnchorMismatch);
                checkpoint_chain_ok = false;
            }
        } else {
            checkpoint_chain_ok = false;
        }
    } else if checkpoints.is_empty() {
        failures.push(VerifyFailure::Malformed {
            file: "kernel.checkpoints",
            seq: None,
            what: "no checkpoints (at least a genesis checkpoint is required)".to_string(),
        });
    }

    // ---- Independent replay fold: state roots at every boundary. -----------
    let mut state_root_matches = !checkpoints.is_empty() && !kernel_records.is_empty();
    {
        let mut state = State::default();
        let mut record_iter = kernel_records.iter().peekable();
        let mut last_applied: Option<u64> = None;
        for (index, cp) in checkpoints.iter().enumerate() {
            // Segment membership mirrors the kernel verifier: events with
            // prev.log_seq < seq <= log_seq fold under THIS checkpoint's
            // version.
            let Ok(apply) = kernel_for::<ReviewEvent>(cp.algo_version) else {
                // Already reported by the chain pass / kernel verify below.
                state_root_matches = false;
                continue;
            };
            while let Some(record) = record_iter.peek() {
                if record.seq > cp.log_seq {
                    break;
                }
                let seq = record.seq;
                let stored_hash = record.event_hash;
                let payload = record.payload.clone();
                let event: ReviewEvent = match borsh::from_slice::<ReviewEvent>(&payload) {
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
                let computed: [u8; 32] = *blake3::hash(&payload).as_bytes();
                if computed != stored_hash {
                    // The kernel verifier below also reports this with the
                    // seq; record it here too since this pass is independent.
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
    if kernel_records.is_empty() {
        // An empty kernel log is only legal with a lone genesis checkpoint
        // whose root is the empty-state root.
        if let Some(cp) = checkpoints.first() {
            let empty_ok = cp.log_seq == 0 && cp.state_root == state_root(&State::default());
            if empty_ok {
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
    }

    // ---- Canonical kernel verify (the reference recomputation). ------------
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
            // Dedup: this pass may re-report what the independent passes
            // already recorded; keep one copy of each distinct failure.
            let candidate = VerifyFailure::Kernel(e);
            if !failures.contains(&candidate) {
                failures.push(candidate);
            }
            false
        }
    };

    // ---- Gate log: dense frames + head anchor. -----------------------------
    let mut gate_tail_ok = true;
    {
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
    }

    // ---- Gate verdict rederivation under the stored policy. ----------------
    let mut gate_verdicts_rederived = true;
    {
        // Rebuild the log view with the SAME frame-hash recipe the writer
        // used (dense seqs reproduce identical acks).
        let mut view = MemLog::new();
        for frame in &gate_frames {
            view.append(frame.kind, frame.payload.clone());
        }
        let stored: Vec<(u64, strata::gate::Verdict)> = gate_frames
            .iter()
            .filter(|f| f.kind == RecordKind::Gate)
            .filter_map(|f| {
                let record: GateRecord = borsh::from_slice(&f.payload).ok()?;
                Some((f.seq, record.verdict))
            })
            .collect();
        match rederive_verdicts(&view, &policy) {
            Ok(rederived) => {
                if rederived != stored {
                    let mut rd = rederived;
                    let mut st = stored;
                    rd.sort_by_key(|(seq, _)| *seq);
                    st.sort_by_key(|(seq, _)| *seq);
                    for (r, s) in rd.iter().zip(st.iter()) {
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
    }

    // ---- Structural sweep. --------------------------------------------------
    let mut gaps: Vec<GapKind> = Vec::new();
    {
        let mut view = MemLog::new();
        for frame in &gate_frames {
            view.append(frame.kind, frame.payload.clone());
        }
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
    }

    let log_tail_ok = kernel_ok && gate_tail_ok;

    VerifyReport {
        log_tail_ok,
        checkpoint_chain_ok,
        state_root_matches,
        gate_verdicts_rederived,
        gaps,
        duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        failures,
    }
}

/// Recompute-and-compare helper for callers holding already-decoded artifacts
/// (used by the differential harness to double-check a store it just wrote).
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

/// Re-export so CLI/tests can mirror the writer's framing without depending
/// on the layout module path explicitly.
pub use layout::{
    FRAME_LEN_BYTES as VERIFY_FRAME_LEN_BYTES, GateFrame, KernelRecord,
    MAGIC_BYTES as VERIFY_STORE_MAGIC, StoreFiles, StorePaths,
};

/// One verification of a directory. `json` is the pretty-printed report.
/// The check never creates or modifies a file under `dir`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathReport {
    /// True when every check for the detected layout passed.
    pub ok: bool,
    /// Pretty JSON of the layout-specific report.
    pub json: String,
    /// Human-readable failures. Empty when `ok` is true.
    pub failures: Vec<String>,
    /// blake3 hex of the ed25519 verifying key this check trusted.
    /// Empty when no key was trusted.
    pub key_fingerprint: String,
}

/// Verify `dir` without writing.
///
/// Layout detection, in order:
/// * segment files in `dir` — a migrated log when a receipt frame is
///   present, otherwise a raw strata log (chain only);
/// * `log/*.seg` — a data directory: its `log/` is checked exactly as if it
///   had been passed itself (so an upgraded store's migration receipt is
///   verified), plus `store.meta` when sealed;
/// * otherwise the kernel.log / gate.log layout.
///
/// A successful migrated-log check does not continue into the kernel
/// layout. A missing path is a failure and is not created.
pub fn verify_path(dir: &Path) -> PathReport {
    if !dir.exists() {
        return path_failure(format!("path does not exist: {}", dir.display()));
    }
    if readonly::dir_has_segments(dir) {
        return verify_segment_dir(dir);
    }
    if live::is_live_store(dir) {
        // `strata-verify <data-dir>` is the documented form. It has to check
        // as much as `strata-verify <data-dir>/log`: before this, a data
        // directory only had its chain scanned and an upgraded store's
        // migration receipt went unverified.
        let mut report = verify_segment_dir(&dir.join("log"));
        let meta_failures = live::store_meta_failures(dir);
        if !meta_failures.is_empty() {
            report.ok = false;
            if let Ok(mut value) = serde_json::from_str::<serde_json::Value>(&report.json)
                && let Some(obj) = value.as_object_mut()
            {
                obj.insert("ok".into(), serde_json::Value::Bool(false));
                let listed = obj
                    .entry("failures")
                    .or_insert_with(|| serde_json::Value::Array(Vec::new()));
                if let Some(listed) = listed.as_array_mut() {
                    listed.extend(meta_failures.iter().cloned().map(serde_json::Value::String));
                }
                #[expect(
                    clippy::expect_used,
                    reason = "serializing fixed VerifyReport JSON schema cannot fail"
                )]
                let json = serde_json::to_string_pretty(&value).expect("verify report serializes");
                report.json = json;
            }
            report.failures.extend(meta_failures);
        }
        return report;
    }
    // Fresh strata-store: `log/*.seg` exists before the first checkpoint
    // writes `store.meta`. Check that log; do not fall through to kernel.log.
    let nested_log = dir.join("log");
    if readonly::dir_has_segments(&nested_log) {
        return verify_segment_dir(&nested_log);
    }
    let report = verify_store(dir);
    let failures = report.failures.iter().map(ToString::to_string).collect();
    let key = pin::KeyUse {
        fingerprint: String::new(),
        pin: "none",
        note: "kernel/gate layout has no strata receipt key".into(),
    };
    path_from(report.ok(), &report, failures, key)
}

fn verify_segment_dir(dir: &Path) -> PathReport {
    let scan = match readonly::scan_log(dir) {
        Ok(scan) => scan,
        Err(err) => return path_failure(err),
    };
    let has_receipt = scan
        .frames
        .iter()
        .any(|frame| frame.kind == strata::migrate::records::KIND_MIGRATION_RECEIPT);
    if has_receipt {
        return match migration::verify_migrated_log(dir) {
            Ok(report) => {
                let failures = report.failures.clone();
                let ok = report.ok;
                let key = receipt_key(dir, &scan);
                path_from(ok, &report, failures, key)
            }
            Err(err) => path_failure(err),
        };
    }
    let report = live::LiveVerifyReport {
        ok: true,
        frames_total: scan.frames.len() as u64,
        segments: scan.segments,
        failures: Vec::new(),
    };
    path_from(
        true,
        &report,
        Vec::new(),
        pin::segment_only(&scan.segment_key),
    )
}

/// Pin decision for a log that carries a receipt. A mismatch still reports
/// the pin file's fingerprint. A missing pin file reports `strata.key`.
fn receipt_key(dir: &Path, scan: &readonly::Scan) -> pin::KeyUse {
    let embedded = embedded_receipt_key(&scan.frames);
    let Some(embedded) = embedded else {
        return pin::segment_only(&scan.segment_key);
    };
    match pin::require_receipt_pin(dir, &embedded) {
        Ok(key) => key,
        Err(err) => {
            let pinned = pin::pinned_fingerprint(dir);
            pin::KeyUse {
                fingerprint: pinned
                    .clone()
                    .unwrap_or_else(|| pin::fingerprint(&scan.segment_key)),
                pin: if pinned.is_some() {
                    "receipt-signing.key"
                } else {
                    "none"
                },
                note: err,
            }
        }
    }
}

fn embedded_receipt_key(frames: &[readonly::ScannedFrame]) -> Option<[u8; 32]> {
    use strata::migrate::records::{KIND_MIGRATION_RECEIPT, decode_receipt};
    let frame = frames
        .iter()
        .rfind(|frame| frame.kind == KIND_MIGRATION_RECEIPT)?;
    decode_receipt(&frame.payload)
        .ok()
        .map(|receipt| receipt.verifying_key)
}

fn path_failure(err: String) -> PathReport {
    let body = serde_json::json!({
        "ok": false,
        "failures": [&err],
        "key_fingerprint": "",
        "key_pin": "none",
        "key_pin_note": err,
    });
    #[expect(
        clippy::expect_used,
        reason = "serializing fixed JSON value for PathReport cannot fail"
    )]
    let json = serde_json::to_string_pretty(&body).expect("failure report serializes");
    PathReport {
        ok: false,
        json,
        failures: vec![err],
        key_fingerprint: String::new(),
    }
}

fn path_from(
    ok: bool,
    body: &impl serde::Serialize,
    failures: Vec<String>,
    key: pin::KeyUse,
) -> PathReport {
    #[expect(
        clippy::expect_used,
        reason = "serializing fixed report structs into JSON Value cannot fail"
    )]
    let mut value = serde_json::to_value(body).expect("verify report serializes");
    if let Some(obj) = value.as_object_mut() {
        obj.insert(
            "key_fingerprint".to_string(),
            serde_json::Value::String(key.fingerprint.clone()),
        );
        obj.insert(
            "key_pin".to_string(),
            serde_json::Value::String(key.pin.to_string()),
        );
        obj.insert(
            "key_pin_note".to_string(),
            serde_json::Value::String(key.note),
        );
    }
    #[expect(
        clippy::expect_used,
        reason = "serializing fixed PathReport JSON value cannot fail"
    )]
    let json = serde_json::to_string_pretty(&value).expect("verify report serializes");
    PathReport {
        ok,
        json,
        failures,
        key_fingerprint: key.fingerprint,
    }
}
