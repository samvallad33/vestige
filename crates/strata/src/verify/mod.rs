//! Determinism and integrity verifier for Strata stores and segment directories.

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
use strata::gate::log::{EventLog, MemLog};
use strata::gate::record::{GateRecord, RecordKind};
use strata::gate::{Policy, rederive_verdicts, sweep};
use strata::kernel::checkpoint::{Checkpoint, MAGIC, checkpoint_hash, state_root};
use strata::kernel::event::{ReviewEvent, StrataEvent};
use strata::kernel::kernel::kernel_for;
use strata::kernel::state::State;
use strata::kernel::verify::{VerifyError, verify_with_head};

/// Structural violation kinds reported by the gate sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GapKind {
    /// An EFFECT whose admission check over the preceding window fails.
    OrphanEffect,
    /// A PROPOSE context id with no producing WRITE effect in the prefix.
    ReadNoReceipt,
    /// A hole in the frame sequence counters.
    DutySeqGap,
}

impl fmt::Display for GapKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            GapKind::OrphanEffect => "orphan_effect",
            GapKind::ReadNoReceipt => "read_no_receipt",
            GapKind::DutySeqGap => "duty_seq_gap",
        })
    }
}

/// Reason verification failed, pinpointing the offending sequence or checkpoint index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyFailure {
    /// A store file could not be read.
    Io {
        /// File name within the store dir.
        file: &'static str,
        /// Lower-level error text.
        error: String,
    },
    /// A store file could not be decoded.
    Malformed {
        /// File name within the store dir.
        file: &'static str,
        /// Offending record seq, when frame-local.
        seq: Option<u64>,
        /// Decode failure detail.
        what: String,
    },
    /// Kernel replay verifier failure.
    Kernel(VerifyError),
    /// Checkpoint-chain recomputation failure.
    CheckpointChain {
        /// Index of the offending checkpoint.
        index: usize,
        /// Claimed log position.
        log_seq: u64,
        /// Failure detail.
        what: &'static str,
    },
    /// Recomputed kernel head hash differs from `kernel.head`.
    KernelHeadAnchorMismatch,
    /// Recomputed last gate frame hash differs from `gate.head`.
    GateHeadAnchorMismatch,
    /// Gate frame seqs are not dense from 0.
    GateSeqNotDense {
        /// Offending frame seq.
        seq: u64,
        /// Expected dense seq at that position.
        expected: u64,
    },
    /// Stored GATE verdict differs from re-derived verdict under stored policy.
    VerdictMismatch {
        /// The GATE record's seq.
        gate_seq: u64,
    },
    /// Rederivation itself failed.
    Rederive(String),
    /// Structural sweep flagged a record.
    StructuralGap {
        /// Violation kind.
        kind: GapKind,
        /// Offending record seq.
        seq: u64,
    },
}

impl fmt::Display for VerifyFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VerifyFailure::Io { file, error } => write!(f, "{file}: read failed: {error}"),
            VerifyFailure::Malformed {
                file,
                seq: Some(seq),
                what,
            } => write!(f, "{file}: malformed record at seq {seq}: {what}"),
            VerifyFailure::Malformed {
                file,
                seq: None,
                what,
            } => write!(f, "{file}: malformed: {what}"),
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

/// Store verification report recomputed from raw bytes.
#[derive(Debug, Clone, Serialize)]
pub struct VerifyReport {
    /// Kernel replay, `kernel.head`, dense gate log, and `gate.head` all verified.
    pub log_tail_ok: bool,
    /// Checkpoint chain magic, versions, monotonicity, and predecessor links verified.
    pub checkpoint_chain_ok: bool,
    /// Independent replay fold `state_root` matches every checkpoint boundary.
    pub state_root_matches: bool,
    /// Every stored GATE verdict matches rederivation under the stored policy.
    pub gate_verdicts_rederived: bool,
    /// Structural violations found by the gate sweep.
    pub gaps: Vec<GapKind>,
    /// Wall time spent inside `verify_store`, milliseconds.
    pub duration_ms: u64,
    /// Recorded verification failures.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<VerifyFailure>,
}

impl VerifyReport {
    /// True when every recomputed check passed with zero gaps or failures.
    pub fn ok(&self) -> bool {
        self.log_tail_ok
            && self.checkpoint_chain_ok
            && self.state_root_matches
            && self.gate_verdicts_rederived
            && self.gaps.is_empty()
            && self.failures.is_empty()
    }
}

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

/// Verify the strata store rooted at `dir` (see [`layout`] for the file contract).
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
        match borsh::from_slice::<GateRecord>(&f.payload) {
            Ok(record) => stored.push((f.seq, record.verdict)),
            Err(_) => {
                gate_verdicts_rederived = false;
                failures.push(VerifyFailure::VerdictMismatch { gate_seq: f.seq });
            }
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

pub use layout::{
    FRAME_LEN_BYTES as VERIFY_FRAME_LEN_BYTES, GateFrame, KernelRecord,
    MAGIC_BYTES as VERIFY_STORE_MAGIC, StoreFiles, StorePaths,
};

/// Result of verifying a directory on disk without creating or modifying files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathReport {
    /// True when every check for the detected layout passed.
    pub ok: bool,
    /// Pretty JSON of the layout-specific report.
    pub json: String,
    /// Human-readable failures (empty when `ok` is true).
    pub failures: Vec<String>,
    /// BLAKE3 hex of the ed25519 verifying key this check trusted.
    pub key_fingerprint: String,
}

/// Verify `dir` without writing, auto-detecting segment, live-store, or kernel/gate layouts.
pub fn verify_path(dir: &Path) -> PathReport {
    if !dir.exists() {
        return path_failure(format!("path does not exist: {}", dir.display()));
    }
    if readonly::dir_has_segments(dir) {
        return verify_segment_dir(dir);
    }
    if live::is_live_store(dir) {
        let mut report = verify_segment_dir(&dir.join("log"));
        let meta_failures = live::store_meta_failures(dir);
        if !meta_failures.is_empty() {
            report.ok = false;
            let mut value: serde_json::Value = match serde_json::from_str(&report.json) {
                Ok(v) => v,
                Err(_) => serde_json::json!({ "ok": false, "failures": meta_failures }),
            };
            if let Some(obj) = value.as_object_mut() {
                obj.insert("ok".into(), serde_json::Value::Bool(false));
                if let Some(listed) = obj
                    .entry("failures")
                    .or_insert_with(|| serde_json::Value::Array(Vec::new()))
                    .as_array_mut()
                {
                    listed.extend(meta_failures.iter().cloned().map(serde_json::Value::String));
                }
            }
            #[expect(
                clippy::expect_used,
                reason = "serializing fixed VerifyReport JSON schema cannot fail"
            )]
            let json = serde_json::to_string_pretty(&value).expect("verify report serializes");
            report.json = json;
            report.failures.extend(meta_failures);
        }
        return report;
    }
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
    if scan
        .frames
        .iter()
        .any(|frame| frame.kind == strata::migrate::records::KIND_MIGRATION_RECEIPT)
    {
        return match migration::verify_migrated_log(dir) {
            Ok(report) => {
                let failures = report.failures.clone();
                path_from(report.ok, &report, failures, receipt_key(dir, &scan))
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
        pin::segment_only_with_pin(&scan.segment_key, scan.key_pin_source),
    )
}

fn receipt_key(dir: &Path, scan: &readonly::Scan) -> pin::KeyUse {
    let Some(embedded) = embedded_receipt_key(&scan.frames) else {
        return pin::segment_only_with_pin(&scan.segment_key, scan.key_pin_source);
    };
    pin::require_receipt_pin(dir, &embedded).unwrap_or_else(|err| {
        let pinned = pin::pinned_fingerprint(dir);
        let pin_name = if pinned.is_some() {
            "receipt-signing.key"
        } else {
            "none"
        };
        pin::KeyUse {
            fingerprint: pinned.unwrap_or_else(|| pin::fingerprint(&scan.segment_key)),
            pin: pin_name,
            note: err,
        }
    })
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
