//! Report, failure, and JSON serialization types for Strata verification.

use std::fmt;

use serde::Serialize;
use strata::kernel::verify::VerifyError;

use super::pin;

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

pub(super) fn path_failure(err: String) -> PathReport {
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

pub(super) fn path_from(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gap_kind_display_matches_snake_case_names() {
        assert_eq!(GapKind::OrphanEffect.to_string(), "orphan_effect");
        assert_eq!(GapKind::ReadNoReceipt.to_string(), "read_no_receipt");
        assert_eq!(GapKind::DutySeqGap.to_string(), "duty_seq_gap");
    }

    #[test]
    fn verify_report_ok_is_false_when_only_failures_is_non_empty() {
        let report = VerifyReport {
            log_tail_ok: true,
            checkpoint_chain_ok: true,
            state_root_matches: true,
            gate_verdicts_rederived: true,
            gaps: Vec::new(),
            duration_ms: 0,
            failures: vec![VerifyFailure::KernelHeadAnchorMismatch],
        };
        assert!(!report.ok());
    }
}
