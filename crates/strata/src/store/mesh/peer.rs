//! Peer gate re-derivation, replica frame readers, manifest IO, and data-key helpers.

use std::collections::{HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use borsh::{BorshDeserialize, BorshSerialize};
use ed25519_dalek::VerifyingKey;
use strata::FrameRecord;
use strata::gate::log::EventLog;
use strata::gate::record::{GateEvent, GateRecord, RecordKind, Verdict};
use strata::gate::{Policy, rederive_verdicts, sweep};

use crate::store::StoreError;
use crate::store::op::{FrameFail, StoreOp, is_mesh_receipt};
use crate::store::store::{GateAdmissionTracker, WritePayload, classify_write_payload, hash32};

use super::types::{ChainIn, ChainManifest, EffectIn, MANIFEST, writer_did};

pub(super) struct ReadLog<'a> {
    pub(super) events: &'a [GateEvent],
}

impl EventLog for ReadLog<'_> {
    fn events_before(&self, bound: u64) -> Vec<GateEvent> {
        self.events
            .iter()
            .take_while(|event| event.seq < bound)
            .cloned()
            .collect()
    }

    fn visit_events_before(&self, bound: u64, visit: &mut dyn FnMut(&GateEvent) -> bool) {
        for event in self.events.iter().take_while(|event| event.seq < bound) {
            if !visit(event) {
                break;
            }
        }
    }

    #[expect(
        clippy::panic,
        reason = "read-only EventLog view during peer chain rederivation never appends"
    )]
    fn append(&mut self, _kind: RecordKind, _payload: Vec<u8>) -> strata::gate::SeqAck {
        panic!("a mesh re-derivation log is read-only");
    }
}

/// Re-derive a peer range under `policy`, returning any failing `(writer, seq)` records.
pub fn check_peer_range<S: std::hash::BuildHasher>(
    events: &[GateEvent],
    policy: &Policy,
    writer: &str,
    log_seq_of_gate: &HashMap<u64, u64, S>,
) -> Vec<FrameFail> {
    let log = ReadLog { events };
    let gate_events_by_seq: HashMap<u64, &GateEvent> = events
        .iter()
        .filter(|event| event.kind == RecordKind::Gate)
        .map(|event| (event.seq, event))
        .collect();
    let fail_at = |gate_seq: u64| FrameFail {
        writer_did: writer.to_string(),
        seq: log_seq_of_gate.get(&gate_seq).copied().unwrap_or(gate_seq),
    };
    let mut failures = Vec::new();
    match rederive_verdicts(&log, policy) {
        Ok(derived) => {
            for (seq, verdict) in derived {
                let Some(event) = gate_events_by_seq.get(&seq).copied() else {
                    continue;
                };
                let Ok(stored) = GateRecord::try_from_slice(&event.payload) else {
                    failures.push(fail_at(seq));
                    continue;
                };
                if stored.verdict != verdict || stored.policy_hash != policy.policy_hash() {
                    failures.push(fail_at(seq));
                }
            }
        }
        Err(_) => failures.push(FrameFail {
            writer_did: writer.to_string(),
            seq: 0,
        }),
    }
    for gap in sweep(&log) {
        failures.push(fail_at(gap_seq(&gap)));
    }
    failures.sort_by(|a, b| a.seq.cmp(&b.seq).then(a.writer_did.cmp(&b.writer_did)));
    failures.dedup();
    failures
}

fn gap_seq(gap: &strata::gate::record::GapRecord) -> u64 {
    use strata::gate::record::GapDetail;
    match &gap.detail {
        GapDetail::DutySeqGap { found, .. } => *found,
        GapDetail::ReadNoReceipt { reader_seq, .. } => *reader_seq,
        GapDetail::OrphanEffect { effect_seq, .. } => *effect_seq,
    }
}

pub(super) fn read_replica_entry(path: &Path) -> Option<(String, Vec<FrameRecord>)> {
    let key_bytes = fs::read(path.join("writer.pub")).ok()?; // SILENT-OK: pure no-tracing crate; caller skips unreadable peer dir
    let key: [u8; 32] = key_bytes.try_into().ok()?; // SILENT-OK: pure no-tracing crate; rejects malformed writer.pub length
    let verifying = VerifyingKey::from_bytes(&key).ok()?; // SILENT-OK: pure no-tracing crate; rejects invalid Ed25519 key
    let frames = strata::read_replica_frames(path, &verifying).ok()?; // SILENT-OK: pure no-tracing crate; rejects unverified peer frames
    Some((writer_did(&key), frames))
}

pub(super) fn effect_names(op: &StoreOp, id: &str) -> bool {
    match op {
        StoreOp::UpsertNode { record } => record.id == id,
        StoreOp::AssertClaim { subject_id, .. } => subject_id == id,
        _ => false,
    }
}

pub(super) fn read_manifest(src: &Path) -> Result<ChainManifest, StoreError> {
    ChainManifest::try_from_slice(&fs::read(src.join(MANIFEST))?)
        .map_err(|err| StoreError::InvalidInput(format!("chain manifest does not decode: {err}")))
}

pub(super) fn seg_files(dir: &Path) -> Result<Vec<PathBuf>, StoreError> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("seg") {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

pub(super) fn data_key_path(dir: &Path, memory_id: &str) -> Result<PathBuf, StoreError> {
    if memory_id.is_empty()
        || !memory_id
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || ch == '.')
    {
        return Err(StoreError::InvalidInput(
            "memory id is not a safe data-key filename".into(),
        ));
    }
    Ok(dir.join("mesh/keys").join(memory_id))
}

pub(super) fn destroy_data_key(dir: &Path, memory_id: &str) {
    if let Ok(path) = data_key_path(dir, memory_id) {
        let _ = fs::remove_file(path);
    }
}

pub(super) fn write_private(path: &Path, bytes: &[u8]) -> Result<(), StoreError> {
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

pub(super) fn hash_nodes(nodes: &[[u8; 32]]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    for node in nodes {
        hasher.update(node);
    }
    *hasher.finalize().as_bytes()
}

pub(super) fn verdict_byte(verdict: Verdict) -> u8 {
    match verdict {
        Verdict::Allow => 0,
        Verdict::Deny => 1,
        Verdict::Hold => 2,
    }
}

pub(super) fn gate_events_of(frames: &[FrameRecord]) -> (Vec<GateEvent>, HashMap<u64, u64>) {
    let mut events = Vec::new();
    let mut log_seq = HashMap::new();
    let mut gate_seq = 0u64;
    for frame in frames {
        let Some(kind) = RecordKind::from_u8(frame.kind) else {
            continue;
        };
        log_seq.insert(gate_seq, frame.seq);
        events.push(GateEvent {
            seq: gate_seq,
            kind,
            payload: frame.payload.clone(),
        });
        gate_seq += 1;
    }
    (events, log_seq)
}

pub(super) fn admitted_effects(writer: &str, frames: &[FrameRecord]) -> Vec<EffectIn> {
    let mut tracker = GateAdmissionTracker::default();
    let mut pending: HashMap<[u8; 32], VecDeque<u64>> = HashMap::new();
    let mut out = Vec::new();
    for frame in frames {
        if let Some(kind) = RecordKind::from_u8(frame.kind) {
            if let Some(adm) = tracker.observe(kind, frame.seq, &frame.payload) {
                pending
                    .entry(adm.payload_digest)
                    .or_default()
                    .push_back(adm.effect_gate_seq);
            }
        } else if frame.kind == crate::store::KIND_STORE_WRITE
            && let WritePayload::StoreOp(op) = classify_write_payload(&frame.payload)
            && pending
                .get_mut(&hash32(&frame.payload))
                .and_then(VecDeque::pop_front)
                .is_some()
        {
            out.push(EffectIn {
                writer: writer.to_string(),
                op,
                data_seq: frame.seq,
                frame_hash: frame.frame_hash,
            });
        }
    }
    out
}

pub(super) fn owned_included(chain: &ChainIn) -> Vec<EffectIn> {
    let effects = admitted_effects(&chain.writer, &chain.frames);
    let head = effects.last().map_or(0, |effect| effect.data_seq);
    let through = if chain.admitted_to == u64::MAX
        || effects
            .iter()
            .filter(|effect| effect.data_seq > chain.admitted_to)
            .all(|effect| is_mesh_receipt(&effect.op))
    {
        head
    } else {
        chain.admitted_to
    };
    effects
        .into_iter()
        .filter(|effect| effect.data_seq <= through)
        .collect()
}

#[expect(
    clippy::expect_used,
    reason = "in-memory borsh serialization of typed mesh records cannot fail"
)]
pub(super) fn borsh_bytes<T: BorshSerialize>(value: &T) -> Vec<u8> {
    borsh::to_vec(value).expect("strata-mesh: borsh serialization failed")
}
