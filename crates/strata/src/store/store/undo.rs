use super::{
    AnchorRecord, BTreeMap, BorshDeserialize, GateRecord, HashMap, HashMapExt, HashSet, NodeRecord,
    RecordKind, StagedOpItem, StoreError, StoreOp, StrataStore, SupersedeHop, UNDO_MARKER_PREFIX,
    VecDeque, action_kind,
};

impl StrataStore {
    /// Every admitted node upsert, oldest first, classified for undo history.
    pub fn node_writes(&self) -> Vec<NodeWrite> {
        let mut out = Vec::new();
        for versions in self.upserts.values() {
            for (idx, (frame_seq, record)) in versions.iter().enumerate() {
                let (op_type, reverts_frame_seq) = classify_upsert(versions, idx);
                let status = if idx + 1 == versions.len() {
                    "applied"
                } else {
                    "reverted"
                };
                out.push(NodeWrite {
                    frame_seq: *frame_seq,
                    record: record.clone(),
                    op_type,
                    status,
                    reverts_frame_seq,
                });
            }
        }
        out.sort_by_key(|write| write.frame_seq);
        out
    }

    /// Append a compensating `UpsertNode` reversing the admitted upsert at `frame_seq`.
    pub fn undo_node_write(&mut self, frame_seq: u64) -> Result<u64, StoreError> {
        let _tx = self.begin_write_tx()?;
        let (id, idx) = self
            .upserts
            .iter()
            .find_map(|(id, versions)| {
                versions
                    .iter()
                    .position(|(seq, _)| *seq == frame_seq)
                    .map(|idx| (id.clone(), idx))
            })
            .ok_or_else(|| StoreError::NotFound(format!("operation op-{frame_seq:016x}")))?;
        let versions = self
            .upserts
            .get(&id)
            .cloned()
            .ok_or_else(|| StoreError::NotFound(format!("operation op-{frame_seq:016x}")))?;
        if idx + 1 != versions.len() {
            return Err(StoreError::InvalidInput(
                "undo conflicts with later memory changes; no changes applied".into(),
            ));
        }
        if classify_upsert(&versions, idx).0 == "undo" {
            return Err(StoreError::InvalidInput(
                "cannot undo an undo operation".into(),
            ));
        }
        let history_tip = versions
            .get(idx)
            .map(|(_, record)| record.clone())
            .ok_or_else(|| StoreError::NotFound(format!("operation op-{frame_seq:016x}")))?;
        if *self.require_node(&id)? != history_tip {
            return Err(StoreError::InvalidInput(
                "undo conflicts with later memory changes; no changes applied".into(),
            ));
        }
        if let Some((_, prior)) = idx.checked_sub(1).and_then(|prev| versions.get(prev)) {
            let context = self.context_for(&[&id]);
            return self
                .admit_write(
                    StoreOp::UpsertNode {
                        record: prior.clone(),
                    },
                    action_kind::WRITE,
                    context,
                )
                .map(|(_, data_seq)| data_seq);
        }
        let restores: Vec<NodeRecord> = self
            .nodes
            .values()
            .filter(|node| node.superseded_by.as_deref() == Some(id.as_str()))
            .map(|node| {
                let mut restored = node.clone();
                restored.superseded_by = None;
                restored
            })
            .collect();
        let moved_anchors = self.anchors.rows_of(&id);
        let mut tomb = history_tip;
        tomb.superseded_by = Some(format!("undo:{frame_seq:016x}"));
        let mut items = Vec::with_capacity(1 + restores.len() + 1);
        items.push(StagedOpItem {
            op: StoreOp::UpsertNode { record: tomb },
            action_kind_code: action_kind::WRITE,
            context: self.context_for(&[&id]),
            params_hash: None,
            skip_live_validation: false,
        });
        for record in &restores {
            items.push(StagedOpItem {
                op: StoreOp::UpsertNode {
                    record: record.clone(),
                },
                action_kind_code: action_kind::WRITE,
                context: self.context_for(&[&record.id]),
                params_hash: None,
                skip_live_validation: false,
            });
        }
        if let Some(restored) = restores.first()
            && !moved_anchors.is_empty()
        {
            let rows: Vec<AnchorRecord> = moved_anchors
                .into_iter()
                .map(|anchor| AnchorRecord {
                    node_id: restored.id.clone(),
                    ..anchor
                })
                .collect();
            self.validate_anchor_records(&rows, false)?;
            items.push(StagedOpItem {
                op: StoreOp::RecordAnchors { anchors: rows },
                action_kind_code: action_kind::WRITE,
                context: self.context_for(&[&restored.id]),
                params_hash: None,
                skip_live_validation: true,
            });
        }
        let acks = self.admit_ops_atomic(items)?;
        acks.first()
            .map(|(_, data_seq)| *data_seq)
            .ok_or_else(|| StoreError::Verify("undo batch returned no op ack".into()))
    }
}

/// One admitted `UpsertNode`, classified for the reversible operation log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeWrite {
    /// Log sequence of the data frame.
    pub frame_seq: u64,
    /// Record exactly as that frame admitted it.
    pub record: NodeRecord,
    /// `write` for a caller mutation, `undo` for a compensating record.
    pub op_type: &'static str,
    /// `applied` when latest upsert for this node, otherwise `reverted`.
    pub status: &'static str,
    /// Data-frame seq this undo reverses, when `op_type` is `undo`.
    pub reverts_frame_seq: Option<u64>,
}

pub(super) fn undo_marker(record: &NodeRecord) -> Option<u64> {
    record
        .superseded_by
        .as_deref()?
        .strip_prefix(UNDO_MARKER_PREFIX)
        .and_then(|rest| u64::from_str_radix(rest, 16).ok())
}

pub(super) fn classify_upsert(
    versions: &[(u64, NodeRecord)],
    idx: usize,
) -> (&'static str, Option<u64>) {
    let Some((_, record)) = versions.get(idx) else {
        return ("write", None);
    };
    if let Some(seq) = undo_marker(record) {
        return ("undo", Some(seq));
    }
    let prev1 = idx.checked_sub(1).and_then(|at| versions.get(at));
    let prev2 = idx.checked_sub(2).and_then(|at| versions.get(at));
    if let (Some((_, older)), Some((prev_seq, newer))) = (prev2, prev1)
        && record == older
        && record != newer
    {
        return ("undo", Some(*prev_seq));
    }
    if prev1.is_some_and(|(_, newer)| record == newer) {
        return ("undo", None);
    }
    ("write", None)
}

pub(super) fn supersede_component(hops: &[SupersedeHop], id: &str) -> Vec<SupersedeHop> {
    let mut adj: HashMap<&str, Vec<&str>> = HashMap::new();
    for hop in hops {
        adj.entry(hop.id.as_str())
            .or_default()
            .push(hop.superseded_by.as_str());
        adj.entry(hop.superseded_by.as_str())
            .or_default()
            .push(hop.id.as_str());
    }
    let mut visited: HashSet<&str> = HashSet::from([id]);
    let mut queue = VecDeque::from([id]);
    while let Some(curr) = queue.pop_front() {
        if let Some(nbrs) = adj.get(curr) {
            for &nxt in nbrs {
                if visited.insert(nxt) {
                    queue.push_back(nxt);
                }
            }
        }
    }
    hops.iter()
        .filter(|hop| {
            visited.contains(hop.id.as_str()) && visited.contains(hop.superseded_by.as_str())
        })
        .cloned()
        .collect()
}

/// Fresh fold of one log used by receipt verification.
pub struct Refold {
    /// Frames read during the refold.
    pub frames: u64,
    /// State digest of the refolded copy.
    pub state_digest: [u8; 32],
    /// Mesh digest of the refolded copy.
    pub mesh_digest: [u8; 32],
    /// Refolded node registry.
    pub nodes: BTreeMap<String, NodeRecord>,
    /// Refolded origin seq per node.
    pub origins: BTreeMap<String, u64>,
    /// FSRS retrievability per node in the refolded copy.
    pub retrievability: BTreeMap<String, f64>,
    /// Gate verdicts the refold could not re-derive.
    pub gate_mismatches: Vec<String>,
    /// Admission gaps found by the sweep.
    pub gaps: Vec<String>,
}

pub(super) fn scan_segment(
    bytes: &[u8],
    name: &str,
) -> Result<(strata::SegmentHeader, bool), StoreError> {
    let header = crate::log::parse_header(bytes)
        .ok_or_else(|| StoreError::Verify(format!("{name}: segment header unreadable")))?;
    let (stop, st) = crate::log::scan_frames(bytes, strata::header_hash(&header));
    match stop {
        crate::log::TailStop::Clean => Ok((header, false)),
        crate::log::TailStop::Trailer { trailer, .. } => {
            if trailer.magic != strata::TRAILER_MAGIC {
                return Err(StoreError::Verify(format!(
                    "{name}: trailer magic mismatch"
                )));
            }
            if trailer.frame_count != st.frame_count {
                return Err(StoreError::Verify(format!(
                    "{name}: trailer frame_count {} != scanned {}",
                    trailer.frame_count, st.frame_count
                )));
            }
            if trailer.merkle_root != strata::merkle_root(&st.leaves) {
                return Err(StoreError::Verify(format!(
                    "{name}: trailer merkle root mismatch"
                )));
            }
            Ok((header, true))
        }
        crate::log::TailStop::Torn { offset, reason } => Err(StoreError::Verify(format!(
            "{name}: {reason} at offset {offset}"
        ))),
    }
}

pub(super) fn gate_verdict_mismatches(
    store: &StrataStore,
    frames: &[strata::FrameRecord],
) -> Result<Vec<String>, StoreError> {
    let recomputed = store.rederive_verdicts()?;
    let mut stored = Vec::new();
    let mut gate_seq = 0u64;
    for frame in frames {
        let Some(kind) = RecordKind::from_u8(frame.kind) else {
            continue;
        };
        let gseq = gate_seq;
        gate_seq += 1;
        if kind == RecordKind::Gate {
            let gate = GateRecord::try_from_slice(&frame.payload).map_err(|error| {
                StoreError::Verify(format!("malformed gate record at seq {gseq}: {error}"))
            })?;
            stored.push((gseq, gate.verdict));
        }
    }
    let mut out = Vec::new();
    if stored.len() != recomputed.len() {
        out.push("gate:count".into());
    }
    for (left, right) in stored.iter().zip(&recomputed) {
        if left != right {
            out.push(format!("gate:{}", left.0));
        }
    }
    Ok(out)
}

pub(super) fn gap_label(gap: &strata::gate::record::GapRecord) -> String {
    use strata::gate::record::GapDetail;
    match &gap.detail {
        GapDetail::OrphanEffect { effect_seq, .. } => format!("gap:orphan_effect:{effect_seq}"),
        GapDetail::ReadNoReceipt { reader_seq, .. } => format!("gap:read_no_receipt:{reader_seq}"),
        GapDetail::DutySeqGap {
            source,
            expected,
            found,
        } => format!("gap:duty_seq_gap:{source}:{expected}:{found}"),
    }
}
