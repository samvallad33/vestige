use super::{
    AdmittedGateEffect, AnchorRecord, BTreeSet, BorshDeserialize, EdgeKind, GateAdmissionTracker,
    HashMap, HashMapExt, HashSet, KIND_STORE_WRITE, NodeRecord, RecordKind, RecordedOrigin,
    StoreError, StoreOp, StrataStore, SupersedeHop, VecDeque, action_kind, hash32,
    supersede_component,
};

impl StrataStore {
    pub(super) fn require_live_node(&self, id: &str) -> Result<&NodeRecord, StoreError> {
        let record = self.require_node(id)?;
        if !record.is_live() {
            return Err(StoreError::InvalidInput(format!("node {id} is retired")));
        }
        Ok(record)
    }

    pub(super) fn check_anchor_batch(&self, anchors: &[AnchorRecord]) -> Result<(), StoreError> {
        if anchors.is_empty() {
            return Err(StoreError::InvalidInput("anchor batch is empty".into()));
        }
        let mut seen = HashSet::with_capacity(anchors.len());
        for anchor in anchors {
            if anchor.id.is_empty() || anchor.node_id.is_empty() || anchor.file_path.is_empty() {
                return Err(StoreError::InvalidInput(
                    "anchor id, node id and file path must not be empty".into(),
                ));
            }
            if !seen.insert(anchor.id.as_str()) {
                return Err(StoreError::InvalidInput(format!(
                    "duplicate anchor id {}",
                    anchor.id
                )));
            }
            self.require_live_node(&anchor.node_id)?;
        }
        Ok(())
    }

    /// Insert or replace code anchors by anchor id through one admitted write.
    pub fn record_anchors(&mut self, anchors: Vec<AnchorRecord>) -> Result<u64, StoreError> {
        let _tx = self.begin_write_tx()?;
        self.check_anchor_batch(&anchors)?;
        let nodes: BTreeSet<&str> = anchors.iter().map(|a| a.node_id.as_str()).collect();
        let context = self.context_for(&nodes.into_iter().collect::<Vec<_>>());
        self.admit_write(
            StoreOp::RecordAnchors { anchors },
            action_kind::WRITE,
            context,
        )
        .map(|(seq, _)| seq)
    }

    /// Replace every anchor of `node_id` with `anchors` through one admitted write.
    pub fn replace_anchors(
        &mut self,
        node_id: &str,
        anchors: Vec<AnchorRecord>,
    ) -> Result<u64, StoreError> {
        let _tx = self.begin_write_tx()?;
        self.require_live_node(node_id)?;
        self.check_anchor_batch(&anchors)?;
        if anchors.iter().any(|anchor| anchor.node_id != node_id) {
            return Err(StoreError::InvalidInput(format!(
                "every replacement anchor must name node {node_id}"
            )));
        }
        let context = self.context_for(&[node_id]);
        self.admit_write(
            StoreOp::ReplaceAnchors {
                node_id: node_id.to_string(),
                anchors,
            },
            action_kind::WRITE,
            context,
        )
        .map(|(seq, _)| seq)
    }

    /// Cache one anchor's latest verdict, or `Ok(None)` if the anchor is unknown/retired.
    pub fn record_anchor_verdict(
        &mut self,
        anchor_id: &str,
        status: &str,
        checked_at_ms: i64,
    ) -> Result<Option<u64>, StoreError> {
        if status.is_empty() {
            return Err(StoreError::InvalidInput(
                "anchor verdict must not be empty".into(),
            ));
        }
        let _tx = self.begin_write_tx()?;
        let Some(node_id) = self.anchor(anchor_id).map(|anchor| anchor.node_id) else {
            return Ok(None);
        };
        let context = self.context_for(&[node_id.as_str()]);
        let (effect_seq, _) = self.admit_write(
            StoreOp::RecordAnchorVerdict {
                anchor_id: anchor_id.to_string(),
                status: status.to_string(),
                checked_at_ms,
            },
            action_kind::WRITE,
            context,
        )?;
        Ok(Some(effect_seq))
    }

    /// Anchors of a live node, ordered by file path, start line, then id.
    pub fn anchors_for(&self, node_id: &str) -> Vec<AnchorRecord> {
        if !self.nodes.get(node_id).is_some_and(NodeRecord::is_live) {
            return Vec::new();
        }
        let mut rows = self.anchors.rows_of(node_id);
        rows.sort_by(|a, b| {
            a.file_path
                .cmp(&b.file_path)
                .then(a.start_line.cmp(&b.start_line))
                .then(a.id.cmp(&b.id))
        });
        rows
    }

    /// Fetch one anchor by id when its node is live.
    pub fn anchor(&self, anchor_id: &str) -> Option<AnchorRecord> {
        let row = self.anchors.get(anchor_id)?;
        self.nodes
            .get(&row.node_id)
            .is_some_and(NodeRecord::is_live)
            .then(|| row.clone())
    }

    /// Gate-space effect seq of the write that admitted `id`.
    pub fn origin_seq(&self, id: &str) -> Option<u64> {
        self.origins.get(id).copied()
    }

    /// First admitted `UpsertNode` frame and connected supersession hops for `id`.
    pub fn recorded_origin(&self, id: &str) -> Result<Option<RecordedOrigin>, StoreError> {
        let frames = self.log.read_frames(1)?;
        let mut tracker = GateAdmissionTracker::default();
        let mut pending: HashMap<[u8; 32], VecDeque<AdmittedGateEffect>> = HashMap::new();
        let mut origin: Option<RecordedOrigin> = None;
        let mut hops: Vec<SupersedeHop> = Vec::new();

        for frame in &frames {
            let seq = frame.seq;
            if let Some(kind) = RecordKind::from_u8(frame.kind) {
                if let Some(adm) = tracker.observe(kind, seq, &frame.payload) {
                    pending
                        .entry(adm.payload_digest)
                        .or_default()
                        .push_back(adm);
                }
                continue;
            }
            if frame.kind != KIND_STORE_WRITE {
                continue;
            }
            let digest = hash32(&frame.payload);
            let Some(admitted) = pending.get_mut(&digest).and_then(VecDeque::pop_front) else {
                continue;
            };
            let Ok(op) = StoreOp::try_from_slice(&frame.payload) else {
                continue;
            };
            match op {
                StoreOp::UpsertNode { record } if record.id == id && origin.is_none() => {
                    origin = Some(RecordedOrigin {
                        frame_seq: seq,
                        frame_kind: frame.kind,
                        frame_hash: frame.frame_hash,
                        payload_blake3: frame.payload_blake3,
                        propose_frame_seq: admitted.propose_log_seq,
                        gate_frame_seq: admitted.gate_log_seq,
                        effect_frame_seq: Some(admitted.effect_log_seq),
                        record,
                        supersede_chain: Vec::new(),
                    });
                }
                StoreOp::SupersedeNode {
                    id: sid,
                    superseded_by,
                } => hops.push(SupersedeHop {
                    id: sid,
                    superseded_by,
                    frame_seq: seq,
                    frame_hash: frame.frame_hash,
                    recorded_as: "SupersedeNode",
                }),
                StoreOp::SaveEdge { edge } if edge.link_type == EdgeKind::Supersedes.as_str() => {
                    hops.push(SupersedeHop {
                        id: edge.target_id,
                        superseded_by: edge.source_id,
                        frame_seq: seq,
                        frame_hash: frame.frame_hash,
                        recorded_as: "supersedes",
                    });
                }
                StoreOp::SaveEdges { edges } => {
                    for edge in edges {
                        if edge.link_type == EdgeKind::Supersedes.as_str() {
                            hops.push(SupersedeHop {
                                id: edge.target_id,
                                superseded_by: edge.source_id,
                                frame_seq: seq,
                                frame_hash: frame.frame_hash,
                                recorded_as: "supersedes",
                            });
                        }
                    }
                }
                _ => {}
            }
        }

        Ok(origin.map(|mut orig| {
            orig.supersede_chain = supersede_component(&hops, id);
            orig
        }))
    }

    /// Every node/intention id and its admitting effect seq, in id order.
    pub fn origins(&self) -> Vec<(String, u64)> {
        self.origins
            .iter()
            .map(|(id, seq)| (id.clone(), *seq))
            .collect()
    }
}
