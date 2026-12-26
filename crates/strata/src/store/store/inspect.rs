use super::{
    BTreeMap, Checkpoint, ConnectionRecord, GateRuntime, NodeRecord, Policy, Refold, StateDigest,
    StoreError, StrataLog, StrataStore, Verdict, borsh_vec, checkpoint_hash, gap_label,
    gate_verdict_mismatches, hash32, scan_segment,
};

impl StrataStore {
    /// Structural sweep over the gate log.
    pub fn sweep(&self) -> Vec<strata::gate::record::GapRecord> {
        GateRuntime::new(self.gate_log.clone(), self.policy.clone()).sweep()
    }

    /// Re-derive every recorded gate verdict under the currently pinned policy.
    pub fn rederive_verdicts(&self) -> Result<Vec<(u64, Verdict)>, StoreError> {
        GateRuntime::new(self.gate_log.clone(), self.policy.clone())
            .rederive_verdicts()
            .map_err(|e| StoreError::Gate(e.to_string()))
    }

    /// BLAKE3 digest over the canonical projection of every derived map.
    pub fn state_digest(&self) -> [u8; 32] {
        let mut reviewed_at: Vec<(u64, i64)> =
            self.reviewed_at.iter().map(|(k, v)| (*k, *v)).collect();
        reviewed_at.sort_unstable_by_key(|&(k, _)| k);
        let digest = StateDigest {
            nodes: self.nodes.iter().map(|(k, v)| (k.as_str(), v)).collect(),
            origins: self.origins.iter().map(|(k, v)| (k.as_str(), *v)).collect(),
            edges: &self.edges,
            fsrs_root: strata::kernel::checkpoint::state_root(&self.fsrs),
            checkpoints: self.checkpoints.iter().map(checkpoint_hash).collect(),
            orphan_writes: self.orphan_writes,
            reviewed_at,
            intentions: self
                .intentions
                .iter()
                .map(|(id, record)| (id.as_str(), record))
                .collect(),
            anchors: self.anchors.iter().collect(),
        };
        #[expect(
            clippy::expect_used,
            reason = "StateDigest is an internal borsh-derived struct; in-memory Vec encoding cannot fail"
        )]
        let bytes = borsh_vec(&digest).expect("state digest serialization is infallible");
        hash32(&bytes)
    }

    /// Re-read and verify the log from disk, folding a fresh scratch projection.
    pub fn refold(&self) -> Result<Refold, StoreError> {
        self.log.verify_log()?;
        self.verify_segments()?;
        self.log.verify_tail()?;
        let frames = self.log.read_frames(1)?;
        let frame_count = frames.len() as u64;
        let gate_mismatches = gate_verdict_mismatches(self, &frames)?;
        let mut scratch = Self::empty_shell(
            self.dir.clone(),
            self.log_dir.clone(),
            self.log.clone(),
            self.gate_log.clone(),
            self.policy.clone(),
            self.algo_version,
        );
        scratch.replay_frames(frames)?;
        let mut retrievability = BTreeMap::new();
        for id in scratch.nodes.keys() {
            if let Some(score) = scratch.retrievability(id)? {
                retrievability.insert(id.clone(), score);
            }
        }
        let gaps = self.sweep().iter().map(gap_label).collect();
        Ok(Refold {
            frames: frame_count,
            state_digest: scratch.state_digest(),
            mesh_digest: scratch.mesh_digest(),
            nodes: scratch.nodes,
            origins: scratch.origins,
            retrievability,
            gate_mismatches,
            gaps,
        })
    }

    pub(super) fn verify_segments(&self) -> Result<(), StoreError> {
        let mut paths = Vec::new();
        for entry in std::fs::read_dir(&self.log_dir)? {
            let path = entry?.path();
            let hidden = path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with('.'));
            if !hidden && path.extension().and_then(|ext| ext.to_str()) == Some("seg") {
                paths.push(path);
            }
        }
        paths.sort();
        if paths.is_empty() {
            return Err(StoreError::Verify("log has no segments".into()));
        }
        let mut expected_prev = strata::GENESIS_PREV_SEGMENT_HASH;
        for (i, path) in paths.iter().enumerate() {
            let is_last = i + 1 == paths.len();
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("segment");
            let bytes = std::fs::read(path)?;
            let (header, has_trailer) = scan_segment(&bytes, name)?;
            if header.prev_segment_hash != expected_prev {
                return Err(StoreError::Verify(format!(
                    "{name}: segment chain link mismatch"
                )));
            }
            if !is_last && !has_trailer {
                return Err(StoreError::Verify(format!(
                    "{name}: sealed segment is missing its trailer"
                )));
            }
            if !is_last {
                expected_prev = hash32(&bytes);
            }
        }
        Ok(())
    }

    /// The pinned gate policy.
    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    /// The durable log handle.
    pub fn log(&self) -> &StrataLog {
        &self.log
    }

    /// Every node record in id order (includes superseded).
    pub fn nodes(&self) -> Vec<NodeRecord> {
        self.nodes.values().cloned().collect()
    }

    /// Ids of nodes satisfying `keep`, in id order.
    pub fn node_ids_where(&self, keep: impl Fn(&NodeRecord) -> bool) -> Vec<String> {
        self.nodes
            .values()
            .filter(|record| keep(record))
            .map(|record| record.id.clone())
            .collect()
    }

    /// Every typed edge in landing order.
    pub fn edges(&self) -> Vec<ConnectionRecord> {
        self.edges.clone()
    }

    /// Borrowed node registry map.
    pub fn node_map(&self) -> &BTreeMap<String, NodeRecord> {
        &self.nodes
    }

    /// Total stored node entries (live + superseded).
    pub fn total_node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Borrowed slice of edges in landing order.
    pub fn edge_list(&self) -> &[ConnectionRecord] {
        &self.edges
    }

    /// Live node ids carrying exact `tag`, in sorted id order.
    pub fn live_node_ids_with_tag(&self, tag: &str) -> Vec<String> {
        self.tag_index.get(tag).map_or_else(Vec::new, |ids| {
            ids.iter()
                .filter(|id| self.nodes.get(id.as_str()).is_some_and(NodeRecord::is_live))
                .cloned()
                .collect()
        })
    }

    /// Live node ids matching `prefix`, up to `limit`, in sorted id order.
    pub fn live_node_ids_with_prefix(&self, prefix: &str, limit: usize) -> Vec<String> {
        if prefix.is_empty() || limit == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (id, record) in self.nodes.range::<str, _>((
            std::ops::Bound::Included(prefix),
            std::ops::Bound::Unbounded,
        )) {
            if !id.starts_with(prefix) {
                break;
            }
            if record.is_live() {
                out.push(id.clone());
                if out.len() >= limit {
                    break;
                }
            }
        }
        out
    }

    pub(super) fn update_tag_index_for_upsert(
        &mut self,
        prev: Option<&NodeRecord>,
        next: &NodeRecord,
    ) {
        if let Some(old) = prev
            && old.is_live()
        {
            self.remove_node_from_tag_index(&old.id, &old.tags);
        }
        if next.is_live() {
            for tag in &next.tags {
                self.tag_index
                    .entry(tag.clone())
                    .or_default()
                    .insert(next.id.clone());
            }
        }
    }

    pub(super) fn remove_node_from_tag_index(&mut self, id: &str, tags: &[String]) {
        for tag in tags {
            if let Some(set) = self.tag_index.get_mut(tag) {
                set.remove(id);
                if set.is_empty() {
                    self.tag_index.remove(tag);
                }
            }
        }
    }

    pub(super) fn recompute_head_clock_ms(&mut self) {
        self.head_clock_ms_cache = self
            .nodes
            .values()
            .map(|record| record.created_at_ms)
            .chain(self.reviewed_at.values().copied())
            .max()
            .unwrap_or(0);
    }

    /// Maximum recorded node `created_at_ms` or explicit review clock.
    pub fn head_clock_ms(&self) -> i64 {
        self.head_clock_ms_cache
    }

    /// Number of live nodes across all scopes.
    pub fn node_count(&self) -> usize {
        self.nodes.values().filter(|r| r.is_live()).count()
    }

    /// Number of typed edges.
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Data frames ignored at replay due to no admitting effect.
    pub fn orphan_write_count(&self) -> u64 {
        self.orphan_writes
    }

    /// Sealed checkpoints in chain order.
    pub fn checkpoints(&self) -> &[Checkpoint] {
        &self.checkpoints
    }

    /// Number of card-fold events retained for verification.
    pub fn review_event_count(&self) -> usize {
        self.review_events.len()
    }
}
