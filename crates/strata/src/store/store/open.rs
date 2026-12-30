use super::{
    ALGO_V2, ALGO_V4, AnchorIndex, BTreeMap, CheckpointPayload, EffectIndex, GateAdmissionTracker,
    HashMap, HashMapExt, HashSet, INTENT_INDEX_FILE, INTENT_INDEX_LOG, KIND_STORE_CHECKPOINT,
    KIND_STORE_WRITE, Path, PathBuf, Policy, RecordKind, State, StoreError, StoreOp,
    StrataEventLog, StrataLog, StrataStore, VecDeque, WritePayload, classify_checkpoint_payload,
    classify_write_payload, default_policy, hash32, load_intent_state, mesh,
};

impl StrataStore {
    pub(super) fn empty_shell(
        dir: PathBuf,
        log_dir: PathBuf,
        log: StrataLog,
        gate_log: StrataEventLog,
        policy: Policy,
        algo_version: u32,
    ) -> Self {
        Self {
            dir,
            log_dir,
            log,
            gate_log,
            policy,
            nodes: BTreeMap::new(),
            origins: BTreeMap::new(),
            intentions: BTreeMap::new(),
            edges: Vec::new(),
            forward: HashMap::new(),
            reverse: HashMap::new(),
            fsrs: State::default(),
            review_events: Vec::new(),
            last_card_event: HashMap::new(),
            reviewed_at: HashMap::new(),
            checkpoints: Vec::new(),
            orphan_writes: 0,
            tool_call_open: false,
            call_admitted: HashSet::new(),
            retire_rules: HashMap::new(),
            upserts: BTreeMap::new(),
            anchors: AnchorIndex::default(),
            effect_index: EffectIndex::default(),
            node_canonical_index: HashMap::new(),
            intent_index: HashMap::new(),
            intent_log_len: 0,
            echo_index: HashMap::new(),
            backfill_history: Vec::new(),
            backfill_pairs: HashSet::new(),
            mesh: mesh::MeshSide::default(),
            head_clock_ms_cache: 0,
            tag_index: HashMap::new(),
            algo_version,
            strict_provenance: false,
            replay_tracker: GateAdmissionTracker::default(),
            replay_pending: HashMap::new(),
            replay_imported_ids: HashMap::new(),
            checkpoint_segments: Vec::new(),
            last_replayed_seq: 0,
        }
    }

    /// Active FSRS kernel algorithm version.
    pub fn algo_version(&self) -> u32 {
        self.algo_version
    }

    /// Enable strict store-boundary provenance and graph-referential enforcement on live writes.
    pub fn enable_strict_provenance(&mut self) {
        self.strict_provenance = true;
    }

    /// Whether strict store-boundary provenance enforcement is active.
    pub fn is_strict_provenance(&self) -> bool {
        self.strict_provenance
    }

    /// Open (or create) a store under `dir` with [`default_policy`].
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, StoreError> {
        Self::open_with_policy(dir, default_policy())
    }

    /// Open (or create) a store under `dir` with a caller-pinned policy.
    pub fn open_with_policy(dir: impl AsRef<Path>, policy: Policy) -> Result<Self, StoreError> {
        let dir = dir.as_ref();
        Self::open_log_with_policy(dir, mesh::active_log_dir(dir), policy)
    }

    /// Open a store whose log lives at `log_dir` while side metadata lives in `dir`.
    pub fn open_log_with_policy(
        dir: impl AsRef<Path>,
        log_dir: impl AsRef<Path>,
        policy: Policy,
    ) -> Result<Self, StoreError> {
        let dir = dir.as_ref().to_path_buf();
        let log_dir = log_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        let log = StrataLog::open(&log_dir)?;
        let frames = log.read_frames(1)?;
        let gate_log = StrataEventLog::from_frames(log.clone(), &frames);
        let intents = load_intent_state(&dir)?;
        let mut store = Self::empty_shell(dir, log_dir, log, gate_log, policy, ALGO_V4);
        store.intent_index = intents.index;
        store.intent_log_len = intents.log_len;
        store.replay_frames(frames)?;
        store.recover_and_verify_checkpoint_chain()?;
        Ok(store)
    }

    /// Refresh in-memory snapshot state from any new frames appended by sibling processes.
    pub fn refresh(&mut self) -> Result<u64, StoreError> {
        let delta = self
            .log
            .read_frames(self.last_replayed_seq.saturating_add(1))?;
        if !delta.is_empty() {
            self.gate_log.extend_from_frames(&delta);
            self.replay_frames(delta)?;
        }
        self.refresh_intent_state_if_changed()?;
        Ok(self.last_replayed_seq)
    }

    pub(super) fn refresh_intent_state_if_changed(&mut self) -> Result<(), StoreError> {
        let disk_len = match std::fs::metadata(self.dir.join(INTENT_INDEX_LOG)) {
            Ok(meta) => meta.len(),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => 0,
            Err(err) => return Err(StoreError::Io(err)),
        };
        if disk_len != self.intent_log_len
            || (self.intent_index.is_empty() && self.dir.join(INTENT_INDEX_FILE).exists())
        {
            let intents = load_intent_state(&self.dir)?;
            self.intent_index = intents.index;
            self.intent_log_len = intents.log_len;
        }
        Ok(())
    }

    pub(super) fn catch_up_locked(&mut self) -> Result<u64, StoreError> {
        let disk_total = self.log.sync_with_disk()?;
        if disk_total > self.last_replayed_seq {
            let delta = self
                .log
                .read_frames(self.last_replayed_seq.saturating_add(1))?;
            if !delta.is_empty() {
                self.gate_log.extend_from_frames(&delta);
                self.replay_frames(delta)?;
            }
        }
        self.refresh_intent_state_if_changed()?;
        Ok(self.last_replayed_seq)
    }

    pub(crate) fn begin_write_tx(&mut self) -> Result<crate::log::LogExclusiveGuard, StoreError> {
        self.log.ensure_writable()?;
        let already_locked = self.log.is_exclusively_locked();
        let guard = self.log.acquire_exclusive()?;
        if !already_locked {
            self.catch_up_locked()?;
        }
        Ok(guard)
    }

    pub(super) fn replay_frames(
        &mut self,
        frames: Vec<strata::FrameRecord>,
    ) -> Result<(), StoreError> {
        let initial_open = self.last_replayed_seq == 0;
        let mut inferred_existing_algo: Option<u32> = None;

        for f in &frames {
            if f.kind == KIND_STORE_CHECKPOINT {
                if let CheckpointPayload::Checkpoint(cp) = classify_checkpoint_payload(&f.payload) {
                    self.checkpoint_segments.push((cp.log_seq, cp.algo_version));
                    inferred_existing_algo = Some(cp.algo_version);
                }
            } else if initial_open && f.kind == KIND_STORE_WRITE {
                match classify_write_payload(&f.payload) {
                    WritePayload::StoreOp(StoreOp::UpsertNode { record })
                        if inferred_existing_algo.is_none()
                            && strata::kernel::fsrs::is_known_algo_version(record.kernel_id) =>
                    {
                        inferred_existing_algo = Some(record.kernel_id);
                    }
                    WritePayload::ImportedNode(_) if inferred_existing_algo.is_none() => {
                        inferred_existing_algo = Some(ALGO_V2);
                    }
                    _ => {}
                }
            } else if initial_open
                && (f.kind == strata::migrate::records::KIND_FSRS_REVIEW
                    || f.kind == strata::migrate::records::KIND_FSRS_STATE)
                && inferred_existing_algo.is_none()
            {
                inferred_existing_algo = Some(ALGO_V2);
            }
        }
        if let Some(existing_algo) = inferred_existing_algo {
            self.algo_version = existing_algo;
        }
        let default_tail_algo = self.algo_version;

        for frame in frames {
            if frame.seq <= self.last_replayed_seq {
                continue;
            }
            self.algo_version = self
                .checkpoint_segments
                .iter()
                .find(|(cp_seq, _)| *cp_seq >= frame.seq)
                .map_or(default_tail_algo, |(_, ver)| *ver);
            let seq = frame.seq;
            if let Some(kind) = RecordKind::from_u8(frame.kind) {
                if let Some(adm) = self.replay_tracker.observe(kind, seq, &frame.payload) {
                    if let Some(rule) = adm.retire_rule {
                        self.retire_rules.insert(adm.effect_gate_seq, rule);
                    }
                    self.replay_pending
                        .entry(adm.payload_digest)
                        .or_default()
                        .push_back(adm.effect_gate_seq);
                }
            } else if frame.kind == KIND_STORE_WRITE {
                match classify_write_payload(&frame.payload) {
                    WritePayload::StoreOp(op) => {
                        let digest = hash32(&frame.payload);
                        if let Some(gseq) = self
                            .replay_pending
                            .get_mut(&digest)
                            .and_then(VecDeque::pop_front)
                        {
                            self.apply_op(&op, gseq, seq)?;
                            let rule = self.retire_rules.get(&gseq).copied();
                            self.effect_index.record(&op, gseq, seq, digest, rule);
                        } else {
                            self.orphan_writes += 1;
                        }
                    }
                    WritePayload::ImportedNode(node) => {
                        self.replay_imported_ids
                            .insert(node.kernel_id, node.legacy_id.clone());
                        self.effect_index.note_imported(&node.legacy_id);
                        self.apply_imported_node(&node);
                    }
                    WritePayload::Neither => self.orphan_writes += 1,
                }
            } else if frame.kind == KIND_STORE_CHECKPOINT {
                match classify_checkpoint_payload(&frame.payload) {
                    CheckpointPayload::Checkpoint(cp) => self.checkpoints.push(cp),
                    CheckpointPayload::ImportedEdge(edge) => self.apply_imported_edge(&edge),
                    CheckpointPayload::Neither => {}
                }
            } else if frame.kind == strata::migrate::records::KIND_SUPERSESSION {
                let link =
                    strata::migrate::records::decode_supersession(&frame.payload).map_err(|e| {
                        StoreError::Encode(format!("bad supersession frame at seq {seq}: {e}"))
                    })?;
                self.apply_imported_supersession(&link);
            } else if frame.kind == strata::migrate::records::KIND_FSRS_REVIEW {
                let imported_snapshot = std::mem::take(&mut self.replay_imported_ids);
                let res = self.apply_imported_review(&frame.payload, seq, &imported_snapshot);
                self.replay_imported_ids = imported_snapshot;
                res?;
            } else if frame.kind == strata::migrate::records::KIND_FSRS_STATE {
                let record =
                    strata::migrate::records::decode_fsrs_state(&frame.payload).map_err(|e| {
                        StoreError::Encode(format!("bad fsrs_state frame at seq {seq}: {e}"))
                    })?;
                self.apply_imported_fsrs_state(&record, seq)?;
            }
            self.last_replayed_seq = seq;
        }
        Ok(())
    }
}
