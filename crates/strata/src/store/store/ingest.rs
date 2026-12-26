use super::{
    AnchorRecord, ConnectionRecord, DEFAULT_NODE_TYPE, EchoSlot, EdgeKind, HashSet, IngestInput,
    IntentIndexEntry, IntentLogRecord, IntentionRecord, MAX_LIVE_ECHOES_PER_ORIGINAL, NodeRecord,
    StoreError, StoreOp, StrataStore, VALID_FOREVER_MS, action_kind, append_intent_record, hash32,
};

impl StrataStore {
    pub(super) fn context_for(&self, ids: &[&str]) -> Vec<u64> {
        ids.iter()
            .filter_map(|id| self.origins.get(*id).copied())
            .collect()
    }

    pub(super) fn validate_live_op(&self, op: &StoreOp) -> Result<(), StoreError> {
        match op {
            StoreOp::UpsertNode { record } => {
                if record.content.trim().is_empty() {
                    return Err(StoreError::InvalidInput("content must not be empty".into()));
                }
                if record.valid_until_ms < record.valid_from_ms {
                    return Err(StoreError::InvalidInput(format!(
                        "inverted validity range: valid_until_ms ({}) < valid_from_ms ({})",
                        record.valid_until_ms, record.valid_from_ms
                    )));
                }
                if self.strict_provenance && !self.nodes.contains_key(&record.id) {
                    let Some(ref sk) = record.source else {
                        return Err(StoreError::InvalidInput(format!(
                            "MISSING_PROVENANCE_SOURCE_KEY: live UpsertNode '{}' rejected at StrataStore boundary because SourceKey is None",
                            record.id
                        )));
                    };
                    if sk.system.trim().is_empty() {
                        return Err(StoreError::InvalidInput(format!(
                            "EMPTY_PROVENANCE_SOURCE_SYSTEM: live UpsertNode '{}' has empty SourceKey.system",
                            record.id
                        )));
                    }
                    let outcome = crate::gate::verify_or_autobind(crate::gate::ProvenanceInput {
                        writer_id: sk.system.clone(),
                        passport_digest: None,
                        session_id: record.scope.clone(),
                        prev_session_ts: None,
                        session_ts: record.created_at_ms.max(0).cast_unsigned(),
                        explicit_links: Vec::new(),
                        explicit_files: Vec::new(),
                        active_tool_receipt: Some(hash32(record.id.as_bytes())),
                    });
                    if let crate::gate::ProvenanceOutcome::ClockSpoofRejected(spoof) = outcome {
                        return Err(StoreError::Rejected(format!(
                            "clock spoof rejected ({} < {})",
                            spoof.attempted_ts, spoof.prev_ts
                        )));
                    }
                }
                Ok(())
            }
            StoreOp::SaveEdge { edge } => self.validate_edge_record(edge),
            StoreOp::SaveEdges { edges } => {
                if edges.is_empty() {
                    return Err(StoreError::InvalidInput(
                        "an edge batch must hold at least one edge".into(),
                    ));
                }
                for edge in edges {
                    self.validate_edge_record(edge)?;
                }
                Ok(())
            }
            StoreOp::UpsertIntentions { records } => {
                if records
                    .iter()
                    .any(|rec| rec.id.trim().is_empty() || rec.content.trim().is_empty())
                {
                    return Err(StoreError::InvalidInput(
                        "intention id and content must not be empty".into(),
                    ));
                }
                Ok(())
            }
            StoreOp::RecordAnchors { anchors } | StoreOp::ReplaceAnchors { anchors, .. } => {
                self.validate_anchor_records(anchors, true)
            }
            StoreOp::RecordAnchorVerdict { status, .. } => {
                let allowed = ["verified", "moved", "drifted", "missing", "unverifiable"];
                if !allowed.contains(&status.as_str()) {
                    return Err(StoreError::InvalidInput(format!(
                        "invalid anchor verdict status '{status}'"
                    )));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    pub(super) fn validate_edge_record(
        &self,
        connection: &ConnectionRecord,
    ) -> Result<(), StoreError> {
        let Some(kind) = EdgeKind::parse(&connection.link_type) else {
            return Err(StoreError::InvalidInput(format!(
                "link_type '{}' is not in the typed-edge vocabulary",
                connection.link_type
            )));
        };
        if connection.target_id.trim().is_empty() {
            return Err(StoreError::InvalidInput(
                "edge target_id must not be empty".into(),
            ));
        }
        if connection.source_id == connection.target_id {
            return Err(StoreError::InvalidInput(format!(
                "self-loop edge refused ({} -> {})",
                connection.source_id, connection.target_id
            )));
        }
        if !(0..=1000).contains(&connection.strength_milli) {
            return Err(StoreError::InvalidInput(format!(
                "strength_milli ({}) must be in 0..=1000",
                connection.strength_milli
            )));
        }
        self.require_node(&connection.source_id)?;
        if self.strict_provenance
            && matches!(
                kind,
                EdgeKind::DerivedFrom
                    | EdgeKind::Supersedes
                    | EdgeKind::Corrects
                    | EdgeKind::EvidenceOf
                    | EdgeKind::Reopened
            )
        {
            self.require_node(&connection.target_id)?;
        }
        Ok(())
    }

    pub(super) fn validate_anchor_records(
        &self,
        anchors: &[AnchorRecord],
        check_hijack: bool,
    ) -> Result<(), StoreError> {
        for anchor in anchors {
            if anchor.captured_at_ms < 0 {
                return Err(StoreError::InvalidInput(
                    "anchor captured_at_ms must be >= 0".into(),
                ));
            }
            if let (Some(s), Some(e)) = (anchor.start_line, anchor.end_line)
                && (s == 0 || e < s)
            {
                return Err(StoreError::InvalidInput(format!(
                    "invalid anchor line span {s}..={e}"
                )));
            }
            if check_hijack
                && let Some(existing) = self.anchors.get(&anchor.id)
                && existing.node_id != anchor.node_id
                && !self.is_supersession_successor(&existing.node_id, &anchor.node_id)
            {
                return Err(StoreError::InvalidInput(format!(
                    "anchor '{}' belongs to node '{}' and cannot be reassigned to unrelated node '{}'",
                    anchor.id, existing.node_id, anchor.node_id
                )));
            }
        }
        Ok(())
    }

    pub(super) fn is_supersession_successor(&self, origin_id: &str, candidate_id: &str) -> bool {
        let mut cursor = origin_id;
        for _ in 0..32 {
            let Some(next) = self
                .nodes
                .get(cursor)
                .and_then(|node| node.superseded_by.as_deref())
            else {
                return false;
            };
            if next == candidate_id {
                return true;
            }
            cursor = next;
        }
        false
    }

    pub(super) fn require_node(&self, id: &str) -> Result<&NodeRecord, StoreError> {
        self.nodes
            .get(id)
            .ok_or_else(|| StoreError::NotFound(format!("node {id}")))
    }

    /// Ingest a memory into the default scope (`""`), returning its id.
    pub fn ingest(&mut self, input: IngestInput) -> Result<String, StoreError> {
        self.ingest_in_scope(input, "")
    }

    /// Ingest a memory into a named scope, returning its deterministic id.
    pub fn ingest_in_scope(
        &mut self,
        input: IngestInput,
        scope: &str,
    ) -> Result<String, StoreError> {
        self.ingest_in_scope_with_receipt(input, scope)
            .map(|(id, _)| id)
    }

    /// Ingest a memory into `scope`, returning `(id, admitting_effect_seq)`.
    pub fn ingest_in_scope_with_receipt(
        &mut self,
        input: IngestInput,
        scope: &str,
    ) -> Result<(String, u64), StoreError> {
        if input.content.trim().is_empty() {
            return Err(StoreError::InvalidInput("content must not be empty".into()));
        }
        let _tx = self.begin_write_tx()?;
        let id = format!("mem-{:016x}", self.log.head().next_seq);
        let created_at_ms = input.created_at_ms.unwrap_or(0);
        let mut tags = input.tags;
        tags.sort_unstable();
        tags.dedup();
        let source = match input.source {
            Some(sk) => Some(sk),
            None if self.strict_provenance => Some(crate::store::types::SourceKey {
                system: "strata:first-party".to_string(),
                project: scope.to_string(),
                id: id.clone(),
            }),
            None => None,
        };
        let record = NodeRecord {
            id: id.clone(),
            kernel_id: self.algo_version,
            scope: scope.to_string(),
            content: input.content,
            node_type: if input.node_type.is_empty() {
                DEFAULT_NODE_TYPE.to_string()
            } else {
                input.node_type
            },
            tags,
            created_at_ms,
            valid_from_ms: input.valid_from_ms.unwrap_or(created_at_ms),
            valid_until_ms: input.valid_until_ms.unwrap_or(VALID_FOREVER_MS),
            superseded_by: None,
            source,
            source_updated_at_ms: input.source_updated_at_ms,
        };
        let (effect_seq, _) = self.admit_write(
            StoreOp::UpsertNode { record },
            action_kind::WRITE,
            Vec::new(),
        )?;
        Ok((id, effect_seq))
    }

    /// First live regular node ingested in `scope` whose canonical content hash equals `hash`.
    pub fn find_node_by_canonical_hash(
        &self,
        scope: &str,
        hash: &[u8; 32],
    ) -> Result<Option<String>, StoreError> {
        Ok(self
            .node_canonical_index
            .get(scope)
            .and_then(|by_hash| by_hash.get(hash))
            .filter(|id| self.nodes.get(*id).is_some_and(NodeRecord::is_live))
            .cloned())
    }

    /// Recorded first write `(node_id, effect_seq, response_digest)` for `(scope, intent_id)`.
    pub fn find_intent(
        &self,
        scope: &str,
        intent_id: &str,
    ) -> Result<Option<(String, u64, String)>, StoreError> {
        Ok(self
            .intent_index
            .get(scope)
            .and_then(|by_id| by_id.get(intent_id))
            .map(|entry| {
                (
                    entry.node_id.clone(),
                    entry.effect_seq,
                    entry.response_digest.clone(),
                )
            }))
    }

    /// Record `(scope, intent_id) -> (node_id, effect_seq, response_digest)` (first write wins).
    pub fn record_intent(
        &mut self,
        scope: &str,
        intent_id: &str,
        node_id: &str,
        effect_seq: u64,
        response_digest: &str,
    ) -> Result<(), StoreError> {
        if intent_id.is_empty() {
            return Err(StoreError::InvalidInput(
                "intent id must not be empty".into(),
            ));
        }
        if node_id.is_empty() {
            return Err(StoreError::InvalidInput(
                "intent entry must name a node".into(),
            ));
        }
        let _tx = self.begin_write_tx()?;
        if self
            .intent_index
            .get(scope)
            .is_some_and(|by_id| by_id.contains_key(intent_id))
        {
            return Ok(());
        }
        let record = IntentLogRecord {
            scope: scope.to_string(),
            intent_id: intent_id.to_string(),
            node_id: node_id.to_string(),
            effect_seq,
            response_digest: response_digest.to_string(),
        };
        self.intent_log_len = append_intent_record(&self.dir, self.intent_log_len, &record)?;
        self.intent_index.entry(record.scope).or_default().insert(
            record.intent_id,
            IntentIndexEntry {
                node_id: record.node_id,
                effect_seq: record.effect_seq,
                response_digest: record.response_digest,
            },
        );
        Ok(())
    }

    /// Find a live duplicate echo to reuse for `original`, or `None` when a new echo should be written.
    pub fn reuse_duplicate_echo(
        &self,
        scope: &str,
        original: &str,
        content: &str,
        tags: &[String],
    ) -> Option<String> {
        let slots = self.echo_index.get(scope)?.get(original)?;
        let mut tags = tags.to_vec();
        tags.sort_unstable();
        tags.dedup();
        let mut live: Vec<&EchoSlot> = slots
            .iter()
            .filter(|slot| self.nodes.get(&slot.id).is_some_and(NodeRecord::is_live))
            .collect();
        live.sort_by(|left, right| left.id.cmp(&right.id));
        if let Some(exact) = live
            .iter()
            .find(|slot| slot.content == content && slot.tags == tags)
        {
            return Some(exact.id.clone());
        }
        (live.len() >= MAX_LIVE_ECHOES_PER_ORIGINAL)
            .then(|| live.first().map(|slot| slot.id.clone()))
            .flatten()
    }

    /// Insert or replace intentions through one admitted write.
    pub fn upsert_intentions(&mut self, records: Vec<IntentionRecord>) -> Result<u64, StoreError> {
        if records.is_empty() {
            return Err(StoreError::InvalidInput("intention batch is empty".into()));
        }
        let mut seen = HashSet::with_capacity(records.len());
        for record in &records {
            if record.id.is_empty() {
                return Err(StoreError::InvalidInput(
                    "intention id must not be empty".into(),
                ));
            }
            if !seen.insert(record.id.as_str()) {
                return Err(StoreError::InvalidInput(format!(
                    "duplicate intention id {}",
                    record.id
                )));
            }
        }
        let _tx = self.begin_write_tx()?;
        let ids: Vec<&str> = records.iter().map(|r| r.id.as_str()).collect();
        let context = self.context_for(&ids);
        self.admit_write(
            StoreOp::UpsertIntentions { records },
            action_kind::WRITE,
            context,
        )
        .map(|(seq, _)| seq)
    }

    /// Fetch one intention by id.
    pub fn get_intention(&self, id: &str) -> Option<IntentionRecord> {
        self.intentions.get(id).cloned()
    }

    /// Every intention, in id order.
    pub fn intentions(&self) -> Vec<IntentionRecord> {
        self.intentions.values().cloned().collect()
    }
}
