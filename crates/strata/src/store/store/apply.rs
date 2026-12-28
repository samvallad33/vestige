use super::{
    ALGO_V2, BackfillReceipt, CardEvent, ConnectionRecord, DEFAULT_NODE_TYPE, EchoSlot, HashMap,
    IMPORTED_SUPPRESSED_MARKER, INGEST_RATING, ImportedCard, Kernel, NodeRecord, ReviewEvent,
    StoreError, StoreOp, StrataEvent, StrataStore, VALID_FOREVER_MS, borsh_vec, canonical_hash,
    echo_original, effect_receipt_id, handle_of, hash32, is_duplicate_echo,
};

impl StrataStore {
    pub(super) fn update_reviewed_clock(&mut self, card_id: u64, reviewed_at_ms: Option<i64>) {
        match reviewed_at_ms {
            Some(ms) => {
                let prev = self.reviewed_at.insert(card_id, ms);
                if ms > self.head_clock_ms_cache {
                    self.head_clock_ms_cache = ms;
                } else if prev == Some(self.head_clock_ms_cache) && ms < self.head_clock_ms_cache {
                    self.recompute_head_clock_ms();
                }
            }
            None => {
                if self.reviewed_at.remove(&card_id) == Some(self.head_clock_ms_cache) {
                    self.recompute_head_clock_ms();
                }
            }
        }
    }

    pub(super) fn retire_node_in_registry(&mut self, id: &str, superseded_by: String) {
        let removed_tags = self.nodes.get_mut(id).and_then(|record| {
            let was_live = record.is_live();
            record.superseded_by = Some(superseded_by);
            was_live.then(|| record.tags.clone())
        });
        if let Some(tags) = removed_tags {
            self.remove_node_from_tag_index(id, &tags);
        }
    }

    pub(super) fn apply_op(
        &mut self,
        op: &StoreOp,
        gate_effect_seq: u64,
        frame_seq: u64,
    ) -> Result<(), StoreError> {
        match op {
            StoreOp::UpsertNode { record } => {
                let handle = handle_of(&record.id);
                let is_new = !self.fsrs.cards.contains_key(&handle);
                self.origins.insert(record.id.clone(), gate_effect_seq);
                self.upserts
                    .entry(record.id.clone())
                    .or_default()
                    .push((frame_seq, record.clone()));
                let prev_record = self.nodes.insert(record.id.clone(), record.clone());
                self.update_tag_index_for_upsert(prev_record.as_ref(), record);
                if record.created_at_ms > self.head_clock_ms_cache {
                    self.head_clock_ms_cache = record.created_at_ms;
                } else if prev_record.as_ref().is_some_and(|old| {
                    old.created_at_ms == self.head_clock_ms_cache
                        && record.created_at_ms < old.created_at_ms
                }) {
                    self.recompute_head_clock_ms();
                }
                if is_new {
                    if !is_duplicate_echo(record) {
                        let chash = canonical_hash(&record.content);
                        let held_by_live = self
                            .node_canonical_index
                            .get(&record.scope)
                            .and_then(|by_hash| by_hash.get(&chash))
                            .and_then(|id| self.nodes.get(id))
                            .is_some_and(NodeRecord::is_live);
                        if !held_by_live {
                            self.node_canonical_index
                                .entry(record.scope.clone())
                                .or_default()
                                .insert(chash, record.id.clone());
                        }
                    } else if let Some(original) = echo_original(&record.content) {
                        self.echo_index
                            .entry(record.scope.clone())
                            .or_default()
                            .entry(original.to_string())
                            .or_default()
                            .push(EchoSlot {
                                id: record.id.clone(),
                                content: record.content.clone(),
                                tags: record.tags.clone(),
                            });
                    }
                    self.fold_review(handle, INGEST_RATING, record.kernel_id, frame_seq)?;
                }
            }
            StoreOp::SaveEdge { edge } => self.index_edge(edge),
            StoreOp::SaveEdges { edges } => {
                for edge in edges {
                    self.index_edge(edge);
                }
            }
            StoreOp::SupersedeNode { id, superseded_by } => {
                self.retire_node_in_registry(id, superseded_by.clone());
            }
            StoreOp::ReviewNode {
                card_id,
                rating,
                reviewed_at_ms,
            } => {
                self.fold_review(*card_id, *rating, self.algo_version, frame_seq)?;
                self.update_reviewed_clock(*card_id, *reviewed_at_ms);
            }
            StoreOp::AdjustSalience {
                adjustment,
                old_stability_q,
                prior_card_event_seq,
                undo_of,
            } => {
                self.validate_backfill_op(
                    adjustment,
                    *old_stability_q,
                    *prior_card_event_seq,
                    undo_of.as_deref(),
                )?;
                self.fold_card(
                    CardEvent::AdjustStability {
                        card_id: handle_of(&adjustment.memory_id),
                        event_seq: frame_seq,
                        stability_q: adjustment.new_stability_q,
                    },
                    self.algo_version,
                )?;
                if undo_of.is_none() {
                    self.backfill_pairs
                        .insert((adjustment.memory_id.clone(), adjustment.trigger_id.clone()));
                }
                self.backfill_history.push((
                    BackfillReceipt {
                        receipt_id: effect_receipt_id(gate_effect_seq),
                        memory_id: adjustment.memory_id.clone(),
                        trigger_id: adjustment.trigger_id.clone(),
                        shared_entity: adjustment.shared_entity.clone(),
                        reason: adjustment.reason.clone(),
                        old_stability_q: *old_stability_q,
                        new_stability_q: adjustment.new_stability_q,
                        timestamp_ms: adjustment.timestamp_ms,
                        undo_of: undo_of.clone(),
                    },
                    frame_seq,
                ));
            }
            StoreOp::UpsertIntentions { records } => {
                for record in records {
                    self.origins.insert(record.id.clone(), gate_effect_seq);
                    self.intentions.insert(record.id.clone(), record.clone());
                }
            }
            StoreOp::RecordAnchors { anchors } => self.anchors.record(anchors),
            StoreOp::ReplaceAnchors { node_id, anchors } => {
                self.anchors.replace(node_id, anchors);
            }
            StoreOp::RecordAnchorVerdict {
                anchor_id,
                status,
                checked_at_ms,
            } => self.anchors.verdict(anchor_id, status, *checked_at_ms),
            StoreOp::GrantWriter { .. }
            | StoreOp::MergeChain { .. }
            | StoreOp::ConflictRecord { .. }
            | StoreOp::AssertClaim { .. }
            | StoreOp::Equivocation { .. }
            | StoreOp::PolicyMismatch { .. }
            | StoreOp::IndexMismatch { .. }
            | StoreOp::TombstoneReceipt { .. }
            | StoreOp::DenyRange { .. }
            | StoreOp::ForkGenesis { .. }
            | StoreOp::PurgeTombstone { .. } => self.mesh.observe(self.dir.as_path(), op),
        }
        Ok(())
    }

    pub(super) fn index_edge(&mut self, edge: &ConnectionRecord) {
        let idx = self.edges.len();
        self.edges.push(edge.clone());
        self.forward
            .entry(edge.source_id.clone())
            .or_default()
            .push(idx);
        self.reverse
            .entry(edge.target_id.clone())
            .or_default()
            .push(idx);
    }

    pub(super) fn apply_imported_node(&mut self, node: &strata::migrate::NodeRecord) {
        let legacy = |column: &str| {
            let qualified = format!("knowledge_nodes.{column}");
            node.legacy
                .iter()
                .find(|(key, _)| *key == qualified)
                .map(|(_, value)| value.as_str())
        };
        let scope = legacy("scope")
            .map(str::trim)
            .filter(|scope| !scope.is_empty() && *scope != "NULL")
            .unwrap_or("user")
            .to_string();
        let suppressed = legacy("suppression_count")
            .and_then(|count| count.trim().parse::<i64>().ok())
            .is_some_and(|count| count > 0);
        let record = NodeRecord {
            id: node.legacy_id.clone(),
            kernel_id: ALGO_V2,
            scope,
            content: node.content.clone(),
            node_type: if node.node_type.is_empty() {
                DEFAULT_NODE_TYPE.to_string()
            } else {
                node.node_type.clone()
            },
            tags: node.tags.clone(),
            created_at_ms: node.created_ms,
            valid_from_ms: node.created_ms,
            valid_until_ms: VALID_FOREVER_MS,
            superseded_by: suppressed.then(|| IMPORTED_SUPPRESSED_MARKER.to_string()),
            source: node
                .source
                .as_ref()
                .map(|key| crate::store::types::SourceKey {
                    system: key.system.clone(),
                    project: key.project.clone(),
                    id: key.id.clone(),
                }),
            source_updated_at_ms: node.source_updated_at_ms,
        };
        let created_ms = record.created_at_ms;
        let prev = self.nodes.insert(record.id.clone(), record.clone());
        self.update_tag_index_for_upsert(prev.as_ref(), &record);
        if created_ms > self.head_clock_ms_cache {
            self.head_clock_ms_cache = created_ms;
        }
    }

    pub(super) fn apply_imported_supersession(
        &mut self,
        link: &strata::migrate::records::SupersessionRecord,
    ) {
        if self.nodes.contains_key(&link.superseded_by_legacy_id) {
            self.retire_node_in_registry(
                &link.superseded_legacy_id,
                link.superseded_by_legacy_id.clone(),
            );
        }
    }

    pub(super) fn apply_imported_edge(&mut self, edge: &strata::migrate::EdgeRecord) {
        let milli = (strata::kernel::canonical::from_q32_32(edge.strength_q32) * 1000.0).round();
        let strength_milli = if milli.is_finite() && milli >= 0.0 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "milli is finite, non-negative and saturates at i64::MAX by Rust float-to-int cast semantics"
            )]
            let value = milli as i64;
            value
        } else {
            0
        };
        self.index_edge(&ConnectionRecord {
            source_id: edge.source_legacy_id.clone(),
            target_id: edge.target_legacy_id.clone(),
            strength_milli,
            link_type: edge.link_type.clone(),
            meta_sha: None,
            created_at_ms: edge.created_ms,
            activation_count: i64::from(edge.activation_count),
        });
    }

    pub(super) fn apply_imported_review(
        &mut self,
        payload: &[u8],
        frame_seq: u64,
        imported_ids: &HashMap<u64, String>,
    ) -> Result<(), StoreError> {
        let (Ok(event), Ok(reviewed_at_ms)) = (
            strata::migrate::records::decode_review(payload),
            strata::migrate::records::decode_reviewed_at_ms(payload),
        ) else {
            return Ok(());
        };
        let Some(id) = imported_ids.get(&event.card_id) else {
            return Ok(());
        };
        if !self.nodes.contains_key(id) {
            return Ok(());
        }
        let handle = handle_of(id);
        self.fold_review(handle, event.rating, ALGO_V2, frame_seq)?;
        self.update_reviewed_clock(handle, reviewed_at_ms);
        Ok(())
    }

    pub(super) fn apply_imported_fsrs_state(
        &mut self,
        record: &strata::migrate::FsrsStateRecord,
        frame_seq: u64,
    ) -> Result<(), StoreError> {
        if record.record_version != strata::migrate::RECORD_VERSION
            || !self.nodes.contains_key(&record.legacy_id)
        {
            return Ok(());
        }
        let handle = handle_of(&record.legacy_id);
        if self.fsrs.cards.contains_key(&handle) {
            return Ok(());
        }
        self.fold_card(
            CardEvent::Import(ImportedCard {
                card_id: handle,
                event_seq: frame_seq,
                stability_q: record.stability_q,
                difficulty_q: record.difficulty_q,
                review_count: record.review_count,
                lapse_count: record.lapse_count,
                phase: record.phase,
            }),
            ALGO_V2,
        )?;
        self.reviewed_at.insert(handle, record.reviewed_at_ms);
        if record.reviewed_at_ms > self.head_clock_ms_cache {
            self.head_clock_ms_cache = record.reviewed_at_ms;
        }
        Ok(())
    }

    pub(super) fn fold_review(
        &mut self,
        card_id: u64,
        rating: u8,
        kernel_id: u32,
        event_seq: u64,
    ) -> Result<(), StoreError> {
        self.fold_card(
            CardEvent::Review(ReviewEvent {
                card_id,
                rating,
                event_seq,
            }),
            kernel_id,
        )
    }

    pub(super) fn fold_card(&mut self, event: CardEvent, kernel_id: u32) -> Result<(), StoreError> {
        let event_hash = hash32(&borsh_vec(&event)?);
        let kernel = Kernel::<CardEvent>::for_version(kernel_id)
            .map_err(|e| StoreError::Verify(e.to_string()))?;
        kernel.apply(&mut self.fsrs, &event);
        self.last_card_event.insert(event.card_id(), event.seq());
        self.review_events.push((event.seq(), event_hash, event));
        Ok(())
    }
}
