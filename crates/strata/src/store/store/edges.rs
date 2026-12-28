use super::{
    AdmissionContext, ConnectionRecord, EdgeDirection, EdgeKind, HashMap, NodeRecord,
    RULE_SUPPRESS, RetireReceipt, StoreError, StoreOp, StrataStore, action_kind, admission_now_ms,
    effect_receipt_id, handle_of, named_retire_rule, rule_id_hash,
};

impl StrataStore {
    /// Fetch one node by id.
    pub fn get_node(&self, id: &str) -> Option<NodeRecord> {
        self.nodes.get(id).cloned()
    }

    /// All live nodes in `scope`, ordered by id.
    pub fn get_all_nodes_in_scope(&self, scope: &str) -> Vec<NodeRecord> {
        self.nodes
            .values()
            .filter(|r| r.scope == scope && r.is_live())
            .cloned()
            .collect()
    }

    /// Rewrite a node's creation time without folding a new review.
    pub fn set_created_at(&mut self, id: &str, created_at_ms: i64) -> Result<(), StoreError> {
        let _tx = self.begin_write_tx()?;
        let mut record = self.require_node(id)?.clone();
        record.created_at_ms = created_at_ms;
        let context = self.context_for(&[id]);
        self.admit_write(StoreOp::UpsertNode { record }, action_kind::WRITE, context)?;
        Ok(())
    }

    pub(super) fn precheck_edge_and_extend_context(
        &self,
        connection: &ConnectionRecord,
        context: &mut Vec<u64>,
    ) -> Result<(), StoreError> {
        if EdgeKind::parse(&connection.link_type).is_none() {
            return Err(StoreError::InvalidInput(format!(
                "link_type '{}' is not in the typed-edge vocabulary",
                connection.link_type
            )));
        }
        if connection.strength_milli < 0 {
            return Err(StoreError::InvalidInput(
                "strength_milli must be >= 0".into(),
            ));
        }
        self.require_node(&connection.source_id)?;
        context.extend(self.context_for(&[&connection.source_id]));
        if self.nodes.contains_key(&connection.target_id) {
            context.extend(self.context_for(&[&connection.target_id]));
        }
        Ok(())
    }

    /// Append one vocabulary-validated typed edge.
    pub fn save_connection(&mut self, connection: &ConnectionRecord) -> Result<u64, StoreError> {
        let _tx = self.begin_write_tx()?;
        let mut context = Vec::new();
        self.precheck_edge_and_extend_context(connection, &mut context)?;
        context.sort_unstable();
        context.dedup();
        self.admit_write(
            StoreOp::SaveEdge {
                edge: connection.clone(),
            },
            action_kind::WRITE,
            context,
        )
        .map(|(seq, _)| seq)
    }

    /// Append several typed edges as one atomic admitted batch.
    pub fn save_connections(
        &mut self,
        connections: &[ConnectionRecord],
    ) -> Result<u64, StoreError> {
        match connections {
            [] => {
                return Err(StoreError::InvalidInput(
                    "an edge batch must hold at least one edge".into(),
                ));
            }
            [only] => return self.save_connection(only),
            _ => {}
        }
        let _tx = self.begin_write_tx()?;
        let mut context = Vec::new();
        for connection in connections {
            self.precheck_edge_and_extend_context(connection, &mut context)?;
        }
        context.sort_unstable();
        context.dedup();
        self.admit_write(
            StoreOp::SaveEdges {
                edges: connections.to_vec(),
            },
            action_kind::WRITE,
            context,
        )
        .map(|(seq, _)| seq)
    }

    /// All edges touching `memory_id`: outgoing first, then incoming.
    pub fn get_connections_for_memory(&self, memory_id: &str) -> Vec<ConnectionRecord> {
        self.get_edges_for(memory_id, EdgeDirection::Both, None)
    }

    /// Typed edge query in one or both directions, optionally filtered by kind.
    pub fn get_edges_for(
        &self,
        node_id: &str,
        direction: EdgeDirection,
        kind: Option<EdgeKind>,
    ) -> Vec<ConnectionRecord> {
        let mut out = Vec::new();
        let mut push_from = |map: &HashMap<String, Vec<usize>>| {
            if let Some(idxs) = map.get(node_id) {
                for &i in idxs {
                    if let Some(edge) = self.edges.get(i)
                        && kind.is_none_or(|k| edge.link_type == k.as_str())
                    {
                        out.push(edge.clone());
                    }
                }
            }
        };
        if matches!(direction, EdgeDirection::Outgoing | EdgeDirection::Both) {
            push_from(&self.forward);
        }
        if matches!(direction, EdgeDirection::Incoming | EdgeDirection::Both) {
            push_from(&self.reverse);
        }
        out
    }

    /// Open a tool call window tracking fresh successor admissions for rule `edit`.
    pub fn begin_tool_call(&mut self) {
        self.tool_call_open = true;
        self.call_admitted.clear();
    }

    /// Close the tool call window and clear the successor set.
    pub fn end_tool_call(&mut self) {
        self.tool_call_open = false;
        self.call_admitted.clear();
    }

    /// Mark `id` as superseded by `superseded_by` under first-party [`RULE_SUPPRESS`] authority.
    pub fn supersede(&mut self, id: &str, superseded_by: &str) -> Result<(), StoreError> {
        let ctx = AdmissionContext {
            rule_id: Some(RULE_SUPPRESS.to_string()),
            ..AdmissionContext::default()
        };
        self.admit_supersede(id, superseded_by, &ctx).map(|_| ())
    }

    /// RETIRE `id` in favor of `superseded_by` under `ctx`.
    pub fn retire(
        &mut self,
        id: &str,
        superseded_by: &str,
        ctx: &AdmissionContext,
    ) -> Result<RetireReceipt, StoreError> {
        let (seq, rule_id) = self.admit_supersede(id, superseded_by, ctx)?;
        Ok(RetireReceipt {
            receipt_id: effect_receipt_id(seq),
            rule_id,
            effect_seq: seq,
        })
    }

    /// Receipt for an allowed RETIRE at `effect_seq`.
    pub fn retire_receipt(&self, effect_seq: u64) -> Option<RetireReceipt> {
        self.retire_rules
            .get(&effect_seq)
            .map(|rule| RetireReceipt {
                receipt_id: effect_receipt_id(effect_seq),
                rule_id: Some(*rule),
                effect_seq,
            })
    }

    pub(super) fn admit_supersede(
        &mut self,
        id: &str,
        superseded_by: &str,
        ctx: &AdmissionContext,
    ) -> Result<(u64, Option<&'static str>), StoreError> {
        let _tx = self.begin_write_tx()?;
        let current = self.require_node(id)?;
        self.require_node(superseded_by)?;
        if id == superseded_by {
            return Err(StoreError::InvalidInput(
                "a node cannot supersede itself".into(),
            ));
        }
        if current.superseded_by.is_some() {
            return Err(StoreError::InvalidInput(format!(
                "node {id} is already superseded"
            )));
        }
        let rule = named_retire_rule(
            ctx.rule_id.as_deref(),
            ctx.confirm,
            self.call_admitted.contains(superseded_by),
        );
        let context = self.context_for(&[id, superseded_by]);
        let (effect_seq, _) = self.admit_write_with_params(
            StoreOp::SupersedeNode {
                id: id.to_string(),
                superseded_by: superseded_by.to_string(),
            },
            action_kind::RETIRE,
            context,
            rule.map(rule_id_hash),
        )?;
        Ok((effect_seq, rule))
    }

    /// All `(superseded, superseder)` pairs, ordered by superseded id.
    pub fn supersession_pairs(&self) -> Vec<(String, String)> {
        self.nodes
            .iter()
            .filter_map(|(id, r)| r.superseded_by.clone().map(|by| (id.clone(), by)))
            .collect()
    }

    /// Fold an explicit FSRS review for `id` (`rating` 1..=4) stamped with the admission clock.
    pub fn review(&mut self, id: &str, rating: u8) -> Result<u64, StoreError> {
        self.review_at(id, rating, Some(admission_now_ms()))
    }

    /// Fold an explicit FSRS review for `id` (`rating` 1..=4) with a caller-supplied clock.
    pub fn review_at(
        &mut self,
        id: &str,
        rating: u8,
        reviewed_at_ms: Option<i64>,
    ) -> Result<u64, StoreError> {
        let _tx = self.begin_write_tx()?;
        self.require_node(id)?;
        if !(1..=4).contains(&rating) {
            return Err(StoreError::InvalidInput("rating must be 1..=4".into()));
        }
        let context = self.context_for(&[id]);
        self.admit_write(
            StoreOp::ReviewNode {
                card_id: handle_of(id),
                rating,
                reviewed_at_ms,
            },
            action_kind::WRITE,
            context,
        )
        .map(|(seq, _)| seq)
    }
}
