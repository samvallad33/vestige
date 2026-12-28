use super::{
    BTreeSet, BinaryHeap, CausalEdge, CausalGraph, CausalNode, CausalWalkOutput,
    CompletenessWatermark, FrontierEntry, VecDeque, WalkDirection, WalkNode, WhyNotDiagnosis,
    WhyNotReason, edge_rule, orient_edge,
};

impl CausalGraph {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_node(&mut self, node: CausalNode) {
        self.nodes.insert(node.id.clone(), node);
    }

    pub fn add_edge(&mut self, edge: CausalEdge) {
        if edge.source_id == edge.target_id {
            return;
        }
        let src_list = self.incident.entry(edge.source_id.clone()).or_default();
        if !src_list.contains(&edge) {
            src_list.push(edge.clone());
            src_list.sort();
        }
        let tgt_list = self.incident.entry(edge.target_id.clone()).or_default();
        if !tgt_list.contains(&edge) {
            tgt_list.push(edge);
            tgt_list.sort();
        }
    }

    #[must_use]
    pub fn node(&self, id: &str) -> Option<&CausalNode> {
        self.nodes.get(id)
    }

    /// Best-first bounded walk using `EDGE_RULES`, `BinaryHeap` salience ordering,
    /// connected-backbone preservation (parents are always admitted before children),
    /// and a 1-`touched`-edge budget per path.
    #[must_use]
    pub fn walk_best_first(
        &self,
        start_ids: &[String],
        scope: &str,
        direction: WalkDirection,
        max_depth: u32,
        node_cap: usize,
        at_ms: Option<i64>,
    ) -> CausalWalkOutput {
        let mut heap: BinaryHeap<FrontierEntry> = BinaryHeap::new();
        let mut admitted: BTreeSet<String> = BTreeSet::new();
        let mut seen_state: BTreeSet<(String, bool)> = BTreeSet::new();
        let mut reached: Vec<WalkNode> = Vec::new();
        let mut depth_capped = false;
        let mut cap_evicted = false;
        let mut pruned_count: usize = 0;

        let mut sorted_starts: Vec<&String> = start_ids.iter().collect();
        sorted_starts.sort();
        sorted_starts.dedup();

        for start in sorted_starts {
            if let Some(node) = self.nodes.get(start) {
                if node.scope != scope {
                    continue;
                }
                if let Some(t) = at_ms
                    && !node.is_valid_at(t)
                {
                    continue;
                }
                if node.superseded_by.is_some() || node.suppressed {
                    continue;
                }
                if seen_state.insert((start.clone(), false)) {
                    heap.push(FrontierEntry {
                        salience_q16: node.salience_q16,
                        depth: 0,
                        edge_priority: 0,
                        id: start.clone(),
                        touched_used: false,
                        path: Vec::new(),
                    });
                }
            }
        }

        while let Some(entry) = heap.pop() {
            if !admitted.insert(entry.id.clone()) {
                continue;
            }
            if entry.depth > 0 {
                if reached.len() >= node_cap {
                    cap_evicted = true;
                    pruned_count += 1;
                    break;
                }
                reached.push(WalkNode {
                    id: entry.id.clone(),
                    depth: entry.depth,
                    salience_q16: entry.salience_q16,
                    path: entry.path.clone(),
                });
            }

            if entry.depth >= max_depth {
                if self.incident.get(&entry.id).is_some_and(|edges| {
                    edges.iter().any(|e| {
                        orient_edge(
                            &e.link_type,
                            &e.source_id,
                            &e.target_id,
                            &entry.id,
                            direction,
                        )
                        .is_some()
                    })
                }) {
                    depth_capped = true;
                }
                continue;
            }

            let Some(edges) = self.incident.get(&entry.id) else {
                continue;
            };
            for edge in edges {
                let Some(next_id) = orient_edge(
                    &edge.link_type,
                    &edge.source_id,
                    &edge.target_id,
                    &entry.id,
                    direction,
                ) else {
                    continue;
                };
                let Some(rule) = edge_rule(&edge.link_type) else {
                    continue;
                };
                if rule.consumes_touch_budget && entry.touched_used {
                    continue;
                }
                let Some(next_node) = self.nodes.get(next_id) else {
                    continue;
                };
                if next_node.scope != scope {
                    continue;
                }
                if let Some(t) = at_ms
                    && !next_node.is_valid_at(t)
                {
                    continue;
                }
                if next_node.superseded_by.is_some() || next_node.suppressed {
                    continue;
                }
                let next_touched = entry.touched_used || rule.consumes_touch_budget;
                if seen_state.insert((next_id.to_string(), next_touched)) {
                    let mut next_path = entry.path.clone();
                    next_path.push(edge.clone());
                    heap.push(FrontierEntry {
                        salience_q16: next_node.salience_q16,
                        depth: entry.depth + 1,
                        edge_priority: rule.priority,
                        id: next_id.to_string(),
                        touched_used: next_touched,
                        path: next_path,
                    });
                }
            }
        }

        // Count remaining unexpanded eligible nodes in the heap if we stopped on cap.
        if cap_evicted {
            pruned_count = pruned_count.saturating_add(heap.len());
        }

        let watermark = if cap_evicted {
            CompletenessWatermark::PartialRankPreserved
        } else if depth_capped {
            CompletenessWatermark::BudgetCapped
        } else {
            CompletenessWatermark::Exact
        };

        CausalWalkOutput {
            visited_count: admitted.len(),
            reached,
            watermark,
            pruned_count,
        }
    }

    /// 6-tier `WhyNotReason` precedence taxonomy sharing the exact `EDGE_RULES` table.
    #[must_use]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors all explicit walk parameters (start, expected, scope, direction, max_depth, node_cap, at_ms)"
    )]
    pub fn diagnose_why_not(
        &self,
        start_id: &str,
        expected_id: &str,
        scope: &str,
        direction: WalkDirection,
        max_depth: u32,
        node_cap: usize,
        at_ms: Option<i64>,
    ) -> WhyNotDiagnosis {
        // Tier 1: NodeMissingOrOutOfScope
        let Some(start_node) = self.nodes.get(start_id) else {
            return WhyNotDiagnosis {
                reason: WhyNotReason::NodeMissingOrOutOfScope,
                detail: format!("start node `{start_id}` is missing from Strata"),
                diagnostic_path: Vec::new(),
            };
        };
        let Some(expected_node) = self.nodes.get(expected_id) else {
            return WhyNotDiagnosis {
                reason: WhyNotReason::NodeMissingOrOutOfScope,
                detail: format!("expected node `{expected_id}` is missing from Strata"),
                diagnostic_path: Vec::new(),
            };
        };
        if start_node.scope != scope || expected_node.scope != scope {
            return WhyNotDiagnosis {
                reason: WhyNotReason::NodeMissingOrOutOfScope,
                detail: format!(
                    "scope mismatch: start in `{}`, expected in `{}`, walk scope `{scope}`",
                    start_node.scope, expected_node.scope
                ),
                diagnostic_path: Vec::new(),
            };
        }

        // Tier 2: TemporallyInvalidAtT
        if let Some(t) = at_ms
            && (!start_node.is_valid_at(t) || !expected_node.is_valid_at(t))
        {
            return WhyNotDiagnosis {
                reason: WhyNotReason::TemporallyInvalidAtT,
                detail: format!(
                    "node `{expected_id}` (or start `{start_id}`) is outside valid/tx window at t={t}"
                ),
                diagnostic_path: Vec::new(),
            };
        }

        // Tier 3: SuppressedOrSuperseded
        if expected_node.superseded_by.is_some() || expected_node.suppressed {
            return WhyNotDiagnosis {
                reason: WhyNotReason::SuppressedOrSuperseded,
                detail: format!(
                    "expected node `{expected_id}` is suppressed={} superseded_by={:?}",
                    expected_node.suppressed, expected_node.superseded_by
                ),
                diagnostic_path: Vec::new(),
            };
        }

        // Check actual constrained walk first.
        let bounded = self.walk_best_first(
            &[start_id.to_string()],
            scope,
            direction,
            max_depth,
            node_cap,
            at_ms,
        );
        if let Some(hit) = bounded.reached.iter().find(|n| n.id == expected_id) {
            return WhyNotDiagnosis {
                reason: WhyNotReason::Reached,
                detail: format!("node `{expected_id}` is reachable at depth {}", hit.depth),
                diagnostic_path: hit.path.clone(),
            };
        }

        // Check unconstrained cap/depth walk under exact EDGE_RULES (Tier 5: CutByRankCap).
        let unbounded = self.walk_best_first(
            &[start_id.to_string()],
            scope,
            direction,
            u32::MAX,
            usize::MAX,
            at_ms,
        );
        if let Some(hit) = unbounded.reached.iter().find(|n| n.id == expected_id) {
            return WhyNotDiagnosis {
                reason: WhyNotReason::CutByRankCap,
                detail: format!(
                    "node `{expected_id}` is causally reachable at depth {} but evicted by node_cap={node_cap} / max_depth={max_depth}",
                    hit.depth
                ),
                diagnostic_path: hit.path.clone(),
            };
        }

        // Check undirected/relaxed-touch BFS to distinguish Tier 4 (DirectionReversedObstruction)
        // from Tier 6 (DisconnectedComponent).
        if let Some(undirected_path) = self.undirected_shortest_path(start_id, expected_id, scope) {
            return WhyNotDiagnosis {
                reason: WhyNotReason::DirectionReversedObstruction,
                detail: format!(
                    "undirected path of {} hop(s) exists between `{start_id}` and `{expected_id}`, blocked by edge orientation, non-causal link kind, or the 1-touched-edge cap",
                    undirected_path.len()
                ),
                diagnostic_path: undirected_path,
            };
        }

        // Tier 6: DisconnectedComponent
        WhyNotDiagnosis {
            reason: WhyNotReason::DisconnectedComponent,
            detail: format!(
                "no edge path exists between `{start_id}` and `{expected_id}` in scope `{scope}`"
            ),
            diagnostic_path: Vec::new(),
        }
    }

    pub(super) fn undirected_shortest_path(
        &self,
        start_id: &str,
        expected_id: &str,
        scope: &str,
    ) -> Option<Vec<CausalEdge>> {
        let mut visited: BTreeSet<String> = BTreeSet::new();
        let mut queue: VecDeque<(String, Vec<CausalEdge>)> = VecDeque::new();
        visited.insert(start_id.to_string());
        queue.push_back((start_id.to_string(), Vec::new()));

        while let Some((curr, path)) = queue.pop_front() {
            if curr == expected_id {
                return Some(path);
            }
            if path.len() >= 16 {
                continue;
            }
            let Some(edges) = self.incident.get(&curr) else {
                continue;
            };
            for edge in edges {
                let next = if edge.source_id == curr {
                    edge.target_id.as_str()
                } else {
                    edge.source_id.as_str()
                };
                if let Some(n) = self.nodes.get(next)
                    && n.scope == scope
                    && visited.insert(next.to_string())
                {
                    let mut next_path = path.clone();
                    next_path.push(edge.clone());
                    queue.push_back((next.to_string(), next_path));
                }
            }
        }
        None
    }
}
