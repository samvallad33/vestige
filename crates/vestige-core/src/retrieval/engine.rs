use super::*;

pub(super) fn empty_abstain_result(q: &Query) -> RankResult {
    RankResult {
        intent: classify(&q.text),
        premise_coverage: PremiseCoverage {
            status: "ABSTAIN",
            total_groups: 0,
            max_episode_groups: 0,
            union_groups: 0,
            grounded_groups: 0,
            grounded_covered: 0,
            open_circuit: true,
            frontier_turn_id: None,
            missing_query_groups: Vec::new(),
            unresolved_slot_type: None,
        },
        sessions: Vec::new(),
        turns: Vec::new(),
        standing_rules: Vec::new(),
    }
}

pub(super) fn filter_sessions_for_scope(sessions: &[Session], target_scope: &str) -> Vec<Session> {
    let mut out = Vec::new();
    for s in sessions {
        let sess_fallback = s.scope().unwrap_or("");
        let kept_turns: Vec<Turn> = s
            .turns
            .iter()
            .filter(|t| {
                let ts = t.scope().unwrap_or(sess_fallback);
                ts == target_scope
            })
            .cloned()
            .collect();
        if !kept_turns.is_empty() {
            out.push(Session {
                id: s.id.clone(),
                date: s.date.clone(),
                timestamp: s.timestamp,
                turns: kept_turns,
            });
        }
    }
    out
}

pub(super) fn collect_distinct_scopes(sessions: &[Session]) -> std::collections::BTreeSet<String> {
    let mut scopes = std::collections::BTreeSet::new();
    for s in sessions {
        let sess_sc = s.scope().unwrap_or("");
        for t in &s.turns {
            let sc = t.scope().unwrap_or(sess_sc);
            if !sc.is_empty() {
                scopes.insert(sc.to_string());
            }
        }
    }
    scopes
}

/// Reusable indexed instance of the full Stara Total-Recall/2 retrieval engine so live lifecycle hooks build the index once per store revision and rank every prompt in sub-milliseconds.
pub struct RetrievalEngine {
    pub(super) ix: Index,
    pub(super) scoped_indices: std::collections::BTreeMap<String, Index>,
    pub(super) has_scoped_turns: bool,
    pub(super) params: Params,
}

impl RetrievalEngine {
    pub fn new(sessions: &[Session], params: Params) -> Self {
        let ix = build_index(sessions, &params);
        let distinct_scopes = collect_distinct_scopes(sessions);
        let has_scoped_turns = !distinct_scopes.is_empty();
        let mut scoped_indices = std::collections::BTreeMap::new();
        for sc in distinct_scopes {
            let sub_sessions = filter_sessions_for_scope(sessions, &sc);
            if !sub_sessions.is_empty() {
                scoped_indices.insert(sc, build_index(&sub_sessions, &params));
            }
        }
        Self {
            ix,
            scoped_indices,
            has_scoped_turns,
            params,
        }
    }

    pub fn query(&self, q: &Query, top_k: usize) -> RankResult {
        let sc = q.scope();
        if !sc.is_empty() {
            return self.query_scoped(q, sc, top_k);
        }
        rank_one(&self.ix, q, &self.params, top_k)
    }

    /// Rank `q` strictly isolated to `scope` (`0` cross-repo standing-rule, RSB, or IDF bleed).
    pub fn query_scoped(&self, q: &Query, scope: &str, top_k: usize) -> RankResult {
        let sc = scope.trim();
        if sc.is_empty() {
            return rank_one(&self.ix, q, &self.params, top_k);
        }
        let scoped_q = q.clean_for_scoped_rank(sc);
        if let Some(sub_ix) = self.scoped_indices.get(sc) {
            return rank_one(sub_ix, &scoped_q, &self.params, top_k);
        }
        if !self.has_scoped_turns && sc.eq_ignore_ascii_case("user") {
            return rank_one(&self.ix, &scoped_q, &self.params, top_k);
        }
        empty_abstain_result(q)
    }

    pub fn turns_indexed(&self) -> usize {
        self.ix.turns.len()
    }
}

pub fn rank(req: &RankRequest) -> RankResponse {
    let any_query_scoped = req.queries.iter().any(|q| !q.scope().is_empty());
    if any_query_scoped {
        let engine = RetrievalEngine::new(&req.sessions, req.params);
        let results = req
            .queries
            .iter()
            .map(|q| engine.query(q, req.top_k))
            .collect();
        flush_replay_dumps(&engine.ix);
        return RankResponse {
            engine: ENGINE,
            sessions_indexed: engine.ix.session_ids.len(),
            turns_indexed: engine.ix.turns.len(),
            results,
        };
    }
    let ix = build_index(&req.sessions, &req.params);
    let results = req
        .queries
        .iter()
        .map(|q| rank_one(&ix, q, &req.params, req.top_k))
        .collect();
    flush_replay_dumps(&ix);
    RankResponse {
        engine: ENGINE,
        sessions_indexed: ix.session_ids.len(),
        turns_indexed: ix.turns.len(),
        results,
    }
}

/// Scope-isolated batch ranker over `req` strictly within `scope`.
pub fn rank_scoped(req: &RankRequest, scope: &str) -> RankResponse {
    let engine = RetrievalEngine::new(&req.sessions, req.params);
    let results = req
        .queries
        .iter()
        .map(|q| engine.query_scoped(q, scope, req.top_k))
        .collect();
    let (sessions_indexed, turns_indexed) = if scope.trim().is_empty() {
        (engine.ix.session_ids.len(), engine.ix.turns.len())
    } else if let Some(sub_ix) = engine.scoped_indices.get(scope.trim()) {
        (sub_ix.session_ids.len(), sub_ix.turns.len())
    } else {
        (0, 0)
    };
    RankResponse {
        engine: ENGINE,
        sessions_indexed,
        turns_indexed,
        results,
    }
}
