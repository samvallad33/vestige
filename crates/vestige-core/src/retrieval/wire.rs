use super::*;

// INPUT / OUTPUT CONTRACT

/// Exact edge.
#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct TurnLink {
    pub kind: String,
    pub to: String,
    /// Turns that share this identity. `0` means one pair.
    #[serde(default)]
    pub degree: u32,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Turn {
    #[serde(default)]
    pub id: String,
    /// "user", "assistant", or a speaker name (LoCoMo-style dialogues).
    #[serde(default)]
    pub role: String,
    pub content: String,
    /// Recorded edges.
    #[serde(default)]
    pub links: Vec<TurnLink>,
    /// FSRS stability in days. Zero means unset. Used only to break an exact tie.
    #[serde(default)]
    pub stability: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Session {
    pub id: String,
    /// Free-form session date ("2023/05/20 (Sat) 02:21", "1:56 pm on 8 May, 2023").
    #[serde(default)]
    pub date: String,
    /// Unix seconds. Used when `date` is empty or unparseable.
    #[serde(default)]
    pub timestamp: i64,
    pub turns: Vec<Turn>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Query {
    pub text: String,
    #[serde(default)]
    pub date: String,
}

impl Turn {
    /// Attach an explicit isolation `scope` (`repo-a`, `team-b`, `user`) while keeping struct-literal compatibility.
    #[must_use]
    pub fn with_scope(mut self, scope: impl Into<String>) -> Self {
        let s = scope.into();
        self.links.retain(|l| l.kind != "scope");
        if !s.is_empty() {
            self.links.push(TurnLink {
                kind: "scope".to_string(),
                to: s,
                degree: 0,
            });
        }
        self
    }

    /// Resolve the explicit or inline tag `scope` on this turn, if any.
    #[must_use]
    pub fn scope(&self) -> Option<&str> {
        for l in &self.links {
            if l.kind == "scope" && !l.to.trim().is_empty() {
                return Some(l.to.trim());
            }
        }
        extract_inline_scope_tag(&self.content)
    }
}

impl Session {
    /// Attach an isolation `scope` (`repo-a`, `team-b`, `user`) to all turns in this session that do not already carry one.
    #[must_use]
    pub fn with_scope(mut self, scope: impl Into<String>) -> Self {
        let s = scope.into();
        if !s.is_empty() {
            for t in &mut self.turns {
                if t.scope().is_none() {
                    t.links.push(TurnLink {
                        kind: "scope".to_string(),
                        to: s.clone(),
                        degree: 0,
                    });
                }
            }
        }
        self
    }

    /// Dominant isolation `scope` of this session if uniform/present.
    #[must_use]
    pub fn scope(&self) -> Option<&str> {
        if let Some(rest) = self.id.strip_prefix("scope:")
            && let Some((sc, _)) = rest.split_once(':')
            && !sc.is_empty()
        {
            return Some(sc);
        }
        self.turns.iter().find_map(Turn::scope)
    }
}

impl Query {
    /// Scope this query strictly to `scope` (`repo-a`, `repo-b`, `team-a`, `user`).
    #[must_use]
    pub fn with_scope(mut self, scope: impl Into<String>) -> Self {
        let s = scope.into();
        let base_date = self
            .date
            .split("\u{1}scope:")
            .next()
            .unwrap_or(&self.date)
            .to_string();
        if s.is_empty() {
            self.date = base_date;
        } else {
            self.date = format!("{base_date}\u{1}scope:{s}");
        }
        self
    }

    /// Active isolation `scope` encoded on this query (empty string when unscoped).
    #[must_use]
    pub fn scope(&self) -> &str {
        if let Some((_, sc)) = self.date.split_once("\u{1}scope:") {
            let trimmed = sc.trim();
            if !trimmed.is_empty() {
                return trimmed;
            }
        }
        extract_inline_scope_tag(&self.text).unwrap_or("")
    }

    pub(in crate::retrieval) fn clean_for_scoped_rank(&self, scope: &str) -> Self {
        let base_date = self
            .date
            .split("\u{1}scope:")
            .next()
            .unwrap_or(&self.date)
            .to_string();
        let date = if scope.is_empty() {
            base_date
        } else {
            format!("{base_date}\u{1}scope:{scope}")
        };
        Self {
            text: self.text.clone(),
            date,
        }
    }
}

pub(super) fn default_top_k() -> usize {
    10
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RankRequest {
    pub sessions: Vec<Session>,
    pub queries: Vec<Query>,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub params: Params,
}

/// Every weapon is individually switchable so ablations are honest and reproducible.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Params {
    pub k1: f32,
    pub b_user: f32,
    pub b_assistant: f32,
    /// Length normalisation on assistant turns when the query attributes content to "you".
    pub b_assistant_attributed: f32,
    pub stem_weight: f32,
    /// Weight of a WordNet expansion term relative to an original query term (1.0).
    pub hypernym_weight: f32,
    pub idf_power: f32,
    pub coverage_floor: f32,
    pub proximity_bonus: f32,
    pub proximity_span: usize,
    pub window: usize,
    /// Share of the max-passage window score in the session score.
    pub window_mix: f32,
    pub assistant_attribution_weight: f32,
    pub user_attribution_weight: f32,
    pub preference_boost: f32,
    pub preference_axis_weight: f32,
    pub recency_boost: f32,
    pub recency_band: f32,
    pub recency_depth: usize,
    pub carry: [f32; 3],
    pub carry_answer: f32,
    pub carry_plain_factor: f32,
    pub answer_boost: f32,
    pub funnel: f32,
    pub dyad: f32,
    pub dyad_partner: f32,
    pub bridge_depth: usize,
    pub date_weight: f32,
    pub enable_stemming: bool,
    pub enable_proximity: bool,
    pub enable_coverage: bool,
    pub enable_roles: bool,
    pub enable_preference: bool,
    pub enable_hypernyms: bool,
    pub enable_recency: bool,
    pub enable_window: bool,
    pub enable_carry: bool,
    pub enable_deictic: bool,
    pub enable_funnel: bool,
    pub enable_dyad: bool,
    pub enable_bridge: bool,
    pub enable_scene: bool,
    pub enable_sniper: bool,
    pub enable_ppr: bool,
    pub enable_submodular: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            k1: 1.2,
            b_user: 0.75,
            b_assistant: 0.75,
            b_assistant_attributed: 0.25,
            stem_weight: 0.70,
            hypernym_weight: 0.5,
            idf_power: 1.5,
            coverage_floor: 0.35,
            proximity_bonus: 0.35,
            proximity_span: 5,
            window: 3,
            window_mix: 0.65,
            assistant_attribution_weight: 1.6,
            user_attribution_weight: 1.5,
            preference_boost: 2.8,
            preference_axis_weight: 1.0,
            recency_boost: 1.30,
            recency_band: 0.70,
            recency_depth: 5,
            carry: [0.65, 0.40, 0.20],
            carry_answer: 0.85,
            carry_plain_factor: 0.5,
            answer_boost: 1.15,
            funnel: 0.65,
            dyad: 0.35,
            dyad_partner: 0.90,
            bridge_depth: 15,
            date_weight: 0.30,
            enable_stemming: true,
            enable_proximity: true,
            enable_coverage: true,
            enable_roles: true,
            enable_preference: true,
            enable_hypernyms: true,
            enable_recency: true,
            enable_window: true,
            enable_carry: true,
            enable_deictic: true,
            enable_funnel: true,
            enable_dyad: true,
            enable_bridge: true,
            enable_scene: true,
            enable_sniper: true,
            enable_ppr: true,
            enable_submodular: true,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, PartialEq, Eq)]
pub struct QueryIntent {
    pub preference: bool,
    pub current_state: bool,
    pub assistant_attribution: bool,
    pub user_attribution: bool,
    pub multi_hop: bool,
    pub inference: bool,
    pub temporal: bool,
    pub sniper_when: bool,
    pub sniper_how_many: bool,
    pub sniper_where: bool,
    pub sniper_why: bool,
    pub is_event_sequence: bool,
    /// The query asks for a task whose answer should obey stored imperative rules, even when those rules share no content words with the question.
    pub task_under_rules: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct RankedItem {
    pub id: String,
    pub session_id: String,
    pub score: f32,
    /// Exact query words that matched this item (the proof of the rank).
    pub matched: Vec<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct PremiseCoverage {
    /// Deterministic premise-coverage verdict (`"COVERED"`, `"PARTIAL_PREMISE"`, or `"ABSTAIN"`).
    pub status: &'static str,
    pub total_groups: usize,
    pub max_episode_groups: usize,
    pub union_groups: usize,
    pub grounded_groups: usize,
    pub grounded_covered: usize,
    /// Open-Circuit Back-EMF (`#855`): true when Kirchhoff current fails to ground on any live sufficient sink (missing final hop or dead-end retracted/superseded chain).
    pub open_circuit: bool,
    /// Exact turn ID of the ungrounded frontier node where current stalled (`#855`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frontier_turn_id: Option<String>,
    /// Uncovered query term groups along the partial chain (`#855`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_query_groups: Vec<String>,
    /// Unresolved WH answer slot type (`"TIME"`, `"NUM"`, `"HUM"`, `"LOC"`, `"CAUSE"`) if any (`#855`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unresolved_slot_type: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RankResult {
    pub intent: QueryIntent,
    pub premise_coverage: PremiseCoverage,
    pub sessions: Vec<RankedItem>,
    pub turns: Vec<RankedItem>,
    /// Stratified governing channel: standing imperative policies that apply to the query without consuming episodic `sessions` or `turns` top-k slots.
    pub standing_rules: Vec<RankedItem>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RankResponse {
    pub engine: &'static str,
    pub sessions_indexed: usize,
    pub turns_indexed: usize,
    pub results: Vec<RankResult>,
}

pub const ENGINE: &str = "stara-total-recall/2 (bm25f+idf^p+coverage+proximity+stem+hypernym+pref-axis+carry+deictic+window+scene+sniper+ppr+submodular+funnel+dyad+recency)";
