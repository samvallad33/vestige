//! Pluggable public provider boundaries for external guard and rerank extensions.

use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};

/// Fixed-point unit `1.0` in `Q16.16` confidence representation.
pub const CONFIDENCE_Q16_ONE: u32 = 65_536;

/// Six-tier authority classification for tool-call and prompt governance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GuardAuthority {
    Owner,
    Operator,
    Workspace,
    #[default]
    Agent,
    Subagent,
    UntrustedExternal,
}

impl GuardAuthority {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Owner => "owner",
            Self::Operator => "operator",
            Self::Workspace => "workspace",
            Self::Agent => "agent",
            Self::Subagent => "subagent",
            Self::UntrustedExternal => "untrusted_external",
        }
    }
}

/// Action verdict returned by a [`SeedGuardProvider`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardDecision {
    Allow,
    Ask,
    Deny,
}

impl GuardDecision {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Ask => "ask",
            Self::Deny => "deny",
        }
    }
}

/// Structured evaluation input passed to a [`SeedGuardProvider`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct GuardEvalRequest {
    pub event: String,
    pub runtime: String,
    pub tool_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_path: Option<String>,
    #[serde(default)]
    pub payload_json: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default)]
    pub authority: GuardAuthority,
    #[serde(default)]
    pub session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deterministic_rule_hit: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub completed_tools: Vec<String>,
    #[serde(default)]
    pub parse_error: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub passport_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
}

/// Structured verdict returned by a [`SeedGuardProvider`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuardEvalVerdict {
    pub decision: GuardDecision,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owasp_asi: Option<String>,
    pub confidence_q16: u32,
    pub escalate_to_reasoner: bool,
    pub reason: String,
    pub provider_id: String,
    pub latency_us: u64,
}

impl GuardEvalVerdict {
    pub fn allow(provider_id: impl Into<String>, latency_us: u64) -> Self {
        Self {
            decision: GuardDecision::Allow,
            rule_id: None,
            owasp_asi: None,
            confidence_q16: CONFIDENCE_Q16_ONE,
            escalate_to_reasoner: false,
            reason: String::new(),
            provider_id: provider_id.into(),
            latency_us,
        }
    }

    pub fn deny(
        provider_id: impl Into<String>,
        rule_id: impl Into<String>,
        owasp_asi: Option<String>,
        reason: impl Into<String>,
        latency_us: u64,
    ) -> Self {
        Self {
            decision: GuardDecision::Deny,
            rule_id: Some(rule_id.into()),
            owasp_asi,
            confidence_q16: CONFIDENCE_Q16_ONE,
            escalate_to_reasoner: false,
            reason: reason.into(),
            provider_id: provider_id.into(),
            latency_us,
        }
    }
}

/// Pluggable security guard evaluation trait for tool calls, prompts, and stop gates.
pub trait SeedGuardProvider: Send + Sync {
    fn provider_id(&self) -> &str;
    fn evaluate(&self, req: &GuardEvalRequest) -> GuardEvalVerdict;
    fn supports_deep_reasoning(&self) -> bool {
        false
    }
}

/// Default open-core guard provider: purely deterministic, zero LLM, zero network.
#[derive(Debug, Default, Clone, Copy)]
pub struct DeterministicRuleGuardProvider;

impl SeedGuardProvider for DeterministicRuleGuardProvider {
    fn provider_id(&self) -> &'static str {
        "vestige-deterministic-rules"
    }

    fn evaluate(&self, req: &GuardEvalRequest) -> GuardEvalVerdict {
        match req.deterministic_rule_hit.as_deref() {
            Some(rule) => GuardEvalVerdict::deny(
                self.provider_id(),
                rule,
                None,
                format!("Blocked by deterministic rule {rule}."),
                0,
            ),
            None => GuardEvalVerdict::allow(self.provider_id(), 0),
        }
    }
}

/// Candidate item supplied to a [`RerankProvider`] after first-stage deterministic retrieval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankCandidate {
    pub id: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
    pub base_score: f64,
    pub base_rank: usize,
}

/// Structured reranking request passed to a [`RerankProvider`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankRequest {
    pub query: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_date: Option<String>,
    pub candidates: Vec<RerankCandidate>,
    pub top_k: usize,
    pub lock_slot0: bool,
}

/// Scored candidate returned by a [`RerankProvider`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankScore {
    pub id: String,
    pub score_q16: i64,
    pub calibrated_score: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rationale: Option<String>,
}

/// Reranked slate returned by a [`RerankProvider`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankResponse {
    pub ranked: Vec<RerankScore>,
    pub provider_id: String,
    pub latency_us: u64,
    pub used_reasoning: bool,
}

/// Pluggable post-retrieval reranking trait.
pub trait RerankProvider: Send + Sync {
    fn provider_id(&self) -> &str;
    fn rerank(&self, req: &RerankRequest) -> RerankResponse;
}

/// Default open-core rerank provider: strict identity pass-through (`0 µs`, zero vectors, zero LLMs).
#[derive(Debug, Default, Clone, Copy)]
pub struct IdentityRerankProvider;

#[allow(
    clippy::cast_possible_truncation,
    reason = "base_score is clamped to +-1e12 before Q16.16 conversion so result fits in i64"
)]
fn score_to_q16(base_score: f64) -> i64 {
    (base_score.clamp(-1e12, 1e12) * 65_536.0).round() as i64
}

impl RerankProvider for IdentityRerankProvider {
    fn provider_id(&self) -> &'static str {
        "vestige-total-recall-identity"
    }

    fn rerank(&self, req: &RerankRequest) -> RerankResponse {
        let limit = if req.top_k == 0 {
            req.candidates.len()
        } else {
            req.top_k.min(req.candidates.len())
        };
        let ranked = req
            .candidates
            .iter()
            .take(limit)
            .map(|c| RerankScore {
                id: c.id.clone(),
                score_q16: score_to_q16(c.base_score),
                calibrated_score: c.base_score,
                rationale: None,
            })
            .collect();
        RerankResponse {
            ranked,
            provider_id: self.provider_id().to_string(),
            latency_us: 0,
            used_reasoning: false,
        }
    }
}

/// Ensure `base_rank == 0` stays at index `0` of `resp.ranked` when `req.lock_slot0` is set.
pub fn enforce_slot0_lock(req: &RerankRequest, resp: &mut RerankResponse) {
    if !req.lock_slot0 {
        return;
    }
    let Some(slot0) = req.candidates.iter().find(|c| c.base_rank == 0) else {
        return;
    };
    if let Some(pos) = resp.ranked.iter().position(|r| r.id == slot0.id) {
        if pos > 0 {
            let item = resp.ranked.remove(pos);
            resp.ranked.insert(0, item);
        }
    } else {
        resp.ranked.insert(
            0,
            RerankScore {
                id: slot0.id.clone(),
                score_q16: score_to_q16(slot0.base_score),
                calibrated_score: slot0.base_score,
                rationale: None,
            },
        );
        if req.top_k > 0 && resp.ranked.len() > req.top_k {
            resp.ranked.truncate(req.top_k);
        }
    }
}

static SEED_GUARD_PROVIDER: OnceLock<Arc<dyn SeedGuardProvider>> = OnceLock::new();
static RERANK_PROVIDER: OnceLock<Arc<dyn RerankProvider>> = OnceLock::new();

/// Register a process-wide [`SeedGuardProvider`] once at startup.
pub fn install_seed_guard_provider(
    provider: Arc<dyn SeedGuardProvider>,
) -> Result<(), Arc<dyn SeedGuardProvider>> {
    SEED_GUARD_PROVIDER.set(provider)
}

/// Return the active [`SeedGuardProvider`], defaulting to [`DeterministicRuleGuardProvider`].
pub fn active_seed_guard_provider() -> Arc<dyn SeedGuardProvider> {
    SEED_GUARD_PROVIDER
        .get()
        .cloned()
        .unwrap_or_else(|| Arc::new(DeterministicRuleGuardProvider))
}

/// Register a process-wide [`RerankProvider`] once at startup.
pub fn install_rerank_provider(
    provider: Arc<dyn RerankProvider>,
) -> Result<(), Arc<dyn RerankProvider>> {
    RERANK_PROVIDER.set(provider)
}

/// Return the active [`RerankProvider`], defaulting to [`IdentityRerankProvider`].
pub fn active_rerank_provider() -> Arc<dyn RerankProvider> {
    RERANK_PROVIDER
        .get()
        .cloned()
        .unwrap_or_else(|| Arc::new(IdentityRerankProvider))
}
