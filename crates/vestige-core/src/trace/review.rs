//! Risk-gated write classification and Memory PR data model.

use serde::{Deserialize, Serialize};

use super::WriteSource;

/// Trust floor at or above which contradicting an existing memory triggers review.
pub const HIGH_TRUST_FLOOR: f64 = 0.7;
/// Confidence floor below which batch-imported writes trigger review.
pub const LOW_CONFIDENCE_FLOOR: f64 = 0.5;

const SENSITIVE_NODE_TYPES: &[&str] = &[
    "identity",
    "preference",
    "user_preference",
    "credential",
    "permission",
    "security",
    "constitution",
];

/// Write-gating aggressiveness mode.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReviewMode {
    #[default]
    Fast,
    RiskGated,
    Paranoid,
}

impl ReviewMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::RiskGated => "risk_gated",
            Self::Paranoid => "paranoid",
        }
    }

    pub fn try_from_label(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "fast" => Some(Self::Fast),
            "risk_gated" => Some(Self::RiskGated),
            "paranoid" => Some(Self::Paranoid),
            _ => None,
        }
    }

    pub fn from_label(s: &str) -> Self {
        Self::try_from_label(s).unwrap_or_default()
    }
}

/// Outcome of [`classify_write`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RiskClass {
    AutoCommit,
    Review,
}

impl RiskClass {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::AutoCommit => "auto_commit",
            Self::Review => "review",
        }
    }

    pub fn needs_review(&self) -> bool {
        matches!(self, Self::Review)
    }
}

/// Self-explaining reason a write was flagged for review.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RiskSignal {
    pub code: String,
    pub detail: String,
}

impl RiskSignal {
    fn new(code: &str, detail: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            detail: detail.into(),
        }
    }
}

/// Signals evaluated by [`classify_write`].
#[derive(Debug, Clone, Default)]
pub struct WriteContext {
    pub source: Option<WriteSource>,
    pub node_type: String,
    pub content: String,
    pub tags: Vec<String>,
    pub contradicts_trust: Option<f64>,
    pub supersedes: bool,
    pub forgets: bool,
    pub merges: bool,
    pub protects: bool,
    pub resurrects_decayed: bool,
    pub confidence: Option<f64>,
    pub batch_import: bool,
    pub strong_provenance: bool,
}

/// Classify a write into auto-commit vs. review along with explaining risk signals.
pub fn classify_write(ctx: &WriteContext, mode: ReviewMode) -> (RiskClass, Vec<RiskSignal>) {
    match mode {
        ReviewMode::Fast => (RiskClass::AutoCommit, Vec::new()),
        ReviewMode::Paranoid => {
            let mut signals = collect_signals(ctx);
            if signals.is_empty() {
                signals.push(RiskSignal::new(
                    "paranoid_mode",
                    "Paranoid mode: every write is reviewed before entering memory.",
                ));
            }
            (RiskClass::Review, signals)
        }
        ReviewMode::RiskGated => {
            let signals = collect_signals(ctx);
            let class = if signals.is_empty() {
                RiskClass::AutoCommit
            } else {
                RiskClass::Review
            };
            (class, signals)
        }
    }
}

fn collect_signals(ctx: &WriteContext) -> Vec<RiskSignal> {
    let mut signals = Vec::new();

    if let Some(trust) = ctx.contradicts_trust
        && trust >= HIGH_TRUST_FLOOR
    {
        signals.push(RiskSignal::new(
            "contradicts_high_trust",
            format!("Contradicts an existing high-trust memory (trust {trust:.2} ≥ {HIGH_TRUST_FLOOR:.2})."),
        ));
    }

    for (flag, code, detail) in [
        (
            ctx.supersedes,
            "supersedes_memory",
            "Supersedes / replaces an existing memory.",
        ),
        (
            ctx.forgets,
            "forgets_memory",
            "Forgets / suppresses an existing memory.",
        ),
        (
            ctx.merges,
            "merges_memory",
            "Merges existing memories into one.",
        ),
        (
            ctx.protects,
            "protects_memory",
            "Protects / pins a memory against decay and forgetting.",
        ),
    ] {
        if flag {
            signals.push(RiskSignal::new(code, detail));
        }
    }

    let node_type_lc = ctx.node_type.to_ascii_lowercase();
    if SENSITIVE_NODE_TYPES.contains(&node_type_lc.as_str()) {
        signals.push(RiskSignal::new(
            "sensitive_node_type",
            format!("Writes a sensitive node type: `{node_type_lc}`."),
        ));
    }
    if let Some(reason) = sensitive_topic_reason(&ctx.content, &ctx.tags) {
        signals.push(RiskSignal::new("sensitive_topic", reason));
    }

    if matches!(ctx.source, Some(WriteSource::Dream)) {
        signals.push(RiskSignal::new(
            "dream_consolidation",
            "Proposed by dream consolidation — a machine-generated change to memory.",
        ));
    }
    if ctx.resurrects_decayed {
        signals.push(RiskSignal::new(
            "resurrects_decayed",
            "Resurrects a memory that had decayed below the retention threshold.",
        ));
    }
    if ctx.batch_import {
        match ctx.confidence {
            Some(conf) if conf < LOW_CONFIDENCE_FLOOR => signals.push(RiskSignal::new(
                "low_confidence_batch",
                format!(
                    "Low-confidence batch import (confidence {conf:.2} < {LOW_CONFIDENCE_FLOOR:.2})."
                ),
            )),
            None => signals.push(RiskSignal::new(
                "unscored_batch",
                "Batch import with no confidence score.",
            )),
            Some(_) => {}
        }
    }
    if matches!(ctx.source, Some(WriteSource::Connector)) && !ctx.strong_provenance {
        signals.push(RiskSignal::new(
            "weak_provenance_connector",
            "External connector write without strong provenance (unverified source envelope).",
        ));
    }

    signals
}

fn sensitive_topic_reason(content: &str, tags: &[String]) -> Option<String> {
    if let Some(tag) = tags
        .iter()
        .map(|t| t.trim().to_ascii_lowercase())
        .find(|t| SENSITIVE_NODE_TYPES.contains(&t.as_str()))
    {
        return Some(format!("Tagged with a sensitive type: {tag}."));
    }
    (!crate::security::scan_secrets(content).is_empty())
        .then(|| "Carries a credential-shaped value.".to_string())
}

/// Kind of change represented by a [`MemoryPr`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPrKind {
    NewFact,
    StrengthenedFact,
    ContradictionDetected,
    MemorySuperseded,
    EdgeAdded,
    NodeDecayed,
    DreamConsolidation,
}

impl MemoryPrKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::NewFact => "new_fact",
            Self::StrengthenedFact => "strengthened_fact",
            Self::ContradictionDetected => "contradiction_detected",
            Self::MemorySuperseded => "memory_superseded",
            Self::EdgeAdded => "edge_added",
            Self::NodeDecayed => "node_decayed",
            Self::DreamConsolidation => "dream_consolidation",
        }
    }

    pub fn from_label(s: &str) -> Option<Self> {
        match s {
            "new_fact" => Some(Self::NewFact),
            "strengthened_fact" => Some(Self::StrengthenedFact),
            "contradiction_detected" => Some(Self::ContradictionDetected),
            "memory_superseded" => Some(Self::MemorySuperseded),
            "edge_added" => Some(Self::EdgeAdded),
            "node_decayed" => Some(Self::NodeDecayed),
            "dream_consolidation" => Some(Self::DreamConsolidation),
            _ => None,
        }
    }
}

/// Review status of a [`MemoryPr`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPrStatus {
    #[default]
    Pending,
    Promoted,
    Merged,
    Superseded,
    Quarantined,
    Forgotten,
}

impl MemoryPrStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Promoted => "promoted",
            Self::Merged => "merged",
            Self::Superseded => "superseded",
            Self::Quarantined => "quarantined",
            Self::Forgotten => "forgotten",
        }
    }
}

/// Reviewer actions on a [`MemoryPr`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPrAction {
    Promote,
    Merge,
    Supersede,
    Quarantine,
    Forget,
    AskAgentWhy,
}

impl MemoryPrAction {
    pub fn from_label(s: &str) -> Option<Self> {
        match s {
            "promote" => Some(Self::Promote),
            "merge" => Some(Self::Merge),
            "supersede" => Some(Self::Supersede),
            "quarantine" => Some(Self::Quarantine),
            "forget" => Some(Self::Forget),
            "ask_agent_why" | "ask-agent-why" | "why" => Some(Self::AskAgentWhy),
            _ => None,
        }
    }

    pub fn resulting_status(&self) -> Option<MemoryPrStatus> {
        match self {
            Self::Promote => Some(MemoryPrStatus::Promoted),
            Self::Merge => Some(MemoryPrStatus::Merged),
            Self::Supersede => Some(MemoryPrStatus::Superseded),
            Self::Quarantine => Some(MemoryPrStatus::Quarantined),
            Self::Forget => Some(MemoryPrStatus::Forgotten),
            Self::AskAgentWhy => None,
        }
    }

    pub fn releases_memory(&self) -> bool {
        matches!(self, Self::Promote | Self::Merge | Self::Supersede)
    }
}

/// Persisted reviewable Memory PR record.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MemoryPr {
    pub id: String,
    pub kind: MemoryPrKind,
    pub status: MemoryPrStatus,
    pub title: String,
    pub diff: serde_json::Value,
    pub signals: Vec<RiskSignal>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subject_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    pub created_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decided_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision: Option<MemoryPrAction>,
}
