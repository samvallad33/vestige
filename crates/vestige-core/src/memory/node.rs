//! Knowledge node, external source envelope, and ingest/recall input schemas.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Knowledge node classification.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum NodeType {
    #[default]
    Fact,
    Concept,
    Procedure,
    Event,
    Relationship,
    Quote,
    Code,
    Question,
    Insight,
}

impl NodeType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Fact => "fact",
            Self::Concept => "concept",
            Self::Procedure => "procedure",
            Self::Event => "event",
            Self::Relationship => "relationship",
            Self::Quote => "quote",
            Self::Code => "code",
            Self::Question => "question",
            Self::Insight => "insight",
        }
    }

    pub fn parse_name(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "concept" => Self::Concept,
            "procedure" => Self::Procedure,
            "event" => Self::Event,
            "relationship" => Self::Relationship,
            "quote" => Self::Quote,
            "code" => Self::Code,
            "question" => Self::Question,
            "insight" => Self::Insight,
            _ => Self::Fact,
        }
    }
}

impl std::fmt::Display for NodeType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured provenance for memories mirroring records in an external system of record.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceEnvelope {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_system: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_updated_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synced_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_project: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_author: Option<String>,
}

impl SourceEnvelope {
    pub fn has_key(&self) -> bool {
        self.source_system.is_some() && self.source_id.is_some()
    }

    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// Fundamental knowledge node in the memory graph.
#[non_exhaustive]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KnowledgeNode {
    pub id: String,
    pub content: String,
    pub node_type: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub last_accessed: DateTime<Utc>,
    pub stability: f64,
    pub difficulty: f64,
    pub reps: i32,
    pub lapses: i32,
    pub storage_strength: f64,
    pub retrieval_strength: f64,
    pub retention_strength: f64,
    pub sentiment_score: f64,
    pub sentiment_magnitude: f64,
    pub next_review: Option<DateTime<Utc>>,
    pub source: Option<String>,
    pub tags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_until: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub utility_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub times_retrieved: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub times_useful: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emotional_valence: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flashbulb: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temporal_level: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub has_embedding: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_model: Option<String>,
    #[serde(default)]
    pub suppression_count: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suppressed_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_envelope: Option<SourceEnvelope>,
}

impl Default for KnowledgeNode {
    fn default() -> Self {
        let now = Utc::now();
        Self {
            id: String::new(),
            content: String::new(),
            node_type: "fact".to_string(),
            created_at: now,
            updated_at: now,
            last_accessed: now,
            stability: 2.5,
            difficulty: 5.0,
            reps: 0,
            lapses: 0,
            storage_strength: 1.0,
            retrieval_strength: 1.0,
            retention_strength: 1.0,
            sentiment_score: 0.0,
            sentiment_magnitude: 0.0,
            next_review: None,
            source: None,
            tags: vec![],
            valid_from: None,
            valid_until: None,
            utility_score: None,
            times_retrieved: None,
            times_useful: None,
            emotional_valence: None,
            flashbulb: None,
            temporal_level: None,
            has_embedding: None,
            embedding_model: None,
            suppression_count: 0,
            suppressed_at: None,
            source_envelope: None,
        }
    }
}

impl KnowledgeNode {
    pub fn new(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            ..Default::default()
        }
    }

    pub fn is_valid_at(&self, time: DateTime<Utc>) -> bool {
        self.valid_from.is_none_or(|t| time >= t) && self.valid_until.is_none_or(|t| time <= t)
    }

    pub fn is_currently_valid(&self) -> bool {
        self.is_valid_at(Utc::now())
    }

    pub fn is_due(&self) -> bool {
        self.next_review.is_none_or(|t| t <= Utc::now())
    }

    pub fn get_node_type(&self) -> NodeType {
        NodeType::parse_name(&self.node_type)
    }
}

/// Input payload for creating a memory node.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct IngestInput {
    pub content: String,
    pub node_type: String,
    pub source: Option<String>,
    #[serde(default)]
    pub sentiment_score: f64,
    #[serde(default)]
    pub sentiment_magnitude: f64,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<DateTime<Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_until: Option<DateTime<Utc>>,
    #[serde(skip)]
    pub validity_inferred: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_envelope: Option<SourceEnvelope>,
}

impl Default for IngestInput {
    fn default() -> Self {
        Self {
            content: String::new(),
            node_type: "fact".to_string(),
            source: None,
            sentiment_score: 0.0,
            sentiment_magnitude: 0.0,
            tags: vec![],
            valid_from: None,
            valid_until: None,
            validity_inferred: false,
            source_envelope: None,
        }
    }
}

/// Search mode for recall queries.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum SearchMode {
    Keyword,
    Semantic,
    #[default]
    Hybrid,
}

/// Input payload for recalling memories.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RecallInput {
    pub query: String,
    pub limit: i32,
    #[serde(default)]
    pub min_retention: f64,
    #[serde(default)]
    pub search_mode: SearchMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub valid_at: Option<DateTime<Utc>>,
}

impl Default for RecallInput {
    fn default() -> Self {
        Self {
            query: String::new(),
            limit: 10,
            min_retention: 0.0,
            search_mode: SearchMode::Hybrid,
            valid_at: None,
        }
    }
}
