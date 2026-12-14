//! Core cognitive memory types: nodes, scopes, systems, graph edges, stats, and search results.

mod node;
mod strength;
mod temporal;

pub use node::{IngestInput, KnowledgeNode, NodeType, RecallInput, SearchMode, SourceEnvelope};
pub use strength::{DualStrength, StrengthDecay};
pub use temporal::{TemporalRange, TemporalValidity};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Persistence and sharing scope for a memory.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, Default)]
#[serde(rename_all = "lowercase")]
pub enum MemoryScope {
    Session,
    #[default]
    User,
    Agent,
}

impl std::fmt::Display for MemoryScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Session => "session",
            Self::User => "user",
            Self::Agent => "agent",
        })
    }
}

impl std::str::FromStr for MemoryScope {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "session" => Ok(Self::Session),
            "user" => Ok(Self::User),
            "agent" => Ok(Self::Agent),
            _ => Err(format!("Unknown scope: {s}")),
        }
    }
}

/// Tulving memory system classification.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, Default)]
#[serde(rename_all = "lowercase")]
pub enum MemorySystem {
    Episodic,
    #[default]
    Semantic,
    Procedural,
}

impl std::fmt::Display for MemorySystem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Episodic => "episodic",
            Self::Semantic => "semantic",
            Self::Procedural => "procedural",
        })
    }
}

impl std::str::FromStr for MemorySystem {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "episodic" => Ok(Self::Episodic),
            "semantic" => Ok(Self::Semantic),
            "procedural" => Ok(Self::Procedural),
            _ => Err(format!("Unknown memory system: {s}")),
        }
    }
}

/// Relationship type between knowledge nodes.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum EdgeType {
    Semantic,
    Temporal,
    Causal,
    Derived,
    Contradiction,
    Refinement,
    PartOf,
    Custom,
}

impl std::fmt::Display for EdgeType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Semantic => "semantic",
            Self::Temporal => "temporal",
            Self::Causal => "causal",
            Self::Derived => "derived",
            Self::Contradiction => "contradiction",
            Self::Refinement => "refinement",
            Self::PartOf => "part_of",
            Self::Custom => "custom",
        })
    }
}

impl std::str::FromStr for EdgeType {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "semantic" => Ok(Self::Semantic),
            "temporal" => Ok(Self::Temporal),
            "causal" => Ok(Self::Causal),
            "derived" => Ok(Self::Derived),
            "contradiction" => Ok(Self::Contradiction),
            "refinement" => Ok(Self::Refinement),
            "part_of" | "partof" => Ok(Self::PartOf),
            "custom" => Ok(Self::Custom),
            _ => Err(format!("Unknown edge type: {s}")),
        }
    }
}

/// Directed edge in the knowledge graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KnowledgeEdge {
    pub id: String,
    pub source_id: String,
    pub target_id: String,
    pub edge_type: EdgeType,
    pub weight: f32,
    pub valid_from: Option<DateTime<Utc>>,
    pub valid_until: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
    pub created_by: Option<String>,
    pub confidence: f32,
    pub metadata: Option<String>,
}

impl KnowledgeEdge {
    pub fn new(source_id: String, target_id: String, edge_type: EdgeType) -> Self {
        let now = Utc::now();
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            source_id,
            target_id,
            edge_type,
            weight: 1.0,
            valid_from: Some(now),
            valid_until: None,
            created_at: now,
            created_by: None,
            confidence: 1.0,
            metadata: None,
        }
    }

    pub fn is_valid(&self) -> bool {
        self.was_valid_at(Utc::now())
    }

    pub fn was_valid_at(&self, time: DateTime<Utc>) -> bool {
        self.valid_from.is_none_or(|from| time >= from)
            && self.valid_until.is_none_or(|until| time < until)
    }
}

/// Aggregate statistics about the memory store.
#[non_exhaustive]
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryStats {
    pub total_nodes: i64,
    pub nodes_due_for_review: i64,
    pub average_retention: f64,
    pub average_storage_strength: f64,
    pub average_retrieval_strength: f64,
    pub oldest_memory: Option<DateTime<Utc>>,
    pub newest_memory: Option<DateTime<Utc>>,
    pub nodes_with_embeddings: i64,
    pub nodes_with_active_embeddings: i64,
    pub nodes_with_mismatched_embeddings: i64,
    pub embedding_model: Option<String>,
    pub active_embedding_model: Option<String>,
}

/// Introspected table shape: name, row count, and declaration-ordered columns.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TableIntrospection {
    pub name: String,
    pub rows: i64,
    pub columns: Vec<String>,
}

/// Snapshot of schema version and user-data table layout.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct SchemaIntrospection {
    pub schema_version: u32,
    pub schema_version_applied_at: Option<DateTime<Utc>>,
    pub tables: Vec<TableIntrospection>,
    pub embedding_null_count: i64,
    pub active_embedding_model: Option<String>,
    pub active_embedding_dimensions: Option<u32>,
}

/// Result of a sleep-inspired memory consolidation run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConsolidationResult {
    pub nodes_processed: i64,
    pub nodes_promoted: i64,
    pub nodes_pruned: i64,
    pub decay_applied: i64,
    pub duration_ms: i64,
    pub embeddings_generated: i64,
    pub duplicates_merged: i64,
    pub neighbors_reinforced: i64,
    pub activations_computed: i64,
    pub w20_optimized: Option<f64>,
    pub backfilled_causes: i64,
}

/// Search result with keyword, semantic, and fused scores.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchResult {
    pub node: KnowledgeNode,
    pub keyword_score: Option<f32>,
    pub semantic_score: Option<f32>,
    pub combined_score: f32,
    pub match_type: MatchType,
}

/// Modality by which a [`SearchResult`] matched.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum MatchType {
    Keyword,
    Semantic,
    Both,
}
