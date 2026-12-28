use super::{DateTime, Deserialize, HashMap, Serialize, StorageError, Utc, Uuid};

#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum MemoryStoreError {
    #[error("not found: {0}")]
    NotFound(String),
    #[error("backend error: {0}")]
    Backend(String),
    #[error(
        "embedding model mismatch: store registered {registered_name} (dim {registered_dim},          hash {registered_hash}), embedder is {actual_name} (dim {actual_dim}, hash {actual_hash})"
    )]
    ModelMismatch {
        registered_name: String,
        registered_dim: usize,
        registered_hash: String,
        actual_name: String,
        actual_dim: usize,
        actual_hash: String,
    },
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("initialization error: {0}")]
    Init(String),
    #[error("{0}")]
    Refused(String),
    #[error("probable credential rejected: {0}")]
    SecretDetected(String),
}

impl From<StorageError> for MemoryStoreError {
    fn from(e: StorageError) -> Self {
        match e {
            StorageError::NotFound(s) => Self::NotFound(s),
            StorageError::Database(s) => Self::Backend(s),
            StorageError::Io(err) => Self::Backend(err.to_string()),
            StorageError::InvalidTimestamp(s) => Self::Backend(format!("invalid timestamp: {s}")),
            StorageError::InvalidScope(s) => Self::InvalidInput(s),
            StorageError::InvalidEdge(s) => Self::InvalidInput(format!("invalid typed edge: {s}")),
            StorageError::InvalidEmbeddingProfile(s) => {
                Self::InvalidInput(format!("invalid embedding profile: {s}"))
            }
            StorageError::Init(s) => Self::Init(s),
            StorageError::Refused(s) => Self::Refused(s),
            StorageError::V3StoreNeedsMigration {
                path,
                schema_version,
                hint,
            } => Self::Init(format!(
                "v3 SQLite store at {path} (schema version {schema_version}) needs migration: {hint}"
            )),
            StorageError::SecretDetected { kinds } => Self::SecretDetected(kinds.join(", ")),
        }
    }
}

pub type MemoryStoreResult<T> = std::result::Result<T, MemoryStoreError>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub id: Uuid,
    pub domains: Vec<String>,
    pub domain_scores: HashMap<String, f64>,
    pub content: String,
    pub node_type: String,
    pub tags: Vec<String>,
    pub embedding: Option<Vec<f32>>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub metadata: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulingState {
    pub memory_id: Uuid,
    pub stability: f64,
    pub difficulty: f64,
    pub retrievability: f64,
    pub last_review: Option<DateTime<Utc>>,
    pub next_review: Option<DateTime<Utc>>,
    pub reps: u32,
    pub lapses: u32,
}

#[derive(Debug, Clone, Default)]
pub struct SearchQuery {
    pub domains: Option<Vec<String>>,
    pub text: Option<String>,
    pub embedding: Option<Vec<f32>>,
    pub tags: Option<Vec<String>>,
    pub node_types: Option<Vec<String>>,
    pub limit: usize,
    pub min_retrievability: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub record: MemoryRecord,
    pub score: f64,
    pub fts_score: Option<f64>,
    pub vector_score: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryEdge {
    pub source_id: Uuid,
    pub target_id: Uuid,
    pub edge_type: String,
    pub weight: f64,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Domain {
    pub id: String,
    pub label: String,
    pub centroid: Vec<f32>,
    pub top_terms: Vec<String>,
    pub memory_count: usize,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone)]
pub struct ClassificationResult {
    pub scores: HashMap<String, f64>,
    pub domains: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct StoreStats {
    pub total_memories: usize,
    pub memories_with_embeddings: usize,
    pub total_edges: usize,
    pub total_domains: usize,
    pub registered_model_name: Option<String>,
    pub registered_model_dim: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum HealthStatus {
    Healthy,
    Degraded { reason: String },
    Unavailable { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSignature {
    pub name: String,
    pub dimension: usize,
    pub hash: String,
}
