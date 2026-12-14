//! Source connector trait and complete 8-family store catalog (#775).

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The eight universal protocol families in Wave 14N.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ConnectorFamily {
    /// Family A: Postgres wire (pgvector, pgvectorscale, Supabase, Neon, AlloyDB, etc.)
    PostgresWire,
    /// Family B: Other SQL (Oracle 23ai, MariaDB, TiDB, ClickHouse, DuckDB VSS, sqlite-vec, Snowflake, etc.)
    SqlVector,
    /// Family C: Lucene & Search APIs (Elasticsearch, OpenSearch, Solr, Vespa, Typesense, Meilisearch, etc.)
    SearchEngine,
    /// Family D: Redis protocol (Redis Stack, RediSearch, Valkey Search, Upstash Vector, Dragonfly, etc.)
    RedisProtocol,
    /// Family E: Native Vector DBs (Pinecone, Weaviate, Qdrant, Milvus, Zilliz, Chroma, LanceDB, Turbopuffer, etc.)
    NativeVectorDb,
    /// Family F: Document & Graph DBs (MongoDB Atlas, Cosmos DB, Cassandra 5, Neo4j, Memgraph, FalkorDB, SurrealDB)
    DocGraphDb,
    /// Family G: Agent Memory Layers (Mem0, Zep, Graphiti, Letta, Cognee, LangGraph, LlamaIndex, CrewAI, CLAUDE.md, AGENTS.md)
    AgentMemoryLayer,
    /// Family H: Streaming Files & Index Formats (JSONL, NDJSON, CSV, Parquet, Arrow IPC, SQLite, FAISS/hnswlib/Annoy + docstore)
    FileAndIndex,
}

impl ConnectorFamily {
    pub const fn code(&self) -> &'static str {
        match self {
            Self::PostgresWire => "A:postgres-wire",
            Self::SqlVector => "B:sql-vector",
            Self::SearchEngine => "C:search-engine",
            Self::RedisProtocol => "D:redis-protocol",
            Self::NativeVectorDb => "E:native-vector-db",
            Self::DocGraphDb => "F:doc-graph-db",
            Self::AgentMemoryLayer => "G:agent-memory-layer",
            Self::FileAndIndex => "H:file-and-index",
        }
    }
}

/// Metadata entry for `vestige import --list-sources`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreCatalogEntry {
    pub slug: &'static str,
    pub display_name: &'static str,
    pub family: ConnectorFamily,
    pub driver: &'static str,
}

const fn entry(
    slug: &'static str,
    display_name: &'static str,
    family: ConnectorFamily,
    driver: &'static str,
) -> StoreCatalogEntry {
    StoreCatalogEntry {
        slug,
        display_name,
        family,
        driver,
    }
}

const fn pg(slug: &'static str, display_name: &'static str) -> StoreCatalogEntry {
    entry(
        slug,
        display_name,
        ConnectorFamily::PostgresWire,
        "postgres-readonly-sql",
    )
}
const fn sql(slug: &'static str, display_name: &'static str) -> StoreCatalogEntry {
    entry(
        slug,
        display_name,
        ConnectorFamily::SqlVector,
        "sql-readonly-cursor",
    )
}
const fn search(slug: &'static str, display_name: &'static str) -> StoreCatalogEntry {
    entry(
        slug,
        display_name,
        ConnectorFamily::SearchEngine,
        "pit-scroll-reader",
    )
}
const fn redis(slug: &'static str, display_name: &'static str) -> StoreCatalogEntry {
    entry(
        slug,
        display_name,
        ConnectorFamily::RedisProtocol,
        "redis-scan-ft",
    )
}
const fn vec_db(slug: &'static str, display_name: &'static str) -> StoreCatalogEntry {
    entry(
        slug,
        display_name,
        ConnectorFamily::NativeVectorDb,
        "paged-vector-rest",
    )
}
const fn doc_graph(slug: &'static str, display_name: &'static str) -> StoreCatalogEntry {
    entry(
        slug,
        display_name,
        ConnectorFamily::DocGraphDb,
        "doc-graph-cursor",
    )
}
const fn agent_exp(slug: &'static str, display_name: &'static str) -> StoreCatalogEntry {
    entry(
        slug,
        display_name,
        ConnectorFamily::AgentMemoryLayer,
        "agent-memory-export",
    )
}
const fn agent_files(slug: &'static str, display_name: &'static str) -> StoreCatalogEntry {
    entry(
        slug,
        display_name,
        ConnectorFamily::AgentMemoryLayer,
        "agent-memory-files",
    )
}
const fn sidecar_idx(slug: &'static str, display_name: &'static str) -> StoreCatalogEntry {
    entry(
        slug,
        display_name,
        ConnectorFamily::FileAndIndex,
        "index-sidecar-reader",
    )
}
const fn stream_file(slug: &'static str, display_name: &'static str) -> StoreCatalogEntry {
    entry(
        slug,
        display_name,
        ConnectorFamily::FileAndIndex,
        "streaming-file-reader",
    )
}

/// Complete Wave 14N catalog covering all 8 protocol families.
// hardcode-scan: protocol (Wave 14N external database connector catalog)
pub const STORE_CATALOG: &[StoreCatalogEntry] = &[
    // Family A: Postgres wire
    pg("pgvector", "pgvector"),
    pg("pgvectorscale", "pgvectorscale (Timescale)"),
    pg("vectorchord", "VectorChord / pgvecto.rs"),
    pg("lantern", "Lantern"),
    pg("supabase-vector", "Supabase Vector"),
    pg("neon", "Neon PostgreSQL"),
    pg("aurora-pg", "Amazon Aurora / RDS PostgreSQL"),
    pg("alloydb", "Google AlloyDB"),
    pg("cloudsql-pg", "Cloud SQL for PostgreSQL"),
    pg("azure-pg", "Azure Database for PostgreSQL"),
    pg("yugabytedb", "YugabyteDB"),
    pg("cockroachdb", "CockroachDB Vector"),
    pg("paradedb", "ParadeDB"),
    // Family B: Other SQL
    sql("oracle-23ai", "Oracle Database 23ai AI Vector Search"),
    sql("mariadb-vector", "MariaDB Vector"),
    sql("mysql-heatwave", "MySQL HeatWave"),
    sql("tidb-vector", "TiDB Vector"),
    sql("singlestore", "SingleStore"),
    sql("clickhouse", "ClickHouse"),
    sql("duckdb-vss", "DuckDB VSS"),
    sql("sqlite-vec", "SQLite sqlite-vec / sqlite-vss"),
    sql("turso", "libSQL / Turso"),
    sql("doris", "Apache Doris"),
    sql("starrocks", "StarRocks"),
    sql("snowflake-cortex", "Snowflake VECTOR / Cortex Search"),
    sql("databricks-mosaic", "Databricks Mosaic AI Vector Search"),
    sql("bigquery-vector", "BigQuery Vector Search"),
    sql("spanner", "Google Spanner"),
    sql("teradata", "Teradata"),
    // Family C: Lucene & Search Engine APIs
    search("elasticsearch", "Elasticsearch"),
    search("opensearch", "OpenSearch / Amazon OpenSearch"),
    search("solr", "Apache Solr"),
    search("vespa", "Vespa"),
    search("typesense", "Typesense"),
    search("meilisearch", "Meilisearch"),
    search("manticore", "Manticore Search"),
    search("azure-ai-search", "Azure AI Search"),
    search("marqo", "Marqo"),
    // Family D: Redis protocol
    redis("redis-stack", "Redis Stack / RediSearch / Redis Cloud"),
    redis("valkey-search", "Valkey Search"),
    redis("memorydb", "Amazon MemoryDB"),
    redis("upstash-vector", "Upstash Vector"),
    redis("dragonfly", "Dragonfly"),
    // Family E: Native Vector DBs
    vec_db("pinecone", "Pinecone (Serverless & Pod)"),
    vec_db("weaviate", "Weaviate"),
    vec_db("qdrant", "Qdrant"),
    vec_db("milvus", "Milvus / Zilliz Cloud"),
    vec_db("chroma", "Chroma / Chroma Cloud"),
    vec_db("lancedb", "LanceDB / LanceDB Cloud"),
    vec_db("turbopuffer", "Turbopuffer"),
    vec_db("vald", "Vald"),
    vec_db("vearch", "Vearch"),
    vec_db("deeplake", "Deep Lake (Activeloop)"),
    vec_db("vectara", "Vectara"),
    vec_db("epsilla", "Epsilla"),
    vec_db("myscale", "MyScale"),
    vec_db("astra-db", "Astra DB (DataStax)"),
    vec_db("kdb-ai", "KDB.AI"),
    vec_db("infinity", "Infinity (InfiniFlow)"),
    vec_db("aerospike-vector", "Aerospike Vector Search"),
    vec_db("vertex-vector", "Google Vertex AI Vector Search"),
    vec_db("s3-vectors", "Amazon S3 Vectors"),
    vec_db("bedrock-kb", "Amazon Bedrock Knowledge Bases"),
    vec_db("kendra", "Amazon Kendra"),
    vec_db("openai-vector-store", "OpenAI Vector Stores (File Search)"),
    // Family F: Document & Graph DBs
    doc_graph("mongodb-atlas", "MongoDB Atlas Vector Search"),
    doc_graph("cosmos-db", "Azure Cosmos DB (NoSQL & vCore)"),
    doc_graph("documentdb", "Amazon DocumentDB"),
    doc_graph("couchbase", "Couchbase"),
    doc_graph("firestore-vector", "Firestore Vector Search"),
    doc_graph("cassandra-sai", "Apache Cassandra 5 SAI"),
    doc_graph("scylladb", "ScyllaDB"),
    doc_graph("neo4j", "Neo4j Vector Index"),
    doc_graph("memgraph", "Memgraph"),
    doc_graph("falkordb", "FalkorDB"),
    doc_graph("arangodb", "ArangoDB"),
    doc_graph("surrealdb", "SurrealDB"),
    // Family G: Memory layers & agent memory
    agent_exp("mem0", "Mem0"),
    agent_exp("zep", "Zep / Graphiti"),
    agent_exp("letta", "Letta (MemGPT)"),
    agent_exp("cognee", "Cognee"),
    agent_exp("supermemory", "Supermemory"),
    agent_exp("kernel-memory", "Microsoft Kernel Memory"),
    agent_exp("langgraph-store", "LangGraph Store / LangChain Memory"),
    agent_exp("llamaindex-docstore", "LlamaIndex Vector & Doc Stores"),
    agent_exp("haystack", "Haystack Document Stores"),
    agent_exp("crewai-memory", "CrewAI Memory"),
    agent_exp("autogen-memory", "AutoGen Memory"),
    agent_exp("semantic-kernel", "Semantic Kernel Memory"),
    agent_exp("pinecone-assistant", "Pinecone Assistant"),
    agent_exp("txtai", "txtai"),
    agent_files("claude-memory", "Claude Code Memory (CLAUDE.md / .claude/)"),
    agent_files(
        "cursor-rules",
        "Cursor Rules (.cursorrules / .cursor/rules)",
    ),
    agent_files("agents-md", "AGENTS.md / GEMINI.md Rules"),
    // Family H: Streaming files & index formats
    sidecar_idx("faiss", "FAISS Index + Sidecar Docstore"),
    sidecar_idx("hnswlib", "hnswlib Index + Sidecar Docstore"),
    sidecar_idx("annoy", "Annoy Index + Sidecar Docstore"),
    sidecar_idx("scann", "ScaNN Index + Sidecar Docstore"),
    sidecar_idx("usearch", "USearch Index + Sidecar Docstore"),
    sidecar_idx("voyager", "Voyager Index + Sidecar Docstore"),
    stream_file("lance-file", "Lance Dataset File"),
    stream_file("parquet", "Apache Parquet"),
    stream_file("arrow-ipc", "Apache Arrow IPC"),
    stream_file("jsonl", "JSONL / NDJSON Export"),
    stream_file("csv", "CSV Export"),
    stream_file("sqlite-file", "SQLite Database Export"),
];

pub fn lookup_catalog(slug: &str) -> Option<&'static StoreCatalogEntry> {
    STORE_CATALOG
        .iter()
        .find(|e| e.slug.eq_ignore_ascii_case(slug))
}

/// Raw record pulled from an external source before vector-stripping & anchoring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawSourceRecord {
    pub source_id: String,
    pub text: Option<String>,
    #[serde(default)]
    pub metadata: Value,
    #[serde(default)]
    pub embedding: Option<Vec<f32>>,
    #[serde(default)]
    pub commit_ref: Option<String>,
    #[serde(default)]
    pub file_paths: Vec<String>,
    #[serde(default)]
    pub cites: Vec<String>,
}

/// Explicit read error returned by a connector (#496: never silently defaulted).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectorReadError {
    pub code: String,
    pub detail: String,
}

/// Page of records plus an optional resume cursor.
#[derive(Debug, Clone)]
pub struct PullPage {
    pub records: Vec<RawSourceRecord>,
    pub next_cursor: Option<String>,
}

/// Universal read-only connector trait implemented across all 8 protocol families.
pub trait SourceConnector {
    fn slug(&self) -> &str;
    fn family(&self) -> ConnectorFamily;
    fn version(&self) -> &'static str {
        "6.2.3"
    }
    fn list_collections(&self) -> Result<Vec<String>, ConnectorReadError>;
    fn count(&self, collection: &str) -> Result<Option<u64>, ConnectorReadError>;
    fn pull_page(
        &self,
        collection: &str,
        cursor: Option<&str>,
    ) -> Result<PullPage, ConnectorReadError>;
    fn snapshot_digest(&self, collection: &str) -> Result<String, ConnectorReadError>;
}
