//! # strata-import — Wave 14N Universal Importer (#775)
//!
//! Converts every vector store, database, search engine, and agent memory layer
//! into an anchored, vector-free Strata causal graph with signed receipts.

pub mod connector;
pub mod pipeline;

pub use connector::{
    ConnectorFamily, ConnectorReadError, PullPage, RawSourceRecord, STORE_CATALOG, SourceConnector,
    StoreCatalogEntry, lookup_catalog,
};
pub use pipeline::{
    GitExactIndex, HoldReason, ImportCheckpoint, ImportOptions, ImportReceipt, ImportRunOutput,
    ImportedFrame, JsonlSnapshotConnector, SecretFinding, VectorAuditStub,
    release_quarantined_frame, run_import,
};
