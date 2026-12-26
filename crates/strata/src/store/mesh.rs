//! Deterministic merge fold across per-writer chains.

#[path = "mesh/fold.rs"]
mod fold;
#[path = "mesh/import.rs"]
mod import;
#[path = "mesh/ops.rs"]
mod ops;
#[path = "mesh/peer.rs"]
mod peer;
#[path = "mesh/types.rs"]
mod types;

pub use peer::check_peer_range;
pub use types::{
    ChainManifest, ImportReport, MeshProjection, OpenConflict, PinnedWriter, Reinforcement,
    canonical_handle, fingerprint, mesh_grant_context, writer_did,
};
pub(crate) use types::{MeshSide, active_log_dir};
