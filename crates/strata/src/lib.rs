//! # strata — Causal Proof Engine foundation
//!
//! Append-only, fail-stop segment log (`WRITING -> SYNCING -> VERIFYING -> DURABLE -> ACK`),
//! Q32.32 determinism kernel, admission gate, GhostLink store, verifier, proofs,
//! migration/import pipelines, and optional QUIC mesh.

mod error;
mod format;
pub mod lockfile;
mod log;
mod mesh_head;
mod replica;
pub mod segment_lock;
mod sync;

pub use error::{HaltDetail, StrataError};
pub use format::{
    FRAME_FIXED_WIRE_SIZE, Frame, FrameRecord, GENESIS_PREV_SEGMENT_HASH, HEADER_WIRE_SIZE,
    MAX_FRAME_PAYLOAD_BYTES, SEGMENT_MAGIC, SEGMENT_VERSION, SegmentHeader, SegmentTrailer,
    TRAILER_MAGIC, TRAILER_WIRE_SIZE, consistency_proof, frame_hash, header_hash, merkle_root,
    parse_frame, payload_blake3, signature_message, verify_consistency,
};
pub use lockfile::{DEFAULT_LOCK_BUDGET, DirLock};
pub use log::{
    ACTIVE_HEAD_SIG_DOMAIN, ActiveHeadSig, GROUP_COMMIT_WINDOW_MS, HeadInfo, LogReport,
    MAX_BATCH_FRAMES, SealInfo, SeqAck, StrataLog, TailReport, TrailerCheck, read_active_head_sig,
    read_head_state,
};
pub use mesh_head::{MESH_HEAD_DOMAIN, SignedHead, head_message, sign_head, verify_head};
pub use replica::{ReplicaLog, ReplicaStep, read_replica_frames};
pub use segment_lock::{
    SealLevel, SealReceipt, seal_segment, unseal_segment_owner, verify_segment_seal,
};
#[cfg(feature = "failpoints")]
pub use sync::failpoints;

extern crate self as strata;

pub mod causal_math;
pub mod causal_topology;
pub mod crypto_frontier;
pub mod episodic;
pub mod gate;
pub mod hyperast_lzend;
pub mod import;
pub mod kernel;
#[cfg(feature = "mesh")]
pub mod mesh;
pub mod migrate;
pub mod prolly_frost;
pub mod proof;
pub mod redaction_vault;
pub mod runtime;
pub mod simd;
pub mod store;
pub mod verify;
