//! Determinism and integrity verifier for Strata stores and segment directories.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod layout;
mod live;
pub mod migration;
mod path;
mod pin;
mod readonly;
mod report;
mod store;

pub use layout::{
    FRAME_LEN_BYTES as VERIFY_FRAME_LEN_BYTES, GateFrame, KernelRecord,
    MAGIC_BYTES as VERIFY_STORE_MAGIC, StoreFiles, StorePaths,
};
pub use path::verify_path;
pub use report::{GapKind, PathReport, VerifyFailure, VerifyReport};
pub use store::{verify_decoded, verify_store};
