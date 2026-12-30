//! Pure-Rust workspace automation, release staging, and dependency guards.
//!
//! Replaces legacy Python release and dependency scripts so `samvallad33/vestige`
//! stays 100% pure Rust with zero Python files anywhere in the repository.

pub mod archives;
pub mod no_reqwest;
pub mod release;
