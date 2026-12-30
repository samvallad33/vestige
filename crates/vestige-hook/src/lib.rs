#![forbid(unsafe_code)]
//! `vestige-hook` shared pre-execution rules compiler, Aho-Corasick kernel,
//! mission contract engine, and `SubagentPassport` capability attenuator.

pub mod binary_forensics;
pub mod egraph_fence;
pub mod fast_ipc;
pub mod passport;
pub mod permit;
pub mod rules;
pub mod seccomp_fence;

/// Longest a `gate` or `dispatch` hook runs before it blocks on its own. Host
/// hook timeouts must sit above this: a host that times out first lets the
/// action through.
pub const HOOK_WATCHDOG_MS: u64 = 12_000;
