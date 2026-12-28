//! Unbiasable causal time and BFT crypto primitives for `strata-crypto`,
//! `strata-passport`, and `strata-mesh`: Interval Tree Clocks (`ItcStamp`),
//! anti-drift Hybrid Logical Clocks (`HlcTimestamp`), checkpointed `BLAKE3`
//! verifiable delay proofs (`HashChainVdfProof`), `PathOramVault`, and `BftEquivocationGuard`.

mod hlc_vdf;
mod itc;
mod oram_bft;

pub use hlc_vdf::{HashChainVdfProof, HlcTimestamp};
pub use itc::{EventTree, IdTree, ItcStamp};
pub use oram_bft::{BftEquivocationGuard, PathOramVault, SignedWriterRoot};

/// Errors returned by `crypto_frontier` clocks, VDF verifiers, and BFT guards.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CryptoFrontierError {
    /// Physical clock offset exceeded allowed anti-drift threshold.
    ClockDriftExceeded { delta_ms: u64, max_delta_ms: u64 },
    /// Hash-chain VDF verification failed checkpoint or terminal digest check.
    InvalidVdfProof,
    /// Byzantine writer signed two conflicting digests for the same `(writer, seq)`.
    ByzantineEquivocationDetected { writer_id: [u8; 32], seq: u64 },
    /// Invalid Ed25519 key or signature in BFT broadcast message.
    InvalidSignature,
}
