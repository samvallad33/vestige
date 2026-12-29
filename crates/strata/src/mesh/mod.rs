//! Strata Mesh transport.
//!
//! The fold lives in `strata-store`. This crate moves chain bytes between two
//! stores and admits them with that fold. iroh supplies the QUIC crypto.
//! Nothing here mints a signature scheme, and a replica never sees `strata.key`.
//!
//! An unpaired store does not construct an endpoint. [`IrohSession::bind`] is
//! the only place a socket opens, and only a pair or a sync with peers calls it.

#![forbid(unsafe_code)]

mod pairing;
mod protocol;
mod scheduler;
mod transport;

pub use pairing::{
    BINDING_DOMAIN, PairingOffer, PairingReply, PeerRecord, accept_response, accept_ticket,
    finish_offer, joiner_message, load_peers, offer_ticket, respond_ticket, save_peers,
    test_confirm, ticket_pake, unpair,
};
pub use protocol::{
    ImportSide, MeshError, SyncReport, apply_export, exchange, pack_export, serve, sync_over,
};
pub use scheduler::{
    Demand, IndexHint, MissingRange, ScheduleDecision, index_lies, schedule, segment_contains,
};
pub use transport::{IrohSession, MemoryPipe, MeshTransport, RelaySetting, peer_addr, peer_id};
