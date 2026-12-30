//! Pairing ticket, SPAKE2, and short authentication string (SAS) binding.

use std::fmt::Write as _;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use ed25519_dalek::{Signature, VerifyingKey};
use serde::{Deserialize, Serialize};
use spake2::{Ed25519Group, Identity, Password, Spake2};
use strata::store::{StrataStore, mesh_grant_context, writer_did as did_from_verifying_key};

use crate::mesh::protocol::MeshError;

/// Domain separated from the log's segment signatures.
pub const BINDING_DOMAIN: &[u8] = b"vestige.mesh.endpoint.v1\0";
const TICKET_PREFIX: &str = "vm1.";

/// One paired peer (public fields only; no seed or PAKE password).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PeerRecord {
    pub writer_did: String,
    pub verifying_key_hex: String,
    pub endpoint_id: String,
    pub addresses: Vec<String>,
    pub relay: String,
}

/// Pairing offer rendered by `vestige mesh pair`.
#[derive(Debug, Clone)]
pub struct PairingOffer {
    pub ticket: String,
    pub sas: String,
    pub qr: String,
}

#[derive(Serialize, Deserialize)]
struct TicketBody {
    writer_did: String,
    verifying_key: [u8; 32],
    endpoint_id: String,
    addresses: Vec<String>,
    pake: Vec<u8>,
    binding: Vec<u8>,
}

/// Start a pairing from low-entropy `code`.
pub fn offer_ticket(
    store: &StrataStore,
    code: &str,
    endpoint_id: &str,
    addresses: &[String],
) -> Result<(PairingOffer, Spake2<Ed25519Group>), MeshError> {
    let (state, pake) = Spake2::<Ed25519Group>::start_a(
        &Password::new(code.as_bytes()),
        &Identity::new(b"vestige-mesh-a"),
        &Identity::new(b"vestige-mesh-b"),
    );
    let ticket = signed_ticket(store, endpoint_id, addresses, pake)?;
    let qr = render_qr(&ticket);
    Ok((
        PairingOffer {
            ticket,
            sas: String::new(),
            qr,
        },
        state,
    ))
}

/// Finish the initiator's side once the joiner's PAKE message arrives.
pub fn finish_offer(
    state: Spake2<Ed25519Group>,
    their_message: &[u8],
) -> Result<String, MeshError> {
    let key = state
        .finish(their_message)
        .map_err(|err| MeshError::Export(format!("pake: {err}")))?;
    Ok(sas(&key))
}

/// Joiner's answer: response ticket, SAS, and recorded initiator peer.
pub struct PairingReply {
    pub sas: String,
    pub response: String,
    pub peer: PeerRecord,
}

fn start_b_finish(code: &str, initiator_pake: &[u8]) -> Result<(Vec<u8>, Vec<u8>), MeshError> {
    let (state, ours) = Spake2::<Ed25519Group>::start_b(
        &Password::new(code.as_bytes()),
        &Identity::new(b"vestige-mesh-a"),
        &Identity::new(b"vestige-mesh-b"),
    );
    let shared = state
        .finish(initiator_pake)
        .map_err(|err| MeshError::Export(format!("pake: {err}")))?;
    Ok((ours, shared))
}

fn confirm_and_grant_peer(
    store: &mut StrataStore,
    body: TicketBody,
    confirm: bool,
) -> Result<PeerRecord, MeshError> {
    if !confirm && !test_confirm() {
        return Err(MeshError::Export(
            "pairing was not confirmed; the grant was not written".into(),
        ));
    }
    store.grant_writer(
        body.verifying_key,
        Vec::new(),
        body.binding,
        &mesh_grant_context(),
    )?;
    let peer = PeerRecord {
        writer_did: body.writer_did,
        verifying_key_hex: hex_lower(&body.verifying_key),
        endpoint_id: body.endpoint_id,
        addresses: body.addresses,
        relay: "disabled".into(),
    };
    remember_peer(store, &peer)?;
    Ok(peer)
}

/// Build the joiner's response and, when confirmed, grant the initiator.
pub fn respond_ticket(
    store: &mut StrataStore,
    ticket: &str,
    code: &str,
    confirm: bool,
    endpoint_id: &str,
    addresses: &[String],
) -> Result<PairingReply, MeshError> {
    let body = decode_and_verify_ticket(ticket)?;
    let (ours, shared) = start_b_finish(code, &body.pake)?;
    let sas = sas_bound(&shared, &body.verifying_key, &store.verifying_key_bytes());
    let peer = confirm_and_grant_peer(store, body, confirm)?;
    let response = signed_ticket(store, endpoint_id, addresses, ours)?;
    Ok(PairingReply {
        sas,
        response,
        peer,
    })
}

/// Finish the initiator once the joiner's response ticket arrives.
pub fn accept_response(
    store: &mut StrataStore,
    state: Spake2<Ed25519Group>,
    response: &str,
    confirm: bool,
) -> Result<(String, PeerRecord), MeshError> {
    let body = decode_and_verify_ticket(response)?;
    let shared = state
        .finish(&body.pake)
        .map_err(|err| MeshError::Export(format!("pake: {err}")))?;
    let sas = sas_bound(&shared, &store.verifying_key_bytes(), &body.verifying_key);
    let peer = confirm_and_grant_peer(store, body, confirm)?;
    Ok((sas, peer))
}

fn signed_ticket(
    store: &StrataStore,
    endpoint_id: &str,
    addresses: &[String],
    pake: Vec<u8>,
) -> Result<String, MeshError> {
    let writer_did = store.writer_did();
    let verifying_key = store.verifying_key_bytes();
    let binding = binding_message(&writer_did, &verifying_key, endpoint_id, addresses, &pake);
    let body = TicketBody {
        writer_did,
        verifying_key,
        endpoint_id: endpoint_id.to_string(),
        addresses: addresses.to_vec(),
        pake,
        binding: store.sign_bytes(&binding).to_vec(),
    };
    let json = serde_json::to_vec(&body).map_err(|err| MeshError::Export(err.to_string()))?;
    Ok(format!("{TICKET_PREFIX}{}", URL_SAFE_NO_PAD.encode(json)))
}

/// Accept a ticket, returning `(sas, peer)` and granting the writer when confirmed.
pub fn accept_ticket(
    store: &mut StrataStore,
    ticket: &str,
    code: &str,
    confirm: bool,
) -> Result<(String, PeerRecord), MeshError> {
    let body = decode_and_verify_ticket(ticket)?;
    let (_ours, shared) = start_b_finish(code, &body.pake)?;
    let sas = sas_bound(&shared, &body.verifying_key, &store.verifying_key_bytes());
    let peer = confirm_and_grant_peer(store, body, confirm)?;
    Ok((sas, peer))
}

/// Produce the joiner's PAKE message and SAS.
pub fn joiner_message(code: &str, initiator_pake: &[u8]) -> Result<(Vec<u8>, String), MeshError> {
    let (ours, shared) = start_b_finish(code, initiator_pake)?;
    Ok((ours, sas(&shared)))
}

/// True only in debug builds when `VESTIGE_MESH_TEST_CONFIRM=1` is explicitly set.
pub fn test_confirm() -> bool {
    cfg!(debug_assertions)
        && std::env::var("VESTIGE_MESH_TEST_CONFIRM").ok().as_deref() == Some("1")
}

/// Peers recorded for `dir`.
pub fn load_peers(dir: &std::path::Path) -> Vec<PeerRecord> {
    let Ok(bytes) = std::fs::read(dir.join("mesh/peers.json")) else {
        return Vec::new();
    };
    serde_json::from_slice(&bytes).unwrap_or_default() // SILENT-OK: corrupt peer list falls back to empty peers
}

/// Replace the recorded peer list for `dir`.
pub fn save_peers(dir: &std::path::Path, peers: &[PeerRecord]) -> Result<(), MeshError> {
    let path = dir.join("mesh/peers.json");
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let bytes =
        serde_json::to_vec_pretty(peers).map_err(|err| MeshError::Export(err.to_string()))?;
    std::fs::write(path, bytes)?;
    Ok(())
}

/// Drop one peer from `peers.json` (log grants remain append-only).
pub fn unpair(dir: &std::path::Path, did: &str) -> Result<(), MeshError> {
    let peers: Vec<PeerRecord> = load_peers(dir)
        .into_iter()
        .filter(|peer| peer.writer_did != did)
        .collect();
    save_peers(dir, &peers)
}

fn remember_peer(store: &StrataStore, peer: &PeerRecord) -> Result<(), MeshError> {
    let mut peers = load_peers(store.data_dir());
    peers.retain(|existing| existing.writer_did != peer.writer_did);
    peers.push(peer.clone());
    save_peers(store.data_dir(), &peers)
}

/// Extract the initiator's SPAKE2 message from a ticket.
pub fn ticket_pake(ticket: &str) -> Result<Vec<u8>, MeshError> {
    Ok(decode_ticket(ticket)?.pake)
}

fn decode_ticket(ticket: &str) -> Result<TicketBody, MeshError> {
    let encoded = ticket
        .strip_prefix(TICKET_PREFIX)
        .ok_or_else(|| MeshError::Export("ticket prefix is vm1.".into()))?;
    let bytes = URL_SAFE_NO_PAD
        .decode(encoded)
        .map_err(|err| MeshError::Export(format!("ticket encoding: {err}")))?;
    serde_json::from_slice(&bytes).map_err(|err| MeshError::Export(err.to_string()))
}

fn decode_and_verify_ticket(ticket: &str) -> Result<TicketBody, MeshError> {
    let body = decode_ticket(ticket)?;
    if body.writer_did != did_from_verifying_key(&body.verifying_key) {
        return Err(MeshError::Export(
            "pairing writer_did does not match verifying_key".into(),
        ));
    }
    let key = VerifyingKey::from_bytes(&body.verifying_key)
        .map_err(|_| MeshError::Export("pairing key is not ed25519".into()))?;
    let signature = Signature::from_slice(&body.binding)
        .map_err(|_| MeshError::Export("pairing binding is not a signature".into()))?;
    let message = binding_message(
        &body.writer_did,
        &body.verifying_key,
        &body.endpoint_id,
        &body.addresses,
        &body.pake,
    );
    key.verify_strict(&message, &signature)
        .map_err(|_| MeshError::Export("endpoint binding did not verify".into()))?;
    Ok(body)
}

fn push_len_bytes(buf: &mut Vec<u8>, slice: &[u8]) {
    let len = u32::try_from(slice.len()).unwrap_or(u32::MAX);
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(slice);
}

fn binding_message(
    writer_did: &str,
    verifying_key: &[u8; 32],
    endpoint_id: &str,
    addresses: &[String],
    pake: &[u8],
) -> Vec<u8> {
    let mut message = Vec::new();
    message.extend_from_slice(BINDING_DOMAIN);
    push_len_bytes(&mut message, writer_did.as_bytes());
    message.extend_from_slice(verifying_key);
    push_len_bytes(&mut message, endpoint_id.as_bytes());
    let addr_count = u32::try_from(addresses.len()).unwrap_or(u32::MAX);
    message.extend_from_slice(&addr_count.to_le_bytes());
    for addr in addresses {
        push_len_bytes(&mut message, addr.as_bytes());
    }
    push_len_bytes(&mut message, pake);
    message
}

fn sas(shared: &[u8]) -> String {
    hex_lower(blake3::hash(shared).as_bytes().get(..4).unwrap_or_default())
}

fn sas_bound(shared: &[u8], initiator_vk: &[u8; 32], responder_vk: &[u8; 32]) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"vestige.mesh.sas.v1\0");
    let len = u32::try_from(shared.len()).unwrap_or(u32::MAX);
    hasher.update(&len.to_le_bytes());
    hasher.update(shared);
    hasher.update(initiator_vk);
    hasher.update(responder_vk);
    hex_lower(hasher.finalize().as_bytes().get(..4).unwrap_or_default())
}

fn hex_lower(bytes: &[u8]) -> String {
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut out, b| {
            let _ = write!(out, "{b:02x}");
            out
        })
}

fn render_qr(text: &str) -> String {
    qrcode::QrCode::new(text.as_bytes()).map_or_else(
        |_| text.to_string(),
        |code| {
            code.render::<char>()
                .quiet_zone(false)
                .module_dimensions(1, 1)
                .build()
        },
    )
}
