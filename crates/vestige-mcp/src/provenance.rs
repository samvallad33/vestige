//! Cryptographic provenance binding, reserved authority claim rejection,
//! and pre-commit monotonic clock / gate verification.

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock, PoisonError};

use serde_json::Value;
use strata::gate::{BirthCertificate, ProvenanceInput, ProvenanceOutcome, verify_or_autobind};
use subtle::ConstantTimeEq;
use zeroize::Zeroizing;

type SessionClockKey = (Option<[u8; 16]>, String);

const MAX_SESSION_CLOCK_ENTRIES: usize = 1024;

struct SessionClockTracker {
    entries: HashMap<SessionClockKey, u64>,
    lru: VecDeque<SessionClockKey>,
}

impl SessionClockTracker {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            lru: VecDeque::new(),
        }
    }

    fn get(&self, key: &SessionClockKey) -> Option<u64> {
        self.entries.get(key).copied()
    }

    fn record(&mut self, key: SessionClockKey, ts: u64) {
        if let Some(existing) = self.entries.get_mut(&key) {
            if ts > *existing {
                *existing = ts;
            }
            return;
        }
        if self.entries.len() >= MAX_SESSION_CLOCK_ENTRIES
            && let Some(evicted) = self.lru.pop_front()
        {
            self.entries.remove(&evicted);
        }
        self.lru.push_back(key.clone());
        self.entries.insert(key, ts);
    }
}

static BOOT_KEY: OnceLock<Zeroizing<[u8; 32]>> = OnceLock::new();
static SESSION_CLOCKS: OnceLock<Mutex<SessionClockTracker>> = OnceLock::new();

fn boot_key() -> &'static Zeroizing<[u8; 32]> {
    BOOT_KEY.get_or_init(|| {
        let mut buf = [0u8; 32];
        if getrandom::fill(&mut buf).is_err() {
            let pid = std::process::id().to_le_bytes();
            let now = chrono::Utc::now()
                .timestamp_nanos_opt()
                .unwrap_or(0)
                .to_le_bytes();
            let mut hasher = blake3::Hasher::new();
            hasher.update(b"vestige.v1.fallback-boot-entropy");
            hasher.update(&pid);
            hasher.update(&now);
            buf = *hasher.finalize().as_bytes();
        }
        Zeroizing::new(buf)
    })
}

fn derived_mac_key() -> [u8; 32] {
    blake3::derive_key("vestige.v1.hook-mac", boot_key().as_slice())
}

/// Sign an internal hook witness payload with the per-boot derived BLAKE3 MAC key.
pub fn sign_hook_witness(payload: &[u8]) -> [u8; 32] {
    let key = derived_mac_key();
    *blake3::keyed_hash(&key, payload).as_bytes()
}

/// Verify an internal hook witness MAC in constant time.
pub fn verify_hook_witness(payload: &[u8], tag: &[u8; 32]) -> bool {
    let expected = sign_hook_witness(payload);
    bool::from(expected.as_slice().ct_eq(tag.as_slice()))
}

/// Sealed in-memory hook witness; intentionally omits `Deserialize` so
/// untrusted JSON inputs can never mint a witness.
#[derive(Debug, Clone)]
pub struct ProvenanceWitness {
    pub payload_hash: [u8; 32],
    pub mac: [u8; 32],
}

impl ProvenanceWitness {
    pub fn mint(payload: &[u8]) -> Self {
        Self {
            payload_hash: *blake3::hash(payload).as_bytes(),
            mac: sign_hook_witness(payload),
        }
    }

    pub fn verify(&self, payload: &[u8]) -> bool {
        let digest = *blake3::hash(payload).as_bytes();
        let digest_ok = bool::from(digest.as_slice().ct_eq(self.payload_hash.as_slice()));
        digest_ok && verify_hook_witness(payload, &self.mac)
    }
}

/// Sealed pre-commit proof returned exclusively by [`verify_pre_commit_gate`].
/// Intentionally omits `Deserialize` so forged JSON cannot construct it.
#[derive(Debug, Clone)]
pub struct BoundGateProof {
    pub certificate: BirthCertificate,
}

/// Enforce monotonic session timestamps and cryptographic birth-certificate binding
/// before any write commits to Strata. Fails closed on explicit backward clock jumps
/// or missing provenance anchors.
pub fn verify_pre_commit_gate(input: ProvenanceInput) -> Result<BoundGateProof, String> {
    verify_pre_commit_gate_for_store(None, true, None, input)
}

/// Store-scoped variant of [`verify_pre_commit_gate`]: isolates session clocks per
/// Strata `segment_id` with bounded LRU capacity. Auto-clocked writes (`!explicit_ts`)
/// clamp to `prev_session_ts` so async/NTP jitter never false-trips, while explicit
/// backward `session_ts` jumps fail closed with `CLOCK_SPOOF_REJECTED`.
pub fn verify_pre_commit_gate_for_store(
    store_segment: Option<[u8; 16]>,
    explicit_ts: bool,
    receipt_seed: Option<&str>,
    mut input: ProvenanceInput,
) -> Result<BoundGateProof, String> {
    let clocks = SESSION_CLOCKS.get_or_init(|| Mutex::new(SessionClockTracker::new()));
    let mut guard = clocks.lock().unwrap_or_else(PoisonError::into_inner);
    let clock_key = (store_segment, input.session_id.clone());
    if input.prev_session_ts.is_none() {
        input.prev_session_ts = guard.get(&clock_key);
    }
    if !explicit_ts {
        let now_ms = chrono::Utc::now().timestamp_millis().max(1).cast_unsigned();
        input.session_ts = now_ms.max(input.prev_session_ts.unwrap_or(0));
        if let Some(seed) = receipt_seed {
            input.active_tool_receipt = Some(
                *blake3::hash(
                    format!("precommit:{}:{}:{seed}", input.session_id, input.session_ts)
                        .as_bytes(),
                )
                .as_bytes(),
            );
        }
    }
    match verify_or_autobind(input) {
        ProvenanceOutcome::Admitted(cert) => {
            guard.record(clock_key, cert.session_ts);
            Ok(BoundGateProof { certificate: cert })
        }
        ProvenanceOutcome::ClockSpoofRejected(spoof) => Err(format!(
            "CLOCK_SPOOF_REJECTED: session '{}' attempted_ts={} < prev_ts={}",
            spoof.session_id, spoof.attempted_ts, spoof.prev_ts
        )),
        ProvenanceOutcome::Quarantined(q) => {
            Err(format!("PROVENANCE_QUARANTINED ({}): {}", q.code, q.reason))
        }
    }
}

/// True when `claim` names a reserved system/authority claim that cannot be forged through
/// public MCP `tags`, `attributes`, or `entities`.
/// Domain tags such as `"actor:BillingActor"`, `"receipt:stripe"`, and `"waiver"` are permitted.
pub fn is_reserved_provenance_claim(claim: &str, allow_verified_commit_receipt: bool) -> bool {
    vestige_core::provenance::is_reserved_provenance_claim(claim, allow_verified_commit_receipt)
}

fn check_object_claims(
    obj: &serde_json::Map<String, Value>,
    allow_verified_commit_receipt: bool,
    is_control_plane: bool,
    allow_pinned_preflight: bool,
) -> Result<(), String> {
    for field in ["tags", "attributes", "entities"] {
        if let Some(arr) = obj.get(field).and_then(Value::as_array) {
            for val in arr {
                if let Some(claim) = val.as_str() {
                    let low = claim.trim().to_ascii_lowercase();
                    if is_control_plane
                        && (matches!(
                            low.as_str(),
                            "owner-directive"
                                | "owner"
                                | "owner-rule"
                                | "pinned"
                                | "hard-constraint"
                                | "standing-rule"
                                | "verified"
                        ) || low.starts_with("fix-")
                            || vestige_core::provenance::is_cross_repo_scope_claim(&low))
                    {
                        continue;
                    }
                    if allow_pinned_preflight && field == "tags" && low == "pinned" {
                        continue;
                    }
                    if is_control_plane && allow_verified_commit_receipt && low == "actor:human-git"
                    {
                        continue;
                    }
                    if is_reserved_provenance_claim(claim, allow_verified_commit_receipt) {
                        return Err(format!(
                            "PROVENANCE_CLAIM_REJECTED: reserved system/authority claim '{claim}' in '{field}' cannot be minted via public MCP remember."
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Reject reserved authority/provenance claims across `tags`, `attributes`, and
/// `entities` at top-level and inside every item of batch `items` for public MCP surfaces.
pub fn reject_reserved_provenance_claims(
    raw_args: &Value,
    allow_verified_commit_receipt: bool,
) -> Result<(), String> {
    reject_reserved_provenance_claims_for_surface(raw_args, allow_verified_commit_receipt, false)
}

/// Surface-aware variant of [`reject_reserved_provenance_claims`]: permits explicit
/// control-plane authority tags strictly when `is_control_plane` is true while still rejecting
/// all forged system actors, waivers, and receipts.
pub fn reject_reserved_provenance_claims_for_surface(
    raw_args: &Value,
    allow_verified_commit_receipt: bool,
    is_control_plane: bool,
) -> Result<(), String> {
    reject_reserved_provenance_claims_ext(
        raw_args,
        allow_verified_commit_receipt,
        is_control_plane,
        false,
    )
}

/// Extended variant that allows read-only dry-run preflight (`previewTagSuggestions: true`,
/// zero Strata writes) to preview a `pinned` tag without loosening write-path enforcement.
pub fn reject_reserved_provenance_claims_ext(
    raw_args: &Value,
    allow_verified_commit_receipt: bool,
    is_control_plane: bool,
    allow_pinned_preflight: bool,
) -> Result<(), String> {
    if let Some(obj) = raw_args.as_object() {
        check_object_claims(
            obj,
            allow_verified_commit_receipt,
            is_control_plane,
            allow_pinned_preflight,
        )?;
    }
    if let Some(items) = raw_args.get("items").and_then(Value::as_array) {
        for item in items {
            if let Some(item_obj) = item.as_object() {
                check_object_claims(item_obj, false, is_control_plane, false)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::reject_reserved_provenance_claims_ext;
    use serde_json::json;

    #[test]
    fn only_the_owner_can_make_a_memory_reach_other_repos() {
        for scope in ["scope:user", "scope:global", "scope:org:github.com/acme"] {
            let single = json!({ "content": "x", "tags": ["billing", scope] });
            let batch = json!({ "items": [single.clone()] });
            for raw in [&single, &batch] {
                for receipt in [false, true] {
                    for preflight in [false, true] {
                        let refused =
                            reject_reserved_provenance_claims_ext(raw, receipt, false, preflight);
                        assert!(
                            refused.as_ref().is_err_and(|e| {
                                e.contains("PROVENANCE_CLAIM_REJECTED") && e.contains(scope)
                            }),
                            "an agent must not set {scope}: {refused:?}"
                        );
                    }
                }
                assert_eq!(
                    reject_reserved_provenance_claims_ext(raw, false, true, false),
                    Ok(()),
                    "the owner may set {scope}"
                );
            }
        }
        let label = json!({ "content": "x", "tags": ["scope:billing"] });
        assert_eq!(
            reject_reserved_provenance_claims_ext(&label, false, false, false),
            Ok(()),
            "a plain scope label stays open to agents"
        );
    }
}
