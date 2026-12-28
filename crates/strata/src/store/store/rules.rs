use super::{
    ANY_KIND, DUPLICATE_SOURCE, MESH_GRANT_DOMAIN, NAMED_RETIRE_RULES, NodeRecord, Policy,
    RETIRE_RULE_DOMAIN, RULE_EDIT, RULE_INTENTIONS, RULE_MESH_GRANT, RULE_PURGE, RULE_SUPPRESS,
    Rule, Verdict, WILDCARD_PREFIX, action_kind,
};

/// Policy that admits `RETIRE` (supersede) as well as writes.
pub fn permissive_policy() -> Policy {
    Policy {
        rules: vec![Rule {
            match_kind: ANY_KIND,
            match_params_hash_prefix: WILDCARD_PREFIX,
            max_blast_radius: u32::MAX,
            forbid_forgotten_lessons: false,
            require_human: false,
            verdict: Verdict::Allow,
        }],
    }
}

/// Caller authorization context for a RETIRE or mesh GRANT proposal.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AdmissionContext {
    /// Exact rule id: `edit`, `suppress`, `intentions`, `purge`, or `mesh-grant`.
    pub rule_id: Option<String>,
    /// Confirmation flag required for `purge`.
    pub confirm: bool,
    /// Human-confirmed CLI flag required for `mesh-grant`.
    pub human_confirmed: bool,
}

/// Receipt for an admitted RETIRE.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetireReceipt {
    /// `eff-` + 16 lowercase hex digits of [`Self::effect_seq`].
    pub receipt_id: String,
    /// Named rule that authorized this RETIRE, when one did.
    pub rule_id: Option<&'static str>,
    /// Gate-space seq of the admitting [`EffectRecord`].
    pub effect_seq: u64,
}

/// `eff-` + 16 lowercase hex digits of the admitting effect's gate seq.
pub fn effect_receipt_id(effect_seq: u64) -> String {
    format!("eff-{effect_seq:016x}")
}

pub(super) fn domain_hash(domain: &[u8], tag: &str) -> [u8; 32] {
    let mut body = Vec::with_capacity(domain.len() + tag.len());
    body.extend_from_slice(domain);
    body.extend_from_slice(tag.as_bytes());
    hash32(&body)
}

pub(super) fn prefix8(hash: &[u8; 32]) -> [u8; 8] {
    let mut prefix = [0u8; 8];
    if let Some(s) = hash.get(..8) {
        prefix.copy_from_slice(s);
    }
    prefix
}

pub(super) fn rule_id_hash(rule_id: &str) -> [u8; 32] {
    domain_hash(RETIRE_RULE_DOMAIN, rule_id)
}

pub(super) fn rule_id_prefix(rule_id: &str) -> [u8; 8] {
    prefix8(&rule_id_hash(rule_id))
}

/// Rule id encoded in `params_hash`, or `None` when not one of the named retire rules.
pub fn retire_rule_id(params_hash: &[u8; 32]) -> Option<&'static str> {
    let prefix = params_hash.get(..8)?;
    NAMED_RETIRE_RULES
        .into_iter()
        .find(|id| prefix == rule_id_prefix(id))
}

pub(super) fn named_retire_rule(
    rule_id: Option<&str>,
    confirm: bool,
    successor_in_call: bool,
) -> Option<&'static str> {
    match rule_id {
        Some(RULE_EDIT) if successor_in_call => Some(RULE_EDIT),
        Some(RULE_SUPPRESS) => Some(RULE_SUPPRESS),
        Some(RULE_INTENTIONS) => Some(RULE_INTENTIONS),
        Some(RULE_PURGE) if confirm => Some(RULE_PURGE),
        _ => None,
    }
}

pub(super) fn mesh_grant_hash() -> [u8; 32] {
    domain_hash(MESH_GRANT_DOMAIN, RULE_MESH_GRANT)
}

pub(crate) fn mesh_grant_params(ctx: &AdmissionContext) -> Option<[u8; 32]> {
    (ctx.human_confirmed && ctx.rule_id.as_deref() == Some(RULE_MESH_GRANT)).then(mesh_grant_hash)
}

pub(super) fn retire_allow(rule_id: &str) -> Rule {
    Rule {
        match_kind: action_kind::RETIRE,
        match_params_hash_prefix: rule_id_prefix(rule_id),
        max_blast_radius: u32::MAX,
        forbid_forgotten_lessons: false,
        require_human: false,
        verdict: Verdict::Allow,
    }
}

/// Default pinned policy: four named RETIRE allows, hold other RETIRE/GRANTs, allow writes under blast-radius cap.
pub fn default_policy() -> Policy {
    Policy {
        rules: vec![
            retire_allow(RULE_EDIT),
            retire_allow(RULE_SUPPRESS),
            retire_allow(RULE_INTENTIONS),
            retire_allow(RULE_PURGE),
            Rule {
                match_kind: action_kind::RETIRE,
                match_params_hash_prefix: WILDCARD_PREFIX,
                max_blast_radius: u32::MAX,
                forbid_forgotten_lessons: false,
                require_human: false,
                verdict: Verdict::Hold,
            },
            Rule {
                match_kind: action_kind::GRANT,
                match_params_hash_prefix: prefix8(&mesh_grant_hash()),
                max_blast_radius: u32::MAX,
                forbid_forgotten_lessons: false,
                require_human: false,
                verdict: Verdict::Allow,
            },
            Rule {
                match_kind: action_kind::GRANT,
                match_params_hash_prefix: WILDCARD_PREFIX,
                max_blast_radius: u32::MAX,
                forbid_forgotten_lessons: false,
                require_human: false,
                verdict: Verdict::Hold,
            },
            Rule {
                match_kind: ANY_KIND,
                match_params_hash_prefix: WILDCARD_PREFIX,
                max_blast_radius: u32::MAX,
                forbid_forgotten_lessons: false,
                require_human: false,
                verdict: Verdict::Allow,
            },
        ],
    }
}

/// Classification of an admitted effect derived from the log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectAction {
    /// First upsert of a node (ingest).
    Create,
    /// Later upsert of an existing node.
    Rewrite,
    /// Successor admitted under the `edit` RETIRE rule.
    Edit,
    /// Explicit FSRS review (`rating` 1..=4).
    Review,
    /// Intention row inserted or replaced.
    Intention,
    /// Code anchor recorded or replaced.
    Anchor,
    /// Anchor verification verdict cached.
    AnchorVerdict,
    /// Typed edge admitted.
    Edge,
    /// Exact stability adjustment or compensating undo.
    Backfill,
    /// Remote writer granted under mesh-grant rule.
    Grant,
    /// Range of a granted chain admitted.
    Merge,
    /// Claim-slot contradiction recorded.
    Conflict,
    /// Claim asserted.
    Claim,
    /// Writer equivocation recorded.
    Equivocation,
    /// Peer presented a different mesh policy hash.
    PolicyMismatch,
    /// Segment index hint mismatch recorded.
    IndexMismatch,
    /// Data key destruction receipt.
    Tombstone,
    /// Peer range refused as a whole.
    DenyRange,
    /// New writer chain recorded fork genesis.
    Fork,
    /// Memory purged.
    Purge,
}

/// Proved effect linking an Allow gate, EFFECT frame, and matching `StoreOp` data frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectProof {
    /// Gate-space seq of the EFFECT record (`eff-` receipt id).
    pub effect_seq: u64,
    /// Log seq of the `STORE_WRITE` frame.
    pub data_seq: u64,
    /// Target entity id (node, intention, anchor, or writer did).
    pub node_id: String,
    /// Mutation action kind.
    pub action: EffectAction,
    /// BLAKE3 of the `StoreOp` payload (`EFFECT.payload_digest`).
    pub payload_digest: [u8; 32],
    /// Review rating when `action` is [`EffectAction::Review`].
    pub rating: Option<u8>,
    /// `(target_id, link_type)` when `action` is [`EffectAction::Edge`].
    pub edge: Option<(String, String)>,
}

/// Stable u64 card handle for a node id: first 8 bytes of `blake3(id)` LE.
pub fn handle_of(id: &str) -> u64 {
    u64::from_le_bytes(prefix8(blake3::hash(id.as_bytes()).as_bytes()))
}

pub(crate) fn hash32(bytes: &[u8]) -> [u8; 32] {
    *blake3::hash(bytes).as_bytes()
}

pub(super) fn is_duplicate_echo(record: &NodeRecord) -> bool {
    record
        .source
        .as_ref()
        .is_some_and(|key| key.system == DUPLICATE_SOURCE)
}
