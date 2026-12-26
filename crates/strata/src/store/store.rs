//! `StrataStore` — the STRATA-native memory store over [`strata::StrataLog`].

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};

use borsh::{BorshDeserialize, BorshSerialize};
use rapidhash::HashMapExt;
use rapidhash::fast::RapidHashMap as HashMap;
use strata::StrataLog;
use strata::gate::policy::{ANY_KIND, WILDCARD_PREFIX};
use strata::gate::record::{EffectRecord, GateRecord, Propose, RecordKind, Verdict, action_kind};
use strata::gate::{GateRuntime, Policy, Rule, SeqAck};
use strata::kernel::checkpoint::{Checkpoint, checkpoint_hash};
use strata::kernel::event::{ReviewEvent, StrataEvent};
use strata::kernel::fsrs::{ALGO_V2, ALGO_V4, FsrsFold};
use strata::kernel::kernel::Kernel;
use strata::kernel::state::State;
use strata::kernel::verify::verify_with_head;

use crate::store::anchor::AnchorIndex;
use crate::store::backfill::{
    BackfillAdjustment, BackfillReceipt, bounded_stability, records_entity,
};
use crate::store::canonical::{DUPLICATE_SOURCE, canonical_hash};
use crate::store::card::{CardEvent, ImportedCard};
use crate::store::error::StoreError;
use crate::store::gate_log::{StagedGateLog, StrataEventLog};
use crate::store::op::{KIND_STORE_CHECKPOINT, KIND_STORE_WRITE, StoreOp};
use crate::store::types::{
    AnchorRecord, ConnectionRecord, EdgeDirection, EdgeKind, IngestInput, IntentionRecord,
    NodeRecord, VALID_FOREVER_MS,
};

#[path = "mesh.rs"]
pub(crate) mod mesh;

#[path = "store/admit.rs"]
mod admit;
#[path = "store/anchors.rs"]
mod anchors;
#[path = "store/apply.rs"]
mod apply;
#[path = "store/backfill_ops.rs"]
mod backfill_ops;
#[path = "store/checkpoint.rs"]
mod checkpoint;
#[path = "store/decode.rs"]
mod decode;
#[path = "store/edges.rs"]
mod edges;
#[path = "store/effects.rs"]
mod effects;
#[path = "store/ingest.rs"]
mod ingest;
#[path = "store/inspect.rs"]
mod inspect;
#[path = "store/open.rs"]
mod open;
#[path = "store/queries.rs"]
mod queries;
#[path = "store/rules.rs"]
mod rules;
#[path = "store/sidecar.rs"]
mod sidecar;
#[path = "store/undo.rs"]
mod undo;
pub(crate) use decode::*;
pub(crate) use effects::*;
pub use rules::*;
use sidecar::{
    append_intent_record, copy_private_file, create_private_dir_all, load_intent_state,
    publish_backup, set_private_dir, sync_dir,
};
pub use undo::*;

const LOG_DIR: &str = "log";
const META_NAME: &str = "store.meta";
const INTENT_INDEX_FILE: &str = "intent-index";
const INTENT_INDEX_LOG: &str = "intent-index.log";
const INTENT_LOG_CHECKSUM_LEN: usize = 16;
const MAX_INTENT_FRAME: usize = 64 * 1024;
const SIDE_FILES: [&str; 3] = [META_NAME, INTENT_INDEX_FILE, INTENT_INDEX_LOG];
const INGEST_RATING: u8 = 3;
const DEFAULT_NODE_TYPE: &str = "fact";
const RETIRE_RULE_DOMAIN: &[u8] = b"strata.retire.v1\0";
const MESH_GRANT_DOMAIN: &[u8] = b"strata.mesh.grant.v1\0";
const UNDO_MARKER_PREFIX: &str = "undo:";
const IMPORTED_SUPPRESSED_MARKER: &str = "v3:suppressed";

/// Named RETIRE rule: successor was admitted in this tool call.
pub const RULE_EDIT: &str = "edit";
/// Named RETIRE rule: suppression.
pub const RULE_SUPPRESS: &str = "suppress";
/// Named RETIRE rule: intention update.
pub const RULE_INTENTIONS: &str = "intentions";
/// Named RETIRE rule: purge (requires [`AdmissionContext::confirm`]).
pub const RULE_PURGE: &str = "purge";
/// Named GRANT rule requiring human-confirmed CLI admission.
pub const RULE_MESH_GRANT: &str = "mesh-grant";
/// Maximum live echo nodes kept per original memory.
pub const MAX_LIVE_ECHOES_PER_ORIGINAL: usize = 16;

const NAMED_RETIRE_RULES: [&str; 4] = [RULE_EDIT, RULE_SUPPRESS, RULE_INTENTIONS, RULE_PURGE];

#[derive(BorshSerialize, BorshDeserialize, Debug, Clone, PartialEq, Eq)]
pub(crate) struct IntentIndexEntry {
    pub(crate) node_id: String,
    pub(crate) effect_seq: u64,
    pub(crate) response_digest: String,
}

#[derive(BorshSerialize, BorshDeserialize, Debug, Clone, PartialEq, Eq)]
struct IntentLogRecord {
    scope: String,
    intent_id: String,
    node_id: String,
    effect_seq: u64,
    response_digest: String,
}

struct IntentDurable {
    index: HashMap<String, HashMap<String, IntentIndexEntry>>,
    log_len: u64,
}

#[derive(BorshSerialize, BorshDeserialize)]
struct StoreMeta {
    magic: [u8; 8],
    head_checkpoint_hash: [u8; 32],
    head_log_seq: u64,
}

#[derive(Clone, Debug)]
struct EchoSlot {
    id: String,
    content: String,
    tags: Vec<String>,
}

/// Shared gate-admission tracker across store replay, origin lookup, effect proof, and mesh fold.
#[derive(Clone, Default)]
pub(crate) struct GateAdmissionTracker {
    propose_at: HashMap<u64, Propose>,
    gates_for: HashMap<u64, Vec<(u64, GateRecord)>>,
    propose_log: HashMap<u64, u64>,
    gate_log: HashMap<u64, u64>,
    gate_seq: u64,
}

/// One recorded supersession hop, in log order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupersedeHop {
    /// Node that was superseded.
    pub id: String,
    /// Node that replaced `id`.
    pub superseded_by: String,
    /// Log seq of the frame that recorded the hop.
    pub frame_seq: u64,
    /// Chain hash of that frame.
    pub frame_hash: [u8; 32],
    /// `SupersedeNode` for a retire op, `supersedes` for a typed edge.
    pub recorded_as: &'static str,
}

/// Creating frame of one node, plus the supersession chain that names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedOrigin {
    /// Log seq of the first admitted `UpsertNode` for this id.
    pub frame_seq: u64,
    /// Frame kind byte (`KIND_STORE_WRITE`).
    pub frame_kind: u8,
    /// Chain hash of the creating frame.
    pub frame_hash: [u8; 32],
    /// `payload_blake3` of the creating frame.
    pub payload_blake3: [u8; 32],
    /// Log seq of the admitting `PROPOSE`, when present.
    pub propose_frame_seq: Option<u64>,
    /// Log seq of the admitting `GATE`, when present.
    pub gate_frame_seq: Option<u64>,
    /// Log seq of the admitting `EFFECT`, when present.
    pub effect_frame_seq: Option<u64>,
    /// Node record carried by the creating frame.
    pub record: NodeRecord,
    /// Recorded supersession hops in the connected component of this node.
    pub supersede_chain: Vec<SupersedeHop>,
}

/// The STRATA-native memory store.
pub struct StrataStore {
    dir: PathBuf,
    log_dir: PathBuf,
    log: StrataLog,
    gate_log: StrataEventLog,
    policy: Policy,
    nodes: BTreeMap<String, NodeRecord>,
    origins: BTreeMap<String, u64>,
    intentions: BTreeMap<String, IntentionRecord>,
    edges: Vec<ConnectionRecord>,
    forward: HashMap<String, Vec<usize>>,
    reverse: HashMap<String, Vec<usize>>,
    fsrs: State,
    review_events: Vec<(u64, [u8; 32], CardEvent)>,
    last_card_event: HashMap<u64, u64>,
    reviewed_at: HashMap<u64, i64>,
    checkpoints: Vec<Checkpoint>,
    orphan_writes: u64,
    tool_call_open: bool,
    call_admitted: HashSet<String>,
    retire_rules: HashMap<u64, &'static str>,
    upserts: BTreeMap<String, Vec<(u64, NodeRecord)>>,
    anchors: AnchorIndex,
    effect_index: EffectIndex,
    node_canonical_index: HashMap<String, HashMap<[u8; 32], String>>,
    intent_index: HashMap<String, HashMap<String, IntentIndexEntry>>,
    intent_log_len: u64,
    echo_index: HashMap<String, HashMap<String, Vec<EchoSlot>>>,
    backfill_history: Vec<(BackfillReceipt, u64)>,
    backfill_pairs: HashSet<(String, String)>,
    mesh: mesh::MeshSide,
    head_clock_ms_cache: i64,
    tag_index: HashMap<String, BTreeSet<String>>,
    algo_version: u32,
    strict_provenance: bool,
    replay_tracker: GateAdmissionTracker,
    replay_pending: HashMap<[u8; 32], VecDeque<u64>>,
    replay_imported_ids: HashMap<u64, String>,
    checkpoint_segments: Vec<(u64, u32)>,
    last_replayed_seq: u64,
}

struct StagedOpItem {
    op: StoreOp,
    action_kind_code: u8,
    context: Vec<u64>,
    params_hash: Option<[u8; 32]>,
    skip_live_validation: bool,
}

struct PlannedOp {
    op: StoreOp,
    action_hash: [u8; 32],
    effect_seq: u64,
    rule: Option<&'static str>,
    data_idx: usize,
    fresh_id: Option<String>,
}

impl StrataStore {}
