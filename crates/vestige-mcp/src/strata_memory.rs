//! `MemoryStore` adapter over [`strata::store::StrataStore`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use serde_json::{Value, json};
use strata::store::{
    AdmissionContext, AnchorRecord, BackfillAdjustment, BackfillReceipt, ConnectionRecord,
    EdgeKind, EffectAction, EffectProof, IngestInput as StoreIngestInput,
    IntentionRecord as StoreIntention, NodeRecord, NodeWrite, Refold, RetireReceipt, SourceKey,
    StoreError, StrataStore, VALID_FOREVER_MS,
};
use vestige_core::advanced::MergeOperation;
use vestige_core::advanced::retroactive_backfill::SalienceChange;
use vestige_core::codebase::{AnchorStatus, CodeAnchor};
use vestige_core::intention_graph::Command;
use vestige_core::storage::{
    ActorMutationOutcome, CompositionEventRecord, ConnectionRecord as VestigeEdge,
    ConsolidationHistoryRecord, CoverageSnapshot, Domain, DurableCounterfactualReplay,
    EndorsementEventRecord, HANDLE_REQUIRED_DETAIL, HandleKind, HandleResolution, HealthStatus,
    HygieneNodeSummary, HygieneSnapshot, IntentionRecord as CoreIntention, MAX_CANDIDATES,
    MemoryEdge, MemoryRecord, MemoryStoreError, MemoryStoreResult, MemoryStoreSend, ModelSignature,
    NeverComposedCandidate, PurgeReport, ReceiptAttestationStatus, RetireOutcome,
    RetrievalReplayCapsuleSummary, SchedulingState, SearchQuery, SearchResult as StoreSearchResult,
    StateTransitionRecord, Storage, StorageError, StoreStats, StoredWalkReceipt, TagVocabulary,
    WalCheckpointMode, WalCheckpointStatus,
};
use vestige_core::{
    AgentRunSummary, BlastAffected, BlastReport, ConsolidationResult, DecayRisk,
    DreamHistoryRecord, IngestInput, KnowledgeNode, MemoryStats, MemoryTraceEvent, MergePolicy,
    Rating, RecallInput, Receipt, ReceiptMutation, SecretFinding, SecretPolicy, SourceEnvelope,
    WriteSource, scan_secrets,
};

pub mod ghostlink;

const Q32_SCALE: f64 = 4_294_967_296.0;
const RECEIPT_PREFIX: &str = "eff-";
const STRATA_REPLAY_BOUNDARY: &str = "Replay re-derives state from the Strata log and compares it to the receipt. A match checks the log; it is not a claim about the world.";
const PROMOTE_RATING: u8 = 4;
const DEMOTE_RATING: u8 = 1;
const MERGE_POLICY_FILE: &str = "merge-policy.json";
const MAINTENANCE_STAMPS: &str = "maintenance-stamps.json";
const FOREGROUND_GRACE: Duration = Duration::from_millis(25);
const MAX_BACKGROUND_YIELD: Duration = Duration::from_secs(2);

fn salience_receipt_json(r: &BackfillReceipt) -> Value {
    json!({
        "receipt_id": r.receipt_id,
        "memory_id": r.memory_id,
        "trigger_id": r.trigger_id,
        "shared_entity": r.shared_entity,
        "reason": r.reason,
        "old_score": q32(r.old_stability_q),
        "new_score": q32(r.new_stability_q),
        "old_stability_q": r.old_stability_q,
        "new_stability_q": r.new_stability_q,
        "timestamp_ms": r.timestamp_ms,
        "timestamp": ms_to_dt(r.timestamp_ms).to_rfc3339(),
        "undo_of": r.undo_of,
    })
}

fn node_field_mismatches(id: &str, live: &NodeRecord, folded: &NodeRecord) -> Vec<String> {
    [
        (live.content != folded.content, "content"),
        (live.node_type != folded.node_type, "node_type"),
        (live.tags != folded.tags, "tags"),
        (live.scope != folded.scope, "scope"),
        (live.kernel_id != folded.kernel_id, "kernel_id"),
        (live.created_at_ms != folded.created_at_ms, "created_at_ms"),
        (live.valid_from_ms != folded.valid_from_ms, "valid_from_ms"),
        (
            live.valid_until_ms != folded.valid_until_ms,
            "valid_until_ms",
        ),
        (live.superseded_by != folded.superseded_by, "superseded_by"),
    ]
    .into_iter()
    .filter(|&(diff, _)| diff)
    .map(|(_, field)| format!("node:{id}:{field}"))
    .collect()
}

pub fn is_strata_backend(storage: &Storage) -> bool {
    storage.is_strata() || storage.is_strata_log()
}

pub fn open(dir: impl AsRef<Path>) -> Result<Arc<Storage>, StorageError> {
    let memory = Arc::new(StrataMemory::open(dir)?);
    register_open(&memory);
    Ok(memory)
}

pub fn open_with_serve_lock(
    dir: impl AsRef<Path>,
    serve_lock: Arc<std::fs::File>,
) -> Result<Arc<Storage>, StorageError> {
    let memory = Arc::new(StrataMemory::open_with_policy_and_lock(
        dir,
        strata::store::default_policy(),
        Some(serve_lock),
    )?);
    register_open(&memory);
    Ok(memory)
}

static OPEN_LOGS: Mutex<Vec<(PathBuf, Weak<StrataMemory>)>> = Mutex::new(Vec::new());

pub(crate) fn register_open(memory: &Arc<StrataMemory>) {
    let mut open = OPEN_LOGS.lock().unwrap_or_else(PoisonError::into_inner);
    open.retain(|(_, weak)| weak.strong_count() > 0);
    open.push((memory.log_dir.clone(), Arc::downgrade(memory)));
}

pub fn reuse_duplicate_echo(
    storage: &Storage,
    scope: &str,
    original: &str,
    content: &str,
    tags: &[String],
) -> Option<String> {
    live_memory(storage).and_then(|m| {
        m.lock()
            .reuse_duplicate_echo(scope, original, content, tags)
    })
}

pub fn with_store<R>(
    storage: &Storage,
    f: impl FnOnce(&mut StrataStore) -> R,
) -> Result<R, String> {
    let memory =
        live_memory(storage).ok_or_else(|| "strata log is not open in this process".to_string())?;
    let mut guard = memory.lock();
    Ok(f(&mut guard))
}

/// Retires `old_id` with `superseded_by = Some(new_id)` directly on Strata
/// instead of pointing `superseded_by` at a synthetic `system:retire-anchor`.
/// Returns `Ok(true)` if retired via Strata, `Ok(false)` on non-Strata backends.
pub fn supersede_with_successor(
    storage: &Storage,
    old_id: &str,
    new_id: &str,
) -> Result<bool, String> {
    let Some(memory) = live_memory(storage) else {
        return Ok(false);
    };
    let mut store = memory.lock();
    let Some(record) = store.get_node(old_id) else {
        return Err(format!("not found: {old_id}"));
    };
    if !record.is_live() {
        return Err(format!("{old_id} is already retired"));
    }
    let ctx = AdmissionContext {
        rule_id: Some(strata::store::RULE_SUPPRESS.to_string()),
        confirm: false,
        human_confirmed: false,
    };
    let receipt = store
        .retire(old_id, new_id, &ctx)
        .map_err(|e| e.to_string())?;
    if receipt.rule_id != Some(strata::store::RULE_SUPPRESS) {
        return Err(format!(
            "{} retire was not admitted under {}",
            strata::store::RULE_SUPPRESS,
            strata::store::RULE_SUPPRESS
        ));
    }
    let compositions: Vec<String> = store
        .nodes()
        .into_iter()
        .filter(|r| {
            r.is_live()
                && strata::store::composition_pair(r)
                    .is_some_and(|(a, b)| a == old_id || b == old_id)
        })
        .map(|r| r.id)
        .collect();
    for comp in compositions {
        let _ = retire_live(&mut store, &comp, strata::store::RULE_SUPPRESS, false);
    }
    Ok(true)
}

pub fn read_store<T>(storage: &Storage, f: impl FnOnce(&StrataStore) -> T) -> Option<T> {
    let memory = live_memory(storage)?;
    let store = memory.lock();
    Some(f(&store))
}

pub fn head_seq(storage: &Storage) -> Option<u64> {
    read_store(storage, |store| store.log().head().last_acked_seq)
}

fn live_memory(storage: &Storage) -> Option<Arc<StrataMemory>> {
    if !is_strata_backend(storage) {
        return None;
    }
    let path = storage.db_path().to_path_buf();
    let mut open = OPEN_LOGS.lock().unwrap_or_else(PoisonError::into_inner);
    open.retain(|(_, weak)| weak.strong_count() > 0);
    open.iter()
        .find(|(log_dir, _)| log_dir == &path)
        .and_then(|(_, weak)| weak.upgrade())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogCheck {
    pub segments: u32,
    pub sealed_segments: u32,
    pub frames: u64,
}

pub fn verify_log(storage: &Storage) -> Result<LogCheck, String> {
    let memory =
        live_memory(storage).ok_or_else(|| "strata log is not open in this process".to_string())?;
    memory
        .lock()
        .log()
        .verify_log()
        .map(|r| LogCheck {
            segments: r.segments,
            sealed_segments: r.sealed_segments,
            frames: r.frames,
        })
        .map_err(|err| err.to_string())
}

pub fn execute_node_provenance(storage: &Storage, args: Option<&Value>) -> Result<Value, String> {
    let id = args
        .and_then(|v| v.get("memoryId").or_else(|| v.get("id")))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .ok_or("provenance requires memoryId")?;
    let memory = live_memory(storage)
        .ok_or_else(|| "provenance: strata log is not open in this process".to_string())?;
    let store = memory.lock();
    let origin = store.recorded_origin(id).map_err(|err| err.to_string())?;
    let current = store.get_node(id);
    let timestamps_json = |r: &NodeRecord| {
        json!({
            "createdAtMs": r.created_at_ms,
            "validFromMs": r.valid_from_ms,
            "validUntilMs": (r.valid_until_ms != VALID_FOREVER_MS).then_some(r.valid_until_ms),
        })
    };
    let Some(origin) = origin else {
        if let Some(r) = current.filter(retrievable) {
            return Ok(json!({
                "view": "provenance",
                "status": "completed",
                "found": true,
                "memoryId": r.id,
                "origin": {
                    "kind": "v3_import",
                    "note": "Imported from a v3 store by the upgrade. The signed migration receipt covers it; no admitted write frame exists for it on this log.",
                    "actor": Value::Null,
                    "timestamps": timestamps_json(&r),
                    "record": {
                        "id": r.id,
                        "scope": r.scope,
                        "content": r.content,
                        "nodeType": r.node_type,
                        "tags": r.tags,
                        "kernelId": r.kernel_id,
                    },
                },
                "supersedeChain": [],
            }));
        }
        return Ok(
            json!({ "view": "provenance", "status": "completed", "found": false, "memoryId": id }),
        );
    };
    let hidden = current
        .as_ref()
        .and_then(|r| r.superseded_by.as_deref())
        .is_some_and(|succ| store.node_record(succ).is_none());
    let r = &origin.record;
    let chain: Vec<Value> = origin
        .supersede_chain
        .iter()
        .map(|hop| {
            json!({
                "id": hop.id,
                "supersededBy": hop.superseded_by,
                "frameSeq": hop.frame_seq,
                "frameHash": hex32(&hop.frame_hash),
                "recordedAs": hop.recorded_as,
            })
        })
        .collect();
    Ok(json!({
        "view": "provenance",
        "status": "completed",
        "found": true,
        "memoryId": r.id,
        "origin": {
            "frame": {
                "seq": origin.frame_seq,
                "kind": origin.frame_kind,
                "kindName": "STORE_WRITE",
                "op": "UpsertNode",
                "frameHash": hex32(&origin.frame_hash),
                "payloadBlake3": hex32(&origin.payload_blake3),
                "proposeSeq": origin.propose_frame_seq,
                "gateSeq": origin.gate_frame_seq,
                "effectSeq": origin.effect_frame_seq,
            },
            "actor": Value::Null,
            "timestamps": timestamps_json(r),
            "source": Value::Null,
            "record": {
                "id": r.id,
                "scope": r.scope,
                "content": if hidden { Value::Null } else { json!(r.content) },
                "withheld": hidden,
                "nodeType": r.node_type,
                "tags": r.tags,
                "kernelId": r.kernel_id,
            },
        },
        "supersedeChain": chain,
    }))
}

fn hex32(bytes: &[u8; 32]) -> String {
    bytes.iter().fold(String::with_capacity(64), |mut out, b| {
        let _ = write!(out, "{b:02x}");
        out
    })
}

tokio::task_local! {
    static BACKGROUND: BackgroundWork;
}

#[derive(Clone, Default)]
pub struct BackgroundWork {
    yielded_ns: Arc<AtomicU64>,
}

impl BackgroundWork {
    fn add(&self, waited: Duration) {
        let ns = u64::try_from(waited.as_nanos()).unwrap_or(u64::MAX);
        self.yielded_ns.fetch_add(ns, Ordering::Relaxed);
    }

    fn yielded(&self) -> Duration {
        Duration::from_nanos(self.yielded_ns.load(Ordering::Relaxed))
    }
}

pub async fn as_background<F: std::future::Future>(future: F) -> F::Output {
    BACKGROUND.scope(BackgroundWork::default(), future).await
}

pub fn current_background() -> Option<BackgroundWork> {
    BACKGROUND.try_with(Clone::clone).ok()
}

pub fn run_as_background<R>(work: Option<BackgroundWork>, f: impl FnOnce() -> R) -> R {
    match work {
        Some(work) => BACKGROUND.sync_scope(work, f),
        None => f(),
    }
}

pub fn background_yielded() -> Duration {
    BACKGROUND
        .try_with(BackgroundWork::yielded)
        .unwrap_or_default()
}

pub(crate) struct StoreGuard<'a> {
    guard: std::sync::MutexGuard<'a, StrataStore>,
    _foreground: Option<ForegroundTicket<'a>>,
}

impl std::ops::Deref for StoreGuard<'_> {
    type Target = StrataStore;
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl std::ops::DerefMut for StoreGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}

struct ForegroundTicket<'a>(&'a StrataMemory);

impl<'a> ForegroundTicket<'a> {
    fn enter(memory: &'a StrataMemory) -> Self {
        memory.foreground.fetch_add(1, Ordering::AcqRel);
        Self(memory)
    }
}

impl Drop for ForegroundTicket<'_> {
    fn drop(&mut self) {
        let memory = self.0;
        let at = u64::try_from(memory.opened.elapsed().as_nanos())
            .unwrap_or(u64::MAX)
            .max(1);
        memory.foreground_released_ns.store(at, Ordering::Release);
        memory.foreground.fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct StrataMemory {
    data_dir: PathBuf,
    log_dir: PathBuf,
    store: Mutex<StrataStore>,
    foreground: AtomicUsize,
    foreground_released_ns: AtomicU64,
    opened: Instant,
    actor: Mutex<Option<String>>,
    merge_policy: Mutex<Option<MergePolicy>>,
    _serve_lock: Option<Arc<std::fs::File>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditKind {
    Memory,
    Intention,
}

#[derive(Debug, Clone)]
pub struct AuditRecord {
    pub id: String,
    pub kind: AuditKind,
    pub retired: bool,
    pub created_at: DateTime<Utc>,
    pub texts: Vec<String>,
}

pub fn secret_audit_records(storage: &Storage) -> Option<Vec<AuditRecord>> {
    live_memory(storage).map(|m| m.audit_records())
}

pub fn node_scopes(storage: &Storage) -> Option<HashMap<String, String>> {
    live_memory(storage).map(|m| m.node_scopes())
}

impl StrataMemory {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, StorageError> {
        Self::open_with_policy(dir, strata::store::default_policy())
    }

    pub fn open_with_policy(
        dir: impl AsRef<Path>,
        policy: strata::gate::Policy,
    ) -> Result<Self, StorageError> {
        Self::open_with_policy_and_lock(dir, policy, None)
    }

    pub fn open_with_policy_and_lock(
        dir: impl AsRef<Path>,
        policy: strata::gate::Policy,
        serve_lock: Option<Arc<std::fs::File>>,
    ) -> Result<Self, StorageError> {
        let data_dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&data_dir)?;
        let acquired_lock = match serve_lock {
            Some(lock) => lock,
            None => match crate::attach::try_serve_lock(&data_dir)? {
                Some(file) => Arc::new(file),
                None => {
                    return Err(StorageError::Init(format!(
                        "strata store at {} is locked by another live writer (.serve.lock)",
                        data_dir.display()
                    )));
                }
            },
        };
        let mut store = StrataStore::open_with_policy(&data_dir, policy).map_err(map_store)?;
        store.enable_strict_provenance();
        Ok(Self {
            log_dir: data_dir.join("log"),
            data_dir,
            store: Mutex::new(store),
            foreground: AtomicUsize::new(0),
            foreground_released_ns: AtomicU64::new(0),
            opened: Instant::now(),
            actor: Mutex::new(None),
            merge_policy: Mutex::new(None),
            _serve_lock: Some(acquired_lock),
        })
    }

    fn maintenance_stamp(&self, key: &str) -> Option<DateTime<Utc>> {
        let raw = std::fs::read(self.data_dir.join(MAINTENANCE_STAMPS)).ok()?;
        let stamps: Value = serde_json::from_slice(&raw).ok()?;
        DateTime::from_timestamp_millis(stamps.get(key)?.as_i64()?)
    }

    fn record_maintenance_stamp(&self, key: &str, at: DateTime<Utc>) -> std::io::Result<()> {
        let path = self.data_dir.join(MAINTENANCE_STAMPS);
        let mut stamps = std::fs::read(&path)
            .ok()
            .and_then(|raw| serde_json::from_slice::<Value>(&raw).ok())
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({}));
        let at_ms = at.timestamp_millis();
        if stamps
            .get(key)
            .and_then(Value::as_i64)
            .is_some_and(|prev| prev >= at_ms)
        {
            return Ok(());
        }
        if let Some(obj) = stamps.as_object_mut() {
            obj.insert(key.to_string(), json!(at_ms));
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec(&stamps)?)?;
        std::fs::rename(&tmp, &path)
    }

    fn lock(&self) -> StoreGuard<'_> {
        let foreground = if let Ok(work) = BACKGROUND.try_with(Clone::clone) {
            self.yield_to_foreground(&work);
            None
        } else {
            Some(ForegroundTicket::enter(self))
        };
        StoreGuard {
            guard: self.store.lock().unwrap_or_else(PoisonError::into_inner),
            _foreground: foreground,
        }
    }

    fn yield_to_foreground(&self, work: &BackgroundWork) {
        let started = Instant::now();
        let mut yielded = false;
        while started.elapsed() < MAX_BACKGROUND_YIELD && self.foreground_busy() {
            yielded = true;
            std::thread::sleep(Duration::from_millis(1));
        }
        if yielded {
            work.add(started.elapsed());
        }
    }

    fn foreground_busy(&self) -> bool {
        if self.foreground.load(Ordering::Acquire) > 0 {
            return true;
        }
        let released = self.foreground_released_ns.load(Ordering::Acquire);
        released != 0
            && Duration::from_nanos(
                u64::try_from(self.opened.elapsed().as_nanos())
                    .unwrap_or(u64::MAX)
                    .saturating_sub(released),
            ) < FOREGROUND_GRACE
    }

    fn nodes(&self) -> Vec<NodeRecord> {
        self.lock()
            .nodes()
            .into_iter()
            .filter(NodeRecord::is_live)
            .collect()
    }

    fn node_scopes(&self) -> HashMap<String, String> {
        self.lock()
            .nodes()
            .into_iter()
            .filter(retrievable)
            .map(|r| (r.id, r.scope))
            .collect()
    }

    fn audit_records(&self) -> Vec<AuditRecord> {
        let store = self.lock();
        let mut rows: Vec<AuditRecord> = store
            .nodes()
            .iter()
            .map(|r| {
                let mut texts = vec![r.content.clone(), r.node_type.clone(), r.scope.clone()];
                texts.extend(r.tags.iter().cloned());
                if let Some(s) = r.source.as_ref() {
                    texts.extend([s.system.clone(), s.project.clone(), s.id.clone()]);
                }
                AuditRecord {
                    id: r.id.clone(),
                    kind: AuditKind::Memory,
                    retired: !r.is_live(),
                    created_at: ms_to_dt(r.created_at_ms),
                    texts,
                }
            })
            .collect();
        rows.extend(store.intentions().iter().map(|r| {
            let mut texts = vec![r.content.clone(), r.trigger_data.clone()];
            texts.extend(r.notes.clone());
            texts.extend(r.source_data.clone());
            texts.extend(r.scope.clone());
            texts.extend(r.tags.iter().cloned());
            AuditRecord {
                id: r.id.clone(),
                kind: AuditKind::Intention,
                retired: false,
                created_at: ms_to_dt(r.created_at_ms),
                texts,
            }
        }));
        rows.sort_by(|a, b| a.created_at.cmp(&b.created_at).then(a.id.cmp(&b.id)));
        rows
    }
}

fn map_store(err: StoreError) -> StorageError {
    match err {
        StoreError::Denied { propose_seq } => {
            StorageError::Init(format!("gate_denied: propose_seq {propose_seq}"))
        }
        StoreError::Held { propose_seq } => {
            StorageError::Init(format!("gate_held: propose_seq {propose_seq}"))
        }
        StoreError::NotFound(msg) => StorageError::NotFound(msg),
        StoreError::InvalidInput(msg) => StorageError::Init(msg),
        StoreError::Io(err) => StorageError::Io(err),
        other => StorageError::Database(other.to_string()),
    }
}

fn similarity(op: &str) -> StorageError {
    StorageError::Refused(format!(
        "similarity_disabled: {op}: embeddings, cosine, BM25, FTS, Jaccard, and keyword or name matching are not Strata operations; pass an exact handle"
    ))
}

pub fn withheld_message(what: &str) -> String {
    format!(
        "unavailable_in_4_0: {what} is withheld on Strata in Vestige 4.0. The log is append-only, so it can hide a memory but cannot erase its bytes yet, and this call must not claim erasure. Use memory with action='demote' to lower a memory's retrieval strength."
    )
}

fn withheld(what: &str) -> StorageError {
    StorageError::Refused(withheld_message(what))
}

fn pending(op: &str) -> StorageError {
    StorageError::Refused(format!(
        "pending_strata: {op} is not admitted on the Strata log yet"
    ))
}

fn projection_scope(scope: &str) -> Result<&str, StorageError> {
    if scope.is_empty()
        || scope.len() > 200
        || scope.chars().any(char::is_control)
        || scope.trim().is_empty()
    {
        return Err(StorageError::InvalidScope(
            "expected a non-empty identifier of at most 200 visible characters".into(),
        ));
    }
    Ok(scope)
}

fn projection_durable(record: &NodeRecord) -> bool {
    matches!(record.node_type.as_str(), "decision" | "pattern")
        || (matches!(record.node_type.as_str(), "fact" | "note")
            && record.tags.iter().any(|t| {
                matches!(
                    t.to_ascii_lowercase().as_str(),
                    "rule" | "preference" | "convention"
                )
            }))
}

fn projection_rank(node_type: &str) -> u8 {
    match node_type {
        "decision" => 0,
        "pattern" => 1,
        _ => 2,
    }
}

fn sim_async(op: &str) -> MemoryStoreError {
    MemoryStoreError::Refused(similarity(op).to_string())
}

fn pending_async(op: &str) -> MemoryStoreError {
    MemoryStoreError::Refused(pending(op).to_string())
}

fn dt_ms(ms: i64) -> Result<DateTime<Utc>, StorageError> {
    DateTime::from_timestamp_millis(ms)
        .ok_or_else(|| StorageError::Init(format!("intention timestamp {ms} is out of range")))
}

fn dt_ms_opt(ms: Option<i64>) -> Result<Option<DateTime<Utc>>, StorageError> {
    ms.map(dt_ms).transpose()
}

fn stored_intention(i: &CoreIntention) -> StoreIntention {
    StoreIntention {
        id: i.id.clone(),
        content: i.content.clone(),
        trigger_type: i.trigger_type.clone(),
        trigger_data: i.trigger_data.clone(),
        priority: i.priority,
        status: i.status.clone(),
        created_at_ms: i.created_at.timestamp_millis(),
        deadline_ms: i.deadline.map(|t| t.timestamp_millis()),
        fulfilled_at_ms: i.fulfilled_at.map(|t| t.timestamp_millis()),
        reminder_count: i.reminder_count,
        last_reminded_at_ms: i.last_reminded_at.map(|t| t.timestamp_millis()),
        notes: i.notes.clone(),
        tags: i.tags.clone(),
        related_memories: i.related_memories.clone(),
        snoozed_until_ms: i.snoozed_until.map(|t| t.timestamp_millis()),
        source_type: i.source_type.clone(),
        source_data: i.source_data.clone(),
        scope: i.scope.clone(),
    }
}

fn core_intention(r: &StoreIntention) -> Result<CoreIntention, StorageError> {
    Ok(CoreIntention {
        id: r.id.clone(),
        content: r.content.clone(),
        trigger_type: r.trigger_type.clone(),
        trigger_data: r.trigger_data.clone(),
        priority: r.priority,
        status: r.status.clone(),
        created_at: dt_ms(r.created_at_ms)?,
        deadline: dt_ms_opt(r.deadline_ms)?,
        fulfilled_at: dt_ms_opt(r.fulfilled_at_ms)?,
        reminder_count: r.reminder_count,
        last_reminded_at: dt_ms_opt(r.last_reminded_at_ms)?,
        notes: r.notes.clone(),
        tags: r.tags.clone(),
        related_memories: r.related_memories.clone(),
        snoozed_until: dt_ms_opt(r.snoozed_until_ms)?,
        source_type: r.source_type.clone(),
        source_data: r.source_data.clone(),
        scope: r.scope.clone(),
    })
}

fn stored_anchor(a: &CodeAnchor) -> AnchorRecord {
    AnchorRecord {
        id: a.id.clone(),
        node_id: a.node_id.clone(),
        file_path: a.file_path.clone(),
        symbol: a.symbol.clone(),
        symbol_kind: a.symbol_kind.clone(),
        start_line: a.start_line,
        end_line: a.end_line,
        span_lines: a.span_lines,
        content_hash: a.content_hash.clone(),
        captured_at_ms: a.captured_at.timestamp_millis(),
        last_verified_at_ms: a.last_verified_at.map(|at| at.timestamp_millis()),
        last_status: a.last_status.map(|s| s.as_str().to_string()),
    }
}

fn core_anchor(r: &AnchorRecord) -> CodeAnchor {
    CodeAnchor {
        id: r.id.clone(),
        node_id: r.node_id.clone(),
        file_path: r.file_path.clone(),
        symbol: r.symbol.clone(),
        symbol_kind: r.symbol_kind.clone(),
        start_line: r.start_line,
        end_line: r.end_line,
        span_lines: r.span_lines,
        content_hash: r.content_hash.clone(),
        captured_at: ms_to_dt(r.captured_at_ms),
        last_verified_at: r.last_verified_at_ms.map(ms_to_dt),
        last_status: r
            .last_status
            .as_deref()
            .and_then(AnchorStatus::parse_status),
    }
}

fn is_prospective(row: &CoreIntention) -> bool {
    row.source_type != crate::intention_graph_log::SOURCE
}

fn sort_intentions(mut rows: Vec<CoreIntention>) -> Vec<CoreIntention> {
    rows.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then(a.created_at.cmp(&b.created_at))
            .then(a.id.cmp(&b.id))
    });
    rows
}

fn retire_live(
    store: &mut StrataStore,
    id: &str,
    rule: &'static str,
    confirm: bool,
) -> Result<RetireReceipt, StorageError> {
    let Some(record) = store.get_node(id) else {
        return Err(StorageError::NotFound(id.to_string()));
    };
    if !record.is_live() {
        return Err(StorageError::NotFound(format!("{id} is already retired")));
    }
    let scope = record.scope;
    let anchor = store
        .ingest_in_scope(
            StoreIngestInput {
                content: ".".into(),
                source: Some(SourceKey {
                    system: "system:retire-anchor".into(),
                    project: scope.clone(),
                    id: id.to_string(),
                }),
                source_updated_at_ms: None,
                node_type: "fact".into(),
                tags: Vec::new(),
                created_at_ms: Some(0),
                valid_from_ms: None,
                valid_until_ms: None,
            },
            &scope,
        )
        .map_err(map_store)?;
    let ctx = AdmissionContext {
        rule_id: Some(rule.to_string()),
        confirm,
        human_confirmed: false,
    };
    let receipt = store.retire(id, &anchor, &ctx).map_err(map_store)?;
    if receipt.rule_id != Some(rule) {
        return Err(StorageError::Init(format!(
            "{rule} retire was not admitted under {rule}"
        )));
    }
    store.retire(&anchor, id, &ctx).map_err(map_store)?;
    Ok(receipt)
}

fn is_mem_id(id: &str) -> bool {
    id.strip_prefix("mem-")
        .is_some_and(|rest| rest.len() == 16 && rest.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn is_memory_id(id: &str) -> bool {
    uuid::Uuid::parse_str(id).is_ok() || is_mem_id(id)
}

fn normalize_scope(scope: &str) -> Result<&str, StorageError> {
    let normalized = scope.trim();
    if normalized.is_empty() || normalized.len() > 200 || normalized.chars().any(char::is_control) {
        return Err(StorageError::InvalidScope(
            "expected a non-empty identifier of at most 200 visible characters".into(),
        ));
    }
    Ok(normalized)
}

fn ms_to_dt(ms: i64) -> DateTime<Utc> {
    DateTime::from_timestamp_millis(ms).unwrap_or(DateTime::UNIX_EPOCH)
}

fn i64_to_f64(v: i64) -> f64 {
    let hi = i32::try_from(v >> 32).unwrap_or(0);
    let lo = u32::try_from(v & 0xFFFF_FFFF).unwrap_or(0);
    f64::from(hi) * Q32_SCALE + f64::from(lo)
}

fn u64_to_f64(v: u64) -> f64 {
    let hi = u32::try_from(v >> 32).unwrap_or(u32::MAX);
    let lo = u32::try_from(v & 0xFFFF_FFFF).unwrap_or(0);
    f64::from(hi) * Q32_SCALE + f64::from(lo)
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "value is finite and clamped inside representable i64 bounds"
)]
fn f64_to_i64_clamped(v: f64) -> i64 {
    if !v.is_finite() {
        return 0;
    }
    let rounded = v.round();
    if rounded >= 9_223_372_036_854_774_784.0 {
        i64::MAX
    } else if rounded <= -9_223_372_036_854_775_808.0 {
        i64::MIN
    } else {
        rounded as i64
    }
}

fn q32(q: i64) -> f64 {
    let hi = i32::try_from(q >> 32).unwrap_or(0);
    let lo = u32::try_from(q & 0xFFFF_FFFF).unwrap_or(0);
    f64::from(hi) + f64::from(lo) / Q32_SCALE
}

fn retrievability_of(store: &StrataStore, id: &str) -> f64 {
    store.retrievability(id).ok().flatten().unwrap_or(0.0)
}

fn retrievability_at_of(store: &StrataStore, id: &str, as_of: i64) -> f64 {
    store
        .retrievability_at(id, as_of)
        .ok()
        .flatten()
        .unwrap_or(0.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclaredLink {
    DerivedFrom,
    EvidenceOf,
    Closes,
    Supersedes,
    Reopened,
}

impl DeclaredLink {
    pub const NAMES: [&'static str; 5] = [
        "derived_from",
        "evidence_of",
        "closes",
        "supersedes",
        "reopened",
    ];

    pub fn parse(kind: &str) -> Option<Self> {
        match kind {
            "derived_from" => Some(Self::DerivedFrom),
            "evidence_of" => Some(Self::EvidenceOf),
            "closes" => Some(Self::Closes),
            "supersedes" => Some(Self::Supersedes),
            "reopened" => Some(Self::Reopened),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::DerivedFrom => "derived_from",
            Self::EvidenceOf => "evidence_of",
            Self::Closes => "closes",
            Self::Supersedes => "supersedes",
            Self::Reopened => "reopened",
        }
    }

    fn edge(self, new_id: &str, target: &str) -> (EdgeKind, String, String) {
        match self {
            Self::Closes => (EdgeKind::ClosedBy, target.to_string(), new_id.to_string()),
            Self::DerivedFrom => (
                EdgeKind::DerivedFrom,
                new_id.to_string(),
                target.to_string(),
            ),
            Self::EvidenceOf => (EdgeKind::EvidenceOf, new_id.to_string(), target.to_string()),
            Self::Supersedes => (EdgeKind::Supersedes, new_id.to_string(), target.to_string()),
            Self::Reopened => (EdgeKind::Reopened, new_id.to_string(), target.to_string()),
        }
    }
}

pub fn check_links(
    storage: &Storage,
    scope: &str,
    links: &[(DeclaredLink, String)],
) -> Result<(), String> {
    let memory = live_memory(storage)
        .ok_or_else(|| "links need a Strata log open in this process".to_string())?;
    let store = memory.lock();
    let mut seen = BTreeSet::new();
    for (kind, target) in links {
        if !seen.insert((kind.as_str(), target.as_str())) {
            return Err(format!(
                "link {} -> {target} is listed twice",
                kind.as_str()
            ));
        }
        let Some(record) = store.node_record(target) else {
            return Err(format!(
                "link target {target} is not a memory in this store"
            ));
        };
        if !retrievable(record) {
            return Err(format!("link target {target} is retired"));
        }
        if record.scope != scope {
            return Err(format!(
                "link target {target} is in scope '{}', not '{scope}'; links stay within one scope",
                record.scope
            ));
        }
    }
    Ok(())
}

pub fn save_links(
    storage: &Storage,
    new_id: &str,
    links: &[(DeclaredLink, String)],
) -> Result<Vec<Value>, String> {
    let memory = live_memory(storage)
        .ok_or_else(|| "links need a Strata log open in this process".to_string())?;
    let mut store = memory.lock();
    let now = Utc::now().timestamp_millis();
    let mut written = Vec::with_capacity(links.len());
    for (kind, target) in links {
        if target == new_id {
            return Err(format!("{new_id} cannot link to itself"));
        }
        let (edge_kind, source_id, target_id) = kind.edge(new_id, target);
        let edge = ConnectionRecord {
            source_id: source_id.clone(),
            target_id: target_id.clone(),
            strength_milli: 1000,
            link_type: edge_kind.as_str().to_string(),
            meta_sha: None,
            created_at_ms: now,
            activation_count: 0,
        };
        match store.save_connection(&edge) {
            Ok(effect) => written.push(json!({
                "kind": kind.as_str(),
                "edge": edge_kind.as_str(),
                "source": source_id,
                "target": target_id,
                "receiptId": receipt_id_for(effect),
            })),
            Err(err) => {
                return Err(format!(
                    "{new_id} was saved, but its {} link to {target} was not admitted: {}; links written before it: {}",
                    kind.as_str(),
                    map_store(err),
                    Value::Array(written)
                ));
            }
        }
    }
    Ok(written)
}

fn receipt_id_for(seq: u64) -> String {
    format!("{RECEIPT_PREFIX}{seq:016x}")
}

fn parse_receipt_seq(receipt_id: &str) -> Option<u64> {
    u64::from_str_radix(receipt_id.strip_prefix(RECEIPT_PREFIX)?, 16).ok()
}

fn resolve_proof(
    store: &StrataStore,
    receipt_or_node: &str,
) -> Result<Option<EffectProof>, StoreError> {
    if let Some(seq) = parse_receipt_seq(receipt_or_node) {
        store.effect_by_seq(seq)
    } else {
        store.latest_effect(receipt_or_node)
    }
}

fn visible_edge_proofs(
    store: &StrataStore,
    receipt_id: &str,
) -> Result<Vec<EffectProof>, StoreError> {
    let Some(seq) = parse_receipt_seq(receipt_id) else {
        return Ok(Vec::new());
    };
    Ok(store
        .effects_by_seq(seq)?
        .into_iter()
        .filter(|p| p.action == EffectAction::Edge && !edge_proof_hidden(store, p))
        .collect())
}

fn edge_proof_hidden(store: &StrataStore, proof: &EffectProof) -> bool {
    let Some((target, _)) = &proof.edge else {
        return false;
    };
    [proof.node_id.as_str(), target.as_str()]
        .iter()
        .any(|id| store.node_record(id).is_some_and(|r| !retrievable(r)))
}

fn mutation_kind(proof: &EffectProof) -> &'static str {
    match (proof.action, proof.rating) {
        (EffectAction::Create, _) => "created",
        (EffectAction::Rewrite, _) => "rewritten",
        (EffectAction::Edit, _) => "edited",
        (EffectAction::Review, Some(PROMOTE_RATING)) => "promoted",
        (EffectAction::Review, Some(DEMOTE_RATING)) => "demoted",
        (EffectAction::Review, _) => "reviewed",
        (EffectAction::Intention, _) => "intention_upserted",
        (EffectAction::Anchor, _) => "anchor_recorded",
        (EffectAction::AnchorVerdict, _) => "anchor_verified",
        (EffectAction::Edge, _) => "edge_recorded",
        (EffectAction::Backfill, _) => "salience_adjusted",
        (EffectAction::Grant, _) => "writer_granted",
        (EffectAction::Merge, _) => "chain_merged",
        (EffectAction::Conflict, _) => "claim_conflict",
        (EffectAction::Claim, _) => "claim_asserted",
        (EffectAction::Equivocation, _) => "writer_equivocated",
        (EffectAction::PolicyMismatch, _) => "policy_mismatch",
        (EffectAction::IndexMismatch, _) => "index_mismatch",
        (EffectAction::Tombstone, _) => "tombstone",
        (EffectAction::DenyRange, _) => "range_denied",
        (EffectAction::Fork, _) => "identity_forked",
        (EffectAction::Purge, _) => "purged",
    }
}

fn receipt_from_proof(proof: &EffectProof, trust: f64) -> Receipt {
    let mut note = format!(
        "digest={} event_seq={} effect_seq={}",
        hex32(&proof.payload_digest),
        proof.data_seq,
        proof.effect_seq
    );
    if let Some(rating) = proof.rating {
        let _ = write!(note, " rating={rating}");
    }
    if proof.action == EffectAction::Edit {
        note.push_str(" rule=edit");
    }
    if let Some((target, kind)) = &proof.edge {
        let _ = write!(note, " edge={kind} target={target}");
    }
    Receipt {
        receipt_id: receipt_id_for(proof.effect_seq),
        retrieved: vec![proof.node_id.clone()],
        suppressed: Vec::new(),
        activation_path: Vec::new(),
        trust_floor: trust,
        decay_risk: DecayRisk::from_trust_floor(trust),
        mutations: vec![ReceiptMutation {
            id: proof.node_id.clone(),
            kind: mutation_kind(proof).to_string(),
            note: Some(note),
        }],
        evidence: None,
        actor: None,
    }
}

fn receipt_from_edge_batch(store: &StrataStore, proofs: &[EffectProof]) -> Option<Receipt> {
    let mut receipt: Option<Receipt> = None;
    for proof in proofs {
        let trust = retrievability_of(store, &proof.node_id);
        let one = receipt_from_proof(proof, trust);
        if let Some(all) = receipt.as_mut() {
            if !all.retrieved.contains(&proof.node_id) {
                all.retrieved.push(proof.node_id.clone());
            }
            all.mutations.extend(one.mutations);
            if trust < all.trust_floor {
                all.trust_floor = trust;
                all.decay_risk = DecayRisk::from_trust_floor(trust);
            }
        } else {
            receipt = Some(one);
        }
    }
    receipt
}

fn strata_receipt(store: &StrataStore, proof: &EffectProof) -> Receipt {
    receipt_from_proof(proof, retrievability_of(store, &proof.node_id))
}

fn listed_memory_effect(store: &StrataStore, proof: &EffectProof) -> bool {
    let live = |id: &str| store.node_record(id).is_some_and(retrievable);
    match proof.action {
        EffectAction::Create
        | EffectAction::Rewrite
        | EffectAction::Edit
        | EffectAction::Review
        | EffectAction::Backfill => live(&proof.node_id),
        EffectAction::Edge => {
            live(&proof.node_id)
                && proof
                    .edge
                    .as_ref()
                    .is_none_or(|(target, _)| store.node_record(target).is_none_or(retrievable))
        }
        _ => false,
    }
}

fn effect_memories<'a>(store: &StrataStore, proof: &'a EffectProof) -> [Option<&'a str>; 2] {
    let target = proof
        .edge
        .as_ref()
        .map(|(target, _)| target.as_str())
        .filter(|target| *target != proof.node_id && store.node_record(target).is_some());
    [Some(proof.node_id.as_str()), target]
}

fn effect_clock_ms(store: &StrataStore, proof: &EffectProof, clock: Option<i64>) -> i64 {
    clock
        .or_else(|| {
            (proof.action == EffectAction::Edit)
                .then(|| store.node_record(&proof.node_id))
                .flatten()
                .map(|r| r.created_at_ms)
        })
        .unwrap_or(0)
}

struct RunTally<'a> {
    run_id: &'a str,
    first_kind: &'static str,
    events: i64,
    started_at: i64,
    last_at: i64,
}

#[derive(Clone, Copy)]
enum RunSelection<'a> {
    Newest(usize),
    One(&'a str),
}

fn tally_runs<'a>(
    store: &'a StrataStore,
    selection: RunSelection<'_>,
) -> Result<Vec<RunTally<'a>>, StorageError> {
    let mut order: Vec<&'a str> = Vec::new();
    let mut tallies: HashMap<&'a str, RunTally<'a>> = HashMap::new();
    for (proof, clock) in store.indexed_effects().map_err(map_store)?.rev() {
        if !listed_memory_effect(store, proof) {
            continue;
        }
        let at = effect_clock_ms(store, proof, clock);
        for id in effect_memories(store, proof).into_iter().flatten() {
            if !tallies.contains_key(id) {
                let admit = match selection {
                    RunSelection::Newest(limit) => order.len() < limit,
                    RunSelection::One(want) => id == want,
                };
                if !admit {
                    continue;
                }
                order.push(id);
                tallies.insert(
                    id,
                    RunTally {
                        run_id: id,
                        first_kind: mutation_kind(proof),
                        events: 0,
                        started_at: at,
                        last_at: at,
                    },
                );
            }
            if let Some(tally) = tallies.get_mut(id) {
                tally.first_kind = mutation_kind(proof);
                tally.events += 1;
                tally.started_at = tally.started_at.min(at);
                tally.last_at = tally.last_at.max(at);
            }
        }
    }
    Ok(order
        .into_iter()
        .filter_map(|id| tallies.remove(id))
        .collect())
}

fn run_summary(tally: &RunTally<'_>) -> AgentRunSummary {
    AgentRunSummary {
        run_id: tally.run_id.to_string(),
        first_tool: Some(tally.first_kind.to_string()),
        event_count: tally.events,
        retrieved_count: 0,
        suppressed_count: 0,
        write_count: tally.events,
        veto_count: 0,
        started_at: tally.started_at,
        last_at: tally.last_at,
    }
}

fn run_event(
    store: &StrataStore,
    run_id: &str,
    proof: &EffectProof,
    clock: Option<i64>,
) -> MemoryTraceEvent {
    let mut diff = json!({
        "receiptId": receipt_id_for(proof.effect_seq),
        "kind": mutation_kind(proof),
        "effectSeq": proof.effect_seq,
        "dataSeq": proof.data_seq,
        "digest": hex32(&proof.payload_digest),
    });
    if let Some(obj) = diff.as_object_mut() {
        if let Some(rating) = proof.rating {
            obj.insert("rating".to_string(), json!(rating));
        }
        if let Some((target, link_type)) = &proof.edge {
            obj.insert(
                "edge".to_string(),
                json!({ "target": target, "linkType": link_type }),
            );
        }
    }
    let connector = store
        .node_record(&proof.node_id)
        .and_then(|r| r.source.as_ref())
        .is_some_and(|k| !k.id.is_empty());
    MemoryTraceEvent::MemoryWrite {
        run_id: run_id.to_string(),
        id: proof.node_id.clone(),
        diff,
        source: if connector {
            WriteSource::Connector
        } else {
            WriteSource::Agent
        },
        at: effect_clock_ms(store, proof, clock),
    }
}

fn blocking_secrets(text: &str) -> Vec<String> {
    scan_secrets(text)
        .into_iter()
        .filter(SecretFinding::blocks_ingestion)
        .map(|f| f.kind.to_string())
        .collect()
}

pub(crate) fn blocking_secrets_in<'a>(texts: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let mut kinds: Vec<String> = Vec::new();
    for text in texts {
        for kind in blocking_secrets(text) {
            if !kinds.contains(&kind) {
                kinds.push(kind);
            }
        }
    }
    kinds
}

fn check_no_secrets<'a>(texts: impl IntoIterator<Item = &'a str>) -> Result<(), StorageError> {
    let kinds = blocking_secrets_in(texts);
    if kinds.is_empty() {
        Ok(())
    } else {
        Err(StorageError::SecretDetected { kinds })
    }
}

fn gate_ingest(input: &IngestInput, scope: &str, policy: SecretPolicy) -> Result<(), StorageError> {
    let mut texts = vec![scope];
    if policy != SecretPolicy::AllowExplicitly {
        texts.extend([input.content.as_str(), input.node_type.as_str()]);
        texts.extend(input.tags.iter().map(String::as_str));
        texts.extend(input.source.as_deref());
        if let Some(env) = input.source_envelope.as_ref() {
            texts.extend(env.source_system.as_deref());
            texts.extend(env.source_id.as_deref());
            texts.extend(env.source_project.as_deref());
        }
    }
    check_no_secrets(texts)
}

fn gate_intention(i: &CoreIntention) -> Result<(), StorageError> {
    let mut texts = vec![i.content.as_str(), i.trigger_data.as_str()];
    texts.extend(i.notes.as_deref());
    texts.extend(i.source_data.as_deref());
    texts.extend(i.scope.as_deref());
    texts.extend(i.tags.iter().map(String::as_str));
    check_no_secrets(texts)
}

fn nonempty(value: Option<&str>) -> Option<&str> {
    value.filter(|text| !text.is_empty())
}

fn store_provenance(input: &IngestInput) -> (Option<SourceKey>, Option<i64>) {
    let envelope = input.source_envelope.as_ref();
    let updated = envelope.and_then(|e| e.source_updated_at.map(|t| t.timestamp_millis()));
    if let Some(env) = envelope
        && let (Some(system), Some(id)) = (
            nonempty(env.source_system.as_deref()),
            nonempty(env.source_id.as_deref()),
        )
    {
        return (
            Some(SourceKey {
                system: system.to_string(),
                project: env.source_project.clone().unwrap_or_default(),
                id: id.to_string(),
            }),
            updated,
        );
    }
    let content_digest = strata::store::canonical::canonical_hash_hex(&input.content);
    let system = if let Some(label) = nonempty(input.source.as_deref()) {
        label.to_string()
    } else {
        let kind = input.node_type.trim();
        format!("vestige:{}", if kind.is_empty() { "fact" } else { kind })
    };
    (
        Some(SourceKey {
            system,
            project: String::new(),
            id: content_digest,
        }),
        updated,
    )
}

fn to_store_input(input: &IngestInput) -> StoreIngestInput {
    let (source, source_updated_at_ms) = store_provenance(input);
    StoreIngestInput {
        content: input.content.clone(),
        source,
        source_updated_at_ms,
        node_type: input.node_type.clone(),
        tags: input.tags.clone(),
        created_at_ms: Some(Utc::now().timestamp_millis()),
        valid_from_ms: input.valid_from.map(|t| t.timestamp_millis()),
        valid_until_ms: input.valid_until.map(|t| t.timestamp_millis()),
    }
}

fn bjork_storage_strength(stability: f64, reps: i32, retrieval: f64) -> f64 {
    let stability = if stability.is_finite() {
        stability.max(0.0)
    } else {
        0.0
    };
    let reps = f64::from(reps.max(0));
    let retrieval = if retrieval.is_finite() {
        retrieval.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let encoded = 1.0 - (-(stability / 30.0 + reps / 8.0)).exp();
    if encoded.is_finite() {
        encoded.max(retrieval).clamp(0.0, 1.0)
    } else {
        retrieval
    }
}

fn project_node(store: &StrataStore, record: &NodeRecord) -> KnowledgeNode {
    let card = store.card_state(&record.id);
    let retrieval = retrievability_of(store, &record.id);
    let created = ms_to_dt(record.created_at_ms);
    let mut node = KnowledgeNode::default();
    node.id.clone_from(&record.id);
    node.content.clone_from(&record.content);
    node.node_type.clone_from(&record.node_type);
    node.created_at = created;
    node.updated_at = created;
    node.last_accessed = created;
    if card.is_some()
        && let Some(reviewed_ms) = store.reviewed_at_ms(&record.id)
        && reviewed_ms > record.created_at_ms
    {
        let reviewed = ms_to_dt(reviewed_ms);
        node.updated_at = reviewed;
        node.last_accessed = reviewed;
    }
    node.tags.clone_from(&record.tags);
    node.valid_from = Some(ms_to_dt(record.valid_from_ms));
    node.valid_until =
        (record.valid_until_ms != VALID_FOREVER_MS).then(|| ms_to_dt(record.valid_until_ms));
    let stability = card.as_ref().map_or(0.0, |c| q32(c.stability_q));
    let reps = card
        .as_ref()
        .map_or(0, |c| i32::try_from(c.review_count).unwrap_or(i32::MAX));
    node.stability = stability;
    node.difficulty = card.as_ref().map_or(0.0, |c| q32(c.difficulty_q));
    node.reps = reps;
    node.lapses = card
        .as_ref()
        .map_or(0, |c| i32::try_from(c.lapse_count).unwrap_or(i32::MAX));
    node.retrieval_strength = retrieval;
    node.retention_strength = retrieval;
    node.storage_strength = bjork_storage_strength(stability, reps, retrieval);
    node.has_embedding = Some(false);
    apply_store_provenance(&mut node, record);
    node
}

fn envelope_with(
    system: Option<String>,
    project: Option<String>,
    id: Option<String>,
    updated: Option<DateTime<Utc>>,
) -> SourceEnvelope {
    let mut env = SourceEnvelope::default();
    env.source_system = system;
    env.source_project = project;
    env.source_id = id;
    env.source_updated_at = updated;
    env
}

fn apply_store_provenance(node: &mut KnowledgeNode, record: &NodeRecord) {
    let updated = record
        .source_updated_at_ms
        .and_then(DateTime::from_timestamp_millis);
    let Some(key) = &record.source else {
        if updated.is_some() {
            node.source_envelope = Some(envelope_with(None, None, None, updated));
        }
        return;
    };
    if key.id.is_empty() && key.project.is_empty() {
        node.source = Some(key.system.clone());
        if updated.is_some() {
            node.source_envelope = Some(envelope_with(None, None, None, updated));
        }
        return;
    }
    if key.project.is_empty()
        && !key.system.starts_with("vestige:")
        && key.id == strata::store::canonical::canonical_hash_hex(&record.content)
    {
        node.source = Some(key.system.clone());
    }
    node.source_envelope = Some(envelope_with(
        Some(key.system.clone()),
        (!key.project.is_empty()).then(|| key.project.clone()),
        (!key.id.is_empty()).then(|| key.id.clone()),
        updated,
    ));
}

fn retrievable(record: &NodeRecord) -> bool {
    record.superseded_by.is_none()
}

fn node_lookup_hidden(store: &StrataStore, key: &str) -> bool {
    parse_receipt_seq(key).is_none()
        && store.get_intention(key).is_none()
        && !store.node_record(key).is_some_and(retrievable)
}

fn endpoint_retired(store: &StrataStore, id: &str) -> bool {
    store
        .node_record(id)
        .is_some_and(|r| r.superseded_by.is_some())
}

fn edge_visible(store: &StrataStore, edge: &ConnectionRecord) -> bool {
    !endpoint_retired(store, &edge.source_id) && !endpoint_retired(store, &edge.target_id)
}

fn whole_days_since(created_at_ms: i64, now_ms: i64) -> i64 {
    now_ms.saturating_sub(created_at_ms) / 86_400_000
}

fn anchor_coverage_pct(anchored: u64, total: u64) -> f64 {
    if total == 0 {
        0.0
    } else {
        ((u64_to_f64(anchored) / u64_to_f64(total)) * 10_000.0).round() / 100.0
    }
}

fn code_anchored(store: &StrataStore, record: &NodeRecord, linked: &BTreeSet<String>) -> bool {
    record
        .tags
        .iter()
        .any(|t| t.starts_with("file:") || t.starts_with("symbol:"))
        || linked.contains(&record.id)
        || !store.anchors_for(&record.id).is_empty()
}

fn is_git_commit_node(record: &NodeRecord) -> bool {
    record.node_type == "commit"
        || record.source.as_ref().is_some_and(|s| s.system == "git")
        || record
            .tags
            .iter()
            .any(|t| t == "git-commit" || t.starts_with("commit:"))
}

fn hygiene_access(store: &StrataStore, record: &NodeRecord) -> (bool, bool) {
    let Some(card) = store.card_state(&record.id) else {
        return (false, true);
    };
    if card.review_count > 1 {
        return (false, false);
    }
    let window_ms = vestige_core::ACCESS_LOG_RETENTION_DAYS.saturating_mul(86_400_000);
    if Utc::now()
        .timestamp_millis()
        .saturating_sub(record.created_at_ms)
        <= window_ms
    {
        (true, false)
    } else {
        (false, true)
    }
}

fn project_edge(edge: &ConnectionRecord) -> VestigeEdge {
    let created = ms_to_dt(edge.created_at_ms);
    VestigeEdge {
        source_id: edge.source_id.clone(),
        target_id: edge.target_id.clone(),
        strength: i64_to_f64(edge.strength_milli) / 1000.0,
        link_type: edge.link_type.clone(),
        created_at: created,
        last_activated: created,
        activation_count: i32::try_from(edge.activation_count).unwrap_or(i32::MAX),
    }
}

fn to_strata_edge(edge: &VestigeEdge) -> ConnectionRecord {
    ConnectionRecord {
        source_id: edge.source_id.clone(),
        target_id: edge.target_id.clone(),
        strength_milli: f64_to_i64_clamped(edge.strength * 1000.0),
        link_type: edge.link_type.clone(),
        meta_sha: None,
        created_at_ms: edge.created_at.timestamp_millis(),
        activation_count: i64::from(edge.activation_count),
    }
}

fn page_bounds(limit: usize, after: Option<&str>, budget_ms: u64) -> Result<(), StorageError> {
    if !(1..=1000).contains(&limit) || !(1..=10_000).contains(&budget_ms) {
        return Err(StorageError::Init(
            "batchSize must be 1..1000 and budgetMs 1..10000".into(),
        ));
    }
    if after.is_some_and(|id| !is_memory_id(id)) {
        return Err(StorageError::Init("after must be a memory id".into()));
    }
    Ok(())
}

fn retention_bucket(value: f64) -> &'static str {
    if value < 0.0 {
        "below0"
    } else if value < 0.2 {
        "0-20%"
    } else if value < 0.4 {
        "20-40%"
    } else if value < 0.6 {
        "40-60%"
    } else if value < 0.8 {
        "60-80%"
    } else if value <= 1.0 {
        "80-100%"
    } else {
        "above100%"
    }
}

fn in_scope<'a>(nodes: &'a [NodeRecord], scope: Option<&str>) -> Vec<&'a NodeRecord> {
    nodes
        .iter()
        .filter(|n| scope.is_none_or(|s| n.scope == s))
        .collect()
}

fn seed_replay_mismatches(store: &StrataStore, folded: &Refold) -> ([u8; 32], Vec<String>) {
    let mut mismatches = Vec::new();
    let live_digest = store.state_digest();
    if live_digest != folded.state_digest {
        mismatches.push("state_digest".to_string());
    }
    if store.mesh_digest() != folded.mesh_digest {
        mismatches.push("mesh_digest".to_string());
    }
    (live_digest, mismatches)
}

fn finalize_replay_mismatches(folded: &Refold, mut mismatches: Vec<String>) -> Vec<String> {
    mismatches.extend(folded.gate_mismatches.iter().cloned());
    mismatches.extend(folded.gaps.iter().cloned());
    mismatches.sort();
    mismatches.dedup();
    mismatches
}

#[allow(
    clippy::unused_async_trait_impl,
    reason = "MemoryStoreSend trait requires async fn"
)]
impl MemoryStoreSend for StrataMemory {
    async fn init(&self) -> MemoryStoreResult<()> {
        Ok(())
    }
    async fn health_check(&self) -> MemoryStoreResult<HealthStatus> {
        let _guard = self.lock();
        Ok(HealthStatus::Healthy)
    }
    async fn registered_model(&self) -> MemoryStoreResult<Option<ModelSignature>> {
        Ok(None)
    }
    async fn register_model(&self, _sig: &ModelSignature) -> MemoryStoreResult<()> {
        Err(pending_async("register_model"))
    }
    async fn insert(&self, _record: &MemoryRecord) -> MemoryStoreResult<uuid::Uuid> {
        Err(pending_async("insert"))
    }
    async fn get(&self, _id: uuid::Uuid) -> MemoryStoreResult<Option<MemoryRecord>> {
        Err(pending_async("get"))
    }
    async fn update(&self, _record: &MemoryRecord) -> MemoryStoreResult<()> {
        Err(pending_async("update"))
    }
    async fn delete(&self, _id: uuid::Uuid) -> MemoryStoreResult<()> {
        Err(pending_async("delete"))
    }
    async fn search_records(
        &self,
        _query: &SearchQuery,
    ) -> MemoryStoreResult<Vec<StoreSearchResult>> {
        Err(sim_async("search_records"))
    }
    async fn fts_search(
        &self,
        _text: &str,
        _limit: usize,
    ) -> MemoryStoreResult<Vec<StoreSearchResult>> {
        Err(sim_async("fts_search"))
    }
    async fn vector_search(
        &self,
        _embedding: &[f32],
        _limit: usize,
    ) -> MemoryStoreResult<Vec<StoreSearchResult>> {
        Err(sim_async("vector_search"))
    }
    async fn get_scheduling(
        &self,
        _memory_id: uuid::Uuid,
    ) -> MemoryStoreResult<Option<SchedulingState>> {
        Err(pending_async("get_scheduling"))
    }
    async fn update_scheduling(&self, _state: &SchedulingState) -> MemoryStoreResult<()> {
        Err(pending_async("update_scheduling"))
    }
    async fn get_due_memories(
        &self,
        _before: DateTime<Utc>,
        _limit: usize,
    ) -> MemoryStoreResult<Vec<(MemoryRecord, SchedulingState)>> {
        Err(pending_async("get_due_memories"))
    }
    async fn add_edge(&self, _edge: &MemoryEdge) -> MemoryStoreResult<()> {
        Err(pending_async("add_edge"))
    }
    async fn get_edges(
        &self,
        _node_id: uuid::Uuid,
        _edge_type: Option<&str>,
    ) -> MemoryStoreResult<Vec<MemoryEdge>> {
        Err(pending_async("get_edges"))
    }
    async fn remove_edge(&self, _source: uuid::Uuid, _target: uuid::Uuid) -> MemoryStoreResult<()> {
        Err(pending_async("remove_edge"))
    }
    async fn get_neighbors(
        &self,
        _node_id: uuid::Uuid,
        _depth: usize,
    ) -> MemoryStoreResult<Vec<(MemoryRecord, f64)>> {
        Err(sim_async("get_neighbors"))
    }
    async fn list_domains(&self) -> MemoryStoreResult<Vec<Domain>> {
        Ok(Vec::new())
    }
    async fn get_domain(&self, _id: &str) -> MemoryStoreResult<Option<Domain>> {
        Ok(None)
    }
    async fn upsert_domain(&self, _domain: &Domain) -> MemoryStoreResult<()> {
        Err(pending_async("upsert_domain"))
    }
    async fn delete_domain(&self, _id: &str) -> MemoryStoreResult<()> {
        Err(pending_async("delete_domain"))
    }
    async fn classify(&self, _embedding: &[f32]) -> MemoryStoreResult<Vec<(String, f64)>> {
        Err(sim_async("classify"))
    }
    async fn count(&self) -> MemoryStoreResult<usize> {
        Ok(self.lock().node_count())
    }
    async fn get_store_stats(&self) -> MemoryStoreResult<StoreStats> {
        let store = self.lock();
        Ok(StoreStats {
            total_memories: store.node_count(),
            memories_with_embeddings: 0,
            total_edges: store.edge_count(),
            total_domains: 0,
            registered_model_name: None,
            registered_model_dim: None,
        })
    }
    async fn vacuum(&self) -> MemoryStoreResult<()> {
        Ok(())
    }

    fn data_dir(&self) -> &Path {
        &self.data_dir
    }
    fn db_path(&self) -> &Path {
        &self.log_dir
    }
    fn is_strata(&self) -> bool {
        true
    }
    fn is_strata_log(&self) -> bool {
        true
    }
    fn last_backup_timestamp(&self) -> Option<DateTime<Utc>> {
        self.maintenance_stamp("lastBackupMs")
    }
    fn get_last_dream(&self) -> Result<Option<DateTime<Utc>>, StorageError> {
        Ok(self.maintenance_stamp("lastDreamMs"))
    }

    fn save_dream_history(&self, record: &DreamHistoryRecord) -> Result<i64, StorageError> {
        self.record_maintenance_stamp("lastDreamMs", record.dreamed_at)
            .map_err(|err| StorageError::Init(format!("dream stamp not recorded: {err}")))?;
        Ok(0)
    }

    fn count_memories_since(&self, since: DateTime<Utc>) -> Result<i64, StorageError> {
        let since_ms = since.timestamp_millis();
        let count = self
            .lock()
            .nodes()
            .into_iter()
            .filter(|r| retrievable(r) && r.created_at_ms > since_ms)
            .count();
        Ok(i64::try_from(count).unwrap_or(i64::MAX))
    }

    fn process_actor_did(&self) -> Option<String> {
        self.actor
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn set_process_actor(&self, did: &str) -> Result<(), StorageError> {
        *self.actor.lock().unwrap_or_else(PoisonError::into_inner) = Some(did.to_string());
        Ok(())
    }

    fn get_merge_policy(&self) -> Result<MergePolicy, StorageError> {
        let mut slot = self
            .merge_policy
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(policy) = *slot {
            return Ok(policy);
        }
        if let Some(policy) = read_merge_policy_file(&self.data_dir)? {
            *slot = Some(policy);
            return Ok(policy);
        }
        Ok(merge_policy_from_env())
    }

    fn set_merge_policy(&self, policy: MergePolicy) -> Result<(), StorageError> {
        let policy = MergePolicy::new(
            policy.match_threshold,
            policy.possible_threshold,
            policy.auto_apply,
        );
        write_merge_policy_file(&self.data_dir, &policy)?;
        *self
            .merge_policy
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(policy);
        Ok(())
    }

    fn sidecar_dir(&self, name: &str) -> PathBuf {
        let path = self.data_dir.join(name);
        let _ = std::fs::create_dir_all(&path);
        path
    }

    fn resolve_handle(&self, query: &str) -> HandleResolution {
        let unknown = || HandleResolution {
            kind: HandleKind::Unknown,
            ids: Vec::new(),
            exact: false,
            candidates: Vec::new(),
            handle_required: Some(HANDLE_REQUIRED_DETAIL.to_string()),
        };
        let query = query.trim();
        if query.is_empty() {
            return unknown();
        }
        let store = self.lock();
        if let Some(record) = store.node_record(query)
            && retrievable(record)
        {
            return HandleResolution {
                kind: HandleKind::Memory,
                ids: vec![record.id.clone()],
                exact: true,
                candidates: Vec::new(),
                handle_required: None,
            };
        }
        if query.len() >= 8 {
            let hits = store.live_node_ids_with_prefix(query, MAX_CANDIDATES + 1);
            if hits.len() == 1 {
                return HandleResolution {
                    kind: HandleKind::Memory,
                    ids: hits,
                    exact: false,
                    candidates: Vec::new(),
                    handle_required: None,
                };
            }
            if hits.len() > 1 {
                return HandleResolution {
                    kind: HandleKind::Memory,
                    ids: Vec::new(),
                    exact: false,
                    candidates: hits
                        .into_iter()
                        .take(MAX_CANDIDATES)
                        .map(|id| (id, HandleKind::Memory))
                        .collect(),
                    handle_required: None,
                };
            }
        }
        let tagged = store.live_node_ids_with_tag(query);
        if !tagged.is_empty() {
            return HandleResolution {
                kind: HandleKind::Tag,
                ids: tagged,
                exact: true,
                candidates: Vec::new(),
                handle_required: None,
            };
        }
        unknown()
    }

    fn retire_affected(&self, ids: &[&str], _reason: &str) -> Vec<RetireOutcome> {
        ids.iter()
            .map(|id| RetireOutcome {
                id: (*id).to_string(),
                suppressed: false,
                suppression_count: 0,
                error: Some(pending("retire_affected").to_string()),
            })
            .collect()
    }

    fn backup_to(&self, path: &Path) -> Result<(), StorageError> {
        self.lock().backup_to(path).map_err(map_store)?;
        let _ = self.record_maintenance_stamp("lastBackupMs", Utc::now());
        Ok(())
    }

    fn checkpoint_wal(
        &self,
        _mode: WalCheckpointMode,
    ) -> Result<WalCheckpointStatus, StorageError> {
        Ok(WalCheckpointStatus {
            busy: 0,
            log_frames: 0,
            checkpointed_frames: 0,
        })
    }

    fn prune_agent_traces(&self) -> Result<i64, StorageError> {
        Ok(0)
    }

    fn get_last_consolidation(&self) -> Result<Option<DateTime<Utc>>, StorageError> {
        Ok(None)
    }

    fn run_consolidation(&self) -> Result<ConsolidationResult, StorageError> {
        if !crate::tools::backfill::autofire_enabled() {
            return Ok(ConsolidationResult::default());
        }
        let started = Instant::now();
        let receipts_before =
            i64::try_from(self.lock().backfill_receipts().len()).unwrap_or(i64::MAX);
        let mut nodes = self.get_all_nodes(i32::MAX, 0)?;
        nodes.sort_by(|a, b| {
            a.created_at
                .cmp(&b.created_at)
                .then_with(|| a.id.cmp(&b.id))
        });
        let nodes_processed = i64::try_from(nodes.len()).unwrap_or(i64::MAX);
        for node in &nodes {
            let scope = self.lock().node_record(&node.id).map(|r| r.scope.clone());
            if let Some(scope) = scope {
                crate::tools::backfill::autofire(self, &node.id, &scope)
                    .map_err(StorageError::Refused)?;
            }
        }
        let receipts_after =
            i64::try_from(self.lock().backfill_receipts().len()).unwrap_or(i64::MAX);
        Ok(ConsolidationResult {
            nodes_processed,
            activations_computed: receipts_after.saturating_sub(receipts_before),
            duration_ms: i64::try_from(started.elapsed().as_millis()).unwrap_or(i64::MAX),
            ..ConsolidationResult::default()
        })
    }

    fn apply_salience_change(
        &self,
        change: &SalienceChange,
    ) -> Result<Option<Value>, StorageError> {
        if !change.new_stability.is_finite() || change.new_stability <= 0.0 {
            return Err(StorageError::Refused("invalid salience stability".into()));
        }
        let mut store = self.lock();
        let expected = strata::kernel::canonical::to_q32_32(change.old_stability);
        if store
            .card_state(&change.memory_id)
            .is_none_or(|c| c.stability_q != expected)
        {
            return Err(StorageError::Refused(
                "backfill state changed after planning; rerun the idempotent pass".into(),
            ));
        }
        store
            .apply_backfill(BackfillAdjustment {
                memory_id: change.memory_id.clone(),
                trigger_id: change.trigger_id.clone(),
                shared_entity: change.shared_entity.clone(),
                reason: change.reason.clone(),
                new_stability_q: strata::kernel::canonical::to_q32_32(change.new_stability),
                timestamp_ms: Utc::now().timestamp_millis(),
            })
            .map(|r| r.map(|r| salience_receipt_json(&r)))
            .map_err(map_store)
    }

    fn salience_receipts(&self) -> Result<Vec<Value>, StorageError> {
        Ok(self
            .lock()
            .backfill_receipts()
            .iter()
            .map(salience_receipt_json)
            .collect())
    }

    fn undo_salience_change(&self, receipt_id: &str) -> Result<Value, StorageError> {
        self.lock()
            .undo_backfill(receipt_id, Utc::now().timestamp_millis())
            .map(|r| salience_receipt_json(&r))
            .map_err(map_store)
    }

    fn ingest(&self, input: IngestInput) -> Result<KnowledgeNode, StorageError> {
        self.ingest_in_scope_with_secret_policy(
            input,
            vestige_core::DEFAULT_MEMORY_SCOPE,
            SecretPolicy::Reject,
        )
    }

    fn ingest_in_scope(
        &self,
        input: IngestInput,
        scope: &str,
    ) -> Result<KnowledgeNode, StorageError> {
        self.ingest_in_scope_with_secret_policy(input, scope, SecretPolicy::Reject)
    }

    fn ingest_with_secret_policy(
        &self,
        input: IngestInput,
        policy: SecretPolicy,
    ) -> Result<KnowledgeNode, StorageError> {
        self.ingest_in_scope_with_secret_policy(input, vestige_core::DEFAULT_MEMORY_SCOPE, policy)
    }

    fn ingest_in_scope_with_secret_policy(
        &self,
        input: IngestInput,
        scope: &str,
        policy: SecretPolicy,
    ) -> Result<KnowledgeNode, StorageError> {
        gate_ingest(&input, scope, policy)?;
        if input.content.trim().is_empty() {
            return Err(StorageError::Init("content must not be empty".into()));
        }
        let scope = normalize_scope(scope)?;
        let mut store = self.lock();
        let id = store
            .ingest_in_scope(to_store_input(&input), scope)
            .map_err(map_store)?;
        let record = store
            .node_record(&id)
            .ok_or_else(|| StorageError::NotFound(id.clone()))?;
        let saved = project_node(&store, record);
        drop(store);
        if let Err(error) = crate::tools::backfill::autofire(self, &id, scope) {
            tracing::warn!(trigger_id = %id, %error, "backfill autofire failed after admitted save");
        }
        Ok(saved)
    }

    fn find_duplicate_by_canonical_hash(
        &self,
        scope: &str,
        content: &str,
    ) -> Result<Option<String>, StorageError> {
        self.lock()
            .find_node_by_canonical_hash(scope, &strata::store::canonical_hash(content))
            .map_err(map_store)
    }

    fn find_intent_record(
        &self,
        scope: &str,
        intent_id: &str,
    ) -> Result<Option<(String, u64, String)>, StorageError> {
        self.lock().find_intent(scope, intent_id).map_err(map_store)
    }

    fn record_intent_entry(
        &self,
        scope: &str,
        intent_id: &str,
        node_id: &str,
        effect_seq: u64,
        response_digest: &str,
    ) -> Result<(), StorageError> {
        self.lock()
            .record_intent(scope, intent_id, node_id, effect_seq, response_digest)
            .map_err(map_store)
    }

    fn latest_receipt_id_for_node(&self, node_id: &str) -> Option<String> {
        self.node_effect_seq(node_id).map(receipt_id_for)
    }

    fn node_effect_seq(&self, node_id: &str) -> Option<u64> {
        resolve_proof(&self.lock(), node_id)
            .ok()
            .flatten()
            .map(|p| p.effect_seq)
    }

    fn get_node(&self, id: &str) -> Result<Option<KnowledgeNode>, StorageError> {
        let store = self.lock();
        Ok(store
            .node_record(id)
            .filter(|r| retrievable(r))
            .map(|r| project_node(&store, r)))
    }

    fn get_all_nodes(&self, limit: i32, offset: i32) -> Result<Vec<KnowledgeNode>, StorageError> {
        self.page_nodes(None, limit, offset)
    }

    fn get_all_nodes_in_scope(
        &self,
        scope: &str,
        limit: i32,
        offset: i32,
    ) -> Result<Vec<KnowledgeNode>, StorageError> {
        self.page_nodes(Some(scope), limit, offset)
    }

    fn node_is_in_scope(&self, id: &str, scope: &str) -> Result<bool, StorageError> {
        Ok(self
            .lock()
            .node_record(id)
            .is_some_and(|r| retrievable(r) && r.scope == scope))
    }

    fn get_connections_for_memory(
        &self,
        memory_id: &str,
    ) -> Result<Vec<VestigeEdge>, StorageError> {
        let store = self.lock();
        Ok(store
            .get_connections_for_memory(memory_id)
            .iter()
            .filter(|e| edge_visible(&store, e))
            .map(project_edge)
            .collect())
    }

    fn get_all_connections(&self) -> Result<Vec<VestigeEdge>, StorageError> {
        let store = self.lock();
        Ok(store
            .edges()
            .iter()
            .filter(|e| edge_visible(&store, e))
            .map(project_edge)
            .collect())
    }

    fn save_connection(&self, connection: &VestigeEdge) -> Result<(), StorageError> {
        self.lock()
            .save_connection(&to_strata_edge(connection))
            .map(|_| ())
            .map_err(map_store)
    }

    fn save_connections(
        &self,
        connections: &[VestigeEdge],
    ) -> Result<Option<String>, StorageError> {
        if connections.is_empty() {
            return Ok(None);
        }
        let edges: Vec<ConnectionRecord> = connections.iter().map(to_strata_edge).collect();
        self.lock()
            .save_connections(&edges)
            .map(|seq| Some(receipt_id_for(seq)))
            .map_err(map_store)
    }

    fn admit_projection(
        &self,
        memory_ids: &[String],
        target: &str,
        region: &[u8],
    ) -> Result<(String, String), StorageError> {
        check_no_secrets([target])?;
        if let Some(first) = crate::tools::bot_fleet::scan_concealed_unicode(target).first() {
            return Err(StorageError::Init(format!(
                "UNICODE_CONCEALMENT_REJECTED in projection target: {} ({})",
                first.kind, first.codepoint
            )));
        }
        let hash = blake3::hash(region).to_hex().to_string();
        let mut store = self.lock();
        for id in memory_ids {
            if store.node_record(id).is_none() {
                return Err(StorageError::NotFound(id.clone()));
            }
        }
        let mut sources: Vec<String> = memory_ids.to_vec();
        if sources.is_empty() {
            let id = store
                .ingest_in_scope(
                    StoreIngestInput {
                        content: target.to_string(),
                        source: Some(SourceKey {
                            system: "system:projection".into(),
                            project: "projection".into(),
                            id: hash.clone(),
                        }),
                        source_updated_at_ms: None,
                        node_type: "projection".into(),
                        tags: Vec::new(),
                        created_at_ms: Some(0),
                        valid_from_ms: None,
                        valid_until_ms: None,
                    },
                    "projection",
                )
                .map_err(map_store)?;
            sources.push(id);
        }
        let mut effect_seq = 0u64;
        for source in &sources {
            let edge = ConnectionRecord {
                source_id: source.clone(),
                target_id: target.to_string(),
                strength_milli: 1000,
                link_type: EdgeKind::ProjectedTo.as_str().to_string(),
                meta_sha: Some(hash.clone()),
                created_at_ms: 0,
                activation_count: 0,
            };
            effect_seq = store.save_connection(&edge).map_err(map_store)?;
        }
        Ok((receipt_id_for(effect_seq), hash))
    }

    fn maintenance_memory_page(
        &self,
        limit: usize,
        after: Option<&str>,
        scope: &str,
    ) -> Result<(Vec<KnowledgeNode>, bool), StorageError> {
        page_bounds(limit, after, 10_000)?;
        let store = self.lock();
        let mut records: Vec<NodeRecord> = store
            .nodes()
            .into_iter()
            .filter(|r| r.scope == scope && r.is_live() && after.is_none_or(|c| r.id.as_str() > c))
            .collect();
        records.sort_by(|l, r| l.id.cmp(&r.id));
        let has_more = records.len() > limit;
        records.truncate(limit);
        Ok((
            records.iter().map(|r| project_node(&store, r)).collect(),
            has_more,
        ))
    }

    fn mark_reviewed(&self, id: &str, rating: Rating) -> Result<KnowledgeNode, StorageError> {
        let mut store = self.lock();
        let score = u8::try_from(rating.as_i32())
            .map_err(|_| StorageError::Init("rating must be 1..=4".into()))?;
        store.review(id, score).map_err(map_store)?;
        let record = store
            .node_record(id)
            .ok_or_else(|| StorageError::NotFound(id.to_string()))?;
        Ok(project_node(&store, record))
    }

    fn superseded_node_ids(&self) -> Result<HashSet<String>, StorageError> {
        Ok(self
            .lock()
            .supersession_pairs()
            .into_iter()
            .map(|(id, _)| id)
            .collect())
    }

    fn get_most_connected_memory(&self) -> Result<Option<String>, StorageError> {
        fn is_live_node<'a>(
            store: &StrataStore,
            superseded: &HashSet<String>,
            seen: &mut HashMap<&'a str, Option<(usize, i64)>>,
            id: &'a str,
        ) -> bool {
            if let Some(entry) = seen.get(id) {
                return entry.is_some();
            }
            let entry = store
                .node_record(id)
                .filter(|r| r.is_live() && !superseded.contains(id))
                .map(|r| (0, r.created_at_ms));
            let is_live = entry.is_some();
            seen.insert(id, entry);
            is_live
        }
        let store = self.lock();
        let superseded: HashSet<String> = store
            .supersession_pairs()
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        let mut seen: HashMap<&str, Option<(usize, i64)>> = HashMap::new();
        for edge in store.edge_list() {
            if edge.source_id != edge.target_id
                && is_live_node(&store, &superseded, &mut seen, edge.source_id.as_str())
                && is_live_node(&store, &superseded, &mut seen, edge.target_id.as_str())
            {
                if let Some(Some((links, _))) = seen.get_mut(edge.source_id.as_str()) {
                    *links += 1;
                }
                if let Some(Some((links, _))) = seen.get_mut(edge.target_id.as_str()) {
                    *links += 1;
                }
            }
        }
        Ok(seen
            .into_iter()
            .filter_map(|(id, entry)| entry.filter(|(links, _)| *links > 0).map(|e| (id, e)))
            .max_by(|(a_id, (a_l, a_c)), (b_id, (b_l, b_c))| {
                a_l.cmp(b_l).then(a_c.cmp(b_c)).then_with(|| b_id.cmp(a_id))
            })
            .map(|(id, _)| id.to_string()))
    }

    fn get_memory_subgraph(
        &self,
        center_id: &str,
        depth: u32,
        max_nodes: usize,
    ) -> Result<(Vec<KnowledgeNode>, Vec<VestigeEdge>), StorageError> {
        let store = self.lock();
        let superseded: HashSet<String> = store
            .supersession_pairs()
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        let live = |id: &str| {
            !superseded.contains(id) && store.node_record(id).is_some_and(NodeRecord::is_live)
        };
        if !live(center_id) {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut visited = vec![center_id.to_string()];
        let mut seen = HashSet::from([center_id.to_string()]);
        let mut frontier = vec![center_id.to_string()];
        for _ in 0..depth {
            if visited.len() >= max_nodes {
                break;
            }
            let mut next = BTreeSet::new();
            for id in &frontier {
                for edge in store.get_connections_for_memory(id) {
                    let other = if edge.source_id == *id {
                        edge.target_id
                    } else {
                        edge.source_id
                    };
                    if !seen.contains(&other) && live(&other) {
                        next.insert(other);
                    }
                }
            }
            let taken: Vec<String> = next
                .into_iter()
                .take(max_nodes.saturating_sub(visited.len()))
                .collect();
            if taken.is_empty() {
                break;
            }
            for id in &taken {
                seen.insert(id.clone());
                visited.push(id.clone());
            }
            frontier = taken;
        }
        let mut edges: Vec<VestigeEdge> = store
            .edge_list()
            .iter()
            .filter(|e| seen.contains(&e.source_id) && seen.contains(&e.target_id))
            .map(project_edge)
            .collect();
        edges.sort_by(|a, b| {
            (&a.source_id, &a.target_id, &a.link_type, a.created_at).cmp(&(
                &b.source_id,
                &b.target_id,
                &b.link_type,
                b.created_at,
            ))
        });
        let nodes = visited
            .iter()
            .filter_map(|id| {
                store
                    .node_record(id)
                    .filter(|r| r.is_live())
                    .map(|r| project_node(&store, r))
            })
            .collect();
        Ok((nodes, edges))
    }

    fn supersession_pairs(&self) -> Result<Vec<(String, String)>, StorageError> {
        Ok(self.lock().supersession_pairs())
    }

    fn get_stats(&self) -> Result<MemoryStats, StorageError> {
        let store = self.lock();
        let as_of = store.head_clock_ms();
        let mut total = 0i64;
        let mut sum = 0.0f64;
        let mut oldest_ms: Option<i64> = None;
        let mut newest_ms: Option<i64> = None;
        for record in store.node_map().values().filter(|r| retrievable(r)) {
            total += 1;
            sum += retrievability_at_of(&store, &record.id, as_of);
            oldest_ms =
                Some(oldest_ms.map_or(record.created_at_ms, |m| m.min(record.created_at_ms)));
            newest_ms =
                Some(newest_ms.map_or(record.created_at_ms, |m| m.max(record.created_at_ms)));
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "node count fits within f64 52-bit mantissa"
        )]
        let average = if total == 0 { 0.0 } else { sum / total as f64 };
        let mut stats = MemoryStats::default();
        stats.total_nodes = total;
        stats.average_retention = average;
        stats.average_storage_strength = average;
        stats.average_retrieval_strength = average;
        stats.oldest_memory = oldest_ms.map(ms_to_dt);
        stats.newest_memory = newest_ms.map(ms_to_dt);
        Ok(stats)
    }

    fn state_distribution(&self) -> Result<(i64, i64, i64, i64), StorageError> {
        let store = self.lock();
        let as_of = store.head_clock_ms();
        let mut bands = [0i64; 4];
        for record in store.node_map().values().filter(|r| retrievable(r)) {
            let score = retrievability_at_of(&store, &record.id, as_of);
            let idx = if score >= 0.7 {
                0
            } else if score >= 0.4 {
                1
            } else if score >= 0.1 {
                2
            } else {
                3
            };
            if let Some(slot) = bands.get_mut(idx) {
                *slot += 1;
            }
        }
        let [b0, b1, b2, b3] = bands;
        Ok((b0, b1, b2, b3))
    }

    fn get_avg_retention(&self) -> Result<f64, StorageError> {
        Ok(self.get_stats()?.average_retention)
    }

    fn get_retention_distribution(&self) -> Result<Vec<(String, i64)>, StorageError> {
        let store = self.lock();
        let as_of = store.head_clock_ms();
        let mut counts: BTreeMap<&'static str, i64> = BTreeMap::new();
        for record in store.node_map().values().filter(|r| retrievable(r)) {
            let score = retrievability_at_of(&store, &record.id, as_of);
            *counts.entry(retention_bucket(score)).or_default() += 1;
        }
        Ok(counts
            .into_iter()
            .map(|(b, c)| (b.to_string(), c))
            .collect())
    }

    fn get_retention_trend(&self) -> Result<String, StorageError> {
        Ok("unknown".into())
    }

    fn count_memories_below_retention(&self, threshold: f64) -> Result<i64, StorageError> {
        let store = self.lock();
        let as_of = store.head_clock_ms();
        let count = store
            .node_map()
            .values()
            .filter(|r| retrievable(r) && retrievability_at_of(&store, &r.id, as_of) < threshold)
            .count();
        Ok(i64::try_from(count).unwrap_or(i64::MAX))
    }

    fn get_receipt(&self, receipt_id: &str) -> Result<Option<Receipt>, StorageError> {
        let store = self.lock();
        if node_lookup_hidden(&store, receipt_id) {
            return Ok(None);
        }
        let Some(proof) = resolve_proof(&store, receipt_id).map_err(map_store)? else {
            return Ok(None);
        };
        if proof.action == EffectAction::Edge {
            let edges = visible_edge_proofs(&store, receipt_id).map_err(map_store)?;
            return Ok(receipt_from_edge_batch(&store, &edges));
        }
        if edge_proof_hidden(&store, &proof) {
            return Ok(None);
        }
        Ok(Some(strata_receipt(&store, &proof)))
    }

    fn list_receipts(&self, limit: usize) -> Result<Vec<Receipt>, StorageError> {
        let store = self.lock();
        let mut seen = HashSet::new();
        let mut receipts = Vec::new();
        for (proof, _) in store.indexed_effects().map_err(map_store)?.rev() {
            if receipts.len() >= limit {
                break;
            }
            if listed_memory_effect(&store, proof) && seen.insert(proof.effect_seq) {
                receipts.push(strata_receipt(&store, proof));
            }
        }
        Ok(receipts)
    }

    fn list_receipts_for_run(
        &self,
        run_id: &str,
        limit: usize,
    ) -> Result<Vec<Receipt>, StorageError> {
        let store = self.lock();
        if !store.node_record(run_id).is_some_and(retrievable) {
            return Ok(Vec::new());
        }
        let mut receipts = Vec::new();
        for (proof, _) in store.indexed_effects().map_err(map_store)?.rev() {
            if receipts.len() >= limit {
                break;
            }
            if listed_memory_effect(&store, proof)
                && effect_memories(&store, proof).contains(&Some(run_id))
            {
                receipts.push(strata_receipt(&store, proof));
            }
        }
        Ok(receipts)
    }

    fn list_agent_runs(&self, limit: usize) -> Result<Vec<AgentRunSummary>, StorageError> {
        let store = self.lock();
        Ok(tally_runs(&store, RunSelection::Newest(limit))?
            .iter()
            .map(run_summary)
            .collect())
    }

    fn get_agent_run(&self, run_id: &str) -> Result<Option<AgentRunSummary>, StorageError> {
        let store = self.lock();
        Ok(tally_runs(&store, RunSelection::One(run_id))?
            .first()
            .map(run_summary))
    }

    fn get_trace(&self, run_id: &str) -> Result<Vec<MemoryTraceEvent>, StorageError> {
        let store = self.lock();
        if !store.node_record(run_id).is_some_and(retrievable) {
            return Ok(Vec::new());
        }
        Ok(store
            .indexed_effects()
            .map_err(map_store)?
            .filter(|(proof, _)| {
                listed_memory_effect(&store, proof)
                    && effect_memories(&store, proof).contains(&Some(run_id))
            })
            .map(|(proof, clock)| run_event(&store, run_id, proof, clock))
            .collect())
    }

    fn get_retrieval_replay_capsule(
        &self,
        _source_receipt_id: &str,
    ) -> Result<Option<RetrievalReplayCapsuleSummary>, StorageError> {
        Ok(None)
    }

    fn receipt_attestation_status(
        &self,
        receipt_id: &str,
    ) -> Result<Option<ReceiptAttestationStatus>, StorageError> {
        let store = self.lock();
        if node_lookup_hidden(&store, receipt_id) {
            return Ok(None);
        }
        let Some(proof) = resolve_proof(&store, receipt_id).map_err(map_store)? else {
            return Ok(None);
        };
        let shown = if proof.action == EffectAction::Edge {
            !visible_edge_proofs(&store, receipt_id)
                .map_err(map_store)?
                .is_empty()
        } else {
            !edge_proof_hidden(&store, &proof)
        };
        if !shown {
            return Ok(None);
        }
        store.log().verify_log().map_err(|err| {
            StorageError::Database(format!(
                "Strata log verification failed for receipt `{receipt_id}`: {err}"
            ))
        })?;
        Ok(Some(ReceiptAttestationStatus::SignedV1))
    }

    fn create_context_ablation_replay(
        &self,
        _source_receipt_id: &str,
        _withheld_slots: &[String],
    ) -> Result<DurableCounterfactualReplay, StorageError> {
        Err(pending("create_context_ablation_replay"))
    }

    fn replay_receipt(&self, receipt_id: &str) -> Result<Value, StorageError> {
        let store = self.lock();
        let folded = store.refold().map_err(map_store)?;
        if parse_receipt_seq(receipt_id)
            .map(|seq| store.effect_by_seq(seq))
            .transpose()
            .map_err(map_store)?
            .flatten()
            .is_some_and(|p| p.action == EffectAction::Edge)
        {
            let edges = visible_edge_proofs(&store, receipt_id).map_err(map_store)?;
            return replay_edge_receipt(&store, &folded, receipt_id, &edges);
        }
        let Some((node_id, seq)) = lookup_origin(&store, receipt_id) else {
            return Err(StorageError::NotFound(format!(
                "Receipt '{receipt_id}' was not found"
            )));
        };
        let (live_digest, mut mismatches) = seed_replay_mismatches(&store, &folded);
        if let (Some(live), Some(replayed)) =
            (store.node_record(&node_id), folded.nodes.get(&node_id))
        {
            mismatches.extend(node_field_mismatches(&node_id, live, replayed));
        } else {
            mismatches.push(format!("node:{node_id}:missing"));
        }
        if folded.origins.get(&node_id).copied() != Some(seq) {
            mismatches.push(format!("origin:{node_id}"));
        }
        let live_score = retrievability_of(&store, &node_id);
        let folded_score = folded.retrievability.get(&node_id).copied().unwrap_or(0.0);
        if live_score.to_bits() != folded_score.to_bits() {
            mismatches.push(format!("retrievability:{node_id}"));
        }
        let mismatches = finalize_replay_mismatches(&folded, mismatches);
        Ok(json!({
            "action": "replay",
            "kind": "strata",
            "readOnly": true,
            "receiptId": receipt_id_for(seq),
            "nodeId": node_id,
            "effectSeq": seq,
            "matched": mismatches.is_empty(),
            "mismatches": mismatches,
            "stateDigest": hex32(&live_digest),
            "replayedDigest": hex32(&folded.state_digest),
            "frames": folded.frames,
            "claimBoundary": STRATA_REPLAY_BOUNDARY,
        }))
    }

    fn current_code_context_nodes(
        &self,
        node_type: &str,
        tag: Option<&str>,
        scope: &str,
        limit: i32,
    ) -> Result<Vec<KnowledgeNode>, StorageError> {
        let store = self.lock();
        let cap = usize::try_from(limit).unwrap_or(0);
        let mut out = Vec::new();
        for record in store.node_map().values() {
            if !retrievable(record)
                || record.node_type != node_type
                || record.scope != scope
                || tag.is_some_and(|w| !record.tags.iter().any(|s| s == w))
            {
                continue;
            }
            out.push(project_node(&store, record));
            if out.len() >= cap {
                break;
            }
        }
        Ok(out)
    }

    fn current_code_context_scope_counts(
        &self,
        node_type: &str,
        tag: Option<&str>,
    ) -> Result<Vec<(String, usize)>, StorageError> {
        let store = self.lock();
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for record in store.node_map().values() {
            if retrievable(record)
                && record.node_type == node_type
                && tag.is_none_or(|w| record.tags.iter().any(|s| s == w))
            {
                *counts.entry(record.scope.clone()).or_default() += 1;
            }
        }
        Ok(counts.into_iter().collect())
    }

    fn code_anchors_for_node(&self, node_id: &str) -> Result<Vec<CodeAnchor>, StorageError> {
        Ok(self
            .lock()
            .anchors_for(node_id)
            .iter()
            .map(core_anchor)
            .collect())
    }

    fn code_anchors_for_nodes(
        &self,
        node_ids: &[String],
    ) -> Result<HashMap<String, Vec<CodeAnchor>>, StorageError> {
        let store = self.lock();
        let mut out = HashMap::new();
        for node_id in node_ids {
            let rows = store.anchors_for(node_id);
            if !rows.is_empty() {
                out.insert(node_id.clone(), rows.iter().map(core_anchor).collect());
            }
        }
        Ok(out)
    }

    fn record_code_anchors(&self, anchors: &[CodeAnchor]) -> Result<usize, StorageError> {
        if anchors.is_empty() {
            return Ok(0);
        }
        let mut rows: Vec<AnchorRecord> = Vec::with_capacity(anchors.len());
        for anchor in anchors {
            let row = stored_anchor(anchor);
            if let Some(kept) = rows.iter_mut().find(|k| k.id == row.id) {
                *kept = row;
            } else {
                rows.push(row);
            }
        }
        self.lock().record_anchors(rows).map_err(map_store)?;
        Ok(anchors.len())
    }

    fn replace_code_anchors(
        &self,
        node_id: &str,
        scope: &str,
        anchors: &[CodeAnchor],
    ) -> Result<usize, StorageError> {
        if anchors.is_empty()
            || anchors
                .iter()
                .any(|a| a.node_id != node_id || !a.is_verifiable())
        {
            return Err(StorageError::Init(
                "Replacement requires complete verifiable anchors for this memory".into(),
            ));
        }
        let mut store = self.lock();
        let is_code_memory = store.node_record(node_id).is_some_and(|r| {
            retrievable(r)
                && r.scope == scope.trim()
                && matches!(
                    r.node_type.as_str(),
                    "pattern" | "decision" | "rule" | "lesson"
                )
        });
        if !is_code_memory {
            return Err(StorageError::Init(
                "Code memory not found in requested scope".into(),
            ));
        }
        let rows = anchors
            .iter()
            .map(|a| AnchorRecord {
                last_verified_at_ms: None,
                last_status: None,
                ..stored_anchor(a)
            })
            .collect();
        store.replace_anchors(node_id, rows).map_err(map_store)?;
        Ok(anchors.len())
    }

    fn record_anchor_verification(
        &self,
        anchor_id: &str,
        status: AnchorStatus,
        checked_at: DateTime<Utc>,
    ) -> Result<(), StorageError> {
        self.lock()
            .record_anchor_verdict(anchor_id, status.as_str(), checked_at.timestamp_millis())
            .map(|_| ())
            .map_err(map_store)
    }

    fn projection_candidates(
        &self,
        scope: &str,
        min_retention: f64,
        limit: i32,
    ) -> Result<Vec<KnowledgeNode>, StorageError> {
        let scope = projection_scope(scope)?;
        let store = self.lock();
        let now_ms = Utc::now().timestamp_millis();
        let cap = usize::try_from(limit.max(0)).unwrap_or(0);
        let mut matched: Vec<NodeRecord> = store
            .nodes()
            .into_iter()
            .filter(|r| {
                r.scope == scope
                    && r.superseded_by.is_none()
                    && r.valid_from_ms <= now_ms
                    && r.valid_until_ms > now_ms
                    && projection_durable(r)
                    && retrievability_of(&store, &r.id) >= min_retention
            })
            .collect();
        matched.sort_by(|a, b| {
            projection_rank(&a.node_type)
                .cmp(&projection_rank(&b.node_type))
                .then_with(|| b.created_at_ms.cmp(&a.created_at_ms))
                .then_with(|| a.id.cmp(&b.id))
        });
        matched.truncate(cap);
        Ok(matched.iter().map(|r| project_node(&store, r)).collect())
    }

    fn get_walk_receipt(
        &self,
        _receipt_id: &str,
    ) -> Result<Option<StoredWalkReceipt>, StorageError> {
        Ok(None)
    }

    fn hybrid_search(
        &self,
        _query: &str,
        _limit: i32,
        _keyword_weight: f32,
        _semantic_weight: f32,
    ) -> Result<Vec<vestige_core::memory::SearchResult>, StorageError> {
        Err(similarity("hybrid_search"))
    }

    fn hybrid_search_filtered(
        &self,
        _query: &str,
        _limit: i32,
        _keyword_weight: f32,
        _semantic_weight: f32,
        _include_types: Option<&[String]>,
        _exclude_types: Option<&[String]>,
    ) -> Result<Vec<vestige_core::memory::SearchResult>, StorageError> {
        Err(similarity("hybrid_search_filtered"))
    }

    fn concrete_search_filtered(
        &self,
        _query: &str,
        _limit: i32,
        _include_types: Option<&[String]>,
        _exclude_types: Option<&[String]>,
    ) -> Result<Vec<vestige_core::memory::SearchResult>, StorageError> {
        Err(similarity("recall"))
    }

    fn blast_radius(&self, root_id: &str, open_only: bool) -> Result<BlastReport, StorageError> {
        self.blast_radius_with_link_types(root_id, open_only, &vestige_core::BLAST_LINK_TYPES)
    }

    fn blast_radius_with_link_types(
        &self,
        root_id: &str,
        open_only: bool,
        link_types: &[&str],
    ) -> Result<BlastReport, StorageError> {
        let store = self.lock();
        let root = store
            .node_record(root_id)
            .ok_or_else(|| StorageError::NotFound(root_id.to_string()))?;
        let root_node = project_node(&store, root);
        let now = Utc::now();
        let mut affected = vec![BlastAffected {
            id: root_node.id.clone(),
            via: "root".to_string(),
            depth: 0,
        }];
        let mut visited = HashSet::from([root_node.id.clone()]);
        let mut queue = VecDeque::from([(root_node.id.clone(), 0u32)]);
        while let Some((current, depth)) = queue.pop_front() {
            if depth >= vestige_core::BLAST_MAX_DEPTH {
                continue;
            }
            for edge in store.get_connections_for_memory(&current) {
                if edge.source_id != current
                    || !link_types.contains(&edge.link_type.as_str())
                    || edge.target_id == current
                    || !visited.insert(edge.target_id.clone())
                {
                    continue;
                }
                let Some(record) = store.node_record(&edge.target_id) else {
                    continue;
                };
                let node = project_node(&store, record);
                if open_only && node.valid_until.is_some_and(|until| until <= now) {
                    continue;
                }
                affected.push(BlastAffected {
                    id: edge.target_id.clone(),
                    via: edge.link_type,
                    depth: depth + 1,
                });
                queue.push_back((edge.target_id, depth + 1));
            }
        }
        if let Some(rest) = affected.get_mut(1..) {
            rest.sort_by(|a, b| (a.depth, &a.id).cmp(&(b.depth, &b.id)));
        }
        let total = affected.len();
        Ok(BlastReport {
            root_id: root_node.id,
            affected,
            total,
        })
    }

    fn recall(&self, _input: RecallInput) -> Result<Vec<KnowledgeNode>, StorageError> {
        Err(similarity("recall"))
    }

    fn tag_vocabulary(&self, _scope: Option<&str>) -> Result<TagVocabulary, StorageError> {
        Err(similarity("tag_vocabulary"))
    }

    fn maintain_lifecycle_batch(
        &self,
        limit: usize,
        after: Option<&str>,
        budget_ms: u64,
        dry_run: bool,
    ) -> Result<Value, StorageError> {
        page_bounds(limit, after, budget_ms)?;
        Ok(json!({
            "phase": "lifecycle",
            "dryRun": dry_run,
            "selected": 0,
            "processed": 0,
            "changed": 0,
            "hasMore": false
        }))
    }

    fn maintain_log_batch(&self, limit: usize, dry_run: bool) -> Result<Value, StorageError> {
        page_bounds(limit, None, 1)?;
        Ok(json!({
            "phase": "logs",
            "dryRun": dry_run,
            "selected": 0,
            "deleted": 0,
            "hasMore": false
        }))
    }

    fn maintain_gc_batch(
        &self,
        limit: usize,
        after: Option<&str>,
        budget_ms: u64,
        dry_run: bool,
        _min_retention: f64,
        _max_age_days: Option<u64>,
    ) -> Result<Value, StorageError> {
        page_bounds(limit, after, budget_ms)?;
        Ok(json!({
            "tool": "gc",
            "dryRun": dry_run,
            "candidateCount": 0,
            "deleted": 0,
            "errors": 0,
            "processed": 0,
            "hasMore": false,
            "nextCursor": null,
            "atomic": true
        }))
    }

    fn preview_tag_mutation(
        &self,
        source_tags: &[String],
        target_tag: &str,
        scope: Option<&str>,
    ) -> Result<Value, StorageError> {
        if source_tags.is_empty()
            || source_tags.iter().any(|t| t.trim().is_empty())
            || target_tag.trim().is_empty()
        {
            return Err(StorageError::Init(
                "tag mutation requires nonempty exact tags".into(),
            ));
        }
        let target = target_tag.trim();
        check_no_secrets([target])?;
        let nodes = self.nodes();
        let selected = in_scope(&nodes, scope);
        let mut affected = Vec::new();
        let mut source_counts = serde_json::Map::new();
        for tag in source_tags {
            let tag = tag.trim();
            let mut count = 0i64;
            for node in &selected {
                if node.tags.iter().any(|s| s == tag) {
                    if !affected.contains(&node.id) {
                        affected.push(node.id.clone());
                    }
                    count += 1;
                }
            }
            source_counts.insert(tag.to_string(), json!(count));
        }
        affected.sort();
        let target_count = selected
            .iter()
            .filter(|n| n.tags.iter().any(|s| s == target))
            .count();
        Ok(json!({
            "sourceTags": source_tags,
            "targetTag": target,
            "scope": scope,
            "allScopes": scope.is_none(),
            "sourceTagCounts": source_counts,
            "targetTagCount": target_count,
            "affectedMemoryCount": affected.len(),
            "affectedMemoryIds": affected,
            "affectedMemoryIdsTruncated": false,
            "withinOperationLimit": true,
            "previewToken": format!(
                "strata-preview:{}:{}:{target}",
                scope.unwrap_or("*"),
                source_tags.join("\u{1f}")
            ),
            "requiresConfirmation": true,
            "wouldWrite": false
        }))
    }

    fn get_never_composed_candidates(
        &self,
        limit: i32,
        tag_filter: Option<&[String]>,
    ) -> Result<Vec<NeverComposedCandidate>, StorageError> {
        self.never_composed(Some(vestige_core::DEFAULT_MEMORY_SCOPE), limit, tag_filter)
    }

    fn get_never_composed_candidates_in_scope(
        &self,
        limit: i32,
        tag_filter: Option<&[String]>,
        scope: Option<&str>,
    ) -> Result<Vec<NeverComposedCandidate>, StorageError> {
        self.never_composed(
            scope.or(Some(vestige_core::DEFAULT_MEMORY_SCOPE)),
            limit,
            tag_filter,
        )
    }

    fn get_recent_composition_events(
        &self,
        _limit: i32,
    ) -> Result<Vec<CompositionEventRecord>, StorageError> {
        Ok(Vec::new())
    }

    fn get_recent_composition_events_page(
        &self,
        _limit: i32,
        _offset: i32,
    ) -> Result<Vec<CompositionEventRecord>, StorageError> {
        Ok(Vec::new())
    }

    fn query_time_range(
        &self,
        start: Option<DateTime<Utc>>,
        end: Option<DateTime<Utc>>,
        limit: i32,
        node_type: Option<&str>,
        tags: Option<&[String]>,
    ) -> Result<Vec<KnowledgeNode>, StorageError> {
        let store = self.lock();
        let mut nodes: Vec<KnowledgeNode> = store
            .nodes()
            .iter()
            .filter(|r| {
                r.is_live() && retrievable(r) && {
                    let created = ms_to_dt(r.created_at_ms);
                    start.is_none_or(|s| created >= s)
                        && end.is_none_or(|e| created <= e)
                        && node_type.is_none_or(|k| r.node_type == k)
                        && tags.is_none_or(|ts| {
                            ts.is_empty() || ts.iter().any(|t| r.tags.iter().any(|s| s == t))
                        })
                }
            })
            .map(|r| project_node(&store, r))
            .collect();
        nodes.sort_by(|a, b| b.created_at.cmp(&a.created_at).then(a.id.cmp(&b.id)));
        if let Ok(limit_usize) = usize::try_from(limit) {
            nodes.truncate(limit_usize);
        }
        Ok(nodes)
    }

    fn hygiene_snapshot(&self, scope: Option<&str>) -> Result<HygieneSnapshot, StorageError> {
        let store = self.lock();
        let nodes = store
            .nodes()
            .into_iter()
            .filter(|r| retrievable(r) && scope.is_none_or(|s| r.scope == s))
            .map(|r| {
                let retention_strength = retrievability_of(&store, &r.id);
                let (never_accessed, access_unknown) = hygiene_access(&store, &r);
                HygieneNodeSummary {
                    id: r.id,
                    node_type: r.node_type,
                    created_at: ms_to_dt(r.created_at_ms),
                    retention_strength,
                    tags: r.tags,
                    valid_from: Some(ms_to_dt(r.valid_from_ms)),
                    valid_until: (r.valid_until_ms != VALID_FOREVER_MS)
                        .then(|| ms_to_dt(r.valid_until_ms)),
                    superseded: false,
                    content_bytes: r.content.len(),
                    content_preview: r.content.chars().take(140).collect(),
                    never_accessed,
                    access_unknown,
                }
            })
            .collect();
        Ok(HygieneSnapshot {
            nodes,
            malformed_tag_rows: 0,
            malformed_tag_row_ids: Vec::new(),
            malformed_tag_row_ids_truncated: false,
            defaulted_retention_rows: 0,
        })
    }

    fn list_tag_operations(
        &self,
        _limit: usize,
        _scope: Option<&str>,
    ) -> Result<Vec<MergeOperation>, StorageError> {
        Ok(Vec::new())
    }

    fn list_merge_operations(&self, limit: usize) -> Result<Vec<MergeOperation>, StorageError> {
        let mut writes = live_node_writes(&self.lock());
        writes.sort_by_key(|w| std::cmp::Reverse(w.frame_seq));
        writes.truncate(limit);
        Ok(writes.into_iter().map(merge_operation).collect())
    }

    fn get_merge_operation(
        &self,
        operation_id: &str,
    ) -> Result<Option<MergeOperation>, StorageError> {
        let Some(frame) = parse_op_frame(operation_id) else {
            return Ok(None);
        };
        Ok(live_node_writes(&self.lock())
            .into_iter()
            .find(|w| w.frame_seq == frame)
            .map(merge_operation))
    }

    fn merge_undo(&self, op_id: &str) -> Result<MergeOperation, StorageError> {
        let frame = parse_op_frame(op_id)
            .ok_or_else(|| StorageError::NotFound(format!("operation {op_id}")))?;
        let mut store = self.lock();
        let predecessors: Vec<String> = store
            .node_writes()
            .into_iter()
            .find(|w| w.frame_seq == frame)
            .map_or_default(|w| {
                store
                    .supersession_pairs()
                    .into_iter()
                    .filter(|(_, succ)| *succ == w.record.id)
                    .map(|(old, _)| old)
                    .collect()
            });
        let new_seq = store.undo_node_write(frame).map_err(map_store)?;
        let mut op = store
            .node_writes()
            .into_iter()
            .find(|w| w.frame_seq == new_seq)
            .map(merge_operation)
            .ok_or_else(|| {
                StorageError::Init("compensating record vanished after append".into())
            })?;
        for id in predecessors {
            if store.node_record(&id).is_some_and(NodeRecord::is_live)
                && !op.affected_ids.contains(&id)
            {
                op.affected_ids.push(id);
            }
        }
        Ok(op)
    }

    fn get_consolidation_history(
        &self,
        _limit: i32,
    ) -> Result<Vec<ConsolidationHistoryRecord>, StorageError> {
        Ok(Vec::new())
    }

    fn get_recent_state_transitions(
        &self,
        _limit: i32,
    ) -> Result<Vec<StateTransitionRecord>, StorageError> {
        Ok(Vec::new())
    }

    fn get_state_transitions(
        &self,
        _memory_id: &str,
        _limit: i32,
    ) -> Result<Vec<StateTransitionRecord>, StorageError> {
        Ok(Vec::new())
    }

    fn coverage_snapshot(&self) -> Result<CoverageSnapshot, StorageError> {
        let store = self.lock();
        let mut counts: BTreeMap<String, u64> = BTreeMap::new();
        let mut linked: BTreeSet<String> = BTreeSet::new();
        for edge in store
            .edges()
            .into_iter()
            .filter(|e| edge_visible(&store, e))
        {
            if edge.link_type == "anchored_to" || edge.link_type == "touched" {
                linked.insert(edge.source_id.clone());
                linked.insert(edge.target_id.clone());
            }
            *counts.entry(edge.link_type).or_default() += 1;
        }
        let live: Vec<NodeRecord> = store.nodes().into_iter().filter(retrievable).collect();
        let total_nodes = u64::try_from(live.len()).unwrap_or(u64::MAX);
        let anchored_nodes = u64::try_from(
            live.iter()
                .filter(|r| code_anchored(&store, r, &linked))
                .count(),
        )
        .unwrap_or(u64::MAX);
        let newest_commit = live
            .iter()
            .filter(|r| is_git_commit_node(r))
            .max_by(|l, r| {
                l.created_at_ms
                    .cmp(&r.created_at_ms)
                    .then_with(|| l.id.cmp(&r.id))
            });
        let (newest_git_commit_record, newest_git_commit_record_age_days) = match newest_commit {
            Some(r) => (
                Some(ms_to_dt(r.created_at_ms).to_rfc3339()),
                Some(whole_days_since(
                    r.created_at_ms,
                    Utc::now().timestamp_millis(),
                )),
            ),
            None => (None, None),
        };
        Ok(CoverageSnapshot {
            total_nodes,
            anchored_nodes,
            anchor_coverage_pct: anchor_coverage_pct(anchored_nodes, total_nodes),
            edge_counts_by_type: counts.into_iter().collect(),
            newest_git_commit_record,
            newest_git_commit_record_age_days,
            newest_agent_trace_at: None,
            newest_agent_trace_age_hours: None,
        })
    }

    fn load_active_synaptic_tags(
        &self,
    ) -> Result<Vec<vestige_core::neuroscience::SynapticTag>, StorageError> {
        fn str_field<'a>(row: &'a Value, key: &str) -> Option<&'a str> {
            row.get(key)
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        }
        let now = Utc::now();
        let cutoff = now - chrono::Duration::hours(9);
        let retired = self.superseded_node_ids().unwrap_or_default();
        let nodes = self.get_all_nodes(i32::MAX, 0)?;
        let receipts = self.salience_receipts().unwrap_or_default();
        let undone: HashSet<String> = receipts
            .iter()
            .filter_map(|r| str_field(r, "undo_of").map(str::to_string))
            .collect();
        let mut captured_by: HashMap<String, (String, DateTime<Utc>)> = HashMap::new();
        for row in &receipts {
            if row.get("undo_of").is_some_and(|v| !v.is_null())
                || str_field(row, "receipt_id").is_some_and(|rid| undone.contains(rid))
            {
                continue;
            }
            let (Some(mem_id), Some(trig_id)) =
                (str_field(row, "memory_id"), str_field(row, "trigger_id"))
            else {
                continue;
            };
            let ts = row
                .get("timestamp_ms")
                .and_then(Value::as_i64)
                .map_or(now, ms_to_dt);
            captured_by.insert(mem_id.to_string(), (trig_id.to_string(), ts));
        }

        let decay_fn = vestige_core::neuroscience::DecayFunction::Exponential;
        let mut tags = Vec::new();
        for n in nodes {
            if retired.contains(&n.id) || n.created_at < cutoff {
                continue;
            }
            #[allow(
                clippy::cast_precision_loss,
                reason = "elapsed ms fits within f64 52-bit mantissa"
            )]
            let elapsed_hours =
                ((now - n.created_at).num_milliseconds().max(0) as f64) / 3_600_000.0;
            let strength = decay_fn.apply(1.0, elapsed_hours, 9.0);
            if strength < 0.05 {
                continue;
            }
            let (captured, capture_event, captured_at) = match captured_by.get(&n.id) {
                Some((ev, ts)) => (true, Some(ev.clone()), Some(*ts)),
                None => (false, None, None),
            };
            tags.push(vestige_core::neuroscience::SynapticTag {
                memory_id: n.id,
                created_at: n.created_at,
                tag_strength: strength,
                initial_strength: 1.0,
                captured,
                capture_event,
                captured_at,
                encoding_context: n.source,
            });
        }
        Ok(tags)
    }

    fn promote_memory(&self, id: &str) -> Result<KnowledgeNode, StorageError> {
        self.review_memory(id, PROMOTE_RATING)
    }

    fn promote_memory_as_actor(
        &self,
        id: &str,
        claimed_role: Option<&str>,
        tool: &str,
    ) -> Result<ActorMutationOutcome, StorageError> {
        self.actor_review(id, claimed_role, tool, PROMOTE_RATING, "support")
    }

    fn demote_memory(&self, id: &str) -> Result<KnowledgeNode, StorageError> {
        self.review_memory(id, DEMOTE_RATING)
    }

    fn demote_memory_as_actor(
        &self,
        id: &str,
        claimed_role: Option<&str>,
        tool: &str,
    ) -> Result<ActorMutationOutcome, StorageError> {
        self.actor_review(id, claimed_role, tool, DEMOTE_RATING, "oppose")
    }

    fn purge_node(&self, _id: &str, _reason: Option<&str>) -> Result<PurgeReport, StorageError> {
        Err(withheld("purge"))
    }

    fn delete_node(&self, _id: &str) -> Result<bool, StorageError> {
        Err(pending("delete_node"))
    }

    fn get_active_intentions(&self) -> Result<Vec<CoreIntention>, StorageError> {
        Ok(sort_intentions(
            self.intentions()?
                .into_iter()
                .filter(|r| is_prospective(r) && r.status == "active")
                .collect(),
        ))
    }

    fn get_active_intentions_in_scope(
        &self,
        scope: &str,
    ) -> Result<Vec<CoreIntention>, StorageError> {
        let scope = scope.trim();
        Ok(sort_intentions(
            self.intentions()?
                .into_iter()
                .filter(|r| {
                    is_prospective(r) && r.status == "active" && r.effective_scope() == scope
                })
                .collect(),
        ))
    }

    fn get_intention(&self, id: &str) -> Result<Option<CoreIntention>, StorageError> {
        match self.lock().get_intention(id) {
            Some(record) => {
                let row = core_intention(&record)?;
                Ok(is_prospective(&row).then_some(row))
            }
            None => Ok(None),
        }
    }

    fn get_intentions_by_status(&self, status: &str) -> Result<Vec<CoreIntention>, StorageError> {
        Ok(sort_intentions(
            self.intentions()?
                .into_iter()
                .filter(|r| is_prospective(r) && r.status == status)
                .collect(),
        ))
    }

    fn get_overdue_intentions(&self) -> Result<Vec<CoreIntention>, StorageError> {
        let now = Utc::now();
        let mut rows = self.intentions()?;
        rows.retain(|r| {
            is_prospective(r) && r.status == "active" && r.deadline.is_some_and(|d| d < now)
        });
        rows.sort_by(|a, b| a.deadline.cmp(&b.deadline).then(a.id.cmp(&b.id)));
        Ok(rows)
    }

    fn save_intention(&self, intention: &CoreIntention) -> Result<(), StorageError> {
        gate_intention(intention)?;
        self.lock()
            .upsert_intentions(vec![stored_intention(intention)])
            .map(|_| ())
            .map_err(map_store)
    }

    fn snooze_intention(&self, id: &str, until: DateTime<Utc>) -> Result<bool, StorageError> {
        self.mutate_prospective_intention(id, |record| {
            if matches!(record.status.as_str(), "fulfilled" | "cancelled") {
                return false;
            }
            record.status = "snoozed".to_string();
            record.snoozed_until = Some(until);
            true
        })
    }

    fn update_intention_status(&self, id: &str, status: &str) -> Result<bool, StorageError> {
        self.mutate_prospective_intention(id, |record| {
            record.status = status.to_string();
            record.fulfilled_at = (status == "fulfilled").then(Utc::now);
            true
        })
    }

    fn commit_intention_check(
        &self,
        changes: &[(CoreIntention, CoreIntention)],
    ) -> Result<(), String> {
        if changes.is_empty() {
            return Ok(());
        }
        let mut store = self.lock();
        let mut next = Vec::with_capacity(changes.len());
        for (old, new) in changes {
            if old.id != new.id {
                return Err("intention check cannot change record identity".into());
            }
            let Some(current) = store.get_intention(&old.id) else {
                return Err(format!(
                    "Intention '{}' changed during check; retry the check",
                    old.id
                ));
            };
            if !current.same_claim(&stored_intention(old)) {
                return Err(format!(
                    "Intention '{}' changed during check; retry the check",
                    old.id
                ));
            }
            next.push(stored_intention(new));
        }
        store
            .upsert_intentions(next)
            .map(|_| ())
            .map_err(|err| err.to_string())
    }

    fn apply_intention_graph(
        &self,
        scope: &str,
        command: Command,
        now: DateTime<Utc>,
    ) -> Result<Value, String> {
        crate::intention_graph_log::apply(&mut self.lock(), scope, command, now)
    }

    fn replay_intention_graph(&self, scope: &str) -> Result<Value, String> {
        crate::intention_graph_log::replay(&self.lock(), scope)
    }

    fn intention_memory_snapshot(
        &self,
        scope: &str,
        memory_id: &str,
        now: DateTime<Utc>,
    ) -> Result<Value, String> {
        crate::intention_graph_log::memory_snapshot(&self.lock(), scope, memory_id, now)
    }

    fn suppress_memory(&self, id: &str) -> Result<KnowledgeNode, StorageError> {
        let mut store = self.lock();
        let receipt = retire_live(&mut store, id, strata::store::RULE_SUPPRESS, false)?;
        let compositions: Vec<String> = store
            .nodes()
            .into_iter()
            .filter(|r| {
                r.is_live()
                    && strata::store::composition_pair(r).is_some_and(|(a, b)| a == id || b == id)
            })
            .map(|r| r.id)
            .collect();
        for record in compositions {
            retire_live(&mut store, &record, strata::store::RULE_SUPPRESS, false)?;
        }
        let mut node = KnowledgeNode::default();
        node.id = id.to_string();
        node.source = Some(receipt.receipt_id);
        node.suppression_count = 1;
        Ok(node)
    }

    fn update_node_content(&self, id: &str, new_content: &str) -> Result<(), StorageError> {
        if new_content.trim().is_empty() {
            return Err(StorageError::Init("content must not be empty".into()));
        }
        if let Some(first) = crate::tools::bot_fleet::scan_concealed_unicode(new_content).first() {
            return Err(StorageError::Init(format!(
                "UNICODE_CONCEALMENT_REJECTED: refused invisible {} ({}) at char offset {}",
                first.kind, first.codepoint, first.char_offset
            )));
        }
        check_no_secrets([new_content])?;
        let mut store = self.lock();
        if store.node_record(id).is_none() {
            return Err(StorageError::NotFound(id.to_string()));
        }
        store
            .edit(
                id,
                new_content,
                &AdmissionContext {
                    rule_id: Some(strata::store::RULE_EDIT.to_string()),
                    confirm: false,
                    human_confirmed: false,
                },
            )
            .map(|_| ())
            .map_err(map_store)
    }
}

impl StrataMemory {
    fn mutate_prospective_intention(
        &self,
        id: &str,
        mutate: impl FnOnce(&mut CoreIntention) -> bool,
    ) -> Result<bool, StorageError> {
        let mut store = self.lock();
        let Some(current) = store.get_intention(id) else {
            return Ok(false);
        };
        if current.source_type == crate::intention_graph_log::SOURCE {
            return Ok(false);
        }
        let mut record = core_intention(&current)?;
        if !mutate(&mut record) {
            return Ok(false);
        }
        store
            .upsert_intentions(vec![stored_intention(&record)])
            .map(|_| true)
            .map_err(map_store)
    }

    fn intentions(&self) -> Result<Vec<CoreIntention>, StorageError> {
        self.lock()
            .intentions()
            .iter()
            .map(core_intention)
            .collect()
    }

    fn review_memory(&self, id: &str, rating: u8) -> Result<KnowledgeNode, StorageError> {
        let mut store = self.lock();
        if store.node_record(id).is_none() {
            return Err(StorageError::NotFound(id.to_string()));
        }
        store.review(id, rating).map_err(map_store)?;
        let record = store
            .node_record(id)
            .ok_or_else(|| StorageError::NotFound(id.to_string()))?;
        Ok(project_node(&store, record))
    }

    fn actor_review(
        &self,
        id: &str,
        claimed_role: Option<&str>,
        tool: &str,
        rating: u8,
        endorsement_kind: &str,
    ) -> Result<ActorMutationOutcome, StorageError> {
        let actor_did = self
            .process_actor_did()
            .ok_or_else(|| StorageError::Init("no process actor is bound to this store".into()))?;
        let before = self
            .get_node(id)?
            .ok_or_else(|| StorageError::NotFound(id.to_string()))?;
        let node = self.review_memory(id, rating)?;
        let mut receipt = self
            .get_receipt(id)?
            .ok_or_else(|| StorageError::Init(format!("write receipt missing for {id}")))?;
        let resolution =
            vestige_core::ActorPolicySnapshot::flat_v1().resolve(&actor_did, claimed_role);
        receipt.actor = Some(vestige_core::ActorProvenance::from_resolution(
            &actor_did,
            &resolution,
        ));
        let digest = vestige_core::revision_digest(&before.content);
        let event_id =
            vestige_core::endorsement_event_id(&actor_did, id, &digest, endorsement_kind);
        let receipt_id = receipt.receipt_id.clone();
        Ok(ActorMutationOutcome {
            before,
            node,
            receipt,
            endorsement: EndorsementEventRecord {
                event_id,
                memory_id: id.to_string(),
                actor_did,
                claimed_role: resolution.claimed_role,
                effective_role: resolution.effective_role,
                resolved_weight: resolution.resolved_weight,
                resolution_disposition: resolution.disposition.as_str().to_string(),
                policy_version: resolution.policy_version,
                endorsement_kind: endorsement_kind.to_string(),
                revision_digest: digest,
                independent_prior: resolution.resolved_weight,
                tool: tool.to_string(),
                receipt_id: Some(receipt_id),
                created_at: Utc::now().to_rfc3339(),
            },
            already_recorded: false,
        })
    }

    pub fn card_q(&self, id: &str) -> Option<(i64, i64, u64, u32, u32)> {
        self.lock().card_state(id).map(|c| {
            (
                c.stability_q,
                c.difficulty_q,
                c.last_seq,
                c.review_count,
                c.lapse_count,
            )
        })
    }

    #[allow(
        clippy::unnecessary_wraps,
        reason = "matches Storage/StrataMemory fallible query contract"
    )]
    fn page_nodes(
        &self,
        scope: Option<&str>,
        limit: i32,
        offset: i32,
    ) -> Result<Vec<KnowledgeNode>, StorageError> {
        let store = self.lock();
        let mut records: Vec<&NodeRecord> = store
            .node_map()
            .values()
            .filter(|r| retrievable(r) && scope.is_none_or(|s| r.scope == s))
            .collect();
        let offset = usize::try_from(offset).unwrap_or(0);
        if offset >= records.len() || limit <= 0 {
            return Ok(Vec::new());
        }
        let end = offset
            .saturating_add(usize::try_from(limit).unwrap_or(0))
            .min(records.len());
        let cmp = |a: &&NodeRecord, b: &&NodeRecord| {
            b.created_at_ms.cmp(&a.created_at_ms).then(b.id.cmp(&a.id))
        };
        if end < records.len() {
            records.select_nth_unstable_by(end, cmp);
            if let Some(prefix) = records.get_mut(..end) {
                prefix.sort_by(cmp);
            }
        } else {
            records.sort_by(cmp);
        }
        Ok(records
            .get(offset..end)
            .unwrap_or_default()
            .iter()
            .map(|r| project_node(&store, r))
            .collect())
    }

    fn never_composed(
        &self,
        scope: Option<&str>,
        limit: i32,
        tag_filter: Option<&[String]>,
    ) -> Result<Vec<NeverComposedCandidate>, StorageError> {
        let Some(scope) = scope else {
            return Ok(Vec::new());
        };
        let scope = normalize_scope(scope)?;
        let limit = usize::try_from(limit).unwrap_or(0).max(1);
        Ok(ghostlink::bridge_trait_candidates(
            self,
            Some(scope),
            tag_filter.filter(|tags| !tags.is_empty()),
            limit,
        ))
    }
}

fn merge_policy_path(data_dir: &Path) -> PathBuf {
    data_dir.join(MERGE_POLICY_FILE)
}

fn merge_policy_from_env() -> MergePolicy {
    let default = MergePolicy::default();
    let env_f32 = |name: &str, fallback: f32| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(fallback)
    };
    let auto_apply = std::env::var("VESTIGE_MERGE_AUTO_APPLY")
        .ok()
        .map_or(default.auto_apply, |v| {
            v == "1" || v.eq_ignore_ascii_case("true")
        });
    MergePolicy::new(
        env_f32("VESTIGE_MERGE_MATCH_THRESHOLD", default.match_threshold),
        env_f32(
            "VESTIGE_MERGE_POSSIBLE_THRESHOLD",
            default.possible_threshold,
        ),
        auto_apply,
    )
}

fn read_merge_policy_file(data_dir: &Path) -> Result<Option<MergePolicy>, StorageError> {
    let bytes = match std::fs::read(merge_policy_path(data_dir)) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(StorageError::Io(err)),
    };
    let p: MergePolicy = serde_json::from_slice(&bytes)
        .map_err(|err| StorageError::Init(format!("merge policy file is not readable: {err}")))?;
    Ok(Some(MergePolicy::new(
        p.match_threshold,
        p.possible_threshold,
        p.auto_apply,
    )))
}

fn write_merge_policy_file(data_dir: &Path, policy: &MergePolicy) -> Result<(), StorageError> {
    let bytes = serde_json::to_vec(policy)
        .map_err(|err| StorageError::Init(format!("merge policy encode failed: {err}")))?;
    let tmp = data_dir.join(format!("{MERGE_POLICY_FILE}.tmp"));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, merge_policy_path(data_dir))?;
    Ok(())
}

fn parse_op_frame(operation_id: &str) -> Option<u64> {
    let rest = operation_id.strip_prefix("op-")?;
    (rest.len() == 16 && rest.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| u64::from_str_radix(rest, 16).ok())
        .flatten()
}

fn live_node_writes(store: &StrataStore) -> Vec<NodeWrite> {
    store
        .node_writes()
        .into_iter()
        .filter(|w| {
            store
                .node_record(&w.record.id)
                .is_some_and(NodeRecord::is_live)
        })
        .collect()
}

fn merge_operation(write: NodeWrite) -> MergeOperation {
    let reverts = write.reverts_frame_seq.map(|seq| format!("op-{seq:016x}"));
    let created_at = ms_to_dt(write.record.created_at_ms).to_rfc3339();
    let reason = if write.op_type == "undo" {
        Some(format!(
            "Reverted {} by appending a compensating record",
            reverts.as_deref().unwrap_or("the prior write")
        ))
    } else {
        Some("admitted node write".into())
    };
    MergeOperation {
        id: format!("op-{:016x}", write.frame_seq),
        plan_id: None,
        op_type: write.op_type.to_string(),
        status: write.status.to_string(),
        created_at: created_at.clone(),
        reverted_at: (write.status == "reverted").then_some(created_at),
        reverts_op_id: reverts,
        survivor_id: Some(write.record.id.clone()),
        affected_ids: vec![write.record.id],
        confidence: None,
        signals: None,
        reason,
    }
}

fn replay_edge_receipt(
    store: &StrataStore,
    folded: &Refold,
    receipt_id: &str,
    edges: &[EffectProof],
) -> Result<Value, StorageError> {
    let Some(first) = edges.first() else {
        return Err(StorageError::NotFound(format!(
            "Receipt '{receipt_id}' was not found"
        )));
    };
    let receipt_id = receipt_id_for(first.effect_seq);
    let (live_digest, mut mismatches) = seed_replay_mismatches(store, folded);
    let live = store.edges();
    let mut listed = Vec::with_capacity(edges.len());
    for proof in edges {
        let (target, kind) = proof.edge.clone().unwrap_or_default();
        if !live
            .iter()
            .any(|e| e.source_id == proof.node_id && e.target_id == target && e.link_type == kind)
        {
            mismatches.push(format!("edge:{}:{kind}:{target}:missing", proof.node_id));
        }
        listed.push(json!({ "source": proof.node_id, "target": target, "kind": kind }));
    }
    let mismatches = finalize_replay_mismatches(folded, mismatches);
    Ok(json!({
        "action": "replay",
        "kind": "strata",
        "readOnly": true,
        "receiptId": receipt_id,
        "edge": listed.first(),
        "edges": listed,
        "effectSeq": first.effect_seq,
        "matched": mismatches.is_empty(),
        "mismatches": mismatches,
        "stateDigest": hex32(&live_digest),
        "replayedDigest": hex32(&folded.state_digest),
        "frames": folded.frames,
        "claimBoundary": STRATA_REPLAY_BOUNDARY,
    }))
}

fn lookup_origin(store: &StrataStore, receipt_or_node: &str) -> Option<(String, u64)> {
    if let Some(seq) = parse_receipt_seq(receipt_or_node) {
        return store
            .origins()
            .into_iter()
            .find(|(_, origin)| *origin == seq);
    }
    store
        .origin_seq(receipt_or_node)
        .map(|seq| (receipt_or_node.to_string(), seq))
}
