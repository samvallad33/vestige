//! `MemoryStore` adapter over [`strata::store::StrataStore`].
//!
//! Writes go through the store's PROPOSE → GATE → EFFECT path. Reads are the
//! replayed registry. Similarity (embeddings, cosine, BM25, FTS, Jaccard,
//! keyword or name match) is refused; a link exists only when the log
//! recorded an edge.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use serde_json::{Value, json};
use strata::store::VALID_FOREVER_MS;
use vestige_core::codebase::{AnchorStatus, CodeAnchor};
use vestige_core::intention_graph::Command;
use vestige_core::storage::{
    CompositionEventRecord, ConnectionRecord as VestigeEdge, ConsolidationHistoryRecord,
    CoverageSnapshot, HANDLE_REQUIRED_DETAIL, HandleKind, HandleResolution, HealthStatus,
    HygieneNodeSummary, HygieneSnapshot, MAX_CANDIDATES, MemoryEdge, MemoryRecord,
    MemoryStoreError, MemoryStoreResult, MemoryStoreSend, ModelSignature, NeverComposedCandidate,
    ReceiptAttestationStatus, SchedulingState, SearchQuery, StateTransitionRecord, Storage,
    StorageError, StoreStats, WalCheckpointMode, WalCheckpointStatus,
};
use vestige_core::{
    ConsolidationResult, DecayRisk, IngestInput, KnowledgeNode, MemoryStats, Rating, Receipt,
    SecretPolicy, SourceEnvelope, scan_secrets,
};

pub mod ghostlink;

const Q32_SCALE: f64 = 4_294_967_296.0;

fn salience_receipt_json(receipt: &strata::store::BackfillReceipt) -> Value {
    json!({
        "receipt_id": receipt.receipt_id,
        "memory_id": receipt.memory_id,
        "trigger_id": receipt.trigger_id,
        "shared_entity": receipt.shared_entity,
        "reason": receipt.reason,
        "old_score": q32(receipt.old_stability_q),
        "new_score": q32(receipt.new_stability_q),
        "old_stability_q": receipt.old_stability_q,
        "new_stability_q": receipt.new_stability_q,
        "timestamp_ms": receipt.timestamp_ms,
        "timestamp": ms_to_dt(receipt.timestamp_ms).to_rfc3339(),
        "undo_of": receipt.undo_of,
    })
}
const RECEIPT_PREFIX: &str = "eff-";
const STRATA_REPLAY_BOUNDARY: &str = "Replay re-derives state from the Strata log and compares it to the receipt. A match checks the log; it is not a claim about the world.";

fn node_field_mismatches(
    id: &str,
    live: &strata::store::NodeRecord,
    folded: &strata::store::NodeRecord,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut push = |field: &str| out.push(format!("node:{id}:{field}"));
    if live.content != folded.content {
        push("content");
    }
    if live.node_type != folded.node_type {
        push("node_type");
    }
    if live.tags != folded.tags {
        push("tags");
    }
    if live.scope != folded.scope {
        push("scope");
    }
    if live.kernel_id != folded.kernel_id {
        push("kernel_id");
    }
    if live.created_at_ms != folded.created_at_ms {
        push("created_at_ms");
    }
    if live.valid_from_ms != folded.valid_from_ms {
        push("valid_from_ms");
    }
    if live.valid_until_ms != folded.valid_until_ms {
        push("valid_until_ms");
    }
    if live.superseded_by != folded.superseded_by {
        push("superseded_by");
    }
    out
}

/// FSRS-6 Easy. Explicit "this helped" review; the kernel's recall update.
const PROMOTE_RATING: u8 = 4;
/// FSRS-6 Again. Explicit "this failed" review; the kernel's forget update.
const DEMOTE_RATING: u8 = 1;

/// Side file for the Fellegi-Sunter thresholds. Not a log frame: `StoreOp`
/// has no policy variant, and this file is not read by replay.
const MERGE_POLICY_FILE: &str = "merge-policy.json";

/// The durable directory this process opened is a Strata log, not a SQLite file.
pub fn is_strata_backend(storage: &Storage) -> bool {
    storage.is_strata() || storage.is_strata_log()
}

/// Open (or create) a Strata log under `dir`. Creates no SQLite file.
pub fn open(dir: impl AsRef<Path>) -> Result<Arc<Storage>, StorageError> {
    let memory = Arc::new(StrataMemory::open(dir)?);
    register_open(&memory);
    Ok(memory)
}

static OPEN_LOGS: Mutex<Vec<(PathBuf, Weak<StrataMemory>)>> = Mutex::new(Vec::new());

pub(crate) fn register_open(memory: &Arc<StrataMemory>) {
    let mut open = OPEN_LOGS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    open.retain(|(_, weak)| weak.strong_count() > 0);
    open.push((memory.log_dir.clone(), Arc::downgrade(memory)));
}

/// A live duplicate echo to reuse for `original`, when this process holds
/// the Strata log. `None` means write a new echo (no log here, or the
/// original is still under the cap and nothing stored matches).
pub fn reuse_duplicate_echo(
    storage: &Storage,
    scope: &str,
    original: &str,
    content: &str,
    tags: &[String],
) -> Option<String> {
    live_memory(storage).and_then(|memory| {
        memory
            .lock()
            .reuse_duplicate_echo(scope, original, content, tags)
    })
}

/// Run `f` on the open Strata log. The lock is not held across an await.
pub fn with_store<R>(
    storage: &Storage,
    f: impl FnOnce(&mut strata::store::StrataStore) -> R,
) -> Result<R, String> {
    let memory =
        live_memory(storage).ok_or_else(|| "strata log is not open in this process".to_string())?;
    let mut guard = memory.lock();
    Ok(f(&mut guard))
}

/// Read the open Strata log. `None` when this process is not holding one.
/// The closure runs under the store lock and must not re-enter it.
pub fn read_store<T>(
    storage: &Storage,
    f: impl FnOnce(&strata::store::StrataStore) -> T,
) -> Option<T> {
    let memory = live_memory(storage)?;
    let store = memory.lock();
    Some(f(&store))
}

/// Return the O(1) head sequence number of the open Strata log, when active.
pub fn head_seq(storage: &Storage) -> Option<u64> {
    read_store(storage, |store| store.log().head().last_acked_seq)
}

fn live_memory(storage: &Storage) -> Option<Arc<StrataMemory>> {
    if !is_strata_backend(storage) {
        return None;
    }
    let path = storage.db_path().to_path_buf();
    let mut open = OPEN_LOGS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    open.retain(|(_, weak)| weak.strong_count() > 0);
    open.iter()
        .find(|(log_dir, _)| log_dir == &path)
        .and_then(|(_, weak)| weak.upgrade())
}

/// What a whole-log verification covered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogCheck {
    /// Segments scanned, sealed and active.
    pub segments: u32,
    /// Sealed segments whose signed trailer was checked.
    pub sealed_segments: u32,
    /// Frames read back and re-hashed.
    pub frames: u64,
}

/// Re-verify every segment of the Strata log this process has open: frame and
/// segment hash chains, payload hashes, each sealed segment's signed trailer.
/// Damage is an error, and the log then refuses further writes.
pub fn verify_log(storage: &Storage) -> Result<LogCheck, String> {
    let memory =
        live_memory(storage).ok_or_else(|| "strata log is not open in this process".to_string())?;
    let store = memory.lock();
    store
        .log()
        .verify_log()
        .map(|report| LogCheck {
            segments: report.segments,
            sealed_segments: report.sealed_segments,
            frames: report.frames,
        })
        .map_err(|err| err.to_string())
}

/// `memory_status` view `provenance` on a Strata log.
///
/// The creating frame and any recorded supersede chain, read from the log.
/// The log records no actor and no source envelope; both are null.
pub fn execute_node_provenance(storage: &Storage, args: Option<&Value>) -> Result<Value, String> {
    let id = args
        .and_then(|value| value.get("memoryId").or_else(|| value.get("id")))
        .and_then(|value| value.as_str())
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .ok_or("provenance requires memoryId")?;
    let memory = live_memory(storage)
        .ok_or_else(|| "provenance: strata log is not open in this process".to_string())?;
    let store = memory.lock();
    let origin = store.recorded_origin(id).map_err(|err| err.to_string())?;
    let current = store.get_node(id);
    let Some(origin) = origin else {
        // A memory imported by the v3 upgrade has no admitted write on this
        // log: its record came from the migration frames the signed
        // migration receipt covers.
        if let Some(record) = current.filter(retrievable) {
            let valid_until =
                (record.valid_until_ms != VALID_FOREVER_MS).then_some(record.valid_until_ms);
            return Ok(json!({
                "view": "provenance",
                "status": "completed",
                "found": true,
                "memoryId": record.id,
                "origin": {
                    "kind": "v3_import",
                    "note": "Imported from a v3 store by the upgrade. The signed migration receipt covers it; no admitted write frame exists for it on this log.",
                    "actor": Value::Null,
                    "timestamps": {
                        "createdAtMs": record.created_at_ms,
                        "validFromMs": record.valid_from_ms,
                        "validUntilMs": valid_until,
                    },
                    "record": {
                        "id": record.id,
                        "scope": record.scope,
                        "content": record.content,
                        "nodeType": record.node_type,
                        "tags": record.tags,
                        "kernelId": record.kernel_id,
                    },
                },
                "supersedeChain": [],
            }));
        }
        return Ok(json!({
            "view": "provenance",
            "status": "completed",
            "found": false,
            "memoryId": id,
        }));
    };
    // A memory hidden without a successor (v3-suppressed, or an undone
    // creation) keeps its provenance but not its content, since every other
    // read hides it. An edited or merged memory names its successor and its
    // original text is history, so that stays readable.
    let hidden = current
        .as_ref()
        .and_then(|record| record.superseded_by.as_deref())
        .is_some_and(|successor| store.get_node(successor).is_none());
    let record = &origin.record;
    let valid_until = (record.valid_until_ms != VALID_FOREVER_MS).then_some(record.valid_until_ms);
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
        "memoryId": record.id,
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
            "timestamps": {
                "createdAtMs": record.created_at_ms,
                "validFromMs": record.valid_from_ms,
                "validUntilMs": valid_until,
            },
            "source": Value::Null,
            "record": {
                "id": record.id,
                "scope": record.scope,
                "content": if hidden { Value::Null } else { json!(record.content) },
                "withheld": hidden,
                "nodeType": record.node_type,
                "tags": record.tags,
                "kernelId": record.kernel_id,
            },
        },
        "supersedeChain": chain,
    }))
}

fn hex32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for byte in bytes {
        if let Some(&hi) = HEX.get(usize::from(byte >> 4)) {
            out.push(hi as char);
        }
        if let Some(&lo) = HEX.get(usize::from(byte & 0x0f)) {
            out.push(lo as char);
        }
    }
    out
}

// ----------------------------------------------------------------------
// Background store work
// ----------------------------------------------------------------------
//
// Every admitted write holds the store for as long as the gate takes to
// admit it, which grows with the log (about 0.4 s on a 680k-frame log). A
// long job that writes back to back (gather: a commit window, then one edge
// per entity-sharing pair) takes the lock again the moment it lets go, so a
// reader that needs the lock k times waits k writes. Background work steps
// aside instead: before each acquisition it waits while a foreground caller
// holds or waits for the store, or let go of it within
// `FOREGROUND_GRACE`. What it writes, and in what order, is unchanged.

/// How long after a foreground release background work still waits, so a
/// reader taking the lock several times in a row gets all of its turns.
const FOREGROUND_GRACE: Duration = Duration::from_millis(25);
/// The longest one background acquisition yields, so steady foreground
/// traffic slows background work but never stops it.
const MAX_BACKGROUND_YIELD: Duration = Duration::from_secs(2);

tokio::task_local! {
    static BACKGROUND: BackgroundWork;
}

/// A long job running as background store work. Clones share one tally of
/// the time spent yielding, so a blocking thread the job hands work to (see
/// [`run_as_background`]) adds to the same total.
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

/// Run `future` as background store work: each store acquisition it makes
/// waits for foreground callers first.
pub async fn as_background<F: std::future::Future>(future: F) -> F::Output {
    BACKGROUND.scope(BackgroundWork::default(), future).await
}

/// The background job the current task runs, to hand to a blocking thread.
pub fn current_background() -> Option<BackgroundWork> {
    BACKGROUND.try_with(Clone::clone).ok()
}

/// Run `f` as part of `work` when there is one (a blocking thread a
/// background job spawned), else as it is.
pub fn run_as_background<R>(work: Option<BackgroundWork>, f: impl FnOnce() -> R) -> R {
    match work {
        Some(work) => BACKGROUND.sync_scope(work, f),
        None => f(),
    }
}

/// Time the current background job has spent yielding to foreground callers
/// so far; zero outside one. A time budget subtracts it, so yielding never
/// changes how much work fits in the budget.
pub fn background_yielded() -> Duration {
    BACKGROUND
        .try_with(BackgroundWork::yielded)
        .unwrap_or_default()
}

/// The store, held. A foreground hold counts itself in the store's
/// foreground tally until it is dropped.
pub(crate) struct StoreGuard<'a> {
    // Declared first so the store is released before the ticket marks the
    // release.
    guard: std::sync::MutexGuard<'a, strata::store::StrataStore>,
    _foreground: Option<ForegroundTicket<'a>>,
}

impl std::ops::Deref for StoreGuard<'_> {
    type Target = strata::store::StrataStore;
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl std::ops::DerefMut for StoreGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}

/// One foreground caller waiting for or holding the store.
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
        // Zero means "never released"; a release always stores at least 1.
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
    store: Mutex<strata::store::StrataStore>,
    /// Foreground callers waiting for or holding `store`.
    foreground: AtomicUsize,
    /// When a foreground caller last released `store`, in nanoseconds since
    /// `opened`; zero before the first release.
    foreground_released_ns: AtomicU64,
    opened: Instant,
    actor: Mutex<Option<String>>,
    /// `Some` only after `set_merge_policy`. A get with `None` reads the side
    /// file, then env, then the built-in defaults.
    merge_policy: Mutex<Option<vestige_core::MergePolicy>>,
}

/// File in the data directory recording when maintenance last completed:
/// `{"lastBackupMs": .., "lastDreamMs": ..}`. It holds timestamps only, never
/// memory content, and is read by `session_start` for `needsBackup` and
/// `needsDream`.
const MAINTENANCE_STAMPS: &str = "maintenance-stamps.json";

impl StrataMemory {
    /// When `key` last completed, or `None` when it never has or the stamp
    /// file is missing or unreadable.
    fn maintenance_stamp(&self, key: &str) -> Option<DateTime<Utc>> {
        let raw = std::fs::read(self.data_dir.join(MAINTENANCE_STAMPS)).ok()?;
        let stamps: Value = serde_json::from_slice(&raw).ok()?;
        DateTime::from_timestamp_millis(stamps.get(key)?.as_i64()?)
    }

    /// Record that `key` completed at `at`. A stamp only moves forward, the
    /// other stamps are kept, and the file is replaced by rename so a crash
    /// never leaves it torn.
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
}

impl StrataMemory {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, StorageError> {
        Self::open_with_policy(dir, strata::store::default_policy())
    }

    pub fn open_with_policy(
        dir: impl AsRef<Path>,
        policy: strata::gate::Policy,
    ) -> Result<Self, StorageError> {
        let data_dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&data_dir)?;
        let mut store =
            strata::store::StrataStore::open_with_policy(&data_dir, policy).map_err(map_store)?;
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
        })
    }

    /// Take the store. Inside [`as_background`] work this first yields to
    /// foreground callers; everywhere else it counts as foreground.
    fn lock(&self) -> StoreGuard<'_> {
        let foreground = match BACKGROUND.try_with(Clone::clone) {
            Ok(work) => {
                self.yield_to_foreground(&work);
                None
            }
            Err(_) => Some(ForegroundTicket::enter(self)),
        };
        let guard = self
            .store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        StoreGuard {
            guard,
            _foreground: foreground,
        }
    }

    /// Wait, at most [`MAX_BACKGROUND_YIELD`], while a foreground caller
    /// holds or waits for the store or released it within
    /// [`FOREGROUND_GRACE`]. The wait is added to `work`'s tally.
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

    fn nodes(&self) -> Vec<strata::store::NodeRecord> {
        self.lock()
            .nodes()
            .into_iter()
            .filter(strata::store::NodeRecord::is_live)
            .collect()
    }
}

/// What kind of stored record an audit row describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditKind {
    Memory,
    Intention,
}

/// One stored record with every text field it carries, for the credential
/// audit. Retired and suppressed memories are included: their bytes stay in
/// the append-only log.
#[derive(Debug, Clone)]
pub struct AuditRecord {
    pub id: String,
    pub kind: AuditKind,
    pub retired: bool,
    pub created_at: DateTime<Utc>,
    pub texts: Vec<String>,
}

/// Every record of the open Strata log, for `scan-secrets`. `None` when
/// `storage` is not a Strata log opened in this process.
pub fn secret_audit_records(storage: &Storage) -> Option<Vec<AuditRecord>> {
    live_memory(storage).map(|memory| memory.audit_records())
}

/// The scope of every retrievable memory in the open Strata log, keyed by
/// memory id, for `vestige export`. One pass under one lock, the same set of
/// records `get_all_nodes` pages. `None` when `storage` is not a Strata log
/// opened in this process.
pub fn node_scopes(storage: &Storage) -> Option<std::collections::HashMap<String, String>> {
    live_memory(storage).map(|memory| memory.node_scopes())
}

impl StrataMemory {
    fn node_scopes(&self) -> std::collections::HashMap<String, String> {
        self.lock()
            .nodes()
            .iter()
            .filter(|record| retrievable(record))
            .map(|record| (record.id.clone(), record.scope.clone()))
            .collect()
    }

    fn audit_records(&self) -> Vec<AuditRecord> {
        let store = self.lock();
        let mut rows: Vec<AuditRecord> = store
            .nodes()
            .iter()
            .map(|record| {
                let mut texts = vec![
                    record.content.clone(),
                    record.node_type.clone(),
                    record.scope.clone(),
                ];
                texts.extend(record.tags.iter().cloned());
                if let Some(source) = record.source.as_ref() {
                    texts.extend([
                        source.system.clone(),
                        source.project.clone(),
                        source.id.clone(),
                    ]);
                }
                AuditRecord {
                    id: record.id.clone(),
                    kind: AuditKind::Memory,
                    retired: !record.is_live(),
                    created_at: ms_to_dt(record.created_at_ms),
                    texts,
                }
            })
            .collect();
        rows.extend(store.intentions().iter().map(|record| {
            let mut texts = vec![record.content.clone(), record.trigger_data.clone()];
            texts.extend(record.notes.clone());
            texts.extend(record.source_data.clone());
            texts.extend(record.scope.clone());
            texts.extend(record.tags.iter().cloned());
            AuditRecord {
                id: record.id.clone(),
                kind: AuditKind::Intention,
                retired: false,
                created_at: ms_to_dt(record.created_at_ms),
                texts,
            }
        }));
        rows.sort_by(|a, b| a.created_at.cmp(&b.created_at).then(a.id.cmp(&b.id)));
        rows
    }
}

fn map_store(err: strata::store::StoreError) -> StorageError {
    use strata::store::StoreError::{Denied, Held, InvalidInput, Io, NotFound};
    match err {
        Denied { propose_seq } => {
            StorageError::Init(format!("gate_denied: propose_seq {propose_seq}"))
        }
        Held { propose_seq } => StorageError::Init(format!("gate_held: propose_seq {propose_seq}")),
        NotFound(msg) => StorageError::NotFound(msg),
        InvalidInput(msg) => StorageError::Init(msg),
        Io(err) => StorageError::Io(err),
        other => StorageError::Database(other.to_string()),
    }
}

/// A refusal, not a failure: the message starts with `similarity_disabled`
/// and is shown as is (before 4.2.1 it was an `Init` error and read
/// "Initialization error: similarity_disabled: ...").
fn similarity(op: &str) -> StorageError {
    StorageError::Refused(format!(
        "similarity_disabled: {op}: embeddings, cosine, BM25, FTS, Jaccard, and keyword or name matching are not Strata operations; pass an exact handle"
    ))
}

/// Vestige 4.0 withholds erasure-class operations on a Strata log. The log
/// is append-only: retiring a memory hides it from every read but keeps its
/// bytes, so purge, delete and suppress would promise more than they do.
/// Real erasure is a later release. Shared by the store and the MCP server
/// so every surface (tools, dashboard, CLI, review approvals) refuses alike.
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

/// Reject a blank, huge, or control-character scope. Matching stays exact,
/// the same compare `node_is_in_scope` uses.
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

/// Decision and pattern always. Fact and note only with an exact durable tag.
fn projection_durable(record: &strata::store::NodeRecord) -> bool {
    matches!(record.node_type.as_str(), "decision" | "pattern")
        || (matches!(record.node_type.as_str(), "fact" | "note")
            && record.tags.iter().any(|tag| {
                matches!(
                    tag.to_ascii_lowercase().as_str(),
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

fn stored_intention(
    intention: &vestige_core::storage::IntentionRecord,
) -> strata::store::IntentionRecord {
    strata::store::IntentionRecord {
        id: intention.id.clone(),
        content: intention.content.clone(),
        trigger_type: intention.trigger_type.clone(),
        trigger_data: intention.trigger_data.clone(),
        priority: intention.priority,
        status: intention.status.clone(),
        created_at_ms: intention.created_at.timestamp_millis(),
        deadline_ms: intention.deadline.map(|t| t.timestamp_millis()),
        fulfilled_at_ms: intention.fulfilled_at.map(|t| t.timestamp_millis()),
        reminder_count: intention.reminder_count,
        last_reminded_at_ms: intention.last_reminded_at.map(|t| t.timestamp_millis()),
        notes: intention.notes.clone(),
        tags: intention.tags.clone(),
        related_memories: intention.related_memories.clone(),
        snoozed_until_ms: intention.snoozed_until.map(|t| t.timestamp_millis()),
        source_type: intention.source_type.clone(),
        source_data: intention.source_data.clone(),
        scope: intention.scope.clone(),
    }
}

fn core_intention(
    record: &strata::store::IntentionRecord,
) -> Result<vestige_core::storage::IntentionRecord, StorageError> {
    Ok(vestige_core::storage::IntentionRecord {
        id: record.id.clone(),
        content: record.content.clone(),
        trigger_type: record.trigger_type.clone(),
        trigger_data: record.trigger_data.clone(),
        priority: record.priority,
        status: record.status.clone(),
        created_at: dt_ms(record.created_at_ms)?,
        deadline: dt_ms_opt(record.deadline_ms)?,
        fulfilled_at: dt_ms_opt(record.fulfilled_at_ms)?,
        reminder_count: record.reminder_count,
        last_reminded_at: dt_ms_opt(record.last_reminded_at_ms)?,
        notes: record.notes.clone(),
        tags: record.tags.clone(),
        related_memories: record.related_memories.clone(),
        snoozed_until: dt_ms_opt(record.snoozed_until_ms)?,
        source_type: record.source_type.clone(),
        source_data: record.source_data.clone(),
        scope: record.scope.clone(),
    })
}

/// A code anchor as the log stores it: integer times, verdict as its string.
fn stored_anchor(anchor: &CodeAnchor) -> strata::store::AnchorRecord {
    strata::store::AnchorRecord {
        id: anchor.id.clone(),
        node_id: anchor.node_id.clone(),
        file_path: anchor.file_path.clone(),
        symbol: anchor.symbol.clone(),
        symbol_kind: anchor.symbol_kind.clone(),
        start_line: anchor.start_line,
        end_line: anchor.end_line,
        span_lines: anchor.span_lines,
        content_hash: anchor.content_hash.clone(),
        captured_at_ms: anchor.captured_at.timestamp_millis(),
        last_verified_at_ms: anchor.last_verified_at.map(|at| at.timestamp_millis()),
        last_status: anchor.last_status.map(|status| status.as_str().to_string()),
    }
}

/// A stored anchor back as the tool surface reads it. An unknown verdict
/// string reads as never checked, never as stale.
fn core_anchor(record: &strata::store::AnchorRecord) -> CodeAnchor {
    CodeAnchor {
        id: record.id.clone(),
        node_id: record.node_id.clone(),
        file_path: record.file_path.clone(),
        symbol: record.symbol.clone(),
        symbol_kind: record.symbol_kind.clone(),
        start_line: record.start_line,
        end_line: record.end_line,
        span_lines: record.span_lines,
        content_hash: record.content_hash.clone(),
        captured_at: ms_to_dt(record.captured_at_ms),
        last_verified_at: record.last_verified_at_ms.map(ms_to_dt),
        last_status: record
            .last_status
            .as_deref()
            .and_then(AnchorStatus::parse_status),
    }
}

fn is_prospective(row: &vestige_core::storage::IntentionRecord) -> bool {
    row.source_type != crate::intention_graph_log::SOURCE
}

fn sort_intentions(
    mut rows: Vec<vestige_core::storage::IntentionRecord>,
) -> Vec<vestige_core::storage::IntentionRecord> {
    rows.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then(a.created_at.cmp(&b.created_at))
            .then(a.id.cmp(&b.id))
    });
    rows
}

/// RETIRE `id` under an existing named rule, then RETIRE the successor anchor
/// so the anchor stays out of reads. No new op. The log keeps both records.
fn retire_live(
    store: &mut strata::store::StrataStore,
    id: &str,
    rule: &'static str,
    confirm: bool,
) -> Result<strata::store::RetireReceipt, StorageError> {
    let Some(record) = store.get_node(id) else {
        return Err(StorageError::NotFound(id.to_string()));
    };
    if !record.is_live() {
        return Err(StorageError::NotFound(format!("{id} is already retired")));
    }
    let scope = record.scope;
    // SupersedeNode needs a successor. This anchor is retired in the same call.
    let anchor = store
        .ingest_in_scope(
            strata::store::IngestInput {
                content: ".".into(),
                source: Some(strata::store::SourceKey {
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
    let ctx = strata::store::AdmissionContext {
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
    let Some(rest) = id.strip_prefix("mem-") else {
        return false;
    };
    rest.len() == 16 && rest.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_memory_id(id: &str) -> bool {
    uuid::Uuid::parse_str(id).is_ok() || is_mem_id(id)
}

/// Namespaces are identifiers. Blank, oversized, and control-character values
/// are refused before a frame is appended, the same gate v3 applied on write.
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

/// A link a caller declares when it saves a memory, named from the new
/// memory's side. `supersedes` is caller-declarable on Strata (INGEST V5):
/// it records a full-replacement trail — for a correction that keeps the
/// old memory in play, use `corrects` via the review path instead. The
/// remaining provenance kinds stay closed: `touched` / `anchored_to` /
/// `projected_to` are recorded by the code and projection paths themselves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclaredLink {
    /// The new memory derives from the target: `new -derived_from-> target`.
    DerivedFrom,
    /// The new memory is evidence about the target: `new -evidence_of-> target`.
    EvidenceOf,
    /// The new memory closes the target: `target -closed_by-> new`.
    Closes,
    /// The new memory fully replaces the target:
    /// `new -supersedes-> target`. Caller-declared; unlike a review-gated
    /// `corrects` correction, the old memory is a full replacement, and the
    /// edge alone retires nothing — retiring stays a RETIRE.
    Supersedes,
    /// The new memory is a later failure on the same exact handle after a
    /// Failure Pairing close: `new -reopened-> fix`.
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

    /// The recorded edge kind and its direction for a link from `new_id`.
    fn edge(self, new_id: &str, target: &str) -> (strata::store::EdgeKind, String, String) {
        match self {
            Self::DerivedFrom => (
                strata::store::EdgeKind::DerivedFrom,
                new_id.to_string(),
                target.to_string(),
            ),
            Self::EvidenceOf => (
                strata::store::EdgeKind::EvidenceOf,
                new_id.to_string(),
                target.to_string(),
            ),
            Self::Closes => (
                strata::store::EdgeKind::ClosedBy,
                target.to_string(),
                new_id.to_string(),
            ),
            // Caller target is the OLD memory: the edge reads
            // `new -supersedes-> old`, the same direction `recorded_origin`
            // already walks for typed supersession hops.
            Self::Supersedes => (
                strata::store::EdgeKind::Supersedes,
                new_id.to_string(),
                target.to_string(),
            ),
            // Later failure on the same handle after a close:
            // `new -reopened-> fix`.
            Self::Reopened => (
                strata::store::EdgeKind::Reopened,
                new_id.to_string(),
                target.to_string(),
            ),
        }
    }
}

/// Check declared links before anything is written: each target is a live
/// memory of this Strata log, in `scope`, and no link is repeated.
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
        let Some(record) = store.get_node(target) else {
            return Err(format!(
                "link target {target} is not a memory in this store"
            ));
        };
        if !retrievable(&record) {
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

/// Write declared links from the memory `new_id`, each through the gate with
/// its own receipt. Call [`check_links`] first; a link that is refused here is
/// reported with the receipts of the links already written.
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
        let edge = strata::store::ConnectionRecord {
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
    let rest = receipt_id.strip_prefix(RECEIPT_PREFIX)?;
    u64::from_str_radix(rest, 16).ok()
}

fn resolve_proof(
    store: &strata::store::StrataStore,
    receipt_or_node: &str,
) -> Result<Option<strata::store::EffectProof>, strata::store::StoreError> {
    if let Some(seq) = parse_receipt_seq(receipt_or_node) {
        return store.effect_by_seq(seq);
    }
    store.latest_effect(receipt_or_node)
}

/// The edges an `eff-` receipt covers that may be shown: every edge proof
/// citing the effect, minus the ones naming a retired memory. One for a
/// single edge, several for a batch, none when the receipt is not an edge
/// receipt (or every edge it covers is hidden).
fn visible_edge_proofs(
    store: &strata::store::StrataStore,
    receipt_id: &str,
) -> Result<Vec<strata::store::EffectProof>, strata::store::StoreError> {
    let Some(seq) = parse_receipt_seq(receipt_id) else {
        return Ok(Vec::new());
    };
    Ok(store
        .effects_by_seq(seq)?
        .into_iter()
        .filter(|proof| proof.action == strata::store::EffectAction::Edge)
        .filter(|proof| !edge_proof_hidden(store, proof))
        .collect())
}

/// An edge receipt names both endpoints. When either was retired, the
/// receipt stays hidden like the retired memory itself.
fn edge_proof_hidden(
    store: &strata::store::StrataStore,
    proof: &strata::store::EffectProof,
) -> bool {
    let Some((target, _)) = &proof.edge else {
        return false;
    };
    [proof.node_id.as_str(), target.as_str()].iter().any(|id| {
        store
            .get_node(id)
            .is_some_and(|record| !retrievable(&record))
    })
}

fn mutation_kind(proof: &strata::store::EffectProof) -> &'static str {
    match (proof.action, proof.rating) {
        (strata::store::EffectAction::Create, _) => "created",
        (strata::store::EffectAction::Rewrite, _) => "rewritten",
        (strata::store::EffectAction::Edit, _) => "edited",
        (strata::store::EffectAction::Review, Some(PROMOTE_RATING)) => "promoted",
        (strata::store::EffectAction::Review, Some(DEMOTE_RATING)) => "demoted",
        (strata::store::EffectAction::Review, _) => "reviewed",
        (strata::store::EffectAction::Intention, _) => "intention_upserted",
        (strata::store::EffectAction::Anchor, _) => "anchor_recorded",
        (strata::store::EffectAction::AnchorVerdict, _) => "anchor_verified",
        (strata::store::EffectAction::Edge, _) => "edge_recorded",
        (strata::store::EffectAction::Backfill, _) => "salience_adjusted",
        (strata::store::EffectAction::Grant, _) => "writer_granted",
        (strata::store::EffectAction::Merge, _) => "chain_merged",
        (strata::store::EffectAction::Conflict, _) => "claim_conflict",
        (strata::store::EffectAction::Claim, _) => "claim_asserted",
        (strata::store::EffectAction::Equivocation, _) => "writer_equivocated",
        (strata::store::EffectAction::PolicyMismatch, _) => "policy_mismatch",
        (strata::store::EffectAction::IndexMismatch, _) => "index_mismatch",
        (strata::store::EffectAction::Tombstone, _) => "tombstone",
        (strata::store::EffectAction::DenyRange, _) => "range_denied",
        (strata::store::EffectAction::Fork, _) => "identity_forked",
        (strata::store::EffectAction::Purge, _) => "purged",
    }
}

fn receipt_from_proof(proof: &strata::store::EffectProof, trust: f64) -> Receipt {
    let mut note = format!(
        "digest={} event_seq={} effect_seq={}",
        hex32(&proof.payload_digest),
        proof.data_seq,
        proof.effect_seq
    );
    if let Some(rating) = proof.rating {
        let _ = std::fmt::Write::write_fmt(&mut note, format_args!(" rating={rating}"));
    }
    if proof.action == strata::store::EffectAction::Edit {
        note.push_str(" rule=edit");
    }
    if let Some((target, kind)) = &proof.edge {
        let _ = std::fmt::Write::write_fmt(&mut note, format_args!(" edge={kind} target={target}"));
    }
    Receipt {
        receipt_id: receipt_id_for(proof.effect_seq),
        retrieved: vec![proof.node_id.clone()],
        suppressed: Vec::new(),
        activation_path: Vec::new(),
        trust_floor: trust,
        decay_risk: DecayRisk::from_trust_floor(trust),
        mutations: vec![vestige_core::ReceiptMutation {
            id: proof.node_id.clone(),
            kind: mutation_kind(proof).to_string(),
            note: Some(note),
        }],
        evidence: None,
        actor: None,
    }
}

/// The receipt of an edge batch: one mutation per edge, in batch order, each
/// with the digest and seqs of the one effect that admitted them all. The
/// trust floor is the lowest among the edges' sources.
fn receipt_from_edge_batch(
    store: &strata::store::StrataStore,
    proofs: &[strata::store::EffectProof],
) -> Option<Receipt> {
    let mut receipt: Option<Receipt> = None;
    for proof in proofs {
        let trust = store
            .retrievability(&proof.node_id)
            .ok()
            .flatten()
            .unwrap_or(0.0);
        let one = receipt_from_proof(proof, trust);
        match receipt.as_mut() {
            None => receipt = Some(one),
            Some(all) => {
                if !all.retrieved.contains(&proof.node_id) {
                    all.retrieved.push(proof.node_id.clone());
                }
                all.mutations.extend(one.mutations);
                if trust < all.trust_floor {
                    all.trust_floor = trust;
                    all.decay_risk = DecayRisk::from_trust_floor(trust);
                }
            }
        }
    }
    receipt
}

/// The receipt for one proved effect, at its memory's current trust.
fn strata_receipt(
    store: &strata::store::StrataStore,
    proof: &strata::store::EffectProof,
) -> Receipt {
    let trust = store
        .retrievability(&proof.node_id)
        .ok()
        .flatten()
        .unwrap_or(0.0);
    receipt_from_proof(proof, trust)
}

/// Whether a memory listing shows this proved effect: a write, edit or
/// review of a live memory, or a typed edge from a live memory whose target,
/// when it is a memory, is live too. A retired or suppressed memory stays
/// hidden here as in every other read. Intention and anchor effects name no
/// memory, so they are not memory receipts.
fn listed_memory_effect(
    store: &strata::store::StrataStore,
    proof: &strata::store::EffectProof,
) -> bool {
    use strata::store::EffectAction;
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
        EffectAction::Intention
        | EffectAction::Anchor
        | EffectAction::AnchorVerdict
        | EffectAction::Grant
        | EffectAction::Merge
        | EffectAction::Conflict
        | EffectAction::Claim
        | EffectAction::Equivocation
        | EffectAction::PolicyMismatch
        | EffectAction::IndexMismatch
        | EffectAction::Tombstone
        | EffectAction::DenyRange
        | EffectAction::Fork
        | EffectAction::Purge => false,
    }
}

/// The memories one proved effect names: the memory it wrote, and for a typed
/// edge its target when the target is a memory. These are the exact handles
/// a Strata run is keyed by.
fn effect_memories<'a>(
    store: &strata::store::StrataStore,
    proof: &'a strata::store::EffectProof,
) -> [Option<&'a str>; 2] {
    let target = proof
        .edge
        .as_ref()
        .map(|(target, _)| target.as_str())
        .filter(|target| *target != proof.node_id && store.node_record(target).is_some());
    [Some(proof.node_id.as_str()), target]
}

/// When the log says an effect happened: the clock its own op recorded. An
/// edit's retire records none, so it takes the successor's creation time
/// (the successor lands in the same call). 0 when the log holds no clock.
fn effect_clock_ms(
    store: &strata::store::StrataStore,
    proof: &strata::store::EffectProof,
    clock: Option<i64>,
) -> i64 {
    clock
        .or_else(|| {
            (proof.action == strata::store::EffectAction::Edit)
                .then(|| store.node_record(&proof.node_id))
                .flatten()
                .map(|record| record.created_at_ms)
        })
        .unwrap_or(0)
}

/// One memory's recorded history, tallied while the log is walked newest
/// first.
struct RunTally<'a> {
    run_id: &'a str,
    first_kind: &'static str,
    events: i64,
    started_at: i64,
    last_at: i64,
}

/// Which Strata runs to tally.
#[derive(Clone, Copy)]
enum RunSelection<'a> {
    /// The `limit` memories with the newest recorded effects.
    Newest(usize),
    /// Exactly this memory id.
    One(&'a str),
}

/// Tally Strata runs. On a Strata log a run is one memory's recorded
/// history, keyed by its exact memory id: every admitted effect that names
/// it (its write, edits, reviews, and typed edges in either direction).
/// The log records no agent session or tool call, so a run is never
/// inferred from time, source text or likeness. Runs come newest activity
/// first in log order.
fn tally_runs<'a>(
    store: &'a strata::store::StrataStore,
    selection: RunSelection<'_>,
) -> Result<Vec<RunTally<'a>>, StorageError> {
    let mut order: Vec<&'a str> = Vec::new();
    let mut tallies: std::collections::HashMap<&'a str, RunTally<'a>> =
        std::collections::HashMap::new();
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
            let Some(tally) = tallies.get_mut(id) else {
                continue;
            };
            // Walking newest first, the last kind seen is the run's first.
            tally.first_kind = mutation_kind(proof);
            tally.events += 1;
            tally.started_at = tally.started_at.min(at);
            tally.last_at = tally.last_at.max(at);
        }
    }
    Ok(order
        .into_iter()
        .filter_map(|id| tallies.remove(id))
        .collect())
}

fn run_summary(tally: &RunTally<'_>) -> vestige_core::AgentRunSummary {
    vestige_core::AgentRunSummary {
        run_id: tally.run_id.to_string(),
        first_tool: Some(tally.first_kind.to_string()),
        event_count: tally.events,
        // Every effect on a Strata log is a write; a write recalls,
        // suppresses and vetoes nothing.
        retrieved_count: 0,
        suppressed_count: 0,
        write_count: tally.events,
        veto_count: 0,
        started_at: tally.started_at,
        last_at: tally.last_at,
    }
}

/// The trace event for one proved effect in a Strata run: a `memory.write`
/// naming the memory the effect wrote, its receipt, and what the log
/// recorded about it.
fn run_event(
    store: &strata::store::StrataStore,
    run_id: &str,
    proof: &strata::store::EffectProof,
    clock: Option<i64>,
) -> vestige_core::MemoryTraceEvent {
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
    // A connector envelope is recorded as a full source key; any other write
    // came in through the agent surface.
    let connector = store
        .node_record(&proof.node_id)
        .and_then(|record| record.source.as_ref())
        .is_some_and(|key| !key.id.is_empty());
    vestige_core::MemoryTraceEvent::MemoryWrite {
        run_id: run_id.to_string(),
        id: proof.node_id.clone(),
        diff,
        source: if connector {
            vestige_core::WriteSource::Connector
        } else {
            vestige_core::WriteSource::Agent
        },
        at: effect_clock_ms(store, proof, clock),
    }
}

fn blocking_secrets(text: &str) -> Vec<String> {
    scan_secrets(text)
        .into_iter()
        .filter(vestige_core::SecretFinding::blocks_ingestion)
        .map(|finding| finding.kind.to_string())
        .collect()
}

/// Credential kinds found across `texts`, each kind once, in first-seen order.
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

/// Every text field an ingest stores: content, type, tags and provenance.
fn stored_ingest_texts(input: &IngestInput) -> Vec<&str> {
    let mut texts = vec![input.content.as_str(), input.node_type.as_str()];
    texts.extend(input.tags.iter().map(String::as_str));
    texts.extend(input.source.as_deref());
    if let Some(envelope) = input.source_envelope.as_ref() {
        texts.extend(envelope.source_system.as_deref());
        texts.extend(envelope.source_id.as_deref());
        texts.extend(envelope.source_project.as_deref());
    }
    texts
}

/// The credential gate for one ingest. The scope is checked under every
/// policy: it names a namespace that reads and write responses repeat, so the
/// explicit override covers the memory's own text, never the scope.
fn gate_ingest(input: &IngestInput, scope: &str, policy: SecretPolicy) -> Result<(), StorageError> {
    let mut texts = vec![scope];
    if policy != SecretPolicy::AllowExplicitly {
        texts.extend(stored_ingest_texts(input));
    }
    let kinds = blocking_secrets_in(texts);
    if kinds.is_empty() {
        Ok(())
    } else {
        Err(StorageError::SecretDetected { kinds })
    }
}

/// The credential gate for one intention: every text field it stores.
fn gate_intention(intention: &vestige_core::storage::IntentionRecord) -> Result<(), StorageError> {
    let mut texts = vec![intention.content.as_str(), intention.trigger_data.as_str()];
    texts.extend(intention.notes.as_deref());
    texts.extend(intention.source_data.as_deref());
    texts.extend(intention.scope.as_deref());
    texts.extend(intention.tags.iter().map(String::as_str));
    let kinds = blocking_secrets_in(texts);
    if kinds.is_empty() {
        Ok(())
    } else {
        Err(StorageError::SecretDetected { kinds })
    }
}

fn nonempty(value: Option<&str>) -> Option<&str> {
    value.filter(|text| !text.is_empty())
}

/// Map a vestige ingest onto the store provenance fields.
///
/// A connector envelope with `(source_system, source_id)` becomes a
/// [`strata::store::SourceKey`]. A free-form `source` string with no key
/// becomes `system = <text>`. `source_updated_at` is the timestamp. Both are
/// `None` when the input has neither.
fn store_provenance(input: &IngestInput) -> (Option<strata::store::SourceKey>, Option<i64>) {
    let envelope = input.source_envelope.as_ref();
    let updated =
        envelope.and_then(|env| env.source_updated_at.map(|time| time.timestamp_millis()));
    if let Some(env) = envelope
        && let (Some(system), Some(id)) = (
            nonempty(env.source_system.as_deref()),
            nonempty(env.source_id.as_deref()),
        )
    {
        return (
            Some(strata::store::SourceKey {
                system: system.to_string(),
                project: env.source_project.clone().unwrap_or_default(),
                id: id.to_string(),
            }),
            updated,
        );
    }
    let content_digest = strata::store::canonical::canonical_hash_hex(&input.content);
    if let Some(label) = nonempty(input.source.as_deref()) {
        return (
            Some(strata::store::SourceKey {
                system: label.to_string(),
                project: String::new(),
                id: content_digest,
            }),
            updated,
        );
    }
    let fallback_kind = if input.node_type.trim().is_empty() {
        "fact"
    } else {
        input.node_type.trim()
    };
    (
        Some(strata::store::SourceKey {
            system: format!("vestige:{fallback_kind}"),
            project: String::new(),
            id: content_digest,
        }),
        updated,
    )
}

fn to_store_input(input: &IngestInput) -> strata::store::IngestInput {
    let (source, source_updated_at_ms) = store_provenance(input);
    strata::store::IngestInput {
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

/// Bjork storage strength from the folded card.
///
/// `1 - exp(-(S/30 + reps/8))` is monotone in stability and review count and
/// saturates in `[0, 1)`. The result is then raised to retrieval strength, so
/// storage never decays below the strength the log can still retrieve, and
/// clamped into `[0, 1]`. Every input is the card or the derived retrieval
/// score: no wall clock.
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

fn project_node(
    store: &strata::store::StrataStore,
    record: &strata::store::NodeRecord,
) -> KnowledgeNode {
    let card = store.card_state(&record.id);
    let retrieval = store
        .retrievability(&record.id)
        .ok()
        .flatten()
        .unwrap_or(0.0);
    let created = ms_to_dt(record.created_at_ms);
    let mut node = KnowledgeNode::default();
    node.id.clone_from(&record.id);
    node.content.clone_from(&record.content);
    node.node_type.clone_from(&record.node_type);
    // `KnowledgeNode::default` stamps `Utc::now()`. Those stamps must not
    // survive: `updated_at` and `last_accessed` are a pure function of the
    // record and the folded review clock, so two reads of one log agree.
    // `node_field_mismatches` compares the record, not these projections.
    node.created_at = created;
    node.updated_at = created;
    node.last_accessed = created;
    // `reviewed_at_ms` is the latest explicit review (or an imported card's
    // last access), recorded on the log. It is not a field of `CardState`.
    // A clock at or before creation leaves both stamps on `created_at`.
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
    let mut envelope = SourceEnvelope::default();
    envelope.source_system = system;
    envelope.source_project = project;
    envelope.source_id = id;
    envelope.source_updated_at = updated;
    envelope
}

fn apply_store_provenance(node: &mut KnowledgeNode, record: &strata::store::NodeRecord) {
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

fn retrievable(record: &strata::store::NodeRecord) -> bool {
    record.superseded_by.is_none()
}

/// A node-id lookup of a missing or retired node. `eff-` ids and intention ids
/// still resolve.
fn node_lookup_hidden(store: &strata::store::StrataStore, key: &str) -> bool {
    parse_receipt_seq(key).is_none()
        && store.get_intention(key).is_none()
        && !store.get_node(key).as_ref().is_some_and(retrievable)
}

fn endpoint_retired(store: &strata::store::StrataStore, id: &str) -> bool {
    store
        .get_node(id)
        .is_some_and(|record| record.superseded_by.is_some())
}

fn edge_visible(
    store: &strata::store::StrataStore,
    edge: &strata::store::ConnectionRecord,
) -> bool {
    !endpoint_retired(store, &edge.source_id) && !endpoint_retired(store, &edge.target_id)
}

/// Whole days from `created_at_ms` to `now_ms`, floored, never negative.
fn whole_days_since(created_at_ms: i64, now_ms: i64) -> i64 {
    now_ms.saturating_sub(created_at_ms) / 86_400_000
}

/// `anchored / total * 100`, rounded to 2 decimals. `0.0` when `total` is 0.
fn anchor_coverage_pct(anchored: u64, total: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let raw = (u64_to_f64(anchored) / u64_to_f64(total)) * 100.0;
    (raw * 100.0).round() / 100.0
}

/// A live node is code-anchored when the log recorded a code anchor, an
/// `anchored_to` or `touched` edge on either end, or an exact `file:` /
/// `symbol:` tag.
fn code_anchored(
    store: &strata::store::StrataStore,
    record: &strata::store::NodeRecord,
    linked: &BTreeSet<String>,
) -> bool {
    record
        .tags
        .iter()
        .any(|tag| tag.starts_with("file:") || tag.starts_with("symbol:"))
        || linked.contains(&record.id)
        || !store.anchors_for(&record.id).is_empty()
}

/// Newest git-commit record: `node_type == "commit"`, a `git-commit` or
/// `commit:` tag, or `source.system == "git"`. Tags and the system name are
/// exact, the same compare the log stores.
fn is_git_commit_node(record: &strata::store::NodeRecord) -> bool {
    record.node_type == "commit"
        || record
            .source
            .as_ref()
            .is_some_and(|source| source.system == "git")
        || record
            .tags
            .iter()
            .any(|tag| tag == "git-commit" || tag.starts_with("commit:"))
}

/// `(never_accessed, access_unknown)` from the folded card.
///
/// `UpsertNode` folds one ingest review, and `FsrsFold::initial` sets
/// `review_count` to 1. That review is creation, not a later access. A count
/// above 1 is an explicit review or promote (an imported card keeps the
/// source count, so above 1 means the source recorded reviews past the first).
/// `StrataStore::retrievability_at` uses the same `review_count <= 1` line
/// for "still at the ingest review".
///
/// No such review is then split by [`vestige_core::ACCESS_LOG_RETENTION_DAYS`]:
/// created inside that window means `never_accessed`; older means
/// `access_unknown`, and is never claimed as never-accessed. A missing card
/// has no count to read, so it stays unknown. The two flags are never both set.
fn hygiene_access(
    store: &strata::store::StrataStore,
    record: &strata::store::NodeRecord,
) -> (bool, bool) {
    let Some(card) = store.card_state(&record.id) else {
        return (false, true);
    };
    if card.review_count > 1 {
        return (false, false);
    }
    let window_ms = vestige_core::ACCESS_LOG_RETENTION_DAYS.saturating_mul(86_400_000);
    let age_ms = Utc::now()
        .timestamp_millis()
        .saturating_sub(record.created_at_ms);
    if age_ms <= window_ms {
        (true, false)
    } else {
        (false, true)
    }
}

fn project_edge(edge: &strata::store::ConnectionRecord) -> VestigeEdge {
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

fn to_strata_edge(edge: &VestigeEdge) -> strata::store::ConnectionRecord {
    strata::store::ConnectionRecord {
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

fn in_scope<'a>(
    nodes: &'a [strata::store::NodeRecord],
    scope: Option<&str>,
) -> Vec<&'a strata::store::NodeRecord> {
    nodes
        .iter()
        .filter(|node| scope.is_none_or(|scope| node.scope == scope))
        .collect()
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
    ) -> MemoryStoreResult<Vec<vestige_core::storage::SearchResult>> {
        Err(sim_async("search_records"))
    }

    async fn fts_search(
        &self,
        _text: &str,
        _limit: usize,
    ) -> MemoryStoreResult<Vec<vestige_core::storage::SearchResult>> {
        Err(sim_async("fts_search"))
    }

    async fn vector_search(
        &self,
        _embedding: &[f32],
        _limit: usize,
    ) -> MemoryStoreResult<Vec<vestige_core::storage::SearchResult>> {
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

    async fn list_domains(&self) -> MemoryStoreResult<Vec<vestige_core::storage::Domain>> {
        Ok(Vec::new())
    }

    async fn get_domain(
        &self,
        _id: &str,
    ) -> MemoryStoreResult<Option<vestige_core::storage::Domain>> {
        Ok(None)
    }

    async fn upsert_domain(
        &self,
        _domain: &vestige_core::storage::Domain,
    ) -> MemoryStoreResult<()> {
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

    fn save_dream_history(
        &self,
        record: &vestige_core::DreamHistoryRecord,
    ) -> Result<i64, StorageError> {
        self.record_maintenance_stamp("lastDreamMs", record.dreamed_at)
            .map_err(|err| StorageError::Init(format!("dream stamp not recorded: {err}")))?;
        Ok(0)
    }

    fn count_memories_since(&self, since: DateTime<Utc>) -> Result<i64, StorageError> {
        let since_ms = since.timestamp_millis();
        let store = self.lock();
        Ok(i64::try_from(
            store
                .nodes()
                .into_iter()
                .filter(retrievable)
                .filter(|record| record.created_at_ms > since_ms)
                .count(),
        )
        .unwrap_or(i64::MAX))
    }

    fn process_actor_did(&self) -> Option<String> {
        self.actor
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn set_process_actor(&self, did: &str) -> Result<(), StorageError> {
        *self
            .actor
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(did.to_string());
        Ok(())
    }

    fn get_merge_policy(&self) -> Result<vestige_core::MergePolicy, StorageError> {
        let mut slot = self
            .merge_policy
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(policy) = *slot {
            return Ok(policy);
        }
        if let Some(policy) = read_merge_policy_file(&self.data_dir)? {
            *slot = Some(policy);
            return Ok(policy);
        }
        Ok(merge_policy_from_env())
    }

    fn set_merge_policy(&self, policy: vestige_core::MergePolicy) -> Result<(), StorageError> {
        let policy = vestige_core::MergePolicy::new(
            policy.match_threshold,
            policy.possible_threshold,
            policy.auto_apply,
        );
        write_merge_policy_file(&self.data_dir, &policy)?;
        *self
            .merge_policy
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(policy);
        Ok(())
    }

    fn sidecar_dir(&self, name: &str) -> PathBuf {
        let path = self.data_dir.join(name);
        let _ = std::fs::create_dir_all(&path);
        path
    }

    fn resolve_handle(&self, query: &str) -> HandleResolution {
        let query = query.trim();
        if query.is_empty() {
            return HandleResolution {
                kind: HandleKind::Unknown,
                ids: Vec::new(),
                exact: false,
                candidates: Vec::new(),
                handle_required: Some(HANDLE_REQUIRED_DETAIL.to_string()),
            };
        }
        let store = self.lock();
        // 1. O(1) exact node id lookup (native or imported).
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
        // 2. O(log N + K) unique prefix lookup for >= 8-char prefixes via BTreeMap::range.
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
        // 3. O(1) exact case-sensitive tag lookup via `StrataStore::tag_index`.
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
        HandleResolution {
            kind: HandleKind::Unknown,
            ids: Vec::new(),
            exact: false,
            candidates: Vec::new(),
            handle_required: Some(HANDLE_REQUIRED_DETAIL.to_string()),
        }
    }

    fn retire_affected(
        &self,
        ids: &[&str],
        _reason: &str,
    ) -> Vec<vestige_core::storage::RetireOutcome> {
        ids.iter()
            .map(|id| vestige_core::storage::RetireOutcome {
                id: (*id).to_string(),
                suppressed: false,
                suppression_count: 0,
                error: Some(pending("retire_affected").to_string()),
            })
            .collect()
    }

    fn backup_to(&self, path: &Path) -> Result<(), StorageError> {
        self.lock().backup_to(path).map_err(map_store)?;
        // The backup is complete; a stamp that fails to write only leaves
        // `needsBackup` set, it never fails the backup.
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
        // Drop the lock before autofire: that path locks the store again.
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
            let scope = self.lock().get_node(&node.id).map(|r| r.scope);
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
        change: &vestige_core::advanced::retroactive_backfill::SalienceChange,
    ) -> Result<Option<Value>, StorageError> {
        if !change.new_stability.is_finite() || change.new_stability <= 0.0 {
            return Err(StorageError::Refused("invalid salience stability".into()));
        }
        let mut store = self.lock();
        let expected = strata::kernel::canonical::to_q32_32(change.old_stability);
        if store
            .card_state(&change.memory_id)
            .is_none_or(|card| card.stability_q != expected)
        {
            return Err(StorageError::Refused(
                "backfill state changed after planning; rerun the idempotent pass".into(),
            ));
        }
        store
            .apply_backfill(strata::store::BackfillAdjustment {
                memory_id: change.memory_id.clone(),
                trigger_id: change.trigger_id.clone(),
                shared_entity: change.shared_entity.clone(),
                reason: change.reason.clone(),
                new_stability_q: strata::kernel::canonical::to_q32_32(change.new_stability),
                timestamp_ms: Utc::now().timestamp_millis(),
            })
            .map(|receipt| receipt.map(|r| salience_receipt_json(&r)))
            .map_err(map_store)
    }

    fn salience_receipts(&self) -> Result<Vec<Value>, StorageError> {
        Ok(self
            .lock()
            .backfill_receipts()
            .into_iter()
            .map(|r| salience_receipt_json(&r))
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
            .get_node(&id)
            .ok_or_else(|| StorageError::NotFound(id.clone()))?;
        let saved = project_node(&store, &record);
        drop(store);
        if let Err(error) = crate::tools::backfill::autofire(self, &id, scope) {
            // The save is already admitted. Never misreport it as failed and
            // cause a caller retry; a manual idempotent pass can recover.
            tracing::warn!(trigger_id = %id, %error, "backfill autofire failed after admitted save");
        }
        Ok(saved)
    }

    fn find_duplicate_by_canonical_hash(
        &self,
        scope: &str,
        content: &str,
    ) -> Result<Option<String>, StorageError> {
        let store = self.lock();
        store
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

    /// Latest `eff-` receipt naming `node_id`, via the same effect-index
    /// resolution `get_receipt` uses. `None` when no admitted effect names it.
    fn latest_receipt_id_for_node(&self, node_id: &str) -> Option<String> {
        let store = self.lock();
        resolve_proof(&store, node_id)
            .ok()
            .flatten()
            .map(|proof| receipt_id_for(proof.effect_seq))
    }

    fn node_effect_seq(&self, node_id: &str) -> Option<u64> {
        let store = self.lock();
        resolve_proof(&store, node_id)
            .ok()
            .flatten()
            .map(|proof| proof.effect_seq)
    }

    fn get_node(&self, id: &str) -> Result<Option<KnowledgeNode>, StorageError> {
        let store = self.lock();
        Ok(store
            .get_node(id)
            .filter(retrievable)
            .as_ref()
            .map(|record| project_node(&store, record)))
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
            .get_node(id)
            .is_some_and(|record| retrievable(&record) && record.scope == scope))
    }

    fn get_connections_for_memory(
        &self,
        memory_id: &str,
    ) -> Result<Vec<VestigeEdge>, StorageError> {
        let store = self.lock();
        Ok(store
            .get_connections_for_memory(memory_id)
            .iter()
            .filter(|edge| edge_visible(&store, edge))
            .map(project_edge)
            .collect())
    }

    fn get_all_connections(&self) -> Result<Vec<VestigeEdge>, StorageError> {
        let store = self.lock();
        Ok(store
            .edges()
            .iter()
            .filter(|edge| edge_visible(&store, edge))
            .map(project_edge)
            .collect())
    }

    fn save_connection(&self, connection: &VestigeEdge) -> Result<(), StorageError> {
        let edge = to_strata_edge(connection);
        self.lock()
            .save_connection(&edge)
            .map_err(map_store)
            .map(|_| ())
    }

    /// One gate decision, one effect and one data frame for the whole batch
    /// (`StrataStore::save_connections`): the edges land together or not at
    /// all, and the returned `eff-` receipt lists every one of them.
    fn save_connections(
        &self,
        connections: &[VestigeEdge],
    ) -> Result<Option<String>, StorageError> {
        if connections.is_empty() {
            return Ok(None);
        }
        let edges: Vec<strata::store::ConnectionRecord> =
            connections.iter().map(to_strata_edge).collect();
        self.lock()
            .save_connections(&edges)
            .map_err(map_store)
            .map(|effect_seq| Some(receipt_id_for(effect_seq)))
    }

    fn admit_projection(
        &self,
        memory_ids: &[String],
        target: &str,
        region: &[u8],
    ) -> Result<(String, String), StorageError> {
        let secret_hits = blocking_secrets(target);
        if !secret_hits.is_empty() {
            return Err(StorageError::SecretDetected { kinds: secret_hits });
        }
        if let Some(first) = crate::tools::bot_fleet::scan_concealed_unicode(target).first() {
            return Err(StorageError::Init(format!(
                "UNICODE_CONCEALMENT_REJECTED in projection target: {} ({})",
                first.kind, first.codepoint
            )));
        }
        let hash = blake3::hash(region).to_hex().to_string();
        let mut store = self.lock();
        for id in memory_ids {
            if store.get_node(id).is_none() {
                return Err(StorageError::NotFound(id.clone()));
            }
        }
        let mut sources: Vec<String> = memory_ids.to_vec();
        if sources.is_empty() {
            let id = store
                .ingest_in_scope(
                    strata::store::IngestInput {
                        content: target.to_string(),
                        source: Some(strata::store::SourceKey {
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
            let edge = strata::store::ConnectionRecord {
                source_id: source.clone(),
                target_id: target.to_string(),
                strength_milli: 1000,
                link_type: strata::store::EdgeKind::ProjectedTo.as_str().to_string(),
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
        let mut records: Vec<strata::store::NodeRecord> = store
            .nodes()
            .into_iter()
            .filter(|record| record.scope == scope && record.is_live())
            .filter(|record| after.is_none_or(|cursor| record.id.as_str() > cursor))
            .collect();
        records.sort_by(|left, right| left.id.cmp(&right.id));
        let has_more = records.len() > limit;
        records.truncate(limit);
        let nodes = records
            .iter()
            .map(|record| project_node(&store, record))
            .collect();
        Ok((nodes, has_more))
    }

    fn mark_reviewed(&self, id: &str, rating: Rating) -> Result<KnowledgeNode, StorageError> {
        let mut store = self.lock();
        let score = u8::try_from(rating.as_i32())
            .map_err(|_| StorageError::Init("rating must be 1..=4".into()))?;
        store.review(id, score).map_err(map_store)?;
        let record = store
            .get_node(id)
            .ok_or_else(|| StorageError::NotFound(id.to_string()))?;
        Ok(project_node(&store, &record))
    }

    fn superseded_node_ids(&self) -> Result<HashSet<String>, StorageError> {
        Ok(self
            .lock()
            .supersession_pairs()
            .into_iter()
            .map(|(id, _)| id)
            .collect())
    }

    /// Recorded-edge subgraph for `graph` action `memory_graph`.
    ///
    /// Walks only edges the log admitted. Superseded nodes are omitted when
    /// that trail exists, so a retired record cannot stay in the picture or
    /// bridge two live ones. Node order is BFS by hop, each hop sorted by id;
    /// edges are sorted by source, target, link type, then creation time.
    /// The live memory with the most recorded links: a count of link records
    /// on the log, never a similarity. Only links whose two ends are both
    /// live count, the same test the subgraph walk applies, so the answer is
    /// always a center that walk can open. `None` when no memory has a link.
    /// Ties go to the newest memory, then to the smallest id.
    fn get_most_connected_memory(&self) -> Result<Option<String>, StorageError> {
        fn is_live_node<'a>(
            store: &strata::store::StrataStore,
            superseded: &HashSet<String>,
            seen: &mut std::collections::HashMap<&'a str, Option<(usize, i64)>>,
            id: &'a str,
        ) -> bool {
            if let Some(entry) = seen.get(id) {
                return entry.is_some();
            }
            let entry = store
                .get_node(id)
                .filter(|record| record.is_live() && !superseded.contains(id))
                .map(|record| (0, record.created_at_ms));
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
        // id -> (links, created_at_ms); `None` marks an end that is not live.
        let mut seen: std::collections::HashMap<&str, Option<(usize, i64)>> =
            std::collections::HashMap::new();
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
            .max_by(
                |(a_id, (a_links, a_created)), (b_id, (b_links, b_created))| {
                    a_links
                        .cmp(b_links)
                        .then(a_created.cmp(b_created))
                        .then_with(|| b_id.cmp(a_id))
                },
            )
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
            !superseded.contains(id) && store.get_node(id).is_some_and(|record| record.is_live())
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
            let room = max_nodes.saturating_sub(visited.len());
            let taken: Vec<String> = next.into_iter().take(room).collect();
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
            .filter(|edge| seen.contains(&edge.source_id) && seen.contains(&edge.target_id))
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
                    .get_node(id)
                    .filter(strata::store::NodeRecord::is_live)
                    .map(|record| project_node(&store, &record))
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
            let score = store
                .retrievability_at(&record.id, as_of)
                .ok()
                .flatten()
                .unwrap_or(0.0);
            total += 1;
            sum += score;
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
            let score = store
                .retrievability_at(&record.id, as_of)
                .ok()
                .flatten()
                .unwrap_or(0.0);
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
        Ok((bands[0], bands[1], bands[2], bands[3]))
    }

    fn get_avg_retention(&self) -> Result<f64, StorageError> {
        Ok(self.get_stats()?.average_retention)
    }

    fn get_retention_distribution(&self) -> Result<Vec<(String, i64)>, StorageError> {
        let store = self.lock();
        let as_of = store.head_clock_ms();
        let mut counts: BTreeMap<&'static str, i64> = BTreeMap::new();
        for record in store.node_map().values().filter(|r| retrievable(r)) {
            let score = store
                .retrievability_at(&record.id, as_of)
                .ok()
                .flatten()
                .unwrap_or(0.0);
            *counts.entry(retention_bucket(score)).or_default() += 1;
        }
        Ok(counts
            .into_iter()
            .map(|(bucket, count)| (bucket.to_string(), count))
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
            .filter(|record| retrievable(record))
            .filter(|record| {
                store
                    .retrievability_at(&record.id, as_of)
                    .ok()
                    .flatten()
                    .unwrap_or(0.0)
                    < threshold
            })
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
        if proof.action == strata::store::EffectAction::Edge {
            // An edge receipt covers one edge or a batch of them; it lists
            // every edge whose two memories are still live.
            let edges = visible_edge_proofs(&store, receipt_id).map_err(map_store)?;
            return Ok(receipt_from_edge_batch(&store, &edges));
        }
        if edge_proof_hidden(&store, &proof) {
            return Ok(None);
        }
        let trust = store
            .retrievability(&proof.node_id)
            .ok()
            .flatten()
            .unwrap_or(0.0);
        Ok(Some(receipt_from_proof(&proof, trust)))
    }

    /// The newest memory receipts the log proves, newest first: one per
    /// admitted effect, the same receipt `get_receipt` gives for its `eff-` id.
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

    /// The receipts of one Strata run (see [`tally_runs`]), newest first:
    /// every admitted effect that names the memory `run_id`.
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

    fn list_agent_runs(
        &self,
        limit: usize,
    ) -> Result<Vec<vestige_core::AgentRunSummary>, StorageError> {
        let store = self.lock();
        Ok(tally_runs(&store, RunSelection::Newest(limit))?
            .into_iter()
            .map(|t| run_summary(&t))
            .collect())
    }

    fn get_agent_run(
        &self,
        run_id: &str,
    ) -> Result<Option<vestige_core::AgentRunSummary>, StorageError> {
        let store = self.lock();
        Ok(tally_runs(&store, RunSelection::One(run_id))?
            .into_iter()
            .next()
            .map(|t| run_summary(&t)))
    }

    /// One Strata run's timeline, oldest first: a `memory.write` per admitted
    /// effect that names the memory `run_id`. Empty for an id that is not a
    /// live memory.
    fn get_trace(&self, run_id: &str) -> Result<Vec<vestige_core::MemoryTraceEvent>, StorageError> {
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
    ) -> Result<Option<vestige_core::storage::RetrievalReplayCapsuleSummary>, StorageError> {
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
        // The receipt tool replaces this with the log proof. LegacyUnsigned
        // only means "no DSSE envelope"; the effect itself is checked in get_receipt.
        let Some(proof) = resolve_proof(&store, receipt_id).map_err(map_store)? else {
            return Ok(None);
        };
        let shown = if proof.action == strata::store::EffectAction::Edge {
            !visible_edge_proofs(&store, receipt_id)
                .map_err(map_store)?
                .is_empty()
        } else {
            !edge_proof_hidden(&store, &proof)
        };
        Ok(shown.then_some(ReceiptAttestationStatus::LegacyUnsigned))
    }

    fn create_context_ablation_replay(
        &self,
        _source_receipt_id: &str,
        _withheld_slots: &[String],
    ) -> Result<vestige_core::storage::DurableCounterfactualReplay, StorageError> {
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
            .is_some_and(|proof| proof.action == strata::store::EffectAction::Edge)
        {
            let edges = visible_edge_proofs(&store, receipt_id).map_err(map_store)?;
            return replay_edge_receipt(&store, &folded, receipt_id, &edges);
        }
        let Some((node_id, seq)) = lookup_origin(&store, receipt_id) else {
            return Err(StorageError::NotFound(format!(
                "Receipt '{receipt_id}' was not found"
            )));
        };
        let mut mismatches = Vec::new();
        let live_digest = store.state_digest();
        if live_digest != folded.state_digest {
            mismatches.push("state_digest".to_string());
        }
        if store.mesh_digest() != folded.mesh_digest {
            mismatches.push("mesh_digest".to_string());
        }
        match (store.get_node(&node_id), folded.nodes.get(&node_id)) {
            (Some(live), Some(replayed)) => {
                mismatches.extend(node_field_mismatches(&node_id, &live, replayed));
            }
            _ => mismatches.push(format!("node:{node_id}:missing")),
        }
        if folded.origins.get(&node_id).copied() != Some(seq) {
            mismatches.push(format!("origin:{node_id}"));
        }
        let live_score = store.retrievability(&node_id).ok().flatten().unwrap_or(0.0);
        let folded_score = folded.retrievability.get(&node_id).copied().unwrap_or(0.0);
        if live_score.to_bits() != folded_score.to_bits() {
            mismatches.push(format!("retrievability:{node_id}"));
        }
        mismatches.extend(folded.gate_mismatches);
        mismatches.extend(folded.gaps);
        mismatches.sort();
        mismatches.dedup();
        let matched = mismatches.is_empty();
        Ok(json!({
            "action": "replay",
            "kind": "strata",
            "readOnly": true,
            "receiptId": receipt_id_for(seq),
            "nodeId": node_id,
            "effectSeq": seq,
            "matched": matched,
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
        let mut out = Vec::new();
        let cap = usize::try_from(limit).unwrap_or(0);
        for record in store.node_map().values() {
            if !retrievable(record) || record.node_type != node_type || record.scope != scope {
                continue;
            }
            if tag.is_some_and(|wanted| !record.tags.iter().any(|stored| stored == wanted)) {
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
        let mut counts: std::collections::BTreeMap<String, usize> =
            std::collections::BTreeMap::new();
        for record in store.node_map().values() {
            if !retrievable(record) || record.node_type != node_type {
                continue;
            }
            if tag.is_some_and(|wanted| !record.tags.iter().any(|stored| stored == wanted)) {
                continue;
            }
            *counts.entry(record.scope.clone()).or_default() += 1;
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
    ) -> Result<std::collections::HashMap<String, Vec<CodeAnchor>>, StorageError> {
        // A memory with no anchors (or a retired one) is absent from the map;
        // the retrieval path reports that as unverifiable, never as stale.
        let store = self.lock();
        let mut out = std::collections::HashMap::new();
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
        // SQLite's INSERT OR REPLACE keeps the last row for a repeated id.
        // The log admits one row per id, so fold repeats the same way.
        let mut rows: Vec<strata::store::AnchorRecord> = Vec::with_capacity(anchors.len());
        for anchor in anchors {
            let row = stored_anchor(anchor);
            match rows.iter_mut().find(|kept| kept.id == row.id) {
                Some(kept) => *kept = row,
                None => rows.push(row),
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
                .any(|anchor| anchor.node_id != node_id || !anchor.is_verifiable())
        {
            return Err(StorageError::Init(
                "Replacement requires complete verifiable anchors for this memory".into(),
            ));
        }
        let mut store = self.lock();
        let is_code_memory = store.get_node(node_id).is_some_and(|record| {
            retrievable(&record)
                && record.scope == scope.trim()
                && matches!(record.node_type.as_str(), "pattern" | "decision")
        });
        if !is_code_memory {
            return Err(StorageError::Init(
                "Code memory not found in requested scope".into(),
            ));
        }
        // Replaced evidence has not been checked yet, same as the SQLite path.
        let rows = anchors
            .iter()
            .map(|anchor| strata::store::AnchorRecord {
                last_verified_at_ms: None,
                last_status: None,
                ..stored_anchor(anchor)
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
        // An unknown anchor, or one whose memory is retired, appends nothing.
        self.lock()
            .record_anchor_verdict(anchor_id, status.as_str(), checked_at.timestamp_millis())
            .map_err(map_store)?;
        Ok(())
    }

    fn projection_candidates(
        &self,
        scope: &str,
        min_retention: f64,
        limit: i32,
    ) -> Result<Vec<KnowledgeNode>, StorageError> {
        // Same predicate as the SQLite projection query. Content is not scanned.
        // The log has no suppression record, so that filter is empty. Read-only.
        let scope = projection_scope(scope)?;
        let store = self.lock();
        let now_ms = Utc::now().timestamp_millis();
        let cap = usize::try_from(limit.max(0)).unwrap_or(0);
        let nodes = store.nodes();
        let mut matched: Vec<strata::store::NodeRecord> = nodes
            .into_iter()
            .filter(|record| {
                if record.scope != scope || record.superseded_by.is_some() {
                    return false;
                }
                if record.valid_from_ms > now_ms || record.valid_until_ms <= now_ms {
                    return false;
                }
                if !projection_durable(record) {
                    return false;
                }
                let retention = store
                    .retrievability(&record.id)
                    .ok()
                    .flatten()
                    .unwrap_or(0.0);
                retention >= min_retention
            })
            .collect();
        matched.sort_by(|a, b| {
            projection_rank(&a.node_type)
                .cmp(&projection_rank(&b.node_type))
                .then_with(|| b.created_at_ms.cmp(&a.created_at_ms))
                .then_with(|| a.id.cmp(&b.id))
        });
        matched.truncate(cap);
        Ok(matched
            .iter()
            .map(|record| project_node(&store, record))
            .collect())
    }

    fn get_walk_receipt(
        &self,
        _receipt_id: &str,
    ) -> Result<Option<vestige_core::storage::StoredWalkReceipt>, StorageError> {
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
        // Query recall is not a Strata operation, even when the text happens
        // to equal a node's content: discovery is by exact handle only
        // (recall with `handle`). Refusing here keeps the auto-routed
        // "concrete" path from answering what the hybrid path refuses.
        Err(similarity("recall"))
    }

    fn blast_radius(
        &self,
        root_id: &str,
        open_only: bool,
    ) -> Result<vestige_core::BlastReport, StorageError> {
        self.blast_radius_with_link_types(root_id, open_only, &vestige_core::BLAST_LINK_TYPES)
    }

    fn blast_radius_with_link_types(
        &self,
        root_id: &str,
        open_only: bool,
        link_types: &[&str],
    ) -> Result<vestige_core::BlastReport, StorageError> {
        let store = self.lock();
        let root = store
            .get_node(root_id)
            .ok_or_else(|| StorageError::NotFound(root_id.to_string()))?;
        let root_node = project_node(&store, &root);
        let now = Utc::now();
        let open = |node: &KnowledgeNode| node.valid_until.is_none_or(|until| until > now);
        let mut affected = vec![vestige_core::BlastAffected {
            id: root_node.id.clone(),
            via: "root".to_string(),
            depth: 0,
        }];
        let mut visited = HashSet::from([root_node.id.clone()]);
        let mut queue = std::collections::VecDeque::from([(root_node.id.clone(), 0u32)]);
        while let Some((current, depth)) = queue.pop_front() {
            if depth >= vestige_core::BLAST_MAX_DEPTH {
                continue;
            }
            for edge in store.get_connections_for_memory(&current) {
                if edge.source_id != current
                    || !link_types.contains(&edge.link_type.as_str())
                    || edge.target_id == current
                {
                    continue;
                }
                let target = edge.target_id.clone();
                if !visited.insert(target.clone()) {
                    continue;
                }
                let Some(record) = store.get_node(&target) else {
                    continue;
                };
                let node = project_node(&store, &record);
                if open_only && !open(&node) {
                    continue;
                }
                affected.push(vestige_core::BlastAffected {
                    id: target.clone(),
                    via: edge.link_type,
                    depth: depth + 1,
                });
                queue.push_back((target, depth + 1));
            }
        }
        if let Some(rest) = affected.get_mut(1..) {
            rest.sort_by(|a, b| (a.depth, &a.id).cmp(&(b.depth, &b.id)));
        }
        let total = affected.len();
        Ok(vestige_core::BlastReport {
            root_id: root_node.id,
            affected,
            total,
        })
    }

    fn recall(
        &self,
        _input: vestige_core::RecallInput,
    ) -> Result<Vec<KnowledgeNode>, StorageError> {
        Err(similarity("recall"))
    }

    fn tag_vocabulary(
        &self,
        _scope: Option<&str>,
    ) -> Result<vestige_core::storage::TagVocabulary, StorageError> {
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
            || source_tags.iter().any(|tag| tag.trim().is_empty())
            || target_tag.trim().is_empty()
        {
            return Err(StorageError::Init(
                "tag mutation requires nonempty exact tags".into(),
            ));
        }
        let target = target_tag.trim();
        let kinds = blocking_secrets(target);
        if !kinds.is_empty() {
            return Err(StorageError::SecretDetected { kinds });
        }
        let nodes = self.nodes();
        let selected = in_scope(&nodes, scope);
        let mut affected = Vec::new();
        let mut source_counts = serde_json::Map::new();
        for tag in source_tags {
            let tag = tag.trim();
            let mut count = 0i64;
            for node in &selected {
                if node.tags.iter().any(|stored| stored == tag) && !affected.contains(&node.id) {
                    affected.push(node.id.clone());
                }
                if node.tags.iter().any(|stored| stored == tag) {
                    count += 1;
                }
            }
            source_counts.insert(tag.to_string(), json!(count));
        }
        affected.sort();
        let target_count = selected
            .iter()
            .filter(|node| node.tags.iter().any(|stored| stored == target))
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
            .filter(|record| record.is_live())
            .filter(|record| {
                if !retrievable(record) {
                    return false;
                }
                let created = ms_to_dt(record.created_at_ms);
                start.is_none_or(|start| created >= start)
                    && end.is_none_or(|end| created <= end)
                    && node_type.is_none_or(|kind| record.node_type == kind)
                    && tags.is_none_or(|tags| {
                        tags.is_empty()
                            || tags
                                .iter()
                                .any(|tag| record.tags.iter().any(|stored| stored == tag))
                    })
            })
            .map(|record| project_node(&store, record))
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
            .filter(|record| retrievable(record) && scope.is_none_or(|scope| record.scope == scope))
            .map(|record| {
                let retrieval = store
                    .retrievability(&record.id)
                    .ok()
                    .flatten()
                    .unwrap_or(0.0);
                let (never_accessed, access_unknown) = hygiene_access(&store, &record);
                HygieneNodeSummary {
                    id: record.id,
                    node_type: record.node_type,
                    created_at: ms_to_dt(record.created_at_ms),
                    retention_strength: retrieval,
                    tags: record.tags,
                    valid_from: Some(ms_to_dt(record.valid_from_ms)),
                    valid_until: (record.valid_until_ms != VALID_FOREVER_MS)
                        .then(|| ms_to_dt(record.valid_until_ms)),
                    superseded: false,
                    content_bytes: record.content.len(),
                    content_preview: record.content.chars().take(140).collect(),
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
    ) -> Result<Vec<vestige_core::advanced::MergeOperation>, StorageError> {
        Ok(Vec::new())
    }

    fn list_merge_operations(
        &self,
        limit: usize,
    ) -> Result<Vec<vestige_core::advanced::MergeOperation>, StorageError> {
        let mut writes = live_node_writes(&self.lock());
        writes.sort_by_key(|write| std::cmp::Reverse(write.frame_seq));
        writes.truncate(limit);
        Ok(writes.into_iter().map(merge_operation).collect())
    }

    fn get_merge_operation(
        &self,
        operation_id: &str,
    ) -> Result<Option<vestige_core::advanced::MergeOperation>, StorageError> {
        let Some(frame) = parse_op_frame(operation_id) else {
            return Ok(None);
        };
        Ok(live_node_writes(&self.lock())
            .into_iter()
            .find(|write| write.frame_seq == frame)
            .map(merge_operation))
    }

    fn merge_undo(
        &self,
        op_id: &str,
    ) -> Result<vestige_core::advanced::MergeOperation, StorageError> {
        let frame = parse_op_frame(op_id)
            .ok_or_else(|| StorageError::NotFound(format!("operation {op_id}")))?;
        let mut store = self.lock();
        // Versions this write's node retired (an edit's predecessors). The
        // undo brings them back, so the operation reports them as affected.
        let predecessors: Vec<String> = store
            .node_writes()
            .into_iter()
            .find(|write| write.frame_seq == frame)
            .map_or_default(|write| {
                store
                    .supersession_pairs()
                    .into_iter()
                    .filter(|(_, successor)| *successor == write.record.id)
                    .map(|(old, _)| old)
                    .collect()
            });
        let new_seq = store.undo_node_write(frame).map_err(map_store)?;
        let mut op = store
            .node_writes()
            .into_iter()
            .find(|write| write.frame_seq == new_seq)
            .map(merge_operation)
            .ok_or_else(|| {
                StorageError::Init("compensating record vanished after append".into())
            })?;
        for id in predecessors {
            if store.get_node(&id).is_some_and(|node| node.is_live())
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
            .filter(|edge| edge_visible(&store, edge))
        {
            if edge.link_type == "anchored_to" || edge.link_type == "touched" {
                linked.insert(edge.source_id.clone());
                linked.insert(edge.target_id.clone());
            }
            *counts.entry(edge.link_type).or_default() += 1;
        }
        // Same population as `StrataStore::node_count`: live nodes, every scope.
        // `retrievable` is `superseded_by.is_none()`, which is `NodeRecord::is_live`.
        let live: Vec<strata::store::NodeRecord> =
            store.nodes().into_iter().filter(retrievable).collect();
        let total_nodes = live.len() as u64;
        let anchored_nodes = live
            .iter()
            .filter(|record| code_anchored(&store, record, &linked))
            .count() as u64;
        let newest_commit = live
            .iter()
            .filter(|record| is_git_commit_node(record))
            .max_by(|left, right| {
                left.created_at_ms
                    .cmp(&right.created_at_ms)
                    .then_with(|| left.id.cmp(&right.id))
            });
        let (newest_git_commit_record, newest_git_commit_record_age_days) = match newest_commit {
            Some(record) => (
                Some(ms_to_dt(record.created_at_ms).to_rfc3339()),
                Some(whole_days_since(
                    record.created_at_ms,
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
        let now = Utc::now();
        let cutoff = now - chrono::Duration::hours(9);
        let retired = self.superseded_node_ids().unwrap_or_default();
        let nodes = self.get_all_nodes(i32::MAX, 0)?;
        let receipts = self.salience_receipts().unwrap_or_default();
        let undone: HashSet<String> = receipts
            .iter()
            .filter_map(|r| {
                r.get("undo_of")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            })
            .collect();
        let mut captured_by: std::collections::HashMap<String, (String, DateTime<Utc>)> =
            std::collections::HashMap::new();
        for row in &receipts {
            if row.get("undo_of").is_some_and(|v| !v.is_null()) {
                continue;
            }
            if row
                .get("receipt_id")
                .and_then(Value::as_str)
                .is_some_and(|rid| undone.contains(rid))
            {
                continue;
            }
            let Some(mem_id) = row
                .get("memory_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let Some(trig_id) = row
                .get("trigger_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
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
    ) -> Result<vestige_core::storage::ActorMutationOutcome, StorageError> {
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
    ) -> Result<vestige_core::storage::ActorMutationOutcome, StorageError> {
        self.actor_review(id, claimed_role, tool, DEMOTE_RATING, "oppose")
    }

    fn purge_node(
        &self,
        _id: &str,
        _reason: Option<&str>,
    ) -> Result<vestige_core::storage::PurgeReport, StorageError> {
        Err(withheld("purge"))
    }

    fn delete_node(&self, _id: &str) -> Result<bool, StorageError> {
        Err(pending("delete_node"))
    }

    fn get_active_intentions(
        &self,
    ) -> Result<Vec<vestige_core::storage::IntentionRecord>, StorageError> {
        let rows = self.intentions()?;
        Ok(sort_intentions(
            rows.into_iter()
                .filter(|row| is_prospective(row) && row.status == "active")
                .collect(),
        ))
    }

    fn get_active_intentions_in_scope(
        &self,
        scope: &str,
    ) -> Result<Vec<vestige_core::storage::IntentionRecord>, StorageError> {
        let scope = scope.trim();
        let rows = self.intentions()?;
        Ok(sort_intentions(
            rows.into_iter()
                .filter(|row| {
                    is_prospective(row) && row.status == "active" && row.effective_scope() == scope
                })
                .collect(),
        ))
    }

    fn get_intention(
        &self,
        id: &str,
    ) -> Result<Option<vestige_core::storage::IntentionRecord>, StorageError> {
        match self.lock().get_intention(id) {
            Some(record) => {
                let row = core_intention(&record)?;
                if !is_prospective(&row) {
                    return Ok(None);
                }
                Ok(Some(row))
            }
            None => Ok(None),
        }
    }

    fn get_intentions_by_status(
        &self,
        status: &str,
    ) -> Result<Vec<vestige_core::storage::IntentionRecord>, StorageError> {
        let rows = self.intentions()?;
        Ok(sort_intentions(
            rows.into_iter()
                .filter(|row| is_prospective(row) && row.status == status)
                .collect(),
        ))
    }

    fn get_overdue_intentions(
        &self,
    ) -> Result<Vec<vestige_core::storage::IntentionRecord>, StorageError> {
        let now = Utc::now();
        let mut rows = self.intentions()?;
        rows.retain(|row| {
            is_prospective(row)
                && row.status == "active"
                && row.deadline.is_some_and(|deadline| deadline < now)
        });
        rows.sort_by(|a, b| a.deadline.cmp(&b.deadline).then(a.id.cmp(&b.id)));
        Ok(rows)
    }

    fn save_intention(
        &self,
        intention: &vestige_core::storage::IntentionRecord,
    ) -> Result<(), StorageError> {
        gate_intention(intention)?;
        self.lock()
            .upsert_intentions(vec![stored_intention(intention)])
            .map_err(map_store)
            .map(|_| ())
    }

    fn snooze_intention(&self, id: &str, until: DateTime<Utc>) -> Result<bool, StorageError> {
        let mut store = self.lock();
        let Some(current) = store.get_intention(id) else {
            return Ok(false);
        };
        if current.source_type == crate::intention_graph_log::SOURCE {
            return Ok(false);
        }
        let mut record = core_intention(&current)?;
        if matches!(record.status.as_str(), "fulfilled" | "cancelled") {
            return Ok(false);
        }
        record.status = "snoozed".to_string();
        record.snoozed_until = Some(until);
        store
            .upsert_intentions(vec![stored_intention(&record)])
            .map_err(map_store)?;
        Ok(true)
    }

    fn update_intention_status(&self, id: &str, status: &str) -> Result<bool, StorageError> {
        let mut store = self.lock();
        let Some(current) = store.get_intention(id) else {
            return Ok(false);
        };
        if current.source_type == crate::intention_graph_log::SOURCE {
            return Ok(false);
        }
        let mut record = core_intention(&current)?;
        record.status = status.to_string();
        record.fulfilled_at = if status == "fulfilled" {
            Some(Utc::now())
        } else {
            None
        };
        store
            .upsert_intentions(vec![stored_intention(&record)])
            .map_err(map_store)?;
        Ok(true)
    }

    fn commit_intention_check(
        &self,
        changes: &[(
            vestige_core::storage::IntentionRecord,
            vestige_core::storage::IntentionRecord,
        )],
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
                let id = &old.id;
                return Err(format!(
                    "Intention '{id}' changed during check; retry the check"
                ));
            };
            if !current.same_claim(&stored_intention(old)) {
                let id = &old.id;
                return Err(format!(
                    "Intention '{id}' changed during check; retry the check"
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
        // A Strata suppression hides the memory from every read. The log
        // keeps its bytes, which is what suppress has always meant (it never
        // deleted); on Strata it cannot be reversed.
        let mut store = self.lock();
        let receipt = retire_live(&mut store, id, strata::store::RULE_SUPPRESS, false)?;
        // A GhostLink composition record names both members in its source
        // key. Suppression hides a memory from every read, so each live
        // record composed from it is withdrawn with it, through the gate
        // with its own receipt.
        let compositions: Vec<String> = store
            .nodes()
            .into_iter()
            .filter(strata::store::NodeRecord::is_live)
            .filter(|record| {
                strata::store::composition_pair(record).is_some_and(|(a, b)| a == id || b == id)
            })
            .map(|record| record.id)
            .collect();
        for record in compositions {
            retire_live(&mut store, &record, strata::store::RULE_SUPPRESS, false)?;
        }
        // The trait returns a node, not a receipt. `source` carries the eff-
        // id for this call only; the log record is unchanged.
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
        let kinds = blocking_secrets(new_content);
        if !kinds.is_empty() {
            return Err(StorageError::SecretDetected { kinds });
        }
        let mut store = self.lock();
        if store.get_node(id).is_none() {
            return Err(StorageError::NotFound(id.to_string()));
        }
        // StrataStore::edit now migrates prior code anchors inside the same tool_call transaction.
        store
            .edit(
                id,
                new_content,
                &strata::store::AdmissionContext {
                    rule_id: Some(strata::store::RULE_EDIT.to_string()),
                    confirm: false,
                    human_confirmed: false,
                },
            )
            .map_err(map_store)?;
        Ok(())
    }
}

impl StrataMemory {
    fn intentions(&self) -> Result<Vec<vestige_core::storage::IntentionRecord>, StorageError> {
        self.lock()
            .intentions()
            .iter()
            .map(core_intention)
            .collect()
    }

    fn review_memory(&self, id: &str, rating: u8) -> Result<KnowledgeNode, StorageError> {
        let mut store = self.lock();
        if store.get_node(id).is_none() {
            return Err(StorageError::NotFound(id.to_string()));
        }
        store.review(id, rating).map_err(map_store)?;
        let record = store
            .get_node(id)
            .ok_or_else(|| StorageError::NotFound(id.to_string()))?;
        Ok(project_node(&store, &record))
    }

    /// Bound-actor path. The admitted fact is the FSRS review. The endorsement
    /// block quotes this call; it is not a second log vote.
    fn actor_review(
        &self,
        id: &str,
        claimed_role: Option<&str>,
        tool: &str,
        rating: u8,
        endorsement_kind: &str,
    ) -> Result<vestige_core::storage::ActorMutationOutcome, StorageError> {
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
        Ok(vestige_core::storage::ActorMutationOutcome {
            before,
            node,
            receipt,
            endorsement: vestige_core::storage::EndorsementEventRecord {
                event_id,
                memory_id: id.to_string(),
                actor_did,
                claimed_role: resolution.claimed_role.clone(),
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

    /// Quantized FSRS card: stability, difficulty, last_seq, reps, lapses.
    pub fn card_q(&self, id: &str) -> Option<(i64, i64, u64, u32, u32)> {
        self.lock().card_state(id).map(|card| {
            (
                card.stability_q,
                card.difficulty_q,
                card.last_seq,
                card.review_count,
                card.lapse_count,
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
        let mut records: Vec<&strata::store::NodeRecord> = store
            .node_map()
            .values()
            .filter(|record| retrievable(record) && scope.is_none_or(|scope| record.scope == scope))
            .collect();
        let offset = usize::try_from(offset).unwrap_or(0);
        if offset >= records.len() || limit <= 0 {
            return Ok(Vec::new());
        }
        let end = offset
            .saturating_add(usize::try_from(limit).unwrap_or(0))
            .min(records.len());
        let cmp = |a: &&strata::store::NodeRecord, b: &&strata::store::NodeRecord| {
            b.created_at_ms.cmp(&a.created_at_ms).then(a.id.cmp(&b.id))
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
            .map(|record| project_node(&store, record))
            .collect())
    }

    /// GhostLink bridge lens (the owner ruling of 2026-09-28): pool pairs
    /// within three undirected hops over recorded touched / derived_from /
    /// closed_by edges, never woven, scored by hop proximity, composition
    /// novelty, retention trust and prior outcomes. Tags filter by exact
    /// identity; no content, tag-name or term overlap is computed.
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

/// Same precedence as the SQLite `fsrs_config` read when no row is stored:
/// env, then [`vestige_core::MergePolicy::default`], then `MergePolicy::new`
/// (clamp, and `possible <= match`).
fn merge_policy_from_env() -> vestige_core::MergePolicy {
    let default = vestige_core::MergePolicy::default();
    let env_f32 = |name: &str, fallback: f32| -> f32 {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse::<f32>().ok())
            .unwrap_or(fallback)
    };
    let auto_apply = std::env::var("VESTIGE_MERGE_AUTO_APPLY")
        .ok()
        .map_or(default.auto_apply, |value| {
            value == "1" || value.eq_ignore_ascii_case("true")
        });
    vestige_core::MergePolicy::new(
        env_f32("VESTIGE_MERGE_MATCH_THRESHOLD", default.match_threshold),
        env_f32(
            "VESTIGE_MERGE_POSSIBLE_THRESHOLD",
            default.possible_threshold,
        ),
        auto_apply,
    )
}

fn read_merge_policy_file(
    data_dir: &Path,
) -> Result<Option<vestige_core::MergePolicy>, StorageError> {
    let path = merge_policy_path(data_dir);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(StorageError::Io(err)),
    };
    let policy: vestige_core::MergePolicy = serde_json::from_slice(&bytes)
        .map_err(|err| StorageError::Init(format!("merge policy file is not readable: {err}")))?;
    Ok(Some(vestige_core::MergePolicy::new(
        policy.match_threshold,
        policy.possible_threshold,
        policy.auto_apply,
    )))
}

fn write_merge_policy_file(
    data_dir: &Path,
    policy: &vestige_core::MergePolicy,
) -> Result<(), StorageError> {
    let bytes = serde_json::to_vec(policy)
        .map_err(|err| StorageError::Init(format!("merge policy encode failed: {err}")))?;
    let path = merge_policy_path(data_dir);
    let tmp = data_dir.join(format!("{MERGE_POLICY_FILE}.tmp"));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

fn parse_op_frame(operation_id: &str) -> Option<u64> {
    let rest = operation_id.strip_prefix("op-")?;
    if rest.len() != 16 || !rest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(rest, 16).ok()
}

/// Node writes whose node is still live. The changelog and operation reads
/// are read tools, so a retired node's id stays out of them like every other
/// read; the frames themselves remain on the log.
fn live_node_writes(store: &strata::store::StrataStore) -> Vec<strata::store::NodeWrite> {
    store
        .node_writes()
        .into_iter()
        .filter(|write| {
            store
                .get_node(&write.record.id)
                .is_some_and(|node| node.is_live())
        })
        .collect()
}

fn merge_operation(write: strata::store::NodeWrite) -> vestige_core::advanced::MergeOperation {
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
    vestige_core::advanced::MergeOperation {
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

/// Replay an edge receipt: the refolded log must reach the live state, and
/// every edge the receipt covers must be in it. `edges` is one proof for a
/// single edge and one per edge for a batch; an empty list means every edge
/// names a retired memory, and the receipt stays hidden like the memory.
fn replay_edge_receipt(
    store: &strata::store::StrataStore,
    folded: &strata::store::Refold,
    receipt_id: &str,
    edges: &[strata::store::EffectProof],
) -> Result<Value, StorageError> {
    let Some(first) = edges.first() else {
        return Err(StorageError::NotFound(format!(
            "Receipt '{receipt_id}' was not found"
        )));
    };
    let receipt_id = receipt_id_for(first.effect_seq);
    let mut mismatches = Vec::new();
    let live_digest = store.state_digest();
    if live_digest != folded.state_digest {
        mismatches.push("state_digest".to_string());
    }
    if store.mesh_digest() != folded.mesh_digest {
        mismatches.push("mesh_digest".to_string());
    }
    let live = store.edges();
    let mut listed = Vec::with_capacity(edges.len());
    for proof in edges {
        let (target, kind) = proof.edge.clone().unwrap_or_default();
        let present = live.iter().any(|edge| {
            edge.source_id == proof.node_id && edge.target_id == target && edge.link_type == kind
        });
        if !present {
            mismatches.push(format!("edge:{}:{kind}:{target}:missing", proof.node_id));
        }
        listed.push(json!({ "source": proof.node_id, "target": target, "kind": kind }));
    }
    mismatches.extend(folded.gate_mismatches.iter().cloned());
    mismatches.extend(folded.gaps.iter().cloned());
    mismatches.sort();
    mismatches.dedup();
    Ok(json!({
        "action": "replay",
        "kind": "strata",
        "readOnly": true,
        "receiptId": receipt_id,
        // The first edge, as a single-edge receipt has always shown it.
        "edge": listed.first(),
        // Every edge the receipt covers, in the order the write lists them.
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

fn lookup_origin(
    store: &strata::store::StrataStore,
    receipt_or_node: &str,
) -> Option<(String, u64)> {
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
