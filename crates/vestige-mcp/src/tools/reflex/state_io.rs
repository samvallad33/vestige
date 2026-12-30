use super::*;

#[derive(Debug, Default, Serialize, Deserialize)]
pub(super) struct SavedSession {
    pub(super) turn: u32,
    pub(super) touched: i64,
    #[serde(default)]
    pub(super) turn_started: i64,
    #[serde(default)]
    pub(super) last_prompt_hash: String,
    #[serde(default)]
    pub(super) turn_ended: bool,
    pub(super) contexts: HashMap<String, Context>,
    #[serde(default)]
    pub(super) checkpoint: Option<compaction::Checkpoint>,
    #[serde(default)]
    pub(super) ledger: enforce::TurnLedger,
}

pub(super) struct Global {
    pub(super) dir: PathBuf,
    pub(super) p: Persisted,
    pub(super) sessions: HashMap<String, SessionState>,
    pub(super) in_flight: Vec<String>,
    pub(super) dirty: bool,
    pub(super) last_persist: i64,
    pub(super) last_heartbeat: i64,
    pub(super) bg_running: bool,
}

pub(super) fn acquire_state_lock(dir: &Path) -> std::io::Result<std::fs::File> {
    std::fs::create_dir_all(dir)?;
    let path = dir.join(".state.lock");
    let file = std::fs::File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    fs4::FileExt::lock(&file)?;
    Ok(file)
}

pub(super) fn write_enveloped_atomic<T: Serialize>(
    dir: &Path,
    filename: &str,
    payload: &T,
) -> std::io::Result<()> {
    let payload_val = serde_json::to_value(payload).map_err(std::io::Error::other)?;
    let canonical = serde_json::to_string(&payload_val).map_err(std::io::Error::other)?;
    let digest = blake3::hash(canonical.as_bytes()).to_hex().to_string();
    let envelope = json!({
        "v": 1u8,
        "blake3": digest,
        "payload": payload_val,
    });
    let encoded = serde_json::to_vec(&envelope).map_err(std::io::Error::other)?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    tmp.write_all(&encoded)?;
    tmp.as_file().sync_all()?;
    let tmp_path = tmp.into_temp_path();
    let dst = dir.join(filename);
    let backoffs = [5u64, 10, 20, 40, 80, 160];
    let mut last_err = None;
    for attempt in 0..=backoffs.len() {
        match std::fs::rename(&tmp_path, &dst) {
            Ok(()) => return Ok(()),
            Err(err)
                if attempt < backoffs.len()
                    && (err.kind() == std::io::ErrorKind::PermissionDenied
                        || matches!(err.raw_os_error(), Some(5 | 32 | 33))) =>
            {
                last_err = Some(err);
                if let Some(&ms) = backoffs.get(attempt) {
                    std::thread::sleep(std::time::Duration::from_millis(ms));
                }
            }
            Err(err) => {
                last_err = Some(err);
                break;
            }
        }
    }
    Err(last_err.unwrap_or_else(|| std::io::Error::other("atomic rename failed")))
}

pub(crate) fn load_enveloped_state<T: serde::de::DeserializeOwned>(
    path: &Path,
) -> Result<Option<T>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let val: Value =
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
    if let Some(obj) = val.as_object()
        && obj.contains_key("v")
        && obj.contains_key("blake3")
        && obj.contains_key("payload")
    {
        let ver = obj.get("v").and_then(Value::as_u64);
        if ver != Some(1) {
            return Err("STATE_ENVELOPE_TAMPERED: unsupported state envelope version".to_string());
        }
        let stored_hash = obj
            .get("blake3")
            .and_then(Value::as_str)
            .ok_or_else(|| "STATE_ENVELOPE_TAMPERED: missing blake3 digest".to_string())?;
        let payload = obj
            .get("payload")
            .ok_or_else(|| "STATE_ENVELOPE_TAMPERED: missing payload".to_string())?;
        let canonical =
            serde_json::to_string(payload).map_err(|e| format!("serialize payload: {e}"))?;
        let computed = blake3::hash(canonical.as_bytes()).to_hex().to_string();
        if !bool::from(stored_hash.as_bytes().ct_eq(computed.as_bytes())) {
            return Err(format!(
                "STATE_ENVELOPE_TAMPERED: BLAKE3 integrity check failed on {}",
                path.display()
            ));
        }
        let parsed = serde_json::from_value(payload.clone())
            .map_err(|e| format!("decode payload {}: {e}", path.display()))?;
        return Ok(Some(parsed));
    }
    if std::env::var_os("VESTIGE_ALLOW_LEGACY_STATE").is_some_and(|v| v == "1") {
        return serde_json::from_value(val)
            .map(Some)
            .map_err(|e| format!("decode legacy {}: {e}", path.display()));
    }
    Err(format!(
        "STATE_ENVELOPE_TAMPERED: unsigned legacy state file rejected at {} (set VESTIGE_ALLOW_LEGACY_STATE=1 to migrate)",
        path.display()
    ))
}

/// Verify integrity of persisted reflex state files under `<data_dir>/reflex/`.
pub fn verify_reflex_state_integrity(data_dir: &Path) -> Result<(), String> {
    let dir = data_dir.join("reflex");
    let _lock = acquire_state_lock(&dir).map_err(|e| format!("lock: {e}"))?;
    let _p: Option<Persisted> = load_enveloped_state(&dir.join("state.json"))?;
    let _s: Option<HashMap<String, SavedSession>> =
        load_enveloped_state(&dir.join("sessions.json"))?;
    Ok(())
}

pub(super) fn load_or_default_reject_tamper<T: serde::de::DeserializeOwned + Default>(
    path: &Path,
) -> Result<T, String> {
    match load_enveloped_state::<T>(path) {
        Ok(Some(v)) => Ok(v),
        Ok(None) => Ok(T::default()),
        Err(e) => Err(format!("STATE_CORRUPT: {e}")),
    }
}

pub(super) struct PersistSnapshot {
    pub(super) dir: PathBuf,
    pub(super) saved: HashMap<String, SavedSession>,
    pub(super) persisted: Persisted,
}

pub(super) fn write_persist_snapshot(snap: &PersistSnapshot) -> std::io::Result<()> {
    let _lock = acquire_state_lock(&snap.dir)?;
    write_enveloped_atomic(&snap.dir, "sessions.json", &snap.saved)?;
    write_enveloped_atomic(&snap.dir, "state.json", &snap.persisted)?;
    Ok(())
}

pub(super) fn write_heartbeat_disk(dir: &Path, now: i64) {
    if std::fs::create_dir_all(dir).is_ok() {
        let _ = std::fs::write(dir.join("heartbeat"), now.to_string());
    }
}

impl Global {
    pub(super) fn load(dir: PathBuf) -> Result<Global, String> {
        let _lock = acquire_state_lock(&dir)
            .map_err(|e| format!("state lock unavailable fail-closed: {e}"))?;
        let p: Persisted = load_or_default_reject_tamper(&dir.join("state.json"))?;
        let saved: HashMap<String, SavedSession> =
            load_or_default_reject_tamper(&dir.join("sessions.json"))?;
        let sessions = saved
            .into_iter()
            .map(|(id, s)| {
                (
                    id,
                    SessionState {
                        contexts: s.contexts,
                        turn: s.turn,
                        turn_started: s.turn_started,
                        last_prompt_hash: s.last_prompt_hash,
                        turn_ended: s.turn_ended,
                        touched: s.touched,
                        checkpoint: s.checkpoint,
                        ledger: s.ledger,
                        ..SessionState::default()
                    },
                )
            })
            .collect();
        let mut g = Global {
            dir,
            p,
            sessions,
            in_flight: Vec::new(),
            dirty: false,
            last_persist: 0,
            last_heartbeat: 0,
            bg_running: false,
        };
        if g.p.ledger_tip.is_none() {
            g.p.ledger_tip = last_ledger_digest(&g.dir.join("ledger.jsonl"));
        }
        Ok(g)
    }

    pub(super) fn session(&mut self, id: &str) -> &mut SessionState {
        let now = Utc::now().timestamp();
        if !self.sessions.contains_key(id)
            && self.sessions.len() >= SESSIONS_KEEP
            && let Some(oldest) = self
                .sessions
                .iter()
                .min_by_key(|(_, s)| s.touched)
                .map(|(k, _)| k.clone())
        {
            self.sessions.remove(&oldest);
        }
        let s = self.sessions.entry(id.to_string()).or_default();
        s.touched = now;
        s
    }

    pub(super) fn take_persist_snapshot(&mut self, force: bool) -> Option<PersistSnapshot> {
        let now = Utc::now().timestamp();
        if !(force || (self.dirty && now - self.last_persist >= PERSIST_EVERY_SECS)) {
            return None;
        }
        let saved: HashMap<String, SavedSession> = self
            .sessions
            .iter()
            .filter(|(_, s)| {
                !s.contexts.is_empty()
                    || s.checkpoint.is_some()
                    || s.ledger.has_persisted_state()
                    || s.turn > 0
                    || s.turn_ended
            })
            .map(|(id, s)| {
                (
                    id.clone(),
                    SavedSession {
                        turn: s.turn,
                        touched: s.touched,
                        turn_started: s.turn_started,
                        last_prompt_hash: s.last_prompt_hash.clone(),
                        turn_ended: s.turn_ended,
                        contexts: s.contexts.clone(),
                        checkpoint: s.checkpoint.clone(),
                        ledger: s.ledger.clone(),
                    },
                )
            })
            .collect();
        let persisted = self.p.clone();
        self.dirty = false;
        self.last_persist = now;
        Some(PersistSnapshot {
            dir: self.dir.clone(),
            saved,
            persisted,
        })
    }

    pub(super) fn take_heartbeat(&mut self) -> Option<(PathBuf, i64)> {
        let now = Utc::now().timestamp();
        if now - self.last_heartbeat >= HEARTBEAT_EVERY_SECS {
            self.last_heartbeat = now;
            Some((self.dir.clone(), now))
        } else {
            None
        }
    }
}

pub(super) fn registry()
-> &'static std::sync::Mutex<HashMap<PathBuf, Arc<std::sync::Mutex<Global>>>> {
    static REG: OnceLock<std::sync::Mutex<HashMap<PathBuf, Arc<std::sync::Mutex<Global>>>>> =
        OnceLock::new();
    REG.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

pub(super) fn try_global_for(
    storage: &Arc<Storage>,
) -> Result<Arc<std::sync::Mutex<Global>>, String> {
    let dir = storage.data_dir().join("reflex");
    {
        let reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = reg.get(&dir) {
            return Ok(Arc::clone(existing));
        }
    }
    let loaded = Global::load(dir.clone())?;
    let mut reg = registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Ok(Arc::clone(reg.entry(dir).or_insert_with(|| {
        Arc::new(std::sync::Mutex::new(loaded))
    })))
}

// ---------------------------------------------------------------------------
// Reading the gate's receipts
// ---------------------------------------------------------------------------

pub(super) fn day_files(rdir: &Path) -> Vec<(String, PathBuf)> {
    let Ok(rd) = std::fs::read_dir(rdir) else {
        return Vec::new();
    };
    let mut out: Vec<(String, PathBuf)> = rd
        .filter_map(Result::ok)
        .filter_map(|e| {
            let name = e.file_name().to_str()?.to_string();
            let stem = name.strip_suffix(".jsonl")?;
            NaiveDate::parse_from_str(stem, "%Y-%m-%d").ok()?;
            Some((name, e.path()))
        })
        .collect();
    out.sort();
    out
}

pub(super) const MAX_RECEIPT_READ_BYTES: u64 = 4 * 1024 * 1024;

pub(super) struct ScannedReceiptBatch {
    pub(super) present_names: Vec<String>,
    pub(super) mark_started: bool,
    pub(super) skipped_old: Vec<(String, u64, Option<String>)>,
    pub(super) read_chunks: Vec<(String, u64, String, bool)>,
    /// The Operator home's permit key, read before the state lock is taken.
    pub(super) permit_key: Option<[u8; 32]>,
}
