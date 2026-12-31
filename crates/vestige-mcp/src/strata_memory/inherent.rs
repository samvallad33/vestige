use super::{
    ActorMutationOutcome, Arc, AtomicU64, AtomicUsize, AuditKind, AuditRecord, BACKGROUND,
    BackgroundWork, CoreIntention, DateTime, Duration, EndorsementEventRecord, FOREGROUND_GRACE,
    ForegroundTicket, HashMap, Instant, KnowledgeNode, MAINTENANCE_STAMPS, MAX_BACKGROUND_YIELD,
    MemoryStoreSend, Mutex, NeverComposedCandidate, NodeRecord, Ordering, Path, PoisonError,
    Storage, StorageError, StoreGuard, StrataMemory, StrataStore, Utc, VALID_FOREVER_MS, Value,
    core_intention, ghostlink, hex32, json, live_memory, map_store, ms_to_dt, normalize_scope,
    project_node, retrievable, stored_intention,
};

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

    pub(super) fn maintenance_stamp(&self, key: &str) -> Option<DateTime<Utc>> {
        let raw = std::fs::read(self.data_dir.join(MAINTENANCE_STAMPS)).ok()?;
        let stamps: Value = serde_json::from_slice(&raw).ok()?;
        DateTime::from_timestamp_millis(stamps.get(key)?.as_i64()?)
    }

    pub(super) fn record_maintenance_stamp(
        &self,
        key: &str,
        at: DateTime<Utc>,
    ) -> std::io::Result<()> {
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
        let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
        std::fs::write(&tmp, serde_json::to_vec(&stamps)?)?;
        let res = super::merge::rename_with_windows_retry(&tmp, &path);
        if res.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        res
    }

    pub(super) fn lock(&self) -> StoreGuard<'_> {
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

    pub(super) fn yield_to_foreground(&self, work: &BackgroundWork) {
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

    pub(super) fn foreground_busy(&self) -> bool {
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

    pub(super) fn nodes(&self) -> Vec<NodeRecord> {
        self.lock()
            .nodes()
            .into_iter()
            .filter(NodeRecord::is_live)
            .collect()
    }

    pub(super) fn node_scopes(&self) -> HashMap<String, String> {
        self.lock()
            .nodes()
            .into_iter()
            .filter(retrievable)
            .map(|r| (r.id, r.scope))
            .collect()
    }

    pub(super) fn audit_records(&self) -> Vec<AuditRecord> {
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

impl StrataMemory {
    pub(super) fn mutate_prospective_intention(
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

    pub(super) fn intentions(&self) -> Result<Vec<CoreIntention>, StorageError> {
        self.lock()
            .intentions()
            .iter()
            .map(core_intention)
            .collect()
    }

    pub(super) fn review_memory(
        &self,
        id: &str,
        rating: u8,
    ) -> Result<KnowledgeNode, StorageError> {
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

    pub(super) fn actor_review(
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
    pub(super) fn page_nodes(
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

    pub(super) fn never_composed(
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
