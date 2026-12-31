use super::*;

pub fn propose(storage: &Storage, request: &ProposeRequest) -> Result<Value, String> {
    propose_with(memory(storage)?.as_ref(), request)
}

pub fn propose_with(memory: &StrataMemory, request: &ProposeRequest) -> Result<Value, String> {
    match request.lens {
        Lens::Bridge => Ok(propose_bridge(memory, request)),
        Lens::Divergent => propose_divergent(memory, request),
    }
}

pub fn reflex_line(storage: &Storage, event: &str) -> Option<String> {
    type ReflexLineCacheMap = HashMap<(PathBuf, String), (u64, Option<String>)>;
    static REFLEX_LINE_CACHE: OnceLock<Mutex<ReflexLineCacheMap>> = OnceLock::new();
    live_memory(storage)?;
    if !matches!(event, "Stop" | "SubagentStop") {
        return None;
    }
    let dir = storage.data_dir().to_path_buf();
    let head = crate::strata_memory::head_seq(storage);
    if let Some(h) = head {
        let cache = REFLEX_LINE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(guard) = cache.lock()
            && let Some((cached_head, cached_line)) = guard.get(&(dir.clone(), event.to_string()))
            && *cached_head == h
        {
            return cached_line.clone();
        }
    }
    let line = unclosed_reflex_line(storage).filter(|text| !text.is_empty());
    if let Some(h) = head {
        let cache = REFLEX_LINE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(mut guard) = cache.lock() {
            guard.insert((dir, event.to_string()), (h, line.clone()));
        }
    }
    line
}

pub(super) fn unclosed_reflex_line(storage: &Storage) -> Option<String> {
    let memory = live_memory(storage)?;
    let store = memory.lock();
    // O(H) lookup via tag_index instead of scanning all N nodes in scope on every Stop.
    let hyp_ids = store.live_node_ids_with_tag(HYPOTHESIS_TAG);
    if hyp_ids.is_empty() {
        return None;
    }
    let open = hyp_ids
        .iter()
        .filter_map(|id| store.node_record(id))
        .filter(|n| {
            n.scope == vestige_core::DEFAULT_MEMORY_SCOPE
                && n.is_live()
                && hypothesis_record(n)
                && store
                    .live_node_ids_with_tag(&format!("closes:{}", n.id))
                    .is_empty()
        })
        .max_by_key(|n| n.created_at_ms)?;
    let id = &open.id;
    Some(format!(
        "GhostLink: hypothesis {id} is sealed and not closed. After the discriminator runs, weave the outcome with hypothesis_id=\"{id}\". exhume(handle=\"{id}\")."
    ))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HypothesisCard {
    pub claim: String,
    pub bridge: String,
    pub discriminator: String,
    pub predict_if_true: String,
    pub predict_if_false: String,
}

pub(super) fn card_field(name: &str, value: &str) -> Result<String, String> {
    let value = value.trim();
    let chars = value.chars().count();
    if chars == 0 || chars > CARD_MAX_CHARS {
        return Err(format!("{name} must be 1 to {CARD_MAX_CHARS} characters"));
    }
    if value.chars().any(char::is_control) {
        return Err(format!("{name} must not contain control characters"));
    }
    Ok(value.to_string())
}

pub(super) fn hypothesis_parents(record: &NodeRecord) -> Option<(String, String)> {
    let mut first = None;
    let mut second = None;
    for tag in &record.tags {
        if let Some(id) = tag.strip_prefix("hyp-a:") {
            first = Some(id.to_string());
        } else if let Some(id) = tag.strip_prefix("hyp-b:") {
            second = Some(id.to_string());
        }
    }
    Some((first?, second?))
}

pub(super) fn commitment_hash(
    a: &str,
    b: &str,
    card: &HypothesisCard,
    path: Option<&[PathStep]>,
) -> String {
    let mut body = format!(
        "v1\n{a}\n{b}\n{}\n{}\n{}\n{}\n{}\n",
        card.claim, card.bridge, card.discriminator, card.predict_if_true, card.predict_if_false
    );
    if let Some(steps) = path {
        body.push_str("witness:path\n");
        for step in steps {
            let _ = writeln!(
                body,
                "{}\t{}\t{}\t{}",
                step.from,
                step.kind,
                step.to,
                u8::from(step.reversed)
            );
        }
    } else {
        body.push_str("witness:none\n");
    }
    let digest = Sha256::digest(body.as_bytes());
    digest
        .iter()
        .fold(String::with_capacity(64), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
}

pub(super) fn canonical_pair<'a>(
    op: &str,
    first_id: &'a str,
    second_id: &'a str,
) -> Result<(&'a str, &'a str), String> {
    let (f, s) = (first_id.trim(), second_id.trim());
    if f.is_empty() || s.is_empty() {
        return Err(format!("{op} needs first_id and second_id"));
    }
    if f == s {
        return Err(format!("{op} needs two distinct memories"));
    }
    Ok(if f <= s { (f, s) } else { (s, f) })
}

pub(super) fn verify_payload_clean(
    op: &str,
    secret_what: &str,
    content: &str,
    tags: &[String],
) -> Result<(), String> {
    if !crate::tools::bot_fleet::scan_concealed_unicode(content).is_empty()
        || tags
            .iter()
            .any(|t| !crate::tools::bot_fleet::scan_concealed_unicode(t).is_empty())
    {
        return Err(format!(
            "GhostLink {op} rejected: concealed Unicode TAG/Bidi characters are forbidden in Strata"
        ));
    }
    let texts = std::iter::once(content).chain(tags.iter().map(String::as_str));
    if !blocking_secrets_in(texts).is_empty() {
        return Err(format!(
            "GhostLink {op} rejected: high-confidence secret detected in {secret_what} payload"
        ));
    }
    Ok(())
}

pub fn open(
    storage: &Storage,
    first_id: &str,
    second_id: &str,
    card: &HypothesisCard,
) -> Result<Value, String> {
    let card = HypothesisCard {
        claim: card_field("claim", &card.claim)?,
        bridge: card_field("bridge", &card.bridge)?,
        discriminator: card_field("discriminator", &card.discriminator)?,
        predict_if_true: card_field("predict_if_true", &card.predict_if_true)?,
        predict_if_false: card_field("predict_if_false", &card.predict_if_false)?,
    };
    let (a, b) = canonical_pair("open", first_id, second_id)?;
    let memory = memory(storage)?;
    let mut store = memory.lock();
    for id in [a, b] {
        let record = store
            .get_node(id)
            .filter(retrievable)
            .ok_or_else(|| format!("memory not found or retired: {id}"))?;
        if composition_pair(&record).is_some() || hypothesis_record(&record) {
            return Err(format!(
                "{id} is a composition or a hypothesis; open seals two memories"
            ));
        }
    }
    let snapshot = store.ghost_snapshot(PoolFilter::default());
    if snapshot.is_woven(a, b) {
        return Err(
            "this pair is already woven; open seals a pair that has not been tested".into(),
        );
    }
    let path = snapshot.admitting_path(a, b);
    let hash = commitment_hash(a, b, &card, path.as_deref());
    let commit_tag = format!("commit:{hash}");
    let scope = store.node_record(a).map_or_else(
        || vestige_core::DEFAULT_MEMORY_SCOPE.to_string(),
        |r| r.scope.clone(),
    );
    let witness = if path.is_some() {
        "admitting_path"
    } else {
        "no_admitting_path"
    };
    let hops = path.as_ref().map(Vec::len);
    let path_val = path
        .as_ref()
        .map_or_else(|| json!([]), |s| Value::Array(path_json(s)));
    if let Some(existing) = store
        .live_node_ids_with_tag(&commit_tag)
        .into_iter()
        .filter_map(|id| store.node_map().get(&id))
        .find(|n| n.is_live() && n.scope == scope && hypothesis_record(n))
    {
        return Ok(json!({
            "mode": "open",
            "decision": "already_open",
            "nodeId": existing.id,
            "commitment": hash,
            "firstId": a,
            "secondId": b,
            "witness": witness,
            "hops": hops,
            "path": path_val,
            "pairStillProposed": true,
            "note": "This card was already sealed at this log. The pair stays never-composed until weave closes it.",
        }));
    }
    drop(snapshot);
    let witness_line = path.as_ref().map_or_else(
        || "Witness: no admitting path within 3 hops.".to_string(),
        |steps| format!("Witness: admitting path of {} hop(s).", steps.len()),
    );
    let content = format!(
        "GhostLink hypothesis {a} {b} commitment {hash}.\n{witness_line}\nClaim: {}\nBridge: {}\nDiscriminator: {}\nPredict if true: {}\nPredict if false: {}",
        card.claim, card.bridge, card.discriminator, card.predict_if_true, card.predict_if_false
    );
    let tags = vec![
        GHOSTLINK_TAG.to_string(),
        HYPOTHESIS_TAG.to_string(),
        commit_tag,
        format!("hyp-a:{a}"),
        format!("hyp-b:{b}"),
    ];
    verify_payload_clean("open", "hypothesis", &content, &tags)?;
    let (record_id, effect) = store
        .ingest_in_scope_with_receipt(
            strata::store::IngestInput {
                content,
                source: Some(SourceKey {
                    system: format!("{HYPOTHESIS_SOURCE_PREFIX}{hash}"),
                    project: String::new(),
                    id: hash.clone(),
                }),
                source_updated_at_ms: None,
                node_type: HYPOTHESIS_NODE_TYPE.to_string(),
                tags,
                created_at_ms: Some(Utc::now().timestamp_millis()),
                valid_from_ms: None,
                valid_until_ms: None,
            },
            &scope,
        )
        .map_err(|err| map_store(err).to_string())?;
    Ok(json!({
        "mode": "open",
        "decision": "sealed",
        "nodeId": record_id,
        "commitment": hash,
        "firstId": a,
        "secondId": b,
        "witness": witness,
        "hops": hops,
        "path": path_val,
        "receipts": [{ "write": "hypothesis", "id": record_id, "receiptId": receipt_id_for(effect) }],
        "pairStillProposed": true,
        "globalNoveltyVerified": false,
        "note": "Sealed before the test. No admitting edge was written, so both lenses still propose the pair. weave with hypothesis_id closes it; the outcome enum is the tool's, not this card's.",
    }))
}

pub fn weave(
    storage: &Storage,
    first_id: &str,
    second_id: &str,
    outcome_type: &str,
    lens: Option<&str>,
) -> Result<Value, String> {
    weave_with_evidence(storage, first_id, second_id, outcome_type, lens, &[])
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalEvidence {
    pub url: String,
    pub sha256: String,
    pub retrieved_at_ms: i64,
    pub note: Option<String>,
    pub span_sha256: Option<String>,
    pub span_start: Option<u64>,
    pub span_end: Option<u64>,
}
