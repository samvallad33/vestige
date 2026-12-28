use super::*;

pub(super) fn str_arg<'a>(args: &'a Value, name: &str) -> Option<&'a str> {
    args.get(name)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|v| !v.is_empty())
}

pub(super) fn limit_arg(args: &Value, default: usize) -> usize {
    args.get("limit")
        .and_then(Value::as_u64)
        .map_or(default, |l| usize::try_from(l.clamp(1, 100)).unwrap_or(100))
}

pub(super) fn tags_arg(args: &Value) -> Vec<String> {
    args.get("tags")
        .and_then(Value::as_array)
        .map_or_default(|tags| {
            tags.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .map(str::to_string)
                .collect()
        })
}

pub(super) fn scope_arg(args: &Value) -> Result<Option<String>, String> {
    if args
        .get("includeCrossScope")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return Ok(None);
    }
    match args.get("scope") {
        None | Some(Value::Null) => Ok(Some(vestige_core::DEFAULT_MEMORY_SCOPE.to_string())),
        Some(Value::String(scope)) => {
            let scope = scope.trim();
            if scope.is_empty() {
                Err("scope must not be empty".into())
            } else {
                Ok(Some(scope.to_string()))
            }
        }
        Some(_) => Err("scope must be a string".into()),
    }
}

pub(super) fn per_memory_arg(args: &Value) -> Result<usize, String> {
    match args.get("max_per_memory") {
        None | Some(Value::Null) => Ok(strata::store::DEFAULT_PER_MEMORY_CAP),
        Some(value) => match value.as_u64() {
            Some(cap) if cap >= 1 => Ok(usize::try_from(cap).unwrap_or(usize::MAX)),
            _ => Err("max_per_memory must be an integer of at least 1".into()),
        },
    }
}

pub(super) fn propose_request(args: &Value) -> Result<ProposeRequest, String> {
    Ok(ProposeRequest {
        lens: Lens::parse(args.get("lens").and_then(Value::as_str))?,
        scope: scope_arg(args)?,
        tags: tags_arg(args),
        limit: limit_arg(args, 10),
        cursor: str_arg(args, "cursor").map(str::to_string),
        per_memory: per_memory_arg(args)?,
    })
}

pub(super) fn normalize_card_text(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(super) fn parse_span_ext(
    entry: &Value,
    url: &str,
) -> Result<Option<(String, u64, u64)>, String> {
    let sha = entry.get("spanSha256").and_then(Value::as_str);
    let start = entry.get("spanStart").and_then(Value::as_u64);
    let end = entry.get("spanEnd").and_then(Value::as_u64);
    if sha.is_none() && start.is_none() && end.is_none() {
        return Ok(None);
    }
    let sha = sha.unwrap_or("").trim().to_ascii_lowercase();
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "evidence spanSha256 must be 64 hex characters for {url}"
        ));
    }
    let (Some(start), Some(end)) = (start, end) else {
        return Err(format!(
            "evidence spanStart and spanEnd are required with spanSha256 for {url}"
        ));
    };
    if end <= start || end - start > 1_000_000 {
        return Err(format!(
            "evidence span must be a non-empty range of at most 1000000 bytes for {url}"
        ));
    }
    Ok(Some((sha, start, end)))
}

pub(super) fn parse_evidence_ext(
    raw: Option<&Value>,
) -> Result<Vec<engine::ExternalEvidence>, String> {
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    let entries = raw
        .as_array()
        .ok_or("evidence must be an array of {url, sha256, retrievedAt, note}")?;
    if entries.len() > 8 {
        return Err("at most 8 evidence entries per weave".into());
    }
    let now_ms = Utc::now().timestamp_millis();
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        let url = entry
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let valid_scheme =
            url.starts_with("https://") || url.starts_with("http://") || url.starts_with("file://");
        if !valid_scheme || url.len() > 2048 || url.chars().any(char::is_whitespace) {
            return Err(format!(
                "evidence url must be an http(s):// or file:// URI of at most 2048 characters: {url:?}"
            ));
        }
        let sha256 = entry
            .get("sha256")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "evidence sha256 must be 64 hex characters (the hash of the fetched content) for {url}"
            ));
        }
        let retrieved = entry
            .get("retrievedAt")
            .and_then(Value::as_str)
            .unwrap_or("");
        let retrieved_at_ms = chrono::DateTime::parse_from_rfc3339(retrieved)
            .map_err(|_| format!("evidence retrievedAt must be an RFC 3339 time for {url}"))?
            .timestamp_millis();
        if retrieved_at_ms > now_ms + 300_000 {
            return Err(format!("evidence retrievedAt is in the future for {url}"));
        }
        let note = entry
            .get("note")
            .and_then(Value::as_str)
            .map(normalize_card_text)
            .filter(|n| !n.is_empty());
        if note.as_ref().is_some_and(|n| n.chars().count() > 8192) {
            return Err(format!(
                "evidence note must be at most 8192 characters for {url}"
            ));
        }
        if out
            .iter()
            .any(|e: &engine::ExternalEvidence| e.sha256 == sha256)
        {
            return Err(format!("evidence sha256 {sha256} is listed twice"));
        }
        let span = parse_span_ext(entry, url)?;
        out.push(engine::ExternalEvidence {
            url: url.to_string(),
            sha256,
            retrieved_at_ms,
            note,
            span_sha256: span.as_ref().map(|s| s.0.clone()),
            span_start: span.as_ref().map(|s| s.1),
            span_end: span.as_ref().map(|s| s.2),
        });
    }
    Ok(out)
}

pub(super) fn execute_reanchor_node(storage: &Storage, args: &Value) -> Result<Value, String> {
    let id = str_arg(args, "memoryId")
        .or_else(|| str_arg(args, "memory_id"))
        .ok_or("reanchor requires memoryId (or memory_id)")?;
    let scope = str_arg(args, "scope").unwrap_or(vestige_core::DEFAULT_MEMORY_SCOPE);
    let raw_root = str_arg(args, "repoPath")
        .or_else(|| str_arg(args, "repo_path"))
        .ok_or("reanchor requires explicit repoPath (or repo_path)")?;
    let root =
        std::fs::canonicalize(raw_root).map_err(|_| "reanchor requires an available checkout")?;
    if !root.is_dir() {
        return Err("repoPath must be a directory".into());
    }

    let mut drafts: Vec<vestige_core::codebase::AnchorDraft> = Vec::new();
    if let Some(files) = args.get("files").and_then(Value::as_array) {
        for f in files.iter().filter_map(Value::as_str) {
            let trimmed = f.trim().trim_start_matches("file://");
            if trimmed.is_empty() {
                continue;
            }
            let (path_part, sym_part) = match trimmed.split_once('#') {
                Some((p, s)) => (p.trim(), Some(s.trim().to_string())),
                None => (trimmed, None),
            };
            let rel = Path::new(path_part)
                .strip_prefix(&root)
                .map_or_else(|_| path_part.to_string(), |p| p.display().to_string());
            let mut d = vestige_core::codebase::AnchorDraft::new(rel);
            d.symbol = sym_part.filter(|s| !s.is_empty());
            drafts.push(d);
        }
    }
    if let Some(raw_anchors) = args.get("anchors").and_then(Value::as_array) {
        for item in raw_anchors {
            if let Some(fp) = item
                .get("file_path")
                .or_else(|| item.get("filePath"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let mut d = vestige_core::codebase::AnchorDraft::new(fp);
                d.symbol = item
                    .get("symbol")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                drafts.push(d);
            }
        }
    }
    if drafts.is_empty() {
        return Err("reanchor requires explicit files or anchors reviewed by the caller".into());
    }
    let captured: Vec<_> = drafts
        .iter()
        .map(|d| vestige_core::codebase::capture_anchor(id, &root, d))
        .collect();
    if captured.iter().any(|a| !a.is_verifiable()) {
        return Err(
            "Could not capture every requested anchor; existing evidence was preserved".into(),
        );
    }

    if crate::strata_memory::is_strata_backend(storage) {
        let count = crate::strata_memory::with_store(storage, |store| -> Result<usize, String> {
            let valid = store.node_record(id).is_some_and(|r| {
                r.is_live()
                    && (r.scope.trim() == scope.trim()
                        || (r.scope.trim().is_empty()
                            && scope.trim() == vestige_core::DEFAULT_MEMORY_SCOPE))
                    && matches!(
                        r.node_type.as_str(),
                        "pattern" | "decision" | "rule" | "lesson" | "fact" | "note" | "correction"
                    )
            });
            if !valid {
                return Err("Code/rule/lesson memory not found in requested scope".into());
            }
            let rows = captured
                .iter()
                .map(|a| strata::store::AnchorRecord {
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
                    last_verified_at_ms: None,
                    last_status: None,
                })
                .collect();
            store.replace_anchors(id, rows).map_err(|e| e.to_string())?;
            Ok(captured.len())
        })??;
        return Ok(json!({
            "mode": "reanchor",
            "action": "reanchor",
            "nodeId": id,
            "scope": scope,
            "anchorsReplaced": count,
            "hashVersion": "v2",
            "claimVerified": false,
            "memoryContentChanged": false,
        }));
    }

    let count = storage
        .replace_code_anchors(id, scope, &captured)
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "mode": "reanchor",
        "action": "reanchor",
        "nodeId": id,
        "scope": scope,
        "anchorsReplaced": count,
        "hashVersion": "v2",
        "claimVerified": false,
        "memoryContentChanged": false,
    }))
}
