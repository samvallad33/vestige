use super::post_ingest::{PostIngestCtx, finalize_fossilize};
use super::{
    AnchorDraft, Arc, CausalCompletenessCtx, CognitiveEngine, DecisionWhy, HAS_DECISION_WHY_TAG,
    HAS_RESEARCH_WHY_TAG, Mutex, Path, PathBuf, RememberArgs, Storage, Utc, Value,
    embed_item_rationale, embed_research_why, enforce_causal_completeness,
    enforce_non_code_completeness, enforce_supersession_and_closure_authority, ensure_json_link,
    ensure_json_tags, explicit_repo_dir, extract_inline_file_spans, extract_research_why_fields,
    fence_base_dir, first_trimmed_str, has_explicit_causal_link, has_force_create_flag,
    is_git_worktree, is_machine_receipt, json, mark_agent_rules_as_proposals,
    normalize_and_validate_node_types, normalize_file_anchor, normalize_raw_links_and_collect,
    push_unique, push_unique_capped, requires_causal_completeness, requires_dw_node_type,
    resolve_head_commit_lineage, safe_existing_repo_file, scan_value_for_concealed_unicode,
    short_sha, symbol_handle, symbols_overlapping_lines, tools, trimmed_nonempty_list,
    validate_remember_rule_syntax,
};

pub async fn execute_with_authority(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
    is_control_plane: bool,
) -> Result<Value, String> {
    let mut raw_args = args.unwrap_or_else(|| json!({}));
    let parsed: RememberArgs = serde_json::from_value(raw_args.clone())
        .map_err(|e| format!("Invalid fossilize arguments: {e}"))?;

    match parsed.action.as_deref() {
        None | Some("save") => {}
        Some("backfill") if is_control_plane => {
            let params = raw_args
                .get("params")
                .filter(|p| p.is_object())
                .cloned()
                .ok_or_else(|| "fossilize action=backfill requires object 'params'".to_string())?;
            return tools::backfill::execute(storage, Some(params)).await;
        }
        Some("backfill") => {
            return Err(
                "fossilize action 'backfill' is not exposed to agents; salience backfill executes inline automatically on every save."
                    .to_string(),
            );
        }
        Some(other) => {
            return Err(format!(
                "Invalid fossilize action '{other}': expected 'save'"
            ));
        }
    }

    let is_preflight = raw_args
        .get("previewTagSuggestions")
        .or_else(|| raw_args.get("preview_tag_suggestions"))
        .and_then(Value::as_bool)
        == Some(true)
        || raw_args
            .get("items")
            .and_then(Value::as_array)
            .is_some_and(|items| {
                items.iter().any(|item| {
                    item.get("previewTagSuggestions")
                        .or_else(|| item.get("preview_tag_suggestions"))
                        .and_then(Value::as_bool)
                        == Some(true)
                })
            });
    if is_preflight && raw_args.get("items").is_some() {
        return Err("previewTagSuggestions is not supported with batch items".to_string());
    }

    scan_value_for_concealed_unicode(&raw_args, "")?;
    normalize_and_validate_node_types(&mut raw_args)?;

    let mut supersedes_ids = trimmed_nonempty_list(parsed.supersedes.as_ref());
    let mut closes_ids = trimmed_nonempty_list(parsed.closes.as_ref());
    normalize_raw_links_and_collect(&mut raw_args, &mut supersedes_ids, &mut closes_ids);

    let mut supersedes_requires_decision_why = false;
    let mut supersedes_has_code_anchors = false;
    let mut supersede_target_nodes = Vec::with_capacity(supersedes_ids.len());
    for old_id in &supersedes_ids {
        let old_node = storage
            .get_node(old_id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| {
                format!("SUPERSESSION_TARGET_NOT_FOUND: memory '{old_id}' does not exist")
            })?;
        let old_nt = old_node.node_type.trim().to_ascii_lowercase();
        if requires_dw_node_type(&old_nt) || old_node.tags.iter().any(|t| t == HAS_DECISION_WHY_TAG)
        {
            supersedes_requires_decision_why = true;
        }
        if old_node.tags.iter().any(|t| t.starts_with("file:"))
            || !storage
                .code_anchors_for_node(old_id)
                .unwrap_or_default()
                .is_empty()
        {
            supersedes_has_code_anchors = true;
            supersedes_requires_decision_why = true;
        }
        supersede_target_nodes.push(old_node);
    }

    if !is_control_plane
        && has_force_create_flag(&raw_args)
        && supersedes_ids.is_empty()
        && !has_explicit_causal_link(&raw_args)
    {
        return Err(
            "FORCE_CREATE_REQUIRES_LINEAGE: `forceCreate` / `batchMergePolicy: 'force_create'` is refused without explicit `supersedes` or `derived_from` causal links."
                .to_string(),
        );
    }

    let is_codebase =
        parsed.repo_path.is_some() || parsed.files.as_ref().is_some_and(|f| !f.is_empty());
    let machine_receipt = is_machine_receipt(&raw_args, &parsed, is_control_plane);

    if !machine_receipt {
        validate_remember_rule_syntax(&raw_args)?;
    }

    // Reject reserved system/authority tags, attributes, and entities on public MCP
    // fossilize writes so an untrusted agent cannot self-mint waivers, human-git authority,
    // pinned/owner rules, or operator receipts.
    crate::provenance::reject_reserved_provenance_claims_ext(
        &raw_args,
        machine_receipt,
        is_control_plane,
        is_preflight,
    )?;
    let mut extra_tags = Vec::new();
    let mut extracted_file_anchors = Vec::new();
    let mut extracted_symbol_anchors: Vec<String> = Vec::new();
    let mut anchor_drafts: Vec<AnchorDraft> = Vec::new();
    let repo_dir_opt = fence_base_dir(&raw_args, &parsed);

    if let Some(repo_dir) = repo_dir_opt
        && Path::new(repo_dir).is_dir()
        && is_git_worktree(repo_dir)
    {
        let mut cur = std::fs::canonicalize(repo_dir).unwrap_or_else(|_| PathBuf::from(repo_dir));
        let mut git_root = cur.clone();
        for _ in 0..32 {
            if cur.join(".git").exists() {
                git_root = cur;
                break;
            }
            let Some(parent) = cur.parent() else {
                break;
            };
            cur = parent.to_path_buf();
        }
        let mut norm_root = git_root.to_string_lossy().replace('\\', "/");
        if let Some(rest) = norm_root.strip_prefix("//?/") {
            norm_root = rest.to_string();
        }
        let clean_root = norm_root.trim_end_matches('/');
        if !clean_root.is_empty() {
            push_unique(&mut extra_tags, format!("git-root:{clean_root}"));
            if let Some((canonical_repo, canonical_org)) =
                crate::tools::reflex::canonical_git_remote_for_root(clean_root)
            {
                push_unique(&mut extra_tags, format!("repo:{canonical_repo}"));
                if let Some(org) = canonical_org {
                    push_unique(&mut extra_tags, format!("org:{org}"));
                }
            }
        }
    }

    if let Some(body) = raw_args.get("content").and_then(Value::as_str) {
        for contract_tag in crate::tools::reflex::extract_contract_tags(body) {
            push_unique(&mut extra_tags, contract_tag);
        }
    }
    if is_codebase && let Some(files) = &parsed.files {
        for f in files {
            let norm = normalize_file_anchor(f);
            if !norm.is_empty() {
                push_unique(&mut extra_tags, format!("file:{norm}"));
                let draft = AnchorDraft::parse(&f.replace('\\', "/"));
                if let Some(ref sym) = draft.symbol {
                    let sh = symbol_handle(&norm, sym);
                    push_unique(&mut extra_tags, sh.clone());
                    push_unique(&mut extracted_symbol_anchors, sh);
                }
                push_unique_capped(&mut anchor_drafts, draft, 24);
            }
        }
    }
    if let Some(symbols) = &parsed.symbols {
        for raw_sym in symbols {
            let trimmed = raw_sym.trim();
            if trimmed.is_empty() {
                continue;
            }
            let sh = if trimmed.starts_with("symbol:") {
                trimmed.to_string()
            } else if let Some((file, sym)) = trimmed.split_once("::") {
                symbol_handle(&normalize_file_anchor(file), sym.trim())
            } else {
                format!("symbol:{trimmed}")
            };
            push_unique(&mut extra_tags, sh.clone());
            push_unique(&mut extracted_symbol_anchors, sh);
        }
    }
    if let Some(content) = raw_args.get("content").and_then(Value::as_str) {
        let declared: Vec<String> = parsed
            .files
            .iter()
            .flatten()
            .map(|f| normalize_file_anchor(f))
            .collect();
        for (path, start_line, end_line) in extract_inline_file_spans(content, &declared) {
            push_unique(&mut extra_tags, format!("file:{path}"));
            push_unique(&mut extracted_file_anchors, path.clone());
            push_unique_capped(
                &mut anchor_drafts,
                AnchorDraft::new(&path).with_lines(start_line, end_line),
                24,
            );
            if let Some(repo_root) = repo_dir_opt
                && let Some(safe_file) = safe_existing_repo_file(Path::new(repo_root), &path)
                && let Ok(source) = std::fs::read_to_string(safe_file)
            {
                for sym in symbols_overlapping_lines(&path, &source, start_line, end_line) {
                    push_unique(&mut extra_tags, sym.handle.clone());
                    push_unique(&mut extracted_symbol_anchors, sym.handle);
                    push_unique_capped(
                        &mut anchor_drafts,
                        AnchorDraft::new(&path).with_symbol(&sym.name),
                        24,
                    );
                }
            }
        }
    }

    let raw_content_str = raw_args
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("");
    let validated_decision_why = if machine_receipt {
        None
    } else {
        DecisionWhy::from_args_or_content(&raw_args, raw_content_str)
    };
    if let Some(ref dw) = validated_decision_why {
        for dw_tag in dw.index_tags() {
            push_unique(&mut extra_tags, dw_tag);
        }
    }

    let head_lineage = if machine_receipt {
        None
    } else {
        repo_dir_opt.and_then(|repo| resolve_head_commit_lineage(storage.as_ref(), repo))
    };
    let mut auto_linked_head_receipt: Option<String> = None;

    let mut ingest_payload = raw_args.clone();
    if let Some(obj) = ingest_payload.as_object_mut() {
        if is_preflight {
            obj.remove("preview_tag_suggestions");
            obj.insert("previewTagSuggestions".into(), json!(true));
        }
        if parsed.allow_secrets {
            obj.insert("allowSecrets".into(), json!(true));
        }
        if let Some((ref sha, ref receipt_id)) = head_lineage {
            let short_tag = format!("commit:{}", short_sha(sha));
            let caller_has_commit_tag =
                obj.get("tags")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .any(|t| t.starts_with("commit:"))
                    });
            if !caller_has_commit_tag {
                push_unique(&mut extra_tags, short_tag);
            }
            if let Some(rid) = receipt_id
                && ensure_json_link(obj, "derived_from", rid, true)
            {
                auto_linked_head_receipt = Some(rid.clone());
            }
        }
        if !extra_tags.is_empty() {
            ensure_json_tags(obj, &extra_tags);
        }
        if let Some(ref dw) = validated_decision_why
            && let Some(cur) = obj
                .get("content")
                .and_then(Value::as_str)
                .map(str::to_string)
        {
            obj.insert(
                "content".to_string(),
                Value::String(dw.embed_into_content(&cur)),
            );
        }
        if obj
            .get("source")
            .and_then(Value::as_str)
            .is_none_or(|s| s.trim().is_empty())
            && let Some(surl) = parsed
                .source_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            obj.insert("source".to_string(), Value::String(surl.to_string()));
        }
        for sid in &supersedes_ids {
            ensure_json_link(obj, "supersedes", sid, false);
        }
        for cid in &closes_ids {
            if storage.get_node(cid).ok().flatten().is_some() {
                ensure_json_link(obj, "closes", cid, false);
            }
        }
        if validated_decision_why.is_none()
            && let Some((src_txt, ev_txt, imp_txt)) =
                extract_research_why_fields(&raw_args, raw_content_str)
            && !src_txt.is_empty()
            && !ev_txt.is_empty()
            && !imp_txt.is_empty()
            && let Some(cur) = obj
                .get("content")
                .and_then(Value::as_str)
                .map(str::to_string)
        {
            obj.insert(
                "content".to_string(),
                Value::String(embed_research_why(&cur, &src_txt, &ev_txt, &imp_txt)),
            );
            ensure_json_tags(obj, [HAS_RESEARCH_WHY_TAG]);
        }
        let batch_fallback_src = obj
            .get("source")
            .or_else(|| obj.get("source_url"))
            .or_else(|| obj.get("sourceUrl"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if !machine_receipt && let Some(items) = obj.get_mut("items").and_then(Value::as_array_mut)
        {
            for item in items {
                if let Some(item_obj) = item.as_object_mut() {
                    let mut item_anchor_tags: Vec<String> = Vec::new();
                    if let Some(item_files) = item_obj.get("files").and_then(Value::as_array) {
                        for f in item_files.iter().filter_map(Value::as_str) {
                            let norm = normalize_file_anchor(f);
                            if !norm.is_empty() {
                                let ft = format!("file:{norm}");
                                if !item_anchor_tags.contains(&ft) {
                                    item_anchor_tags.push(ft);
                                }
                                let draft = AnchorDraft::parse(&f.replace('\\', "/"));
                                if let Some(ref sym) = draft.symbol {
                                    let sh = symbol_handle(&norm, sym);
                                    if !item_anchor_tags.contains(&sh) {
                                        item_anchor_tags.push(sh);
                                    }
                                }
                            }
                        }
                    }
                    if !item_anchor_tags.is_empty() {
                        let refs: Vec<&str> = item_anchor_tags.iter().map(String::as_str).collect();
                        ensure_json_tags(item_obj, refs);
                    }
                }
                embed_item_rationale(item, &batch_fallback_src);
            }
        }
    }

    let needs_code_gate = if is_control_plane {
        parsed.repo_path.is_some()
            || raw_args.get("repoPath").is_some()
            || parsed.files.as_ref().is_some_and(|f| !f.is_empty())
    } else {
        requires_causal_completeness(&raw_args, &parsed)
    };
    let has_supersedes_or_closes = !supersedes_ids.is_empty() || !closes_ids.is_empty();
    if !machine_receipt && !is_preflight {
        if needs_code_gate {
            let gate_repo_dir = if is_control_plane {
                repo_dir_opt
            } else {
                explicit_repo_dir(&raw_args, &parsed)
            };
            enforce_causal_completeness(&CausalCompletenessCtx {
                raw: &raw_args,
                parsed: &parsed,
                repo_dir: gate_repo_dir,
                extracted_file_anchors: &extracted_file_anchors,
                head_lineage: head_lineage.as_ref(),
                auto_linked_head_receipt: auto_linked_head_receipt.as_deref(),
                has_supersedes_or_closes,
                is_control_plane,
            })?;
        } else {
            enforce_non_code_completeness(
                &raw_args,
                &parsed,
                supersedes_requires_decision_why,
                supersedes_has_code_anchors,
                has_supersedes_or_closes,
                is_control_plane,
            )?;
        }
    }

    let explicit_links: Vec<String> = ingest_payload
        .get("links")
        .or_else(|| raw_args.get("links"))
        .and_then(Value::as_array)
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(|v| {
                    v.as_str()
                        .or_else(|| v.get("to").and_then(Value::as_str))
                        .map(str::to_owned)
                })
                .collect()
        });

    let caller_subagent =
        first_trimmed_str(&raw_args, &["agent_id", "agentId", "subagent_id", "agent"])
            .unwrap_or("")
            .to_string();
    let env_passport_tok = std::env::var(vestige_hook::passport::PASSPORT_ENV_VAR)
        .ok()
        .filter(|s| !s.trim().is_empty());
    let caller_passport_tok = first_trimmed_str(&raw_args, &["vestige_passport", "passport"])
        .map(str::to_string)
        .or(env_passport_tok);
    let caller_session = raw_args
        .get("session_id")
        .or_else(|| raw_args.get("sessionId"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if !caller_subagent.is_empty() || caller_passport_tok.is_some() {
        crate::cognitive_kernel::verify_subagent_tool_ext(
            storage.as_ref(),
            caller_session,
            &caller_subagent,
            caller_passport_tok.as_deref(),
            "fossilize",
            repo_dir_opt,
            &extracted_file_anchors,
            repo_dir_opt.map(Path::new),
            parsed.scope.as_deref(),
            true,
        )?;
    }
    let decoded_passport = caller_passport_tok
        .as_deref()
        .and_then(|t| vestige_hook::passport::SubagentPassport::decode_token(t).ok());
    let effective_subagent = if caller_subagent.is_empty() {
        decoded_passport
            .as_ref()
            .map_or_else(String::new, |p| p.child_agent_id.clone())
    } else {
        caller_subagent
    };
    let content_has_unverified_prefix = |content: &str| {
        content.lines().any(|line| {
            let trimmed = line.trim_start();
            trimmed
                .get(..11)
                .is_some_and(|head| head.eq_ignore_ascii_case("UNVERIFIED:"))
        })
    };
    let content_marks_unverified = content_has_unverified_prefix(raw_content_str)
        || parsed
            .tags
            .as_ref()
            .is_some_and(|ts| ts.iter().any(|t| t.eq_ignore_ascii_case("unverified")))
        || raw_args
            .get("items")
            .and_then(Value::as_array)
            .is_some_and(|items| {
                items.iter().any(|item| {
                    item.get("content")
                        .and_then(Value::as_str)
                        .is_some_and(content_has_unverified_prefix)
                        || item
                            .get("tags")
                            .and_then(Value::as_array)
                            .is_some_and(|ts| {
                                ts.iter()
                                    .filter_map(Value::as_str)
                                    .any(|t| t.eq_ignore_ascii_case("unverified"))
                            })
                })
            });
    let is_subagent_quarantined = !effective_subagent.is_empty() || content_marks_unverified;
    if !is_preflight {
        enforce_supersession_and_closure_authority(
            storage.as_ref(),
            &raw_args,
            &parsed,
            &supersede_target_nodes,
            &closes_ids,
            validated_decision_why.is_some(),
            is_subagent_quarantined,
            is_control_plane,
        )?;
    }
    if !effective_subagent.is_empty()
        && let Some(obj) = ingest_payload.as_object_mut()
    {
        ensure_json_tags(obj, ["quarantined"]);
    }
    let has_rule_proposal = !is_control_plane
        && ingest_payload
            .as_object_mut()
            .is_some_and(mark_agent_rules_as_proposals);

    let explicit_files_for_intake = parsed.files.clone().unwrap_or_default();
    let mut explicit_files = explicit_files_for_intake.clone();
    for path in &extracted_file_anchors {
        push_unique(&mut explicit_files, path.clone());
    }
    let passport_digest = decoded_passport.as_ref().map(|p| p.signature_tag);
    if is_preflight {
        return tools::smart_ingest::execute(storage, cognitive, Some(ingest_payload)).await;
    }

    let scope = parsed.scope.as_deref().unwrap_or("user");
    let prov_session_id = raw_args
        .get("session_id")
        .or_else(|| raw_args.get("sessionId"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .or(parsed.scope.as_deref())
        .unwrap_or("user")
        .to_string();
    let explicit_session_ts = raw_args
        .get("session_ts")
        .or_else(|| raw_args.get("sessionTs"))
        .and_then(Value::as_u64);
    let prov_session_ts =
        explicit_session_ts.unwrap_or_else(|| Utc::now().timestamp_millis().max(0).cast_unsigned());
    let has_receipt_content = !raw_content_str.trim().is_empty() || raw_args.get("items").is_some();
    let active_receipt_hash = has_receipt_content.then(|| {
        *blake3::hash(
            format!("precommit:{prov_session_id}:{prov_session_ts}:{raw_content_str}").as_bytes(),
        )
        .as_bytes()
    });
    let store_segment =
        crate::strata_memory::read_store(storage.as_ref(), |store| store.log().head().segment_id);
    let bound_proof = crate::provenance::verify_pre_commit_gate_for_store(
        store_segment,
        explicit_session_ts.is_some(),
        has_receipt_content.then_some(raw_content_str),
        strata::gate::ProvenanceInput {
            writer_id: if effective_subagent.is_empty() {
                "vestige-mcp".to_string()
            } else {
                format!("subagent:{effective_subagent}")
            },
            passport_digest,
            session_id: prov_session_id,
            prev_session_ts: None,
            session_ts: prov_session_ts,
            explicit_links: explicit_links.clone(),
            explicit_files: explicit_files.clone(),
            active_tool_receipt: active_receipt_hash,
        },
    )?;

    let ingest_res = tools::smart_ingest::execute(storage, cognitive, Some(ingest_payload)).await?;
    if ingest_res.get("replayed").and_then(Value::as_bool) == Some(true)
        || ingest_res.get("decision").and_then(Value::as_str) == Some("preflight")
    {
        return Ok(ingest_res);
    }

    finalize_fossilize(
        storage,
        PostIngestCtx {
            raw_args: &raw_args,
            parsed: &parsed,
            repo_dir_opt,
            scope,
            machine_receipt,
            is_control_plane,
            is_subagent_quarantined,
            content_marks_unverified,
            has_rule_proposal,
            effective_subagent: &effective_subagent,
            anchor_drafts: &anchor_drafts,
            supersedes_ids: &supersedes_ids,
            closes_ids: &closes_ids,
            explicit_files_for_intake: &explicit_files_for_intake,
            explicit_links: &explicit_links,
            extracted_file_anchors: &extracted_file_anchors,
            extracted_symbol_anchors: &extracted_symbol_anchors,
            validated_decision_why: validated_decision_why.as_ref(),
            head_lineage: head_lineage.as_ref(),
            auto_linked_head_receipt: auto_linked_head_receipt.as_deref(),
            cert: bound_proof.certificate,
            ingest_res,
        },
    )
    .await
}
