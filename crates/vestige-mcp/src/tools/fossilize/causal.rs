use super::{
    DecisionWhy, Path, ProcessCommand, RememberArgs, Stdio, Value, extract_inline_file_spans,
    fence_base_dir, first_trimmed_str, has_code_ext, has_unsafe_rel_components, is_hex_sha_prefix,
    is_substantive_tag, normalize_file_anchor, requires_dw_node_type, safe_existing_repo_file,
    short_sha,
};

pub(super) fn is_machine_receipt(
    raw: &Value,
    parsed: &RememberArgs,
    is_control_plane: bool,
) -> bool {
    if !is_control_plane || raw.get("items").is_some() || effective_node_type(raw) != "event" {
        return false;
    }
    let source = raw.get("source").and_then(Value::as_str).unwrap_or("");
    let has_commit_receipt_tag = parsed.tags.as_ref().is_some_and(|tags| {
        tags.iter().any(|t| {
            t == crate::commit_receipt::AUTO_TAG || t == crate::commit_receipt::RECEIPT_TAG
        })
    });
    if !has_commit_receipt_tag && !source.starts_with("vestige hook post-commit") {
        return false;
    }
    let Some(repo_dir) = fence_base_dir(raw, parsed).filter(|d| Path::new(d).is_dir()) else {
        return false;
    };
    let sha_from_source = source
        .strip_prefix("vestige hook post-commit")
        .map(str::trim)
        .filter(|s| is_hex_sha_prefix(s));
    let sha_from_tag = parsed.tags.as_ref().and_then(|tags| {
        tags.iter()
            .filter_map(|t| t.strip_prefix("commit:"))
            .find(|s| is_hex_sha_prefix(s))
    });
    let Some(sha) = sha_from_source.or(sha_from_tag) else {
        return false;
    };
    let verified_commit = ProcessCommand::new("git")
        .args([
            "-C",
            repo_dir,
            "rev-parse",
            "--verify",
            "--quiet",
            &format!("{sha}^{{commit}}"),
        ])
        .stdin(Stdio::null())
        .output()
        .is_ok_and(|out| out.status.success());
    if !verified_commit {
        return false;
    }
    let content_str = raw.get("content").and_then(Value::as_str).unwrap_or("");
    ProcessCommand::new("git")
        .args(["-C", repo_dir, "show", "-s", "--format=%s", sha])
        .stdin(Stdio::null())
        .output()
        .ok()
        .and_then(|out| {
            out.status
                .success()
                .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
        })
        .is_some_and(|subj| !subj.is_empty() && content_str.contains(&subj))
}

pub(super) fn split_path_candidates(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '`' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '<' | '>'
            )
    })
    .filter(|s| !s.is_empty())
}

pub(super) fn token_is_source_file(raw: &str) -> bool {
    let cleaned = raw.trim_matches('.');
    if cleaned.is_empty() || cleaned.contains("://") {
        return false;
    }
    let candidate = cleaned
        .rsplit_once(':')
        .map_or(cleaned, |(left, _)| left)
        .split('#')
        .next()
        .unwrap_or(cleaned);
    has_code_ext(&candidate.to_ascii_lowercase())
}

pub(super) fn content_mentions_source_file(content: &str) -> bool {
    split_path_candidates(content).any(token_is_source_file)
}

pub(super) fn effective_node_type(raw: &Value) -> &str {
    raw.get("node_type")
        .or_else(|| raw.get("nodeType"))
        .and_then(Value::as_str)
        .unwrap_or("note")
}

pub(super) fn has_engineering_tag(tag: &str) -> bool {
    tag.starts_with("file:")
        || tag.starts_with("commit:")
        || tag.starts_with("pr:")
        || tag.starts_with("issue:")
        || tag == "git-commit"
}

pub(super) fn value_has_code_signal(v: &Value, check_repo_path_key: bool) -> bool {
    (check_repo_path_key && v.get("repo_path").is_some())
        || v.get("repoPath").is_some()
        || v.get("files")
            .and_then(Value::as_array)
            .is_some_and(|f| !f.is_empty())
        || v.get("tags")
            .and_then(Value::as_array)
            .is_some_and(|ts| ts.iter().filter_map(Value::as_str).any(has_engineering_tag))
        || v.get("node_type")
            .or_else(|| v.get("nodeType"))
            .and_then(Value::as_str)
            .is_some_and(|nt| {
                matches!(
                    nt.trim().to_ascii_lowercase().as_str(),
                    "decision" | "pattern"
                )
            })
        || v.get("content")
            .and_then(Value::as_str)
            .is_some_and(content_mentions_source_file)
}

pub(super) fn requires_causal_completeness(raw: &Value, parsed: &RememberArgs) -> bool {
    parsed.repo_path.is_some()
        || raw.get("cwd").is_some()
        || parsed.files.as_ref().is_some_and(|f| !f.is_empty())
        || parsed
            .tags
            .as_ref()
            .is_some_and(|tags| tags.iter().any(|t| has_engineering_tag(t)))
        || value_has_code_signal(raw, false)
        || raw
            .get("items")
            .and_then(Value::as_array)
            .is_some_and(|items| items.iter().any(|item| value_has_code_signal(item, true)))
}

pub(super) fn explicit_repo_dir<'a>(raw: &'a Value, parsed: &'a RememberArgs) -> Option<&'a str> {
    parsed
        .repo_path
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .or_else(|| first_trimmed_str(raw, &["repo_path", "repoPath"]))
}

pub(super) fn is_git_worktree(dir: &str) -> bool {
    Path::new(dir).join(".git").exists()
        || ProcessCommand::new("git")
            .args(["-C", dir, "rev-parse", "--is-inside-work-tree"])
            .output()
            .is_ok_and(|out| out.status.success())
}

pub(super) struct CausalCompletenessCtx<'a> {
    pub(super) raw: &'a Value,
    pub(super) parsed: &'a RememberArgs,
    pub(super) repo_dir: Option<&'a str>,
    pub(super) extracted_file_anchors: &'a [String],
    pub(super) head_lineage: Option<&'a (String, Option<String>)>,
    pub(super) auto_linked_head_receipt: Option<&'a str>,
    pub(super) has_supersedes_or_closes: bool,
    pub(super) is_control_plane: bool,
}

pub(super) fn file_exists_in_repo(repo_dir: &str, rel_path: &str) -> bool {
    if has_unsafe_rel_components(rel_path) {
        return false;
    }
    if safe_existing_repo_file(Path::new(repo_dir), rel_path).is_some() {
        return true;
    }
    ProcessCommand::new("git")
        .args([
            "-C",
            repo_dir,
            "cat-file",
            "-e",
            &format!("HEAD:{rel_path}"),
        ])
        .output()
        .is_ok_and(|out| out.status.success())
}

pub(super) fn has_explicit_causal_link(raw: &Value) -> bool {
    raw.get("links")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter().any(|item| {
                item.get("kind").and_then(Value::as_str).is_some_and(|k| {
                    matches!(
                        k,
                        "derived_from" | "evidence_of" | "closes" | "supersedes" | "reopened"
                    )
                }) && item
                    .get("to")
                    .and_then(Value::as_str)
                    .is_some_and(|t| !t.trim().is_empty())
            })
        })
}

pub(super) fn decision_why_detail(code: &str) -> &'static str {
    match code {
        "MISSING_DECISION_WHY_ROOT_CAUSE" => {
            "pass `decision_why.root_cause` (multi-word explanation, >= 8 alphanumeric chars) naming the concrete failure, bug, or constraint."
        }
        "MISSING_DECISION_WHY_INVARIANT" => {
            "pass `decision_why.invariant` (multi-word explanation, >= 8 alphanumeric chars) stating the non-negotiable condition future edits must preserve."
        }
        "MISSING_DECISION_WHY_REJECTED_ALTERNATIVES" => {
            "pass `decision_why.rejected_alternatives` (`[{\"alternative\": \"`bad_fn`\", \"why_rejected\": \"concrete multi-word failure reason\"}]`) with a concrete code identifier and failure reason."
        }
        "MISSING_DECISION_WHY_VERIFICATION" => {
            "pass `decision_why.verification` naming the exact test, command, or receipt proving the invariant holds."
        }
        _ => "complete all structured Decision-Why fields.",
    }
}

pub(super) fn enforce_causal_completeness(ctx: &CausalCompletenessCtx<'_>) -> Result<(), String> {
    let mut violations: Vec<String> = Vec::new();

    let valid_repo = match ctx.repo_dir {
        Some(dir) if Path::new(dir).is_dir() && is_git_worktree(dir) => Some(dir),
        Some(dir) if Path::new(dir).is_dir() => {
            violations.push(format!(
                "NOT_A_GIT_REPO: repo_path `{dir}` exists on disk but is not inside a git worktree."
            ));
            None
        }
        Some(dir) => {
            violations.push(format!(
                "INVALID_REPO_PATH: repo_path `{dir}` does not exist on disk — pass the real absolute git worktree root."
            ));
            None
        }
        None => {
            violations.push(
                "MISSING_REPO_PATH: pass `repo_path` pointing to the absolute git repository root."
                    .to_string(),
            );
            None
        }
    };

    let normalized_files: Vec<String> = ctx
        .parsed
        .files
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .map(|f| normalize_file_anchor(f))
        .filter(|f| !f.is_empty())
        .collect();
    if normalized_files.is_empty() {
        violations.push(
            "MISSING_FILES: pass non-empty `files: [\"path/to/file.ext\", ...]` listing every touched/relevant repo-relative file."
                .to_string(),
        );
    } else {
        let invalid_format: Vec<&str> = normalized_files
            .iter()
            .filter(|f| {
                let is_abs = has_unsafe_rel_components(f)
                    || Path::new(f).is_absolute()
                    || f.as_bytes().get(1).copied() == Some(b':');
                // A bare word that names a file in the repo is a path at its root.
                is_abs
                    || !(f.contains('/')
                        || token_is_source_file(f)
                        || valid_repo.is_some_and(|repo| file_exists_in_repo(repo, f)))
            })
            .map(String::as_str)
            .collect();
        if !invalid_format.is_empty() {
            violations.push(format!(
                "INVALID_FILES_FORMAT: `files` must contain repo-relative paths (not absolute paths or bare words): {invalid_format:?}."
            ));
        }
        if let Some(repo) = valid_repo {
            let unverified: Vec<&str> = normalized_files
                .iter()
                .filter(|f| !file_exists_in_repo(repo, f))
                .map(String::as_str)
                .collect();
            if !unverified.is_empty() {
                violations.push(format!(
                    "UNVERIFIED_FILES: files not found under repo_path `{repo}` (or HEAD): {unverified:?}."
                ));
            }
        }
    }

    let is_batch = ctx.raw.get("items").and_then(Value::as_array).is_some();
    let top_content = ctx.raw.get("content").and_then(Value::as_str).unwrap_or("");
    let check_spans_on_disk = |spans: &[(String, u32, u32)],
                               label: &str,
                               violations: &mut Vec<String>| {
        if let Some(repo) = valid_repo {
            let root = Path::new(repo);
            for (rel_path, _start_line, end_line) in spans {
                if let Some(full) = safe_existing_repo_file(root, rel_path)
                    && let Ok(text) = std::fs::read_to_string(&full)
                {
                    let total_lines =
                        u32::try_from(text.lines().count().max(1)).unwrap_or(u32::MAX);
                    if *end_line > total_lines {
                        violations.push(format!(
                                "{label}OUT_OF_RANGE_LINE_ANCHOR: `{rel_path}:{end_line}` exceeds file length ({total_lines} lines)."
                            ));
                    }
                }
            }
        }
    };

    if !is_batch {
        if ctx.extracted_file_anchors.is_empty() {
            violations.push(
                "MISSING_LINE_ANCHORS: include exact `path/to/file.ext:line` (or `path/to/file.ext:start-end`) code frames inside `content` so causal_walk stack_frame & git blame resolve."
                    .to_string(),
            );
        } else {
            let top_spans = extract_inline_file_spans(top_content, &normalized_files);
            check_spans_on_disk(&top_spans, "", &mut violations);
            let has_non_doc_file = normalized_files
                .iter()
                .any(|f| !f.to_ascii_lowercase().ends_with(".md"));
            if has_non_doc_file
                && ctx
                    .extracted_file_anchors
                    .iter()
                    .all(|a| a.to_ascii_lowercase().ends_with(".md"))
            {
                violations.push(
                    "DOC_ONLY_ANCHOR_REJECTED: `files` includes source/config files, so `content` must anchor at least one non-Markdown source/config `path:line`."
                        .to_string(),
                );
            }
            if !normalized_files.is_empty() {
                let missing_from_files: Vec<&str> = ctx
                    .extracted_file_anchors
                    .iter()
                    .filter(|anchor| !normalized_files.iter().any(|f| f == *anchor))
                    .map(String::as_str)
                    .collect();
                if !missing_from_files.is_empty() {
                    violations.push(format!(
                        "MISSING_INLINE_FILES_IN_FILES_PARAM: content cites line frames in {missing_from_files:?} that are absent from `files=[...]` — list every cited file in `files`."
                    ));
                }
            }
        }
    }

    let caller_tags = ctx
        .parsed
        .tags
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .filter(|t| is_substantive_tag(t))
        .count();
    if !is_batch && caller_tags == 0 {
        violations.push(
            "MISSING_TAGS: pass non-empty `tags: [\"...\"]` (>= 2 alphanumeric chars) with exact handles for deterministic recall."
                .to_string(),
        );
    }

    if !has_explicit_causal_link(ctx.raw)
        && !ctx.has_supersedes_or_closes
        && ctx.auto_linked_head_receipt.is_none()
    {
        let head_hint = match ctx.head_lineage {
            Some((sha, None)) => format!(
                " (HEAD `{}` has no Strata commit receipt yet — run `vestige init --git-hooks`)",
                short_sha(sha)
            ),
            _ => String::new(),
        };
        violations.push(format!(
            "MISSING_CAUSAL_LINEAGE: pass explicit `links` / `supersedes` / `closes` OR ensure HEAD has an ingested Strata commit receipt{head_hint}."
        ));
    }

    let check_dw =
        |label: &str, val: &Value, content: &str, nt: &str, violations: &mut Vec<String>| {
            if (!ctx.is_control_plane || requires_dw_node_type(nt))
                && let Err(missing_why) = DecisionWhy::validate_required_ext(val, content, true)
            {
                for code in missing_why {
                    violations.push(format!("{label}{code}: {}", decision_why_detail(code)));
                }
            }
        };

    let top_node_type = effective_node_type(ctx.raw);
    if !is_batch {
        check_dw("", ctx.raw, top_content, top_node_type, &mut violations);
    } else if let Some(items) = ctx.raw.get("items").and_then(Value::as_array) {
        if items.is_empty() {
            violations.push("EMPTY_BATCH_ITEMS: `items` array must not be empty.".to_string());
        }
        for (idx, item) in items.iter().enumerate() {
            let label = format!("[item #{idx}] ");
            let item_nt = item
                .get("node_type")
                .or_else(|| item.get("nodeType"))
                .and_then(Value::as_str)
                .unwrap_or(top_node_type);
            let item_content = item.get("content").and_then(Value::as_str).unwrap_or("");
            let item_files: Vec<String> = item
                .get("files")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(|s| s.trim().replace('\\', "/"))
                        .filter(|s| !s.is_empty())
                        .collect()
                })
                .filter(|v: &Vec<String>| !v.is_empty())
                .unwrap_or_else(|| normalized_files.clone());
            let item_spans = extract_inline_file_spans(item_content, &item_files);
            if item_spans.is_empty() {
                violations.push(format!(
                    "{label}MISSING_LINE_ANCHORS: include exact `path/to/file.ext:line` code frames inside item `content`."
                ));
            } else {
                check_spans_on_disk(&item_spans, &label, &mut violations);
                let has_non_doc_file = item_files
                    .iter()
                    .any(|f| !f.to_ascii_lowercase().ends_with(".md"));
                if has_non_doc_file
                    && item_spans
                        .iter()
                        .all(|(p, _, _)| p.to_ascii_lowercase().ends_with(".md"))
                {
                    violations.push(format!(
                        "{label}DOC_ONLY_ANCHOR_REJECTED: `files` includes source/config files, so `content` must anchor at least one non-Markdown source/config `path:line`."
                    ));
                }
                if !item_files.is_empty() {
                    let missing_from_files: Vec<&str> = item_spans
                        .iter()
                        .map(|(p, _, _)| p.as_str())
                        .filter(|anchor| !item_files.iter().any(|f| f == anchor))
                        .collect();
                    if !missing_from_files.is_empty() {
                        violations.push(format!(
                            "{label}MISSING_INLINE_FILES_IN_FILES_PARAM: content cites line frames in {missing_from_files:?} that are absent from `files=[...]` — list every cited file in `files`."
                        ));
                    }
                }
            }
            let item_tags_ok = item
                .get("tags")
                .and_then(Value::as_array)
                .is_some_and(|arr| arr.iter().filter_map(Value::as_str).any(is_substantive_tag))
                || caller_tags > 0;
            if !item_tags_ok {
                violations.push(format!(
                    "{label}MISSING_TAGS: pass substantive `tags` (>= 2 alphanumeric chars) on each batch item."
                ));
            }
            check_dw(&label, item, item_content, item_nt, &mut violations);
        }
    }

    if violations.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "CAUSAL_COMPLETENESS_REJECTED ({} missing/invalid requirements — nothing was written to Strata; fix ALL items below and retry remember):\n- {}",
            violations.len(),
            violations.join("\n- ")
        ))
    }
}
