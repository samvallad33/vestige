use super::{
    Arc, Command, Path, Priority, ProcessCommand, RememberArgs, Storage, Utc, Value,
    explicit_repo_dir, first_trimmed_str, has_code_ext, has_unsafe_rel_components,
    is_hex_sha_prefix, json, push_unique, short_sha, split_path_candidates, standing_policy_id,
    utterance_is_standing_policy,
};

/// The `path:line` frames in `content`. A path listed in `declared` counts whatever its
/// extension: the Stop gate asks for a receipt on every edited file, so each one needs a frame
/// this accepts.
pub(super) fn extract_inline_file_spans(
    content: &str,
    declared: &[String],
) -> Vec<(String, u32, u32)> {
    let mut out: Vec<(String, u32, u32)> = Vec::new();
    // Match declared paths directly first so filenames containing spaces or backslashes anchor cleanly.
    for file in declared {
        let norm_file = file.replace('\\', "/");
        if norm_file.is_empty() || has_unsafe_rel_components(&norm_file) {
            continue;
        }
        for variant in [file.as_str(), norm_file.as_str()] {
            let needle = format!("{variant}:");
            for (idx, _) in content.match_indices(&needle) {
                let tail = content.get(idx + needle.len()..).unwrap_or("");
                let digits: String = tail
                    .chars()
                    .take_while(|c| c.is_ascii_digit() || *c == '-')
                    .collect();
                let (start_opt, end_opt) = if let Some((a, b)) = digits.split_once('-') {
                    (a.parse::<u32>().ok(), b.parse::<u32>().ok())
                } else {
                    let s = digits.parse::<u32>().ok();
                    (s, s)
                };
                if let (Some(start_line), Some(end_line)) = (start_opt, end_opt)
                    && start_line > 0
                    && end_line >= start_line
                {
                    let span = (norm_file.clone(), start_line, end_line);
                    if !out.contains(&span) {
                        out.push(span);
                        if out.len() >= 16 {
                            return out;
                        }
                    }
                }
            }
        }
    }
    for raw in split_path_candidates(content) {
        let cleaned = raw.trim_end_matches(['.', ':']);
        let Some((path_raw, line_part)) = cleaned.rsplit_once(':') else {
            continue;
        };
        let stripped = path_raw
            .strip_prefix("file:")
            .unwrap_or(path_raw)
            .replace('\\', "/");
        let path_part = stripped.strip_prefix("./").unwrap_or(&stripped).to_string();
        let line_clean = line_part.trim_end_matches(['.', ':']);
        let (start_opt, end_opt) = if let Some((a, b)) = line_clean.split_once('-') {
            (a.parse::<u32>().ok(), b.parse::<u32>().ok())
        } else {
            let s = line_clean.parse::<u32>().ok();
            (s, s)
        };
        let (Some(start_line), Some(end_line)) = (start_opt, end_opt) else {
            continue;
        };
        if start_line == 0
            || end_line < start_line
            || path_part.is_empty()
            || path_part.contains("://")
            || has_unsafe_rel_components(&path_part)
            || !(has_code_ext(&path_part.to_ascii_lowercase())
                || declared
                    .iter()
                    .any(|file| file.replace('\\', "/") == path_part))
        {
            continue;
        }
        let span = (path_part, start_line, end_line);
        if !out.contains(&span) {
            out.push(span);
            if out.len() >= 16 {
                break;
            }
        }
    }
    out
}

pub(super) fn resolve_head_commit_lineage(
    storage: &Storage,
    repo_dir: &str,
) -> Option<(String, Option<String>)> {
    if !Path::new(repo_dir).exists() {
        return None;
    }
    let output = ProcessCommand::new("git")
        .args(["-C", repo_dir, "rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let sha = String::from_utf8(output.stdout)
        .ok()?
        .trim()
        .to_ascii_lowercase();
    if !is_hex_sha_prefix(&sha) {
        return None;
    }
    let mut ids = storage.resolve_handle(&format!("commit:{sha}")).ids;
    if ids.is_empty() {
        ids = storage
            .resolve_handle(&format!("commit:{}", short_sha(&sha)))
            .ids;
    }
    let receipt_id = ids
        .iter()
        .find(|id| {
            storage.get_node(id).ok().flatten().is_some_and(|n| {
                n.tags.iter().any(|t| {
                    t == crate::commit_receipt::RECEIPT_TAG || t == crate::commit_receipt::AUTO_TAG
                })
            })
        })
        .cloned()
        .or_else(|| ids.into_iter().next());
    Some((sha, receipt_id))
}

pub(super) fn fence_base_dir<'a>(raw: &'a Value, parsed: &'a RememberArgs) -> Option<&'a str> {
    first_trimmed_str(raw, &["cwd"]).or_else(|| explicit_repo_dir(raw, parsed))
}

pub(super) fn fence_projection_target(
    raw: &Value,
    parsed: &RememberArgs,
) -> (String, Option<String>) {
    if let Some(base) = fence_base_dir(raw, parsed) {
        let name = if Path::new(base).join("AGENTS.md").is_file() {
            "AGENTS.md"
        } else {
            "CLAUDE.md"
        };
        return (name.to_string(), Some(base.to_string()));
    }
    match std::env::current_dir() {
        Ok(dir) => {
            let name = if dir.join("CLAUDE.md").is_file() || !dir.join("AGENTS.md").is_file() {
                "CLAUDE.md"
            } else {
                "AGENTS.md"
            };
            (name.to_string(), Some(dir.display().to_string()))
        }
        Err(_) => ("CLAUDE.md".to_string(), None),
    }
}

pub(super) fn policy_utterances(raw: &Value) -> Vec<String> {
    let mut out = Vec::new();
    let mut push = |text: &str| {
        if utterance_is_standing_policy(text) {
            push_unique(&mut out, text.to_string());
        }
    };
    if let Some(content) = raw.get("content").and_then(Value::as_str) {
        push(content);
    }
    if let Some(items) = raw.get("items").and_then(Value::as_array) {
        for item in items {
            if let Some(content) = item.get("content").and_then(Value::as_str) {
                push(content);
            }
        }
    }
    out
}

pub(super) fn policy_description(text: &str) -> String {
    const MAX_BYTES: usize = 8_192;
    let mut desc: String = text.trim().chars().filter(|c| !c.is_control()).collect();
    if desc.len() > MAX_BYTES {
        desc.truncate(desc.floor_char_boundary(MAX_BYTES));
    }
    desc
}

pub(super) fn register_standing_policies(
    storage: &Arc<Storage>,
    scope: &str,
    raw: &Value,
) -> Vec<Value> {
    let mut registered = Vec::new();
    for text in policy_utterances(raw) {
        let description = policy_description(&text);
        if description.is_empty() {
            continue;
        }
        let id = standing_policy_id(&text);
        let command = Command::Plan {
            id: id.clone(),
            description,
            priority: Priority::High,
            requirements: Vec::new(),
            min_attention_interval_seconds: 7 * 24 * 60 * 60,
            conflict_keys: Vec::new(),
        };
        match storage.apply_intention_graph(scope, command, Utc::now()) {
            Ok(_) => registered.push(json!({"id": id, "lifecycle": "active"})),
            Err(err) if err.contains("already exists") => {
                registered.push(json!({"id": id, "lifecycle": "active"}));
            }
            Err(err) => registered.push(json!({"id": id, "error": err})),
        }
    }
    registered
}
