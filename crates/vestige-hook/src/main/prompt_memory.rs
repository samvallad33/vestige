use super::*;

pub(super) fn format_compact_memory_pointers(
    packet: &Value,
    max_chars: usize,
) -> (Option<String>, Option<String>) {
    let cap = max_chars.min(9_000);
    let mut rule_items: Vec<vestige_hook::rules::OfflineRuleContextItem> = Vec::new();
    let mut shown_rule_keys: HashSet<(String, String)> = HashSet::new();
    if let Some(rules_arr) = packet.get("rules").and_then(Value::as_array) {
        for r in rules_arr {
            if let Ok(item) =
                serde_json::from_value::<vestige_hook::rules::OfflineRuleContextItem>(r.clone())
            {
                shown_rule_keys.insert((item.id.clone(), item.content.clone()));
                rule_items.push(item);
            }
        }
    }
    let has_non_empty_array = |key: &str| {
        packet
            .get(key)
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty())
    };
    let has_ptr_content = has_non_empty_array("memories")
        || has_non_empty_array("backfill_receipts")
        || has_non_empty_array("bridges");
    let rules_cap = if has_ptr_content {
        cap.saturating_sub(1_400).max(cap / 2)
    } else {
        cap
    };
    let (rules_block, omitted_ids) = vestige_hook::rules::render_authoritative_rules_block(
        &rule_items,
        "Vestige rules (in force):",
        rules_cap,
    );
    let sys_msg = (!omitted_ids.is_empty()).then(|| {
        format!(
            "Vestige rule budget capped (9,000 chars): omitted rules [{}].",
            omitted_ids.join(", ")
        )
    });

    let ptr_budget = if rules_block.is_empty() {
        cap.min(1_200)
    } else {
        cap.saturating_sub(rules_block.chars().count() + 2)
            .min(1_200)
    };
    let mut ptr_block: Option<String> = None;
    if ptr_budget >= 120 {
        let mut sections: Vec<String> = Vec::new();
        let mut used = 0usize;
        if let Some(rows) = packet.get("memories").and_then(Value::as_array)
            && !rows.is_empty()
        {
            let mut out = String::from(
                "REFLEX — Vestige memory pointers (call exhume(handle='<id>') for full text):",
            );
            let mut added = 0usize;
            for row in rows {
                if added >= 3 {
                    break;
                }
                let Some(id) = row.get("id").and_then(Value::as_str) else {
                    continue;
                };
                let raw_text = row.get("content").and_then(Value::as_str).unwrap_or("");
                if shown_rule_keys.contains(&(id.to_string(), raw_text.to_string())) {
                    continue;
                }
                let clean: String = raw_text.split_whitespace().collect::<Vec<_>>().join(" ");
                if clean.is_empty() {
                    continue;
                }
                let clipped: String = if clean.chars().count() > 220 {
                    let head: String = clean.chars().take(217).collect();
                    format!("{head}...")
                } else {
                    clean
                };
                let line = format!("\n- {id}: {clipped}");
                if out.len() + line.len() > ptr_budget {
                    break;
                }
                out.push_str(&line);
                added += 1;
            }
            if added > 0 {
                used += out.len();
                sections.push(out);
            }
        }
        if let Some(receipts) = packet.get("backfill_receipts").and_then(Value::as_array)
            && !receipts.is_empty()
        {
            let mut out = String::from("Vestige RSB backfill receipts:");
            let mut added = 0usize;
            for r in receipts.iter().take(3) {
                let mem_id = r.get("memory_id").and_then(Value::as_str).unwrap_or("?");
                let trig = r.get("trigger_id").and_then(Value::as_str).unwrap_or("?");
                let dir = r
                    .get("direction")
                    .and_then(Value::as_str)
                    .unwrap_or("shift");
                let reason = r
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ");
                let clipped: String = if reason.chars().count() > 140 {
                    let head: String = reason.chars().take(137).collect();
                    format!("{head}...")
                } else {
                    reason
                };
                let line = format!("\n- RSB {dir} {mem_id} (via {trig}): {clipped}");
                if used + 2 + out.len() + line.len() > ptr_budget {
                    break;
                }
                out.push_str(&line);
                added += 1;
            }
            if added > 0 {
                used += 2 + out.len();
                sections.push(out);
            }
        }
        if let Some(bridges) = packet.get("bridges").and_then(Value::as_array)
            && !bridges.is_empty()
        {
            let mut out = String::from("Vestige cross-memory bridges:");
            let mut added = 0usize;
            for b in bridges.iter().take(3) {
                let id = b.get("id").and_then(Value::as_str).unwrap_or("?");
                let path = b
                    .get("path")
                    .and_then(Value::as_array)
                    .map_or_else(String::new, |p| {
                        p.iter()
                            .filter_map(Value::as_str)
                            .collect::<Vec<_>>()
                            .join(" -> ")
                    });
                let raw = b.get("content").and_then(Value::as_str).unwrap_or("");
                let clean: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
                let clipped: String = if clean.chars().count() > 140 {
                    let head: String = clean.chars().take(137).collect();
                    format!("{head}...")
                } else {
                    clean
                };
                let line = format!("\n- bridge {id} ({path}): {clipped}");
                if used + 2 + out.len() + line.len() > ptr_budget {
                    break;
                }
                out.push_str(&line);
                added += 1;
            }
            if added > 0 {
                sections.push(out);
            }
        }
        if !sections.is_empty() {
            ptr_block = Some(sections.join("\n\n"));
        }
    }

    let combined = match (rules_block.is_empty(), ptr_block) {
        (false, Some(ptrs)) => Some(format!("{rules_block}\n\n{ptrs}")),
        (false, None) => Some(rules_block),
        (true, Some(ptrs)) => Some(ptrs),
        (true, None) => None,
    };
    (combined, sys_msg)
}

pub(super) fn render_offline_rules_fallback(
    data_dir: &Path,
    cwd: &str,
) -> (Option<String>, Option<String>) {
    let mut dirs = vec![data_dir.to_path_buf()];
    match resolve_extra_rule_dirs(data_dir) {
        Ok(extra) => dirs.extend(extra),
        Err(broken) => dirs.extend(broken.dirs),
    }
    let mut items: Vec<vestige_hook::rules::OfflineRuleContextItem> = Vec::new();
    let mut seen_ids: HashSet<String> = HashSet::new();
    let mut first_err: Option<String> = None;

    for dir in dirs {
        match vestige_hook::rules::load_offline_rules_context(&dir) {
            Ok(mut dir_items) => {
                if dir_items.is_empty()
                    && !vestige_hook::rules::rules_context_path(&dir).exists()
                    && let Ok(Some(snap)) = vestige_hook::rules::try_load_snapshot(&dir)
                {
                    dir_items = snap
                        .rules
                        .into_iter()
                        .map(|r| vestige_hook::rules::OfflineRuleContextItem {
                            id: r.source_memory_id,
                            node_type: "rule".to_string(),
                            content: r.summary,
                            enforced: true,
                            tags: Vec::new(),
                            repo_roots: Vec::new(),
                        })
                        .collect();
                }
                for item in dir_items {
                    if seen_ids.insert(item.id.clone()) {
                        items.push(item);
                    }
                }
            }
            Err(err) if dir == data_dir => first_err = Some(err),
            Err(_) => {}
        }
    }

    if items.is_empty()
        && let Some(err) = first_err
    {
        return (
            None,
            Some(format!(
                "Vestige server is unreachable and offline signed rules copy failed verification ({err})."
            )),
        );
    }

    let cwd_opt = (!cwd.trim().is_empty()).then_some(cwd);
    let filtered: Vec<_> = items
        .into_iter()
        .filter(|it| vestige_hook::rules::offline_rule_matches_cwd(it, cwd_opt))
        .collect();
    let (block, omitted) = vestige_hook::rules::render_authoritative_rules_block(
        &filtered,
        "REFLEX — Vestige rules (in force, offline signed copy):",
        9_000,
    );
    let ctx = (!block.is_empty()).then_some(block);
    let mut sys = String::from(
        "Vestige server is unreachable; loaded signed local rules copy across registered stores (offline mode).",
    );
    if !omitted.is_empty() {
        let _ = write!(sys, " Omitted rules (budget cap): {}.", omitted.join(", ")); // SILENT-OK: fmt::Write to String cannot fail
    }
    (ctx, Some(sys))
}

pub(super) fn attach_system_message_for_dialect(
    rt_lower: &str,
    canonical_ev: &str,
    out_val: Option<Value>,
    sys_msg: Option<&str>,
) -> Option<Value> {
    let Some(sm) = sys_msg.map(str::trim).filter(|s| !s.is_empty()) else {
        return out_val;
    };
    if (rt_lower == "copilot"
        && matches!(
            canonical_ev,
            "UserPromptSubmit" | "PreCompact" | "PostCompact"
        ))
        || (rt_lower == "cursor" && matches!(canonical_ev, "PreCompact" | "PostCompact"))
    {
        return out_val;
    }
    if matches!(rt_lower, "antigravity" | "agy") {
        if matches!(
            canonical_ev,
            "PreToolUse"
                | "PostToolUse"
                | "PostToolUseFailure"
                | "PostInvocation"
                | "Stop"
                | "SubagentStop"
        ) {
            return out_val;
        }
        return match out_val {
            Some(Value::Object(mut map)) => {
                if let Some(Value::Array(steps)) = map.get_mut("injectSteps") {
                    steps.push(json!({ "systemMessage": { "systemMessage": sm } }));
                    Some(Value::Object(map))
                } else {
                    Some(json!({
                        "injectSteps": [{ "systemMessage": { "systemMessage": sm } }]
                    }))
                }
            }
            _ => Some(json!({
                "injectSteps": [{ "systemMessage": { "systemMessage": sm } }]
            })),
        };
    }
    attach_system_message(out_val, sys_msg)
}

pub(super) fn attach_system_message(
    out_val: Option<Value>,
    sys_msg: Option<&str>,
) -> Option<Value> {
    let Some(sm) = sys_msg.map(str::trim).filter(|s| !s.is_empty()) else {
        return out_val;
    };
    match out_val {
        Some(Value::Object(mut map)) => {
            map.insert("systemMessage".into(), json!(sm));
            Some(Value::Object(map))
        }
        _ => Some(json!({ "systemMessage": sm })),
    }
}

pub(super) fn extract_prompt_text(parsed: &Value) -> &str {
    json_str(
        parsed,
        &[
            "prompt",
            "lastUserInput",
            "user_prompt",
            "userPrompt",
            "user_message",
            "userMessage",
            "message",
            "text",
            "input",
            "/message/content",
            "/preInvocation/prompt",
            "/preInvocation/lastUserInput",
            "/preInvocation/userPrompt",
            "/preInvocation/user_prompt",
            "/preInvocation/message/content",
        ],
    )
    .unwrap_or("")
}

pub(super) fn try_daemon_prompt_memory(
    data_dir: &Path,
    session_id: &str,
    cwd: &str,
    runtime: &str,
    prompt: &str,
    timeout_ms: u64,
) -> Result<(Option<String>, Option<String>), &'static str> {
    if prompt.trim().is_empty() {
        return Err("empty_prompt");
    }
    let Some(pkt) = try_daemon_tool_call(
        data_dir,
        2,
        "session",
        &json!({
            "action": "start",
            "memory_hook": {
                "prompt": prompt,
                "cwd": cwd,
                "limit": 3,
                "session": session_id,
                "host": runtime,
                "event": "prompt"
            }
        }),
        timeout_ms,
    ) else {
        return Err("daemon_timeout_or_unreachable");
    };
    Ok(format_compact_memory_pointers(&pkt, 9_000))
}

pub(super) fn default_store_data_dir() -> PathBuf {
    vestige_hook::rules::platform_default_data_dir()
}

pub(super) fn resolve_extra_rule_dirs(primary: &Path) -> Result<Vec<PathBuf>, UnreadableRegistry> {
    resolve_extra_rule_dirs_from(primary, &home_dir())
}

/// `home` holds the store registry.
pub(super) fn resolve_extra_rule_dirs_from(
    primary: &Path,
    home: &Path,
) -> Result<Vec<PathBuf>, UnreadableRegistry> {
    let mut dirs = Vec::new();
    if let Ok(raw) = std::env::var("VESTIGE_EXTRA_DATA_DIRS") {
        for part in raw.split(if cfg!(windows) { ';' } else { ':' }) {
            let trimmed = part.trim();
            let p = PathBuf::from(trimmed);
            if !trimmed.is_empty() && p != primary && !dirs.contains(&p) {
                dirs.push(p);
            }
        }
    }
    let (registered, error) = match vestige_hook::rules::try_discover_registered_store_dirs(home) {
        Ok(found) => (found, None),
        Err(broken) => (broken.dirs, Some(broken.error)),
    };
    for p in registered {
        if p != primary && !dirs.contains(&p) {
            dirs.push(p);
        }
    }
    match error {
        None => Ok(dirs),
        Some(error) => Err(UnreadableRegistry { dirs, error }),
    }
}

/// The most of a transcript's end that is read to find the reply a Stop rule must judge.
const TRANSCRIPT_TAIL_CAP: u64 = 32 * 1024 * 1024;

pub(super) enum TranscriptReadOutcome {
    NoPath,
    NoText,
    Found(String),
    ReadError { path: String, reason: String },
}

#[cfg_attr(not(test), allow(dead_code, reason = "short form used only by tests"))]
pub(super) fn read_transcript_last_assistant_message(path_str: &str) -> Option<String> {
    match read_transcript_last_assistant_message_detailed(path_str) {
        TranscriptReadOutcome::Found(s) => Some(s),
        _ => None,
    }
}

pub(super) fn read_transcript_last_assistant_message_detailed(
    path_str: &str,
) -> TranscriptReadOutcome {
    if path_str.trim().is_empty() {
        return TranscriptReadOutcome::NoPath;
    }
    let path = Path::new(path_str);
    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(err) => {
            return TranscriptReadOutcome::ReadError {
                path: path_str.to_string(),
                reason: err.to_string(),
            };
        }
    };
    if !meta.is_file() {
        return TranscriptReadOutcome::ReadError {
            path: path_str.to_string(),
            reason: "transcript path is not a regular file".to_string(),
        };
    }
    // A window holds whole lines only, so it grows until it reaches a reply or the whole file.
    let mut window = 65_536u64;
    loop {
        let Some((buf, reached_start)) = read_tail_window(path, window, false) else {
            return TranscriptReadOutcome::ReadError {
                path: path_str.to_string(),
                reason: "failed reading transcript tail".to_string(),
            };
        };
        if let Some(text) = last_assistant_text(&buf) {
            return TranscriptReadOutcome::Found(text);
        }
        if reached_start {
            return TranscriptReadOutcome::NoText;
        }
        if window >= TRANSCRIPT_TAIL_CAP {
            return TranscriptReadOutcome::ReadError {
                path: path_str.to_string(),
                reason: format!(
                    "no complete assistant message in its last {} MiB",
                    TRANSCRIPT_TAIL_CAP / (1024 * 1024)
                ),
            };
        }
        window = window.saturating_mul(4).min(TRANSCRIPT_TAIL_CAP);
    }
}

/// The last assistant reply among the complete lines of `buf`.
fn last_assistant_text(buf: &str) -> Option<String> {
    for line in buf.lines().rev() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        if let Some(s) = [
            "/last_assistant_message",
            "/lastAssistantMessage",
            "/plannerResponse/response",
            "/plannerResponse/text",
            "/response",
            "/text",
        ]
        .into_iter()
        .find_map(|ptr| {
            v.pointer(ptr)
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
        }) {
            return Some(s.to_string());
        }
        let is_assistant = json_str(&v, &["role", "/message/role"]) == Some("assistant")
            || (json_str(&v, &["type"]) == Some("PLANNER_RESPONSE")
                && json_str(&v, &["source"]) == Some("MODEL"));
        if is_assistant && let Some(content) = json_val(&v, &["content", "/message/content"]) {
            if let Some(s) = content.as_str().filter(|s| !s.trim().is_empty()) {
                return Some(s.to_string());
            }
            if let Some(blocks) = content.as_array() {
                let joined: Vec<&str> = blocks
                    .iter()
                    .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                    .filter_map(|b| b.get("text").and_then(Value::as_str))
                    .filter(|s| !s.trim().is_empty())
                    .collect();
                if !joined.is_empty() {
                    return Some(joined.join("\n"));
                }
            }
        }
    }
    None
}

pub(super) fn stop_block_counter_path(
    data_dir: &Path,
    session_id: &str,
    agent_id: Option<&str>,
) -> PathBuf {
    let sess = if session_id.trim().is_empty() {
        "default"
    } else {
        session_id.trim()
    };
    let key = match agent_id.map(str::trim).filter(|s| !s.is_empty()) {
        Some(aid) => format!("{sess}\0{aid}"),
        None => sess.to_string(),
    };
    let hash = sha256_hex(key.as_bytes());
    data_dir.join("rules").join(format!(
        "stop_blocks_{}.txt",
        hash.get(..16).unwrap_or(&hash)
    ))
}

pub(super) fn reset_stop_rule_blocks(data_dir: &Path, session_id: &str, agent_id: Option<&str>) {
    let p = stop_block_counter_path(data_dir, session_id, agent_id);
    if p.exists() {
        let _ = fs::remove_file(p);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn reply(text: &str) -> String {
        json!({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}})
            .to_string()
    }

    fn read(lines: &[String]) -> Result<TranscriptReadOutcome, Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("transcript.jsonl");
        fs::write(&path, format!("{}\n", lines.join("\n")))?;
        Ok(read_transcript_last_assistant_message_detailed(
            &path.to_string_lossy(),
        ))
    }

    #[test]
    fn a_final_reply_longer_than_the_first_window_is_read_whole() -> TestResult {
        let last = format!("{} the end", "x".repeat(300 * 1024));
        let TranscriptReadOutcome::Found(text) = read(&[reply("earlier"), reply(&last)])? else {
            return Err("the long final reply was not read".into());
        };
        assert_eq!(text, last);
        Ok(())
    }

    #[test]
    fn a_final_line_past_the_cap_is_an_unreadable_transcript() -> TestResult {
        let last = "x".repeat(33 * 1024 * 1024);
        let outcome = read(&[reply("earlier"), reply(&last)])?;
        assert!(
            matches!(outcome, TranscriptReadOutcome::ReadError { .. }),
            "an unread final reply must not pass as no text"
        );
        Ok(())
    }
}
