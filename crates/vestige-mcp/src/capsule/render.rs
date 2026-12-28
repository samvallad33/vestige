use super::{
    BTreeMap, Request, Value, fit, head_token, hex, json, opening_line, origin_receipt, rulebook,
};

pub(super) fn render(
    store: &strata::store::StrataStore,
    request: &Request,
    compiled_ids: &std::collections::HashSet<String>,
) -> (String, Vec<String>) {
    let head = store.log().head();
    let checkpoint = store
        .checkpoints()
        .last()
        .map(strata::kernel::checkpoint::checkpoint_hash);
    let token = head_token(
        head.last_acked_seq,
        &head.last_frame_hash,
        &head.prev_segment_hash,
        checkpoint,
    );
    let clock = store.head_clock_ms();
    let digest = hex(&store.state_digest());
    let mut created: BTreeMap<String, u64> = BTreeMap::new();
    for write in store.node_writes() {
        created
            .entry(write.record.id.clone())
            .or_insert(write.frame_seq);
    }
    let since = if request.full() {
        None
    } else {
        request.since.filter(|&bound| bound <= head.last_acked_seq)
    };
    let keep = |id: &str| since.is_none_or(|bound| created.get(id).is_some_and(|seq| *seq > bound));

    let mut owner = Vec::new();
    let mut owner_rules: Vec<(bool, String, String)> = Vec::new();
    let mut decisions = Vec::new();
    let mut changed = Vec::new();
    let mut retired = Vec::new();
    for record in store.nodes() {
        if !in_scope(&record.scope, &request.scope) {
            continue;
        }
        if record.tags.iter().any(|tag| tag == rulebook::OWNER_TAG) && record.is_live() {
            owner.push(record.content.clone());
        }
        if !record.is_live() {
            if let Some(bound) = since
                && let Some(next) = record.superseded_by.as_deref()
            {
                let old_seq = created.get(&record.id).copied().unwrap_or(0);
                let new_seq = created.get(next).copied().unwrap_or(u64::MAX);
                if old_seq <= bound && new_seq > bound {
                    retired.push(format!("- `vst:{}` retired by `vst:{next}`", record.id));
                }
            }
            continue;
        }
        if record.valid_from_ms > clock || clock >= record.valid_until_ms {
            continue;
        }
        if vestige_hook::rules::is_unapproved_proposal(&record.tags) {
            continue;
        }
        if record.tags.iter().any(|t| {
            t.eq_ignore_ascii_case("quarantined")
                || t == crate::commit_receipt::RECEIPT_TAG
                || t == crate::commit_receipt::AUTO_TAG
                || t == "operator-stop"
        }) {
            continue;
        }
        let is_auth = record.tags.iter().any(|tag| {
            vestige_hook::rules::is_authority_tag(tag)
                || tag.trim().eq_ignore_ascii_case("writing-style")
                || tag
                    .trim()
                    .get(..7)
                    .is_some_and(|p| p.eq_ignore_ascii_case("forbid:"))
        });
        let is_rule_type = record.node_type.eq_ignore_ascii_case("rule");
        let is_auto_noise = record.tags.iter().any(|t| {
            t.eq_ignore_ascii_case("auto-reflex-directive") || t.eq_ignore_ascii_case("auto-hook")
        }) && !is_auth
            && !is_rule_type;
        if is_auto_noise {
            continue;
        }
        let anchors = store.anchors_for(&record.id);
        let eligible_repo = record_repo_ok(&record.tags, request, !anchors.is_empty());
        if eligible_repo && (is_auth || is_rule_type) && compiled_ids.contains(&record.id) {
            let clean = record
                .content
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            if !clean.is_empty() {
                let receipt = origin_receipt(store, &record.id);
                owner_rules.push((
                    true,
                    record.id.clone(),
                    format!("- `vst:{}`{receipt} [enforced] {clean}", record.id),
                ));
            }
        }
        if (record.node_type == "decision" && (keep(&record.id) || is_auth)) && eligible_repo {
            decisions.push(decision_line(store, &record));
        }
        if keep(&record.id) && !request.changed_files.is_empty() {
            for anchor in &anchors {
                if request
                    .changed_files
                    .iter()
                    .any(|path| path == &anchor.file_path)
                {
                    changed.push(anchor_line(store, &record.id, anchor));
                }
            }
        }
    }
    decisions.sort();
    changed.sort();
    retired.sort();
    owner.sort();
    owner_rules.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let owner_rule_lines: Vec<String> = owner_rules.into_iter().map(|(_, _, line)| line).collect();

    let mut due = Vec::new();
    for intention in store.intentions() {
        if intention.status != "active"
            || !in_scope(
                intention.scope.as_deref().unwrap_or("").trim(),
                &request.scope,
            )
        {
            continue;
        }
        let Some(deadline) = intention.deadline_ms.filter(|&d| d <= clock) else {
            continue;
        };
        let receipt = origin_receipt(store, &intention.id);
        let opening = opening_line(&intention.content);
        due.push(format!(
            "- `vst:intention:{}`{receipt} deadline={deadline} {opening}",
            intention.id
        ));
    }
    due.sort();

    let dropped = if request.source == "compact" {
        dropped_lines(store, &request.scope)
    } else {
        Vec::new()
    };

    let book = rulebook::agent_rulebook(&rulebook::apply_owner(
        rulebook::default_rulebook(),
        owner.iter().map(String::as_str),
    ));
    let mut lines = vec![
        format!("capsule version={}:{}", rulebook::VERSION, rulebook::HANDLE),
        format!("head `{token}` clock={clock:020} digest={digest}"),
        format!(
            "source {} mode {} scope {}",
            request.source, request.mode, request.scope
        ),
    ];
    if let Some(branch) = &request.branch {
        lines.push(format!("branch {branch}"));
    }
    if let Some(commit) = &request.head_commit {
        lines.push(format!("commit {commit}"));
    }
    if let Some(bound) = since {
        lines.push(format!("delta since={bound:016x}"));
    }
    lines.push("## owner rules".into());
    if owner_rule_lines.is_empty() {
        lines.push("none".into());
    } else {
        lines.extend(owner_rule_lines);
    }
    lines.push("## rulebook".into());
    lines.push(book);
    for (title, rows) in [
        ("pinned decisions", &decisions),
        ("changed files", &changed),
        ("due obligations", &due),
        ("retired", &retired),
        ("dropped", &dropped),
    ] {
        lines.push(format!("## {title}"));
        if rows.is_empty() {
            lines.push("none".into());
        } else {
            lines.extend(rows.iter().cloned());
        }
    }
    (lines.join("\n"), Vec::new())
}

pub(super) fn in_scope(record_scope: &str, want: &str) -> bool {
    (if record_scope.is_empty() {
        "user"
    } else {
        record_scope
    }) == want
}

pub(super) fn record_repo_ok(tags: &[String], request: &Request, has_anchors: bool) -> bool {
    if let Some(name) = request.codebase.as_deref() {
        let want = format!("codebase:{name}");
        let has_any_repo = tags.iter().any(|t| {
            t.starts_with("codebase:")
                || t.starts_with("project:")
                || t.starts_with("git-root:")
                || t.starts_with("repo:")
        });
        return !has_any_repo || tags.iter().any(|t| t == &want);
    }
    if has_anchors {
        return true;
    }
    let repo_roots: Vec<String> = tags
        .iter()
        .filter_map(|t| t.strip_prefix("git-root:"))
        .map(str::to_string)
        .collect();
    !crate::rules_hook::is_foreign_repo_tags(tags, &repo_roots, request.cwd.as_deref())
}

pub(super) fn decision_line(
    store: &strata::store::StrataStore,
    record: &strata::store::NodeRecord,
) -> String {
    let receipt = origin_receipt(store, &record.id);
    let mut anchors: Vec<String> = store
        .anchors_for(&record.id)
        .into_iter()
        .map(|anchor| {
            let status = anchor.last_status.as_deref().unwrap_or("unchecked");
            let place = match &anchor.symbol {
                Some(symbol) if !symbol.is_empty() => format!("{}#{symbol}", anchor.file_path),
                _ => anchor.file_path.clone(),
            };
            format!(" `vst:anchor:{}` {place} {status}", anchor.id)
        })
        .collect();
    anchors.sort();
    let full = record
        .content
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    format!(
        "- `vst:{}`{receipt}{} {}",
        record.id,
        anchors.join(""),
        full
    )
}

pub(super) fn anchor_line(
    store: &strata::store::StrataStore,
    node_id: &str,
    anchor: &strata::store::AnchorRecord,
) -> String {
    let receipt = origin_receipt(store, node_id);
    let status = anchor.last_status.as_deref().unwrap_or("unchecked");
    format!(
        "- `{}` `vst:{node_id}`{receipt} `vst:anchor:{}` {status}",
        anchor.file_path, anchor.id
    )
}

pub(super) fn dropped_lines(store: &strata::store::StrataStore, scope: &str) -> Vec<String> {
    let nodes = store.nodes();
    let Some(audit) = nodes
        .iter()
        .filter(|r| {
            r.is_live()
                && in_scope(&r.scope, scope)
                && r.tags.iter().any(|tag| tag == "compaction-audit")
        })
        .max_by(|a, b| a.id.cmp(&b.id))
    else {
        return Vec::new();
    };
    let mut dropped: Vec<String> = audit
        .tags
        .iter()
        .filter_map(|tag| tag.strip_prefix("dropped:"))
        .filter(|id| id.strip_prefix("mem-").is_some_and(|rest| is_hex(rest, 16)))
        .map(|id| format!("- `vst:{id}`"))
        .collect();
    dropped.sort();
    dropped.dedup();
    dropped
}

/// Backtick tokens that match the `vst:` grammar, in order, once each.
pub fn handles_in(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes.get(i).copied() != Some(b'`') {
            i += 1;
            continue;
        }
        let start = i + 1;
        let Some(end) = text.get(start..).and_then(|s| s.find('`')) else {
            break;
        };
        let Some(token) = text.get(start..start + end) else {
            break;
        };
        if accept_handle(token) && !out.iter().any(|seen| seen == token) {
            out.push(token.to_string());
        }
        i = start + end + 1;
    }
    out
}

pub(super) fn accept_handle(token: &str) -> bool {
    let Some(rest) = token.strip_prefix("vst:") else {
        return false;
    };
    if rest == "rulebook:1" {
        return true;
    }
    if let Some(hex16) = rest.strip_prefix("head:") {
        let mut parts = hex16.split(':');
        let (seq, frame, segment, ckpt) = (
            parts.next().unwrap_or(""),
            parts.next().unwrap_or(""),
            parts.next().unwrap_or(""),
            parts.next().unwrap_or(""),
        );
        return parts.next().is_none()
            && is_hex(seq, 16)
            && is_hex(frame, 64)
            && (segment == "unsealed" || is_hex(segment, 64))
            && (ckpt == "none" || is_hex(ckpt, 64));
    }
    if let Some(id) = rest
        .strip_prefix("eff-")
        .or_else(|| rest.strip_prefix("mem-"))
    {
        return is_hex(id, 16);
    }
    if let Some(id) = rest
        .strip_prefix("anchor:")
        .or_else(|| rest.strip_prefix("intention:"))
    {
        return !id.is_empty() && !id.contains(|c: char| c.is_whitespace() || c == '`');
    }
    false
}

pub(super) fn is_hex(text: &str, len: usize) -> bool {
    text.len() == len && text.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn adapt(harness: &str, body: &str) -> String {
    let (body, omitted) = fit(harness, body);
    match harness {
        "plain" => {
            if body.is_empty() {
                String::new()
            } else {
                format!("{body}\n")
            }
        }
        "claude-code" | "codex" => {
            let mut obj = serde_json::Map::new();
            obj.insert(
                "hookSpecificOutput".into(),
                json!({
                    "hookEventName": "SessionStart",
                    "additionalContext": body,
                }),
            );
            if !omitted.is_empty() {
                obj.insert(
                    "systemMessage".into(),
                    json!(format!(
                        "Vestige rule budget capped (9,000 chars): omitted owner rules [{}].",
                        omitted.join(", ")
                    )),
                );
            }
            serde_json::to_string(&Value::Object(obj)).unwrap_or_default()
        }
        _ => String::new(),
    }
}

pub(super) fn extract_capsule_sections(body: &str) -> (Vec<&str>, Vec<(&str, Vec<&str>)>) {
    let mut preamble = Vec::new();
    let mut sections: Vec<(&str, Vec<&str>)> = Vec::new();
    for line in body.lines() {
        if let Some(hdr) = line.strip_prefix("## ") {
            sections.push((hdr.trim(), Vec::new()));
        } else if let Some((_, rows)) = sections.last_mut() {
            rows.push(line);
        } else {
            preamble.push(line);
        }
    }
    (preamble, sections)
}

pub(super) fn rebuild_capsule_sections(
    preamble: &[&str],
    sections: &[(&str, Vec<&str>)],
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if !preamble.is_empty() {
        parts.push(preamble.join("\n"));
    }
    for (hdr, rows) in sections {
        let mut s = format!("## {hdr}");
        for r in rows {
            s.push('\n');
            s.push_str(r);
        }
        parts.push(s);
    }
    parts.join("\n")
}
