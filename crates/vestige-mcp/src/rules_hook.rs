//! `vestige hook session-start`: exact-tag rule injection across SessionStart and compaction boundaries.

mod checkout;
mod flags;

use checkout::{find_checkout, repo_name};
pub use flags::{hook_output, rules_file_flags};

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use serde_json::Value;

pub const PINNED_TAG: &str = "pinned";
pub const RULES_FILE: &str = ".vestige-rules";
pub const RULE_TYPES: [&str; 3] = ["rule", "decision", "correction"];
pub const DEFAULT_MAX_ITEMS: usize = 64;
pub const DEFAULT_MAX_BYTES: usize = 9_000;
pub const RULES_FILENAMES: [&str; 4] = ["CLAUDE.md", "AGENTS.md", "GEMINI.md", ".cursorrules"];

const MAX_FILE_TAGS: usize = 32;
const MAX_TAG_BYTES: usize = 200;
const MAX_RULES_FILE_BYTES: u64 = 16 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionStartInput {
    pub session_id: Option<String>,
    pub cwd: Option<PathBuf>,
    pub source: String,
    pub hook_event_name: Option<String>,
}

pub fn parse_input(raw: &str) -> Option<SessionStartInput> {
    let value: Value = serde_json::from_str(raw.trim()).ok()?;
    let object = value.as_object()?;
    let text = |key: &str| {
        object
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_string)
    };
    let hook_event_name = text("hook_event_name");
    if hook_event_name
        .as_deref()
        .is_some_and(|name| name != "SessionStart")
    {
        return None;
    }
    Some(SessionStartInput {
        session_id: text("session_id"),
        cwd: text("cwd").map(PathBuf::from),
        source: text("source").unwrap_or_else(|| "startup".to_string()),
        hook_event_name,
    })
}

pub const EXTRA_AUTHORITY_TAGS: &[&str] = &[
    "owner-directive",
    "owner",
    "owner-rule",
    "hard-constraint",
    "standing-rule",
];

pub fn rule_tags(cwd: &Path, repo_tag: bool) -> Vec<String> {
    let mut tags: Vec<String> = Vec::new();
    let mut push = |tag: String| {
        if !tag.is_empty() && !tags.contains(&tag) {
            tags.push(tag);
        }
    };
    let checkout = find_checkout(cwd);
    if repo_tag && let Some(name) = repo_name(cwd, checkout.as_ref()) {
        let lower = name.to_ascii_lowercase();
        push(name);
        push(lower);
    }
    push(PINNED_TAG.to_string());
    let mut files = vec![cwd.join(RULES_FILE)];
    if let Some(checkout) = &checkout
        && checkout.toplevel != cwd
    {
        files.push(checkout.toplevel.join(RULES_FILE));
    }
    for file in files {
        for tag in read_rules_file(&file) {
            push(tag);
        }
    }
    tags
}

pub fn read_rules_file(path: &Path) -> Vec<String> {
    let Ok(meta) = std::fs::metadata(path) else {
        return Vec::new();
    };
    if !meta.is_file() || meta.len() > MAX_RULES_FILE_BYTES {
        return Vec::new();
    }
    std::fs::read_to_string(path).map_or_else(|_| Vec::new(), |text| parse_rules_text(&text))
}

pub fn parse_rules_text(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#') && line.len() <= MAX_TAG_BYTES)
        .map(str::to_string)
        .take(MAX_FILE_TAGS)
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuleNode {
    pub id: String,
    pub node_type: String,
    pub content: String,
    pub created_at: Option<String>,
    pub tags: Vec<String>,
}

pub fn nodes_from_recall(value: &Value) -> Vec<RuleNode> {
    if value.get("kind").and_then(Value::as_str) != Some("tag") {
        return Vec::new();
    }
    value
        .get("nodes")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|node| !is_uncompiled_auto_reflex_noise(node))
        .filter(|node| {
            !node
                .get("tags")
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .any(|t| t.eq_ignore_ascii_case("quarantined"))
                })
        })
        .filter_map(|node| {
            let tags = node
                .get("tags")
                .and_then(Value::as_array)
                .map_or_else(Vec::new, |arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect::<Vec<String>>()
                });
            if vestige_hook::rules::is_unapproved_proposal(&tags) {
                return None;
            }
            Some(RuleNode {
                id: node.get("id")?.as_str()?.to_string(),
                node_type: node
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                content: node
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                created_at: node
                    .get("createdAt")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                tags,
            })
        })
        .collect()
}

fn is_uncompiled_auto_reflex_noise(node: &Value) -> bool {
    let node_type = node.get("type").and_then(Value::as_str).unwrap_or_default();
    if node_type.eq_ignore_ascii_case("rule") {
        return false;
    }
    let tags: Vec<String> =
        node.get("tags")
            .and_then(Value::as_array)
            .map_or_else(Vec::new, |arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            });
    if !tags
        .iter()
        .any(|t| t.eq_ignore_ascii_case("auto-reflex-directive"))
        || tags.iter().any(|t| {
            vestige_hook::rules::is_authority_tag(t)
                || t.trim().eq_ignore_ascii_case("writing-style")
        })
    {
        return false;
    }
    let id = node.get("id").and_then(Value::as_str).unwrap_or("noise");
    let content = node
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default();
    vestige_hook::rules::compile_memory_to_rules(id, content, node_type, &tags, "user", 0)
        .is_empty()
        && !vestige_hook::rules::is_imperative_directive_prompt(content)
}

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_items: usize,
    pub max_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        let env_usize = |name: &str, min: usize, fallback: usize| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&n| n >= min)
                .unwrap_or(fallback)
        };
        Self {
            max_items: env_usize("VESTIGE_RULES_MAX_ITEMS", 1, DEFAULT_MAX_ITEMS),
            max_bytes: env_usize("VESTIGE_RULES_MAX_BYTES", 512, DEFAULT_MAX_BYTES),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedRules {
    pub text: String,
    pub omitted_ids: Vec<String>,
}

pub fn collect_compiled_source_ids(data_dir: &Path) -> HashSet<String> {
    let snap = vestige_hook::rules::try_load_snapshot(data_dir)
        .ok()
        .flatten()
        .or_else(|| {
            vestige_hook::rules::try_load_last_good_snapshot(data_dir)
                .ok()
                .flatten()
        });
    snap.map_or_else(HashSet::new, |s| {
        s.rules.into_iter().map(|r| r.source_memory_id).collect()
    })
}

pub fn is_foreign_repo_tags(tags: &[String], repo_roots: &[String], cwd: Option<&str>) -> bool {
    let probe = vestige_hook::rules::OfflineRuleContextItem {
        id: String::new(),
        node_type: String::new(),
        content: String::new(),
        enforced: false,
        tags: tags.to_vec(),
        repo_roots: repo_roots.to_vec(),
    };
    !vestige_hook::rules::offline_rule_matches_cwd(&probe, cwd)
}

pub fn collect_authoritative_rules(
    storage: &vestige_core::Storage,
    cwd: Option<&str>,
) -> Vec<vestige_hook::rules::OfflineRuleContextItem> {
    let Ok(all_nodes) = storage.get_all_nodes(i32::MAX, 0) else {
        return Vec::new();
    };
    let retired = storage.superseded_node_ids().unwrap_or_default();
    let compiled_ids = collect_compiled_source_ids(storage.data_dir());
    let mut items = Vec::new();
    for node in all_nodes {
        if retired.contains(&node.id)
            || node.suppression_count > 0
            || !node.is_currently_valid()
            || vestige_hook::rules::is_unapproved_proposal(&node.tags)
            || node.tags.iter().any(|t| {
                t.eq_ignore_ascii_case("quarantined")
                    || t == crate::commit_receipt::RECEIPT_TAG
                    || t == crate::commit_receipt::AUTO_TAG
                    || t == "operator-stop"
            })
        {
            continue;
        }
        let has_auth = node.tags.iter().any(|t| {
            vestige_hook::rules::is_authority_tag(t)
                || t.trim().eq_ignore_ascii_case("writing-style")
                || t.trim()
                    .get(..7)
                    .is_some_and(|p| p.eq_ignore_ascii_case("forbid:"))
        });
        let is_rule_type = node.node_type.eq_ignore_ascii_case("rule");
        let is_auto_noise = node.tags.iter().any(|t| {
            t.eq_ignore_ascii_case("auto-reflex-directive") || t.eq_ignore_ascii_case("auto-hook")
        }) && !has_auth
            && !is_rule_type;
        if is_auto_noise {
            continue;
        }
        let has_decision_why_inv = node.node_type.eq_ignore_ascii_case("decision")
            && vestige_core::codebase::DecisionWhy::parse_from_content(&node.content)
                .is_some_and(|dw| !dw.invariant.trim().is_empty());
        if !(has_auth || is_rule_type || has_decision_why_inv) {
            continue;
        }
        let repo_roots: Vec<String> = node
            .tags
            .iter()
            .filter_map(|t| t.strip_prefix("git-root:"))
            .map(str::to_string)
            .collect();
        if cwd.is_some() && is_foreign_repo_tags(&node.tags, &repo_roots, cwd) {
            continue;
        }
        let enforced = compiled_ids.contains(&node.id);
        items.push(vestige_hook::rules::OfflineRuleContextItem {
            id: node.id,
            node_type: node.node_type,
            content: node.content,
            enforced,
            tags: node.tags,
            repo_roots,
        });
    }
    // Enforced owner/authority rules always lead so historical decision notes never starve them.
    items.sort_by(|a, b| {
        let auth = |item: &vestige_hook::rules::OfflineRuleContextItem| {
            item.tags
                .iter()
                .any(|t| vestige_hook::rules::is_authority_tag(t))
                || item.node_type.eq_ignore_ascii_case("rule")
        };
        b.enforced
            .cmp(&a.enforced)
            .then_with(|| auth(b).cmp(&auth(a)))
            .then_with(|| a.id.cmp(&b.id))
    });
    items
}

pub fn render_authoritative_context(
    storage: &vestige_core::Storage,
    cwd: Option<&str>,
    header: &str,
    max_chars: usize,
) -> Option<RenderedRules> {
    let items = collect_authoritative_rules(storage, cwd);
    let (text, omitted_ids) =
        vestige_hook::rules::render_authoritative_rules_block(&items, header, max_chars);
    (!text.is_empty()).then_some(RenderedRules { text, omitted_ids })
}

pub fn render_context(
    resolved: &[(String, Vec<RuleNode>)],
    source: &str,
    limits: Limits,
) -> Option<String> {
    render_context_with_data_dir(resolved, source, limits, None)
}

pub fn render_context_with_data_dir(
    resolved: &[(String, Vec<RuleNode>)],
    source: &str,
    limits: Limits,
    data_dir: Option<&Path>,
) -> Option<String> {
    let compiled_ids = data_dir.map_or_default(collect_compiled_source_ids);
    let mut by_id: BTreeMap<String, (RuleNode, Vec<String>)> = BTreeMap::new();
    for (tag, nodes) in resolved {
        for node in nodes {
            if !RULE_TYPES
                .iter()
                .any(|t| t.eq_ignore_ascii_case(&node.node_type))
            {
                continue;
            }
            if node
                .tags
                .iter()
                .any(|t| t.eq_ignore_ascii_case("quarantined"))
                || vestige_hook::rules::is_unapproved_proposal(&node.tags)
            {
                continue;
            }
            let entry = by_id
                .entry(node.id.clone())
                .or_insert_with(|| (node.clone(), Vec::new()));
            if !entry.1.contains(tag) {
                entry.1.push(tag.clone());
            }
        }
    }
    if by_id.is_empty() {
        return None;
    }
    let requested_non_pin: Vec<String> = resolved
        .iter()
        .map(|(tag, _)| tag.to_ascii_lowercase())
        .filter(|tag| !vestige_hook::rules::is_authority_tag(tag))
        .collect();
    let mut keyed_rules: Vec<_> = by_id
        .into_values()
        .map(|(node, matched)| {
            let is_owner = matched.iter().chain(node.tags.iter()).any(|t| {
                let low = t.trim().to_ascii_lowercase();
                (vestige_hook::rules::is_authority_tag(&low)
                    && low != PINNED_TAG
                    && low != "hard-constraint")
                    || low.starts_with("forbid:")
            });
            let is_hard_constraint = matched
                .iter()
                .chain(node.tags.iter())
                .any(|t| t.trim().eq_ignore_ascii_case("hard-constraint"));
            let is_pinned = matched
                .iter()
                .chain(node.tags.iter())
                .any(|t| t.trim().eq_ignore_ascii_case(PINNED_TAG));
            let matches_active_repo = !requested_non_pin.is_empty()
                && matched.iter().chain(node.tags.iter()).any(|t| {
                    let tl = t.to_ascii_lowercase();
                    let stripped = tl
                        .strip_prefix("codebase:")
                        .or_else(|| tl.strip_prefix("project:"))
                        .unwrap_or(&tl);
                    requested_non_pin.iter().any(|r| r == &tl || r == stripped)
                });
            let has_foreign_repo_anchor = !requested_non_pin.is_empty()
                && !matches_active_repo
                && node.tags.iter().any(|t| {
                    let tl = t.to_ascii_lowercase();
                    tl.starts_with("codebase:") || tl.starts_with("project:")
                });
            let p = if is_owner {
                5
            } else if is_hard_constraint {
                4
            } else if has_foreign_repo_anchor {
                -1
            } else if is_pinned {
                3
            } else if matches_active_repo {
                2
            } else {
                i32::from(node.node_type == "correction")
            };
            let ts = node
                .created_at
                .as_deref()
                .and_then(|at| chrono::DateTime::parse_from_rfc3339(at).ok());
            (p, ts, node, matched)
        })
        .collect();
    keyed_rules.sort_by(|(pa, ta, a, _), (pb, tb, b, _)| {
        pb.cmp(pa)
            .then_with(|| tb.cmp(ta))
            .then_with(|| b.id.cmp(&a.id))
    });
    let mut rules: Vec<(RuleNode, Vec<String>, bool)> = keyed_rules
        .into_iter()
        .map(|(_, _, node, matched)| {
            let enforced = compiled_ids.contains(&node.id);
            (node, matched, enforced)
        })
        .collect();

    let tags: Vec<&str> = resolved.iter().map(|(tag, _)| tag.as_str()).collect();
    let total = rules.len();
    let compact_note = if source == "compact" {
        " The conversation was just compacted: these rules are restated from the log, \
         whatever the summary kept."
    } else {
        ""
    };
    let mut text = format!(
        "Vestige rules for this session (source: {source}). These are the decision and \
         correction memories recorded under the exact tags [{}], newest first. They were \
         resolved by exact tag through recall(handle=...), not by search or similarity. \
         Each line starts with its memory id; recall(handle='<id>') returns the full memory \
         and recall(handle='op-receipt-<id>') or causal_walk(from_handle='<id>') its receipt on the hash-chained log.{compact_note}",
        tags.join(", "),
    );
    let max_bytes = limits.max_bytes.min(9_000);
    let full_lines: Vec<String> = rules
        .iter()
        .map(|(node, matched, enforced)| rule_line(node, matched, *enforced))
        .collect();
    let full_len: usize = full_lines.iter().map(|l| 1 + l.len()).sum();
    if full_len + text.len() > max_bytes || rules.len() > limits.max_items {
        // Inline-context rules come first when over budget so unenforced guidance is preserved.
        rules.sort_by_key(|(_, _, enforced)| *enforced);
    }

    let reserve = 240;
    let mut shown = 0usize;
    let mut omitted_ids = Vec::new();
    for (node, matched, enforced) in &rules {
        if shown >= limits.max_items {
            omitted_ids.push(node.id.clone());
            continue;
        }
        let line = rule_line(node, matched, *enforced);
        if text.len() + 1 + line.len() + reserve > max_bytes {
            omitted_ids.push(node.id.clone());
            continue;
        }
        text.push('\n');
        text.push_str(&line);
        shown += 1;
    }
    if shown == 0 {
        return None;
    }
    if !omitted_ids.is_empty() || shown < total {
        let _ = std::fmt::Write::write_fmt(
            &mut text,
            format_args!(
                "\n{} more under these tags left out (limit {} entries, {} bytes; omitted: [{}]); \
                 recall(handle='<tag>') lists every one.",
                total.saturating_sub(shown),
                limits.max_items,
                max_bytes,
                omitted_ids.join(", "),
            ),
        );
    }
    Some(text)
}

fn rule_line(node: &RuleNode, matched: &[String], enforced: bool) -> String {
    let content = node
        .content
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let label = if enforced {
        "[enforced]"
    } else {
        "[inline context, not enforced]"
    };
    let date = node
        .created_at
        .as_deref()
        .and_then(|at| at.get(..10))
        .map_or_else(String::new, |day| format!(", {day}"));
    format!(
        "- {} {label} [{}, tag {}{date}] {content}",
        node.id,
        node.node_type,
        matched.join(" + "),
    )
}
