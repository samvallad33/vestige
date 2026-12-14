//! Stale-belief push. Every retirement any agent makes on this store is
//! recorded in order: an edit that admits a successor, a memory superseded at
//! ingest, a demotion, a suppression. Before an agent's next action, each
//! retirement of a memory it already held is told to it once, with the old id,
//! the successor, who changed it and the receipt. The retired id then leaves
//! the agent's context, so only current versions come back after compaction.

use super::*;

/// Retirements kept, newest last.
pub(super) const RETIRED_KEEP: usize = 500;

/// One memory that stopped being the current belief.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub(super) struct Retirement {
    pub seq: u64,
    pub old: String,
    pub new: Option<String>,
    pub how: String,
    pub ts: String,
    pub session: String,
    #[serde(default)]
    pub agent: String,
    pub receipt: Option<String>,
    /// The successor's first sentence, when the change carried its text.
    pub first: String,
}

fn first_sentence(text: &str) -> String {
    let t = text.trim();
    let end = t
        .find(". ")
        .map(|i| i + 1)
        .or_else(|| t.find('\n'))
        .unwrap_or(t.len())
        .min(160);
    t[..t.floor_char_boundary(end)].to_string()
}

/// The retirements one successful tool result records, read from its JSON keys.
pub(super) fn retirements_of(tool: &str, result: &Value) -> Vec<Retirement> {
    let id = |k: &str| {
        result
            .get(k)
            .and_then(Value::as_str)
            .filter(|s| is_memory_id(s))
            .map(str::to_string)
    };
    let receipt = result
        .get("receiptId")
        .and_then(Value::as_str)
        .map(str::to_string);
    let mut out = Vec::new();
    match (tool, result.get("action").and_then(Value::as_str)) {
        ("memory", Some("edit")) | ("curate", Some("edit" | "supersede")) => {
            if let Some(old) = id("supersedes") {
                out.push(Retirement {
                    old,
                    new: id("nodeId"),
                    how: "edited into a successor".into(),
                    receipt,
                    first: first_sentence(
                        result
                            .get("newContentPreview")
                            .and_then(Value::as_str)
                            .unwrap_or(""),
                    ),
                    ..Retirement::default()
                });
            }
        }
        ("memory", Some("demoted")) | ("curate", Some("demote" | "demoted")) => {
            if let Some(old) = id("nodeId").or_else(|| id("id")) {
                out.push(Retirement {
                    old,
                    how: "demoted as wrong or unhelpful".into(),
                    receipt,
                    ..Retirement::default()
                });
            }
        }
        ("suppress", Some("suppress")) | ("curate", Some("suppress" | "suppressed")) => {
            if let Some(old) = id("id").or_else(|| id("nodeId")) {
                out.push(Retirement {
                    old,
                    how: "suppressed".into(),
                    receipt: receipt.clone(),
                    ..Retirement::default()
                });
            }
            let targets = result
                .pointer("/cascadeDerivedFrom/targets")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            for t in targets {
                if t.get("outcome").and_then(Value::as_str) == Some("suppressed")
                    && let Some(old) = t
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| is_memory_id(s))
                {
                    out.push(Retirement {
                        old: old.to_string(),
                        how: "suppressed with what it was derived from".into(),
                        receipt: receipt.clone(),
                        ..Retirement::default()
                    });
                }
            }
        }
        ("smart_ingest" | "remember", _) => {
            let mut links: Vec<Value> = result
                .get("links")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            for r in result
                .get("results")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default()
            {
                links.extend(
                    r.get("links")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default(),
                );
            }
            for l in links {
                let kind = l
                    .get("edge")
                    .or_else(|| l.get("kind"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if kind != "supersedes" {
                    continue;
                }
                let end = |k: &str| {
                    l.get(k)
                        .and_then(Value::as_str)
                        .filter(|s| is_memory_id(s))
                        .map(str::to_string)
                };
                if let Some(old) = end("target") {
                    out.push(Retirement {
                        old,
                        new: end("source"),
                        how: "superseded by a newer memory".into(),
                        receipt: l
                            .get("receiptId")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        ..Retirement::default()
                    });
                }
            }
            if let Some(sup_ids) = result.get("superseded_ids").and_then(Value::as_array) {
                let new_id = id("nodeId");
                let preview = first_sentence(
                    result
                        .get("contentPreview")
                        .or_else(|| result.get("newContentPreview"))
                        .and_then(Value::as_str)
                        .unwrap_or(""),
                );
                for raw_old in sup_ids.iter().filter_map(Value::as_str) {
                    if is_memory_id(raw_old) && !out.iter().any(|r| r.old == raw_old) {
                        out.push(Retirement {
                            old: raw_old.to_string(),
                            new: new_id.clone(),
                            how: "superseded by a newer memory".into(),
                            receipt: receipt.clone(),
                            first: preview.clone(),
                            ..Retirement::default()
                        });
                    }
                }
            }
        }
        _ => {}
    }
    out
}

/// Record what a successful Vestige call retired, whichever connection made it.
pub fn record(
    conn: &ConnectionState,
    storage: &Arc<Storage>,
    tool: &str,
    call: Option<&str>,
    result: &Value,
) {
    let found = retirements_of(tool, result);
    if found.is_empty() {
        return;
    }
    let conn_session = conn.lock().ok().and_then(|c| c.session.clone());
    let global = global_for(storage);
    let Ok(mut g) = global.lock() else {
        return;
    };
    let (session, agent) = if let Some(call_id) = call.filter(|c| !c.is_empty()) {
        conn_session
            .as_deref()
            .and_then(|sess| {
                g.sessions
                    .get(sess)
                    .and_then(|s| s.snapshots.iter().rev().find(|x| x.call == call_id))
                    .map(|x| (sess.to_string(), x.agent.clone()))
            })
            .or_else(|| {
                g.sessions.iter().find_map(|(sid, s)| {
                    s.snapshots
                        .iter()
                        .rev()
                        .find(|x| x.call == call_id)
                        .map(|x| (sid.clone(), x.agent.clone()))
                })
            })
            .unwrap_or_else(|| (conn_session.unwrap_or_default(), String::new()))
    } else {
        (conn_session.unwrap_or_default(), String::new())
    };
    if !session.is_empty()
        && let Ok(mut c) = conn.lock()
        && c.session.as_deref() != Some(session.as_str())
    {
        c.session = Some(session.clone());
    }
    let ts = Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
    let mut manifests: std::collections::BTreeMap<String, std::collections::BTreeSet<String>> =
        std::collections::BTreeMap::new();
    for (sid, sess) in &g.sessions {
        for (aid, ctx) in &sess.contexts {
            let key = format!("{sid}:{aid}");
            let held: std::collections::BTreeSet<String> =
                ctx.held.iter().map(|(id, _)| id.clone()).collect();
            manifests.insert(key, held);
        }
    }
    let mut retired_ids = Vec::new();
    for mut r in found {
        g.p.retire_seq += 1;
        r.seq = g.p.retire_seq;
        r.ts.clone_from(&ts);
        r.session.clone_from(&session);
        r.agent.clone_from(&agent);
        let ripple = crate::cognitive_kernel::compute_correction_ripple(&r.old, &manifests);
        if !ripple.is_empty() {
            tracing::debug!(
                memory_id = %r.old,
                targets = ?ripple,
                "Reflex: queued live correction ripple to active agent manifests"
            );
        }
        retired_ids.push(r.old.clone());
        g.p.retired.push(r);
    }
    if g.p.retired.len() > RETIRED_KEEP {
        let drop = g.p.retired.len() - RETIRED_KEEP;
        g.p.retired.drain(..drop);
    }
    g.dirty = true;
    drop(g);
    for id in retired_ids {
        crate::circuit_index::mark_zset_delta(storage.as_ref(), &id, -1);
    }
}

/// One line for each retirement of a memory this context held before it was
/// retired, made by any other session or sibling subagent. Returns the line and the old id.
pub(super) fn lines(
    retired: &[Retirement],
    session: &str,
    agent: &str,
    ctx: &Context,
) -> Vec<(String, String)> {
    use std::fmt::Write as _;

    retired
        .iter()
        .filter(|r| {
            r.session != session
                || (!agent.is_empty() && r.agent != agent)
                || (agent.is_empty() && !r.agent.is_empty())
        })
        .filter(|r| ctx.get(&r.old).is_some_and(|h| r.seq > h.seq))
        .map(|r| {
            let mut line = format!(
                "Reflex: a memory you hold was {} at {} in another session: {}",
                r.how,
                hhmm(&r.ts),
                r.old
            );
            if let Some(new) = &r.new {
                let _ = write!(line, " is now {new}");
            }
            if let Some(rc) = &r.receipt {
                let _ = write!(line, " (receipt {rc})");
            }
            line.push('.');
            if !r.first.is_empty() {
                let _ = write!(line, " It now reads: {}", r.first);
            }
            if r.new.is_some() {
                line.push_str(" Read the new one before acting on the old.");
            } else {
                line.push_str(" Do not act on it as current.");
            }
            (line, r.old.clone())
        })
        .collect()
}
