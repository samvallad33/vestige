//! Stale-belief push: tracks memory retirements (edits, supersessions, demotions,
//! suppressions) in sequence order and notifies other sessions or sibling subagents
//! holding retired versions once before removing them from context.

use std::collections::{BTreeMap, BTreeSet};

use super::*;

pub(super) const RETIRED_KEEP: usize = 500;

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
    t.get(..t.floor_char_boundary(end)).unwrap_or(t).to_string()
}

fn mem_id_field(v: &Value, keys: &[&str]) -> Option<String> {
    v_str(v, keys)
        .filter(|s| is_memory_id(s))
        .map(str::to_string)
}

pub(super) fn retirements_of(tool: &str, result: &Value) -> Vec<Retirement> {
    let receipt = v_str(result, &["receiptId"]).map(str::to_string);
    let mut out = Vec::new();
    match (tool, v_str(result, &["action"])) {
        ("memory", Some("edit")) | ("curate", Some("edit" | "supersede")) => {
            if let Some(old) = mem_id_field(result, &["supersedes"]) {
                out.push(Retirement {
                    old,
                    new: mem_id_field(result, &["nodeId"]),
                    how: "edited into a successor".into(),
                    receipt,
                    first: first_sentence(v_str(result, &["newContentPreview"]).unwrap_or("")),
                    ..Retirement::default()
                });
            }
        }
        ("memory", Some("demoted")) | ("curate", Some("demote" | "demoted")) => {
            if let Some(old) = mem_id_field(result, &["nodeId", "id"]) {
                out.push(Retirement {
                    old,
                    how: "demoted as wrong or unhelpful".into(),
                    receipt,
                    ..Retirement::default()
                });
            }
        }
        ("suppress", Some("suppress")) | ("curate", Some("suppress" | "suppressed")) => {
            if let Some(old) = mem_id_field(result, &["id", "nodeId"]) {
                out.push(Retirement {
                    old,
                    how: "suppressed".into(),
                    receipt: receipt.clone(),
                    ..Retirement::default()
                });
            }
            for t in result
                .pointer("/cascadeDerivedFrom/targets")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                if v_str(t, &["outcome"]) == Some("suppressed")
                    && let Some(old) = mem_id_field(t, &["id"])
                {
                    out.push(Retirement {
                        old,
                        how: "suppressed with what it was derived from".into(),
                        receipt: receipt.clone(),
                        ..Retirement::default()
                    });
                }
            }
        }
        ("smart_ingest" | "fossilize", _) => {
            let mut links: Vec<&Value> = result
                .get("links")
                .and_then(Value::as_array)
                .map_or_default(|a| a.iter().collect());
            if let Some(rows) = result.get("results").and_then(Value::as_array) {
                for r in rows {
                    if let Some(sub) = r.get("links").and_then(Value::as_array) {
                        links.extend(sub.iter());
                    }
                }
            }
            for l in links {
                if v_str(l, &["edge", "kind"]) == Some("supersedes")
                    && let Some(old) = mem_id_field(l, &["target"])
                {
                    out.push(Retirement {
                        old,
                        new: mem_id_field(l, &["source"]),
                        how: "superseded by a newer memory".into(),
                        receipt: v_str(l, &["receiptId"]).map(str::to_string),
                        ..Retirement::default()
                    });
                }
            }
            if let Some(sup_ids) = result.get("superseded_ids").and_then(Value::as_array) {
                let new_id = mem_id_field(result, &["nodeId"]);
                let preview = first_sentence(
                    v_str(result, &["contentPreview", "newContentPreview"]).unwrap_or(""),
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
    let global = match try_global_for(storage) {
        Ok(g) => g,
        Err(err) => {
            tracing::warn!(error = %err, "reflex state unavailable");
            return;
        }
    };
    let Ok(mut g) = global.lock() else {
        return;
    };
    let (session, agent) = call
        .filter(|c| !c.is_empty())
        .and_then(|c| find_call_snapshot(&g, conn, c))
        .unwrap_or_else(|| {
            let cs = conn
                .lock()
                .ok()
                .and_then(|c| c.session.clone())
                .unwrap_or_default();
            let fallback_agent = if call.is_some_and(|c| !c.is_empty()) {
                "__unknown__".to_string()
            } else {
                String::new()
            };
            (cs, fallback_agent)
        });
    let ts = now_rfc3339_secs();
    let manifests: BTreeMap<String, BTreeSet<String>> = g
        .sessions
        .iter()
        .flat_map(|(sid, sess)| {
            sess.contexts.iter().map(move |(aid, ctx)| {
                (
                    format!("{sid}:{aid}"),
                    ctx.held.iter().map(|(id, _)| id.clone()).collect(),
                )
            })
        })
        .collect();
    let mut retired_ids = Vec::with_capacity(found.len());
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
            let notice = match r.new.as_deref() {
                Some(new_id) => format!(
                    "Vestige Reflex: correction ripple invalidated {} -> replaced by {}. Recall {} before relying on {}.",
                    r.old, new_id, new_id, r.old
                ),
                None => format!(
                    "Vestige Reflex: correction ripple retired {}. Do not rely on it.",
                    r.old
                ),
            };
            for target in &ripple {
                let target_sid = target.split_once(':').map_or(target.as_str(), |(s, _)| s);
                if target_sid == session {
                    continue;
                }
                if let Some(sess) = g.sessions.get_mut(target_sid)
                    && !sess.notes.iter().any(|n| n == &notice)
                    && sess.notes.len() < 32
                {
                    sess.notes.push(notice.clone());
                }
            }
        }
        retired_ids.push(r.old.clone());
        g.p.retired.push(r);
    }
    cap_vec_tail(&mut g.p.retired, RETIRED_KEEP);
    g.dirty = true;
    drop(g);
    for id in retired_ids {
        crate::circuit_index::mark_zset_delta(storage.as_ref(), &id, -1);
    }
}

pub(super) fn lines(
    retired: &[Retirement],
    session: &str,
    agent: &str,
    ctx: &Context,
) -> Vec<(String, String)> {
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
            line.push_str(if r.new.is_some() {
                " Read the new one before acting on the old."
            } else {
                " Do not act on it as current."
            });
            (line, r.old.clone())
        })
        .collect()
}
