//! GhostLink: the causal proof engine's composition surface.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::Utc;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::Mutex;

use super::composed_graph::OUTCOME_TYPES;
use crate::cognitive::CognitiveEngine;
use crate::strata_memory::ghostlink::{self as engine, HardenSeed, Lens, ProposeRequest};
use vestige_core::Storage;

#[path = "ghostlink/dispatch.rs"]
mod dispatch;
#[path = "ghostlink/heal.rs"]
mod heal;
#[path = "ghostlink/laws.rs"]
mod laws;
#[path = "ghostlink/reanchor.rs"]
mod reanchor;
pub use dispatch::*;
use heal::{heal_github, heal_poc};
pub use laws::*;
use reanchor::{
    execute_reanchor_node, limit_arg, normalize_card_text, parse_evidence_ext, propose_request,
    scope_arg, str_arg,
};

pub const MODES: &[&str] = &[
    "propose", "open", "bounty", "weave", "map", "inspect", "explore", "predict", "harden", "heal",
    "reanchor",
];
pub const VIEWS: &[&str] = &["recent", "get", "memory", "neighbors"];
pub const KINDS: &[&str] = &["chain", "associations", "bridges"];
pub const LENSES: &[&str] = &["bridge", "divergent"];
pub const LAWS_FILE: &str = "ghostlink-laws.json";

pub fn schema() -> Value {
    let s_prop = |desc: &str| json!({ "type": "string", "description": desc });
    let s_max =
        |max: usize, desc: &str| json!({ "type": "string", "maxLength": max, "description": desc });
    let evidence_item = json!({
        "type": "object",
        "properties": {
            "url": { "type": "string" },
            "sha256": { "type": "string" },
            "retrievedAt": { "type": "string" },
            "note": { "type": "string", "maxLength": 8192 },
            "spanSha256": s_prop("sha256 of the byte span inside the fetched page. Vestige does not compute it."),
            "spanStart": { "type": "integer", "minimum": 0 },
            "spanEnd": { "type": "integer", "minimum": 1 }
        },
        "required": ["url", "sha256", "retrievedAt"]
    });
    let mut properties = serde_json::Map::new();
    for (k, v) in [
        (
            "mode",
            json!({
                "type": "string",
                "enum": MODES,
                "description": "propose: never-composed pairs with proofs (lens bridge|divergent). open: seal a hypothesis card before the test (write); the pair stays proposed. bounty: lanes from woven outcomes. weave: record a composition outcome (write); pass hypothesis_id to close a sealed card. map: recorded subgraph. inspect: woven compositions (view). explore: typed paths (kind). predict: memories anchored to an exact file path (context.current_file), ordered by FSRS retention. harden: seed invariant laws (write). heal: weave verdicts from recorded events (write)."
            }),
        ),
        (
            "lens",
            json!({
                "type": "string",
                "enum": LENSES,
                "default": "bridge",
                "description": "[propose] 'bridge' (default): pairs within 3 recorded touched/derived_from/closed_by hops. 'divergent': pairs no recorded edge joins, scored min(Path_min,7) x typed divergence; cold pairs are forced juxtapositions. [weave] lens the pair came from."
            }),
        ),
        (
            "cursor",
            s_prop(
                "[propose divergent] nextCursor from the previous page (same log head and filter).",
            ),
        ),
        (
            "view",
            json!({ "type": "string", "enum": VIEWS, "description": "[inspect] Which composition view to read." }),
        ),
        (
            "kind",
            json!({ "type": "string", "enum": KINDS, "description": "[explore] Which recorded-path read to run." }),
        ),
        (
            "from",
            s_prop("[explore] Source memory ID (center_id is accepted as an alias)."),
        ),
        ("to", s_prop("[explore:chain/bridges] Target memory ID.")),
        (
            "context",
            json!({ "type": "object", "description": "[predict] current_file (exact path), codebase. current_topics is free text and is refused on Strata." }),
        ),
        (
            "center_id",
            s_prop("[map] Exact center node id. [explore] Alias for from."),
        ),
        (
            "query",
            s_prop(
                "[map] Legacy SQLite only: pick the center by search. Refused on Strata (similarity_disabled).",
            ),
        ),
        (
            "depth",
            json!({ "type": "integer", "minimum": 1, "maximum": 3, "description": "[map] Traversal depth (1-3, default 2)." }),
        ),
        (
            "max_nodes",
            json!({ "type": "integer", "description": "[map] Max nodes (default 50, capped 200)." }),
        ),
        ("first_id", s_prop("[open/weave] One memory of the pair.")),
        (
            "second_id",
            s_prop("[open/weave] The other memory of the pair."),
        ),
        (
            "event_id",
            s_prop(
                "[inspect:get] Composition record id. [weave] Legacy SQLite composition event id.",
            ),
        ),
        ("memory_id", s_prop("[inspect:memory/neighbors] Memory id.")),
        (
            "tags",
            json!({ "type": "array", "items": { "type": "string" }, "description": "[propose/bounty] Exact tags; both members must carry one." }),
        ),
        (
            "outcome_type",
            json!({
                "type": "string",
                "enum": OUTCOME_TYPES,
                "description": "[weave] Outcome to record. Refused on open: the tool that ran the discriminator writes this, not the card."
            }),
        ),
        (
            "hypothesis_id",
            s_prop(
                "[weave] Sealed hypothesis to close. The pair must be the one open recorded, and a hypothesis closes once.",
            ),
        ),
        (
            "claim",
            s_max(
                400,
                "[open] One sentence that becomes false if either memory is removed.",
            ),
        ),
        (
            "bridge",
            s_max(
                400,
                "[open] The mechanism the proof path does not already name.",
            ),
        ),
        (
            "discriminator",
            s_max(
                400,
                "[open] The test, query, or model family that decides the card.",
            ),
        ),
        (
            "predict_if_true",
            s_max(
                400,
                "[open] What the discriminator shows if the claim holds. Committed before the tool runs.",
            ),
        ),
        (
            "predict_if_false",
            s_max(
                400,
                "[open] What the discriminator shows if the claim fails. Committed before the tool runs.",
            ),
        ),
        (
            "scope",
            json!({ "type": "string", "default": "user", "description": "[propose/bounty] Exact project namespace." }),
        ),
        (
            "includeCrossScope",
            json!({ "type": "boolean", "default": false, "description": "[propose/bounty] Consider every namespace." }),
        ),
        (
            "limit",
            json!({ "type": "integer", "description": "Max results (per-mode defaults, clamped).", "minimum": 1, "maximum": 100 }),
        ),
        (
            "max_per_memory",
            json!({ "type": "integer", "minimum": 1, "default": 1, "description": "[propose/bounty] Most pairs one memory may take on a page, so a single memory cannot fill it." }),
        ),
        (
            "evidence",
            json!({
                "type": "array",
                "maxItems": 8,
                "description": "[weave] External findings: url, sha256 of the fetched content, retrievedAt (RFC 3339), optional note and byte span. Tagged evidence:<sha256>. Vestige never fetches the URL.",
                "items": evidence_item
            }),
        ),
        (
            "source",
            json!({ "type": "string", "enum": ["poc", "github"], "description": "[heal] Event source to weave verdicts from ('poc' or 'github')." }),
        ),
        (
            "repoPath",
            s_prop("[heal:poc] Target repository directory."),
        ),
        (
            "testCommand",
            s_prop("[heal:poc] Optional gated test command."),
        ),
        (
            "evidenceUrl",
            s_prop("[heal:poc] HTTPS URL tracked by the lead."),
        ),
        (
            "issueUrl",
            s_prop("[heal:github] Linked GitHub issue or pull request URL."),
        ),
        ("firstId", s_prop("[heal:github] Alias for first_id.")),
        ("secondId", s_prop("[heal:github] Alias for second_id.")),
    ] {
        properties.insert(k.to_string(), v);
    }
    json!({ "type": "object", "properties": properties, "required": ["mode"] })
}

fn check_mode_fields(mode: &str, args: &Value) -> Result<(), String> {
    if !matches!(mode, "propose" | "bounty" | "heal" | "reanchor")
        && (args.get("scope").is_some() || args.get("includeCrossScope").is_some())
    {
        return Err(
            "scope and includeCrossScope apply only to modes propose, bounty, and reanchor".into(),
        );
    }
    if !matches!(mode, "propose" | "weave" | "open") && args.get("lens").is_some() {
        return Err("lens applies only to modes propose, open, and weave".into());
    }
    if mode == "open" && args.get("outcome_type").is_some() {
        return Err(
            "open seals a card before the test; outcome_type belongs to weave, after the discriminator runs".into(),
        );
    }
    if mode != "propose" && args.get("cursor").is_some() {
        return Err("cursor applies only to mode propose with lens 'divergent'".into());
    }
    if !matches!(mode, "propose" | "bounty" | "heal") && args.get("max_per_memory").is_some() {
        return Err("max_per_memory applies only to modes propose and bounty".into());
    }
    Ok(())
}

fn sub_selector(mode: &str, args: &Value) -> Result<String, String> {
    let (key, allowed) = if mode == "inspect" {
        ("view", VIEWS)
    } else {
        ("kind", KINDS)
    };
    let sub = args
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("Missing '{key}' for mode '{mode}'."))?;
    if !allowed.contains(&sub) {
        return Err(format!(
            "Invalid {key} '{sub}' for mode '{mode}'. Allowed: {}.",
            allowed.join(", ")
        ));
    }
    Ok(sub.to_string())
}

pub async fn execute(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
) -> Result<Value, String> {
    let args = args.unwrap_or_else(|| json!({}));
    let mode = args
        .get("mode")
        .and_then(Value::as_str)
        .ok_or("Missing 'mode'. Use propose|open|bounty|weave|map|inspect|explore|predict|harden.")?
        .to_string();
    if !MODES.contains(&mode.as_str()) {
        return Err(format!(
            "Unknown mode '{mode}'. Use propose|open|bounty|weave|map|inspect|explore|predict|harden."
        ));
    }
    check_mode_fields(&mode, &args)?;
    if crate::strata_memory::is_strata_backend(storage.as_ref()) {
        return execute_strata(storage, &mode, &args).await;
    }
    execute_legacy(storage, cognitive, &mode, args).await
}
