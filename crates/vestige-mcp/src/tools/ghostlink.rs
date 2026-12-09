//! GhostLink: the causal proof engine's composition surface.
//!
//! The ghost is the never-composed: a pairing the recorded graph already
//! implies (or forces) that nobody has summoned. Modes:
//!
//! * `propose` — never-composed pairs. `lens='bridge'` (default): pairs
//!   within 3 undirected hops over recorded touched / derived_from /
//!   closed_by edges. `lens='divergent'`: pairs joined by no recorded edge,
//!   scored `min(Path_min, 7) x typed divergence`, with forced
//!   juxtapositions for memories that have no typed profile. Every
//!   candidate carries its proof.
//! * `bounty` — lanes from woven compositions by exact outcome type, plus
//!   the bridge lens as the never-composed lane.
//! * `open` — seal a hypothesis before any test (a write). The card is a
//!   claim, the mechanism the path does not already name, a discriminator,
//!   and both predictions. No admitting edge is written, so the pair stays
//!   in both lenses. The outcome enum is not accepted here.
//! * `weave` — record a composition outcome (a write): on a Strata log a
//!   composition record plus `derived_from` edges to both memories, each
//!   with a receipt; on a legacy SQLite store an outcome on `event_id`.
//! * `map` — recorded subgraph around an exact center for visualization.
//! * `inspect` — `view` recent / get / memory / neighbors over woven
//!   compositions.
//! * `explore` — `kind` chain / associations / bridges over recorded
//!   typed edges.
//! * `predict` — context-ahead memories; on Strata only from exact handles
//!   (`current_file` code anchors). Free-text topics are refused.
//! * `harden` — seed invariant bug-class laws (a write), idempotent by law id.
//! * `heal` — self-heal: weave verdicts automatically from recorded events
//!   (a PoC suite run, GitHub triage/merge/duplicate state), so later
//!   rankings weigh them without a human typing an outcome.
//!
//! Binding principle: ZERO vector / strings / RAG. Nothing here admits,
//! ranks, pairs or explains through embeddings, text-vector cosine,
//! BM25/FTS, keyword or shared-term overlap, tag-name overlap, or free-text
//! retrieval. `graph` stays a hidden, deprecated alias of this tool.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::Mutex;

use super::composed_graph::OUTCOME_TYPES;
use crate::cognitive::CognitiveEngine;
use crate::strata_memory::ghostlink::{self as engine, HardenSeed, Lens, ProposeRequest};
use vestige_core::Storage;

/// Every GhostLink mode, in schema order.
// hardcode-scan: protocol (tool mode names)
pub const MODES: &[&str] = &[
    "propose", "open", "bounty", "weave", "map", "inspect", "explore", "predict", "harden", "heal",
];
/// `inspect` views.
pub const VIEWS: &[&str] = &["recent", "get", "memory", "neighbors"];
/// `explore` kinds.
pub const KINDS: &[&str] = &["chain", "associations", "bridges"];
/// `propose` lenses.
pub const LENSES: &[&str] = &["bridge", "divergent"];
/// Law file name, read from the data dir, then `~/.vestige/`.
pub const LAWS_FILE: &str = "ghostlink-laws.json";

/// GhostLink tool schema. Built in pieces: one `json!` of the whole
/// surface exceeds the macro recursion limit.
pub fn schema() -> Value {
    let evidence_item = json!({
        "type": "object",
        "properties": {
            "url": { "type": "string" },
            "sha256": { "type": "string" },
            "retrievedAt": { "type": "string" },
            "note": { "type": "string", "maxLength": 500 },
            "spanSha256": { "type": "string", "description": "sha256 of the byte span inside the fetched page. Vestige does not compute it." },
            "spanStart": { "type": "integer", "minimum": 0 },
            "spanEnd": { "type": "integer", "minimum": 1 }
        },
        "required": ["url", "sha256", "retrievedAt"]
    });
    let mut properties = json!({
        "mode": {
            "type": "string",
            "enum": MODES,
            "description": "propose: never-composed pairs with proofs (lens bridge|divergent). open: seal a hypothesis card before the test (write); the pair stays proposed. bounty: lanes from woven outcomes. weave: record a composition outcome (write); pass hypothesis_id to close a sealed card. map: recorded subgraph. inspect: woven compositions (view). explore: typed paths (kind). predict: memories anchored to an exact file path (context.current_file), ordered by FSRS retention. harden: seed invariant laws (write). heal: weave verdicts from recorded events (write)."
        },
        "lens": {
            "type": "string",
            "enum": LENSES,
            "default": "bridge",
            "description": "[propose] 'bridge' (default): pairs within 3 recorded touched/derived_from/closed_by hops. 'divergent': pairs no recorded edge joins, scored min(Path_min,7) x typed divergence; cold pairs are forced juxtapositions. [weave] lens the pair came from."
        },
        "cursor": { "type": "string", "description": "[propose divergent] nextCursor from the previous page (same log head and filter)." },
        "view": { "type": "string", "enum": VIEWS, "description": "[inspect] Which composition view to read." },
        "kind": { "type": "string", "enum": KINDS, "description": "[explore] Which recorded-path read to run." },
        "from": { "type": "string", "description": "[explore] Source memory ID (center_id is accepted as an alias)." },
        "to": { "type": "string", "description": "[explore:chain/bridges] Target memory ID." },
        "context": { "type": "object", "description": "[predict] current_file (exact path), codebase. current_topics is free text and is refused on Strata." },
        "center_id": { "type": "string", "description": "[map] Exact center node id. [explore] Alias for from." },
        "query": { "type": "string", "description": "[map] Legacy SQLite only: pick the center by search. Refused on Strata (similarity_disabled)." },
        "depth": { "type": "integer", "minimum": 1, "maximum": 3, "description": "[map] Traversal depth (1-3, default 2)." },
        "max_nodes": { "type": "integer", "description": "[map] Max nodes (default 50, capped 200)." },
        "first_id": { "type": "string", "description": "[open/weave] One memory of the pair." },
        "second_id": { "type": "string", "description": "[open/weave] The other memory of the pair." },
        "event_id": { "type": "string", "description": "[inspect:get] Composition record id. [weave] Legacy SQLite composition event id." },
        "memory_id": { "type": "string", "description": "[inspect:memory/neighbors] Memory id." },
        "tags": { "type": "array", "items": { "type": "string" }, "description": "[propose/bounty] Exact tags; both members must carry one." },
        "outcome_type": {
            "type": "string",
            "enum": OUTCOME_TYPES,
            "description": "[weave] Outcome to record. Refused on open: the tool that ran the discriminator writes this, not the card."
        },
        "hypothesis_id": { "type": "string", "description": "[weave] Sealed hypothesis to close. The pair must be the one open recorded, and a hypothesis closes once." },
        "claim": { "type": "string", "maxLength": 400, "description": "[open] One sentence that becomes false if either memory is removed." },
        "bridge": { "type": "string", "maxLength": 400, "description": "[open] The mechanism the proof path does not already name." },
        "discriminator": { "type": "string", "maxLength": 400, "description": "[open] The test, query, or model family that decides the card." },
        "predict_if_true": { "type": "string", "maxLength": 400, "description": "[open] What the discriminator shows if the claim holds. Committed before the tool runs." },
        "predict_if_false": { "type": "string", "maxLength": 400, "description": "[open] What the discriminator shows if the claim fails. Committed before the tool runs." },
        "scope": { "type": "string", "default": "user", "description": "[propose/bounty] Exact project namespace." },
        "includeCrossScope": { "type": "boolean", "default": false, "description": "[propose/bounty] Consider every namespace." },
        "limit": { "type": "integer", "description": "Max results (per-mode defaults, clamped).", "minimum": 1, "maximum": 100 },
        "max_per_memory": { "type": "integer", "minimum": 1, "default": 1, "description": "[propose/bounty] Most pairs one memory may take on a page, so a single memory cannot fill it." }
    });
    if let Some(obj) = properties.as_object_mut() {
        obj.insert(
            "evidence".to_string(),
            json!({
                "type": "array",
                "maxItems": 8,
                "description": "[weave] External findings: url, sha256 of the fetched content, retrievedAt (RFC 3339), optional note and byte span. Tagged evidence:<sha256>. Vestige never fetches the URL.",
                "items": evidence_item
            }),
        );
        obj.insert(
            "source".to_string(),
            json!({
                "type": "string",
                "enum": ["poc", "github"],
                "description": "[heal] Event source to weave verdicts from ('poc' or 'github')."
            }),
        );
        obj.insert(
            "repoPath".to_string(),
            json!({ "type": "string", "description": "[heal:poc] Target repository directory." }),
        );
        obj.insert(
            "testCommand".to_string(),
            json!({ "type": "string", "description": "[heal:poc] Optional gated test command." }),
        );
        obj.insert(
            "evidenceUrl".to_string(),
            json!({ "type": "string", "description": "[heal:poc] HTTPS URL tracked by the lead." }),
        );
        obj.insert(
            "issueUrl".to_string(),
            json!({ "type": "string", "description": "[heal:github] Linked GitHub issue or pull request URL." }),
        );
        obj.insert(
            "firstId".to_string(),
            json!({ "type": "string", "description": "[heal:github] Alias for first_id." }),
        );
        obj.insert(
            "secondId".to_string(),
            json!({ "type": "string", "description": "[heal:github] Alias for second_id." }),
        );
    }
    json!({
        "type": "object",
        "properties": properties,
        "required": ["mode"]
    })
}

/// The legacy `graph` action a GhostLink call corresponds to, for surfaces
/// keyed by graph action (Strata withholding). `harden` has none.
pub fn graph_action_for(args: Option<&Value>) -> Option<String> {
    let field = |name: &str| args.and_then(|a| a.get(name)).and_then(Value::as_str);
    Some(
        match field("mode")? {
            "propose" => "never_composed",
            "bounty" => "bounty_mode",
            "weave" => "label",
            "map" => "memory_graph",
            "predict" => "predict",
            "inspect" => field("view")?,
            "explore" => field("kind")?,
            _ => return None,
        }
        .to_string(),
    )
}

/// The GhostLink `(mode, view|kind)` for a legacy `graph` action.
pub fn mode_for_graph_action(
    action: &str,
) -> Option<(&'static str, Option<(&'static str, &'static str)>)> {
    Some(match action {
        "never_composed" => ("propose", None),
        "bounty_mode" => ("bounty", None),
        "label" => ("weave", None),
        "memory_graph" => ("map", None),
        "predict" => ("predict", None),
        "recent" => ("inspect", Some(("view", "recent"))),
        "get" => ("inspect", Some(("view", "get"))),
        "memory" => ("inspect", Some(("view", "memory"))),
        "neighbors" => ("inspect", Some(("view", "neighbors"))),
        "chain" => ("explore", Some(("kind", "chain"))),
        "associations" => ("explore", Some(("kind", "associations"))),
        "bridges" => ("explore", Some(("kind", "bridges"))),
        _ => return None,
    })
}

// ----------------------------------------------------------------------
// Invariant laws
// ----------------------------------------------------------------------

/// One invariant bug-class law.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InvariantLaw {
    /// Stable id, e.g. `LAW-REPLAY`. Becomes a tag and the idempotency key.
    pub id: String,
    /// Short name.
    pub name: String,
    /// The law.
    pub law: String,
    /// Words that tend to appear where the law applies. Reading material
    /// only: never used for matching anywhere.
    #[serde(default)]
    pub signals: Vec<String>,
    /// Severity when the invariant is absent.
    #[serde(default = "default_severity")]
    pub severity_if_absent: String,
}

fn default_severity() -> String {
    "Critical".to_string()
}

#[derive(Debug, Deserialize)]
struct LawFile {
    ghostlink_invariant_laws: Vec<InvariantLaw>,
}

/// Where the seeded laws came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LawSource {
    /// A `ghostlink-laws.json` file.
    File(PathBuf),
    /// The six laws built into this binary.
    Embedded,
}

fn law(id: &str, name: &str, text: &str, signals: &[&str]) -> InvariantLaw {
    InvariantLaw {
        id: id.to_string(),
        name: name.to_string(),
        law: text.to_string(),
        signals: signals
            .iter()
            .map(std::string::ToString::to_string)
            .collect(),
        severity_if_absent: default_severity(),
    }
}

/// The six laws distilled from four root-caused bugs across four frameworks
/// (the 2026-09-25 harden set). No keyword signals ship with them: a law is
/// reading material, and signals were never used for matching.
pub fn embedded_laws() -> Vec<InvariantLaw> {
    vec![
        law(
            "LAW-REPLAY",
            "Claim-Before-Execute (Replay Class)",
            "Wherever retries and side-effecting tools co-occur without a claim-before-execute ledger, duplicate execution exists. Fix: durable action ledger keyed on (run_id, operation, normalized_args_hash), claimed BEFORE execution, settled AFTER, returning prior receipt on any retry.",
            &[],
        ),
        law(
            "LAW-EPOCH",
            "Attempt Epoch + Fencing Token",
            "Wherever a supervisor re-dispatches work from a checkpoint, the task identity must include an attempt epoch. Without it, a duplicate is byte-identical to the original and storage cannot distinguish them. Heartbeat must be bidirectional: the worker must be able to learn it lost the lease.",
            &[],
        ),
        law(
            "LAW-ANCHOR",
            "Ground-Truth State Anchor",
            "Any state the agent believes (cwd, balance, nonce, context) must be re-verified against ground truth before destructive operations. Belief stored in conversational transcript is lossy: compaction/restart loses it.",
            &[],
        ),
        law(
            "LAW-SUPERSEDE",
            "Supersession + Validity Windows",
            "Wherever new facts are added without marking old contradicting facts as superseded, the context becomes contradictory. Fix: every write must emit ADD/UPDATE/DELETE/NONE events; every stored fact carries validFrom/validUntil; superseded facts are demoted and excluded from recall.",
            &[],
        ),
        law(
            "LAW-RECEIPT",
            "Success Receipts Bound to Verified Outcomes",
            "Every success signal must be a receipt bound to a verified outcome, not a status flag. An index that reports success but has unembedded chunks is a green-badge failure. Fix: coverage watermarks and verify-anchors.",
            &[],
        ),
        law(
            "LAW-SETTLE",
            "Settlement Identity Uniqueness",
            "Wherever multiple flows can produce the same settlement (mint, redeem, claim, distribution), each settlement must carry a unique identity that prevents duplicates.",
            &[],
        ),
    ]
}

fn validate_laws(laws: &[InvariantLaw]) -> Result<(), String> {
    if laws.is_empty() {
        return Err("ghostlink_invariant_laws is empty".into());
    }
    let mut seen = std::collections::HashSet::new();
    for law in laws {
        let id = law.id.trim();
        if id.is_empty()
            || id.len() > 64
            || !id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(format!(
                "law id '{}' must be 1-64 ASCII letters, digits, '-' or '_'",
                law.id
            ));
        }
        if !seen.insert(id.to_string()) {
            return Err(format!("law id '{id}' appears twice"));
        }
        if law.name.trim().is_empty() || law.law.trim().is_empty() {
            return Err(format!("law '{id}' needs a non-empty name and law"));
        }
        if law.severity_if_absent.trim().is_empty() {
            return Err(format!("law '{id}' has an empty severity_if_absent"));
        }
    }
    Ok(())
}

/// Parse and validate one laws file.
pub fn parse_laws_file(path: &Path) -> Result<Vec<InvariantLaw>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|err| format!("ghostlink harden: cannot read {}: {err}", path.display()))?;
    let file: LawFile = serde_json::from_str(&text)
        .map_err(|err| format!("ghostlink harden: {} is malformed: {err}", path.display()))?;
    validate_laws(&file.ghostlink_invariant_laws)
        .map_err(|err| format!("ghostlink harden: {} is malformed: {err}", path.display()))?;
    Ok(file.ghostlink_invariant_laws)
}

/// `<data_dir>/ghostlink-laws.json`, else `<home>/.vestige/ghostlink-laws.json`,
/// else the embedded six. A file that exists but does not parse is an error
/// naming that file; it never falls through to a quieter source.
pub fn load_laws(
    data_dir: &Path,
    home: Option<&Path>,
) -> Result<(Vec<InvariantLaw>, LawSource), String> {
    let candidates = std::iter::once(data_dir.join(LAWS_FILE))
        .chain(home.map(|home| home.join(".vestige").join(LAWS_FILE)));
    for path in candidates {
        if path.is_file() {
            let laws = parse_laws_file(&path)?;
            return Ok((laws, LawSource::File(path)));
        }
    }
    Ok((embedded_laws(), LawSource::Embedded))
}

fn home_dir() -> Option<PathBuf> {
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(home));
    }
    directories::BaseDirs::new().map(|dirs| dirs.home_dir().to_path_buf())
}

/// The memory a law becomes: its name, text, severity and signals as plain
/// reading material, tagged by exact identity.
pub fn seed_for(law: &InvariantLaw) -> HardenSeed {
    let id = law.id.trim().to_string();
    let signals = if law.signals.is_empty() {
        "none listed".to_string()
    } else {
        law.signals.join(", ")
    };
    HardenSeed {
        content: format!(
            "INVARIANT LAW [{id}]: {}\n{}\nSeverity if absent: {}\nSignals (reading material only, never used for matching): {signals}",
            law.name.trim(),
            law.law.trim(),
            law.severity_if_absent.trim(),
        ),
        tags: vec![
            "ghostlink".to_string(),
            "pattern-neuron".to_string(),
            "invariant-law".to_string(),
            id.clone(),
        ],
        law_id: id,
        name: law.name.trim().to_string(),
    }
}

/// Harden over the `Storage` trait (the legacy SQLite path). Same
/// idempotency key and counts as the Strata path.
fn harden_via_storage(storage: &Arc<Storage>, seeds: &[HardenSeed]) -> Result<Vec<Value>, String> {
    let mut present: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut offset = 0;
    loop {
        let page = storage
            .get_all_nodes(500, offset)
            .map_err(|err| err.to_string())?;
        if page.is_empty() {
            break;
        }
        for node in &page {
            if let Some(source) = &node.source
                && source.starts_with(engine::HARDEN_SOURCE_PREFIX)
                && node.suppression_count == 0
            {
                present
                    .entry(source.clone())
                    .or_insert_with(|| node.id.clone());
            }
        }
        offset += i32::try_from(page.len()).unwrap_or(i32::MAX);
    }
    let mut out = Vec::new();
    for seed in seeds {
        let source = format!("{}{}", engine::HARDEN_SOURCE_PREFIX, seed.law_id);
        if let Some(id) = present.get(&source) {
            out.push(json!({
                "lawId": seed.law_id, "name": seed.name,
                "decision": "already_present", "id": id,
            }));
            continue;
        }
        let written = storage.ingest(vestige_core::IngestInput {
            content: seed.content.clone(),
            node_type: "pattern".to_string(),
            source: Some(source),
            tags: seed.tags.clone(),
            ..Default::default()
        });
        out.push(match written {
            Ok(node) => json!({
                "lawId": seed.law_id, "name": seed.name, "decision": "seeded", "id": node.id,
                "receiptId": storage.get_receipt(&node.id).ok().flatten().map(|r| r.receipt_id),
            }),
            Err(err) => json!({
                "lawId": seed.law_id, "name": seed.name,
                "decision": "failed", "error": err.to_string(),
            }),
        });
    }
    Ok(out)
}

#[allow(clippy::unused_async, reason = "async tool dispatch signature")]
async fn harden(storage: &Arc<Storage>, strata: bool) -> Result<Value, String> {
    let (laws, source) = load_laws(storage.data_dir(), home_dir().as_deref())?;
    let seeds: Vec<HardenSeed> = laws.iter().map(seed_for).collect();
    let results = if strata {
        engine::harden(storage.as_ref(), &seeds)?
    } else {
        harden_via_storage(storage, &seeds)?
    };
    let count = |decision: &str| {
        results
            .iter()
            .filter(|r| r["decision"] == json!(decision))
            .count()
    };
    let (seeded, present, failed) = (count("seeded"), count("already_present"), count("failed"));
    let source = match source {
        LawSource::File(path) => json!({ "kind": "file", "path": path.display().to_string() }),
        LawSource::Embedded => json!({ "kind": "embedded", "path": Value::Null }),
    };
    Ok(json!({
        "mode": "harden",
        "lawsSource": source,
        "laws": seeds.len(),
        "seeded": seeded,
        "already_present": present,
        "failed": failed,
        "results": results,
        "note": "Each law is a pattern memory tagged ghostlink, pattern-neuron, invariant-law and its id. Its signals are reading material: nothing matches on them. Re-running harden is idempotent by law id.",
    }))
}

// ----------------------------------------------------------------------
// Self-heal: verdicts recorded from events, not from a human typing
// ----------------------------------------------------------------------

/// One run of the self-heal pass.
///
/// `source=poc` — prove before ranking. Pulls the top bounty leads, runs the
/// target repo's Foundry or Hardhat suite once, and weaves the verdict onto
/// each lead: exit 0 weaves `submitted` (the repro runs), a clean test
/// failure weaves `dead_end` (no repro), anything that could not execute
/// weaves `needs_poc`. The suite output is saved under
/// `~/Downloads/vestige-heal-runs/` and its sha256 rides the weave as
/// evidence, so the test is attached to the lead. Woven outcomes feed
/// `outcome_score_adjustment`, which lifts reproduced leads in every later
/// propose and bounty ranking.
///
/// `source=github` — automatic verdicts from recorded repository state.
/// Fetches the linked issue or pull request through `gh` and maps recorded
/// facts only: closed as duplicate weaves `duplicate_risk`, closed with the
/// linked pull request merged weaves `accepted`, closed without a merge
/// weaves `rejected`, and a triage reply (comment by an OWNER, MEMBER or
/// COLLABORATOR) on an open issue weaves `needs_poc`. No reply text is read
/// for meaning: the author association and merge state are the facts.
fn heal(storage: &Arc<Storage>, args: &Value) -> Result<Value, String> {
    let source = str_arg(args, "source").ok_or("heal requires source: 'poc' or 'github'")?;
    match source {
        "poc" => heal_poc(storage, args),
        "github" => heal_github(storage, args),
        other => Err(format!(
            "unknown heal source '{other}'; use 'poc' or 'github'"
        )),
    }
}

/// One `gh api` call, JSON-parsed. Fetching is gather's job; ghostlink heal
/// only reads recorded repository state through the authenticated CLI.
fn gh_json(args: &[&str]) -> Result<Value, String> {
    let out = std::process::Command::new("gh")
        .args(args)
        .output()
        .map_err(|e| format!("gh is not runnable: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "gh {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("gh {} returned invalid JSON: {e}", args.join(" ")))
}

/// Runs one command in `dir`, captures combined output, and returns
/// (exit code as classification, output bytes). Classification: 0 = ran and
/// passed, 1 = ran and failed, 2 = could not run.
fn run_suite(repo_path: &Path, command: Option<&str>) -> ((u8, Vec<u8>), String) {
    // hardcode-scan: protocol — closed-class test runner binaries permitted in ghostlink heal
    const ALLOWED_TEST_RUNNERS: &[&str] = &[
        "forge", "npx", "cargo", "npm", "pnpm", "yarn", "pytest", "go",
    ];
    let (program, run_args): (String, Vec<String>) = match command {
        Some(explicit) => {
            if explicit.chars().any(|c| {
                matches!(
                    c,
                    '"' | '\'' | '`' | '$' | ';' | '|' | '&' | '<' | '>' | '\\' | '\n' | '\r'
                )
            }) {
                return (
                    (
                        2,
                        b"testCommand cannot contain shell quotes or metacharacters".to_vec(),
                    ),
                    String::new(),
                );
            }
            let mut words = explicit.split_whitespace().map(str::to_string);
            let program = words.next().unwrap_or_default();
            if program.is_empty() {
                return ((2, b"testCommand cannot be empty".to_vec()), String::new());
            }
            if program.contains('/') || program.contains('\\') || program.starts_with('.') {
                return (
                    (
                        2,
                        b"testCommand program must be a bare executable name".to_vec(),
                    ),
                    String::new(),
                );
            }
            let prog_base = program.to_ascii_lowercase();
            let prog_base = prog_base
                .strip_suffix(".exe")
                .or_else(|| prog_base.strip_suffix(".cmd"))
                .unwrap_or(&prog_base);
            if !ALLOWED_TEST_RUNNERS.contains(&prog_base) {
                return (
                    (
                        2,
                        format!(
                            "testCommand program '{program}' is not in allowed test runners ({})",
                            ALLOWED_TEST_RUNNERS.join(", ")
                        )
                        .into_bytes(),
                    ),
                    String::new(),
                );
            }
            (program, words.collect())
        }
        None => {
            if repo_path.join("foundry.toml").is_file() {
                ("forge".into(), vec!["test".into()])
            } else if repo_path.join("hardhat.config.js").is_file()
                || repo_path.join("hardhat.config.ts").is_file()
            {
                ("npx".into(), vec!["hardhat".into(), "test".into()])
            } else {
                return (
                    (2, b"no foundry.toml or hardhat config in repoPath".to_vec()),
                    String::new(),
                );
            }
        }
    };
    let cmd_line = if run_args.is_empty() {
        program.clone()
    } else {
        format!("{program} {}", run_args.join(" "))
    };
    let gate_verdict = crate::native_gate::evaluate_gate_request(vestige_core::GuardEvalRequest {
        event: "PreToolUse".into(),
        runtime: "vestige-mcp-ghostlink".into(),
        tool_name: "Bash".into(),
        command: Some(cmd_line.clone()),
        cwd: Some(repo_path.display().to_string()),
        authority: vestige_core::GuardAuthority::Agent,
        ..Default::default()
    });
    if gate_verdict.decision != vestige_core::GuardDecision::Allow {
        let rule = gate_verdict.rule_id.unwrap_or_else(|| "OPERATOR".into());
        return (
            (
                2,
                format!("blocked by Operator gate ({rule}): {}", gate_verdict.reason).into_bytes(),
            ),
            cmd_line,
        );
    }
    let mut cmd_builder = std::process::Command::new(&program);
    cmd_builder
        .args(&run_args)
        .current_dir(repo_path)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd_builder.process_group(0);
    }
    let mut child = match cmd_builder.spawn() {
        Ok(c) => c,
        Err(err) => {
            return (
                (2, format!("could not spawn {program}: {err}").into_bytes()),
                cmd_line,
            );
        }
    };
    let child_pid = child.id();
    let mut out_rx = child.stdout.take();
    let mut err_rx = child.stderr.take();
    let (out_tx, out_done) = std::sync::mpsc::channel();
    let (err_tx, err_done) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = out_rx {
            use std::io::Read;
            let _ = r.take(4 * 1024 * 1024).read_to_end(&mut buf);
        }
        let _ = out_tx.send(buf);
    });
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = err_rx {
            use std::io::Read;
            let _ = r.take(4 * 1024 * 1024).read_to_end(&mut buf);
        }
        let _ = err_tx.send(buf);
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Ok(st),
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    #[cfg(unix)]
                    {
                        let _ = std::process::Command::new("kill")
                            .args(["-9", &format!("-{child_pid}")])
                            .status();
                    }
                    #[cfg(windows)]
                    {
                        let _ = std::process::Command::new("taskkill")
                            .args(["/F", "/T", "/PID", &child_pid.to_string()])
                            .status();
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                    break Err("suite timed out after 120s".to_string());
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Err(e) => break Err(format!("wait failed: {e}")),
        }
    };
    let pipe_wait = std::time::Duration::from_secs(2);
    let mut bytes = out_done.recv_timeout(pipe_wait).unwrap_or_default();
    bytes.extend_from_slice(&err_done.recv_timeout(pipe_wait).unwrap_or_default());
    match status {
        Ok(st) => {
            let code = u8::from(!st.success());
            ((code, bytes), cmd_line)
        }
        Err(msg) => {
            if !bytes.is_empty() {
                bytes.push(b'\n');
            }
            bytes.extend_from_slice(msg.as_bytes());
            ((2, bytes), cmd_line)
        }
    }
}

/// sha256 hex of bytes (the evidence hash the weave record carries).
fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn heal_poc(storage: &Arc<Storage>, args: &Value) -> Result<Value, String> {
    let repo_path = PathBuf::from(
        str_arg(args, "repoPath").ok_or("heal source=poc requires repoPath (the target repo)")?,
    );
    if !repo_path.is_dir() {
        return Err(format!(
            "repoPath {} is not a directory",
            repo_path.display()
        ));
    }
    // Scope is optional: named scope pulls that scope's leads; omit it (or
    // includeCrossScope) to pull leads across every scope. The weave itself
    // always lands in the pair's own scope, so cross-scope proving cannot
    // smuggle a record into the wrong namespace.
    let mut heal_args = args.clone();
    if args.get("scope").is_none()
        && args.get("includeCrossScope").is_none()
        && let Some(obj) = heal_args.as_object_mut()
    {
        obj.insert("includeCrossScope".to_string(), json!(true));
    }
    let scope = scope_arg(&heal_args)?;
    let limit = limit_arg(args, 3);
    let test_command = str_arg(args, "testCommand").map(str::to_string);
    let evidence_url = str_arg(args, "evidenceUrl")
        .ok_or("heal source=poc requires evidenceUrl: the https URL this lead tracks (the issue or the repo)")?
        .to_string();

    // 1. Top leads exactly as bounty sees them.
    let mut request = propose_request(&heal_args)?;
    request.lens = engine::Lens::Bridge;
    request.cursor = None;
    request.scope = scope;
    let bounty_before = engine::bounty(storage.as_ref(), &request)?;

    // Lead pairs: needsPocLanes first (they literally ask for a proof), then
    // neverComposedLanes (fresh leads), then alreadyComposedLanes (re-prove).
    let pair_of = |entry: &Value| -> Option<(String, String)> {
        let first = entry.get("firstId").and_then(Value::as_str)?;
        let second = entry.get("secondId").and_then(Value::as_str)?;
        Some((first.to_string(), second.to_string()))
    };
    let mut leads: Vec<(String, String)> = Vec::new();
    for lane in [
        "needsPocLanes",
        "neverComposedLanes",
        "alreadyComposedLanes",
    ] {
        if let Some(list) = bounty_before.get(lane).and_then(Value::as_array) {
            for entry in list {
                if let Some(pair) = pair_of(entry)
                    && !leads.contains(&pair)
                {
                    leads.push(pair);
                }
            }
        }
    }
    if leads.is_empty() {
        return Err(
            "no bounty leads in this scope to prove: weave a pair first or widen the scope".into(),
        );
    }
    let leads: Vec<_> = leads.into_iter().take(limit).collect();

    // 2. Run the suite once, save redacted log under Vestige's sidecar dir (never ~/Downloads or /tmp).
    let ((classification, output), command_line) = run_suite(&repo_path, test_command.as_deref());
    let runs_dir = storage.sidecar_dir("heal-runs");
    std::fs::create_dir_all(&runs_dir)
        .map_err(|e| format!("could not create {}: {e}", runs_dir.display()))?;
    let now_utc = chrono::Utc::now();
    let stamp = now_utc.format("%Y%m%d-%H%M%S");
    let nanos = now_utc.timestamp_subsec_nanos();
    let log_path = runs_dir.join(format!("poc-{stamp}-{nanos:09}.log"));
    let raw_lossy = String::from_utf8_lossy(&output);
    let redacted_text = crate::tools::precedent::mask_secrets(&raw_lossy);
    let redacted_bytes = redacted_text.into_bytes();
    std::fs::write(&log_path, &redacted_bytes)
        .map_err(|e| format!("could not write {}: {e}", log_path.display()))?;
    let output_sha = sha256_hex(&redacted_bytes);
    let outcome = match classification {
        0 => "submitted",
        1 => "dead_end",
        _ => "needs_poc",
    };

    // 3. Weave the verdict onto each lead, evidence attached.
    let evidence = engine::parse_evidence(Some(&json!([{
        "url": evidence_url,
        "sha256": output_sha,
        "retrievedAt": chrono::Utc::now().to_rfc3339(),
        "note": format!(
            "PoC run `{command_line}` exit={classification} in {}; log: {}",
            repo_path.display(),
            log_path.display()
        ),
    }])))?;
    let mut woven: Vec<Value> = Vec::new();
    for (first, second) in &leads {
        match engine::weave_with_evidence(
            storage.as_ref(),
            first,
            second,
            outcome,
            Some("bridge"),
            &evidence,
        ) {
            Ok(record) => woven.push(json!({
                "firstId": first, "secondId": second,
                "outcome": outcome, "recordId": record.get("recordId").cloned().unwrap_or(Value::Null),
            })),
            Err(err) => woven.push(json!({
                "firstId": first, "secondId": second,
                "outcome": "skipped", "error": err,
            })),
        }
    }

    // 4. Re-rank: the woven outcomes now ride outcome_score_adjustment, so
    // reproduced leads lift in later propose and bounty calls. Return the
    // fresh bounty so the caller sees the new order immediately.
    let bounty_after = engine::bounty(storage.as_ref(), &request)?;

    Ok(json!({
        "mode": "heal",
        "source": "poc",
        "suite": {
            "command": command_line,
            "exit": classification,
            "outcome": outcome,
            "logPath": log_path.display().to_string(),
            "logSha256": output_sha,
        },
        "leadsProven": leads.len(),
        "woven": woven,
        "bountyAfter": bounty_after,
        "note": "exit 0 wove submitted (repro runs); a clean test failure wove dead_end (no repro); a suite that could not run wove needs_poc. The sha256 evidence attaches the test to every lead. Future propose and bounty calls weigh these outcomes."
    }))
}

fn is_valid_github_slug(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 100
        && s != "."
        && s != ".."
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn heal_github(storage: &Arc<Storage>, args: &Value) -> Result<Value, String> {
    let issue_url = str_arg(args, "issueUrl")
        .ok_or("heal source=github requires issueUrl: the linked issue or pull request")?
        .to_string();
    let first_id = str_arg(args, "firstId")
        .or_else(|| str_arg(args, "first_id"))
        .ok_or("heal source=github requires firstId (or first_id): the lead pair to weave the verdict onto")?
        .to_string();
    let second_id = str_arg(args, "secondId")
        .or_else(|| str_arg(args, "second_id"))
        .ok_or("heal source=github requires secondId (or second_id): the lead pair to weave the verdict onto")?
        .to_string();

    let url_no_q = issue_url
        .split(['?', '#'])
        .next()
        .unwrap_or(&issue_url)
        .trim()
        .trim_end_matches('/');
    let parts: Vec<&str> = url_no_q.split('/').collect();
    let (owner, name, number_raw) =
        match parts.as_slice() {
            [.., host, o, n, kind, num]
                if host.eq_ignore_ascii_case("github.com")
                    && (*kind == "issues" || *kind == "pull") =>
            {
                (*o, *n, *num)
            }
            _ => return Err(
                "issueUrl must be a https://github.com/<owner>/<repo>/(issues|pull)/<number> URL"
                    .into(),
            ),
        };
    if !is_valid_github_slug(owner) || !is_valid_github_slug(name) {
        return Err("issueUrl contains an invalid GitHub owner or repository slug".into());
    }
    let number: u64 = number_raw
        .parse()
        .map_err(|_| "issueUrl issue/pull number must be a positive integer".to_string())?;
    let trimmed = url_no_q;
    let issue_json = gh_json(&["api", &format!("repos/{owner}/{name}/issues/{number}")])?;
    let state = issue_json
        .get("state")
        .and_then(Value::as_str)
        .unwrap_or("open")
        .to_string();
    let state_reason = issue_json
        .get("state_reason")
        .and_then(Value::as_str)
        .map(str::to_string);
    let html_url = issue_json
        .get("html_url")
        .and_then(Value::as_str)
        .unwrap_or(&issue_url)
        .to_string();

    // Merged? For a pull, the pulls endpoint carries `merged`; for an issue
    // closed by a PR the timeline carries the cross-reference.
    let mut merged = false;
    let kind_is_pull = trimmed.contains("/pull/");
    if kind_is_pull
        && let Ok(pr) = gh_json(&["api", &format!("repos/{owner}/{name}/pulls/{number}")])
    {
        merged = pr.get("merged").and_then(Value::as_bool).unwrap_or(false);
    }

    // Triage reply: the newest comment on an open issue by an OWNER, MEMBER
    // or COLLABORATOR. The association is a recorded fact; reply text is
    // never read for meaning.
    let mut triaged = false;
    if state == "open"
        && let Ok(comments) = gh_json(&[
            "api",
            &format!("repos/{owner}/{name}/issues/{number}/comments?per_page=20"),
        ])
        && let Some(list) = comments.as_array()
    {
        triaged = list.iter().any(|c| {
            matches!(
                c["author_association"].as_str(),
                Some("OWNER" | "MEMBER" | "COLLABORATOR")
            )
        });
    }

    let (outcome, reason) = if state_reason.as_deref() == Some("duplicate") {
        (
            "duplicate_risk".to_string(),
            "closed as a duplicate".to_string(),
        )
    } else if merged {
        (
            "accepted".to_string(),
            "linked pull request was merged".to_string(),
        )
    } else if state == "closed" {
        (
            "rejected".to_string(),
            "closed without a merged fix".to_string(),
        )
    } else if triaged {
        (
            "needs_poc".to_string(),
            "maintainer triage reply on an open issue".to_string(),
        )
    } else {
        return Err(
            "no recorded state change to weave: the issue is open with no maintainer triage reply"
                .into(),
        );
    };

    let body_bytes = serde_json::to_vec(&issue_json).unwrap_or_default();
    let evidence = engine::parse_evidence(Some(&json!([{
        "url": html_url,
        "sha256": sha256_hex(&body_bytes),
        "retrievedAt": chrono::Utc::now().to_rfc3339(),
        "note": format!("GitHub state: {state}{}; verdict mapped from recorded repository facts", state_reason.as_deref().map_or_default(|r| format!(" ({r})"))),
    }])))?;

    let record = engine::weave_with_evidence(
        storage.as_ref(),
        &first_id,
        &second_id,
        &outcome,
        Some("bridge"),
        &evidence,
    )?;

    Ok(json!({
        "mode": "heal",
        "source": "github",
        "issue": format!("{owner}/{name}#{number}"),
        "state": state,
        "stateReason": state_reason,
        "merged": merged,
        "triaged": triaged,
        "outcome": outcome,
        "reason": reason,
        "record": record,
        "note": "verdict mapped from recorded repository facts only: merge state, close reason and comment author association. Future propose and bounty calls weigh it."
    }))
}

// ----------------------------------------------------------------------
// Dispatch
// ----------------------------------------------------------------------

fn str_arg<'a>(args: &'a Value, name: &str) -> Option<&'a str> {
    args.get(name)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

fn limit_arg(args: &Value, default: usize) -> usize {
    args.get("limit")
        .and_then(Value::as_u64)
        .map_or(default, |limit| limit.clamp(1, 100) as usize)
}

fn tags_arg(args: &Value) -> Vec<String> {
    args.get("tags")
        .and_then(Value::as_array)
        .map_or_default(|tags| {
            tags.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|tag| !tag.is_empty())
                .map(str::to_string)
                .collect()
        })
}

/// Exact scope from `scope` / `includeCrossScope` (default `user`).
fn scope_arg(args: &Value) -> Result<Option<String>, String> {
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
                return Err("scope must not be empty".into());
            }
            Ok(Some(scope.to_string()))
        }
        Some(_) => Err("scope must be a string".into()),
    }
}

/// `max_per_memory` (default [`strata_store::DEFAULT_PER_MEMORY_CAP`]).
fn per_memory_arg(args: &Value) -> Result<usize, String> {
    match args.get("max_per_memory") {
        None | Some(Value::Null) => Ok(strata_store::DEFAULT_PER_MEMORY_CAP),
        Some(value) => match value.as_u64() {
            Some(cap) if cap >= 1 => Ok(usize::try_from(cap).unwrap_or(usize::MAX)),
            _ => Err("max_per_memory must be an integer of at least 1".into()),
        },
    }
}

fn propose_request(args: &Value) -> Result<ProposeRequest, String> {
    Ok(ProposeRequest {
        lens: Lens::parse(args.get("lens").and_then(Value::as_str))?,
        scope: scope_arg(args)?,
        tags: tags_arg(args),
        limit: limit_arg(args, 10),
        cursor: str_arg(args, "cursor").map(str::to_string),
        per_memory: per_memory_arg(args)?,
    })
}

fn check_mode_fields(mode: &str, args: &Value) -> Result<(), String> {
    if !matches!(mode, "propose" | "bounty" | "heal")
        && (args.get("scope").is_some() || args.get("includeCrossScope").is_some())
    {
        return Err("scope and includeCrossScope apply only to modes propose and bounty".into());
    }
    if !matches!(mode, "propose" | "weave" | "open") && args.get("lens").is_some() {
        return Err("lens applies only to modes propose, open, and weave".into());
    }
    if mode == "open" && args.get("outcome_type").is_some() {
        return Err(
            "open seals a card before the test; outcome_type belongs to weave, after the discriminator runs"
                .into(),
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

/// Run one GhostLink call.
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

/// Strata dispatch: every mode answers from recorded structure.
async fn execute_strata(storage: &Arc<Storage>, mode: &str, args: &Value) -> Result<Value, String> {
    match mode {
        "propose" => engine::propose(storage.as_ref(), &propose_request(args)?),
        "open" => {
            let card = engine::HypothesisCard {
                claim: str_arg(args, "claim").unwrap_or("").to_string(),
                bridge: str_arg(args, "bridge").unwrap_or("").to_string(),
                discriminator: str_arg(args, "discriminator").unwrap_or("").to_string(),
                predict_if_true: str_arg(args, "predict_if_true").unwrap_or("").to_string(),
                predict_if_false: str_arg(args, "predict_if_false").unwrap_or("").to_string(),
            };
            let (Some(first), Some(second)) =
                (str_arg(args, "first_id"), str_arg(args, "second_id"))
            else {
                return Err("open needs first_id and second_id".into());
            };
            engine::open(storage.as_ref(), first, second, &card)
        }
        "bounty" => {
            let mut request = propose_request(args)?;
            request.lens = Lens::Bridge;
            request.cursor = None;
            engine::bounty(storage.as_ref(), &request)
        }
        "weave" => {
            let outcome =
                str_arg(args, "outcome_type").ok_or("outcome_type is required for weave")?;
            match (str_arg(args, "first_id"), str_arg(args, "second_id")) {
                (Some(first), Some(second)) => {
                    let evidence = engine::parse_evidence(args.get("evidence"))?;
                    engine::weave_closing(
                        storage.as_ref(),
                        first,
                        second,
                        outcome,
                        args.get("lens").and_then(Value::as_str),
                        &evidence,
                        str_arg(args, "hypothesis_id"),
                    )
                }
                _ => Err("weave on a Strata log takes first_id and second_id (the two composed memories) and outcome_type; event_id names a legacy SQLite composition event".into()),
            }
        }
        "map" => {
            let mut forwarded = args.clone();
            if let Some(object) = forwarded.as_object_mut() {
                object.remove("mode");
            }
            super::graph::execute(storage, Some(forwarded)).await
        }
        "inspect" => {
            let view = sub_selector(mode, args)?;
            engine::inspect(
                storage.as_ref(),
                &view,
                str_arg(args, "event_id"),
                str_arg(args, "memory_id"),
                limit_arg(args, 10),
            )
        }
        "explore" => {
            let kind = sub_selector(mode, args)?;
            // center_id names the same exact handle map takes.
            let from = str_arg(args, "from")
                .or_else(|| str_arg(args, "center_id"))
                .ok_or(
                    "Missing 'from' (or its alias center_id): the exact memory id to explore from",
                )?;
            engine::explore(
                storage.as_ref(),
                &kind,
                from,
                str_arg(args, "to"),
                limit_arg(args, 10),
            )
        }
        "predict" => engine::predict(storage.as_ref(), args.get("context")),
        "harden" => harden(storage, true).await,
        "heal" => {
            let storage_cloned = Arc::clone(storage);
            let args_cloned = args.clone();
            tokio::task::spawn_blocking(move || heal(&storage_cloned, &args_cloned))
                .await
                .map_err(|e| format!("ghostlink heal task failed: {e}"))?
        }
        other => Err(format!("Unknown mode '{other}'.")),
    }
}

/// Legacy SQLite dispatch through the unified graph engine.
async fn execute_legacy(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    mode: &str,
    mut args: Value,
) -> Result<Value, String> {
    let action = match mode {
        "open" => return Err("open is Strata-only: it seals a hypothesis into the log before the test".into()),
        "harden" => return harden(storage, false).await,
        "heal" => return Err("heal is Strata-only: it weaves verdicts onto recorded composition pairs in a Strata log".into()),
        "propose" => {
            if Lens::parse(args.get("lens").and_then(Value::as_str))? == Lens::Divergent {
                return Err("lens 'divergent' needs a Strata log (Vestige 4.0); a legacy SQLite store answers lens 'bridge' only".into());
            }
            "never_composed".to_string()
        }
        "bounty" => "bounty_mode".to_string(),
        "weave" => "label".to_string(),
        "map" => "memory_graph".to_string(),
        "predict" => "predict".to_string(),
        "inspect" | "explore" => sub_selector(mode, &args)?,
        other => return Err(format!("Unknown mode '{other}'.")),
    };
    if let Some(object) = args.as_object_mut() {
        for key in [
            "mode",
            "view",
            "kind",
            "lens",
            "cursor",
            "first_id",
            "second_id",
        ] {
            object.remove(key);
        }
        object.insert("action".into(), Value::String(action));
    }
    super::graph_unified::execute(storage, cognitive, Some(args)).await
}

/// A legacy `graph` / `composed_graph` action on a Strata log: answered by
/// the same engine as the matching GhostLink mode, so the hidden aliases
/// can never disagree with `ghostlink`.
pub async fn execute_graph_action_on_strata(
    storage: &Arc<Storage>,
    action: &str,
    args: Option<Value>,
) -> Result<Value, String> {
    let (mode, sub) = mode_for_graph_action(action).ok_or_else(|| {
        format!(
            "Unknown graph action '{action}'. Use chain|associations|bridges|predict|memory_graph|recent|get|memory|neighbors|never_composed|bounty_mode|label."
        )
    })?;
    let mut args = args.unwrap_or_else(|| json!({}));
    if let Some(object) = args.as_object_mut() {
        object.remove("action");
        object.insert("mode".into(), json!(mode));
        if let Some((key, value)) = sub {
            object.insert(key.into(), json!(value));
        }
    }
    let mut result = execute_strata(storage, mode, &args).await?;
    if let Some(object) = result.as_object_mut() {
        object
            .entry("action".to_string())
            .or_insert_with(|| json!(action));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_lists_the_modes_and_two_lenses() {
        let s = schema();
        let modes: Vec<&str> = s["properties"]["mode"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(
            modes,
            [
                "propose", "open", "bounty", "weave", "map", "inspect", "explore", "predict",
                "harden", "heal"
            ]
        );
        assert_eq!(
            s["properties"]["lens"]["enum"],
            json!(["bridge", "divergent"])
        );
        assert_eq!(s["properties"]["lens"]["default"], json!("bridge"));
        assert!(
            s["properties"].get("data_dir").is_none(),
            "harden reads the store's own data dir"
        );
        for field in [
            "first_id",
            "second_id",
            "cursor",
            "view",
            "kind",
            "outcome_type",
        ] {
            assert!(s["properties"].get(field).is_some(), "{field} missing");
        }
        let doc = include_str!("ghostlink.rs");
        for mode in MODES {
            assert!(
                doc.contains(&format!("//! * `{mode}`")),
                "doc comment misses {mode}"
            );
        }
    }

    #[test]
    fn every_legacy_graph_action_is_reachable_and_maps_back() {
        let legacy = [
            "chain",
            "associations",
            "bridges",
            "predict",
            "memory_graph",
            "recent",
            "get",
            "memory",
            "neighbors",
            "never_composed",
            "bounty_mode",
            "label",
        ];
        for action in legacy {
            let (mode, sub) = mode_for_graph_action(action).expect(action);
            let mut args = json!({ "mode": mode });
            if let Some((key, value)) = sub {
                args[key] = json!(value);
            }
            assert_eq!(
                graph_action_for(Some(&args)).as_deref(),
                Some(action),
                "{action} does not round-trip through mode {mode}"
            );
        }
        assert_eq!(graph_action_for(Some(&json!({"mode": "harden"}))), None);
        assert_eq!(graph_action_for(Some(&json!({"mode": "open"}))), None);
    }

    #[test]
    fn laws_load_from_data_dir_then_home_then_embedded() {
        let data = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();
        let (laws, source) = load_laws(data.path(), Some(home.path())).unwrap();
        assert_eq!(source, LawSource::Embedded);
        assert_eq!(laws.len(), 6);

        std::fs::create_dir_all(home.path().join(".vestige")).unwrap();
        let home_file = home.path().join(".vestige").join(LAWS_FILE);
        std::fs::write(
            &home_file,
            json!({"ghostlink_invariant_laws": [
                {"id": "LAW-HOME", "name": "Home law", "law": "From home.", "signals": ["x"], "severity_if_absent": "High"}
            ], "version": "1", "date": "2026-09-29"})
            .to_string(),
        )
        .unwrap();
        let (laws, source) = load_laws(data.path(), Some(home.path())).unwrap();
        assert_eq!(source, LawSource::File(home_file.clone()));
        assert_eq!(laws[0].id, "LAW-HOME");

        let data_file = data.path().join(LAWS_FILE);
        std::fs::write(
            &data_file,
            json!({"ghostlink_invariant_laws": [
                {"id": "LAW-DATA", "name": "Data law", "law": "From the data dir."}
            ]})
            .to_string(),
        )
        .unwrap();
        let (laws, source) = load_laws(data.path(), Some(home.path())).unwrap();
        assert_eq!(source, LawSource::File(data_file.clone()));
        assert_eq!(laws[0].severity_if_absent, "Critical");

        std::fs::write(&data_file, "{ not json").unwrap();
        let err = load_laws(data.path(), Some(home.path())).unwrap_err();
        assert!(err.contains(&data_file.display().to_string()), "{err}");
        assert!(err.contains("malformed"), "{err}");

        std::fs::write(
            &data_file,
            json!({"ghostlink_invariant_laws": [
                {"id": "A", "name": "a", "law": "a"}, {"id": "A", "name": "b", "law": "b"}
            ]})
            .to_string(),
        )
        .unwrap();
        let err = load_laws(data.path(), Some(home.path())).unwrap_err();
        assert!(err.contains("appears twice"), "{err}");
    }

    #[test]
    fn a_law_seed_is_reading_material_tagged_by_identity() {
        let seed = seed_for(&embedded_laws()[0]);
        assert_eq!(seed.law_id, "LAW-REPLAY");
        assert_eq!(
            seed.tags,
            ["ghostlink", "pattern-neuron", "invariant-law", "LAW-REPLAY"]
        );
        assert!(seed.content.contains("Severity if absent: Critical"));
        assert!(seed.content.contains("never used for matching"));
    }
}
