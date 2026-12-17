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

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InvariantLaw {
    pub id: String,
    pub name: String,
    pub law: String,
    #[serde(default)]
    pub signals: Vec<String>,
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LawSource {
    File(PathBuf),
    Embedded,
}

pub fn embedded_laws() -> Vec<InvariantLaw> {
    [
        (
            "LAW-REPLAY",
            "Claim-Before-Execute (Replay Class)",
            "Wherever retries and side-effecting tools co-occur without a claim-before-execute ledger, duplicate execution exists. Fix: durable action ledger keyed on (run_id, operation, normalized_args_hash), claimed BEFORE execution, settled AFTER, returning prior receipt on any retry.",
        ),
        (
            "LAW-EPOCH",
            "Attempt Epoch + Fencing Token",
            "Wherever a supervisor re-dispatches work from a checkpoint, the task identity must include an attempt epoch. Without it, a duplicate is byte-identical to the original and storage cannot distinguish them. Heartbeat must be bidirectional: the worker must be able to learn it lost the lease.",
        ),
        (
            "LAW-ANCHOR",
            "Ground-Truth State Anchor",
            "Any state the agent believes (cwd, balance, nonce, context) must be re-verified against ground truth before destructive operations. Belief stored in conversational transcript is lossy: compaction/restart loses it.",
        ),
        (
            "LAW-SUPERSEDE",
            "Supersession + Validity Windows",
            "Wherever new facts are added without marking old contradicting facts as superseded, the context becomes contradictory. Fix: every write must emit ADD/UPDATE/DELETE/NONE events; every stored fact carries validFrom/validUntil; superseded facts are demoted and excluded from recall.",
        ),
        (
            "LAW-RECEIPT",
            "Success Receipts Bound to Verified Outcomes",
            "Every success signal must be a receipt bound to a verified outcome, not a status flag. An index that reports success but has unembedded chunks is a green-badge failure. Fix: coverage watermarks and verify-anchors.",
        ),
        (
            "LAW-SETTLE",
            "Settlement Identity Uniqueness",
            "Wherever multiple flows can produce the same settlement (mint, redeem, claim, distribution), each settlement must carry a unique identity that prevents duplicates.",
        ),
    ]
    .into_iter()
    .map(|(id, name, text)| InvariantLaw {
        id: id.to_string(),
        name: name.to_string(),
        law: text.to_string(),
        signals: Vec::new(),
        severity_if_absent: default_severity(),
    })
    .collect()
}

fn validate_laws(laws: &[InvariantLaw]) -> Result<(), String> {
    if laws.is_empty() {
        return Err("ghostlink_invariant_laws is empty".into());
    }
    let mut seen = HashSet::new();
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

pub fn parse_laws_file(path: &Path) -> Result<Vec<InvariantLaw>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|err| format!("ghostlink harden: cannot read {}: {err}", path.display()))?;
    let file: LawFile = serde_json::from_str(&text)
        .map_err(|err| format!("ghostlink harden: {} is malformed: {err}", path.display()))?;
    validate_laws(&file.ghostlink_invariant_laws)
        .map_err(|err| format!("ghostlink harden: {} is malformed: {err}", path.display()))?;
    Ok(file.ghostlink_invariant_laws)
}

pub fn load_laws(
    data_dir: &Path,
    home: Option<&Path>,
) -> Result<(Vec<InvariantLaw>, LawSource), String> {
    for path in std::iter::once(data_dir.join(LAWS_FILE))
        .chain(home.map(|h| h.join(".vestige").join(LAWS_FILE)))
    {
        if path.is_file() {
            return Ok((parse_laws_file(&path)?, LawSource::File(path)));
        }
    }
    Ok((embedded_laws(), LawSource::Embedded))
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| directories::BaseDirs::new().map(|d| d.home_dir().to_path_buf()))
}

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

fn harden_via_storage(storage: &Arc<Storage>, seeds: &[HardenSeed]) -> Result<Vec<Value>, String> {
    let mut present: HashMap<String, String> = HashMap::new();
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
    Ok(seeds
        .iter()
        .map(|seed| {
            let source = format!("{}{}", engine::HARDEN_SOURCE_PREFIX, seed.law_id);
            if let Some(id) = present.get(&source) {
                return json!({
                    "lawId": seed.law_id, "name": seed.name, "decision": "already_present", "id": id,
                });
            }
            match storage.ingest(vestige_core::IngestInput {
                content: seed.content.clone(),
                node_type: "pattern".to_string(),
                source: Some(source),
                tags: seed.tags.clone(),
                ..Default::default()
            }) {
                Ok(node) => json!({
                    "lawId": seed.law_id,
                    "name": seed.name,
                    "decision": "seeded",
                    "id": node.id,
                    "receiptId": storage.get_receipt(&node.id).ok().flatten().map(|r| r.receipt_id),
                }),
                Err(err) => json!({
                    "lawId": seed.law_id,
                    "name": seed.name,
                    "decision": "failed",
                    "error": err.to_string(),
                }),
            }
        })
        .collect())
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
            .filter(|r| r.get("decision").and_then(Value::as_str) == Some(decision))
            .count()
    };
    let source = match source {
        LawSource::File(path) => json!({ "kind": "file", "path": path.display().to_string() }),
        LawSource::Embedded => json!({ "kind": "embedded", "path": Value::Null }),
    };
    Ok(json!({
        "mode": "harden",
        "lawsSource": source,
        "laws": seeds.len(),
        "seeded": count("seeded"),
        "already_present": count("already_present"),
        "failed": count("failed"),
        "results": results,
        "note": "Each law is a pattern memory tagged ghostlink, pattern-neuron, invariant-law and its id. Its signals are reading material: nothing matches on them. Re-running harden is idempotent by law id.",
    }))
}

fn heal(storage: &Arc<Storage>, args: &Value) -> Result<Value, String> {
    match str_arg(args, "source").ok_or("heal requires source: 'poc' or 'github'")? {
        "poc" => heal_poc(storage, args),
        "github" => heal_github(storage, args),
        other => Err(format!(
            "unknown heal source '{other}'; use 'poc' or 'github'"
        )),
    }
}

fn gh_json(args: &[&str]) -> Result<Value, String> {
    let out = Command::new("gh")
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

fn run_suite(repo_path: &Path, command: Option<&str>) -> ((u8, Vec<u8>), String) {
    const ALLOWED_TEST_RUNNERS: &[&str] = &[
        "forge", "npx", "cargo", "npm", "pnpm", "yarn", "pytest", "go",
    ];
    let fail = |msg: &[u8]| ((2u8, msg.to_vec()), String::new());
    let (program, run_args): (String, Vec<String>) = match command {
        Some(explicit) => {
            if explicit.chars().any(|c| {
                matches!(
                    c,
                    '"' | '\'' | '`' | '$' | ';' | '|' | '&' | '<' | '>' | '\\' | '\n' | '\r'
                )
            }) {
                return fail(b"testCommand cannot contain shell quotes or metacharacters");
            }
            let mut words = explicit.split_whitespace().map(str::to_string);
            let program = words.next().unwrap_or_default();
            if program.is_empty() {
                return fail(b"testCommand cannot be empty");
            }
            if program.contains('/') || program.contains('\\') || program.starts_with('.') {
                return fail(b"testCommand program must be a bare executable name");
            }
            let prog_lower = program.to_ascii_lowercase();
            let prog_base = prog_lower
                .strip_suffix(".exe")
                .or_else(|| prog_lower.strip_suffix(".cmd"))
                .unwrap_or(&prog_lower);
            if !ALLOWED_TEST_RUNNERS.contains(&prog_base) {
                return fail(
                    format!(
                        "testCommand program '{program}' is not in allowed test runners ({})",
                        ALLOWED_TEST_RUNNERS.join(", ")
                    )
                    .as_bytes(),
                );
            }
            (program, words.collect())
        }
        None if repo_path.join("foundry.toml").is_file() => ("forge".into(), vec!["test".into()]),
        None if repo_path.join("hardhat.config.js").is_file()
            || repo_path.join("hardhat.config.ts").is_file() =>
        {
            ("npx".into(), vec!["hardhat".into(), "test".into()])
        }
        None => return fail(b"no foundry.toml or hardhat config in repoPath"),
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
    let mut cmd_builder = Command::new(&program);
    cmd_builder
        .args(&run_args)
        .current_dir(repo_path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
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
    let out_done = drain_pipe(child.stdout.take());
    let err_done = drain_pipe(child.stderr.take());
    let deadline = Instant::now() + Duration::from_secs(120);
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Ok(st),
            Ok(None) if Instant::now() >= deadline => {
                #[cfg(unix)]
                {
                    let _ = Command::new("kill")
                        .args(["-9", &format!("-{child_pid}")])
                        .status();
                }
                #[cfg(windows)]
                {
                    let _ = Command::new("taskkill")
                        .args(["/F", "/T", "/PID", &child_pid.to_string()])
                        .status();
                }
                let _ = child.kill();
                let _ = child.wait();
                break Err("suite timed out after 120s".to_string());
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => break Err(format!("wait failed: {e}")),
        }
    };
    let pipe_wait = Duration::from_secs(2);
    let mut bytes = out_done.recv_timeout(pipe_wait).unwrap_or_default();
    bytes.extend_from_slice(&err_done.recv_timeout(pipe_wait).unwrap_or_default());
    match status {
        Ok(st) => ((u8::from(!st.success()), bytes), cmd_line),
        Err(msg) => {
            if !bytes.is_empty() {
                bytes.push(b'\n');
            }
            bytes.extend_from_slice(msg.as_bytes());
            ((2, bytes), cmd_line)
        }
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut out, b| {
            let _ = write!(out, "{b:02x}");
            out
        })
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

    let mut request = propose_request(&heal_args)?;
    request.lens = engine::Lens::Bridge;
    request.cursor = None;
    request.scope = scope;
    let bounty_before = engine::bounty(storage.as_ref(), &request)?;

    let mut leads: Vec<(String, String)> = Vec::new();
    for lane in [
        "needsPocLanes",
        "neverComposedLanes",
        "alreadyComposedLanes",
    ] {
        if let Some(list) = bounty_before.get(lane).and_then(Value::as_array) {
            for entry in list {
                if let (Some(f), Some(s)) = (str_arg(entry, "firstId"), str_arg(entry, "secondId"))
                {
                    let pair = (f.to_string(), s.to_string());
                    if !leads.contains(&pair) {
                        leads.push(pair);
                    }
                }
            }
        }
    }
    if leads.is_empty() {
        return Err(
            "no bounty leads in this scope to prove: weave a pair first or widen the scope".into(),
        );
    }
    leads.truncate(limit);

    let ((classification, output), command_line) = run_suite(&repo_path, test_command.as_deref());
    let runs_dir = storage.sidecar_dir("heal-runs");
    std::fs::create_dir_all(&runs_dir)
        .map_err(|e| format!("could not create {}: {e}", runs_dir.display()))?;
    let now_utc = Utc::now();
    let log_path = runs_dir.join(format!(
        "poc-{}-{:09}.log",
        now_utc.format("%Y%m%d-%H%M%S"),
        now_utc.timestamp_subsec_nanos()
    ));
    let redacted_bytes =
        crate::tools::precedent::mask_secrets(&String::from_utf8_lossy(&output)).into_bytes();
    std::fs::write(&log_path, &redacted_bytes)
        .map_err(|e| format!("could not write {}: {e}", log_path.display()))?;
    let output_sha = sha256_hex(&redacted_bytes);
    let outcome = match classification {
        0 => "submitted",
        1 => "dead_end",
        _ => "needs_poc",
    };

    let evidence = parse_evidence_ext(Some(&json!([{
        "url": evidence_url,
        "sha256": output_sha,
        "retrievedAt": Utc::now().to_rfc3339(),
        "note": format!(
            "PoC run `{command_line}` exit={classification} in {}; log: {}",
            repo_path.display(),
            log_path.display()
        ),
    }])))?;
    let woven: Vec<Value> = leads
        .iter()
        .map(|(first, second)| {
            match engine::weave_with_evidence(
                storage.as_ref(),
                first,
                second,
                outcome,
                Some("bridge"),
                &evidence,
            ) {
                Ok(record) => json!({
                    "firstId": first,
                    "secondId": second,
                    "outcome": outcome,
                    "recordId": record.get("recordId").cloned().unwrap_or(Value::Null),
                }),
                Err(err) => json!({
                    "firstId": first, "secondId": second, "outcome": "skipped", "error": err,
                }),
            }
        })
        .collect();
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
    let (owner, name, kind, number_raw) = match parts.as_slice() {
        [.., host, o, n, kind, num]
            if host.eq_ignore_ascii_case("github.com")
                && (*kind == "issues" || *kind == "pull") =>
        {
            (*o, *n, *kind, *num)
        }
        _ => {
            return Err(
                "issueUrl must be a https://github.com/<owner>/<repo>/(issues|pull)/<number> URL"
                    .into(),
            );
        }
    };
    if !is_valid_github_slug(owner) || !is_valid_github_slug(name) {
        return Err("issueUrl contains an invalid GitHub owner or repository slug".into());
    }
    let number: u64 = number_raw
        .parse()
        .map_err(|_| "issueUrl issue/pull number must be a positive integer".to_string())?;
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

    let merged = kind == "pull"
        && gh_json(&["api", &format!("repos/{owner}/{name}/pulls/{number}")])
            .ok()
            .and_then(|pr| pr.get("merged").and_then(Value::as_bool))
            .unwrap_or(false);

    let triaged = state == "open"
        && gh_json(&[
            "api",
            &format!("repos/{owner}/{name}/issues/{number}/comments?per_page=20"),
        ])
        .ok()
        .and_then(|c| {
            c.as_array().map(|list| {
                list.iter().any(|item| {
                    matches!(
                        item.get("author_association").and_then(Value::as_str),
                        Some("OWNER" | "MEMBER" | "COLLABORATOR")
                    )
                })
            })
        })
        .unwrap_or(false);

    let (outcome, reason) = if state_reason.as_deref() == Some("duplicate") {
        ("duplicate_risk", "closed as a duplicate")
    } else if merged {
        ("accepted", "linked pull request was merged")
    } else if state == "closed" {
        ("rejected", "closed without a merged fix")
    } else if triaged {
        ("needs_poc", "maintainer triage reply on an open issue")
    } else {
        return Err(
            "no recorded state change to weave: the issue is open with no maintainer triage reply"
                .into(),
        );
    };

    let body_bytes = serde_json::to_vec(&issue_json).unwrap_or_default();
    let evidence = parse_evidence_ext(Some(&json!([{
        "url": html_url,
        "sha256": sha256_hex(&body_bytes),
        "retrievedAt": Utc::now().to_rfc3339(),
        "note": format!(
            "GitHub state: {state}{}; verdict mapped from recorded repository facts",
            state_reason.as_deref().map_or_default(|r| format!(" ({r})"))
        ),
    }])))?;
    let record = engine::weave_with_evidence(
        storage.as_ref(),
        &first_id,
        &second_id,
        outcome,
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

fn str_arg<'a>(args: &'a Value, name: &str) -> Option<&'a str> {
    args.get(name)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|v| !v.is_empty())
}

fn limit_arg(args: &Value, default: usize) -> usize {
    args.get("limit")
        .and_then(Value::as_u64)
        .map_or(default, |l| usize::try_from(l.clamp(1, 100)).unwrap_or(100))
}

fn tags_arg(args: &Value) -> Vec<String> {
    args.get("tags")
        .and_then(Value::as_array)
        .map_or_default(|tags| {
            tags.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .map(str::to_string)
                .collect()
        })
}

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
                Err("scope must not be empty".into())
            } else {
                Ok(Some(scope.to_string()))
            }
        }
        Some(_) => Err("scope must be a string".into()),
    }
}

fn per_memory_arg(args: &Value) -> Result<usize, String> {
    match args.get("max_per_memory") {
        None | Some(Value::Null) => Ok(strata::store::DEFAULT_PER_MEMORY_CAP),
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

fn normalize_card_text(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn parse_span_ext(entry: &Value, url: &str) -> Result<Option<(String, u64, u64)>, String> {
    let sha = entry.get("spanSha256").and_then(Value::as_str);
    let start = entry.get("spanStart").and_then(Value::as_u64);
    let end = entry.get("spanEnd").and_then(Value::as_u64);
    if sha.is_none() && start.is_none() && end.is_none() {
        return Ok(None);
    }
    let sha = sha.unwrap_or("").trim().to_ascii_lowercase();
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "evidence spanSha256 must be 64 hex characters for {url}"
        ));
    }
    let (Some(start), Some(end)) = (start, end) else {
        return Err(format!(
            "evidence spanStart and spanEnd are required with spanSha256 for {url}"
        ));
    };
    if end <= start || end - start > 1_000_000 {
        return Err(format!(
            "evidence span must be a non-empty range of at most 1000000 bytes for {url}"
        ));
    }
    Ok(Some((sha, start, end)))
}

fn parse_evidence_ext(raw: Option<&Value>) -> Result<Vec<engine::ExternalEvidence>, String> {
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    let entries = raw
        .as_array()
        .ok_or("evidence must be an array of {url, sha256, retrievedAt, note}")?;
    if entries.len() > 8 {
        return Err("at most 8 evidence entries per weave".into());
    }
    let now_ms = Utc::now().timestamp_millis();
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        let url = entry
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let valid_scheme =
            url.starts_with("https://") || url.starts_with("http://") || url.starts_with("file://");
        if !valid_scheme || url.len() > 2048 || url.chars().any(char::is_whitespace) {
            return Err(format!(
                "evidence url must be an http(s):// or file:// URI of at most 2048 characters: {url:?}"
            ));
        }
        let sha256 = entry
            .get("sha256")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "evidence sha256 must be 64 hex characters (the hash of the fetched content) for {url}"
            ));
        }
        let retrieved = entry
            .get("retrievedAt")
            .and_then(Value::as_str)
            .unwrap_or("");
        let retrieved_at_ms = chrono::DateTime::parse_from_rfc3339(retrieved)
            .map_err(|_| format!("evidence retrievedAt must be an RFC 3339 time for {url}"))?
            .timestamp_millis();
        if retrieved_at_ms > now_ms + 300_000 {
            return Err(format!("evidence retrievedAt is in the future for {url}"));
        }
        let note = entry
            .get("note")
            .and_then(Value::as_str)
            .map(normalize_card_text)
            .filter(|n| !n.is_empty());
        if note.as_ref().is_some_and(|n| n.chars().count() > 8192) {
            return Err(format!(
                "evidence note must be at most 8192 characters for {url}"
            ));
        }
        if out
            .iter()
            .any(|e: &engine::ExternalEvidence| e.sha256 == sha256)
        {
            return Err(format!("evidence sha256 {sha256} is listed twice"));
        }
        let span = parse_span_ext(entry, url)?;
        out.push(engine::ExternalEvidence {
            url: url.to_string(),
            sha256,
            retrieved_at_ms,
            note,
            span_sha256: span.as_ref().map(|s| s.0.clone()),
            span_start: span.as_ref().map(|s| s.1),
            span_end: span.as_ref().map(|s| s.2),
        });
    }
    Ok(out)
}

fn execute_reanchor_node(storage: &Storage, args: &Value) -> Result<Value, String> {
    let id = str_arg(args, "memoryId")
        .or_else(|| str_arg(args, "memory_id"))
        .ok_or("reanchor requires memoryId (or memory_id)")?;
    let scope = str_arg(args, "scope").unwrap_or(vestige_core::DEFAULT_MEMORY_SCOPE);
    let raw_root = str_arg(args, "repoPath")
        .or_else(|| str_arg(args, "repo_path"))
        .ok_or("reanchor requires explicit repoPath (or repo_path)")?;
    let root =
        std::fs::canonicalize(raw_root).map_err(|_| "reanchor requires an available checkout")?;
    if !root.is_dir() {
        return Err("repoPath must be a directory".into());
    }

    let mut drafts: Vec<vestige_core::codebase::AnchorDraft> = Vec::new();
    if let Some(files) = args.get("files").and_then(Value::as_array) {
        for f in files.iter().filter_map(Value::as_str) {
            let trimmed = f.trim().trim_start_matches("file://");
            if trimmed.is_empty() {
                continue;
            }
            let (path_part, sym_part) = match trimmed.split_once('#') {
                Some((p, s)) => (p.trim(), Some(s.trim().to_string())),
                None => (trimmed, None),
            };
            let rel = Path::new(path_part)
                .strip_prefix(&root)
                .map_or_else(|_| path_part.to_string(), |p| p.display().to_string());
            let mut d = vestige_core::codebase::AnchorDraft::new(rel);
            d.symbol = sym_part.filter(|s| !s.is_empty());
            drafts.push(d);
        }
    }
    if let Some(raw_anchors) = args.get("anchors").and_then(Value::as_array) {
        for item in raw_anchors {
            if let Some(fp) = item
                .get("file_path")
                .or_else(|| item.get("filePath"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let mut d = vestige_core::codebase::AnchorDraft::new(fp);
                d.symbol = item
                    .get("symbol")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                drafts.push(d);
            }
        }
    }
    if drafts.is_empty() {
        return Err("reanchor requires explicit files or anchors reviewed by the caller".into());
    }
    let captured: Vec<_> = drafts
        .iter()
        .map(|d| vestige_core::codebase::capture_anchor(id, &root, d))
        .collect();
    if captured.iter().any(|a| !a.is_verifiable()) {
        return Err(
            "Could not capture every requested anchor; existing evidence was preserved".into(),
        );
    }

    if crate::strata_memory::is_strata_backend(storage) {
        let count = crate::strata_memory::with_store(storage, |store| -> Result<usize, String> {
            let valid = store.node_record(id).is_some_and(|r| {
                r.is_live()
                    && (r.scope.trim() == scope.trim()
                        || (r.scope.trim().is_empty()
                            && scope.trim() == vestige_core::DEFAULT_MEMORY_SCOPE))
                    && matches!(
                        r.node_type.as_str(),
                        "pattern"
                            | "decision"
                            | "rule"
                            | "lesson"
                            | "fact"
                            | "note"
                            | "correction"
                    )
            });
            if !valid {
                return Err("Code/rule/lesson memory not found in requested scope".into());
            }
            let rows = captured
                .iter()
                .map(|a| strata::store::AnchorRecord {
                    id: a.id.clone(),
                    node_id: a.node_id.clone(),
                    file_path: a.file_path.clone(),
                    symbol: a.symbol.clone(),
                    symbol_kind: a.symbol_kind.clone(),
                    start_line: a.start_line,
                    end_line: a.end_line,
                    span_lines: a.span_lines,
                    content_hash: a.content_hash.clone(),
                    captured_at_ms: a.captured_at.timestamp_millis(),
                    last_verified_at_ms: None,
                    last_status: None,
                })
                .collect();
            store.replace_anchors(id, rows).map_err(|e| e.to_string())?;
            Ok(captured.len())
        })??;
        return Ok(json!({
            "mode": "reanchor",
            "action": "reanchor",
            "nodeId": id,
            "scope": scope,
            "anchorsReplaced": count,
            "hashVersion": "v2",
            "claimVerified": false,
            "memoryContentChanged": false,
        }));
    }

    let count = storage
        .replace_code_anchors(id, scope, &captured)
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "mode": "reanchor",
        "action": "reanchor",
        "nodeId": id,
        "scope": scope,
        "anchorsReplaced": count,
        "hashVersion": "v2",
        "claimVerified": false,
        "memoryContentChanged": false,
    }))
}

fn check_mode_fields(mode: &str, args: &Value) -> Result<(), String> {
    if !matches!(mode, "propose" | "bounty" | "heal" | "reanchor")
        && (args.get("scope").is_some() || args.get("includeCrossScope").is_some())
    {
        return Err("scope and includeCrossScope apply only to modes propose, bounty, and reanchor".into());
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

async fn execute_strata(storage: &Arc<Storage>, mode: &str, args: &Value) -> Result<Value, String> {
    match mode {
        "propose" => engine::propose(storage.as_ref(), &propose_request(args)?),
        "open" => {
            let s = |k: &str| normalize_card_text(str_arg(args, k).unwrap_or(""));
            let card = engine::HypothesisCard {
                claim: s("claim"),
                bridge: s("bridge"),
                discriminator: s("discriminator"),
                predict_if_true: s("predict_if_true"),
                predict_if_false: s("predict_if_false"),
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
            let (Some(first), Some(second)) =
                (str_arg(args, "first_id"), str_arg(args, "second_id"))
            else {
                return Err("weave on a Strata log takes first_id and second_id (the two composed memories) and outcome_type; event_id names a legacy SQLite composition event".into());
            };
            let evidence = parse_evidence_ext(args.get("evidence"))?;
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
        "map" => {
            let mut forwarded = args.clone();
            if let Some(object) = forwarded.as_object_mut() {
                object.remove("mode");
            }
            super::graph::execute(storage, Some(forwarded)).await
        }
        "inspect" => engine::inspect(
            storage.as_ref(),
            &sub_selector(mode, args)?,
            str_arg(args, "event_id"),
            str_arg(args, "memory_id"),
            limit_arg(args, 10),
        ),
        "explore" => {
            let kind = sub_selector(mode, args)?;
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
        "reanchor" => execute_reanchor_node(storage.as_ref(), args),
        other => Err(format!("Unknown mode '{other}'.")),
    }
}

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
        "reanchor" => return execute_reanchor_node(storage.as_ref(), &args),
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

fn drain_pipe<R: std::io::Read + Send + 'static>(
    mut pipe: Option<R>,
) -> std::sync::mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = pipe {
            let _ = r.take(4 * 1024 * 1024).read_to_end(&mut buf);
        }
        let _ = tx.send(buf);
    });
    rx
}
