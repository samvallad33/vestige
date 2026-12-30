use super::*;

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

pub(super) fn default_severity() -> String {
    "Critical".to_string()
}

#[derive(Debug, Deserialize)]
pub(super) struct LawFile {
    pub(super) ghostlink_invariant_laws: Vec<InvariantLaw>,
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

pub(super) fn validate_laws(laws: &[InvariantLaw]) -> Result<(), String> {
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

pub(super) fn home_dir() -> Option<PathBuf> {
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

pub(super) fn harden_via_storage(
    storage: &Arc<Storage>,
    seeds: &[HardenSeed],
) -> Result<Vec<Value>, String> {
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
pub(super) async fn harden(storage: &Arc<Storage>, strata: bool) -> Result<Value, String> {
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

pub(super) fn heal(storage: &Arc<Storage>, args: &Value) -> Result<Value, String> {
    match str_arg(args, "source").ok_or("heal requires source: 'poc' or 'github'")? {
        "poc" => heal_poc(storage, args),
        "github" => heal_github(storage, args),
        other => Err(format!(
            "unknown heal source '{other}'; use 'poc' or 'github'"
        )),
    }
}

pub(super) fn gh_json(args: &[&str]) -> Result<Value, String> {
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

pub(super) fn run_suite(repo_path: &Path, command: Option<&str>) -> ((u8, Vec<u8>), String) {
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
            let rest: Vec<String> = words.collect();
            let sub_ok = match prog_base {
                "pytest" => true,
                "cargo" | "npm" | "pnpm" | "yarn" | "forge" | "go" => {
                    rest.first().map(String::as_str) == Some("test")
                }
                "npx" => matches!(
                    (
                        rest.first().map(String::as_str),
                        rest.get(1).map(String::as_str)
                    ),
                    (Some("hardhat"), Some("test"))
                        | (Some("vitest"), Some("run"))
                        | (Some("jest"), _)
                ),
                _ => false,
            };
            if !sub_ok {
                return fail(
                    b"testCommand must invoke an allowlisted test subcommand (cargo/npm/pnpm/yarn/forge/go test, pytest, npx hardhat test, npx vitest run, npx jest)",
                );
            }
            if rest.iter().any(|a| {
                a.bytes()
                    .any(|b| matches!(b, b'%' | b'^' | b'!' | b'(' | b')' | b'\0'))
            }) || program
                .bytes()
                .any(|b| matches!(b, b'%' | b'^' | b'!' | b'(' | b')' | b'\0'))
            {
                return fail(b"testCommand contains disallowed shell metacharacters");
            }
            if !test_flags_allowed(prog_base, &rest) {
                return fail(
                    b"testCommand contains a disallowed flag outside the strict per-runner allowlist",
                );
            }
            (program, rest)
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
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for key in [
        "PATH",
        "HOME",
        "USERPROFILE",
        "TMPDIR",
        "TEMP",
        "TMP",
        "LANG",
        "LC_ALL",
        "TERM",
        "SYSTEMROOT",
        "WINDIR",
        "PATHEXT",
        "COMSPEC",
    ] {
        if let Some(val) = std::env::var_os(key) {
            cmd_builder.env(key, val);
        }
    }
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

#[path = "allowlist.rs"]
mod allowlist;
use allowlist::test_flags_allowed;

pub(super) fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut out, b| {
            let _ = write!(out, "{b:02x}");
            out
        })
}
