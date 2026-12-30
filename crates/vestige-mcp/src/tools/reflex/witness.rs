//! Witness receipts: records signed DSSE test execution envelopes (`tree-<tree>`)
//! for allowlisted commands in `vestige.toml` / `.vestige/witness.toml`.

use std::time::SystemTime;

use strata::proof::config::WitnessConfig;
use strata::proof::witness::{WITNESS_TYPE, WitnessRecord, exit_code_in, output_digest};
use strata::proof::{git as proof_git, tests_count};
use vestige_core::actor::ProcessActor;

use super::*;

const PENDING_KEEP: usize = 32;
const CONFIG_MAX_BYTES: u64 = 1 << 20;
const JUNIT_MAX_BYTES: u64 = 64 << 20;

#[derive(Clone, Debug)]
pub(super) struct Pending {
    pub call: String,
    pub agent: String,
    pub tree_before: Option<String>,
    pub started_at: String,
    pub started: SystemTime,
}

fn read_config(path: &Path) -> WitnessConfig {
    std::fs::metadata(path)
        .ok()
        .filter(|m| m.is_file() && m.len() <= CONFIG_MAX_BYTES)
        .and_then(|_| std::fs::read_to_string(path).ok())
        .map_or_default(|t| WitnessConfig::parse(&t))
}

pub(crate) fn config_for(data_dir: &Path, root: Option<&Path>) -> WitnessConfig {
    let owner = read_config(&data_dir.join(vestige_core::config::CONFIG_FILE));
    match root {
        Some(r) => owner.merge(read_config(&r.join(strata::proof::REPO_CONFIG))),
        None => owner,
    }
}

pub(super) fn repo_root(cwd: &Path) -> Option<PathBuf> {
    let mut dir = cwd.to_path_buf();
    for _ in 0..64 {
        if dir.join(".git").exists() {
            return Some(dir);
        }
        if !dir.pop() {
            return None;
        }
    }
    None
}

pub(crate) fn session_tag(session: &str) -> String {
    let safe: String = session
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .take(96)
        .collect();
    format!("reflex-session-{safe}")
}

pub(crate) fn actor_for(storage: &Arc<Storage>) -> Option<Arc<ProcessActor>> {
    static ACTORS: OnceLock<std::sync::Mutex<HashMap<PathBuf, Arc<ProcessActor>>>> =
        OnceLock::new();
    let dir = storage.data_dir().to_path_buf();
    let mut actors = ACTORS.get_or_init(Default::default).lock().ok()?;
    if let Some(a) = actors.get(&dir) {
        return Some(Arc::clone(a));
    }
    let path = vestige_core::actor::actor_key_path_for_data_dir(&dir);
    match ProcessActor::load_or_mint(&path) {
        Ok(a) => {
            let a = Arc::new(a);
            actors.insert(dir, Arc::clone(&a));
            Some(a)
        }
        Err(e) => {
            tracing::warn!(error = %e, "reflex cannot sign a witness without the actor key");
            None
        }
    }
}

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    if tokio::runtime::Handle::try_current().is_err() {
        return Some(f());
    }
    tokio::task::spawn_blocking(f).await.ok()
}

fn now_millis() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

fn count_tests(
    cfg: &WitnessConfig,
    command: &str,
    root: &Path,
    pending: Option<&Pending>,
    output: &str,
) -> Option<tests_count::TestCount> {
    if let Some(rel) = cfg.junit_for(command) {
        let path = root.join(rel);
        return std::fs::metadata(&path)
            .ok()
            .filter(|m| {
                m.is_file()
                    && m.len() <= JUNIT_MAX_BYTES
                    && pending
                        .and_then(|p| m.modified().ok().map(|t| t >= p.started))
                        .unwrap_or(false)
            })
            .and_then(|_| std::fs::read_to_string(&path).ok())
            .and_then(|xml| tests_count::from_junit(&xml));
    }
    tests_count::from_output(output)
}

fn status_word(r: &WitnessRecord) -> &'static str {
    match strata::proof::claims::status_of(r) {
        strata::proof::claims::Status::ZeroTests => "with zero tests run",
        strata::proof::claims::Status::Green => "green",
        _ => "red",
    }
}

fn witness_item(inp: &Input, r: &WitnessRecord, envelope: &str) -> Value {
    let tests = r.tests.as_ref().map_or_else(
        || "not reported in JSON or junit".to_string(),
        |t| format!("{} ({})", t.collected, t.source),
    );
    let bound = if r.bound_to(&r.tree) {
        "the same tree before and after the run"
    } else {
        "a tree that changed during the run, so it binds to no tree"
    };
    let short_sess = trim_chars(&r.session, 8);
    let is_bound = r.bound_to(&r.tree);
    let is_green = strata::proof::claims::status_of(r) == strata::proof::claims::Status::Green;
    let mut tags = vec![session_tag(&r.session)];
    if is_bound && is_green {
        tags.push("reflex-witness".to_string());
    }
    if is_bound {
        tags.push(format!("tree-{}", r.tree));
    }
    json!({
        "node_type": "event",
        "tags": tags,
        "source": format!("reflex {VERSION}, {} {}", inp.event, inp.call),
        "content": format!(
            "TEST WITNESS, recorded by Reflex. When: {}. `{}` finished {}, exit code {}, at tree {} ({bound}). \
             Tests collected: {tests}. Output SHA-256 {} over {} bytes. Session {}. \
             The signed record is the DSSE envelope on the next line; receipt(action='prove') reads only that.\n{envelope}",
            r.ended_at,
            r.command,
            status_word(r),
            r.exit.map_or_else(|| "none".to_string(), |e| e.to_string()),
            r.tree,
            r.output_sha256,
            r.output_bytes,
            or_unknown(&short_sess),
        ),
    })
}

fn is_builtin_readonly_test_command(command: &str) -> bool {
    let trimmed = command.trim();
    if trimmed.is_empty()
        || trimmed.contains([';', '|', '&', '>', '<', '`', '\n'])
        || trimmed.contains("$(")
    {
        return false;
    }
    let mut parts = trimmed.split_whitespace();
    let Some(first) = parts.next() else {
        return false;
    };
    let second = parts.next().unwrap_or("");
    let exe = Path::new(first)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(first)
        .trim_end_matches(".exe")
        .to_ascii_lowercase();
    match exe.as_str() {
        "pytest" | "vitest" | "jest" | "ctest" => true,
        "cargo" => second == "test" || (second.starts_with('+') && parts.next() == Some("test")),
        "go" | "npm" | "pnpm" | "bun" | "mvn" => second == "test",
        _ => false,
    }
}

pub(super) async fn on_event(
    global: &Arc<std::sync::Mutex<Global>>,
    ctx: &Ctx<'_>,
    inp: &Input,
) -> pairing::Paired {
    let mut out = pairing::Paired::default();
    let event = inp.event.as_str();
    if inp.session.is_empty()
        || inp.cwd.is_empty()
        || !pairing::is_shell(&inp.tool)
        || !matches!(event, "PreToolUse" | "PostToolUse" | "PostToolUseFailure")
    {
        return out;
    }
    let command = inp.command.trim().to_string();
    let cwd = PathBuf::from(&inp.cwd);
    let Some(root) = repo_root(&cwd) else {
        return out;
    };
    let cfg = config_for(ctx.storage.data_dir(), Some(&root));
    if !cfg.is_allowed(&command) && !is_builtin_readonly_test_command(&command) {
        return out;
    }
    if event == "PreToolUse" {
        if inp.call.is_empty() {
            return out;
        }
        let started = SystemTime::now();
        let started_at = now_millis();
        let dir = cwd.clone();
        let tree_before = blocking(move || proof_git::working_tree(&dir))
            .await
            .and_then(Result::ok);
        if let Ok(mut g) = global.lock() {
            let s = g.session(&inp.session);
            s.witness_pending.retain(|p| p.call != inp.call);
            s.witness_pending.push(Pending {
                call: inp.call.clone(),
                agent: inp.agent.clone(),
                tree_before,
                started_at,
                started,
            });
            cap_vec_tail(&mut s.witness_pending, PENDING_KEEP);
        }
        return out;
    }
    let pending = global.lock().ok().and_then(|mut g| {
        let s = g.session(&inp.session);
        let pos = s
            .witness_pending
            .iter()
            .position(|p| p.call == inp.call && p.agent == inp.agent)?;
        Some(s.witness_pending.remove(pos))
    });
    if inp.background || inp.interrupt {
        return out;
    }
    let dir = cwd.clone();
    let Some((tree, head)) = blocking(move || {
        (
            proof_git::working_tree(&dir),
            proof_git::commit_id(&dir, "HEAD").ok(),
        )
    })
    .await
    .and_then(|(t, h)| t.ok().map(|t| (t, h))) else {
        tracing::warn!("reflex could not hash the working tree for a witness");
        return out;
    };
    let failed = event == "PostToolUseFailure";
    let (exit, error) = if failed {
        let code = inp
            .exit_code
            .or_else(|| {
                inp.tool_response
                    .get("exit_code")
                    .or_else(|| inp.tool_response.get("exitCode"))
                    .and_then(Value::as_i64)
            })
            .or_else(|| exit_code_in(&inp.error_raw));
        (code, Some(inp.error_raw.as_str()))
    } else {
        let has_error_flag = inp.tool_response.get("isError") == Some(&Value::Bool(true))
            || inp.tool_response.get("is_error") == Some(&Value::Bool(true))
            || !inp.error.trim().is_empty()
            || !inp.error_raw.trim().is_empty();
        if has_error_flag {
            return out;
        }
        if super::spiral::hides_failed_tests(&command, &format!("{}\n{}", inp.stdout, inp.stderr)) {
            return out;
        }
        let explicit_exit = inp.exit_code.or_else(|| {
            inp.tool_response
                .get("exit_code")
                .or_else(|| inp.tool_response.get("exitCode"))
                .and_then(Value::as_i64)
        });
        let host_low = inp.host.trim().to_ascii_lowercase();
        let implicit_ok_host = matches!(
            host_low.as_str(),
            "claude" | "claude-code" | "claude_code" | "antigravity" | "gemini" | "gemini-cli"
        );
        if inp.tool_response.is_null() || (explicit_exit.is_none() && implicit_ok_host) {
            if pending.is_none()
                || exit_code_in(&inp.stdout).is_some_and(|c| c != 0)
                || exit_code_in(&inp.stderr).is_some_and(|c| c != 0)
            {
                return out;
            }
            let stdout_trimmed = inp.stdout.trim();
            let has_failure_marker = stdout_trimmed.contains("FAILED")
                || stdout_trimmed.contains("failures:")
                || inp.stderr.contains("FAILED")
                || inp.stderr.contains("error:");
            let verified_pass_output =
                count_tests(&cfg, &command, &root, pending.as_ref(), &inp.stdout)
                    .is_some_and(|t| !t.ran_none())
                    || stdout_trimmed.contains("test result: ok.");
            if stdout_trimmed.is_empty() || has_failure_marker || !verified_pass_output {
                return out;
            }
        } else if explicit_exit != Some(0) {
            return out;
        }
        (Some(0), None)
    };
    let (output_sha256, output_bytes) = output_digest(&inp.stdout, &inp.stderr, error);
    let printed = if failed {
        if let Some((_, rest)) = inp.error_raw.split_once('\n') {
            rest
        } else if !inp.stdout.trim().is_empty() {
            inp.stdout.as_str()
        } else {
            inp.stderr.as_str()
        }
    } else {
        inp.stdout.as_str()
    };
    let tests = count_tests(&cfg, &command, &root, pending.as_ref(), printed);
    let rel = std::fs::canonicalize(&cwd)
        .ok()
        .zip(std::fs::canonicalize(&root).ok())
        .and_then(|(c, r)| c.strip_prefix(&r).ok().map(Path::to_path_buf))
        .unwrap_or_default();
    let record = WitnessRecord {
        kind: WITNESS_TYPE.to_string(),
        command: command.clone(),
        exit,
        output_sha256,
        output_bytes,
        tree,
        tree_before: pending.as_ref().and_then(|p| p.tree_before.clone()),
        head,
        dir: rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/"),
        tests,
        host: inp.host.clone(),
        session: inp.session.clone(),
        call: inp.call.clone(),
        agent: inp.agent.clone(),
        started_at: pending.as_ref().map(|p| p.started_at.clone()),
        ended_at: now_millis(),
        producer: format!("vestige reflex {VERSION}"),
    };
    let Some(actor) = actor_for(ctx.storage) else {
        return out;
    };
    let sealed = record.seal(actor.did(), |m| actor.sign(m));
    let envelope = match serde_json::to_string(&sealed) {
        Ok(json_env) => json_env,
        Err(e) => {
            tracing::error!(error = %e, command = %record.command, "reflex aborted witness ingest: failed to serialize DSSE envelope");
            return out;
        }
    };
    match ingest(ctx, witness_item(inp, &record, &envelope)).await {
        Ok(node) => {
            let short = trim_chars(&record.tree, 12);
            out.tell.push(format!(
                "Reflex: witnessed `{}` {} at tree {short}, signed receipt {node}.",
                record.command,
                status_word(&record),
            ));
            out.wrote.push(json!({
                "kind": "witness", "memory": node, "tree": record.tree,
                "bound": record.bound_to(&record.tree), "exit": record.exit,
                "tests": record.tests.as_ref().map(|t| t.collected), "new": true,
            }));
        }
        Err(e) => tracing::warn!(error = %e, "reflex could not record a witness"),
    }
    out
}
