use super::{
    ATTACH_BUDGET, COMMAND, Command, Path, PathBuf, Read, Request, Value, Write, accepted_source,
    adapt, handles_in, is_hex, json, session_tool, strata_memory,
};

pub struct RunOutput {
    pub stdout: String,
    pub stderr: String,
}

pub fn execute(
    data_dir: &Path,
    harness: &str,
    event: &str,
    mode_flag: Option<&str>,
    stdin: &str,
) -> RunOutput {
    match execute_inner(data_dir, harness, event, mode_flag, stdin) {
        Ok(stdout) => RunOutput {
            stdout,
            stderr: String::new(),
        },
        Err(err) => {
            let notice =
                format!("[VESTIGE-MEMORY-UNAVAILABLE]: failed to load memory capsule ({err})");
            let adapted = adapt(harness, &notice);
            let stdout = if adapted.is_empty() {
                format!("{notice}\n")
            } else if adapted.ends_with('\n') {
                adapted
            } else {
                format!("{adapted}\n")
            };
            RunOutput {
                stdout,
                stderr: format!("capsule: {err}\n"),
            }
        }
    }
}

pub(super) fn execute_inner(
    data_dir: &Path,
    harness: &str,
    event: &str,
    mode_flag: Option<&str>,
    stdin: &str,
) -> Result<String, String> {
    if event != "session-start" {
        return Err(format!("refused event {event}"));
    }
    if !matches!(harness, "claude-code" | "codex" | "plain") {
        return Err(format!("refused harness {harness}"));
    }
    let payload: Value =
        serde_json::from_str(stdin.trim()).map_err(|_| "malformed stdin".to_string())?;
    if !payload.is_object() {
        return Err("malformed stdin".into());
    }
    let mut request = Request::from_value(&payload);
    if !accepted_source(&request.source) {
        return Err(format!("refused source {}", request.source));
    }
    let cwd = payload
        .get("cwd")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .or_else(|| std::env::current_dir().ok())
        .ok_or_else(|| "no cwd".to_string())?;
    if request.since.is_none()
        && matches!(request.source.as_str(), "resume" | "fork")
        && let Some(path) = payload.get("transcript_path").and_then(Value::as_str)
    {
        request.since = since_from_transcript(Path::new(path));
    }
    if request.cwd.is_none() {
        request.cwd = Some(cwd.to_string_lossy().into_owned());
    }
    let (mode, branch, commit, files) = git_facts(&cwd);
    if let Some(flag) = mode_flag {
        request.mode = flag.to_string();
    } else if request.mode == "normal" {
        request.mode = mode;
    }
    if request.branch.is_none() {
        request.branch = branch;
    }
    if request.head_commit.is_none() {
        request.head_commit = commit;
    }
    if request.changed_files.is_empty() {
        request.changed_files = files;
    }
    if !data_dir.join("log").is_dir() {
        return Err("no strata log".into());
    }
    let body = match crate::attach::try_serve_lock(data_dir) {
        Ok(None) => body_through_owner(data_dir, &request)?,
        Ok(Some(lock)) => {
            let lock = std::sync::Arc::new(lock);
            let storage =
                strata_memory::open_with_serve_lock(data_dir, std::sync::Arc::clone(&lock))
                    .map_err(|err| err.to_string())?;
            let value = session_tool(storage.as_ref(), Some(&request_value(&request)))?;
            drop(storage);
            drop(lock);
            value
                .get("body")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
        }
        Err(err) => return Err(err.to_string()),
    };
    if body.is_empty() {
        return Err("empty capsule".into());
    }
    let stdout = adapt(harness, &body);
    if stdout.is_empty() {
        return Err("adapter produced nothing".into());
    }
    Ok(if stdout.ends_with('\n') {
        stdout
    } else {
        format!("{stdout}\n")
    })
}

pub(super) fn request_value(request: &Request) -> Value {
    json!({
        "format": "capsule",
        "source": request.source,
        "mode": request.mode,
        "scope": request.scope,
        "codebase": request.codebase,
        "cwd": request.cwd,
        "branch": request.branch,
        "head_commit": request.head_commit,
        "changed_files": request.changed_files,
        "since": request.since,
    })
}

pub(super) fn body_through_owner(data_dir: &Path, request: &Request) -> Result<String, String> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|err| err.to_string())?;
    let value = rt
        .block_on(async {
            tokio::time::timeout(
                ATTACH_BUDGET,
                crate::attach::call_tool(data_dir, "session_start", request_value(request)),
            )
            .await
        })
        .map_err(|_| "owner did not answer before the hook budget".to_string())?
        .map_err(|err| err.to_string())?;
    Ok(value
        .get("body")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string())
}

pub fn run_cli(data_dir: &Path, harness: &str, event: &str, mode: Option<&str>) -> ! {
    let mut stdin = String::new();
    let _ = std::io::stdin().take(1 << 20).read_to_string(&mut stdin);
    let output = execute(data_dir, harness, event, mode, &stdin);
    if !output.stderr.is_empty() {
        let _ = std::io::stderr().write_all(output.stderr.as_bytes());
    }
    if !output.stdout.is_empty() {
        let _ = std::io::stdout().write_all(output.stdout.as_bytes());
        let _ = std::io::stdout().flush();
    }
    std::process::exit(0);
}

pub(super) fn is_untrusted_transcript_record(val: &Value) -> bool {
    let is_untrusted_role = |s: &str| {
        matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "assistant" | "user" | "tool_result" | "tool_use"
        )
    };
    val.get("type")
        .and_then(Value::as_str)
        .is_some_and(is_untrusted_role)
        || val
            .get("role")
            .and_then(Value::as_str)
            .is_some_and(is_untrusted_role)
        || val
            .pointer("/message/role")
            .and_then(Value::as_str)
            .is_some_and(is_untrusted_role)
}

pub(super) fn since_from_transcript(path: &Path) -> Option<u64> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > 8 * 1024 * 1024 {
        return None;
    }
    let text = std::fs::read_to_string(path).ok()?;
    let mut last = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Never trust `vst:head:` tokens spoofed inside assistant/user transcript messages.
        if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
            if is_untrusted_transcript_record(&parsed) {
                continue;
            }
            let is_system_hook = parsed.get("type").and_then(Value::as_str).is_some_and(|t| {
                t.eq_ignore_ascii_case("system") || t.eq_ignore_ascii_case("hook")
            });
            if !is_system_hook {
                continue;
            }
        } else {
            let low = trimmed.to_ascii_lowercase();
            if low.starts_with("assistant:") || low.starts_with("user:") {
                continue;
            }
        }
        for handle in handles_in(trimmed) {
            if let Some(rest) = handle.strip_prefix("vst:head:")
                && let Some((seq_hex, _)) = rest.split_once(':')
                && is_hex(seq_hex, 16)
                && let Ok(seq) = u64::from_str_radix(seq_hex, 16)
            {
                last = Some(seq);
            }
        }
    }
    last
}

pub(super) fn extend_trimmed_lines(files: &mut Vec<String>, text: &str) {
    files.extend(
        text.lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
    );
}

pub(super) fn git_facts(cwd: &Path) -> (String, Option<String>, Option<String>, Vec<String>) {
    let mode = git_mode(cwd);
    let branch = git_out(cwd, &["rev-parse", "--abbrev-ref", "HEAD"]);
    let commit = git_out(cwd, &["rev-parse", "HEAD"]);
    let mut files = Vec::new();
    for args in [
        ["diff", "--name-only"].as_slice(),
        ["diff", "--name-only", "--cached"].as_slice(),
        ["ls-files", "--others", "--exclude-standard"].as_slice(),
    ] {
        if let Some(text) = git_out(cwd, args) {
            extend_trimmed_lines(&mut files, &text);
        }
    }
    if mode == "merge"
        && let Some(text) = git_out(cwd, &["diff", "--name-only", "--diff-filter=U"])
    {
        extend_trimmed_lines(&mut files, &text);
    }
    files.sort();
    files.dedup();
    (mode, branch, commit, files)
}

pub(super) fn git_out(cwd: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(cwd)
        .args(args)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_string())
}

pub(super) fn git_mode(cwd: &Path) -> String {
    let Some(git) = git_dir(cwd) else {
        return "normal".into();
    };
    if git.join("MERGE_HEAD").is_file() {
        "merge".into()
    } else if git.join("rebase-merge").is_dir() || git.join("rebase-apply").is_dir() {
        "rebase".into()
    } else if git.join("BISECT_LOG").is_file() {
        "bisect".into()
    } else {
        "normal".into()
    }
}

pub(super) fn git_dir(cwd: &Path) -> Option<PathBuf> {
    for dir in cwd.ancestors() {
        let dot = dir.join(".git");
        if dot.is_dir() {
            return Some(dot);
        }
        if dot.is_file() {
            let text = std::fs::read_to_string(&dot).ok()?;
            let gitdir = text
                .lines()
                .find_map(|line| line.trim().strip_prefix("gitdir:"))?
                .trim();
            return Some(dir.join(gitdir));
        }
    }
    None
}

pub fn is_capsule_command(command: &str) -> bool {
    command == COMMAND
}

pub fn append_fragment(settings: &mut Value, fragment: &Value) -> bool {
    let Some(groups) = fragment
        .pointer("/hooks/SessionStart")
        .and_then(Value::as_array)
    else {
        return false;
    };
    let Some(event) = settings
        .as_object_mut()
        .and_then(|root| {
            root.entry("hooks")
                .or_insert_with(|| json!({}))
                .as_object_mut()
        })
        .and_then(|hooks| {
            hooks
                .entry("SessionStart")
                .or_insert_with(|| json!([]))
                .as_array_mut()
        })
    else {
        return false;
    };
    let mut added = false;
    for group in groups {
        if !event.iter().any(|existing| existing == group) {
            event.push(group.clone());
            added = true;
        }
    }
    added
}

pub fn load_fragment(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|err| err.to_string())?;
    serde_json::from_str(&text).map_err(|err| err.to_string())
}
