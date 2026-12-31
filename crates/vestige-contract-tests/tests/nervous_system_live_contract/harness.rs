use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

pub struct BinTrio {
    pub vestige: PathBuf,
    pub mcp: PathBuf,
    pub hook: PathBuf,
}

fn exe(dir: &Path, stem: &str) -> PathBuf {
    let name = if cfg!(windows) {
        format!("{stem}.exe")
    } else {
        stem.to_string()
    };
    dir.join(name)
}

pub fn resolve_release_bins() -> BinTrio {
    let dir = if let Ok(raw) = std::env::var("VESTIGE_CONTRACT_BIN_DIR") {
        let trimmed = raw.trim();
        assert!(
            !trimmed.is_empty(),
            "VESTIGE_CONTRACT_BIN_DIR was set but empty"
        );
        PathBuf::from(trimmed)
    } else {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest
            .parent()
            .and_then(Path::parent)
            .expect("workspace root");
        let target_base =
            std::env::var_os("CARGO_TARGET_DIR").map_or_else(|| root.join("target"), PathBuf::from);
        let ci_rel = target_base.join("ci-release");
        if exe(&ci_rel, "vestige-hook").is_file() {
            ci_rel
        } else {
            target_base.join("release")
        }
    };
    let lower = dir.to_string_lossy().to_ascii_lowercase();
    assert!(
        !lower.contains("debug"),
        "refusing to run live contract suite against debug dir: {}",
        dir.display()
    );
    let trio = BinTrio {
        vestige: exe(&dir, "vestige"),
        mcp: exe(&dir, "vestige-mcp"),
        hook: exe(&dir, "vestige-hook"),
    };
    for p in [&trio.vestige, &trio.mcp, &trio.hook] {
        assert!(
            p.is_file(),
            "missing required release binary: {}",
            p.display()
        );
    }
    trio
}

pub fn base_cmd(bin: &Path, vestige_home: &Path) -> Command {
    let mut cmd = Command::new(bin);
    cmd.env_clear();
    cmd.env("VESTIGE_HOME", vestige_home);
    #[cfg(windows)]
    let keys: &[&str] = &["PATH", "SYSTEMROOT", "COMSPEC", "TEMP", "TMP", "PATHEXT"];
    #[cfg(not(windows))]
    let keys: &[&str] = &["PATH", "TMPDIR"];
    for key in keys {
        if let Some(val) = std::env::var_os(key) {
            cmd.env(key, val);
        }
    }
    cmd
}

pub struct CmdOutput {
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
    pub elapsed_ms: f64,
}

pub fn run_with_stdin(
    bin: &Path,
    vestige_home: &Path,
    args: &[&str],
    stdin_bytes: &[u8],
    timeout: Duration,
    extra_env: &[(&str, &str)],
) -> CmdOutput {
    let mut cmd = base_cmd(bin, vestige_home);
    cmd.args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    let t0 = Instant::now();
    let mut child = cmd.spawn().expect("spawn binary");
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(stdin_bytes); // SILENT-OK: child may exit early on invalid input
        let _ = stdin.flush(); // SILENT-OK: child may already have closed stdin
    }
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill(); // SILENT-OK: hard timeout cleanup
                let _ = child.wait(); // SILENT-OK: reap killed child
                panic!(
                    "command timed out after {}ms: {} {:?}",
                    timeout.as_millis(),
                    bin.display(),
                    args
                );
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(2)),
            Err(e) => panic!("try_wait failed: {e}"),
        }
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    if let Some(mut s) = child.stdout.take() {
        let _ = s.read_to_end(&mut stdout); // SILENT-OK: capture available stdout
    }
    if let Some(mut s) = child.stderr.take() {
        let _ = s.read_to_end(&mut stderr); // SILENT-OK: capture available stderr
    }
    CmdOutput {
        code: status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&stdout).into_owned(),
        stderr: String::from_utf8_lossy(&stderr).into_owned(),
        elapsed_ms,
    }
}

pub fn print_and_p50_ms(label: &str, mut samples: Vec<f64>) -> f64 {
    assert!(!samples.is_empty(), "no timing samples for {label}");
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let min = samples[0];
    let max = samples[n - 1];
    let p50 = samples[n / 2];
    let p95_idx = ((n.saturating_mul(95)) / 100).min(n - 1);
    let p95 = samples[p95_idx];
    println!("[latency:{label}] n={n} min={min:.2}ms p50={p50:.2}ms p95={p95:.2}ms max={max:.2}ms");
    p50
}

pub fn extract_git_sha(version_line: &str) -> String {
    let start = version_line
        .find('(')
        .unwrap_or_else(|| panic!("version output missing `(<sha>)`: {version_line}"));
    let end = version_line
        .get(start + 1..)
        .and_then(|rest| rest.find(')'))
        .map(|rel| start + 1 + rel)
        .unwrap_or_else(|| panic!("version output missing closing `)`: {version_line}"));
    let sha = version_line[start + 1..end].trim().to_ascii_lowercase();
    assert!(
        sha.len() >= 7 && sha.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid embedded git SHA `{sha}` in `{version_line}`"
    );
    assert!(
        !matches!(sha.as_str(), "unknown" | "dev") && sha.bytes().any(|b| b != b'0'),
        "placeholder git SHA `{sha}` rejected"
    );
    sha
}

pub fn normalize_key_path(path: &Path) -> String {
    let canon = dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    canon.to_string_lossy().replace('\\', "/")
}

pub fn write_stores_registry(vestige_home: &Path, entries: &[(&Path, &str)]) {
    let reg_dir = vestige_home.join(".vestige");
    fs::create_dir_all(&reg_dir).expect("mkdir .vestige");
    let stores: Vec<Value> = entries
        .iter()
        .map(|(p, name)| {
            json!({
                "path": normalize_key_path(p),
                "name": name,
            })
        })
        .collect();
    let payload = serde_json::to_string_pretty(&json!({ "version": 1, "stores": stores }))
        .expect("serialize stores.json");
    fs::write(reg_dir.join("stores.json"), payload).expect("write stores.json");
}

pub fn seed_memory_via_stdio(
    mcp_bin: &Path,
    vestige_home: &Path,
    store_dir: &Path,
    repo_dir: &Path,
    file_rel: &str,
    content: &str,
    tags: &[&str],
) -> String {
    fs::create_dir_all(store_dir).expect("mkdir store");
    if !repo_dir.join(".git").exists() {
        let init = git_run(
            repo_dir,
            &["-c", "core.autocrlf=false", "-c", "core.eol=lf", "init"],
        );
        assert_eq!(init.code, 0, "seed git init failed: {}", init.stderr);
    }
    let seed_file = repo_dir.join(file_rel);
    if !seed_file.is_file() {
        if let Some(parent) = seed_file.parent() {
            fs::create_dir_all(parent).expect("mkdir seed file parent");
        }
        fs::write(
            &seed_file,
            "pub fn contract_seed() -> bool {\n    true\n}\n",
        )
        .expect("write seed file");
    }
    let add = git_run(repo_dir, &["add", "."]);
    assert_eq!(add.code, 0, "seed git add failed: {}", add.stderr);
    let status = git_run(repo_dir, &["status", "--porcelain"]);
    if !status.stdout.trim().is_empty() {
        let commit = git_run(repo_dir, &["commit", "-m", "contract seed"]);
        assert_eq!(commit.code, 0, "seed git commit failed: {}", commit.stderr);
    }

    let mut cmd = base_cmd(mcp_bin, vestige_home);
    cmd.arg("--data-dir")
        .arg(store_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn vestige-mcp stdio");
    let mut stdin = child.stdin.take().expect("mcp stdin");
    let stdout = child.stdout.take().expect("mcp stdout");
    let mut reader = BufReader::new(stdout);

    let init_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": { "name": "vestige-contract", "version": "1.0" }
        }
    });
    writeln!(stdin, "{init_req}").expect("write init");
    writeln!(
        stdin,
        "{}",
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" })
    )
    .expect("write initialized");
    stdin.flush().expect("flush init");
    let mut line = String::new();
    let _ = reader.read_line(&mut line).expect("read init reply");

    let read_remember_id = |reader: &mut BufReader<std::process::ChildStdout>,
                            target_id: u64,
                            buf: &mut String|
     -> (String, String) {
        let mut found = String::new();
        let mut reply = String::new();
        for _ in 0..16 {
            buf.clear();
            let n = reader.read_line(buf).expect("read mcp line");
            if n == 0 {
                break;
            }
            let Ok(val) = serde_json::from_str::<Value>(buf.trim()) else {
                continue;
            };
            if val.get("id") == Some(&json!(target_id)) {
                reply = buf.trim().to_string();
                let text = val
                    .pointer("/result/content/0/text")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if let Ok(inner) = serde_json::from_str::<Value>(text)
                    && let Some(id) = inner
                        .get("id")
                        .or_else(|| inner.pointer("/node/id"))
                        .and_then(Value::as_str)
                {
                    found = id.to_string();
                } else if let Some(idx) = text.find("mem-") {
                    let tail = &text[idx..];
                    found = tail
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '-')
                        .collect();
                }
                break;
            }
        }
        (found, reply)
    };

    let genesis_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "fossilize",
            "arguments": {
                "action": "save",
                "node_type": "fact",
                "tags": ["contract-genesis"],
                "source": "contract-seed",
                "evidence": "Contract harness genesis anchor for live verification.",
                "implication": "Anchors decision lineage in the temporary contract store.",
                "content": "Contract harness genesis anchor for deterministic live test store."
            }
        }
    });
    writeln!(stdin, "{genesis_req}").expect("write genesis remember");
    stdin.flush().expect("flush genesis remember");
    let (genesis_id, genesis_reply) = read_remember_id(&mut reader, 2, &mut line);

    let (id_out, last_reply) = if genesis_id.is_empty() {
        (String::new(), genesis_reply.clone())
    } else {
        let save_req = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "fossilize",
                "arguments": {
                    "action": "save",
                    "node_type": "decision",
                    "repo_path": normalize_key_path(repo_dir),
                    "files": [file_rel],
                    "tags": tags,
                    "content": content,
                    "links": [{ "kind": "derived_from", "to": genesis_id }],
                    "decision_why": {
                        "root_cause": "Contract seed invariant for deterministic live testing.",
                        "invariant": "Keep the guarded invariant intact across edits.",
                        "rejected_alternatives": [{
                            "alternative": "parsed_count.max(1)",
                            "why_rejected": "Clamping zero to one forges an executed test run."
                        }],
                        "verification": "vestige-contract-tests gate check."
                    }
                }
            }
        });
        writeln!(stdin, "{save_req}").expect("write remember");
        stdin.flush().expect("flush remember");
        read_remember_id(&mut reader, 3, &mut line)
    };
    drop(stdin);
    let _ = child.kill(); // SILENT-OK: end stdio seed session cleanly
    let _ = child.wait(); // SILENT-OK: reap seeded mcp process
    let mut stderr_text = String::new();
    if let Some(mut err) = child.stderr.take() {
        let _ = std::io::Read::read_to_string(&mut err, &mut stderr_text); // SILENT-OK: diagnostic only
    }
    assert!(
        !genesis_id.is_empty(),
        "remember genesis seed did not return mem- id; reply={genesis_reply}; stderr={stderr_text}"
    );
    assert!(
        !id_out.is_empty(),
        "remember seed did not return mem- id; reply={last_reply}; stderr={stderr_text}"
    );
    id_out
}

pub fn git_run(repo: &Path, args: &[&str]) -> CmdOutput {
    let mut cmd = Command::new("git");
    cmd.args(args)
        .current_dir(repo)
        .env_clear()
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_AUTHOR_NAME", "Contract")
        .env("GIT_AUTHOR_EMAIL", "contract@vestige.local")
        .env("GIT_COMMITTER_NAME", "Contract")
        .env("GIT_COMMITTER_EMAIL", "contract@vestige.local")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    let keys: &[&str] = &["PATH", "SYSTEMROOT", "COMSPEC", "TEMP", "TMP"];
    #[cfg(not(windows))]
    let keys: &[&str] = &["PATH", "TMPDIR"];
    for key in keys {
        if let Some(val) = std::env::var_os(key) {
            cmd.env(key, val);
        }
    }
    let out = cmd.output().expect("run git");
    CmdOutput {
        code: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        elapsed_ms: 0.0,
    }
}

pub fn is_denied(stdout: &str, stderr: &str, code: i32) -> bool {
    if code == 2 {
        return true;
    }
    let joined = format!("{stdout}\n{stderr}");
    joined.contains("\"permissionDecision\":\"deny\"")
        || joined.contains("\"permissionDecision\": \"deny\"")
        || joined.contains("\"decision\":\"block\"")
        || joined.contains("\"decision\": \"block\"")
        || joined.contains("Vestige gate (")
}
