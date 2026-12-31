//! Failure Pairing: records deterministic failure signatures (`fail-<sig>`),
//! links fixes via `closes` / `closed_by` edges when the command next succeeds,
//! surfaces prior fixes immediately, and checks for faded linked lessons off-path.

use super::*;

#[path = "pairing/classify.rs"]
mod classify;
#[path = "pairing/on_event.rs"]
mod on_event;
pub(in crate::tools::reflex) use classify::*;
pub(in crate::tools::reflex) use on_event::*;

pub(super) const MAX_FIXES: usize = 1000;
const OPEN_KEEP: usize = 32;
const EDITED_KEEP: usize = 20;
const EXTRA_KEEP: usize = 64;
const FADED_PCT: f64 = 50.0;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[allow(
    clippy::struct_field_names,
    reason = "persisted Fix record serializes field name 'fix'"
)]
pub(super) struct Fix {
    pub failure: String,
    pub fix: String,
    pub command: String,
    #[serde(default)]
    pub words: String,
    #[serde(default)]
    pub repo: String,
    pub files: Vec<String>,
    pub ts: String,
}

pub(super) fn repo_key(cwd: &str) -> String {
    let trimmed = cwd.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let root =
        super::witness::repo_root(Path::new(trimmed)).unwrap_or_else(|| PathBuf::from(trimmed));
    root.to_string_lossy()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_ascii_lowercase()
}

#[derive(Clone, Debug, Default)]
pub(super) struct OpenFailure {
    pub sig: String,
    pub node: String,
    pub extra_nodes: Vec<String>,
    pub tool: String,
    pub words: String,
    pub target: String,
    pub agent: String,
    pub edited: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Failure {
    pub tool: String,
    pub words: String,
    pub exit: Option<i64>,
    pub line: String,
    pub sig: String,
}

pub(super) fn is_shell(tool: &str) -> bool {
    vestige_hook::rules::is_shell_tool_name(tool)
}

fn segment(command: &str) -> Vec<String> {
    for part in command.split(['&', '|', ';', '\n']) {
        let words: Vec<String> = part
            .split_whitespace()
            .skip_while(|w| w.contains('=') && !w.starts_with('-') && !w.contains('/'))
            .map(str::to_string)
            .collect();
        match words.first().map(String::as_str) {
            None | Some("cd" | "pushd" | "export" | "set" | "source" | ".") => {}
            Some(_) => return words,
        }
    }
    Vec::new()
}

fn program(word: &str) -> String {
    let cleaned = word.trim_matches(|c: char| matches!(c, '"' | '\''));
    let leaf = cleaned.rsplit(['/', '\\']).next().unwrap_or(cleaned);
    if leaf.len() > 4
        && leaf
            .get(leaf.len() - 4..)
            .is_some_and(|ext| ext.eq_ignore_ascii_case(".exe"))
    {
        leaf.get(..leaf.len() - 4).unwrap_or(leaf).to_string()
    } else {
        leaf.to_string()
    }
}

pub(super) fn words_of(tool: &str, command: &str) -> String {
    if !is_shell(tool) {
        return tool.to_string();
    }
    let seg = segment(command);
    let mut out = Vec::new();
    if let Some(first) = seg.first() {
        out.push(program(first));
    }
    if let Some(second) = seg.get(1)
        && !second.starts_with('-')
    {
        out.push(second.clone());
    }
    out.join(" ")
}

pub(super) fn mask(line: &str) -> String {
    line.split_whitespace()
        .map(|w| {
            if w.contains('/') || w.contains('\\') || w.starts_with('~') {
                "<path>".to_string()
            } else if w.len() >= 7 && w.chars().all(|c| c.is_ascii_hexdigit()) {
                "<hex>".to_string()
            } else if is_volatile_number(w) {
                w.chars()
                    .map(|c| if c.is_ascii_digit() { '#' } else { c })
                    .collect()
            } else {
                w.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Numbers that differ between two runs of one failure: timestamps, epoch
/// values, long ids and durations. Ports, status codes and error numbers are
/// what tell two failures apart, so they stay. Keeping a number can only cost a
/// match; masking it can hand back another failure's fix.
fn is_volatile_number(word: &str) -> bool {
    if word.chars().filter(char::is_ascii_digit).count() >= 6 {
        return true;
    }
    let bare = word.trim_end_matches([',', '.', ')', ']', ';', ':']);
    ["ms", "s"].iter().any(|unit| {
        bare.strip_suffix(unit).is_some_and(|number| {
            !number.is_empty() && number.chars().all(|c| c.is_ascii_digit() || c == '.')
        })
    })
}

pub(super) fn parse_exit_code_line(line: &str) -> Option<i64> {
    line.strip_prefix("Exit code ")
        .or_else(|| line.strip_prefix("Command exited with code "))?
        .trim()
        .trim_end_matches('.')
        .parse::<i64>()
        .ok()
}

pub(super) fn redact(command: &str) -> String {
    let mut after_bearer = false;
    let joined = command
        .split(' ')
        .map(|w| {
            let lower = w.to_lowercase();
            let hide = after_bearer
                || [
                    "token=",
                    "secret=",
                    "password=",
                    "passwd=",
                    "apikey=",
                    "api_key=",
                    "key=",
                ]
                .iter()
                .any(|k| lower.contains(k))
                || (w.len() >= 32
                    && w.chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
                    && w.chars().any(|c| c.is_ascii_digit())
                    && w.chars().any(|c| c.is_ascii_uppercase()));
            after_bearer = lower
                .trim_matches(|c| c == '"' || c == '\'')
                .ends_with("bearer");
            if hide { "<redacted>" } else { w }
        })
        .collect::<Vec<_>>()
        .join(" ");
    trim_chars(&joined, 300)
}

fn find_dotgit(cwd: &str) -> Option<(PathBuf, PathBuf)> {
    if cwd.is_empty() {
        return None;
    }
    let mut dir = PathBuf::from(cwd);
    for _ in 0..12 {
        let dotgit = dir.join(".git");
        if dotgit.is_file() || dotgit.is_dir() {
            return Some((dir, dotgit));
        }
        if !dir.pop() {
            return None;
        }
    }
    None
}

pub(super) fn git_head(cwd: &str) -> Option<String> {
    let (dir, dotgit) = find_dotgit(cwd)?;
    if dotgit.is_file() {
        let text = std::fs::read_to_string(&dotgit).ok()?;
        let gitdir = text.strip_prefix("gitdir:")?.trim();
        let resolved = if Path::new(gitdir).is_absolute() {
            PathBuf::from(gitdir)
        } else {
            dir.join(gitdir)
        };
        return head_in(&resolved);
    }
    head_in(&dotgit)
}

pub(super) fn git_root(cwd: &str) -> Option<String> {
    find_dotgit(cwd).map(|(dir, _)| dir.to_string_lossy().to_string())
}

fn head_in(gitdir: &Path) -> Option<String> {
    let head = std::fs::read_to_string(gitdir.join("HEAD")).ok()?;
    let head = head.trim();
    let sha = match head.strip_prefix("ref:") {
        None => head.to_string(),
        Some(r) => {
            let r = r.trim();
            let common = std::fs::read_to_string(gitdir.join("commondir"))
                .ok()
                .map_or_else(|| gitdir.to_path_buf(), |c| gitdir.join(c.trim()));
            std::fs::read_to_string(gitdir.join(r))
                .or_else(|_| std::fs::read_to_string(common.join(r)))
                .map(|s| s.trim().to_string())
                .ok()
                .or_else(|| {
                    std::fs::read_to_string(common.join("packed-refs"))
                        .ok()?
                        .lines()
                        .find(|l| l.ends_with(r))
                        .and_then(|l| l.split_whitespace().next())
                        .map(str::to_string)
                })?
        }
    };
    (sha.len() >= 12 && is_hex(&sha)).then(|| trim_chars(&sha, 12))
}

fn pairing_tags(inp: &Input, kind: &str, sig: &str) -> Vec<String> {
    let mut tags = vec![
        format!("{kind}-{sig}"),
        if kind == "fail" {
            "reflex-failure".to_string()
        } else {
            "reflex-fix".to_string()
        },
        session_tag(&inp.session),
    ];
    if let Some(root) = git_root(&inp.cwd) {
        tags.push(format!("repo:{root}"));
    }
    if !inp.agent.is_empty() {
        tags.push(format!("agent:{}", inp.agent));
    }
    tags
}

fn failure_item(
    inp: &Input,
    f: &Failure,
    last_write: Option<&str>,
    reopen_of: Option<&str>,
) -> Value {
    let short_sess = trim_chars(&inp.session, 8);
    let mut content = format!(
        "TOOL FAILURE, recorded by Reflex. When: {} UTC. Session {}{}. Tool: {}. Ran: {}. \
         Error: {}. Exit code: {}. Working directory: {}. Git HEAD: {}. Call {}. Signature fail-{}: \
         the same failure again carries the same tag, so recall(handle='fail-{}') lists every time it happened.",
        now_rfc3339_secs(),
        or_unknown(&short_sess),
        if inp.agent.is_empty() {
            String::new()
        } else {
            format!(", subagent {}", inp.agent)
        },
        f.tool,
        if inp.command.is_empty() {
            f.words.clone()
        } else {
            format!("`{}`", redact(&inp.command))
        },
        f.line,
        f.exit.map_or_else(|| "none".to_string(), |e| e.to_string()),
        or_unknown(&inp.cwd),
        git_head(&inp.cwd).unwrap_or_else(|| "none".into()),
        or_unknown(&inp.call),
        f.sig,
        f.sig,
    );
    let mut links = Vec::new();
    if let Some(w) = last_write {
        let _ = write!(
            content,
            " Derived from {w}, the last memory this session wrote."
        );
        links.push(json!({"kind": "derived_from", "to": w}));
    }
    if let Some(fix) = reopen_of {
        let _ = write!(
            content,
            " Reopened the fix {fix} on the same exact handle fail-{} after a later failure.",
            f.sig
        );
        links.push(json!({"kind": "reopened", "to": fix}));
    }
    json!({
        "node_type": "event",
        "tags": pairing_tags(inp, "fail", &f.sig),
        "source": format!("reflex {VERSION}, PostToolUseFailure {}", inp.call),
        "links": links,
        "content": content,
    })
}

fn fix_item(inp: &Input, open: &OpenFailure) -> Value {
    let files = if open.edited.is_empty() {
        "none, so the same command simply succeeded on a later try".to_string()
    } else {
        open.edited.join(", ")
    };
    let mut links = vec![json!({"kind": "closes", "to": open.node})];
    for extra in &open.extra_nodes {
        if extra != &open.node {
            links.push(json!({"kind": "closes", "to": extra}));
        }
    }
    let short_sess = trim_chars(&inp.session, 8);
    json!({
        "node_type": "event",
        "tags": pairing_tags(inp, "fix", &open.sig),
        "source": format!("reflex {VERSION}, PostToolUse {}", inp.call),
        "links": links,
        "content": format!(
            "FIX, recorded by Reflex. When: {} UTC. The failure {} (signature fail-{}) was followed by \
             the same {} call succeeding in session {}. Command that worked: {}. Files edited in between: {}.",
            now_rfc3339_secs(),
            open.node,
            open.sig,
            open.words,
            or_unknown(&short_sess),
            if inp.command.is_empty() {
                open.words.clone()
            } else {
                format!("`{}`", redact(&inp.command))
            },
            files,
        ),
    })
}

async fn stored_fix(ctx: &Ctx<'_>, sig: &str) -> Option<(String, String, String)> {
    let out = super::super::recall::execute(
        ctx.storage,
        ctx.cognitive,
        ctx.output_config,
        Some(json!({"handle": format!("fail-{sig}"), "detail_level": "summary", "limit": 20})),
    )
    .await
    .ok()?;
    out.get("neighbors")?.as_array()?.iter().find_map(|n| {
        (v_str(n, &["link_type"]) == Some("closed_by")).then(|| {
            let failure = v_str(n, &["from"]).unwrap_or("").to_string();
            let fix = v_str(n, &["to"]).unwrap_or("").to_string();
            let content = trim_chars(
                n.pointer("/node/content")
                    .and_then(Value::as_str)
                    .unwrap_or(""),
                220,
            );
            (failure, fix, content)
        })
    })
}

#[derive(Default)]
pub(super) struct Paired {
    pub wrote: Vec<Value>,
    pub tell: Vec<String>,
}

pub(super) fn faded_lessons(walk: &Value) -> Vec<(String, f64, String)> {
    walk.get("forgotten_lessons")
        .and_then(Value::as_array)
        .map_or_default(|rows| {
            rows.iter()
                .filter_map(|r| {
                    let id = v_str(r, &["lesson_id"])?.to_string();
                    let pct = r.get("retention_pct").and_then(Value::as_f64)?;
                    let preview = trim_chars(v_str(r, &["content_preview"]).unwrap_or(""), 96);
                    (pct < FADED_PCT).then_some((id, pct, preview))
                })
                .collect()
        })
}

fn spawn_lessons(
    global: &Arc<std::sync::Mutex<Global>>,
    ctx: &Ctx<'_>,
    session: String,
    failure: String,
) {
    if tokio::runtime::Handle::try_current().is_err() {
        return;
    }
    let global = Arc::clone(global);
    let storage = Arc::clone(ctx.storage);
    tokio::spawn(async move {
        let started = Instant::now();
        let walk = super::super::causal_walk::execute(
            &storage,
            Some(json!({
                "start_points": [{"kind": "logged_write", "node_id": failure}],
                "promote": false,
                "scan_limit": 20,
            })),
        )
        .await
        .unwrap_or_default();
        let causes: Vec<String> =
            walk.get("causes")
                .and_then(Value::as_array)
                .map_or_default(|c| {
                    c.iter()
                        .filter_map(|x| v_str(x, &["id"]).map(str::to_string))
                        .take(5)
                        .collect()
                });
        let lessons = super::super::forgotten_lesson::execute(
            &storage,
            Some(json!({"failure_id": failure, "scan_limit": 20})),
        )
        .await
        .unwrap_or_default();
        let faded = faded_lessons(&lessons);
        let pending = {
            let Ok(mut g) = global.lock() else {
                return;
            };
            let s = g.session(&session);
            for (id, pct, preview) in &faded {
                s.notes.push(format!(
                    "Reflex: the failure {failure} is linked to a lesson that has faded to {pct:.0}%: {id}, {preview}. \
                     recall(handle='{id}') reads it."
                ));
            }
            let inp = Input {
                event: "FailureWalk".into(),
                session,
                host: "reflex".into(),
                ..Input::default()
            };
            let faded_ids: Vec<&String> = faded.iter().map(|(id, _, _)| id).collect();
            prepare_ledger_write(
                &mut g,
                &inp,
                0,
                &[],
                &[],
                started.elapsed().as_millis(),
                json!({"failure": failure, "causes": causes, "fadedLessons": faded_ids}),
            )
        };
        if let Err(err) = flush_ledger_write(&pending) {
            tracing::error!(error = %err, "reflex pairing ledger write failed");
        }
    });
}
