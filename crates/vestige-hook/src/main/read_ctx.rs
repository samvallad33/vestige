use super::{Path, PathBuf, Value, fs, sha256_hex};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

type OfflineLessonsEntry = (u64, u128, Vec<OfflineLesson>);
static OFFLINE_LESSONS_CACHE: OnceLock<Mutex<HashMap<PathBuf, OfflineLessonsEntry>>> =
    OnceLock::new();

#[derive(Clone, Debug)]
struct OfflineLesson {
    id: String,
    file: String,
    invariant: String,
}

fn agy_steps_path(data_dir: &Path, session_id: &str) -> PathBuf {
    let key = if session_id.trim().is_empty() {
        "default"
    } else {
        session_id.trim()
    };
    let hash = sha256_hex(key.as_bytes());
    let name = format!("{}.txt", hash.get(..16).unwrap_or(&hash));
    data_dir.join("reflex").join("agy_steps").join(name)
}

const STATE_LOCK_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(250);
const STATE_LOCK_POLL: std::time::Duration = std::time::Duration::from_millis(5);

fn with_state_lock<T>(path: &Path, f: impl FnOnce() -> T) -> Option<T> {
    if let Some(parent) = path.parent()
        && let Err(err) = fs::create_dir_all(parent)
    {
        eprintln!("vestige-hook: failed creating reflex state dir: {err}");
        return None;
    }
    let lock_path = path.with_extension("lock");
    let file = match fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
    {
        Ok(file) => file,
        Err(err) => {
            eprintln!(
                "vestige-hook: failed opening {}: {err}",
                lock_path.display()
            );
            return None;
        }
    };
    let deadline = std::time::Instant::now() + STATE_LOCK_TIMEOUT;
    loop {
        match file.try_lock() {
            Ok(()) => {
                let out = f();
                drop(file);
                return Some(out);
            }
            Err(fs::TryLockError::WouldBlock) => {
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                if remaining.is_zero() {
                    eprintln!(
                        "vestige-hook: timed out locking {} after {}ms",
                        lock_path.display(),
                        STATE_LOCK_TIMEOUT.as_millis()
                    );
                    return None;
                }
                std::thread::sleep(STATE_LOCK_POLL.min(remaining));
            }
            Err(fs::TryLockError::Error(err)) => {
                eprintln!(
                    "vestige-hook: failed locking {}: {err}",
                    lock_path.display()
                );
                return None;
            }
        }
    }
}

/// Detects Antigravity context compaction when `initialNumSteps` shrinks compared
/// to the last recorded trajectory length for this session.
pub(super) fn detect_agy_compaction_reset(
    data_dir: &Path,
    session_id: &str,
    initial_num_steps: u64,
) -> bool {
    if session_id.trim().is_empty() {
        return false;
    }
    let path = agy_steps_path(data_dir, session_id);
    with_state_lock(&path, || {
        let prev = match fs::read_to_string(&path) {
            Ok(raw) => match raw.trim().parse::<u64>() {
                Ok(v) => Some(v),
                Err(err) => {
                    eprintln!("vestige-hook: corrupt agy_steps value: {err}");
                    None
                }
            },
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
            Err(err) => {
                eprintln!("vestige-hook: failed reading agy_steps: {err}");
                None
            }
        };
        if let Err(err) = fs::write(&path, initial_num_steps.to_string()) {
            eprintln!("vestige-hook: failed writing agy_steps: {err}");
        }
        prev.is_some_and(|p| p > 0 && initial_num_steps < p)
    }).unwrap_or(false)
}

fn pending_read_ctx_path(data_dir: &Path, session_id: &str) -> PathBuf {
    let key = if session_id.trim().is_empty() {
        "default"
    } else {
        session_id.trim()
    };
    let hash = sha256_hex(key.as_bytes());
    let name = format!("{}.txt", hash.get(..16).unwrap_or(&hash));
    data_dir.join("reflex").join("pending_read_ctx").join(name)
}

fn cap_pending_ctx_head(combined: &str, max_bytes: usize) -> String {
    if combined.len() <= max_bytes {
        return combined.to_string();
    }
    let mut end = max_bytes.min(combined.len());
    while end > 0 && !combined.is_char_boundary(end) {
        end -= 1;
    }
    let prefix = combined.get(..end).unwrap_or("");
    if let Some(nl) = prefix.rfind('\n')
        && nl >= end.saturating_sub(512)
    {
        return prefix.get(..nl).unwrap_or(prefix).to_string();
    }
    prefix.to_string()
}

pub(super) fn queue_pending_read_ctx(data_dir: &Path, session_id: &str, ctx: &str) {
    let trimmed = ctx.trim();
    if trimmed.is_empty() || session_id.trim().is_empty() {
        return;
    }
    let path = pending_read_ctx_path(data_dir, session_id);
    let _ = with_state_lock(&path, || {
        let existing = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(err) => {
                eprintln!("vestige-hook: failed reading pending_read_ctx: {err}");
                return;
            }
        };
        if existing.contains(trimmed) {
            return;
        }
        let is_priority = trimmed.contains("COMPACT") || trimmed.contains("OP-AMNESIA-LOCK");
        let combined = if existing.is_empty() {
            trimmed.to_string()
        } else if is_priority {
            format!("{trimmed}\n{existing}")
        } else {
            format!("{existing}\n{trimmed}")
        };
        let capped = cap_pending_ctx_head(&combined, 4_000);
        if let Err(err) = fs::write(&path, capped) {
            eprintln!("vestige-hook: failed writing pending_read_ctx: {err}");
        }
    });
}

pub(super) fn drain_pending_read_ctx(data_dir: &Path, session_id: &str) -> Option<String> {
    if session_id.trim().is_empty() {
        return None;
    }
    let path = pending_read_ctx_path(data_dir, session_id);
    with_state_lock(&path, || {
        let raw = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return None,
            Err(err) => {
                eprintln!("vestige-hook: failed reading pending_read_ctx: {err}");
                return None;
            }
        };
        if let Err(err) = fs::remove_file(&path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!("vestige-hook: failed removing drained pending_read_ctx: {err}");
        }
        let trimmed = raw.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    }).flatten()
}

fn load_offline_lessons_cached(data_dir: &Path) -> Vec<OfflineLesson> {
    let path = data_dir.join("rules").join("offline_lessons.json");
    let meta = match fs::metadata(&path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(err) => {
            eprintln!("vestige-hook: failed stating offline_lessons.json: {err}");
            return Vec::new();
        }
    };
    let len = meta.len();
    let mtime_ns = match meta.modified() {
        Ok(t) => match t.duration_since(std::time::UNIX_EPOCH) {
            Ok(d) => d.as_nanos(),
            Err(_) => 0,
        },
        Err(_) => 0,
    };
    let cache = OFFLINE_LESSONS_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some((clen, cmtime, items)) = guard.get(&path)
        && *clen == len
        && *cmtime == mtime_ns
    {
        return items.clone();
    }
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("vestige-hook: failed reading offline_lessons.json: {err}");
            return Vec::new();
        }
    };
    let parsed: Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("vestige-hook: failed parsing offline_lessons.json: {err}");
            return Vec::new();
        }
    };
    let items: Vec<OfflineLesson> = parsed
        .get("lessons")
        .and_then(Value::as_array)
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(|e| {
                    let id = e.get("id").and_then(Value::as_str)?.trim().to_string();
                    let file = e
                        .get("file")
                        .and_then(Value::as_str)?
                        .trim()
                        .replace('\\', "/");
                    let invariant = e
                        .get("invariant")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    if id.is_empty() || file.is_empty() {
                        None
                    } else {
                        Some(OfflineLesson {
                            id,
                            file,
                            invariant,
                        })
                    }
                })
                .collect()
        });
    if let Ok(mut guard) = cache.lock() {
        if guard.len() > 16 {
            guard.clear();
        }
        guard.insert(path, (len, mtime_ns, items.clone()));
    }
    items
}

pub(super) fn offline_read_receipts_for_paths(data_dir: &Path, paths: &[String]) -> Option<String> {
    if paths.is_empty() {
        return None;
    }
    let lessons = load_offline_lessons_cached(data_dir);
    if lessons.is_empty() {
        return None;
    }
    let norm_targets: Vec<String> = paths
        .iter()
        .map(|p| p.trim().replace('\\', "/").to_ascii_lowercase())
        .filter(|p| !p.is_empty())
        .collect();
    let mut hits = Vec::new();
    let mut seen = Vec::new();
    for lesson in lessons {
        let lf = lesson.file.to_ascii_lowercase();
        let matched = norm_targets
            .iter()
            .any(|t| t == &lf || t.ends_with(&format!("/{lf}")) || lf.ends_with(&format!("/{t}")));
        if matched && !seen.contains(&lesson.id) {
            seen.push(lesson.id.clone());
            let mut summary: String = lesson.invariant.chars().take(160).collect();
            if lesson.invariant.chars().count() > 160 {
                summary.push_str("...");
            }
            if summary.is_empty() {
                hits.push(format!("{} [file:{}]", lesson.id, lesson.file));
            } else {
                hits.push(format!("{} [file:{}]: {summary}", lesson.id, lesson.file));
            }
            if hits.len() >= 3 {
                break;
            }
        }
    }
    (!hits.is_empty()).then(|| format!("Vestige Read-Path Receipts: {}", hits.join(" | ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_read_ctx_preserves_compaction_headers_under_cap()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let header = "Vestige Reflex [COMPACT-DETECT]: OP-AMNESIA-LOCK armed.";
        queue_pending_read_ctx(dir.path(), "sess-cap", header);
        let noise = "read-receipt-line ".repeat(300);
        queue_pending_read_ctx(dir.path(), "sess-cap", &noise);
        let drained = drain_pending_read_ctx(dir.path(), "sess-cap").unwrap_or_default();
        assert!(
            drained.starts_with(header),
            "lost compaction header: {drained}"
        );
        assert!(drained.len() <= 4_000);
        assert!(drain_pending_read_ctx(dir.path(), "sess-cap").is_none());
        Ok(())
    }

    #[test]
    fn gemini_and_copilot_dialect_contracts() {
        let gem_prompt = super::super::gate_cli::format_dispatch_context(
            "gemini",
            "UserPromptSubmit",
            "recall rules",
        );
        assert_eq!(
            gem_prompt
                .as_ref()
                .and_then(|v| v.pointer("/hookSpecificOutput/hookEventName"))
                .and_then(Value::as_str),
            Some("BeforeAgent")
        );
        let gem_post = super::super::gate_cli::format_dispatch_context(
            "gemini-cli",
            "PostToolUse",
            "paired fix",
        );
        assert_eq!(
            gem_post
                .as_ref()
                .and_then(|v| v.pointer("/hookSpecificOutput/hookEventName"))
                .and_then(Value::as_str),
            Some("AfterTool")
        );
        assert!(
            super::super::prompt_memory::attach_system_message_for_dialect(
                "copilot",
                "UserPromptSubmit",
                None,
                Some("offline fallback"),
            )
            .is_none()
        );
        assert!(
            super::super::prompt_memory::attach_system_message_for_dialect(
                "copilot",
                "PreCompact",
                None,
                Some("compaction msg"),
            )
            .is_none()
        );
    }
}
