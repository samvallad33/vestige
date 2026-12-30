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
    if let Some(parent) = path.parent()
        && let Err(err) = fs::create_dir_all(parent)
    {
        eprintln!("vestige-hook: failed creating agy_steps dir: {err}");
    } else if let Err(err) = fs::write(&path, initial_num_steps.to_string()) {
        eprintln!("vestige-hook: failed writing agy_steps: {err}");
    }
    prev.is_some_and(|p| p > 0 && initial_num_steps < p)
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

pub(super) fn queue_pending_read_ctx(data_dir: &Path, session_id: &str, ctx: &str) {
    let trimmed = ctx.trim();
    if trimmed.is_empty() || session_id.trim().is_empty() {
        return;
    }
    let path = pending_read_ctx_path(data_dir, session_id);
    if let Some(parent) = path.parent()
        && let Err(err) = fs::create_dir_all(parent)
    {
        eprintln!("vestige-hook: failed creating pending_read_ctx dir: {err}");
        return;
    }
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
    let mut combined = if existing.is_empty() {
        trimmed.to_string()
    } else {
        format!("{existing}\n{trimmed}")
    };
    if combined.len() > 4_000 {
        let mut cut = combined.len() - 4_000;
        while cut < combined.len() && !combined.is_char_boundary(cut) {
            cut += 1;
        }
        combined = combined.get(cut..).unwrap_or("").to_string();
    }
    if let Err(err) = fs::write(&path, combined) {
        eprintln!("vestige-hook: failed writing pending_read_ctx: {err}");
    }
}

pub(super) fn drain_pending_read_ctx(data_dir: &Path, session_id: &str) -> Option<String> {
    if session_id.trim().is_empty() {
        return None;
    }
    let path = pending_read_ctx_path(data_dir, session_id);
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
