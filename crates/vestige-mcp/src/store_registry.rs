//! Global registry of Strata store directories (`~/.vestige/stores.json`).

use chrono::Utc;
use directories::BaseDirs;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const STORES_REGISTRY_ENV: &str = "VESTIGE_STORES_REGISTRY";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StoreEntry {
    #[serde(alias = "data_dir")]
    pub path: String,
    #[serde(default)]
    pub name: String,
    #[serde(rename = "repoPath", default, skip_serializing_if = "Option::is_none")]
    pub repo_path: Option<String>,
    #[serde(rename = "lastSeen", default, skip_serializing_if = "Option::is_none")]
    pub last_seen: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct StoreRegistryFile {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub stores: Vec<StoreEntry>,
}

const fn default_version() -> u32 {
    1
}

pub fn vestige_home_dir() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("VESTIGE_HOME") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    BaseDirs::new().map(|dirs| dirs.home_dir().to_path_buf())
}

pub fn default_registry_path() -> Option<PathBuf> {
    if let Ok(override_path) = std::env::var(STORES_REGISTRY_ENV) {
        let trimmed = override_path.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    vestige_home_dir().map(|home| home.join(".vestige").join("stores.json"))
}

fn normalize_store_path(path: &Path) -> PathBuf {
    dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn comparison_key(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches(['/', '\\']);
    let fwd = trimmed.replace('\\', "/");
    #[cfg(windows)]
    {
        fwd.to_lowercase()
    }
    #[cfg(not(windows))]
    {
        fwd
    }
}

fn is_ephemeral_temp_path(path: &Path) -> bool {
    if std::env::var_os("VESTIGE_NO_REGISTER_STORE")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    {
        return true;
    }
    let temp_key = comparison_key(&normalize_store_path(&std::env::temp_dir()).to_string_lossy());
    let norm_key = comparison_key(&normalize_store_path(path).to_string_lossy());
    if !temp_key.is_empty()
        && (norm_key == temp_key || norm_key.starts_with(&format!("{temp_key}/")))
    {
        return true;
    }
    (norm_key.contains("tmp")
        && (norm_key.contains("vestige-test") || norm_key.contains("bounty-")))
        || norm_key.contains("vestige-live-test")
}

pub fn derive_store_name(store_dir: &Path) -> String {
    let base = store_dir
        .file_name()
        .map_or_else(|| "store".to_string(), |s| s.to_string_lossy().into_owned());
    let Some(parent) = store_dir.parent() else {
        return base;
    };
    if matches!(
        base.to_ascii_lowercase().as_str(),
        "store" | "strata" | ".vestige"
    ) {
        let parent_name = parent
            .file_name()
            .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        if parent_name.eq_ignore_ascii_case(".vestige") {
            if let Some(grand_dir) = parent.parent()
                && let Some(grand) = grand_dir.file_name()
            {
                if vestige_home_dir().is_some_and(|home| {
                    comparison_key(&grand_dir.to_string_lossy())
                        == comparison_key(&home.to_string_lossy())
                }) {
                    return "default".to_string();
                }
                let g = grand.to_string_lossy();
                if !g.is_empty() {
                    return g.into_owned();
                }
            }
            return "default".to_string();
        }
        if !parent_name.is_empty() {
            return parent_name;
        }
    }
    base
}

/// An error for any registry that cannot be rewritten without losing a store it names.
fn parse_registry_bytes(raw: &str) -> io::Result<StoreRegistryFile> {
    let invalid = |why: String| io::Error::new(io::ErrorKind::InvalidData, why);
    let val: serde_json::Value = serde_json::from_str(raw).map_err(|e| invalid(e.to_string()))?;
    let items = val
        .as_array()
        .or_else(|| val.get("stores").and_then(serde_json::Value::as_array))
        .ok_or_else(|| invalid("no list of stores".to_string()))?;
    let stores = items
        .iter()
        .map(|item| match item.as_str() {
            Some(p) => Ok(StoreEntry {
                path: p.to_string(),
                name: derive_store_name(Path::new(p)),
                repo_path: None,
                last_seen: None,
            }),
            None => serde_json::from_value::<StoreEntry>(item.clone())
                .map_err(|e| invalid(e.to_string())),
        })
        .collect::<io::Result<Vec<_>>>()?;
    Ok(StoreRegistryFile { version: 1, stores })
}

static REG_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub fn register_store_at(
    store_dir: &Path,
    registry_path: &Path,
    allow_temp: bool,
) -> io::Result<bool> {
    if !allow_temp && is_ephemeral_temp_path(store_dir) {
        return Ok(false);
    }

    let norm_dir = normalize_store_path(store_dir);
    let display_path = norm_dir.to_string_lossy().to_string();
    let target_key = comparison_key(&display_path);
    let derived_name = derive_store_name(&norm_dir);
    let now = Utc::now().to_rfc3339();

    if let Some(parent) = registry_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let lock_path = registry_path.with_extension("lock");
    let lock_file = fs::File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)?;
    lock_file.lock()?;

    // Only a missing registry starts an empty one: rewriting a broken one would drop the other stores.
    let mut reg = match fs::read_to_string(registry_path) {
        Ok(raw) => parse_registry_bytes(&raw)?,
        Err(err) if err.kind() == io::ErrorKind::NotFound => StoreRegistryFile {
            version: 1,
            stores: Vec::new(),
        },
        Err(err) => return Err(err),
    };

    if let Some(existing) = reg
        .stores
        .iter_mut()
        .find(|entry| comparison_key(&entry.path) == target_key)
    {
        existing.path = display_path;
        if existing.name.trim().is_empty() {
            existing.name = derived_name;
        }
        existing.last_seen = Some(now);
    } else {
        reg.stores.push(StoreEntry {
            path: display_path,
            name: derived_name,
            repo_path: None,
            last_seen: Some(now),
        });
    }

    if let Some(parent) = registry_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let body = serde_json::to_string_pretty(&reg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let seq = REG_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_name = format!(
        "{}.{}.{seq}.tmp",
        registry_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("stores.json"),
        std::process::id()
    );
    let tmp_path = registry_path.with_file_name(tmp_name);
    {
        use std::io::Write as _;
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(format!("{body}\n").as_bytes())?;
        f.sync_all()?;
    }
    let mut last_err = None;
    let mut renamed = false;
    let backoffs = [5u64, 10, 20, 40, 80, 160];
    for attempt in 0..=backoffs.len() {
        match fs::rename(&tmp_path, registry_path) {
            Ok(()) => {
                renamed = true;
                break;
            }
            Err(err)
                if attempt < backoffs.len()
                    && (err.kind() == io::ErrorKind::PermissionDenied
                        || matches!(err.raw_os_error(), Some(5 | 32 | 33))) =>
            {
                last_err = Some(err);
                if let Some(&delay_ms) = backoffs.get(attempt) {
                    std::thread::sleep(std::time::Duration::from_millis(delay_ms));
                }
            }
            Err(err) => {
                last_err = Some(err);
                break;
            }
        }
    }
    if !renamed {
        let _ = fs::remove_file(&tmp_path); // SILENT-OK: temp cleanup before returning rename error
        return Err(last_err.unwrap_or_else(|| io::Error::other("rename stores.json failed")));
    }
    Ok(true)
}

pub fn register_store(store_dir: &Path) -> io::Result<bool> {
    let explicit_env = std::env::var(STORES_REGISTRY_ENV).is_ok_and(|v| !v.trim().is_empty());
    let Some(reg_path) = default_registry_path() else {
        return Ok(false);
    };
    register_store_at(store_dir, &reg_path, explicit_env)
}

pub fn list_registered_store_dirs(exclude_primary: &Path) -> Vec<PathBuf> {
    let Some(reg_path) = default_registry_path() else {
        return Vec::new();
    };
    let Ok(raw) = fs::read_to_string(&reg_path) else {
        return Vec::new();
    };
    let Ok(reg) = parse_registry_bytes(&raw) else {
        return Vec::new();
    };
    let primary_key = comparison_key(&normalize_store_path(exclude_primary).to_string_lossy());
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    seen.insert(primary_key);
    for entry in reg.stores {
        let p = PathBuf::from(&entry.path);
        if !p.is_dir() {
            continue;
        }
        let key = comparison_key(&normalize_store_path(&p).to_string_lossy());
        if seen.insert(key) {
            out.push(p);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_broken_registry_is_left_alone() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let registry = dir.path().join("stores.json");
        for body in ["{not json", "{}", r#"{"stores":[{"name":"no path"}]}"#] {
            fs::write(&registry, body)?;
            let result = register_store_at(dir.path(), &registry, true);
            assert!(result.is_err(), "`{body}` was rewritten");
            assert_eq!(fs::read_to_string(&registry)?, body);
        }
        Ok(())
    }

    #[test]
    fn a_store_listed_without_a_name_survives_a_rewrite() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempfile::tempdir()?;
        let registry = dir.path().join("stores.json");
        fs::write(&registry, r#"{"stores":[{"path":"/other/store"}]}"#)?;
        register_store_at(dir.path(), &registry, true)?;
        let stores = parse_registry_bytes(&fs::read_to_string(&registry)?)?.stores;
        assert_eq!(stores.len(), 2);
        assert!(stores.iter().any(|s| s.path == "/other/store"));
        Ok(())
    }
}
