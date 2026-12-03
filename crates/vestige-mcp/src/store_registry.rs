//! Global registry of Strata store directories (`~/.vestige/stores.json`).
//!
//! Whenever `vestige-mcp` opens a `--data-dir <dir>` (or default store), it
//! registers that path atomically in `~/.vestige/stores.json` so hook bridges
//! (such as `agy-bridge.cjs`) can discover every isolated store automatically
//! without manual config edits.

use chrono::Utc;
use directories::BaseDirs;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Environment variable overriding the global stores registry file path (useful for tests).
pub const STORES_REGISTRY_ENV: &str = "VESTIGE_STORES_REGISTRY";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StoreEntry {
    pub path: String,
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

fn default_version() -> u32 {
    1
}

/// Default path to `~/.vestige/stores.json` (or `VESTIGE_STORES_REGISTRY` if set).
pub fn default_registry_path() -> Option<PathBuf> {
    if let Ok(override_path) = std::env::var(STORES_REGISTRY_ENV) {
        let trimmed = override_path.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    BaseDirs::new().map(|dirs| dirs.home_dir().join(".vestige").join("stores.json"))
}

fn strip_windows_verbatim(path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        let s = path.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path.to_path_buf()
}

fn normalize_store_path(path: &Path) -> PathBuf {
    let resolved = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    strip_windows_verbatim(&resolved)
}

fn comparison_key(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches(['/', '\\']);
    #[cfg(windows)]
    {
        trimmed.replace('/', "\\").to_lowercase()
    }
    #[cfg(not(windows))]
    {
        trimmed.to_string()
    }
}

fn is_ephemeral_temp_path(path: &Path) -> bool {
    let temp = normalize_store_path(&std::env::temp_dir());
    let norm = normalize_store_path(path);
    let temp_key = comparison_key(&temp.to_string_lossy());
    let norm_key = comparison_key(&norm.to_string_lossy());
    if !temp_key.is_empty() && (norm_key == temp_key || norm_key.starts_with(&format!("{temp_key}{}", std::path::MAIN_SEPARATOR))) {
        return true;
    }
    norm_key.contains("tmp") && (norm_key.contains("vestige-test") || norm_key.contains("bountry-"))
}

/// Derive a readable short tag name for a Strata store directory.
pub fn derive_store_name(store_dir: &Path) -> String {
    let base = store_dir
        .file_name()
        .map_or_else(|| "store".to_string(), |s| s.to_string_lossy().into_owned());
    let lower = base.to_ascii_lowercase();
    let Some(parent) = store_dir.parent() else {
        return base;
    };
    if lower == "store" || lower == "strata" || lower == ".vestige" {
        let parent_name = parent
            .file_name()
            .map_or_default(|s| s.to_string_lossy().into_owned());
            if parent_name.eq_ignore_ascii_case(".vestige") {
                if let Some(grand) = parent.parent().and_then(|p| p.file_name()) {
                    let g = grand.to_string_lossy().to_string();
                    // Home directory `~/.vestige/store` -> "default"
                    if let Some(home) = BaseDirs::new()
                        && comparison_key(&parent.parent().unwrap_or(parent).to_string_lossy())
                            == comparison_key(&home.home_dir().to_string_lossy())
                    {
                        return "default".to_string();
                    }
                    if !g.is_empty() {
                        return g;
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

fn parse_registry_bytes(raw: &str) -> StoreRegistryFile {
    if let Ok(parsed) = serde_json::from_str::<StoreRegistryFile>(raw) {
        return parsed;
    }
    // Tolerate a plain JSON array of path strings or mixed entries.
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) {
        let arr = val
            .as_array()
            .or_else(|| val.get("stores").and_then(|v| v.as_array()));
        if let Some(items) = arr {
            let mut stores = Vec::new();
            for item in items {
                if let Some(p) = item.as_str() {
                    let pb = PathBuf::from(p);
                    stores.push(StoreEntry {
                        path: p.to_string(),
                        name: derive_store_name(&pb),
                        repo_path: None,
                        last_seen: None,
                    });
                } else if let Ok(entry) = serde_json::from_value::<StoreEntry>(item.clone()) {
                    stores.push(entry);
                }
            }
            return StoreRegistryFile { version: 1, stores };
        }
    }
    StoreRegistryFile {
        version: 1,
        stores: Vec::new(),
    }
}

/// Register `store_dir` in the specified registry file (or `~/.vestige/stores.json`).
/// Returns `Ok(true)` if the registry was written, `Ok(false)` if skipped (e.g., ephemeral temp dir).
pub fn register_store_at(store_dir: &Path, registry_path: &Path, allow_temp: bool) -> io::Result<bool> {
    if !allow_temp && is_ephemeral_temp_path(store_dir) {
        return Ok(false);
    }

    let norm_dir = normalize_store_path(store_dir);
    let display_path = norm_dir.to_string_lossy().to_string();
    let target_key = comparison_key(&display_path);
    let derived_name = derive_store_name(&norm_dir);
    let now = Utc::now().to_rfc3339();

    let mut reg = fs::read_to_string(registry_path).map_or_else(
        |_| StoreRegistryFile {
            version: 1,
            stores: Vec::new(),
        },
        |raw| parse_registry_bytes(&raw),
    );
    reg.version = 1;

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
    let tmp_name = format!(
        "{}.{}.tmp",
        registry_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("stores.json"),
        std::process::id()
    );
    let tmp_path = registry_path.with_file_name(tmp_name);
    fs::write(&tmp_path, format!("{body}\n"))?;
    // On Windows fs::rename fails if target exists; remove/replace cleanly.
    if let Err(rename_err) = fs::rename(&tmp_path, registry_path) {
        let _ = fs::remove_file(registry_path);
        if fs::rename(&tmp_path, registry_path).is_err() {
            let _ = fs::remove_file(&tmp_path);
            return Err(rename_err);
        }
    }
    Ok(true)
}

/// Best-effort registration into the global `~/.vestige/stores.json` (or `VESTIGE_STORES_REGISTRY`).
pub fn register_store(store_dir: &Path) -> io::Result<bool> {
    let explicit_env = std::env::var(STORES_REGISTRY_ENV)
        .is_ok_and(|v| !v.trim().is_empty());
    let Some(reg_path) = default_registry_path() else {
        return Ok(false);
    };
    register_store_at(store_dir, &reg_path, explicit_env)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn registers_multiple_stores_and_dedupes_preserving_metadata() {
        let tmp = TempDir::new().unwrap();
        let reg_path = tmp.path().join("stores.json");
        let store_a = tmp.path().join("stara-strata-store");
        let store_b = tmp.path().join("bounty-store");
        fs::create_dir_all(&store_a).unwrap();
        fs::create_dir_all(&store_b).unwrap();

        assert!(register_store_at(&store_a, &reg_path, true).unwrap());
        assert!(register_store_at(&store_b, &reg_path, true).unwrap());

        // Inject custom repoPath on store_a and verify re-registration preserves it.
        let mut reg: StoreRegistryFile =
            serde_json::from_str(&fs::read_to_string(&reg_path).unwrap()).unwrap();
        assert_eq!(reg.stores.len(), 2);
        assert_eq!(reg.stores[0].name, "stara-strata-store");
        assert_eq!(reg.stores[1].name, "bounty-store");
        reg.stores[0].repo_path = Some("/repos/stara".to_string());
        fs::write(&reg_path, serde_json::to_string_pretty(&reg).unwrap()).unwrap();

        assert!(register_store_at(&store_a, &reg_path, true).unwrap());
        let after: StoreRegistryFile =
            serde_json::from_str(&fs::read_to_string(&reg_path).unwrap()).unwrap();
        assert_eq!(after.stores.len(), 2);
        assert_eq!(after.stores[0].repo_path.as_deref(), Some("/repos/stara"));
        assert!(after.stores[0].last_seen.is_some());
    }

    #[test]
    fn skips_ephemeral_temp_dirs_when_allow_temp_is_false() {
        let tmp = TempDir::new().unwrap();
        let reg_path = tmp.path().join("stores.json");
        let store = tmp.path().join("ephemeral-store");
        fs::create_dir_all(&store).unwrap();

        assert!(!register_store_at(&store, &reg_path, false).unwrap());
        assert!(!reg_path.exists());
    }

    #[test]
    fn derives_repo_name_for_repo_local_dot_vestige_store() {
        let tmp = TempDir::new().unwrap();
        let repo_store = tmp.path().join("stara-app").join(".vestige").join("store");
        fs::create_dir_all(&repo_store).unwrap();
        assert_eq!(derive_store_name(&repo_store), "stara-app");
    }
}
