//! The registry of other store directories (`~/.vestige/stores.json`). A registry that is there but
//! cannot be read or understood is an error: the rules of its stores would silently stop applying.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

use super::store::{RuleStoreError, env_non_empty, holds_vestige_store};

/// The registry is there but cannot be used. `dirs` holds the stores that could still be resolved, so
/// read-only calls keep their rules. Every call that can change something must be denied.
#[derive(Debug)]
pub struct UnreadableRegistry {
    pub dirs: Vec<PathBuf>,
    pub error: RuleStoreError,
}

/// Store directories other than the primary one. A missing registry names none.
pub fn try_discover_registered_store_dirs(
    home_dir: &Path,
) -> Result<Vec<PathBuf>, UnreadableRegistry> {
    let registry = env_non_empty("VESTIGE_STORES_REGISTRY")
        .map_or_else(|| home_dir.join(".vestige/stores.json"), PathBuf::from);
    let mut dirs = Vec::new();
    let read = read_registry(&registry, &mut dirs);
    let legacy = home_dir.join(".vestige/store");
    if holds_vestige_store(&legacy) && !dirs.contains(&legacy) {
        dirs.push(legacy);
    }
    match read {
        Ok(()) => Ok(dirs),
        Err(error) => Err(UnreadableRegistry { dirs, error }),
    }
}

/// Adds every store the registry names to `dirs`. A bad entry does not stop the ones after it.
fn read_registry(registry: &Path, dirs: &mut Vec<PathBuf>) -> Result<(), RuleStoreError> {
    let name = registry.display();
    let raw = match fs::read_to_string(registry) {
        Ok(raw) => raw,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => {
            return Err(RuleStoreError::IoError(format!(
                "read {name} failed: {err}"
            )));
        }
    };
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| RuleStoreError::CorruptJson(format!("{name}: {e}")))?;
    let Some(items) = val
        .as_array()
        .or_else(|| val.get("stores").and_then(Value::as_array))
    else {
        return Err(RuleStoreError::CorruptJson(format!(
            "{name}: no list of stores"
        )));
    };
    let mut broken = Ok(());
    for item in items {
        let Some(path) = item
            .as_str()
            .or_else(|| item.get("path").and_then(Value::as_str))
            .or_else(|| item.get("data_dir").and_then(Value::as_str))
            .filter(|s| !s.trim().is_empty())
        else {
            broken = Err(RuleStoreError::CorruptJson(format!(
                "{name}: a store entry has no path"
            )));
            continue;
        };
        let dir = PathBuf::from(path);
        match dir.try_exists() {
            Ok(true) if !dirs.contains(&dir) => dirs.push(dir),
            // Listed twice, or deleted since it was registered.
            Ok(_) => {}
            Err(err) => {
                broken = Err(RuleStoreError::IoError(format!(
                    "stat {path} from {name} failed: {err}"
                )));
            }
        }
    }
    broken
}

#[cfg(test)]
mod tests;
