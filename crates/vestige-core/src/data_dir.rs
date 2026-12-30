//! Platform default data directory resolution with backward-compatible Linux store detection.

use std::path::{Path, PathBuf};

use directories::{BaseDirs, ProjectDirs};

use crate::actor::ACTOR_KEY_FILE;

/// Legacy default data directory used across earlier releases.
pub fn legacy_default_data_dir() -> Option<PathBuf> {
    ProjectDirs::from("com", "vestige", "core").map(|dirs| dirs.data_dir().to_path_buf())
}

/// Active default data directory for the current platform.
pub fn default_data_dir() -> Option<PathBuf> {
    if let Some(raw) = std::env::var_os("VESTIGE_DATA_DIR") {
        let s = raw.to_string_lossy();
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    if let Some(raw) = std::env::var_os("VESTIGE_HOME") {
        let s = raw.to_string_lossy();
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join(".vestige").join("store"));
        }
    }
    let legacy = legacy_default_data_dir()?;
    if cfg!(target_os = "linux") {
        let preferred = BaseDirs::new()?.data_dir().join("vestige");
        Some(if holds_store(&preferred) || !holds_store(&legacy) {
            preferred
        } else {
            legacy
        })
    } else if cfg!(windows) {
        let home = std::env::var_os("USERPROFILE")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| BaseDirs::new().map(|d| d.home_dir().to_path_buf()))
            .or_else(|| {
                std::env::var_os("HOME")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            });
        if let Some(home_dir) = home {
            let home_store = home_dir.join(".vestige").join("store");
            // Prefer ~/.vestige/store whenever a live daemon endpoint or store lives there.
            if home_store.join(".serve.endpoint").is_file() || holds_store(&home_store) {
                return Some(home_store);
            }
        }
        Some(legacy)
    } else {
        Some(legacy)
    }
}

fn holds_store(dir: &Path) -> bool {
    dir.join("vestige.db").is_file()
        || (dir.join("log").is_dir()
            && [
                "store.meta",
                ACTOR_KEY_FILE,
                "receipt-signing.key",
                "passport.key",
            ]
            .iter()
            .any(|name| dir.join(name).is_file()))
}
