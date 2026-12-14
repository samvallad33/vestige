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
    let legacy = legacy_default_data_dir()?;
    if cfg!(target_os = "linux") {
        let preferred = BaseDirs::new()?.data_dir().join("vestige");
        Some(if holds_store(&preferred) || !holds_store(&legacy) {
            preferred
        } else {
            legacy
        })
    } else {
        Some(legacy)
    }
}

fn holds_store(dir: &Path) -> bool {
    dir.join("vestige.db").is_file()
        || (dir.join("log").is_dir()
            && ["store.meta", ACTOR_KEY_FILE, "receipt-signing.key"]
                .iter()
                .any(|name| dir.join(name).is_file()))
}
