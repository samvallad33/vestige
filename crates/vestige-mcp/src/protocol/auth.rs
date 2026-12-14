//! Bearer token authentication for the HTTP transport (`VESTIGE_AUTH_TOKEN` -> `<data_dir>/auth_token` -> new UUID v4).

use std::ffi::OsString;
use std::fs;
use std::path::PathBuf;
use std::sync::OnceLock;

use tracing::{info, warn};

const MIN_TOKEN_LENGTH: usize = 32;
static DATA_DIR_OVERRIDE: OnceLock<PathBuf> = OnceLock::new();

pub fn set_data_dir(dir: PathBuf) {
    let _ = DATA_DIR_OVERRIDE.set(dir);
}

fn resolve_token_dir(
    override_dir: Option<&PathBuf>,
    env_dir: Option<OsString>,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    if let Some(dir) = override_dir {
        return Ok(dir.clone());
    }
    if let Some(dir) = env_dir.filter(|value| !value.is_empty()) {
        return Ok(expand_home(PathBuf::from(dir)));
    }
    Ok(vestige_core::data_dir::default_data_dir()
        .ok_or("could not determine project directories")?)
}

fn expand_home(dir: PathBuf) -> PathBuf {
    if let Ok(rest) = dir.strip_prefix("~") {
        if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(home).join(rest);
        }
        if let Some(base) = directories::BaseDirs::new() {
            return base.home_dir().join(rest);
        }
    }
    dir
}

fn default_token_path() -> Option<PathBuf> {
    vestige_core::data_dir::legacy_default_data_dir().map(|dir| dir.join("auth_token"))
}

pub fn token_path() -> Result<PathBuf, Box<dyn std::error::Error>> {
    Ok(resolve_token_dir(
        DATA_DIR_OVERRIDE.get(),
        std::env::var_os("VESTIGE_DATA_DIR"),
    )?
    .join("auth_token"))
}

fn env_auth_token() -> Option<String> {
    let token = std::env::var("VESTIGE_AUTH_TOKEN").ok()?;
    let token = token.trim().to_string();
    if token.is_empty() {
        return None;
    }
    if token.len() < MIN_TOKEN_LENGTH {
        warn!(
            "VESTIGE_AUTH_TOKEN is only {} chars (recommended >= {MIN_TOKEN_LENGTH}). \
             Short tokens are vulnerable to brute-force attacks.",
            token.len()
        );
    }
    Some(token)
}

pub fn read_auth_token() -> Option<String> {
    if let Some(token) = env_auth_token() {
        return Some(token);
    }
    let token = fs::read_to_string(token_path().ok()?).ok()?;
    let token = token.trim().to_string();
    (!token.is_empty()).then_some(token)
}

pub fn get_or_create_auth_token() -> Result<String, Box<dyn std::error::Error>> {
    if let Some(token) = env_auth_token() {
        info!("Using auth token from VESTIGE_AUTH_TOKEN env var");
        return Ok(token);
    }

    let path = token_path()?;
    if path.exists() {
        let token = fs::read_to_string(&path)?.trim().to_string();
        if !token.is_empty() {
            info!("Using auth token from {}", path.display());
            return Ok(token);
        }
    }

    let inherited = default_token_path()
        .filter(|default| *default != path)
        .and_then(|default| fs::read_to_string(default).ok())
        .map(|token| token.trim().to_string())
        .filter(|token| !token.is_empty());
    let token = match inherited {
        Some(token) => {
            info!(
                "Carrying the existing auth token over to {}",
                path.display()
            );
            token
        }
        None => uuid::Uuid::new_v4().to_string(),
    };

    if let Some(parent) = path.parent() {
        let created = !parent.exists();
        fs::create_dir_all(parent)?;
        #[cfg(unix)]
        if created {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
        #[cfg(not(unix))]
        let _ = created;
    }

    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;

        let mut file = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&path)?;
        file.write_all(token.as_bytes())?;
        file.sync_all()?;
    }

    #[cfg(not(unix))]
    fs::write(&path, &token)?;

    info!("Generated new auth token at {}", path.display());
    Ok(token)
}
