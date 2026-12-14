//! Launch-time v3 SQLite detection and `vestige-upgrade` delegation without opening `vestige.db`.

use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus};

pub const V311_RELEASE: &str = "https://github.com/samvallad33/vestige/releases/tag/v3.1.1";

#[derive(Debug)]
pub enum LaunchError {
    MissingTool { message: String },
    UpgradeFailed { status: ExitStatus },
}

impl std::fmt::Display for LaunchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LaunchError::MissingTool { message } => f.write_str(message),
            LaunchError::UpgradeFailed { status } => write!(f, "vestige-upgrade exited {status}"),
        }
    }
}

impl std::error::Error for LaunchError {}

impl LaunchError {
    pub fn code(&self) -> i32 {
        match self {
            LaunchError::MissingTool { .. } => 1,
            LaunchError::UpgradeFailed { status } => status.code().unwrap_or(1),
        }
    }
}

fn data_dir_or_dot(db_path: &Path) -> &Path {
    db_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

pub fn db_present(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|meta| meta.is_file())
}

pub fn upgrade_or_refuse(db_path: &Path) -> Result<(), LaunchError> {
    if !db_present(db_path) || strata_log_published(db_path) {
        return Ok(());
    }
    let Some(bin) = find_upgrade() else {
        return Err(LaunchError::MissingTool {
            message: refusal(db_path),
        });
    };
    let status = Command::new(&bin)
        .arg("--data-dir")
        .arg(data_dir_or_dot(db_path))
        .status()
        .map_err(|err| LaunchError::MissingTool {
            message: format!(
                "failed to run {}: {err}\n{}",
                bin.display(),
                refusal(db_path)
            ),
        })?;
    if status.success() {
        Ok(())
    } else {
        Err(LaunchError::UpgradeFailed { status })
    }
}

pub fn strata_log_published(db_path: &Path) -> bool {
    std::fs::read_dir(data_dir_or_dot(db_path).join("log")).is_ok_and(|entries| {
        entries.flatten().any(|entry| {
            let name = entry.file_name();
            name == "strata.key" || Path::new(&name).extension().is_some_and(|ext| ext == "seg")
        })
    })
}

fn refusal(db_path: &Path) -> String {
    format!(
        "v3 store detected at {} because vestige.db exists.\n\
         vestige-upgrade was not found next to this binary or on PATH.\n\
         Install vestige-upgrade from the release archive (it ships beside vestige), \
         or keep using v3.1.1: {V311_RELEASE}\n\
         The v3 data is untouched.",
        db_path.display()
    )
}

fn find_upgrade() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok();
    let path = std::env::var_os("PATH");
    let name = if cfg!(windows) {
        "vestige-upgrade.exe"
    } else {
        "vestige-upgrade"
    };
    let resolved = exe.as_deref().and_then(|p| p.canonicalize().ok());
    let exe_dirs = resolved
        .as_deref()
        .and_then(Path::parent)
        .into_iter()
        .chain(exe.as_deref().and_then(Path::parent))
        .map(Path::to_path_buf);
    let path_dirs = path
        .into_iter()
        .flat_map(|p| std::env::split_paths(&p).collect::<Vec<_>>());
    exe_dirs
        .chain(path_dirs)
        .map(|dir| dir.join(name))
        .find(|candidate| candidate.is_file())
}
