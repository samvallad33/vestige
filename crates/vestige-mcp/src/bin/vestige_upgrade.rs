//! v3 importer. Holds `.serve.lock` across staged import and rename onto `log/`.

use std::env;
use std::fs::{self, File, TryLockError};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use vestige_mcp::upgrade::{
    LOG_DIR_NAME, UpgradeStatus, strata_log_ready, upgrade_if_needed, write_stderr,
};

const DEFAULT_LOCK_WAIT: Duration = Duration::from_secs(120);
const LOCK_WAIT_ENV: &str = "VESTIGE_ATTACH_WAIT_SECS";
const LOCK_POLL: Duration = Duration::from_millis(100);

enum Held {
    Lock(File),
    LogInstalled,
}

fn main() -> ExitCode {
    let mut data_dir: Option<PathBuf> = None;
    let mut args = env::args_os().skip(1);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--help" | "-h") => {
                let _ = std::io::stdout().lock().write_all(
                    b"vestige-upgrade --data-dir <DIR>\n\n\
                     Import <DIR>/vestige.db into a Strata log. The v3 file is not modified.\n",
                );
                return ExitCode::SUCCESS;
            }
            Some("--version" | "-V") => {
                let _ = writeln!(
                    std::io::stdout().lock(),
                    "vestige-upgrade {}",
                    env!("CARGO_PKG_VERSION")
                );
                return ExitCode::SUCCESS;
            }
            Some("--data-dir") => {
                let Some(value) = args.next() else {
                    write_stderr("vestige-upgrade: --data-dir needs a path");
                    return ExitCode::from(2);
                };
                data_dir = Some(PathBuf::from(value));
            }
            Some(s) if s.strip_prefix("--data-dir=").is_some_and(|v| !v.is_empty()) => {
                if let Some(val) = s.strip_prefix("--data-dir=") {
                    data_dir = Some(PathBuf::from(val));
                }
            }
            _ => {
                write_stderr(&format!(
                    "vestige-upgrade: unknown argument {}",
                    arg.to_string_lossy()
                ));
                return ExitCode::from(2);
            }
        }
    }

    let data_dir = data_dir.unwrap_or_else(default_data_dir);
    if let Err(err) = fs::create_dir_all(&data_dir) {
        write_stderr(&format!(
            "vestige-upgrade: failed to create {}: {err}",
            data_dir.display()
        ));
        return ExitCode::from(1);
    }
    let _store_lock = match hold_store_lock(&data_dir, lock_wait()) {
        Ok(Held::Lock(file)) => file,
        Ok(Held::LogInstalled) => return ExitCode::SUCCESS,
        Err(code) => return code,
    };

    match upgrade_if_needed(&data_dir.join("vestige.db")) {
        Ok(UpgradeStatus::NoV3 | UpgradeStatus::StrataReady { .. }) => ExitCode::SUCCESS,
        Err(err) => {
            write_stderr(&err.to_string());
            ExitCode::from(1)
        }
    }
}

fn default_data_dir() -> PathBuf {
    if let Some(v) = env::var_os("VESTIGE_DATA_DIR") {
        let s = v.to_string_lossy();
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    vestige_core::data_dir::default_data_dir().unwrap_or_else(|| PathBuf::from("."))
}

fn lock_wait() -> Duration {
    env::var(LOCK_WAIT_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(DEFAULT_LOCK_WAIT, Duration::from_secs)
}

fn hold_store_lock(data_dir: &Path, wait: Duration) -> Result<Held, ExitCode> {
    let path = data_dir.join(".serve.lock");
    let mut options = File::options();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = match options.open(&path) {
        Ok(f) => f,
        Err(err) => {
            write_stderr(&format!(
                "vestige-upgrade: failed to create {}: {err}",
                path.display()
            ));
            return Err(ExitCode::from(1));
        }
    };
    let deadline = Instant::now() + wait;
    let mut announced = false;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(Held::Lock(file)),
            Err(TryLockError::WouldBlock) => {}
            Err(TryLockError::Error(err)) => {
                write_stderr(&format!(
                    "vestige-upgrade: failed to lock {}: {err}",
                    path.display()
                ));
                return Err(ExitCode::from(1));
            }
        }
        if strata_log_ready(&data_dir.join(LOG_DIR_NAME)) {
            return Ok(Held::LogInstalled);
        }
        if Instant::now() >= deadline {
            write_stderr(&format!(
                "vestige-upgrade: another vestige process holds {} and did not release it within {}s. \
                 Set {LOCK_WAIT_ENV} to wait longer. The v3 data is untouched.",
                path.display(),
                wait.as_secs()
            ));
            return Err(ExitCode::from(1));
        }
        if !announced {
            write_stderr(&format!(
                "vestige-upgrade: {} is held by another vestige process; waiting for it",
                path.display()
            ));
            announced = true;
        }
        std::thread::sleep(LOCK_POLL);
    }
}
