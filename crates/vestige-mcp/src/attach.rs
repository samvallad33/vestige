//! Single-writer owner election and local IPC attach/failover multiplexer for `vestige-mcp`.

use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, Write};
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use serde_json::{Value, json};
use subtle::ConstantTimeEq;
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader,
    Lines,
};
use tokio::net::{TcpListener, TcpStream};
#[cfg(unix)]
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{Notify, mpsc};
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};

use crate::protocol::stdio::{CappedLines, CappedRead, MAX_REQUEST_LINE, run_io};
use crate::server::McpServer;

#[path = "attach/accept.rs"]
mod accept;
#[path = "attach/client.rs"]
mod client;
#[path = "attach/dashboard_calls.rs"]
mod dashboard_calls;
#[path = "attach/owner_gate.rs"]
mod owner_gate;
#[path = "attach/proxy.rs"]
mod proxy;
#[path = "attach/transport.rs"]
mod transport;
use accept::accept_loop;
pub use client::*;
pub use dashboard_calls::*;
pub use owner_gate::*;
pub use proxy::*;
pub use transport::*;

pub const LOCK_FILE: &str = ".serve.lock";
pub const ENDPOINT_FILE: &str = ".serve.endpoint";
pub const CONTROL_FILE: &str = ".serve.control";
pub const HOOK_TOKEN_FILE: &str = ".serve.hook";
pub const DASHBOARD_TOKEN_FILE: &str = ".serve.dashboard";
pub const OWNER_INGEST_TOKEN_FILE: &str = ".serve.owner_ingest";
pub const COMMIT_RECEIPT_TOKEN_FILE: &str = ".serve.commit_receipt";
pub const SOCKET_FILE: &str = ".serve.sock";
/// Distinct role-scoped socket filenames and leader lock under `run/`.
pub const AGENT_SOCKET_FILE: &str = "agent.sock";
pub const ADMIN_SOCKET_FILE: &str = "admin.sock";
pub const LEADER_LOCK_FILE: &str = "leader.lock";
/// The canonical reflex IPC socket for hooks and CLI commands.
pub const REFLEX_SOCKET_FILE: &str = "reflex.sock";

/// Authority role advertised by an attach endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointRole {
    /// Strict 3-tool agent surface; control-plane IPC is permanently disabled.
    Agent,
    /// Privileged control-plane owner capable of admitting `.serve.control` sessions.
    Admin,
}
/// A socket address holds 104 bytes on macOS and 108 on Linux, NUL
/// included. A longer socket path falls back to loopback TCP.
#[cfg(unix)]
const SOCKET_PATH_MAX: usize = 100;

const HELLO: &str = "vestige-attach/1";
const WELCOME: &str = "vestige-attached/1";
const REFUSED: &str = "vestige-refused/1";
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const HELLO_TIMEOUT: Duration = Duration::from_secs(5);
const HANDSHAKE_LINE_MAX: u64 = 256;
const MAX_HANDSHAKES: usize = 16;
const MAX_ATTACHED: usize = 256;
const ELECTION_POLL: Duration = Duration::from_millis(100);
pub const DEFAULT_ELECTION_WAIT: Duration = Duration::from_secs(120);
const ELECTION_WAIT_ENV: &str = "VESTIGE_ATTACH_WAIT_SECS";
const OWNER_QUEUE: usize = 1024;
const STDOUT_QUEUE: usize = 256;
const CLOSE_DRAIN: Duration = Duration::from_secs(20);
const CALL_TIMEOUT: Duration = Duration::from_secs(600);
const OWNER_LOST_DRAIN: Duration = Duration::from_secs(2);
const MAX_STDIN_ERRORS: u32 = 5;

/// Take `.serve.lock` without waiting. `None` when another process holds it.
pub fn try_serve_lock(data_dir: &Path) -> io::Result<Option<File>> {
    let path = data_dir.join(LOCK_FILE);
    let mut options = File::options();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options.open(&path)?;
    #[cfg(unix)]
    {
        owner_only(&path, 0o600);
        owner_only(data_dir, 0o700);
    }
    match fs4::FileExt::try_lock(&file) {
        Ok(()) => Ok(Some(file)),
        Err(fs4::TryLockError::WouldBlock) => Ok(None),
        Err(fs4::TryLockError::Error(err)) => Err(err),
    }
}

/// Take `run/leader.lock` without waiting. `None` when another leader holds it.
pub fn try_leader_lock(data_dir: &Path) -> io::Result<Option<File>> {
    let run_dir = data_dir.join("run");
    fs::create_dir_all(&run_dir)?;
    #[cfg(unix)]
    owner_only(&run_dir, 0o700);
    let path = run_dir.join(LEADER_LOCK_FILE);
    let mut options = File::options();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options.open(&path)?;
    #[cfg(unix)]
    owner_only(&path, 0o600);
    match fs4::FileExt::try_lock(&file) {
        Ok(()) => Ok(Some(file)),
        Err(fs4::TryLockError::WouldBlock) => Ok(None),
        Err(fs4::TryLockError::Error(err)) => Err(err),
    }
}

/// Remove a stale socket path only after verifying it is an actual socket and not a symlink.
pub fn safe_remove_stale_socket(path: &Path) -> io::Result<()> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err),
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileTypeExt;
        if meta.file_type().is_symlink() || !meta.file_type().is_socket() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("refusing to unlink non-socket path {}", path.display()),
            ));
        }
    }
    #[cfg(not(unix))]
    {
        if meta.file_type().is_symlink() || meta.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("refusing to unlink non-socket path {}", path.display()),
            ));
        }
    }
    fs::remove_file(path)
}

/// Drop group and other permission bits from a path this user owns. Never
/// loosens, and leaves a path owned by someone else alone.
#[cfg(unix)]
#[allow(
    unsafe_code,
    reason = "POSIX geteuid(2) FFI reads current process uid for Unix permission and peer verification"
)]
fn our_uid() -> u32 {
    // SAFETY: geteuid has no preconditions and cannot fail.
    unsafe { libc::geteuid() }
}

#[cfg(unix)]
fn owner_only(path: &Path, mode: u32) {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    if let Ok(meta) = fs::metadata(path)
        && meta.uid() == our_uid()
        && meta.mode() & 0o077 != 0
    {
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
    }
}

pub enum Role {
    Owner(File),
    Attached(Attachment),
}

pub fn election_wait() -> Duration {
    std::env::var(ELECTION_WAIT_ENV)
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .map_or(DEFAULT_ELECTION_WAIT, Duration::from_secs)
}

pub async fn elect(data_dir: &Path, wait: Duration) -> io::Result<Role> {
    elect_with_mode(data_dir, wait, false).await
}

pub async fn elect_with_mode(
    data_dir: &Path,
    wait: Duration,
    control_plane: bool,
) -> io::Result<Role> {
    let deadline = Instant::now() + wait;
    let mut announced = false;
    loop {
        if let Some(lock) = try_serve_lock(data_dir)? {
            return Ok(Role::Owner(lock));
        }
        let attached = if control_plane {
            attach_control(data_dir).await
        } else {
            attach(data_dir).await
        };
        if let Some(attachment) = attached {
            return Ok(Role::Attached(attachment));
        }
        if Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "another Vestige process holds {} and did not accept an attach within {}s. \
                     It may be vestige-upgrade importing a v3 store, a vestige CLI command, or a \
                     server still opening the log. Set {ELECTION_WAIT_ENV} to wait longer.",
                    data_dir.join(LOCK_FILE).display(),
                    wait.as_secs()
                ),
            ));
        }
        if !announced {
            info!(
                "{} is held by another Vestige process; waiting to attach to it",
                data_dir.join(LOCK_FILE).display()
            );
            announced = true;
        }
        tokio::time::sleep(ELECTION_POLL).await;
    }
}
