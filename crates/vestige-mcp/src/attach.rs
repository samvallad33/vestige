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

type ReadHalf = Box<dyn AsyncRead + Send + Unpin>;
type WriteHalf = Box<dyn AsyncWrite + Send + Unpin>;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Addr {
    Unix,
    Pipe(String),
    Tcp(u16),
}

#[cfg(windows)]
fn named_pipe_path(data_dir: &Path) -> String {
    let canonical = fs::canonicalize(data_dir).unwrap_or_else(|_| data_dir.to_path_buf());
    let hash = blake3::hash(canonical.to_string_lossy().as_bytes());
    let hex = hash.to_hex();
    let short = hex.as_str().get(..16).unwrap_or(hex.as_str());
    format!(r"\\.\pipe\vestige-{short}")
}

#[cfg(unix)]
fn socket_path(data_dir: &Path) -> Option<PathBuf> {
    let path = data_dir.join(SOCKET_FILE);
    (path.as_os_str().len() <= SOCKET_PATH_MAX).then_some(path)
}

enum Listener {
    Tcp(TcpListener),
    #[cfg(unix)]
    Unix(UnixListener),
    #[cfg(windows)]
    Pipe {
        name: String,
        server: tokio::net::windows::named_pipe::NamedPipeServer,
    },
}

impl Listener {
    async fn bind(data_dir: &Path) -> io::Result<(Self, Addr)> {
        #[cfg(unix)]
        if let Some(path) = socket_path(data_dir) {
            use std::os::unix::fs::PermissionsExt;
            safe_remove_stale_socket(&path)?;
            let listener = UnixListener::bind(&path)?;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
            return Ok((Self::Unix(listener), Addr::Unix));
        }
        #[cfg(windows)]
        if std::env::var("VESTIGE_ATTACH_TCP").as_deref() != Ok("1") {
            let name = named_pipe_path(data_dir);
            match tokio::net::windows::named_pipe::ServerOptions::new()
                .first_pipe_instance(true)
                .reject_remote_clients(true)
                .create(&name)
            {
                Ok(server) => {
                    return Ok((
                        Self::Pipe {
                            name: name.clone(),
                            server,
                        },
                        Addr::Pipe(name),
                    ));
                }
                Err(err) => {
                    warn!("named pipe bind failed ({err}); falling back to loopback TCP");
                }
            }
        }
        #[cfg(not(any(unix, windows)))]
        let _ = data_dir;
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?;
        let port = listener.local_addr()?.port();
        Ok((Self::Tcp(listener), Addr::Tcp(port)))
    }

    async fn accept(&mut self) -> io::Result<Option<(ReadHalf, WriteHalf)>> {
        match self {
            Self::Tcp(listener) => {
                let (stream, _) = listener.accept().await?;
                stream.set_nodelay(true)?;
                let (read, write) = stream.into_split();
                Ok(Some((Box::new(read), Box::new(write))))
            }
            #[cfg(unix)]
            Self::Unix(listener) => {
                let (stream, _) = listener.accept().await?;
                if !unix_peer_is_us(&stream) {
                    debug!("attach refused: the connecting process is another user");
                    return Ok(None);
                }
                let (read, write) = stream.into_split();
                Ok(Some((Box::new(read), Box::new(write))))
            }
            #[cfg(windows)]
            Self::Pipe { name, server } => {
                server.connect().await?;
                let next = tokio::net::windows::named_pipe::ServerOptions::new()
                    .reject_remote_clients(true)
                    .create(&*name)?;
                let connected = std::mem::replace(server, next);
                let (read, write) = tokio::io::split(connected);
                Ok(Some((Box::new(read), Box::new(write))))
            }
        }
    }
}

#[cfg(unix)]
fn unix_peer_is_us(stream: &UnixStream) -> bool {
    match stream.peer_cred() {
        Ok(cred) => cred.uid() == our_uid(),
        Err(err) => {
            debug!("attach refused: peer credentials are unreadable: {err}");
            false
        }
    }
}

#[cfg(unix)]
fn unix_peer_is_owner(stream: &UnixStream, owner_pid: u32) -> bool {
    if !unix_peer_is_us(stream) {
        return false;
    }
    match stream.peer_cred() {
        Ok(cred) => match cred.pid() {
            Some(pid) if u32::try_from(pid).ok() == Some(owner_pid) => true,
            Some(pid) => {
                debug!("attach refused: socket peer pid {pid} is not the owner pid {owner_pid}");
                false
            }
            None => true,
        },
        Err(err) => {
            debug!("attach refused: peer credentials are unreadable: {err}");
            false
        }
    }
}

async fn connect(data_dir: &Path, endpoint: &Endpoint) -> io::Result<(ReadHalf, WriteHalf)> {
    match &endpoint.addr {
        Addr::Tcp(port) => {
            let stream = TcpStream::connect((Ipv4Addr::LOCALHOST, *port)).await?;
            stream.set_nodelay(true)?;
            let (read, write) = stream.into_split();
            Ok((Box::new(read), Box::new(write)))
        }
        #[cfg(windows)]
        Addr::Pipe(name) => {
            let _ = data_dir;
            let mut attempts = 0u32;
            let client = loop {
                match tokio::net::windows::named_pipe::ClientOptions::new().open(name) {
                    Ok(c) => break c,
                    Err(err) if err.raw_os_error() == Some(231) && attempts < 20 => {
                        attempts += 1;
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                    Err(err) => return Err(err),
                }
            };
            let (read, write) = tokio::io::split(client);
            Ok((Box::new(read), Box::new(write)))
        }
        #[cfg(not(windows))]
        Addr::Pipe(_) => {
            let _ = data_dir;
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "the endpoint names a Windows named pipe, which this platform does not have",
            ))
        }
        #[cfg(unix)]
        Addr::Unix => {
            let stream = UnixStream::connect(data_dir.join(SOCKET_FILE)).await?;
            if !unix_peer_is_owner(&stream, endpoint.pid) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "the socket is not held by the owner named in the endpoint file",
                ));
            }
            let (read, write) = stream.into_split();
            Ok((Box::new(read), Box::new(write)))
        }
        #[cfg(not(unix))]
        Addr::Unix => {
            let _ = data_dir;
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "the endpoint names a Unix socket, which this platform does not have",
            ))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoint {
    addr: Addr,
    token: String,
    pub pid: u32,
}

impl Endpoint {
    fn render(&self) -> String {
        let addr = match &self.addr {
            Addr::Unix => "unix".to_string(),
            Addr::Pipe(name) => format!("pipe:{name}"),
            Addr::Tcp(port) => port.to_string(),
        };
        format!("{addr} {} {}\n", self.token, self.pid)
    }

    fn parse(text: &str) -> Option<Self> {
        let mut parts = text.split_whitespace();
        let first = parts.next()?;
        let addr = if first == "unix" {
            Addr::Unix
        } else if let Some(pipe_name) = first.strip_prefix("pipe:").filter(|s| !s.is_empty()) {
            Addr::Pipe(pipe_name.to_string())
        } else {
            Addr::Tcp(first.parse().ok().filter(|&p: &u16| p != 0)?)
        };
        let token = parts.next()?.to_string();
        let pid = parts.next()?.parse().ok()?;
        (parts.next().is_none()
            && token.len() == 64
            && token.bytes().all(|b| b.is_ascii_hexdigit()))
        .then_some(Self { addr, token, pid })
    }
}

pub fn read_endpoint(data_dir: &Path) -> Option<Endpoint> {
    fs::read_to_string(data_dir.join(ENDPOINT_FILE))
        .ok()
        .and_then(|text| Endpoint::parse(&text))
}

fn new_token() -> io::Result<String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes)
        .map_err(|err| io::Error::other(format!("the OS random source failed: {err}")))?;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    Ok(out)
}

fn write_private_atomic(data_dir: &Path, filename: &str, content: &[u8]) -> io::Result<()> {
    let staged = data_dir.join(format!("{filename}.{}.tmp", std::process::id()));
    let _ = fs::remove_file(&staged);
    let mut options = File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let written = (|| {
        let mut file = options.open(&staged)?;
        file.write_all(content)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&staged, data_dir.join(filename))
    })();
    if written.is_err() {
        let _ = fs::remove_file(&staged);
    }
    written
}

fn user_vestige_reflex_path(data_dir: &Path) -> Option<PathBuf> {
    let is_default = vestige_core::data_dir::default_data_dir().is_some_and(|def| def == data_dir);
    if !is_default {
        return None;
    }
    let user_vestige = directories::BaseDirs::new()?.home_dir().join(".vestige");
    (user_vestige.is_dir() && user_vestige != data_dir)
        .then(|| user_vestige.join(REFLEX_SOCKET_FILE))
}

fn publish_endpoint(data_dir: &Path, endpoint: &Endpoint) -> io::Result<()> {
    write_private_atomic(data_dir, ENDPOINT_FILE, endpoint.render().as_bytes())?;
    #[cfg(unix)]
    if endpoint.addr == Addr::Unix {
        let reflex_path = data_dir.join(REFLEX_SOCKET_FILE);
        let _ = fs::remove_file(&reflex_path);
        let _ = std::os::unix::fs::symlink(SOCKET_FILE, &reflex_path);
        if let Some(user_reflex) = user_vestige_reflex_path(data_dir) {
            let _ = fs::remove_file(&user_reflex);
            let _ = std::os::unix::fs::symlink(data_dir.join(SOCKET_FILE), &user_reflex);
        }
    }
    Ok(())
}

pub fn read_control_token(data_dir: &Path) -> Option<String> {
    fs::read_to_string(data_dir.join(CONTROL_FILE))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| s.len() >= 32)
}

fn publish_control_token(data_dir: &Path, control_token: &str) -> io::Result<()> {
    write_private_atomic(
        data_dir,
        CONTROL_FILE,
        format!("{control_token}\n").as_bytes(),
    )
}

fn publish_role_token(data_dir: &Path, file: &str, tok: &str) -> io::Result<()> {
    write_private_atomic(data_dir, file, format!("{tok}\n").as_bytes())
}

pub fn read_dashboard_token(data_dir: &Path) -> Option<String> {
    fs::read_to_string(data_dir.join(DASHBOARD_TOKEN_FILE))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| s.len() >= 32)
}

pub fn read_hook_token(data_dir: &Path) -> Option<String> {
    fs::read_to_string(data_dir.join(HOOK_TOKEN_FILE))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| s.len() >= 32)
}

pub fn read_owner_ingest_token(data_dir: &Path) -> Option<String> {
    fs::read_to_string(data_dir.join(OWNER_INGEST_TOKEN_FILE))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| s.len() >= 32)
}

pub fn read_commit_receipt_token(data_dir: &Path) -> Option<String> {
    fs::read_to_string(data_dir.join(COMMIT_RECEIPT_TOKEN_FILE))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| s.len() >= 32)
}

/// Remove the endpoint file while it still names `endpoint`, and this
/// owner's socket. The caller holds the lock, so no other owner can have
/// published in between.
fn retire_endpoint(data_dir: &Path, endpoint: &Endpoint, retire_control: bool) {
    if read_endpoint(data_dir).as_ref() == Some(endpoint) {
        let _ = fs::remove_file(data_dir.join(ENDPOINT_FILE));
        let _ = fs::remove_file(data_dir.join(HOOK_TOKEN_FILE));
        let _ = fs::remove_file(data_dir.join(DASHBOARD_TOKEN_FILE));
        let _ = fs::remove_file(data_dir.join(OWNER_INGEST_TOKEN_FILE));
        let _ = fs::remove_file(data_dir.join(COMMIT_RECEIPT_TOKEN_FILE));
        if retire_control {
            let _ = fs::remove_file(data_dir.join(CONTROL_FILE));
        }
    }
    if endpoint.addr == Addr::Unix {
        let _ = safe_remove_stale_socket(&data_dir.join(SOCKET_FILE));
        let _ = fs::remove_file(data_dir.join(REFLEX_SOCKET_FILE));
        if let Some(user_reflex) = user_vestige_reflex_path(data_dir) {
            let _ = fs::remove_file(user_reflex);
        }
    }
}

async fn read_handshake_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    timeout: Duration,
) -> Option<String> {
    let mut line = String::new();
    match tokio::time::timeout(
        timeout,
        (&mut *reader).take(HANDSHAKE_LINE_MAX).read_line(&mut line),
    )
    .await
    {
        Ok(Ok(n)) if n > 0 && line.ends_with('\n') => Some(line.trim_end().to_string()),
        _ => None,
    }
}

#[derive(Default)]
struct GateState {
    attached: usize,
    closing: bool,
}

#[derive(Default)]
struct Gate {
    state: Mutex<GateState>,
    idle: Notify,
}

struct SessionGuard(Arc<Gate>);

impl Drop for SessionGuard {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.attached -= 1;
        if state.attached == 0 {
            self.0.idle.notify_waiters();
        }
    }
}

impl Gate {
    fn try_enter(self: &Arc<Self>) -> Option<SessionGuard> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.closing || state.attached >= MAX_ATTACHED {
            return None;
        }
        state.attached += 1;
        Some(SessionGuard(Arc::clone(self)))
    }

    fn attached(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .attached
    }

    async fn close_when_idle(&self) {
        loop {
            let notified = self.idle.notified();
            {
                let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                if state.attached == 0 {
                    state.closing = true;
                    return;
                }
            }
            notified.await;
        }
    }
}

pub type DashboardStarter =
    Arc<dyn Fn(u16) -> BoxFuture<'static, Result<DashboardGrant, String>> + Send + Sync>;

pub struct DashboardGrant {
    pub url: String,
    pub hold: Box<dyn std::any::Any + Send + Sync>,
}

struct Services {
    make_server: Box<dyn Fn() -> McpServer + Send + Sync>,
    dashboard: Option<DashboardStarter>,
}

pub struct AttachPoint {
    data_dir: PathBuf,
    endpoint: Endpoint,
    role: EndpointRole,
    _leader_lock: File,
    gate: Arc<Gate>,
    accept: JoinHandle<()>,
}

impl AttachPoint {
    pub async fn open<F>(
        data_dir: &Path,
        make_server: F,
        dashboard: Option<DashboardStarter>,
    ) -> io::Result<Self>
    where
        F: Fn() -> McpServer + Send + Sync + 'static,
    {
        Self::open_with_role(data_dir, make_server, dashboard, EndpointRole::Agent).await
    }

    /// Open an attach endpoint scoped to `role`. `EndpointRole::Agent` never
    /// publishes `.serve.control` and permanently refuses `Request::ControlSession`.
    pub async fn open_with_role<F>(
        data_dir: &Path,
        make_server: F,
        dashboard: Option<DashboardStarter>,
        role: EndpointRole,
    ) -> io::Result<Self>
    where
        F: Fn() -> McpServer + Send + Sync + 'static,
    {
        let leader_lock = try_leader_lock(data_dir)?.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::WouldBlock,
                "run/leader.lock is held by another owner",
            )
        })?;
        if role == EndpointRole::Agent {
            let _ = fs::remove_file(data_dir.join(CONTROL_FILE));
        }
        let (listener, addr) = Listener::bind(data_dir).await?;
        let endpoint = Endpoint {
            addr,
            token: new_token()?,
            pid: std::process::id(),
        };
        let control_token: Option<Arc<str>> = if role == EndpointRole::Admin {
            let tok = new_token()?;
            publish_control_token(data_dir, &tok)?;
            Some(Arc::from(tok.as_str()))
        } else {
            None
        };
        let hook_token = new_token()?;
        publish_role_token(data_dir, HOOK_TOKEN_FILE, &hook_token)?;
        let dash_token = new_token()?;
        publish_role_token(data_dir, DASHBOARD_TOKEN_FILE, &dash_token)?;
        let owner_ingest_token = new_token()?;
        publish_role_token(data_dir, OWNER_INGEST_TOKEN_FILE, &owner_ingest_token)?;
        let commit_receipt_token = new_token()?;
        publish_role_token(data_dir, COMMIT_RECEIPT_TOKEN_FILE, &commit_receipt_token)?;
        publish_endpoint(data_dir, &endpoint)?;
        let gate = Arc::new(Gate::default());
        let allow_control = role == EndpointRole::Admin;
        let tokens = Arc::new(RoleTokens {
            endpoint: Arc::from(endpoint.token.as_str()),
            hook: Arc::from(hook_token.as_str()),
            dashboard: Arc::from(dash_token.as_str()),
            owner_ingest: Arc::from(owner_ingest_token.as_str()),
            commit_receipt: Arc::from(commit_receipt_token.as_str()),
            control: control_token,
        });
        let accept = tokio::spawn(accept_loop(
            listener,
            tokens,
            Arc::clone(&gate),
            Arc::new(Services {
                make_server: Box::new(make_server),
                dashboard,
            }),
            allow_control,
        ));
        info!(
            endpoint = ?endpoint.addr,
            ?role,
            "other Vestige clients on this machine attach to this server"
        );
        Ok(Self {
            data_dir: data_dir.to_path_buf(),
            endpoint,
            role,
            _leader_lock: leader_lock,
            gate,
            accept,
        })
    }

    pub fn attached(&self) -> usize {
        self.gate.attached()
    }

    pub async fn close(self) {
        let attached = self.gate.attached();
        if attached > 0 {
            info!(
                attached,
                "own client closed; still serving attached sessions until they close"
            );
        }
        self.gate.close_when_idle().await;
    }
}

impl Drop for AttachPoint {
    fn drop(&mut self) {
        self.accept.abort();
        retire_endpoint(
            &self.data_dir,
            &self.endpoint,
            self.role == EndpointRole::Admin,
        );
    }
}

type PendingHandshakes = Arc<Mutex<VecDeque<(u64, Arc<Notify>)>>>;

struct RoleTokens {
    endpoint: Arc<str>,
    hook: Arc<str>,
    dashboard: Arc<str>,
    owner_ingest: Arc<str>,
    commit_receipt: Arc<str>,
    control: Option<Arc<str>>,
}

async fn accept_loop(
    mut listener: Listener,
    tokens: Arc<RoleTokens>,
    gate: Arc<Gate>,
    services: Arc<Services>,
    allow_control: bool,
) {
    let pending: PendingHandshakes = Arc::default();
    let mut next_id: u64 = 0;
    loop {
        let (read, write) = match listener.accept().await {
            Ok(Some(halves)) => halves,
            Ok(None) => continue,
            Err(err) => {
                warn!("attach listener could not accept a connection: {err}");
                tokio::time::sleep(ELECTION_POLL).await;
                continue;
            }
        };
        next_id += 1;
        let id = next_id;
        let evict = Arc::new(Notify::new());
        {
            let mut queue = pending.lock().unwrap_or_else(PoisonError::into_inner);
            while queue.len() >= MAX_HANDSHAKES {
                if let Some((_, oldest)) = queue.pop_front() {
                    oldest.notify_one();
                }
            }
            queue.push_back((id, Arc::clone(&evict)));
        }
        let pending = Arc::clone(&pending);
        let tokens = Arc::clone(&tokens);
        let gate = Arc::clone(&gate);
        let services = Arc::clone(&services);
        tokio::spawn(async move {
            let admitted = tokio::select! {
                admitted = admit(read, write, &tokens, &gate) => admitted,
                () = evict.notified() => None,
            };
            pending
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .retain(|(entry, _)| *entry != id);
            let Some(Admitted {
                request,
                mut reader,
                mut writer,
                guard,
            }) = admitted
            else {
                return;
            };
            let pid = std::process::id();
            match request {
                Request::Session { control_plane } => {
                    let welcome = format!(
                        "{WELCOME} {pid} proto=2 ver={}\n",
                        env!("CARGO_PKG_VERSION")
                    );
                    if writer.write_all(welcome.as_bytes()).await.is_err()
                        || writer.flush().await.is_err()
                    {
                        return;
                    }
                    let mut srv = (services.make_server)();
                    if control_plane && allow_control {
                        srv = srv.with_control_plane_authority();
                    }
                    if let Err(err) = run_io(srv, None, reader, writer).await {
                        debug!("attached session ended with an I/O error: {err}");
                    }
                }
                Request::HookScoped => {
                    let welcome = format!(
                        "{WELCOME} {pid} proto=2 ver={}\n",
                        env!("CARGO_PKG_VERSION")
                    );
                    if writer.write_all(welcome.as_bytes()).await.is_err()
                        || writer.flush().await.is_err()
                    {
                        return;
                    }
                    let srv = (services.make_server)().with_hook_scoped_authority();
                    if let Err(err) = run_io(srv, None, reader, writer).await {
                        debug!("hook-scoped attached session ended with an I/O error: {err}");
                    }
                }
                Request::OwnerIngest => {
                    let welcome = format!(
                        "{WELCOME} {pid} proto=2 ver={}\n",
                        env!("CARGO_PKG_VERSION")
                    );
                    if writer.write_all(welcome.as_bytes()).await.is_err()
                        || writer.flush().await.is_err()
                    {
                        return;
                    }
                    let srv = (services.make_server)().with_owner_ingest_authority();
                    if let Err(err) = run_io(srv, None, reader, writer).await {
                        debug!("owner-ingest attached session ended with an I/O error: {err}");
                    }
                }
                Request::CommitReceipt => {
                    let welcome = format!(
                        "{WELCOME} {pid} proto=2 ver={}\n",
                        env!("CARGO_PKG_VERSION")
                    );
                    if writer.write_all(welcome.as_bytes()).await.is_err()
                        || writer.flush().await.is_err()
                    {
                        return;
                    }
                    let srv = (services.make_server)().with_commit_receipt_authority();
                    if let Err(err) = run_io(srv, None, reader, writer).await {
                        debug!("commit-receipt attached session ended with an I/O error: {err}");
                    }
                }
                Request::Dashboard { port } => {
                    let started = match &services.dashboard {
                        Some(start) => start(port).await,
                        None => Err("this Vestige process does not serve a dashboard".to_string()),
                    };
                    let answer = match &started {
                        Ok(grant) => format!("{WELCOME} {pid} {}\n", grant.url),
                        Err(reason) => format!("{REFUSED} {}\n", reason.replace('\n', " ")),
                    };
                    if writer.write_all(answer.as_bytes()).await.is_err()
                        || writer.flush().await.is_err()
                        || started.is_err()
                    {
                        return;
                    }
                    let mut sink = [0u8; 256];
                    while matches!(reader.read(&mut sink).await, Ok(n) if n > 0) {}
                    drop(started);
                }
            }
            drop(guard);
        });
    }
}

enum Request {
    Session { control_plane: bool },
    HookScoped,
    OwnerIngest,
    CommitReceipt,
    Dashboard { port: u16 },
}

struct Admitted {
    request: Request,
    reader: BufReader<ReadHalf>,
    writer: WriteHalf,
    guard: SessionGuard,
}

async fn admit(
    read: ReadHalf,
    writer: WriteHalf,
    tokens: &RoleTokens,
    gate: &Arc<Gate>,
) -> Option<Admitted> {
    let mut reader = BufReader::new(read);
    let hello = read_handshake_line(&mut reader, HELLO_TIMEOUT).await?;
    let mut words = hello
        .strip_prefix(HELLO)
        .and_then(|rest| rest.strip_prefix(' '))
        .unwrap_or("")
        .split(' ');
    let presented = words.next().unwrap_or("");
    if !bool::from(presented.as_bytes().ct_eq(tokens.endpoint.as_bytes())) {
        debug!("attach refused: wrong or missing token");
        return None;
    }
    let request = match (words.next(), words.next(), words.next()) {
        (None, _, _) => Request::Session {
            control_plane: false,
        },
        (Some("hook"), Some(presented_hook), None) => {
            if !bool::from(presented_hook.as_bytes().ct_eq(tokens.hook.as_bytes())) {
                debug!("attach refused: invalid hook-scoped token");
                return None;
            }
            Request::HookScoped
        }
        (Some("owner_ingest"), Some(presented_owner), None) => {
            if !bool::from(
                presented_owner
                    .as_bytes()
                    .ct_eq(tokens.owner_ingest.as_bytes()),
            ) {
                debug!("attach refused: invalid owner-ingest token");
                return None;
            }
            Request::OwnerIngest
        }
        (Some("commit_receipt"), Some(presented_commit), None) => {
            if !bool::from(
                presented_commit
                    .as_bytes()
                    .ct_eq(tokens.commit_receipt.as_bytes()),
            ) {
                debug!("attach refused: invalid commit-receipt token");
                return None;
            }
            Request::CommitReceipt
        }
        (Some("control"), Some(presented_ctrl), None) => {
            let Some(expected) = tokens.control.as_deref() else {
                debug!("attach refused: control-plane disabled on this endpoint");
                return None;
            };
            if !bool::from(presented_ctrl.as_bytes().ct_eq(expected.as_bytes())) {
                debug!("attach refused: invalid control-plane token");
                return None;
            }
            Request::Session {
                control_plane: true,
            }
        }
        (Some("dashboard"), Some(port), Some(presented_dash)) => {
            if !bool::from(presented_dash.as_bytes().ct_eq(tokens.dashboard.as_bytes())) {
                debug!("attach refused: invalid dashboard token");
                return None;
            }
            Request::Dashboard {
                port: port.parse().ok()?,
            }
        }
        _ => {
            debug!("attach refused: unknown request");
            return None;
        }
    };
    let guard = gate.try_enter()?;
    Some(Admitted {
        request,
        reader,
        writer,
        guard,
    })
}

pub struct Attachment {
    lines: Lines<BufReader<ReadHalf>>,
    writer: WriteHalf,
    pub owner_pid: u32,
}

fn authenticated_owner_pid(endpoint: &Endpoint, welcome: &str) -> Option<u32> {
    let rest = welcome.strip_prefix(WELCOME)?.strip_prefix(' ')?;
    let pid = rest.split_whitespace().next()?.parse().ok()?;
    (pid == endpoint.pid).then_some(pid)
}

async fn greet(
    data_dir: &Path,
    request: &str,
    answer_within: Duration,
) -> Option<(BufReader<ReadHalf>, WriteHalf, String, Endpoint)> {
    let endpoint = read_endpoint(data_dir)?;
    let (read, mut writer) = tokio::time::timeout(HANDSHAKE_TIMEOUT, connect(data_dir, &endpoint))
        .await
        .ok()?
        .ok()?;
    let hello = format!("{HELLO} {}{request}\n", endpoint.token);
    let (reader, writer, answer) = tokio::time::timeout(answer_within, async move {
        writer.write_all(hello.as_bytes()).await.ok()?;
        writer.flush().await.ok()?;
        let mut reader = BufReader::new(read);
        let answer = read_handshake_line(&mut reader, answer_within).await?;
        Some((reader, writer, answer))
    })
    .await
    .ok()??;
    Some((reader, writer, answer, endpoint))
}

async fn attach_with_request(data_dir: &Path, request: &str) -> Option<Attachment> {
    let (reader, writer, welcome, endpoint) = greet(data_dir, request, HANDSHAKE_TIMEOUT).await?;
    let owner_pid = authenticated_owner_pid(&endpoint, &welcome)?;
    Some(Attachment {
        lines: reader.lines(),
        writer,
        owner_pid,
    })
}

pub async fn attach(data_dir: &Path) -> Option<Attachment> {
    attach_with_request(data_dir, "").await
}

pub async fn attach_hook_scoped(data_dir: &Path) -> Option<Attachment> {
    let hook = read_hook_token(data_dir)?;
    attach_with_request(data_dir, &format!(" hook {hook}")).await
}

pub async fn attach_owner_ingest(data_dir: &Path) -> Option<Attachment> {
    let owner = read_owner_ingest_token(data_dir)?;
    attach_with_request(data_dir, &format!(" owner_ingest {owner}")).await
}

pub async fn attach_commit_receipt(data_dir: &Path) -> Option<Attachment> {
    let commit = read_commit_receipt_token(data_dir)?;
    attach_with_request(data_dir, &format!(" commit_receipt {commit}")).await
}

pub async fn attach_control(data_dir: &Path) -> Option<Attachment> {
    let ctrl = read_control_token(data_dir)?;
    attach_with_request(data_dir, &format!(" control {ctrl}")).await
}

struct ClientSession {
    initialize: Option<Value>,
    initialize_answered: bool,
    initialized: bool,
    in_flight: HashMap<String, Value>,
    replay_id: Value,
}

impl ClientSession {
    fn new() -> Self {
        let nonce =
            new_token().map_or_default(|token| token.get(..16).unwrap_or(&token).to_string());
        Self {
            initialize: None,
            initialize_answered: false,
            initialized: false,
            in_flight: HashMap::new(),
            replay_id: Value::String(format!(
                "vestige-attach-replay-{}-{nonce}",
                std::process::id()
            )),
        }
    }

    fn client_line(&mut self, line: &str) {
        let Ok(Value::Object(message)) = serde_json::from_str::<Value>(line) else {
            return;
        };
        let Some(method) = message.get("method").and_then(Value::as_str) else {
            return;
        };
        match method {
            "initialize" => {
                self.initialize = Some(Value::Object(message));
                self.initialize_answered = false;
            }
            "notifications/initialized" => self.initialized = true,
            _ => {
                if let Some(id) = message.get("id").filter(|id| !id.is_null()) {
                    self.in_flight.insert(id.to_string(), id.clone());
                }
            }
        }
    }

    fn owner_line(&mut self, line: &str) -> bool {
        let Ok(Value::Object(message)) = serde_json::from_str::<Value>(line) else {
            return true;
        };
        if message.contains_key("method") {
            return true;
        }
        let Some(id) = message.get("id") else {
            return true;
        };
        if *id == self.replay_id {
            return false;
        }
        if self
            .initialize
            .as_ref()
            .and_then(|init| init.get("id"))
            .is_some_and(|init_id| init_id == id)
        {
            self.initialize_answered = true;
        }
        self.in_flight.remove(&id.to_string());
        true
    }

    fn abandon_in_flight(&mut self) -> Vec<String> {
        self.in_flight
            .drain()
            .map(|(_, id)| {
                let error = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": -32603,
                        "message": "The Vestige server this session was attached to stopped \
                                    before answering. The call may or may not have taken \
                                    effect; check before retrying it."
                    }
                });
                format!("{error}\n")
            })
            .collect()
    }

    fn replay(&self) -> Vec<String> {
        let Some(init) = &self.initialize else {
            return Vec::new();
        };
        let mut init = init.clone();
        if self.initialize_answered
            && let Some(obj) = init.as_object_mut()
        {
            obj.insert("id".to_string(), self.replay_id.clone());
        }
        let mut lines = vec![format!("{init}\n")];
        if self.initialized {
            lines.push("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n".into());
        }
        lines
    }
}

/// How a proxied session ended.
#[allow(
    clippy::large_enum_variant,
    reason = "ProxyEnd is returned once per attach session exit; avoiding heap indirection keeps the API direct"
)]
pub enum ProxyEnd {
    Closed,
    Promoted { lock: File, client: PromotedClient },
}

struct StdinLines {
    lines: CappedLines<BufReader<tokio::io::Stdin>>,
}

enum StdinEvent {
    Line(String),
    Eof,
    TooLong,
}

impl StdinLines {
    fn new() -> Self {
        Self {
            lines: CappedLines::new(BufReader::new(tokio::io::stdin())),
        }
    }

    async fn next_line(&mut self) -> io::Result<StdinEvent> {
        Ok(match self.lines.next().await? {
            CappedRead::Line(line) => StdinEvent::Line(line),
            CappedRead::Eof => StdinEvent::Eof,
            CappedRead::TooLong => StdinEvent::TooLong,
        })
    }

    async fn finish_discard(&mut self) -> io::Result<()> {
        self.lines.finish_discard().await
    }

    fn take_pending(&mut self) -> Vec<u8> {
        self.lines.take_pending()
    }

    fn into_inner(self) -> BufReader<tokio::io::Stdin> {
        self.lines.into_inner()
    }
}

pub struct PromotedClient {
    stdin: BufReader<tokio::io::Stdin>,
    prefix: Vec<u8>,
    replay_id: Value,
    stdout: mpsc::Sender<String>,
    stdout_writer: JoinHandle<io::Result<()>>,
}

enum Relayed {
    ClientClosed,
    OwnerLost,
}

async fn write_lines<W: AsyncWrite + Unpin>(
    mut sink: W,
    mut lines: mpsc::Receiver<String>,
) -> io::Result<()> {
    while let Some(line) = lines.recv().await {
        sink.write_all(line.as_bytes()).await?;
        sink.flush().await?;
    }
    sink.shutdown().await
}

pub async fn proxy_stdio(
    first: Attachment,
    data_dir: &Path,
    wait: Duration,
) -> io::Result<ProxyEnd> {
    proxy_stdio_with_mode(first, data_dir, wait, false).await
}

pub async fn proxy_stdio_with_mode(
    first: Attachment,
    data_dir: &Path,
    wait: Duration,
    control_plane: bool,
) -> io::Result<ProxyEnd> {
    let (stdout, stdout_rx) = mpsc::channel::<String>(STDOUT_QUEUE);
    let stdout_writer = tokio::spawn(write_lines(tokio::io::stdout(), stdout_rx));
    let mut stdin = StdinLines::new();
    let mut session = ClientSession::new();
    let mut attachment = first;

    loop {
        let owner_pid = attachment.owner_pid;
        match relay(&mut stdin, attachment, &stdout, &mut session).await {
            Relayed::ClientClosed => {
                drop(stdout);
                let _ = tokio::time::timeout(CLOSE_DRAIN, stdout_writer).await;
                return Ok(ProxyEnd::Closed);
            }
            Relayed::OwnerLost => {
                warn!(
                    owner_pid,
                    "the Vestige server this client was attached to went away; electing another"
                );
                for line in session.abandon_in_flight() {
                    if stdout.send(line).await.is_err() {
                        return Ok(ProxyEnd::Closed);
                    }
                }
                match elect_with_mode(data_dir, wait, control_plane).await? {
                    Role::Attached(next) => {
                        info!(owner_pid = next.owner_pid, "reattached to the new owner");
                        attachment = next;
                    }
                    Role::Owner(lock) => {
                        if let Err(err) = stdin.finish_discard().await {
                            warn!(
                                "could not finish an oversized stdin line before taking over: {err}"
                            );
                        }
                        let mut prefix = session.replay().concat().into_bytes();
                        prefix.append(&mut stdin.take_pending());
                        return Ok(ProxyEnd::Promoted {
                            lock,
                            client: PromotedClient {
                                stdin: stdin.into_inner(),
                                prefix,
                                replay_id: session.replay_id.clone(),
                                stdout,
                                stdout_writer,
                            },
                        });
                    }
                }
            }
        }
    }
}

async fn drain_owner_lines(
    owner_lines: &mut Lines<BufReader<ReadHalf>>,
    session: &mut ClientSession,
    stdout: &mpsc::Sender<String>,
    timeout: Duration,
) -> bool {
    tokio::time::timeout(timeout, async {
        while let Ok(Some(line)) = owner_lines.next_line().await {
            if session.owner_line(&line) && stdout.send(format!("{line}\n")).await.is_err() {
                break;
            }
        }
    })
    .await
    .is_ok()
}

async fn relay(
    stdin: &mut StdinLines,
    attachment: Attachment,
    stdout: &mpsc::Sender<String>,
    session: &mut ClientSession,
) -> Relayed {
    let Attachment {
        lines: mut owner_lines,
        writer,
        ..
    } = attachment;
    let (owner_tx, owner_rx) = mpsc::channel::<String>(OWNER_QUEUE);
    let owner_writer = tokio::spawn(write_lines(writer, owner_rx));
    for line in session.replay() {
        let _ = owner_tx.try_send(line);
    }
    let mut blocked: Option<String> = None;
    let mut read_errors: u32 = 0;

    let outcome = loop {
        tokio::select! {
            line = stdin.next_line(), if blocked.is_none() => match line {
                Ok(StdinEvent::Line(line)) => {
                    read_errors = 0;
                    if line.trim().is_empty() {
                        continue;
                    }
                    let line = format!("{line}\n");
                    match owner_tx.try_send(line.clone()) {
                        Ok(()) => session.client_line(&line),
                        Err(mpsc::error::TrySendError::Full(line)) => blocked = Some(line),
                        Err(mpsc::error::TrySendError::Closed(line)) => {
                            session.client_line(&line);
                            break Relayed::OwnerLost;
                        }
                    }
                }
                Ok(StdinEvent::Eof) => break Relayed::ClientClosed,
                Ok(StdinEvent::TooLong) => {
                    read_errors = 0;
                    warn!("refusing a proxied request line longer than {MAX_REQUEST_LINE} bytes");
                    let notice = format!(
                        "{}\n",
                        json!({
                            "jsonrpc": "2.0",
                            "id": null,
                            "error": {
                                "code": -32600,
                                "message": format!("request line exceeds {MAX_REQUEST_LINE} bytes"),
                            }
                        })
                    );
                    if stdout.send(notice).await.is_err() {
                        break Relayed::ClientClosed;
                    }
                }
                Err(err) => {
                    read_errors += 1;
                    warn!("reading stdin failed ({read_errors}/{MAX_STDIN_ERRORS}): {err}");
                    if read_errors >= MAX_STDIN_ERRORS {
                        break Relayed::ClientClosed;
                    }
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            },
            permit = owner_tx.reserve(), if blocked.is_some() => if let Ok(permit) = permit {
                let line = blocked.take().unwrap_or_default();
                session.client_line(&line);
                permit.send(line);
            } else {
                if let Some(line) = blocked.take() {
                    session.client_line(&line);
                }
                break Relayed::OwnerLost;
            },
            line = owner_lines.next_line() => if let Ok(Some(line)) = line {
                if session.owner_line(&line) && stdout.send(format!("{line}\n")).await.is_err() {
                    break Relayed::ClientClosed;
                }
            } else {
                if let Some(line) = blocked.take() {
                    session.client_line(&line);
                }
                break Relayed::OwnerLost;
            },
        }
    };

    match outcome {
        Relayed::ClientClosed => {
            drop(owner_tx);
            if !drain_owner_lines(&mut owner_lines, session, stdout, CLOSE_DRAIN).await {
                warn!(
                    "the Vestige server did not finish answering within {CLOSE_DRAIN:?} of stdin EOF"
                );
            }
            owner_writer.abort();
            Relayed::ClientClosed
        }
        Relayed::OwnerLost => {
            let _ = drain_owner_lines(&mut owner_lines, session, stdout, OWNER_LOST_DRAIN).await;
            owner_writer.abort();
            Relayed::OwnerLost
        }
    }
}

impl PromotedClient {
    pub async fn serve(self, server: McpServer) -> io::Result<()> {
        let Self {
            stdin,
            prefix,
            replay_id,
            stdout,
            stdout_writer,
        } = self;
        let reader = std::io::Cursor::new(prefix).chain(stdin);
        let (server_out, filter_in) = tokio::io::duplex(64 * 1024);
        let filter = tokio::spawn(async move {
            let mut lines = BufReader::new(filter_in).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if answers(&line, &replay_id) {
                    continue;
                }
                if stdout.send(format!("{line}\n")).await.is_err() {
                    break;
                }
            }
        });
        let result = run_io(server, None, reader, server_out).await;
        let _ = tokio::time::timeout(CLOSE_DRAIN, filter).await;
        let _ = tokio::time::timeout(CLOSE_DRAIN, stdout_writer).await;
        result
    }
}

fn answers(line: &str, id: &Value) -> bool {
    matches!(
        serde_json::from_str::<Value>(line),
        Ok(Value::Object(message)) if !message.contains_key("method") && message.get("id") == Some(id)
    )
}

pub struct DashboardLease {
    pub url: String,
    pub owner_pid: u32,
    reader: BufReader<ReadHalf>,
    _writer: WriteHalf,
}

impl DashboardLease {
    pub async fn closed(mut self) {
        let mut sink = [0u8; 256];
        while matches!(self.reader.read(&mut sink).await, Ok(n) if n > 0) {}
    }
}

pub async fn request_dashboard(data_dir: &Path, port: u16) -> io::Result<DashboardLease> {
    let Some(dash_token) = read_dashboard_token(data_dir) else {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "missing or unreadable {} in {}",
                DASHBOARD_TOKEN_FILE,
                data_dir.display()
            ),
        ));
    };
    let request = format!(" dashboard {port} {dash_token}");
    let Some((reader, writer, answer, endpoint)) =
        greet(data_dir, &request, Duration::from_secs(30)).await
    else {
        return Err(io::Error::new(
            io::ErrorKind::NotConnected,
            format!(
                "no Vestige server accepted an attach for {}",
                data_dir.display()
            ),
        ));
    };
    if let Some(reason) = answer
        .strip_prefix(REFUSED)
        .map(|rest| rest.trim().to_string())
    {
        return Err(io::Error::new(io::ErrorKind::ConnectionRefused, reason));
    }
    let owner_pid = authenticated_owner_pid(&endpoint, &answer);
    let url = answer
        .strip_prefix(WELCOME)
        .and_then(|rest| rest.strip_prefix(' '))
        .unwrap_or("")
        .split_whitespace()
        .nth(1)
        .map(str::to_string);
    match (owner_pid, url) {
        (Some(owner_pid), Some(url)) => Ok(DashboardLease {
            url,
            owner_pid,
            reader,
            _writer: writer,
        }),
        _ => Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "the process that answered is not the owner named by the endpoint file: {answer}"
            ),
        )),
    }
}

pub async fn probe_owner(data_dir: &Path) -> Option<u32> {
    let (_reader, _writer, welcome, endpoint) = greet(data_dir, "", HANDSHAKE_TIMEOUT).await?;
    authenticated_owner_pid(&endpoint, &welcome)
}

pub fn probe_owner_blocking(data_dir: &Path) -> Option<u32> {
    let dir = data_dir.to_path_buf();
    std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .ok()?
            .block_on(probe_owner(&dir))
    })
    .join()
    .ok()
    .flatten()
}

fn needs_hook_scoped(name: &str, arguments: &Value) -> bool {
    let action = arguments
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("");
    match (name, action) {
        ("session", "start") => crate::tools::session_unified::uses_context_packet(arguments),
        ("session_start", _) => {
            arguments.get("memory_hook").is_some()
                || arguments.get("format").and_then(Value::as_str) == Some("capsule")
        }
        ("curate", "maintain") => {
            arguments.pointer("/params/action").and_then(Value::as_str) == Some("backup")
        }
        ("session", "reflex") | ("maintain", "backup") => true,
        _ => false,
    }
}

pub async fn call_tool(data_dir: &Path, name: &str, arguments: Value) -> io::Result<Value> {
    let attachment = match attach_control(data_dir).await {
        Some(att) => Some(att),
        None if needs_hook_scoped(name, &arguments) => attach_hook_scoped(data_dir).await,
        None => attach(data_dir).await,
    };
    let Some(attachment) = attachment else {
        return Err(io::Error::new(
            io::ErrorKind::NotConnected,
            format!(
                "no Vestige server accepted an attach for {}",
                data_dir.display()
            ),
        ));
    };
    tokio::time::timeout(CALL_TIMEOUT, call_over(attachment, name, arguments))
        .await
        .map_err(|_| {
            io::Error::new(
                io::ErrorKind::TimedOut,
                format!("{name} did not answer within {}s", CALL_TIMEOUT.as_secs()),
            )
        })?
}

pub fn call_tool_blocking(data_dir: &Path, name: &str, arguments: Value) -> io::Result<Value> {
    let dir = data_dir.to_path_buf();
    let name = name.to_string();
    std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(io::Error::other)?
            .block_on(call_tool(&dir, &name, arguments))
    })
    .join()
    .map_err(|_| io::Error::other("call_tool thread panicked"))?
}

async fn call_narrow_remember(
    attachment: Option<Attachment>,
    data_dir: &Path,
    channel: &str,
    arguments: Value,
) -> io::Result<Value> {
    let Some(attachment) = attachment else {
        return Err(io::Error::new(
            io::ErrorKind::NotConnected,
            format!(
                "no Vestige server accepted a {channel} attach for {} (missing or unreadable role token)",
                data_dir.display()
            ),
        ));
    };
    tokio::time::timeout(CALL_TIMEOUT, call_over(attachment, "remember", arguments))
        .await
        .map_err(|_| {
            io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "remember ({channel}) did not answer within {}s",
                    CALL_TIMEOUT.as_secs()
                ),
            )
        })?
}

pub async fn call_owner_ingest(data_dir: &Path, arguments: Value) -> io::Result<Value> {
    let attachment = attach_owner_ingest(data_dir).await;
    call_narrow_remember(attachment, data_dir, "owner_ingest", arguments).await
}

pub fn call_owner_ingest_blocking(data_dir: &Path, arguments: Value) -> io::Result<Value> {
    let dir = data_dir.to_path_buf();
    std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(io::Error::other)?
            .block_on(call_owner_ingest(&dir, arguments))
    })
    .join()
    .map_err(|_| io::Error::other("call_owner_ingest thread panicked"))?
}

pub async fn call_commit_receipt(data_dir: &Path, arguments: Value) -> io::Result<Value> {
    let attachment = attach_commit_receipt(data_dir).await;
    call_narrow_remember(attachment, data_dir, "commit_receipt", arguments).await
}

pub fn call_commit_receipt_blocking(data_dir: &Path, arguments: Value) -> io::Result<Value> {
    let dir = data_dir.to_path_buf();
    std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(io::Error::other)?
            .block_on(call_commit_receipt(&dir, arguments))
    })
    .join()
    .map_err(|_| io::Error::other("call_commit_receipt thread panicked"))?
}

async fn call_over(attachment: Attachment, name: &str, arguments: Value) -> io::Result<Value> {
    let Attachment {
        mut lines,
        mut writer,
        ..
    } = attachment;
    let requests = [
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "vestige-cli", "version": env!("CARGO_PKG_VERSION")}
            }
        }),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments}
        }),
    ];
    for request in &requests {
        writer.write_all(format!("{request}\n").as_bytes()).await?;
    }
    writer.flush().await?;
    let answer = loop {
        let Some(line) = lines.next_line().await? else {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("the Vestige server closed the connection before answering {name}"),
            ));
        };
        let Ok(message) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if message.get("method").is_none() && message.get("id") == Some(&json!(2)) {
            break message;
        }
    };
    let _ = writer.shutdown().await;
    tool_result(name, &answer)
}

fn tool_result(name: &str, answer: &Value) -> io::Result<Value> {
    if let Some(error) = answer.get("error") {
        return Err(io::Error::other(format!("{name} failed: {error}")));
    }
    let result = answer.get("result").cloned().unwrap_or(Value::Null);
    let text = result
        .get("content")
        .and_then(Value::as_array)
        .and_then(|content| content.first())
        .and_then(|item| item.get("text"))
        .and_then(Value::as_str)
        .map(str::to_string);
    if result.get("isError").and_then(Value::as_bool) == Some(true) {
        return Err(io::Error::other(format!(
            "{name} failed: {}",
            text.unwrap_or_else(|| result.to_string())
        )));
    }
    if let Some(structured) = result.get("structuredContent")
        && !structured.is_null()
    {
        return Ok(structured.clone());
    }
    match text {
        Some(text) => Ok(serde_json::from_str(&text).unwrap_or(Value::String(text))),
        None => Ok(result),
    }
}
