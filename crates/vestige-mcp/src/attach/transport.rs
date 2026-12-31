use super::*;

pub(super) type ReadHalf = Box<dyn AsyncRead + Send + Unpin>;

pub(super) type WriteHalf = Box<dyn AsyncWrite + Send + Unpin>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Addr {
    Unix,
    Pipe(String),
    Tcp(u16),
}

#[cfg(windows)]
pub(super) fn named_pipe_path(data_dir: &Path) -> String {
    let canonical = dunce::canonicalize(data_dir).unwrap_or_else(|_| data_dir.to_path_buf());
    let norm = canonical.to_string_lossy().to_ascii_lowercase();
    let hash = blake3::hash(norm.as_bytes());
    let hex = hash.to_hex();
    let short = hex.as_str().get(..16).unwrap_or(hex.as_str());
    format!(r"\\.\pipe\vestige-{short}")
}

#[cfg(unix)]
pub(super) fn socket_path(data_dir: &Path) -> Option<PathBuf> {
    let path = data_dir.join(SOCKET_FILE);
    (path.as_os_str().len() <= SOCKET_PATH_MAX).then_some(path)
}

pub(super) enum Listener {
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
    pub(super) async fn bind(data_dir: &Path) -> io::Result<(Self, Addr)> {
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

    pub(super) async fn accept(&mut self) -> io::Result<Option<(ReadHalf, WriteHalf)>> {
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
                let connect_res = server.connect().await;
                let mut next_res = tokio::net::windows::named_pipe::ServerOptions::new()
                    .reject_remote_clients(true)
                    .create(&*name);
                for attempt in 0..3 {
                    if next_res.is_ok() {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(10 * (attempt + 1))).await;
                    next_res = tokio::net::windows::named_pipe::ServerOptions::new()
                        .reject_remote_clients(true)
                        .create(&*name);
                }
                let next = next_res?;
                let connected = std::mem::replace(server, next);
                if let Err(err) = connect_res {
                    debug!("named pipe client disconnected before accept completed: {err}");
                    return Ok(None);
                }
                let (read, write) = tokio::io::split(connected);
                Ok(Some((Box::new(read), Box::new(write))))
            }
        }
    }
}

#[cfg(unix)]
pub(super) fn unix_peer_is_us(stream: &UnixStream) -> bool {
    match stream.peer_cred() {
        Ok(cred) => cred.uid() == our_uid(),
        Err(err) => {
            debug!("attach refused: peer credentials are unreadable: {err}");
            false
        }
    }
}

#[cfg(unix)]
pub(super) fn unix_peer_is_owner(stream: &UnixStream, owner_pid: u32) -> bool {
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

pub(super) async fn connect(
    data_dir: &Path,
    endpoint: &Endpoint,
) -> io::Result<(ReadHalf, WriteHalf)> {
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
                    Err(err) if matches!(err.raw_os_error(), Some(2 | 231)) && attempts < 20 => {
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
    pub(super) addr: Addr,
    pub(super) token: String,
    pub pid: u32,
}

impl Endpoint {
    pub(super) fn render(&self) -> String {
        let addr = match &self.addr {
            Addr::Unix => "unix".to_string(),
            Addr::Pipe(name) => format!("pipe:{name}"),
            Addr::Tcp(port) => port.to_string(),
        };
        format!("{addr} {} {}\n", self.token, self.pid)
    }

    pub(super) fn parse(text: &str) -> Option<Self> {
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

pub(super) fn new_token() -> io::Result<String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes)
        .map_err(|err| io::Error::other(format!("the OS random source failed: {err}")))?;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    Ok(out)
}

static ATTACH_TMP_NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub(super) fn write_private_atomic(
    data_dir: &Path,
    filename: &str,
    content: &[u8],
) -> io::Result<()> {
    let seq = ATTACH_TMP_NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let staged = data_dir.join(format!("{filename}.{}.{seq}.tmp", std::process::id()));
    let _ = fs::remove_file(&staged); // SILENT-OK: clean any stale temp file for this pid/seq
    let mut options = File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let dst = data_dir.join(filename);
    let written = (|| {
        let mut file = options.open(&staged)?;
        file.write_all(content)?;
        file.sync_all()?;
        drop(file);
        let backoffs = [5u64, 10, 20, 40, 80, 160];
        let mut last_err = None;
        for attempt in 0..=backoffs.len() {
            match fs::rename(&staged, &dst) {
                Ok(()) => return Ok(()),
                Err(err)
                    if attempt < backoffs.len()
                        && (err.kind() == io::ErrorKind::PermissionDenied
                            || matches!(err.raw_os_error(), Some(5 | 32 | 33))) =>
                {
                    last_err = Some(err);
                    if let Some(&ms) = backoffs.get(attempt) {
                        std::thread::sleep(std::time::Duration::from_millis(ms));
                    }
                }
                Err(err) => {
                    last_err = Some(err);
                    break;
                }
            }
        }
        Err(last_err.unwrap_or_else(|| io::Error::other("atomic rename failed")))
    })();
    if written.is_err() {
        let _ = fs::remove_file(&staged); // SILENT-OK: clean temp file on write/rename error
    }
    written
}

pub(super) fn user_vestige_reflex_path(data_dir: &Path) -> Option<PathBuf> {
    let is_default = vestige_core::data_dir::default_data_dir().is_some_and(|def| def == data_dir);
    if !is_default {
        return None;
    }
    let user_vestige = crate::store_registry::vestige_home_dir()?.join(".vestige");
    (user_vestige.is_dir() && user_vestige != data_dir)
        .then(|| user_vestige.join(REFLEX_SOCKET_FILE))
}

pub(super) fn publish_endpoint(data_dir: &Path, endpoint: &Endpoint) -> io::Result<()> {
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

pub(super) fn publish_control_token(data_dir: &Path, control_token: &str) -> io::Result<()> {
    write_private_atomic(
        data_dir,
        CONTROL_FILE,
        format!("{control_token}\n").as_bytes(),
    )
}

pub(super) fn publish_role_token(data_dir: &Path, file: &str, tok: &str) -> io::Result<()> {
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
pub(super) fn retire_endpoint(data_dir: &Path, endpoint: &Endpoint, retire_control: bool) {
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
