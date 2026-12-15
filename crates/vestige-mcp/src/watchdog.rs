//! Security Fortress (#836 Vectors 2 & 3): Dual-Process Hydra Watchdog & OS Anti-Debugging Mitigation.

use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

pub const HEARTBEAT_INTERVAL: Duration = Duration::from_millis(10);
pub const HEARTBEAT_TIMEOUT: Duration = Duration::from_millis(30);
pub const SHUTDOWN_TOKEN_ENV: &str = "VESTIGE_SHUTDOWN_TOKEN";
pub const WATCHDOG_FLAG: &str = "--watchdog-child";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardeningStatus {
    pub anti_dump_applied: bool,
    pub platform: &'static str,
}

pub fn harden_process() -> HardeningStatus {
    #[cfg(target_os = "linux")]
    {
        #[allow(
            unsafe_code,
            reason = "Linux prctl(PR_SET_DUMPABLE) process hardening FFI requires unsafe"
        )]
        // SAFETY: PR_SET_DUMPABLE (4) with integer args (0, 0, 0, 0) touches no pointers and is thread-safe.
        let rc = unsafe { libc::prctl(4, 0, 0, 0, 0) };
        HardeningStatus {
            anti_dump_applied: rc == 0,
            platform: "linux",
        }
    }

    #[cfg(target_os = "windows")]
    {
        HardeningStatus {
            anti_dump_applied: apply_windows_mitigation(),
            platform: "windows",
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        HardeningStatus {
            anti_dump_applied: false,
            platform: std::env::consts::OS,
        }
    }
}

#[cfg(target_os = "windows")]
#[allow(
    unsafe_code,
    reason = "Win32 SetProcessMitigationPolicy process hardening FFI requires unsafe"
)]
fn apply_windows_mitigation() -> bool {
    #[repr(C)]
    struct ProcessMitigationStrictHandleCheckPolicy {
        flags: u32,
    }
    const PROCESS_STRICT_HANDLE_CHECK_POLICY: u32 = 2;
    unsafe extern "system" {
        fn SetProcessMitigationPolicy(
            mitigation_policy: u32,
            lp_buffer: *const std::ffi::c_void,
            dw_length: usize,
        ) -> i32;
    }
    let policy = ProcessMitigationStrictHandleCheckPolicy { flags: 0x1 };
    // SAFETY: `policy` is an initialized `#[repr(C)]` struct matching the buffer length passed to Win32.
    let ok = unsafe {
        SetProcessMitigationPolicy(
            PROCESS_STRICT_HANDLE_CHECK_POLICY,
            (&raw const policy).cast(),
            std::mem::size_of::<ProcessMitigationStrictHandleCheckPolicy>(),
        )
    };
    ok != 0
}

pub struct HydraWatchdog {
    child: Option<Child>,
    shutdown: Arc<AtomicBool>,
    shutdown_token: String,
    exe_path: PathBuf,
    respawn_count: Arc<AtomicUsize>,
}

impl HydraWatchdog {
    pub fn spawn(exe_path: PathBuf, shutdown_token: String) -> io::Result<Self> {
        let child = spawn_child(&exe_path, &shutdown_token)?;
        Ok(Self {
            child: Some(child),
            shutdown: Arc::new(AtomicBool::new(false)),
            shutdown_token,
            exe_path,
            respawn_count: Arc::new(AtomicUsize::new(0)),
        })
    }

    pub fn respawn_count(&self) -> usize {
        self.respawn_count.load(Ordering::SeqCst)
    }

    pub fn tick(&mut self) -> io::Result<bool> {
        if self.shutdown.load(Ordering::SeqCst) {
            return Ok(false);
        }
        let needs_respawn = match self.child.as_mut() {
            Some(child) => match child.try_wait()? {
                Some(_) => true,
                None => child
                    .stdin
                    .as_mut()
                    .is_some_and(|s| writeln!(s, "PING").is_err() || s.flush().is_err()),
            },
            None => true,
        };
        if needs_respawn {
            self.child = Some(spawn_child(&self.exe_path, &self.shutdown_token)?);
            self.respawn_count.fetch_add(1, Ordering::SeqCst);
            return Ok(true);
        }
        Ok(false)
    }

    pub fn shutdown_authenticated(&mut self) -> io::Result<()> {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(mut child) = self.child.take() {
            if let Some(stdin) = child.stdin.as_mut() {
                let _ = writeln!(stdin, "SHUTDOWN {}", self.shutdown_token);
                let _ = stdin.flush();
            }
            let start = Instant::now();
            while start.elapsed() < Duration::from_millis(200) {
                if child.try_wait()?.is_some() {
                    return Ok(());
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            let _ = child.kill();
            let _ = child.wait();
        }
        Ok(())
    }
}

impl Drop for HydraWatchdog {
    fn drop(&mut self) {
        let _ = self.shutdown_authenticated();
    }
}

fn spawn_child(exe_path: &Path, shutdown_token: &str) -> io::Result<Child> {
    Command::new(exe_path)
        .arg(WATCHDOG_FLAG)
        .env(SHUTDOWN_TOKEN_ENV, shutdown_token)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
}

pub fn run_watchdog_child_loop() -> io::Result<()> {
    let _ = harden_process();
    let expected_token = std::env::var(SHUTDOWN_TOKEN_ENV).unwrap_or_default();
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in BufReader::new(stdin.lock()).lines() {
        let Ok(line) = line else { break };
        if let Some(token) = line.strip_prefix("SHUTDOWN ") {
            if !expected_token.is_empty() && token.trim() == expected_token {
                let _ = writeln!(stdout, "ACK_SHUTDOWN");
                let _ = stdout.flush();
                return Ok(());
            }
        } else if line.trim() == "PING" {
            let _ = writeln!(stdout, "PONG");
            let _ = stdout.flush();
        }
    }
    Ok(())
}
