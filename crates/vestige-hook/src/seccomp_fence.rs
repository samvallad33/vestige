//! Kernel-enforced syscall supervisor contract (`seccomp_unotify` + `ADDFD` + `openat2 RESOLVE_BENEATH`)
//! backed by alpha-equivalent slotted e-graph blocking.

use crate::egraph_fence::{canonical_eclass_hash, split_for_exec_segments};

#[cfg(target_os = "linux")]
/// Linux `seccomp(2)` flag installing a user-space notification listener FD.
pub const SECCOMP_FILTER_FLAG_NEW_LISTENER: u32 = 1 << 3;

#[cfg(target_os = "linux")]
/// Linux `seccomp(2)` flag marking unotify wait states killable by fatal signals.
pub const SECCOMP_FILTER_FLAG_WAIT_KILLABLE_RECV: u32 = 1 << 5;

#[cfg(target_os = "linux")]
/// Linux `SECCOMP_ADDFD_FLAG_SEND` injecting an opened fd and returning atomically.
pub const SECCOMP_ADDFD_FLAG_SEND: u32 = 1 << 1;

#[cfg(target_os = "linux")]
/// Linux `openat2(2)` confinement flag preventing escapes above `dirfd` via symlinks or `..`.
pub const RESOLVE_BENEATH: u64 = 0x08;

/// Intercepted kernel syscall operation inspected by [`SeccompSupervisorPolicy`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SyscallOp {
    /// Trapped `openat` / `openat2` file descriptor open request.
    OpenAt {
        /// Raw path string read from tracee memory or symlink inspection.
        path: String,
        /// Open flags requested by the process.
        flags: u32,
    },
    /// Trapped `execve` process execution request.
    ExecVe {
        /// Executable program path or name.
        program: String,
        /// Full argv array passed to `execve`.
        argv: Vec<String>,
    },
    /// Trapped outbound network socket connection request.
    Connect {
        /// Target IP/host string.
        addr: String,
        /// Target TCP/UDP port.
        port: u16,
    },
}

/// TOCTOU-guard cookie corresponding to `SECCOMP_IOCTL_NOTIF_ID_VALID`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotifCookie {
    /// Kernel-assigned notification ID (`notif.id`).
    pub id: u64,
    /// Tracee process ID.
    pub pid: u32,
    /// True iff `SECCOMP_IOCTL_NOTIF_ID_VALID` confirmed the cookie stayed valid through read + eval.
    pub valid: bool,
}

/// Kernel supervisor verdict returned to the `seccomp_unotify` ioctl loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KernelVerdict {
    /// Inject confined fd directly via `SECCOMP_IOCTL_NOTIF_ADDFD | SECCOMP_ADDFD_FLAG_SEND`.
    InjectAddFd {
        /// Lexically confined path strictly beneath `workspace_root`.
        resolved_beneath: String,
        /// Sanitized open flags.
        flags: u32,
    },
    /// Allow syscall continuation.
    Allow,
    /// Fail closed with `-EACCES` and canonical e-graph hash proof.
    DenyEacces {
        /// Human-readable enforcement explanation.
        reason: String,
        /// Alpha-equivalent canonical e-class hash of the blocked target.
        canonical_hash: [u8; 32],
    },
}

/// Confines `raw_path` lexically beneath `root`, rejecting `..` escapes, out-of-root absolute paths,
/// and protected secret/control paths.
fn resolve_strictly_beneath(root: &str, raw_path: &str) -> Result<String, &'static str> {
    let norm_root = root.replace('\\', "/");
    let root_trimmed = norm_root.trim_end_matches('/');
    let norm_raw = raw_path.replace('\\', "/");

    let candidate_rel = if norm_raw.starts_with('/') {
        let with_slash = format!("{root_trimmed}/");
        if let Some(stripped) = norm_raw.strip_prefix(&with_slash) {
            stripped.to_string()
        } else {
            return Err("openat_outside_workspace_root");
        }
    } else {
        norm_raw
    };

    let mut stack: Vec<&str> = Vec::new();
    for seg in candidate_rel.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            if stack.pop().is_none() {
                return Err("openat_resolve_beneath_escape");
            }
            continue;
        }
        stack.push(seg);
    }

    let joined = stack.join("/");
    let lower = joined.to_ascii_lowercase();
    if lower == ".env"
        || lower.ends_with("/.env")
        || lower.starts_with(".env.")
        || lower.contains("/.env.")
        || lower.starts_with(".vestige/")
        || lower == ".vestige"
        || lower.starts_with(".git/hooks")
    {
        return Err("openat_protected_secret_or_control_path");
    }

    Ok(format!("{root_trimmed}/{joined}"))
}

/// Fail-closed supervisor evaluating trapped `openat`, `execve`, and `connect` syscalls
/// against `RESOLVE_BENEATH` boundaries and slotted e-graph blocked canonical classes.
#[derive(Clone, Debug)]
pub struct SeccompSupervisorPolicy {
    workspace_root: String,
    blocked_eclasses: Vec<[u8; 32]>,
}

impl SeccompSupervisorPolicy {
    /// Creates a new supervisor confined to `workspace_root`.
    pub fn new(workspace_root: &str) -> Self {
        Self {
            workspace_root: workspace_root.to_string(),
            blocked_eclasses: Vec::new(),
        }
    }

    /// Registers a forbidden expression by its alpha-equivalent slotted e-class digest.
    pub fn block_expression(&mut self, expr: &str) {
        let digest = canonical_eclass_hash(expr);
        if !self.blocked_eclasses.contains(&digest) {
            self.blocked_eclasses.push(digest);
        }
    }

    /// Evaluates a trapped notification cookie and syscall payload into a [`KernelVerdict`].
    pub fn evaluate(&self, cookie: &NotifCookie, op: &SyscallOp) -> KernelVerdict {
        if !cookie.valid {
            return KernelVerdict::DenyEacces {
                reason: "SECCOMP_IOCTL_NOTIF_ID_VALID_failed_toctou".to_string(),
                canonical_hash: [0_u8; 32],
            };
        }

        match op {
            SyscallOp::OpenAt { path, flags } => {
                match resolve_strictly_beneath(&self.workspace_root, path) {
                    Ok(resolved_beneath) => KernelVerdict::InjectAddFd {
                        resolved_beneath,
                        flags: *flags,
                    },
                    Err(reason) => KernelVerdict::DenyEacces {
                        reason: reason.to_string(),
                        canonical_hash: canonical_eclass_hash(path),
                    },
                }
            }
            SyscallOp::ExecVe { program, argv } => {
                let joined = if argv.is_empty() {
                    program.clone()
                } else {
                    argv.join(" ")
                };
                let full_digest = canonical_eclass_hash(&joined);
                if self.blocked_eclasses.contains(&full_digest) {
                    return KernelVerdict::DenyEacces {
                        reason: "slotted_egraph_execve_blocked".to_string(),
                        canonical_hash: full_digest,
                    };
                }
                for seg in split_for_exec_segments(&joined) {
                    let seg_digest = canonical_eclass_hash(&seg);
                    if self.blocked_eclasses.contains(&seg_digest) {
                        return KernelVerdict::DenyEacces {
                            reason: "slotted_egraph_subshell_segment_blocked".to_string(),
                            canonical_hash: seg_digest,
                        };
                    }
                }
                KernelVerdict::Allow
            }
            SyscallOp::Connect { addr, port } => {
                let norm = addr.trim().to_ascii_lowercase();
                if norm.is_empty()
                    || norm == "169.254.169.254"
                    || norm == "metadata.google.internal"
                    || *port == 0
                {
                    return KernelVerdict::DenyEacces {
                        reason: "seccomp_blocked_metadata_or_invalid_endpoint".to_string(),
                        canonical_hash: canonical_eclass_hash(addr),
                    };
                }
                KernelVerdict::Allow
            }
        }
    }
}
