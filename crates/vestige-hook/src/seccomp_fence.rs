//! Kernel-enforced syscall supervisor contract (`seccomp_unotify` + `ADDFD` + `openat2 RESOLVE_BENEATH`)
//! backed by alpha-equivalent slotted e-graph blocking.

mod net;
mod paths;
mod shell;

use crate::egraph_fence::{canonical_eclass_hash, split_for_exec_segments};

use net::is_blocked_endpoint;

/// Returns `true` when `addr` targets cloud metadata IMDS endpoints, including IPv6,
/// NAT64 (`64:ff9b::/96`, `64:ff9b:1::/48`), 6to4, octal, hex, or decimal aliases.
pub fn is_blocked_network_endpoint(addr: &str, port: u16) -> bool {
    is_blocked_endpoint(addr, port)
}
use paths::{OpenAtResolution, resolve_openat_target};
use shell::{
    direct_exec_canonical_line, direct_exec_stripped_flags_line, direct_word_digest,
    extract_shell_interpreter_script, strip_option_flags,
};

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

/// Linux `O_ACCMODE` mask (`0o3`) + write-intent open flags (`O_CREAT | O_TRUNC | O_APPEND`).
const OPEN_WRITE_INTENT_MASK: u32 = 0o3 | 0o100 | 0o1000 | 0o2000;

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
        /// Target TCP/UDP port (`0` for `AF_UNIX` domain sockets).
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
                let is_readonly = (*flags & OPEN_WRITE_INTENT_MASK) == 0;
                match resolve_openat_target(&self.workspace_root, path, is_readonly) {
                    Ok(OpenAtResolution::WorkspaceBeneath(resolved_beneath)) => {
                        KernelVerdict::InjectAddFd {
                            resolved_beneath,
                            flags: *flags,
                        }
                    }
                    Ok(OpenAtResolution::ReadonlySystemAllow) => KernelVerdict::Allow,
                    Err(reason) => KernelVerdict::DenyEacces {
                        reason: reason.to_string(),
                        canonical_hash: canonical_eclass_hash(path),
                    },
                }
            }
            SyscallOp::ExecVe { program, argv } => {
                if let Some(script) = extract_shell_interpreter_script(program, argv) {
                    let full_digest = canonical_eclass_hash(script);
                    if self.blocked_eclasses.contains(&full_digest) {
                        return KernelVerdict::DenyEacces {
                            reason: "slotted_egraph_execve_blocked".to_string(),
                            canonical_hash: full_digest,
                        };
                    }
                    for seg in split_for_exec_segments(script) {
                        if seg.starts_with("__depth_limit_exceeded__") {
                            return KernelVerdict::DenyEacces {
                                reason: "seccomp_shell_nesting_depth_exceeded".to_string(),
                                canonical_hash: canonical_eclass_hash(&seg),
                            };
                        }
                        let seg_digest = canonical_eclass_hash(&seg);
                        if self.blocked_eclasses.contains(&seg_digest) {
                            return KernelVerdict::DenyEacces {
                                reason: "slotted_egraph_subshell_segment_blocked".to_string(),
                                canonical_hash: seg_digest,
                            };
                        }
                        if let Some(stripped) = strip_option_flags(&seg)
                            && stripped != seg
                        {
                            let stripped_digest = canonical_eclass_hash(&stripped);
                            if self.blocked_eclasses.contains(&stripped_digest) {
                                return KernelVerdict::DenyEacces {
                                    reason: "slotted_egraph_flag_stripped_segment_blocked"
                                        .to_string(),
                                    canonical_hash: stripped_digest,
                                };
                            }
                        }
                    }
                } else {
                    // Non-shell binary `execve`: evaluate direct argv atomically without shell-splitting `;`/`|`/`&`!
                    let direct_line = direct_exec_canonical_line(program, argv);
                    let direct_digest = direct_word_digest(&direct_line);
                    if self.blocked_eclasses.contains(&direct_digest) {
                        return KernelVerdict::DenyEacces {
                            reason: "slotted_egraph_execve_blocked".to_string(),
                            canonical_hash: direct_digest,
                        };
                    }
                    let stripped_line = direct_exec_stripped_flags_line(program, argv);
                    if stripped_line != direct_line {
                        let stripped_digest = direct_word_digest(&stripped_line);
                        if self.blocked_eclasses.contains(&stripped_digest) {
                            return KernelVerdict::DenyEacces {
                                reason: "slotted_egraph_flag_stripped_segment_blocked".to_string(),
                                canonical_hash: stripped_digest,
                            };
                        }
                    }
                }
                KernelVerdict::Allow
            }
            SyscallOp::Connect { addr, port } => {
                if is_blocked_endpoint(addr, *port) {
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
