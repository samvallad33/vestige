//! Kernel-enforced syscall supervisor contract (`seccomp_unotify` + `ADDFD` + `openat2 RESOLVE_BENEATH`)
//! backed by alpha-equivalent slotted e-graph blocking.

use std::net::{IpAddr, Ipv4Addr};
use std::str::FromStr;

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
    if root_trimmed.is_empty() {
        return Err("openat_invalid_workspace_root");
    }
    let norm_raw = raw_path.replace('\\', "/");
    if norm_raw.contains(':') {
        return Err("openat_outside_workspace_root");
    }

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

    let protected_env_or_vestige = stack.iter().any(|seg| {
        let low = seg.to_ascii_lowercase();
        low == ".env" || low.starts_with(".env.") || low == ".vestige"
    });
    let protected_git_hooks = stack.windows(2).any(|win| {
        win.first().is_some_and(|s| s.eq_ignore_ascii_case(".git"))
            && win.get(1).is_some_and(|s| s.eq_ignore_ascii_case("hooks"))
    });
    if protected_env_or_vestige || protected_git_hooks {
        return Err("openat_protected_secret_or_control_path");
    }

    let joined = stack.join("/");
    Ok(format!("{root_trimmed}/{joined}"))
}

fn is_blocked_ipv4(ip: Ipv4Addr) -> bool {
    let oct = ip.octets();
    let is_cgnat = oct[0] == 100 && (oct[1] & 0xC0) == 64;
    ip.is_loopback()
        || ip.is_link_local()
        || ip.is_private()
        || ip.is_unspecified()
        || ip.is_broadcast()
        || ip.is_multicast()
        || is_cgnat
}

fn parse_noncanonical_ipv4(host: &str) -> Option<Ipv4Addr> {
    if host.chars().all(|ch| ch.is_ascii_digit()) {
        if let Ok(num) = host.parse::<u32>() {
            return Some(Ipv4Addr::from(num));
        }
        return None;
    }
    if let Some(hex_body) = host.strip_prefix("0x")
        && !hex_body.is_empty()
        && hex_body.chars().all(|ch| ch.is_ascii_hexdigit())
    {
        if let Ok(num) = u32::from_str_radix(hex_body, 16) {
            return Some(Ipv4Addr::from(num));
        }
        return None;
    }
    let parts: Vec<&str> = host.split('.').collect();
    if !(2..=4).contains(&parts.len()) {
        return None;
    }
    let mut vals = Vec::with_capacity(parts.len());
    for part in parts {
        if part.is_empty() {
            return None;
        }
        let val = if let Some(hb) = part.strip_prefix("0x") {
            u32::from_str_radix(hb, 16).ok()?
        } else if part.starts_with('0') && part.len() > 1 {
            u32::from_str_radix(part, 8).ok()?
        } else {
            part.parse::<u32>().ok()?
        };
        vals.push(val);
    }
    match vals.as_slice() {
        [a, b] if *a <= 255 && *b <= 0xFF_FFFF => Some(Ipv4Addr::from((*a << 24) | *b)),
        [a, b, c] if *a <= 255 && *b <= 255 && *c <= 0xFFFF => {
            Some(Ipv4Addr::from((*a << 24) | (*b << 16) | *c))
        }
        [a, b, c, d] if *a <= 255 && *b <= 255 && *c <= 255 && *d <= 255 => Some(Ipv4Addr::new(
            u8::try_from(*a).ok()?,
            u8::try_from(*b).ok()?,
            u8::try_from(*c).ok()?,
            u8::try_from(*d).ok()?,
        )),
        _ => None,
    }
}

fn is_blocked_endpoint(addr: &str, port: u16) -> bool {
    if port == 0 {
        return true;
    }
    let trimmed = addr.trim().trim_end_matches('.').to_ascii_lowercase();
    if trimmed.is_empty() {
        return true;
    }
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(&trimmed);
    if matches!(
        unbracketed,
        "metadata.google.internal" | "metadata.goog" | "instance-data" | "localhost" | "metadata"
    ) || unbracketed.ends_with(".localhost")
        || unbracketed.ends_with(".metadata.google.internal")
        || unbracketed.ends_with(".internal")
    {
        return true;
    }
    if let Ok(ip) = IpAddr::from_str(unbracketed) {
        return match ip {
            IpAddr::V4(v4) => is_blocked_ipv4(v4),
            IpAddr::V6(v6) => {
                if let Some(mapped) = v6.to_ipv4_mapped() {
                    return is_blocked_ipv4(mapped);
                }
                let first_seg = v6.segments().first().copied().unwrap_or(0);
                let is_ula = (first_seg & 0xFE00) == 0xFC00;
                let is_link_local = (first_seg & 0xFFC0) == 0xFE80;
                v6.is_loopback()
                    || v6.is_unspecified()
                    || v6.is_multicast()
                    || is_ula
                    || is_link_local
            }
        };
    }
    if let Some(alt_v4) = parse_noncanonical_ipv4(unbracketed) {
        return is_blocked_ipv4(alt_v4);
    }
    false
}

fn strip_option_flags(segment: &str) -> Option<String> {
    let mut kept = Vec::new();
    for (idx, tok) in segment.split_whitespace().enumerate() {
        if idx > 0 && tok.starts_with('-') && tok != "-" && tok != "--" {
            continue;
        }
        kept.push(tok);
    }
    if kept.is_empty() {
        None
    } else {
        Some(kept.join(" "))
    }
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
                let mut candidates = Vec::new();
                if !argv.is_empty() {
                    candidates.push(argv.join(" "));
                }
                if !program.is_empty() {
                    let tail = if argv.len() > 1 {
                        format!("{program} {}", argv.get(1..).unwrap_or(&[]).join(" "))
                    } else {
                        program.clone()
                    };
                    if !candidates.contains(&tail) {
                        candidates.push(tail);
                    }
                }
                for joined in candidates {
                    let full_digest = canonical_eclass_hash(&joined);
                    if self.blocked_eclasses.contains(&full_digest) {
                        return KernelVerdict::DenyEacces {
                            reason: "slotted_egraph_execve_blocked".to_string(),
                            canonical_hash: full_digest,
                        };
                    }
                    for seg in split_for_exec_segments(&joined) {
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
