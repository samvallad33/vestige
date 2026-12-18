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

fn is_env_template_file(seg_low: &str) -> bool {
    matches!(
        seg_low,
        ".env.example" | ".env.sample" | ".env.template" | ".env.dist"
    )
}

fn is_secret_env_or_control_segment(seg_low: &str) -> bool {
    if is_env_template_file(seg_low) {
        return false;
    }
    seg_low == ".env"
        || seg_low.starts_with(".env.")
        || seg_low == ".vestige"
        || seg_low == ".operator"
}

fn has_windows_drive_root(path: &str) -> bool {
    path.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
        && path.as_bytes().get(1) == Some(&b':')
        && path.as_bytes().get(2).is_none_or(|&b| b == b'/')
}

enum OpenAtResolution {
    WorkspaceBeneath(String),
    ReadonlySystemAllow,
}

fn normalize_absolute_posix(raw: &str) -> Option<String> {
    let mut expanded = raw.trim().replace('\\', "/");
    if expanded == "~" || expanded.starts_with("~/") {
        let home = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map_or_else(|| "/home/user".to_string(), |s| s.replace('\\', "/"));
        expanded = if let Some(rest) = expanded.strip_prefix("~/") {
            format!("{}/{rest}", home.trim_end_matches('/'))
        } else {
            home
        };
    }
    if !expanded.starts_with('/') {
        return None;
    }
    let mut stack: Vec<&str> = Vec::new();
    for seg in expanded.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            stack.pop()?;
            continue;
        }
        stack.push(seg);
    }
    Some(format!("/{}", stack.join("/")))
}

fn is_allowed_readonly_system_path(abs_norm: &str) -> bool {
    let low = abs_norm.to_ascii_lowercase();
    if low.split('/').any(is_secret_env_or_control_segment)
        || ["/etc/shadow", "/.ssh/", "/.aws/", "/.gnupg/", "/.kube/"]
            .iter()
            .any(|s| low.contains(s))
    {
        return false;
    }
    [
        "/lib/",
        "/lib64/",
        "/lib32/",
        "/usr/",
        "/tmp/",
        "/private/tmp/",
        "/var/tmp/",
        "/dev/null",
        "/dev/urandom",
        "/dev/zero",
        "/etc/ld.so",
        "/etc/resolv.conf",
        "/etc/ssl/",
        "/etc/pki/",
        "/proc/self/",
    ]
    .iter()
    .any(|p| low == p.trim_end_matches('/') || low.starts_with(p))
        || low.contains("/.cargo/")
        || low.ends_with("/.cargo")
        || low.contains("/.rustup/")
        || low.ends_with("/.rustup")
}

/// Confines `raw_path` lexically beneath `root` (allowing `O_RDONLY` system/toolchain/template reads
/// and POSIX `:` filenames while blocking `..` escapes and secret/hook tamper).
fn resolve_openat_target(
    root: &str,
    raw_path: &str,
    is_readonly: bool,
) -> Result<OpenAtResolution, &'static str> {
    let norm_root = root.replace('\\', "/");
    let root_trimmed = norm_root.trim_end_matches('/');
    if root_trimmed.is_empty() {
        return Err("openat_invalid_workspace_root");
    }
    let norm_raw = raw_path.trim().replace('\\', "/");
    if norm_raw.is_empty() {
        return Err("openat_empty_path");
    }
    if has_windows_drive_root(&norm_raw) && !has_windows_drive_root(root_trimmed) {
        return Err("openat_outside_workspace_root");
    }

    if (norm_raw.starts_with('/') || norm_raw.starts_with("~/") || norm_raw == "~")
        && norm_raw != root_trimmed
        && !norm_raw.starts_with(&format!("{root_trimmed}/"))
    {
        if is_readonly
            && let Some(abs_norm) = normalize_absolute_posix(&norm_raw)
            && is_allowed_readonly_system_path(&abs_norm)
        {
            return Ok(OpenAtResolution::ReadonlySystemAllow);
        }
        return Err("openat_outside_workspace_root");
    }

    let candidate_rel = if norm_raw == root_trimmed {
        String::new()
    } else if norm_raw.starts_with('/') {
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

    let touches_secret_or_control = stack
        .iter()
        .any(|seg| is_secret_env_or_control_segment(&seg.to_ascii_lowercase()));
    let touches_git_hooks = !is_readonly
        && stack.windows(2).any(|win| {
            win.first().is_some_and(|s| s.eq_ignore_ascii_case(".git"))
                && win.get(1).is_some_and(|s| s.eq_ignore_ascii_case("hooks"))
        });
    if touches_secret_or_control || touches_git_hooks {
        return Err("openat_protected_secret_or_control_path");
    }

    if stack.is_empty() {
        Ok(OpenAtResolution::WorkspaceBeneath(root_trimmed.to_string()))
    } else {
        Ok(OpenAtResolution::WorkspaceBeneath(format!(
            "{root_trimmed}/{}",
            stack.join("/")
        )))
    }
}

fn is_imds_ipv4(ip: Ipv4Addr) -> bool {
    // Cloud metadata IMDS link-local range 169.254.0.0/16 (AWS/GCP/Azure/DigitalOcean/ECS),
    // Azure WireServer (168.63.129.16), and Alibaba Cloud IMDS (100.100.100.200).
    ip.is_link_local()
        || ip == Ipv4Addr::new(168, 63, 129, 16)
        || ip == Ipv4Addr::new(100, 100, 100, 200)
}

fn parse_noncanonical_ipv4(host: &str) -> Option<Ipv4Addr> {
    if !host.is_empty() && host.chars().all(|ch| ch.is_ascii_digit()) {
        return host.parse::<u32>().ok().map(Ipv4Addr::from);
    }
    if let Some(hex_body) = host.strip_prefix("0x")
        && !hex_body.is_empty()
        && hex_body.chars().all(|ch| ch.is_ascii_hexdigit())
    {
        return u32::from_str_radix(hex_body, 16).ok().map(Ipv4Addr::from);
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
    let trimmed = addr.trim().trim_end_matches('.').to_ascii_lowercase();
    // Allow AF_UNIX domain sockets (`port == 0` with empty or filesystem socket path).
    if trimmed.is_empty() {
        return port != 0;
    }
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(&trimmed);
    if matches!(
        unbracketed,
        "metadata.google.internal"
            | "metadata.goog"
            | "instance-data"
            | "instance-data.ec2.internal"
    ) || unbracketed.ends_with(".metadata.google.internal")
    {
        return true;
    }
    if let Ok(ip) = IpAddr::from_str(unbracketed) {
        return match ip {
            IpAddr::V4(v4) => is_imds_ipv4(v4),
            IpAddr::V6(v6) => {
                if let Some(mapped) = v6.to_ipv4_mapped() {
                    return is_imds_ipv4(mapped);
                }
                // Deprecated IPv4-compatible IPv6 (`::169.254.169.254`).
                let segs = v6.segments();
                if segs[..6] == [0, 0, 0, 0, 0, 0] {
                    let compat = Ipv4Addr::new(
                        u8::try_from(segs[6] >> 8).unwrap_or(0),
                        u8::try_from(segs[6] & 0xFF).unwrap_or(0),
                        u8::try_from(segs[7] >> 8).unwrap_or(0),
                        u8::try_from(segs[7] & 0xFF).unwrap_or(0),
                    );
                    if is_imds_ipv4(compat) {
                        return true;
                    }
                }
                // AWS EC2 IPv6 IMDS (`fd00:ec2::254`) and link-local IMDS (`fe80::a9fe:a9fe`).
                segs == [0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254]
                    || segs == [0xfe80, 0, 0, 0, 0, 0, 0xa9fe, 0xa9fe]
            }
        };
    }
    if let Some(alt_v4) = parse_noncanonical_ipv4(unbracketed) {
        return is_imds_ipv4(alt_v4);
    }
    false
}

fn is_semantic_dry_run_flag(tok: &str) -> bool {
    let low = tok.to_ascii_lowercase();
    if matches!(
        low.as_str(),
        "--dry-run" | "--dryrun" | "--dry_run" | "--check" | "--what-if"
    ) {
        return true;
    }
    for prefix in ["--dry-run=", "--dryrun=", "--dry_run="] {
        if let Some(val) = low.strip_prefix(prefix) {
            return matches!(val.trim(), "true" | "1" | "yes" | "client" | "server");
        }
    }
    false
}

fn strip_option_flags(segment: &str) -> Option<String> {
    let mut kept = Vec::new();
    for (idx, tok) in segment.split_whitespace().enumerate() {
        if idx > 0
            && tok.starts_with('-')
            && tok != "-"
            && tok != "--"
            && !is_semantic_dry_run_flag(tok)
        {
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

fn exe_basename_lower(raw: &str) -> String {
    let norm = raw.replace('\\', "/");
    let leaf = norm.rsplit('/').next().unwrap_or(&norm);
    leaf.strip_suffix(".exe")
        .unwrap_or(leaf)
        .to_ascii_lowercase()
}

fn is_shell_interpreter_base(base: &str) -> bool {
    matches!(
        base,
        "sh" | "bash" | "zsh" | "dash" | "ksh" | "ash" | "pwsh" | "powershell" | "cmd"
    )
}

fn flag_requests_shell_script(base: &str, flag: &str) -> bool {
    let low = flag.to_ascii_lowercase();
    if matches!(base, "pwsh" | "powershell") {
        return matches!(low.as_str(), "-c" | "-command" | "/c");
    }
    if base == "cmd" {
        return matches!(low.as_str(), "/c" | "/k" | "/r");
    }
    if low == "-c" {
        return true;
    }
    low.starts_with('-')
        && !low.starts_with("--")
        && low.len() > 1
        && low.chars().skip(1).any(|c| c == 'c')
}

/// Unwraps leading `env` / `command` / `exec` / `nice` / `nohup` / `timeout` argv elements
/// and returns `Some(script_arg)` ONLY when the target program is an actual shell interpreter
/// invoked with a `-c` / `-Command` / `/c` script string.
fn extract_shell_interpreter_script<'a>(program: &'a str, argv: &'a [String]) -> Option<&'a str> {
    let head_prog = if argv.is_empty() {
        program
    } else {
        let b_prog = exe_basename_lower(program);
        if is_shell_interpreter_base(&b_prog)
            || matches!(
                b_prog.as_str(),
                "env" | "nice" | "nohup" | "timeout" | "command" | "exec"
            )
        {
            program
        } else {
            argv.first().map_or(program, String::as_str)
        }
    };

    let mut cur_base = exe_basename_lower(head_prog);
    let mut idx = 1_usize;
    while idx <= argv.len() {
        if matches!(
            cur_base.as_str(),
            "env" | "command" | "exec" | "nohup" | "nice"
        ) {
            while let Some(arg) = argv.get(idx) {
                if arg == "--" {
                    idx += 1;
                    break;
                }
                if cur_base == "env" && arg.contains('=') && !arg.starts_with('-') {
                    idx += 1;
                    continue;
                }
                if !arg.starts_with('-') || arg == "-" {
                    break;
                }
                if (cur_base == "env"
                    && matches!(arg.as_str(), "-C" | "-u" | "--chdir" | "--unset"))
                    || (cur_base == "nice" && arg == "-n")
                {
                    idx += 2;
                } else {
                    idx += 1;
                }
            }
            let next_prog = argv.get(idx)?;
            cur_base = exe_basename_lower(next_prog);
            idx += 1;
            continue;
        }
        if cur_base == "timeout" {
            while let Some(arg) = argv.get(idx) {
                if !arg.starts_with('-') {
                    idx += 1; // consume duration
                    break;
                }
                idx += if matches!(arg.as_str(), "-k" | "-s" | "--kill-after" | "--signal") {
                    2
                } else {
                    1
                };
            }
            let next_prog = argv.get(idx)?;
            cur_base = exe_basename_lower(next_prog);
            idx += 1;
            continue;
        }
        break;
    }

    if !is_shell_interpreter_base(&cur_base) {
        return None;
    }
    while let Some(arg) = argv.get(idx) {
        if arg == "--" || (!arg.starts_with('-') && !arg.starts_with('/')) {
            break;
        }
        if flag_requests_shell_script(&cur_base, arg) {
            return argv.get(idx + 1).map(String::as_str);
        }
        idx += 1;
    }
    None
}

fn direct_exec_canonical_line(program: &str, argv: &[String]) -> String {
    let head_raw = if program.is_empty() {
        argv.first().map_or("", String::as_str)
    } else {
        program
    };
    let head = if head_raw.starts_with("./") || head_raw.starts_with("../") {
        head_raw.replace('\\', "/")
    } else {
        exe_basename_lower(head_raw)
    };
    let mut parts = vec![head];
    for arg in argv.iter().skip(1) {
        parts.push(arg.clone());
    }
    parts.join(" ")
}

fn direct_exec_stripped_flags_line(program: &str, argv: &[String]) -> String {
    let head_raw = if program.is_empty() {
        argv.first().map_or("", String::as_str)
    } else {
        program
    };
    let head = if head_raw.starts_with("./") || head_raw.starts_with("../") {
        head_raw.replace('\\', "/")
    } else {
        exe_basename_lower(head_raw)
    };
    let mut parts = vec![head];
    for arg in argv.iter().skip(1) {
        if arg.starts_with('-') && arg != "-" && arg != "--" && !is_semantic_dry_run_flag(arg) {
            continue;
        }
        parts.push(arg.clone());
    }
    parts.join(" ")
}

fn direct_word_digest(line: &str) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"vestige:slotted-egraph:v1");
    hasher.update(line.as_bytes());
    *hasher.finalize().as_bytes()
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
