//! Pure-Rust Git engine (`gix`), RFC C-path unquoting, pure-Rust `patch-id --stable`,
//! OS-sandboxed `Vec<String>` argv oracle runner (`process-wrap` `JobObject`/`ProcessGroup`
//! with `env_clear()` and 4KB head/tail ring capture), pure in-memory hunk patching, and
//! two-stage deterministic `ddmin` + `ProbDD` counterfactual minimizer (Phase P3 / Module 3A).

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

#[path = "git_native/blame.rs"]
mod blame;
#[path = "git_native/hunks.rs"]
mod hunks;
#[path = "git_native/oracle.rs"]
mod oracle;
pub use blame::*;
pub use hunks::*;
pub use oracle::*;

/// Default per-oracle-invocation wall-clock timeout (15s; configurable up to 30s).
pub const DEFAULT_ORACLE_TIMEOUT_SECS: u64 = 15;
/// Hard ceiling for per-oracle-invocation wall-clock timeout (30s).
pub const MAX_ORACLE_TIMEOUT_SECS: u64 = 30;
/// Hard global wall-clock budget for an entire `ablate` run (60s).
pub const GLOBAL_ABLATE_BUDGET_SECS: u64 = 60;
/// Bounded ring-buffer head/tail capture size (4 KiB each).
pub const RING_CAPTURE_HALF_BYTES: usize = 4_096;

/// Strict environment variable allowlist preserved after `env_clear()` when executing
/// sandboxed ablation oracles (never leaks API keys, tokens, or SSH agent sockets).
const ORACLE_ENV_ALLOWLIST: &[&str] = &[
    "PATH",
    "HOME",
    "USERPROFILE",
    "TEMP",
    "TMP",
    "TMPDIR",
    "SystemRoot",
    "WINDIR",
    "PATHEXT",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "CARGO_TARGET_DIR",
    "LANG",
    "LC_ALL",
];

/// Canonicalize a repository path without Windows `\\?\` UNC prefixes via `dunce`.
pub fn canonical_repo_path(path: &Path) -> Result<PathBuf, String> {
    dunce::canonicalize(path).map_err(|e| {
        format!(
            "cannot canonicalize repository path {}: {e}",
            path.display()
        )
    })
}

// ============================================================================
// 1. COMPLETE GIT C-QUOTED PATH UNESCAPER
// ============================================================================

/// Unquote a Git C-escaped filename (handles surrounding `"..."`, octal UTF-8 byte
/// sequences like `\303\251` -> `é`, and standard C escapes `\t`, `\n`, `\r`, `\\`, `\"`).
#[must_use]
pub fn unquote_git_c_path(raw: &str) -> String {
    let trimmed = raw.trim();
    let Some(inner) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
        return trimmed.to_string();
    };
    let bytes = inner.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;

    while i < bytes.len() {
        let Some(&b) = bytes.get(i) else {
            break;
        };
        if b != b'\\' {
            out.push(b);
            i += 1;
            continue;
        }
        let Some(&esc) = bytes.get(i + 1) else {
            out.push(b'\\');
            break;
        };
        match esc {
            b'a' => {
                out.push(0x07);
                i += 2;
            }
            b'b' => {
                out.push(0x08);
                i += 2;
            }
            b't' => {
                out.push(b'\t');
                i += 2;
            }
            b'n' => {
                out.push(b'\n');
                i += 2;
            }
            b'v' => {
                out.push(0x0B);
                i += 2;
            }
            b'f' => {
                out.push(0x0C);
                i += 2;
            }
            b'r' => {
                out.push(b'\r');
                i += 2;
            }
            b'"' => {
                out.push(b'"');
                i += 2;
            }
            b'\\' => {
                out.push(b'\\');
                i += 2;
            }
            b'0'..=b'3' => {
                if let (Some(&d1), Some(&d2)) = (bytes.get(i + 2), bytes.get(i + 3))
                    && (b'0'..=b'7').contains(&d1)
                    && (b'0'..=b'7').contains(&d2)
                {
                    let val = ((esc - b'0') << 6) | ((d1 - b'0') << 3) | (d2 - b'0');
                    out.push(val);
                    i += 4;
                } else {
                    out.push(esc);
                    i += 2;
                }
            }
            other => {
                out.push(other);
                i += 2;
            }
        }
    }

    String::from_utf8_lossy(&out).into_owned()
}
