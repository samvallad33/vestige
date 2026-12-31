//! Commit receipts: deterministic commit facts, pre-commit gates, and post-commit Strata receipts read from git plumbing.

use std::collections::HashSet;
use std::path::Path;
use std::process::{Command, Stdio};

#[path = "commit_receipt/hooks.rs"]
mod hooks;
#[path = "commit_receipt/post_commit.rs"]
mod post_commit;
pub use hooks::*;
pub use post_commit::*;

pub const AUTO_TAG: &str = "commit-receipt-auto";
pub const RECEIPT_TAG: &str = "commit-receipt";
pub const MAX_FILES: usize = 64;

const HOOK_MARK: &str = "# vestige-git-hook v1";
const ABANDONED_STOP_TTL_SECS: i64 = 300;
const DIFF_CACHED_FLAGS: &[&str] = &[
    "-c",
    "diff.mnemonicPrefix=false",
    "-c",
    "diff.noprefix=false",
    "diff",
    "--cached",
    "--no-ext-diff",
    "--no-color",
    "--src-prefix=a/",
    "--dst-prefix=b/",
];

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FileRanges {
    pub path: String,
    pub ranges: Vec<(u32, u32)>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct CommitFacts {
    pub sha: String,
    pub parents: Vec<String>,
    pub branch: Option<String>,
    pub author: String,
    pub subject: String,
    pub files: Vec<FileRanges>,
}

fn prefix_str(s: &str, max: usize) -> &str {
    s.get(..s.len().min(max)).unwrap_or(s)
}

fn git(repo: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["-c", "core.fsmonitor=false", "-c", "color.ui=false"])
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

fn is_hex(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn parse_hunk_header_counts(line: &str) -> Option<(u32, u32, u32)> {
    let rest = line.strip_prefix("@@ ")?;
    let (header_part, _) = rest.split_once(" @@")?;
    let mut old_count: Option<u32> = None;
    let mut new_start: Option<u32> = None;
    let mut new_count: Option<u32> = None;
    for token in header_part.split_whitespace() {
        if let Some(old_spec) = token.strip_prefix('-') {
            old_count = match old_spec.split_once(',') {
                Some((_, c)) => c.parse::<u32>().ok(),
                None => old_spec.parse::<u32>().ok().map(|_| 1),
            };
        } else if let Some(new_spec) = token.strip_prefix('+') {
            if let Some((s, c)) = new_spec.split_once(',') {
                new_start = s.parse::<u32>().ok();
                new_count = c.parse::<u32>().ok();
            } else {
                new_start = new_spec.parse::<u32>().ok();
                new_count = Some(1);
            }
        }
    }
    Some((old_count?, new_start?, new_count?))
}

/// Parse `git diff -U0` (or unified diff) output into per-file new-side ranges,
/// tracking exact hunk line counts so added `++x` or deleted `-- sql` lines inside
/// hunk bodies never masquerade as `+++ ` / `--- ` file headers.
pub fn parse_unified_zero(diff: &str) -> Vec<FileRanges> {
    let mut files: Vec<FileRanges> = Vec::new();
    let mut minus_path: Option<String> = None;
    let mut old_rem: u32 = 0;
    let mut new_rem: u32 = 0;

    for line in diff.lines() {
        if old_rem > 0 || new_rem > 0 {
            if line.starts_with('\\') {
                continue;
            }
            if old_rem > 0 && line.starts_with('-') {
                old_rem -= 1;
                continue;
            }
            if new_rem > 0 && line.starts_with('+') {
                new_rem -= 1;
                continue;
            }
            if old_rem > 0 && new_rem > 0 && (line.starts_with(' ') || line.is_empty()) {
                old_rem -= 1;
                new_rem -= 1;
                continue;
            }
            old_rem = 0;
            new_rem = 0;
        }

        if line.starts_with("diff --git ") {
            minus_path = None;
            continue;
        }
        if let Some(rest) = line.strip_prefix("--- ") {
            minus_path = rest.strip_prefix("a/").map(str::to_string);
            continue;
        }
        if let Some(rest) = line.strip_prefix("+++ ") {
            let path = rest
                .strip_prefix("b/")
                .map_or_else(|| minus_path.clone().unwrap_or_default(), str::to_string);
            if !path.is_empty() && path != "/dev/null" {
                files.push(FileRanges {
                    path,
                    ranges: Vec::new(),
                });
            }
            continue;
        }
        if let Some((old_c, start, count)) = parse_hunk_header_counts(line) {
            old_rem = old_c;
            new_rem = count;
            if let Some(file) = files.last_mut() {
                let end = start.saturating_add(count).saturating_sub(1);
                file.ranges.push((start, end.max(start.saturating_sub(1))));
            }
        }
    }
    files
}

/// Read the facts of `rev` (normally `HEAD`) in `repo`.
pub fn read(repo: &Path, rev: &str) -> Option<CommitFacts> {
    let line = git(repo, &["rev-list", "--parents", "-n", "1", rev, "--"])?;
    let mut ids = line.split_whitespace().map(str::to_string);
    let sha = ids.next().filter(|s| is_hex(s))?;
    let parents: Vec<String> = ids.filter(|s| is_hex(s)).collect();
    let head = git(repo, &["rev-parse", "HEAD"]).unwrap_or_default();
    let branch = (head.trim() == sha)
        .then(|| git(repo, &["symbolic-ref", "--short", "-q", "HEAD"]))
        .flatten()
        .map(|b| b.trim().to_string())
        .filter(|b| !b.is_empty());
    let meta = git(repo, &["show", "-s", "--format=%an <%ae>%n%s", &sha])?;
    let mut meta = meta.lines();
    let author = meta.next().unwrap_or("").trim().to_string();
    let subject = meta.next().unwrap_or("").trim().to_string();
    let diff = git(
        repo,
        &[
            "show",
            "-U0",
            "--format=",
            "--no-ext-diff",
            "--no-renames",
            "--first-parent",
            &sha,
        ],
    )
    .unwrap_or_default();
    Some(CommitFacts {
        sha,
        parents,
        branch,
        author,
        subject,
        files: parse_unified_zero(&diff),
    })
}

fn listed_ranges(text: &str, path: &str) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    if path.is_empty() {
        return out;
    }
    let key = format!("{path}:");
    let mut from = 0;
    while let Some(sub) = text.get(from..) {
        let Some(i) = sub.find(&key) else {
            break;
        };
        let start = from + i + key.len();
        let list: String = text
            .get(start..)
            .unwrap_or("")
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '-' || *c == ',')
            .collect();
        for item in list.split(',').filter(|s| !s.is_empty()) {
            let pair = match item.split_once('-') {
                Some((a, b)) => (a.parse::<u32>().ok(), b.parse::<u32>().ok()),
                None => (item.parse::<u32>().ok(), item.parse::<u32>().ok()),
            };
            if let (Some(a), Some(b)) = pair {
                out.push((a, b));
            }
        }
        from = start;
    }
    out
}

fn contains_ci(hay: &str, needle: &str) -> bool {
    !needle.is_empty()
        && hay
            .to_ascii_lowercase()
            .contains(&needle.to_ascii_lowercase())
}

fn cached_rustc_version() -> Option<&'static str> {
    static VER: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    VER.get_or_init(|| {
        let out = Command::new("rustc")
            .arg("--version")
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let ver = text.split_whitespace().nth(1)?;
        (!ver.is_empty()
            && ver
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-'))
        .then(|| ver.to_string())
    })
    .as_deref()
}

fn detect_actor_tag() -> &'static str {
    const AGENT_SESSION_VARS: &[&str] = &[
        "VESTIGE_AGENT_SESSION",
        "CLAUDE_SESSION_ID",
        "CODEX_SESSION_ID",
        "ANTIGRAVITY_SESSION",
    ];
    if AGENT_SESSION_VARS
        .iter()
        .any(|k| std::env::var_os(k).is_some_and(|v| !v.is_empty()))
    {
        "actor:agent-mcp"
    } else {
        "actor:human-git"
    }
}

impl CommitFacts {
    pub fn short(&self) -> &str {
        prefix_str(&self.sha, 12)
    }

    pub fn file_lines(&self) -> Vec<String> {
        self.files
            .iter()
            .map(|f| {
                let ranges: Vec<String> =
                    f.ranges.iter().map(|(a, b)| format!("{a}-{b}")).collect();
                if ranges.is_empty() {
                    f.path.clone()
                } else {
                    format!("{}:{}", f.path, ranges.join(","))
                }
            })
            .collect()
    }

    pub fn missing_in(&self, text: &str, gates: &[String]) -> Vec<String> {
        let mut missing = Vec::new();
        if !contains_ci(text, &self.sha) {
            missing.push(format!("SHA {}", self.sha));
        }
        for p in &self.parents {
            if !contains_ci(text, prefix_str(p, 7)) {
                missing.push(format!("parent {}", prefix_str(p, 12)));
            }
        }
        if let Some(b) = &self.branch
            && !text.contains(b.as_str())
        {
            missing.push(format!("branch {b}"));
        }
        let name = self
            .author
            .split(" <")
            .next()
            .unwrap_or(&self.author)
            .trim();
        if !name.is_empty() && !text.contains(name) {
            missing.push(format!("author {name}"));
        }
        for (f, line) in self.files.iter().zip(self.file_lines()).take(MAX_FILES) {
            let listed = listed_ranges(text, &f.path);
            let ranged = f.ranges.iter().all(|r| {
                text.contains(&format!("{}-{}", r.0, r.1))
                    || listed.contains(r)
                    || (r.1 <= r.0 && listed.contains(&(r.0, r.0)))
            });
            if !text.contains(f.path.as_str()) || !ranged {
                missing.push(format!("file {line}"));
            }
        }
        if !gates.is_empty()
            && !gates.iter().any(|g| text.contains(g.as_str()))
            && let Some(latest) = gates.last()
        {
            missing.push(format!("gate `{latest}`"));
        }
        missing
    }

    pub fn tags(&self, auto: bool) -> Vec<String> {
        let mut tags = vec![
            format!("commit:{}", self.sha),
            format!("commit:{}", prefix_str(&self.sha, 7)),
            RECEIPT_TAG.to_string(),
        ];
        if auto {
            tags.push(AUTO_TAG.to_string());
        }
        if let Some(b) = &self.branch {
            tags.push(format!("branch:{b}"));
        }
        tags.push(format!(
            "env:os:{}-{}",
            std::env::consts::OS,
            std::env::consts::ARCH
        ));
        if let Some(ver) = cached_rustc_version() {
            tags.push(format!("env:rustc:{ver}"));
        }
        tags.push(detect_actor_tag().to_string());
        tags
    }

    pub fn receipt_text(&self, gate_output: Option<&str>) -> String {
        let parents = if self.parents.is_empty() {
            "none (root commit)".to_string()
        } else {
            self.parents.join(", ")
        };
        let gates = gate_output
            .map(str::trim)
            .filter(|g| !g.is_empty())
            .map_or_else(
                || "not captured by the git hook".to_string(),
                |g| g.chars().take(4000).collect::<String>(),
            );
        format!(
            "COMMIT RECEIPT, written by the Vestige post-commit hook.\n\
             SHA: {}\nParent(s): {parents}\nBranch: {}\nAuthor: {}\nSubject: {}\n\
             Files (git diff -U0 new-side ranges):\n{}\nGate output: {gates}",
            self.sha,
            self.branch.as_deref().unwrap_or("(detached HEAD)"),
            self.author,
            self.subject,
            self.file_lines()
                .iter()
                .map(|l| format!("- {l}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
    }
}
