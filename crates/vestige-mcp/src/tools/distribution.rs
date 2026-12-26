//! Self-propagating Git protocol, coding-agent, red-team, compliance, and uninstall engines.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use chrono::Utc;
use serde::Serialize;
use serde_json::{Value, json};

use crate::tools::bot_fleet::{HygieneReport, scan_concealed_unicode};
use crate::tools::proof_card::collect_proof_card;
use crate::tools::reflex::lease;

#[path = "distribution/compliance.rs"]
mod compliance;
#[path = "distribution/report.rs"]
mod report;
pub use compliance::*;
pub use report::*;

fn git_cmd(repo: &Path) -> Command {
    let mut c = Command::new("git");
    c.arg("-C")
        .arg(repo)
        .args(["-c", "core.fsmonitor=false", "-c", "color.ui=false"])
        .stdin(Stdio::null());
    c
}

fn git_stdout(repo: &Path, args: &[&str]) -> Result<String, String> {
    let out = git_cmd(repo)
        .args(args)
        .output()
        .map_err(|e| format!("git {args:?} failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "git {args:?} exited {}: {}",
            out.status.code().unwrap_or(1),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn blocking_secret_count(text: &str) -> usize {
    vestige_core::scan_secrets(text)
        .into_iter()
        .filter(vestige_core::SecretFinding::blocks_ingestion)
        .count()
}

fn prefix(s: &str, n: usize) -> &str {
    s.get(..n).unwrap_or(s)
}

#[derive(Debug, Clone, Serialize)]
pub struct GitProtocolInstallReport {
    pub notes_fetch_configured: bool,
    pub vblame_alias_configured: bool,
    pub bisect_prove_alias_configured: bool,
    pub merge_driver_configured: bool,
    pub gitattributes_updated: bool,
    pub monorepo_scopes: Vec<String>,
}

pub fn discover_monorepo_scopes(repo: &Path) -> Vec<String> {
    const MANIFESTS: &[&str] = &["Cargo.toml", "package.json", "pyproject.toml"];
    const SKIP_DIRS: &[&str] = &[".git", "target", "node_modules", ".venv", "dist", "build"];

    #[allow(
        clippy::needless_pass_by_value,
        reason = "passed directly as filter_map callback on DirEntry iterator"
    )]
    fn valid_subdir(entry: fs::DirEntry) -> Option<(PathBuf, String)> {
        let p = entry.path();
        if !p.is_dir() {
            return None;
        }
        let name = p.file_name()?.to_str()?.to_string();
        (!name.starts_with('.') && !SKIP_DIRS.contains(&name.as_str())).then_some((p, name))
    }

    let mut scopes: BTreeSet<String> = BTreeSet::new();
    let Ok(lvl1) = fs::read_dir(repo) else {
        return Vec::new();
    };
    for (p1, n1) in lvl1.flatten().filter_map(valid_subdir) {
        if MANIFESTS.iter().any(|m| p1.join(m).is_file()) {
            scopes.insert(n1.clone());
        }
        if let Ok(lvl2) = fs::read_dir(&p1) {
            for (p2, n2) in lvl2.flatten().filter_map(valid_subdir) {
                if MANIFESTS.iter().any(|m| p2.join(m).is_file()) {
                    scopes.insert(format!("{n1}/{n2}"));
                }
            }
        }
    }
    scopes.into_iter().collect()
}

pub fn install_git_protocol_wiring(repo: &Path) -> Result<GitProtocolInstallReport, String> {
    if !repo.is_dir() {
        return Err(format!("repository '{}' does not exist", repo.display()));
    }
    let mut notes_fetch_configured = false;
    if git_stdout(repo, &["config", "--get", "remote.origin.url"]).is_ok() {
        let refspec = "+refs/notes/vestige-proof:refs/notes/vestige-proof";
        let existing = match git_stdout(repo, &["config", "--get-all", "remote.origin.fetch"]) {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(error = %err, "no existing remote.origin.fetch entries");
                String::new()
            }
        };
        if existing.lines().any(|l| l.trim() == refspec) {
            notes_fetch_configured = true;
        } else {
            match git_stdout(repo, &["config", "--add", "remote.origin.fetch", refspec]) {
                Ok(_) => notes_fetch_configured = true,
                Err(err) => {
                    tracing::error!(error = %err, "failed to add notes fetch refspec");
                }
            }
        }
    }

    let vblame_alias = "log --notes=vestige-proof --pretty=format:'%C(yellow)%h%Creset %C(cyan)%an%Creset %s %C(green)%N%Creset'";
    let vblame_alias_configured =
        git_stdout(repo, &["config", "alias.vblame", vblame_alias]).is_ok();
    let bisect_prove_alias_configured = git_stdout(
        repo,
        &[
            "config",
            "alias.bisect-prove",
            "!vestige bisect-plan --repo .",
        ],
    )
    .is_ok();
    let merge_driver_configured = git_stdout(
        repo,
        &[
            "config",
            "merge.vestige-guard.name",
            "Vestige Unicode & Bidi Concealment Merge Guard",
        ],
    )
    .is_ok()
        && git_stdout(
            repo,
            &[
                "config",
                "merge.vestige-guard.driver",
                "vestige merge-driver %O %A %B",
            ],
        )
        .is_ok();

    let attrs_path = repo.join(".gitattributes");
    let existing_attrs = fs::read_to_string(&attrs_path).unwrap_or_default();
    let mut next_attrs = existing_attrs.clone();
    let mut gitattributes_updated = false;
    for rule in [
        "CLAUDE.md merge=vestige-guard",
        "AGENTS.md merge=vestige-guard",
        ".cursorrules merge=vestige-guard",
    ] {
        if !existing_attrs.lines().any(|l| l.trim() == rule) {
            if !next_attrs.is_empty() && !next_attrs.ends_with('\n') {
                next_attrs.push('\n');
            }
            next_attrs.push_str(rule);
            next_attrs.push('\n');
            gitattributes_updated = true;
        }
    }
    if gitattributes_updated {
        fs::write(&attrs_path, next_attrs)
            .map_err(|e| format!("failed to update {}: {e}", attrs_path.display()))?;
    }

    Ok(GitProtocolInstallReport {
        notes_fetch_configured,
        vblame_alias_configured,
        bisect_prove_alias_configured,
        merge_driver_configured,
        gitattributes_updated,
        monorepo_scopes: discover_monorepo_scopes(repo),
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct MergeDriverVerdict {
    pub allowed: bool,
    pub unicode_hits: usize,
    pub secret_hits: usize,
    pub message: String,
}

pub fn run_vestige_merge_driver(
    base: &Path,
    current: &Path,
    other: &Path,
) -> Result<MergeDriverVerdict, String> {
    let other_text =
        fs::read_to_string(other).map_err(|e| format!("read incoming {}: {e}", other.display()))?;
    let current_text = fs::read_to_string(current)
        .map_err(|e| format!("read current {}: {e}", current.display()))?;

    let unicode_hits =
        scan_concealed_unicode(&other_text).len() + scan_concealed_unicode(&current_text).len();
    let secret_hits = blocking_secret_count(&other_text) + blocking_secret_count(&current_text);
    if unicode_hits > 0 || secret_hits > 0 {
        return Ok(MergeDriverVerdict {
            allowed: false,
            unicode_hits,
            secret_hits,
            message: format!(
                "Vestige merge-driver BLOCKED merge: detected {unicode_hits} concealed Unicode/Bidi hit(s) and {secret_hits} secret finding(s)."
            ),
        });
    }

    let status = Command::new("git")
        .args(["merge-file", "-L", "HEAD", "-L", "base", "-L", "incoming"])
        .arg(current)
        .arg(base)
        .arg(other)
        .stdin(Stdio::null())
        .status()
        .map_err(|e| format!("failed to run git merge-file: {e}"))?;

    let allowed = status.success();
    Ok(MergeDriverVerdict {
        allowed,
        unicode_hits: 0,
        secret_hits: 0,
        message: if allowed {
            "Vestige merge-driver verified clean and merged successfully.".into()
        } else {
            "Vestige merge-driver found standard text merge conflicts; resolve manually.".into()
        },
    })
}

pub fn generate_undo_patch(repo: &Path, commit: &str) -> Result<(String, String), String> {
    let sha = git_stdout(repo, &["rev-parse", commit])?
        .trim()
        .to_ascii_lowercase();
    let parent = git_stdout(repo, &["rev-parse", &format!("{sha}^")])?
        .trim()
        .to_ascii_lowercase();
    let diff = git_stdout(
        repo,
        &[
            "diff",
            "--binary",
            "--no-ext-diff",
            "--no-color",
            &sha,
            &parent,
        ],
    )?;
    let digest = blake3::hash(diff.as_bytes()).to_hex().to_string();
    let header = format!(
        "# Vestige Signed Undo Patch\n# Target-Commit: {sha}\n# Restore-Parent: {parent}\n# BLAKE3-Diff-Digest: {digest}\n# Apply with: git apply fix-{}.undo.patch\n",
        prefix(&sha, 8)
    );
    Ok((format!("{header}{diff}"), digest))
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}
