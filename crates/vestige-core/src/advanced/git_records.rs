//! Commit records — parse `git log -p` output into structured `git-commit` memory records.

use super::retroactive_backfill::is_version_token;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write as _;

use chrono::{DateTime, Utc};

#[path = "git_records/packages.rs"]
mod packages;
#[path = "git_records/parse.rs"]
mod parse;
#[path = "git_records/versions.rs"]
mod versions;
pub use packages::*;
pub use parse::*;
pub use versions::*;

pub const COMMIT_TAG: &str = "git-commit";
pub const SOURCE_SYSTEM: &str = "git";
pub const GIT_LOG_PRETTY: &str = "%x1e%H%x1f%aI%x1f%P%x1f%s%x1f%b%x1d";

const RECORD_SEP: char = '\u{1e}';
const UNIT_SEP: char = '\u{1f}';
const MAX_FILES: usize = 50;
const MAX_SYMBOLS: usize = 40;
const MAX_FIXES: usize = 16;
const MAX_LOCK_BUMPS: usize = 200;
const MAX_HUNKS: usize = 200;
const MAX_HUNK_LINE: usize = 400;
const MAX_IMPORTS: usize = 40;

/// One `@@ -a[,b] +c[,d] @@` hunk span on the new side.
#[derive(Debug, Clone, PartialEq)]
pub struct HunkSpan {
    pub file: String,
    pub start: u32,
    pub len: u32,
    pub symbol: Option<String>,
}

/// Parsed commit record extracted from `git log -p`.
#[derive(Debug, Clone, PartialEq)]
pub struct GitCommit {
    pub sha: String,
    pub time: DateTime<Utc>,
    pub subject: String,
    pub files: Vec<String>,
    pub extra_files: usize,
    pub symbols: Vec<String>,
    pub hunks: Vec<HunkSpan>,
    pub extra_hunks: usize,
    pub imports: Vec<(String, String, bool)>,
    pub parents: Vec<String>,
    pub reverts: Option<String>,
    pub cherry_picked_from: Option<String>,
    pub fixes: Vec<String>,
    pub extra_fixes: usize,
    pub lock_bumps: Vec<LockBump>,
    pub extra_lock_bumps: usize,
}

/// Package whose lockfile entry moved from `old_version` to `new_version` in one commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockBump {
    pub ecosystem: String,
    pub package: String,
    pub old_version: String,
    pub new_version: String,
}
