//! Self-verifying source anchors for code memories (`path#symbol` / `path:start-end`).

use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[path = "anchor/capture.rs"]
mod capture;
#[path = "anchor/extract.rs"]
mod extract;
#[path = "anchor/lex.rs"]
mod lex;
#[path = "anchor/locate.rs"]
mod locate;
pub use capture::*;
pub use extract::*;
pub use lex::*;
pub use locate::*;

const ANCHOR_HASH_DOMAIN: &str = "vestige:code-anchor:v2\n";
const ANCHOR_HASH_PREFIX: &str = "v2:";
const ANCHOR_HASH_LEN: usize = 32;

/// Maximum file size eligible for content hashing (2 MiB).
pub const MAX_ANCHORED_FILE_BYTES: u64 = 2 * 1024 * 1024;
/// Maximum line count covered by a single anchor span.
pub const MAX_SPAN_LINES: usize = 400;

const MAX_RELOCATION_WINDOWS: usize = 50_000;

/// Strict wall-clock budget for Tier-3 relocation scanning (5 ms).
const RELOCATION_BUDGET_MS: u64 = 5;

/// How many lines after a definition line to keep looking for the opening
/// brace of its block (a wrapped signature).
const BRACE_LOOKAHEAD: usize = 10;

const DEFINITION_KEYWORDS: &[&str] = &[
    "fn",
    "func",
    "function",
    "def",
    "class",
    "struct",
    "enum",
    "trait",
    "impl",
    "interface",
    "type",
    "const",
    "static",
    "let",
    "var",
    "val",
    "public",
    "private",
    "protected",
    "export",
    "module",
    "package",
    "namespace",
    "sub",
    "procedure",
];

const CALL_LEAD_KEYWORDS: &[&str] = &[
    "return", "await", "yield", "if", "while", "for", "new", "throw", "raise", "assert", "print",
    "else", "elif", "match", "case", "in", "and", "or", "not",
];

/// Verdict of checking one anchor against the current source tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorStatus {
    Verified,
    Moved,
    Drifted,
    Missing,
    Unverifiable,
}

impl AnchorStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Verified => "verified",
            Self::Moved => "moved",
            Self::Drifted => "drifted",
            Self::Missing => "missing",
            Self::Unverifiable => "unverifiable",
        }
    }

    pub fn parse_status(raw: &str) -> Option<Self> {
        match raw {
            "verified" => Some(Self::Verified),
            "moved" => Some(Self::Moved),
            "drifted" => Some(Self::Drifted),
            "missing" => Some(Self::Missing),
            "unverifiable" => Some(Self::Unverifiable),
            _ => None,
        }
    }

    pub fn is_stale(&self) -> bool {
        matches!(self, Self::Drifted | Self::Missing)
    }

    pub fn is_fresh(&self) -> bool {
        matches!(self, Self::Verified | Self::Moved)
    }
}

/// Caller-requested anchor specification prior to source resolution.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AnchorDraft {
    pub file_path: String,
    pub symbol: Option<String>,
    pub symbol_kind: Option<String>,
    pub start_line: Option<u32>,
    pub end_line: Option<u32>,
}

impl AnchorDraft {
    pub fn new(file_path: impl Into<String>) -> Self {
        Self {
            file_path: file_path.into(),
            ..Default::default()
        }
    }

    pub fn with_symbol(mut self, symbol: impl Into<String>) -> Self {
        self.symbol = Some(symbol.into());
        self
    }

    pub fn with_lines(mut self, start: u32, end: u32) -> Self {
        self.start_line = Some(start);
        self.end_line = Some(end);
        self
    }

    /// Parse `path#symbol`, `path:start-end`, `path:line`, or plain `path`.
    pub fn parse(raw: &str) -> Self {
        let raw = raw.trim();
        if let Some((path, symbol)) = raw.split_once('#')
            && !path.is_empty()
            && !symbol.is_empty()
        {
            return Self::new(path).with_symbol(symbol);
        }
        if let Some((path, tail)) = raw.rsplit_once(':')
            && path.len() > 1
            && !tail.is_empty()
        {
            let (start_raw, end_raw) = tail.split_once('-').unwrap_or((tail, tail));
            if let (Ok(start), Ok(end)) = (start_raw.parse::<u32>(), end_raw.parse::<u32>())
                && start >= 1
                && end >= start
            {
                return Self::new(path).with_lines(start, end);
            }
        }
        Self::new(raw)
    }
}

/// Persisted, self-verifying anchor from a memory to a source location.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeAnchor {
    pub id: String,
    pub node_id: String,
    pub file_path: String,
    pub symbol: Option<String>,
    pub symbol_kind: Option<String>,
    pub start_line: Option<u32>,
    pub end_line: Option<u32>,
    pub span_lines: Option<u32>,
    pub content_hash: Option<String>,
    pub captured_at: DateTime<Utc>,
    pub last_verified_at: Option<DateTime<Utc>>,
    pub last_status: Option<AnchorStatus>,
}

impl CodeAnchor {
    pub fn is_verifiable(&self) -> bool {
        self.content_hash.is_some() && self.span_lines.is_some_and(|n| n > 0)
    }
}

/// Verification result for one [`CodeAnchor`] against the current working tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchorVerification {
    pub anchor_id: String,
    pub node_id: String,
    pub file_path: String,
    pub symbol: Option<String>,
    pub status: AnchorStatus,
    pub detail: String,
    pub recorded_line: Option<u32>,
    pub current_line: Option<u32>,
    pub checked_at: DateTime<Utc>,
}

impl AnchorVerification {
    pub fn is_stale(&self) -> bool {
        self.status.is_stale()
    }
}

// ============================================================================
// STATEFUL MULTI-LINE CODE LEXER (COMMENTS, RAW STRINGS, TRIPLE QUOTES, BRACES)
// ============================================================================

#[derive(Default, Clone, Debug)]
struct FileLexState {
    in_block_comment: bool,
    raw_string_hashes: Option<usize>,
    triple_quote: Option<u8>,
    in_template_text: bool,
    template_expr_brace_stack: Vec<usize>,
}

#[derive(Clone, Debug)]
struct LexedLine {
    /// Executable code characters on this line (comments and string bodies replaced with `' '`).
    code: String,
    /// True if this line started inside an unclosed multiline string/comment from an earlier line.
    started_in_multiline_literal_or_comment: bool,
}
