//! Self-verifying source anchors for code memory.
//!
//! # The defect this exists to fix
//!
//! A code memory used to anchor to source with nothing but a file path. The
//! `codebase` MCP tool printed the caller's `files` array into the memory's
//! markdown body (`crates/vestige-mcp/src/tools/codebase_unified.rs`) and the
//! in-process [`crate::codebase::CodeEntity`] type carried
//! `file_path: Option<PathBuf>` plus `line_number: Option<u32>`
//! (`crates/vestige-core/src/codebase/types.rs`). Neither shape can answer the
//! only question that matters at retrieval time:
//!
//! > Does the code this memory describes still exist, and does it still say
//! > the same thing?
//!
//! Because nothing could answer it, a memory that had rotted was served with
//! exactly the same confidence as one that was still true. That is the actual
//! failure: not that a memory goes wrong, but that going wrong is invisible.
//!
//! # Why symbols alone are not enough
//!
//! Anchoring to a symbol instead of a line is strictly better - `state.py:552`
//! rots within a week, `state.py::load_config` survives an insertion above it.
//! But symbols get renamed, moved between files, and - worst of all - *kept*
//! while their body is rewritten. A symbol-only anchor still cannot detect the
//! dangerous case where the name resolves but the behavior the memory
//! described is gone.
//!
//! So an anchor stores three layers, weakest to strongest:
//!
//! 1. `file_path` - where to look.
//! 2. `symbol` - what to look for. Survives line drift.
//! 3. `content_hash` - a versioned blake3 fingerprint of the anchored lines.
//!    V2 preserves significant whitespace. A match establishes source-span
//!    identity, not the truth of the attached natural-language claim.
//!
//! Line numbers are still recorded, but only as a reporting hint. They are
//! never the identity: a span that moved but hashes identically is
//! [`AnchorStatus::Moved`], which is fresh, not stale.
//!
//! # Preservation, not deletion
//!
//! Verification never edits or deletes a memory. A stale anchor is *reported*
//! as stale so the reader can see it; the memory itself is left exactly as the
//! user wrote it. Deleting would hide the problem instead of fixing it.
//!
//! # Migration safety
//!
//! Every code memory written before this module existed has no anchor row at
//! all, and anchors captured against an unreadable file have a `NULL`
//! `content_hash`. Both degrade to [`AnchorStatus::Unverifiable`] - explicitly
//! "we cannot check this", never "this is wrong". Telling someone their
//! correct memory is stale would be a worse bug than the one being fixed.

use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Domain separator so an anchor hash can never collide with another blake3
/// use in the codebase (embeddings, connector content hashes, security
/// fingerprints).
const ANCHOR_HASH_DOMAIN: &str = "vestige:code-anchor:v2\n";
const ANCHOR_HASH_PREFIX: &str = "v2:";

/// Hex characters kept from the blake3 digest. 32 hex chars = 128 bits, far
/// beyond what a collision between two source spans would ever need, and short
/// enough to print in a tool response.
const ANCHOR_HASH_LEN: usize = 32;

/// Files larger than this are not hashed. A 4 MB minified bundle is not a
/// meaningful anchor target, and reading one on every `get_context` would make
/// retrieval slow enough that users disable verification - which is the same
/// as not having it.
pub const MAX_ANCHORED_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Upper bound on how many lines one anchor may cover. A memory about "this
/// whole 3000-line file" is not an anchor, it is a file reference, and hashing
/// it would mark the memory stale on every unrelated edit.
pub const MAX_SPAN_LINES: usize = 400;

/// Cap on the relocation scan. Beyond this the file is large enough that a
/// full window scan is not worth the retrieval latency; the anchor degrades to
/// an honest [`AnchorStatus::Unverifiable`] rather than a guessed verdict.
const MAX_RELOCATION_WINDOWS: usize = 50_000;

/// Strict wall-clock budget for Tier-3 relocation scanning (5 ms).
const RELOCATION_BUDGET_MS: u64 = 5;

/// How many lines after a definition line to keep looking for the opening
/// brace of its block (a wrapped signature).
const BRACE_LOOKAHEAD: usize = 6;

/// Tokens that make a line containing `symbol` look like a *definition* rather
/// than a call site. Deliberately cross-language: this module must work on a
/// repository it has never seen without a parser for every language in it.
// hardcode-scan: protocol (programming-language definition keywords)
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

// ============================================================================
// STATUS
// ============================================================================

/// The verdict of checking one anchor against the source tree as it is *now*.
///
/// The split that matters is `is_stale()`: only [`Drifted`](Self::Drifted) and
/// [`Missing`](Self::Missing) accuse a memory of being wrong, and both require
/// positive evidence (a stored hash that no longer matches). Everything else
/// is either fresh or an honest admission that we cannot tell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorStatus {
    /// The anchored span still hashes identically, at the recorded position.
    Verified,
    /// The anchored span still hashes identically but lives at a different
    /// line now. The memory is *fresh*; only the coordinate moved. This is the
    /// case a line-number anchor would have reported as a false alarm.
    Moved,
    /// The anchor target is still findable (the file exists, and the symbol
    /// name is still present) but the anchored content no longer matches. The
    /// memory may describe code that has since changed underneath it. This is
    /// the dangerous case the user found by hand.
    Drifted,
    /// The anchored content is gone and the symbol cannot be found - or the
    /// file itself no longer exists.
    Missing,
    /// We cannot check this anchor: it predates content hashing, no span could
    /// be captured, or the file is unreadable/too large today. Never an
    /// accusation - an unverifiable memory may be perfectly correct.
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

    /// Parse the persisted string form. Deliberately not `FromStr`: this is
    /// a storage detail, not a user-facing parse.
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

    /// Does this verdict mean the memory should be shown with a staleness
    /// warning? Only positive evidence of divergence counts. "We could not
    /// check" is never staleness.
    pub fn is_stale(&self) -> bool {
        matches!(self, Self::Drifted | Self::Missing)
    }

    /// Does this verdict confirm the memory still matches the code?
    pub fn is_fresh(&self) -> bool {
        matches!(self, Self::Verified | Self::Moved)
    }
}

// ============================================================================
// ANCHOR
// ============================================================================

/// What the caller asked to anchor to, before it is resolved against the tree.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AnchorDraft {
    /// Repository-relative (or absolute) path to the anchored file.
    pub file_path: String,
    /// Symbol the memory is about, if any.
    pub symbol: Option<String>,
    /// Optional caller-supplied kind ("fn", "class", ...), for display only.
    pub symbol_kind: Option<String>,
    /// Explicit 1-based start line, when the caller knows the exact span.
    pub start_line: Option<u32>,
    /// Explicit 1-based inclusive end line.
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

    /// Parse the compact `path#symbol` / `path:start-end` forms accepted by the
    /// `codebase` tool's `files` array, so existing callers get real anchoring
    /// without a schema change on their side. A plain path stays a plain path.
    pub fn parse(raw: &str) -> Self {
        let raw = raw.trim();
        if let Some((path, symbol)) = raw.split_once('#')
            && !path.is_empty()
            && !symbol.is_empty()
        {
            return Self::new(path).with_symbol(symbol);
        }
        // `path:12-40` and `path:12`. Guarded so a Windows drive letter
        // (`C:\src\x.rs`) and a plain path with a colon are left alone.
        if let Some((path, tail)) = raw.rsplit_once(':')
            && path.len() > 1
            && !tail.is_empty()
        {
            let (start_raw, end_raw) = match tail.split_once('-') {
                Some((a, b)) => (a, b),
                None => (tail, tail),
            };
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

/// A persisted, self-verifying anchor from one memory to one place in source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeAnchor {
    pub id: String,
    pub node_id: String,
    pub file_path: String,
    pub symbol: Option<String>,
    pub symbol_kind: Option<String>,
    /// Capture-time first line of the anchored span (1-based). Reporting hint
    /// only - a shifted line never makes a memory stale on its own.
    pub start_line: Option<u32>,
    /// Capture-time last line of the anchored span (1-based, inclusive).
    pub end_line: Option<u32>,
    /// Number of lines the hash covers (v1 stripped blanks; v2 preserves them).
    pub span_lines: Option<u32>,
    /// Versioned blake3 line-content fingerprint. `None` means unverifiable.
    pub content_hash: Option<String>,
    pub captured_at: DateTime<Utc>,
    pub last_verified_at: Option<DateTime<Utc>>,
    pub last_status: Option<AnchorStatus>,
}

impl CodeAnchor {
    /// Is there enough stored information to actually re-check this anchor?
    pub fn is_verifiable(&self) -> bool {
        self.content_hash.is_some() && self.span_lines.is_some_and(|n| n > 0)
    }
}

/// The result of checking one anchor against the tree as it is now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchorVerification {
    pub anchor_id: String,
    pub node_id: String,
    pub file_path: String,
    pub symbol: Option<String>,
    pub status: AnchorStatus,
    /// Human-readable reason, written to be read by whoever is about to trust
    /// (or not trust) the memory.
    pub detail: String,
    pub recorded_line: Option<u32>,
    /// Where the anchored content or symbol lives now, when we found it.
    pub current_line: Option<u32>,
    pub checked_at: DateTime<Utc>,
}

impl AnchorVerification {
    pub fn is_stale(&self) -> bool {
        self.status.is_stale()
    }
}

// ============================================================================
// NORMALIZATION AND HASHING
// ============================================================================

/// Preserve all source lines, including indentation and blank lines. Without a
/// language parser, whitespace can be program data or control flow. Line ending
/// style and a final newline are not part of this line-content fingerprint.
fn normalize(source: &str) -> Vec<(u32, &str)> {
    source
        .lines()
        .enumerate()
        .map(|(i, line)| (u32::try_from(i + 1).unwrap_or(u32::MAX), line))
        .collect()
}

/// Hash an already-normalized run of lines.
fn hash_normalized(lines: &[&str]) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(ANCHOR_HASH_DOMAIN.as_bytes());
    for line in lines {
        hasher.update(line.as_bytes());
        hasher.update(b"\n");
    }
    let hex = hasher.finalize().to_hex();
    let short = hex.as_str().get(..ANCHOR_HASH_LEN).unwrap_or(hex.as_str());
    format!("{ANCHOR_HASH_PREFIX}{short}")
}

/// Hash the normalized form of an arbitrary source span. Public so a caller can
/// hash a snippet it already holds without going through the filesystem.
pub fn hash_span(source: &str) -> Option<(String, u32, u32, u32)> {
    let normalized = normalize(source);
    let first = normalized.first()?.0;
    let last = normalized.last()?.0;
    let texts: Vec<&str> = normalized.iter().map(|(_, t)| *t).collect();
    Some((
        hash_normalized(&texts),
        first,
        last,
        u32::try_from(normalized.len()).unwrap_or(u32::MAX),
    ))
}

// ============================================================================
// SYMBOL LOCATION
// ============================================================================

fn is_ident_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '$'
}

/// Whole-word (identifier-boundary) search for `needle` in `haystack`.
fn contains_symbol(haystack: &str, needle: &str) -> bool {
    symbol_offsets(haystack, needle).next().is_some()
}

fn symbol_offsets<'a>(haystack: &'a str, needle: &'a str) -> impl Iterator<Item = usize> + 'a {
    haystack.match_indices(needle).filter_map(move |(at, _)| {
        let before_ok = haystack[..at]
            .chars()
            .next_back()
            .is_none_or(|c| !is_ident_char(c));
        let after_ok = haystack[at + needle.len()..]
            .chars()
            .next()
            .is_none_or(|c| !is_ident_char(c));
        if before_ok && after_ok {
            Some(at)
        } else {
            None
        }
    })
}

/// Statement keywords that make `<word> symbol(` a *call*, not a definition.
/// Without these, `return load_config(path)` reads as a C-style signature.
// hardcode-scan: protocol (programming-language control keywords)
const CALL_LEAD_KEYWORDS: &[&str] = &[
    "return", "await", "yield", "if", "while", "for", "new", "throw", "raise", "assert", "print",
    "else", "elif", "match", "case", "in", "and", "or", "not",
];

/// Does this line look like it *defines* `symbol`, as opposed to calling it?
///
/// Language-agnostic heuristic, in preference order:
///
/// 1. A definition keyword appears as a word before the symbol
///    (`pub fn load_config`, `def load_config`, `export class Foo`). This one
///    rule covers Rust, Python, TS/JS, Go, Java, C#, Ruby and PHP.
/// 2. Binding shapes: `symbol =`, `symbol:`, `symbol<`, `symbol {`, as long as
///    the symbol is not being read off something else (`obj.symbol`).
/// 3. `symbol(` only when the prefix looks like a return type or modifier
///    (`int load_config(`), never a bare call statement (`load_config(x);`)
///    and never a call in expression position (`x = load_config(`,
///    `return load_config(`).
fn line_defines_symbol(line: &str, symbol: &str) -> bool {
    let Some(at) = symbol_offsets(line, symbol).next() else {
        return false;
    };
    let prefix = &line[..at];
    // A definition keyword only defines *this* symbol when no binding operator
    // sits between them: in `let c = load_config(path)` the `let` defines `c`,
    // and `load_config` is a call on the right-hand side.
    if !prefix.contains('=')
        && prefix
            .split(|c: char| !is_ident_char(c))
            .any(|word| DEFINITION_KEYWORDS.contains(&word))
    {
        return true;
    }

    let prefix_trimmed = prefix.trim();
    // `obj.symbol(...)`, `(symbol)`, `[symbol]` are never definitions.
    if prefix_trimmed.starts_with(['.', '(', '[']) || prefix_trimmed.ends_with('.') {
        return false;
    }

    let rest = line[at + symbol.len()..].trim_start();
    if rest.starts_with(['=', ':', '<', '{']) {
        return true;
    }
    if !rest.starts_with('(') {
        return false;
    }

    // C-style `int load_config(...)`: the prefix must look like a type or
    // modifier, i.e. end in an identifier and not be a statement keyword.
    let last_word = prefix_trimmed
        .rsplit(|c: char| !is_ident_char(c))
        .next()
        .unwrap_or("");
    !last_word.is_empty()
        && prefix_trimmed.ends_with(is_ident_char)
        && !CALL_LEAD_KEYWORDS.contains(&last_word)
}

/// First line (1-based) that looks like the definition of `symbol`.
pub fn find_symbol_definition(source: &str, symbol: &str) -> Option<u32> {
    source
        .lines()
        .enumerate()
        .find(|(_, line)| line_defines_symbol(line, symbol))
        .map(|(idx, _)| u32::try_from(idx + 1).unwrap_or(u32::MAX))
}

/// First line (1-based) mentioning `symbol` at all. Used only to distinguish
/// [`AnchorStatus::Drifted`] ("the name is still here, the code changed") from
/// [`AnchorStatus::Missing`] ("it is gone").
pub fn find_symbol_anywhere(source: &str, symbol: &str) -> Option<u32> {
    source
        .lines()
        .enumerate()
        .find(|(_, line)| contains_symbol(line, symbol))
        .map(|(idx, _)| u32::try_from(idx + 1).unwrap_or(u32::MAX))
}

fn indent_width(line: &str) -> usize {
    line.len() - line.trim_start().len()
}

/// Count real code `{` and `}` on `line`, ignoring braces inside string literals
/// (`"..."`, `'...'` with backslash escapes), line comments (`//...`), and
/// multi-line block comments (`/* ... */`). Returns `(opens, closes, saw_close)`.
fn count_code_braces(line: &str, in_block_comment: &mut bool) -> (i32, i32, bool) {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut opens = 0i32;
    let mut closes = 0i32;
    let mut saw_close = false;
    let mut in_double = false;
    let mut in_single = false;

    while i < bytes.len() {
        let b = bytes.get(i).copied().unwrap_or(0);
        let next = bytes.get(i + 1).copied().unwrap_or(0);

        if *in_block_comment {
            if b == b'*' && next == b'/' {
                *in_block_comment = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if in_double {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        if in_single {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }

        if b == b'/' && next == b'/' {
            break;
        }
        if b == b'/' && next == b'*' {
            *in_block_comment = true;
            i += 2;
            continue;
        }
        if b == b'"' {
            in_double = true;
            i += 1;
            continue;
        }
        if b == b'\'' {
            // Distinguish Rust lifetimes (`'a`, `'static`) from char/string literals (`'{'`, `'a'`).
            let is_char_or_str = bytes.get(i + 1).is_some_and(|&c1| {
                (c1 == b'\\' && bytes.get(i + 3) == Some(&b'\''))
                    || (c1 != b'\\' && bytes.get(i + 2) == Some(&b'\''))
                    || (c1 == b'\'')
            });
            if is_char_or_str {
                in_single = true;
            }
            i += 1;
            continue;
        }
        if b == b'{' {
            opens = opens.saturating_add(1);
        } else if b == b'}' {
            closes = closes.saturating_add(1);
            saw_close = true;
        }
        i += 1;
    }

    (opens, closes, saw_close)
}

/// Find the last line (1-based, inclusive) of the block that starts at
/// `def_line`. String/comment-aware braces first (Rust/TS/Go/Java/C/...),
/// indentation second (Python/Ruby/YAML), and the definition line alone as floor.
fn block_end(lines: &[&str], def_line: u32) -> u32 {
    let def_idx = (def_line as usize).saturating_sub(1);
    if def_idx >= lines.len() {
        return def_line;
    }
    let hard_cap = (def_idx + MAX_SPAN_LINES).min(lines.len());

    // String/comment-aware brace matching. Start counting from the first line at/after
    // the definition that contains a real code `{`.
    let brace_start = (def_idx..(def_idx + BRACE_LOOKAHEAD).min(lines.len())).find(|&i| {
        lines.get(i).is_some_and(|line| {
            let mut in_bc = false;
            count_code_braces(line, &mut in_bc).0 > 0
        })
    });
    if let Some(start) = brace_start
        && let Some(span) = lines.get(start..hard_cap)
    {
        let mut depth: i32 = 0;
        let mut in_block_comment = false;
        for (offset, line) in span.iter().enumerate() {
            let (opens, closes, saw_close) = count_code_braces(line, &mut in_block_comment);
            depth = depth.saturating_add(opens).saturating_sub(closes);
            if depth <= 0 && saw_close {
                return u32::try_from(start + offset + 1).unwrap_or(u32::MAX);
            }
        }
        // Unbalanced within the cap: fall through to the indentation rule
        // rather than swallowing the rest of the file.
    }

    // Indentation rule.
    let base = lines.get(def_idx).map_or(0, |line| indent_width(line));
    let mut end = def_idx;
    if let Some(after) = lines.get(def_idx + 1..hard_cap) {
        for (offset, line) in after.iter().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            if indent_width(line) > base {
                end = def_idx + 1 + offset;
            } else {
                break;
            }
        }
    }
    u32::try_from(end + 1).unwrap_or(u32::MAX)
}

/// Deterministic function/type/method AST span extracted from source text without external parsers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedSymbol {
    /// Unqualified symbol identifier (for example `verify_token` or `RuleEngine`).
    pub name: String,
    /// Definition keyword kind (`fn`, `struct`, `enum`, `trait`, `impl`, `function`, `class`, `def`, ...).
    pub kind: String,
    /// 1-based inclusive start line of the definition.
    pub start_line: u32,
    /// 1-based inclusive end line of the definition block.
    pub end_line: u32,
    /// `v2:` BLAKE3 fingerprint of the normalized line span.
    pub content_hash: String,
    /// Canonical Strata handle (`symbol:<rel_path>::<name>`).
    pub handle: String,
}

/// Canonical Strata handle for a function/type symbol inside a repo-relative file.
pub fn symbol_handle(rel_path: &str, symbol: &str) -> String {
    let norm = rel_path.trim().replace('\\', "/");
    let clean = norm.strip_prefix("./").unwrap_or(&norm);
    format!("symbol:{clean}::{symbol}")
}

fn is_primary_def_keyword(kw: &str) -> bool {
    matches!(
        kw,
        "fn" | "func"
            | "function"
            | "def"
            | "class"
            | "struct"
            | "enum"
            | "trait"
            | "interface"
            | "type"
            | "impl"
    )
}

fn parse_line_symbol_definition(line: &str) -> Option<(String, String)> {
    let trimmed = line.trim_start();
    if trimmed.is_empty()
        || trimmed.starts_with("//")
        || trimmed.starts_with('#')
        || trimmed.starts_with("/*")
        || trimmed.starts_with('*')
    {
        return None;
    }

    // Strip leading visibility/async/export/unsafe/const modifiers to reach the primary keyword.
    let tokens: Vec<&str> = trimmed
        .split(|c: char| !is_ident_char(c) && c != '<' && c != '(' && c != ':')
        .filter(|t| !t.is_empty())
        .collect();
    // Direct keyword definitions across Rust, Python, JS/TS, Go, Java, C#.
    for (idx, raw_tok) in tokens.iter().enumerate() {
        let kw = raw_tok.split(['<', '(', ':']).next().unwrap_or("");
        if is_primary_def_keyword(kw) {
            if kw == "impl" {
                // `impl Foo` or `impl Trait for Foo` -> pick the target type after `for` or first type ident.
                let after = tokens.get(idx + 1..).unwrap_or(&[]);
                let target = if let Some(for_pos) = after.iter().position(|t| *t == "for") {
                    after.get(for_pos + 1).copied()
                } else {
                    after.iter().copied().find(|t| !t.starts_with('<'))
                };
                if let Some(raw_name) = target {
                    let clean = raw_name
                        .trim_start_matches('<')
                        .split(['<', '(', ':'])
                        .next()
                        .unwrap_or("");
                    if clean.len() >= 2 && clean.chars().all(is_ident_char) {
                        return Some((clean.to_string(), "impl".to_string()));
                    }
                }
                return None;
            }
            if kw == "func"
                && trimmed
                    .strip_prefix("func")
                    .is_some_and(|r| r.trim_start().starts_with('('))
            {
                // Go receiver method: `func (s *Server) Handle(...)`
                if let Some((_, after_recv)) = trimmed.split_once(')') {
                    let name = after_recv
                        .trim_start()
                        .split(|c: char| !is_ident_char(c))
                        .next()
                        .unwrap_or("");
                    if name.len() >= 2 && !CALL_LEAD_KEYWORDS.contains(&name) {
                        return Some((name.to_string(), "func".to_string()));
                    }
                }
            }
            if let Some(next_raw) = tokens.get(idx + 1) {
                let clean = next_raw.split(['<', '(', ':']).next().unwrap_or("");
                if clean.len() >= 2
                    && clean.chars().all(is_ident_char)
                    && !CALL_LEAD_KEYWORDS.contains(&clean)
                {
                    return Some((clean.to_string(), kw.to_string()));
                }
            }
        }
    }

    // JS/TS arrow function binding: `export const verifyToken = async (...) =>` or `const foo = (...) =>`
    if (trimmed.contains("=>") || trimmed.contains("= function"))
        && let Some((lhs, _)) = trimmed.split_once('=')
    {
        let lhs_words: Vec<&str> = lhs
            .split(|c: char| !is_ident_char(c))
            .filter(|w| !w.is_empty())
            .collect();
        if lhs_words
            .iter()
            .any(|w| matches!(*w, "const" | "let" | "var" | "export"))
            && let Some(&name) = lhs_words.last()
            && name.len() >= 2
            && !DEFINITION_KEYWORDS.contains(&name)
        {
            return Some((name.to_string(), "function".to_string()));
        }
    }

    None
}

/// Deterministically extract function, method, struct, enum, trait, and class symbol spans from `source`.
pub fn extract_symbols_from_source(rel_path: &str, source: &str) -> Vec<ExtractedSymbol> {
    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<ExtractedSymbol> = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        let Some((name, kind)) = parse_line_symbol_definition(line) else {
            continue;
        };
        let start_line = u32::try_from(idx + 1).unwrap_or(u32::MAX);
        let end_line = block_end(&lines, start_line).max(start_line);
        let slice = lines
            .get(idx..(end_line as usize).min(lines.len()))
            .unwrap_or(&[]);
        if slice.is_empty() {
            continue;
        }
        let content_hash = hash_normalized(slice);
        let handle = symbol_handle(rel_path, &name);
        if !out
            .iter()
            .any(|s| s.name == name && s.start_line == start_line)
        {
            out.push(ExtractedSymbol {
                name,
                kind,
                start_line,
                end_line,
                content_hash,
                handle,
            });
        }
    }
    out
}

/// Return every symbol in `source` whose `[start_line, end_line]` span overlaps `[query_start, query_end]`.
pub fn symbols_overlapping_lines(
    rel_path: &str,
    source: &str,
    query_start: u32,
    query_end: u32,
) -> Vec<ExtractedSymbol> {
    let lo = query_start.max(1);
    let hi = query_end.max(lo);
    extract_symbols_from_source(rel_path, source)
        .into_iter()
        .filter(|sym| sym.start_line <= hi && sym.end_line >= lo)
        .collect()
}

/// Resolve a draft to a concrete 1-based inclusive line span in `source`.
/// `None` means "path-only anchor": nothing to hash, so it will degrade to
/// [`AnchorStatus::Unverifiable`] rather than pretend.
fn resolve_span(source: &str, draft: &AnchorDraft) -> Option<(u32, u32)> {
    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return None;
    }
    let total = u32::try_from(lines.len()).unwrap_or(u32::MAX);

    if let Some(start) = draft.start_line {
        if start < 1 || start > total {
            return None;
        }
        let max_span = u32::try_from(MAX_SPAN_LINES).unwrap_or(u32::MAX);
        let end = draft
            .end_line
            .unwrap_or(start)
            .clamp(start, total)
            .min(start.saturating_add(max_span.saturating_sub(1)));
        return Some((start, end));
    }

    let symbol = draft.symbol.as_deref()?;
    let def_line = find_symbol_definition(source, symbol)?;
    Some((def_line, block_end(&lines, def_line)))
}

// ============================================================================
// CAPTURE
// ============================================================================

/// Resolve and strictly confine `file_path` inside `repo_root` using `strict-path`.
/// Rejects `..` escapes, symlinks pointing outside `repo_root`, and out-of-repo absolute paths.
fn confine_anchor_path(repo_root: &Path, file_path: &str) -> Result<PathBuf, String> {
    let boundary = strict_path::PathBoundary::<()>::try_new(repo_root)
        .map_err(|e| format!("repository root confinement failed: {e}"))?;
    let candidate = Path::new(file_path);
    let rel = if candidate.is_absolute() {
        let canon_root = std::fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
        if let Ok(stripped) = candidate.strip_prefix(repo_root) {
            stripped.to_path_buf()
        } else if let Ok(stripped) = candidate.strip_prefix(&canon_root) {
            stripped.to_path_buf()
        } else {
            return Err("anchor path escapes repository root".to_string());
        }
    } else {
        candidate.to_path_buf()
    };
    let confined = boundary
        .strict_join(&rel)
        .map_err(|e| format!("anchor path escapes repository root: {e}"))?;
    Ok(PathBuf::from(confined.interop_path()))
}

/// Read a confined file inside `repo_root` via `cap-std`, refusing symlinks,
/// non-regular files, files above `MAX_ANCHORED_FILE_BYTES`, or invalid UTF-8.
fn read_confined_anchor_file(repo_root: &Path, file_path: &str) -> Result<String, String> {
    let confined = confine_anchor_path(repo_root, file_path)?;
    let canon_root = std::fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    let rel = confined
        .strip_prefix(&canon_root)
        .or_else(|_| confined.strip_prefix(repo_root))
        .map_err(|_| "anchor path escapes repository root".to_string())?;
    let dir = cap_std::fs::Dir::open_ambient_dir(&canon_root, cap_std::ambient_authority())
        .map_err(|e| format!("cannot open repository root: {e}"))?;
    let sym_meta = dir
        .symlink_metadata(rel)
        .map_err(|e| format!("cannot stat file: {e}"))?;
    if sym_meta.file_type().is_symlink() {
        return Err("anchored path must not be a symlink".to_string());
    }
    if !sym_meta.is_file() {
        return Err("path is not a regular file".to_string());
    }
    if sym_meta.len() > MAX_ANCHORED_FILE_BYTES {
        return Err(format!(
            "file is {} bytes, above the {} byte anchoring limit",
            sym_meta.len(),
            MAX_ANCHORED_FILE_BYTES
        ));
    }
    dir.read_to_string(rel)
        .map_err(|e| format!("cannot read file as UTF-8 text: {e}"))
}

/// Turn a draft into a stored anchor by hashing what it points at *today*.
///
/// This never fails: an unreadable file, a missing symbol, or a path-only
/// draft all produce an anchor with `content_hash = None`. Recording an
/// unverifiable anchor is strictly better than recording nothing, because the
/// path and symbol are still preserved and the retrieval path can say
/// truthfully that it could not check them.
pub fn capture_anchor(node_id: &str, repo_root: &Path, draft: &AnchorDraft) -> CodeAnchor {
    let now = Utc::now();
    let mut anchor = CodeAnchor {
        id: format!("anchor-{}", Uuid::new_v4()),
        node_id: node_id.to_string(),
        file_path: draft.file_path.clone(),
        symbol: draft.symbol.clone(),
        symbol_kind: draft.symbol_kind.clone(),
        start_line: draft.start_line,
        end_line: draft.end_line,
        span_lines: None,
        content_hash: None,
        captured_at: now,
        last_verified_at: None,
        last_status: None,
    };

    let Ok(source) = read_confined_anchor_file(repo_root, &draft.file_path) else {
        return anchor;
    };
    let Some((start, end)) = resolve_span(&source, draft) else {
        return anchor;
    };

    let lines: Vec<&str> = source.lines().collect();
    let slice = lines
        .get((start as usize - 1)..(end as usize).min(lines.len()))
        .unwrap_or(&[])
        .join("\n");
    if let Some((hash, first_rel, last_rel, count)) = hash_span(&slice) {
        // `hash_span` numbers lines within the slice; translate back to the
        // file's own coordinates so the recorded position is meaningful.
        anchor.start_line = Some(start + first_rel - 1);
        anchor.end_line = Some(start + last_rel - 1);
        anchor.span_lines = Some(count);
        anchor.content_hash = Some(hash);
    }
    anchor
}

// ============================================================================
// VERIFY
// ============================================================================

fn verdict(
    anchor: &CodeAnchor,
    status: AnchorStatus,
    detail: impl Into<String>,
    current_line: Option<u32>,
) -> AnchorVerification {
    AnchorVerification {
        anchor_id: anchor.id.clone(),
        node_id: anchor.node_id.clone(),
        file_path: anchor.file_path.clone(),
        symbol: anchor.symbol.clone(),
        status,
        detail: detail.into(),
        recorded_line: anchor.start_line,
        current_line,
        checked_at: Utc::now(),
    }
}

/// Check one anchor against the working tree as it is now.
///
/// The ordering of the checks is the whole contract:
///
/// * A missing file is [`Missing`](AnchorStatus::Missing) even for an
///   unverifiable anchor - "the file you named is gone" is a fact we *can*
///   establish without a hash.
/// * A present file with no stored hash is
///   [`Unverifiable`](AnchorStatus::Unverifiable). This is the legacy path and
///   it must never say "stale".
/// * A stored hash that still matches somewhere is fresh, wherever it moved to.
/// * Only a stored hash that no longer matches anywhere can accuse the memory.
pub fn verify_anchor(anchor: &CodeAnchor, repo_root: &Path) -> AnchorVerification {
    if !repo_root.is_dir() {
        return verdict(
            anchor,
            AnchorStatus::Unverifiable,
            "Repository root is unavailable; no file absence can be inferred.",
            None,
        );
    }
    if let Some(hash) = &anchor.content_hash
        && !hash.starts_with(ANCHOR_HASH_PREFIX)
    {
        return verdict(
            anchor,
            AnchorStatus::Unverifiable,
            "Legacy or unknown anchor hash version; significant whitespace was not preserved. Re-anchor after reviewing the source.",
            None,
        );
    }
    let path = match confine_anchor_path(repo_root, &anchor.file_path) {
        Ok(p) => p,
        Err(reason) => {
            return verdict(
                anchor,
                AnchorStatus::Unverifiable,
                format!("`{}` rejected by repo confinement: {reason}.", anchor.file_path),
                None,
            );
        }
    };

    let Ok(exists) = path.try_exists() else {
        return verdict(
            anchor,
            AnchorStatus::Unverifiable,
            "Cannot determine whether the anchored path exists; source evidence is unavailable.",
            None,
        );
    };
    if !exists {
        return verdict(
            anchor,
            AnchorStatus::Missing,
            format!(
                "`{}` no longer exists under {}. Whatever this memory says about it cannot be checked against anything.",
                anchor.file_path,
                repo_root.display()
            ),
            None,
        );
    }

    let source = match read_confined_anchor_file(repo_root, &anchor.file_path) {
        Ok(text) => text,
        Err(reason) => {
            return verdict(
                anchor,
                AnchorStatus::Unverifiable,
                format!("`{}` exists but {reason}.", anchor.file_path),
                None,
            );
        }
    };

    if !anchor.is_verifiable() {
        let symbol_note = match anchor.symbol.as_deref() {
            Some(symbol) => match find_symbol_definition(&source, symbol)
                .or_else(|| find_symbol_anywhere(&source, symbol))
            {
                Some(line) => format!(" `{symbol}` is currently at line {line}."),
                None => format!(" `{symbol}` is not present in the file today."),
            },
            None => String::new(),
        };
        return verdict(
            anchor,
            AnchorStatus::Unverifiable,
            format!(
                "No content hash was recorded for this anchor, so it cannot be verified - it may well be correct.{symbol_note} Re-save this memory with an anchored symbol or line span to make it self-checking."
            ),
            None,
        );
    }

    let (Some(expected), Some(span_len_u32)) = (anchor.content_hash.as_deref(), anchor.span_lines)
    else {
        return verdict(
            anchor,
            AnchorStatus::Unverifiable,
            "Anchor is missing verification digest or span length.",
            None,
        );
    };
    let span_len = span_len_u32 as usize;
    let normalized = normalize(&source);

    if normalized.len() >= span_len {
        let texts: Vec<&str> = normalized.iter().map(|(_, t)| *t).collect();

        // Fast path: check the recorded position first. Unchanged files, which
        // are the overwhelming majority on any single retrieval, cost one hash.
        if let Some(recorded) = anchor.start_line
            && let Some(idx) = normalized.iter().position(|(line, _)| *line == recorded)
            && let Some(window) = texts.get(idx..idx + span_len)
            && hash_normalized(window) == expected
        {
            return verdict(
                anchor,
                AnchorStatus::Verified,
                format!(
                    "Anchored content at `{}`{} still matches the v2 line-content fingerprint (not proof of the memory claim).",
                    anchor.file_path,
                    anchor
                        .symbol
                        .as_deref()
                        .map_or_else(String::new, |s| format!(" ({s})"))
                ),
                Some(recorded),
            );
        }

        // Tier 2: Direct symbol-definition jump (O(1) hash check before any scan).
        if let Some(symbol) = anchor.symbol.as_deref()
            && let Some(sym_line) = find_symbol_definition(&source, symbol)
            && let Some(idx) = normalized.iter().position(|(line, _)| *line == sym_line)
            && let Some(window) = texts.get(idx..idx + span_len)
            && hash_normalized(window) == expected
        {
            return verdict(
                anchor,
                AnchorStatus::Moved,
                format!(
                    "Anchored symbol `{symbol}` moved from line {} to line {sym_line} in `{}` with identical v2 content fingerprint.",
                    anchor
                        .start_line
                        .map_or_else(|| "?".to_string(), |l| l.to_string()),
                    anchor.file_path
                ),
                Some(sym_line),
            );
        }

        // Tier 3: Bounded relocation scan with strict 5ms wall-clock budget cap.
        let windows = texts.len() - span_len + 1;
        if windows <= MAX_RELOCATION_WINDOWS {
            let started = std::time::Instant::now();
            let budget = std::time::Duration::from_millis(RELOCATION_BUDGET_MS);
            for start in 0..windows {
                if start.trailing_zeros() >= 8 && started.elapsed() >= budget {
                    return verdict(
                        anchor,
                        AnchorStatus::Unverifiable,
                        format!(
                            "`{}` relocation scan exceeded {RELOCATION_BUDGET_MS}ms budget after {start}/{windows} windows; leaving anchor unverifiable.",
                            anchor.file_path
                        ),
                        None,
                    );
                }
                if texts
                    .get(start..start + span_len)
                    .is_some_and(|window| hash_normalized(window) == expected)
                {
                    let now_at = normalized.get(start).map_or(0, |(ln, _)| *ln);
                    return verdict(
                        anchor,
                        AnchorStatus::Moved,
                        format!(
                            "Anchored content is unchanged but moved from line {} to line {now_at} in `{}`. Only the recorded source span matches; this does not prove the memory claim.",
                            anchor
                                .start_line
                                .map_or_else(|| "?".to_string(), |l| l.to_string()),
                            anchor.file_path
                        ),
                        Some(now_at),
                    );
                }
            }
        } else {
            return verdict(
                anchor,
                AnchorStatus::Unverifiable,
                format!(
                    "`{}` has {} candidate positions, above the {MAX_RELOCATION_WINDOWS} scan limit, so relocation could not be ruled out. Not treating this as stale.",
                    anchor.file_path, windows
                ),
                None,
            );
        }
    }

    // The recorded content is not in this file any more. Is the symbol?
    if let Some(symbol) = anchor.symbol.as_deref()
        && let Some(line) = find_symbol_definition(&source, symbol)
            .or_else(|| find_symbol_anywhere(&source, symbol))
    {
        return verdict(
            anchor,
            AnchorStatus::Drifted,
            format!(
                "`{symbol}` still exists in `{}` (now around line {line}) but its code has changed since this memory was written. Re-read the source before trusting this memory.",
                anchor.file_path
            ),
            Some(line),
        );
    }

    verdict(
        anchor,
        AnchorStatus::Missing,
        format!(
            "The code this memory was anchored to is no longer present in `{}`{}. Treat the memory as historical until it is re-checked.",
            anchor.file_path,
            anchor
                .symbol
                .as_deref()
                .map_or_else(String::new, |s| format!(", and `{s}` is gone too"))
        ),
        None,
    )
}

// ============================================================================
// TESTS
// ============================================================================
