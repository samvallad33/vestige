//! Structured Architectural Decision-Why Schema and Counterfactual Guard.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Canonical section header embedded in Strata node content for Decision-Why records.
pub const DECISION_WHY_HEADER: &str = "[DECISION-WHY]";
/// Exact Strata tag attached to every record carrying a verified [`DecisionWhy`].
pub const HAS_DECISION_WHY_TAG: &str = "has:decision-why";
/// Exact Strata tag prefix indexing each explicit rejected code token on a decision.
pub const REJECTED_ALT_TAG_PREFIX: &str = "rejected-alt:";

/// One counterfactual option considered and rejected, paired with its concrete failure reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectedAlternative {
    pub alternative: String,
    pub why_rejected: String,
}

/// Complete causal rationale required for durable engineering decisions and patterns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionWhy {
    pub root_cause: String,
    pub invariant: String,
    pub rejected_alternatives: Vec<RejectedAlternative>,
    pub verification: String,
}

fn collapse_single_line(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Split `s` on the first occurrence of `sep` that lies strictly outside backticked code spans.
/// Preserves backticked Rust/TS types like `` `fn() -> Result<T, E>` `` and `` `Box<[u8; 32]>` ``.
fn split_once_outside_backticks<'a>(s: &'a str, sep: &str) -> Option<(&'a str, &'a str)> {
    if sep.is_empty() || s.len() < sep.len() {
        return None;
    }
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut backtick_fence_len: usize = 0;

    while i < bytes.len() {
        if bytes.get(i) == Some(&b'`') {
            let mut run = 0usize;
            while bytes.get(i + run) == Some(&b'`') {
                run += 1;
            }
            if backtick_fence_len == 0 {
                backtick_fence_len = run;
            } else if run == backtick_fence_len {
                backtick_fence_len = 0;
            }
            i += run;
            continue;
        }
        if backtick_fence_len == 0
            && s.is_char_boundary(i)
            && s.get(i..).is_some_and(|tail| tail.starts_with(sep))
        {
            let lhs = s.get(..i)?;
            let rhs = s.get(i + sep.len()..)?;
            return Some((lhs, rhs));
        }
        i += 1;
    }
    None
}

/// Split `s` on every occurrence of `sep` that lies strictly outside backticked code spans.
fn split_all_outside_backticks<'a>(s: &'a str, sep: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut rest = s;
    while let Some((head, tail)) = split_once_outside_backticks(rest, sep) {
        out.push(head);
        rest = tail;
    }
    out.push(rest);
    out
}

fn parse_rejected_entry_str(raw: &str) -> RejectedAlternative {
    let trimmed = raw
        .trim()
        .trim_start_matches('-')
        .trim_start_matches('*')
        .trim();
    for sep in [
        "=> REJECTED:",
        "=> rejected:",
        "-> REJECTED:",
        "-> rejected:",
        " => ",
        " -> ",
        "=>",
        "->",
        " — ",
    ] {
        if let Some((alt, why)) = split_once_outside_backticks(trimmed, sep) {
            let clean_why = why
                .trim()
                .strip_prefix("REJECTED:")
                .or_else(|| why.trim().strip_prefix("rejected:"))
                .unwrap_or(why)
                .trim();
            return RejectedAlternative {
                alternative: collapse_single_line(alt),
                why_rejected: collapse_single_line(clean_why),
            };
        }
    }
    for sep in [" because ", ": "] {
        if let Some((alt, why)) = split_once_outside_backticks(trimmed, sep) {
            return RejectedAlternative {
                alternative: collapse_single_line(alt),
                why_rejected: collapse_single_line(why),
            };
        }
    }
    RejectedAlternative {
        alternative: collapse_single_line(trimmed),
        why_rejected: String::new(),
    }
}

fn parse_rejected_value(val: &Value) -> Vec<RejectedAlternative> {
    let Some(arr) = val.as_array() else {
        return val
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(Vec::new, |s| {
                split_all_outside_backticks(s, ";")
                    .into_iter()
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                    .map(parse_rejected_entry_str)
                    .collect()
            });
    };
    let mut out = Vec::new();
    for item in arr {
        if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
            out.push(parse_rejected_entry_str(s));
        } else if let Some(obj) = item.as_object() {
            let pick = |keys: &[&str]| -> String {
                keys.iter()
                    .find_map(|k| obj.get(*k))
                    .and_then(Value::as_str)
                    .map_or_default(collapse_single_line)
            };
            let alternative = pick(&["alternative", "option", "approach", "name"]);
            let why_rejected = pick(&[
                "why_rejected",
                "whyRejected",
                "reason",
                "failure_reason",
                "why",
            ]);
            if !alternative.is_empty() || !why_rejected.is_empty() {
                out.push(RejectedAlternative {
                    alternative,
                    why_rejected,
                });
            }
        }
    }
    out
}

fn is_invisible_or_bidi_format(c: char) -> bool {
    c == '\0'
        || matches!(
            u32::from(c),
            0x00AD
                | 0x061C
                | 0x180E
                | 0x200B..=0x200F
                | 0x202A..=0x202E
                | 0x2060..=0x206F
                | 0xFEFF
                | 0xFFF9..=0xFFFB
                | 0xE0000..=0xE007F
        )
}

fn strip_invisible_format_chars(s: &str) -> String {
    if !s.chars().any(is_invisible_or_bidi_format) {
        return s.to_string();
    }
    s.chars()
        .filter(|&c| !is_invisible_or_bidi_format(c))
        .collect()
}

fn is_ascii_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

/// Checks whether a `'` at `quote_idx` opens a single-quoted char/string literal (`'x'`, `'\n'`,
/// `'reqwest'`, `'do not use foo'`) rather than a Rust lifetime (`&'a str`, `<'a, 'b>`).
fn find_single_quote_literal_end(bytes: &[u8], quote_idx: usize) -> Option<usize> {
    // A single-quoted literal is never immediately preceded by an identifier character
    // (excludes English contractions inside prose or suffixes like `foo's`).
    if quote_idx > 0
        && bytes
            .get(quote_idx - 1)
            .is_some_and(|&b| is_ascii_ident_byte(b))
    {
        return None;
    }

    let mut j = quote_idx + 1;
    // Empty `''` string literal.
    if bytes.get(j) == Some(&b'\'') {
        return Some(j + 1);
    }

    while let Some(&b) = bytes.get(j) {
        if b == b'\n' || b == b'\r' {
            return None;
        }
        if b == b'\\' {
            j += 2;
            continue;
        }
        if b == b'\'' {
            // In `&'a mut &'b str`, the second `'` is immediately followed by `b` (`is_ascii_ident_byte`).
            // A genuine closing `'` of a string/char literal is NEVER followed by an identifier byte.
            let after_close = bytes.get(j + 1).copied();
            if !after_close.is_some_and(is_ascii_ident_byte) {
                return Some(j + 1);
            }
            return None;
        }
        j += 1;
    }
    None
}

/// Checks if `idx` starts a Rust raw string (`r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`),
/// returning `(content_start_after_quote, hash_count)`.
fn match_rust_raw_string_open(bytes: &[u8], idx: usize) -> Option<(usize, usize)> {
    if idx > 0 && bytes.get(idx - 1).is_some_and(|&b| is_ascii_ident_byte(b)) {
        return None;
    }
    let r_pos = match bytes.get(idx).copied() {
        Some(b'r') => idx,
        Some(b'b' | b'c') if bytes.get(idx + 1) == Some(&b'r') => idx + 1,
        _ => return None,
    };
    let mut k = r_pos + 1;
    let mut hashes = 0usize;
    while bytes.get(k) == Some(&b'#') {
        hashes += 1;
        k += 1;
    }
    (bytes.get(k) == Some(&b'"')).then_some((k + 1, hashes))
}

/// Dedicated multi-language code lexer stripping line comments (`// ...`, Python/shell `# ...`),
/// block comments (`/* ... */`), string literals (`"..."`, `'...'`, `"""..."""`, `'''...'''`),
/// Rust raw strings (`r#"..."#`), and JS/TS template literal text (while preserving `${...}`
/// executable interpolations!) so rejected-alternative identifier matching operates purely on
/// executable code tokens.
#[must_use]
pub fn strip_executable_code_only(input: &str) -> String {
    let cleaned = strip_invisible_format_chars(input);
    let bytes = cleaned.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    // Stack tracking nested `${ ... }` brace depth inside JS/TS template literals.
    let mut template_brace_stack: Vec<usize> = Vec::new();
    let mut in_template_text = false;

    while i < bytes.len() {
        let b = bytes.get(i).copied().unwrap_or(0);
        let next = bytes.get(i + 1).copied().unwrap_or(0);

        if in_template_text {
            if b == b'\\' {
                out.push(b' ');
                i = (i + 2).min(bytes.len());
                continue;
            }
            if b == b'$' && next == b'{' {
                in_template_text = false;
                template_brace_stack.push(1);
                out.push(b' ');
                i += 2;
                continue;
            }
            if b == b'`' {
                in_template_text = false;
                out.push(b' ');
                i += 1;
                continue;
            }
            out.push(if b == b'\n' { b'\n' } else { b' ' });
            i += 1;
            continue;
        }

        // 1. C/Rust/TS/Go line comment `// ...` (including `///` and `//!`).
        if b == b'/' && next == b'/' {
            out.push(b' ');
            i += 2;
            while let Some(&cb) = bytes.get(i) {
                if cb == b'\n' {
                    out.push(b'\n');
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }

        // 2. Block comment `/* ... */`.
        if b == b'/' && next == b'*' {
            out.push(b' ');
            i += 2;
            while i < bytes.len() {
                if bytes.get(i) == Some(&b'*') && bytes.get(i + 1) == Some(&b'/') {
                    i += 2;
                    break;
                }
                if bytes.get(i) == Some(&b'\n') {
                    out.push(b'\n');
                }
                i += 1;
            }
            continue;
        }

        // 3. Rust raw string `r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`.
        if let Some((body_start, hashes)) = match_rust_raw_string_open(bytes, i) {
            out.push(b' ');
            i = body_start;
            while i < bytes.len() {
                if bytes.get(i) == Some(&b'"') {
                    let mut matched_hashes = 0usize;
                    while matched_hashes < hashes
                        && bytes.get(i + 1 + matched_hashes) == Some(&b'#')
                    {
                        matched_hashes += 1;
                    }
                    if matched_hashes == hashes {
                        i += 1 + hashes;
                        break;
                    }
                }
                if bytes.get(i) == Some(&b'\n') {
                    out.push(b'\n');
                }
                i += 1;
            }
            continue;
        }

        // 4. Python/shell `# ...` line comment (preserving Rust `#[...]` and `#![...]` attributes!).
        if b == b'#' {
            let is_rust_attr = next == b'[' || (next == b'!' && bytes.get(i + 2) == Some(&b'['));
            let prev_ok = i == 0
                || bytes.get(i - 1).is_some_and(|&p| {
                    p.is_ascii_whitespace() || matches!(p, b';' | b')' | b']' | b'}' | b',')
                });
            if !is_rust_attr && prev_ok {
                out.push(b' ');
                i += 1;
                while let Some(&cb) = bytes.get(i) {
                    if cb == b'\n' {
                        out.push(b'\n');
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                continue;
            }
        }

        // 5. Python triple-quoted strings `"""..."""` and `'''...'''`.
        if (b == b'"' || b == b'\'') && bytes.get(i + 1) == Some(&b) && bytes.get(i + 2) == Some(&b)
        {
            let q = b;
            out.push(b' ');
            i += 3;
            while i < bytes.len() {
                if bytes.get(i) == Some(&b'\\') {
                    i = (i + 2).min(bytes.len());
                    continue;
                }
                if bytes.get(i) == Some(&q)
                    && bytes.get(i + 1) == Some(&q)
                    && bytes.get(i + 2) == Some(&q)
                {
                    i += 3;
                    break;
                }
                if bytes.get(i) == Some(&b'\n') {
                    out.push(b'\n');
                }
                i += 1;
            }
            continue;
        }

        // 6. Double-quoted string literal `"..."`.
        if b == b'"' {
            out.push(b' ');
            i += 1;
            while let Some(&sb) = bytes.get(i) {
                if sb == b'\\' {
                    i = (i + 2).min(bytes.len());
                    continue;
                }
                if sb == b'"' {
                    i += 1;
                    break;
                }
                if sb == b'\n' {
                    out.push(b'\n');
                }
                i += 1;
            }
            continue;
        }

        // 7. Single-quoted literal `'...'` (while keeping Rust lifetimes `&'a`, `<'static>` intact).
        if b == b'\''
            && let Some(after_end) = find_single_quote_literal_end(bytes, i)
        {
            out.push(b' ');
            i = after_end;
            continue;
        }

        // 8. JS/TS backtick template literal `` `...` `` (preserving `${...}` code!).
        if b == b'`' {
            in_template_text = true;
            out.push(b' ');
            i += 1;
            continue;
        }

        // Track `${ ... }` brace balance when inside a template expression.
        if let Some(depth) = template_brace_stack.last_mut() {
            if b == b'{' {
                *depth = depth.saturating_add(1);
            } else if b == b'}' {
                *depth = depth.saturating_sub(1);
                if *depth == 0 {
                    template_brace_stack.pop();
                    in_template_text = true;
                    out.push(b' ');
                    i += 1;
                    continue;
                }
            }
        }

        out.push(b);
        i += 1;
    }

    String::from_utf8(out).unwrap_or(cleaned)
}

fn is_ident_only(token: &str) -> bool {
    !token.is_empty()
        && token
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
}

fn contains_ident_bounded(haystack: &str, needle: &str) -> bool {
    let is_id = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '$';
    haystack.match_indices(needle).any(|(at, _)| {
        let before_ok = haystack
            .get(..at)
            .unwrap_or("")
            .chars()
            .next_back()
            .is_none_or(|c| !is_id(c));
        let after_ok = haystack
            .get(at + needle.len()..)
            .unwrap_or("")
            .chars()
            .next()
            .is_none_or(|c| !is_id(c));
        before_ok && after_ok
    })
}

/// Normalize whitespace around punctuation so `Box < [ u8 ; 32 ] >` and `Box<[u8; 32]>` match identically.
fn canonicalize_code_spacing(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let is_id = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '$';
    let mut prev_was_ident = false;
    let mut pending_space = false;

    for ch in s.chars() {
        if ch.is_whitespace() {
            pending_space = true;
            continue;
        }
        let cur_is_ident = is_id(ch);
        if pending_space && prev_was_ident && cur_is_ident {
            out.push(' ');
        }
        out.push(ch);
        prev_was_ident = cur_is_ident;
        pending_space = false;
    }
    out
}

/// Strip single type annotations between an identifier and `=` (`NAME: u32 = 2` -> `NAME = 2`,
/// `MAX_RETRIES: number = 5` -> `MAX_RETRIES = 5`, `x: Option<u32> = None` -> `x = None`) while
/// leaving `::` paths, struct/object literals, function parameters, and `==`/`=>` untouched.
fn strip_type_annotations_before_eq(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b':'
            && (i == 0 || bytes.get(i - 1) != Some(&b':'))
            && bytes.get(i + 1) != Some(&b':')
            && out
                .iter()
                .rev()
                .find(|&&p| !p.is_ascii_whitespace())
                .is_some_and(|&p| is_ascii_ident_byte(p))
        {
            let mut j = i + 1;
            let mut depth = 0usize;
            let mut found_eq = None;
            while let Some(&c) = bytes.get(j) {
                match c {
                    b'<' | b'(' | b'[' => depth = depth.saturating_add(1),
                    b'>' | b')' | b']' => {
                        if depth == 0 {
                            break;
                        }
                        depth -= 1;
                    }
                    b'=' if depth == 0 => {
                        let prev = bytes.get(j.saturating_sub(1)).copied();
                        let next = bytes.get(j + 1).copied();
                        if !matches!(prev, Some(b'!' | b'<' | b'>' | b'='))
                            && !matches!(next, Some(b'=' | b'>'))
                        {
                            found_eq = Some(j);
                        }
                        break;
                    }
                    b';' | b',' | b'{' | b'}' | b'\n' | b'\r' | b'?' if depth == 0 => break,
                    _ => {}
                }
                j += 1;
            }
            if let Some(eq_idx) = found_eq {
                while out.last().is_some_and(u8::is_ascii_whitespace) {
                    out.pop();
                }
                i = eq_idx;
                continue;
            }
        }
        out.push(b);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| s.to_string())
}

fn canonicalize_code_untyped(s: &str) -> String {
    canonicalize_code_spacing(&strip_type_annotations_before_eq(s))
}

fn extract_backticked_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes.get(i) != Some(&b'`') {
            i += 1;
            continue;
        }
        let mut fence = 0usize;
        while bytes.get(i + fence) == Some(&b'`') {
            fence += 1;
        }
        let body_start = i + fence;
        let mut j = body_start;
        let mut close_at = None;
        while j < bytes.len() {
            if bytes.get(j) == Some(&b'`') {
                let mut run = 0usize;
                while bytes.get(j + run) == Some(&b'`') {
                    run += 1;
                }
                if run == fence {
                    close_at = Some(j);
                    break;
                }
                j += run;
                continue;
            }
            j += 1;
        }
        let Some(end) = close_at else {
            break;
        };
        if let Some(inside) = text.get(body_start..end) {
            let stripped = strip_invisible_format_chars(inside.trim());
            let candidate = stripped.trim();
            if (3..=96).contains(&candidate.len())
                && !candidate.chars().any(char::is_control)
                && !out.iter().any(|existing| existing == candidate)
            {
                out.push(candidate.to_string());
            }
        }
        i = end + fence;
    }
    out
}

impl DecisionWhy {
    /// Parse a canonical `[DECISION-WHY]` block out of stored memory content.
    pub fn parse_from_content(content: &str) -> Option<Self> {
        let (_, block) = content.split_once(DECISION_WHY_HEADER)?;
        let mut root_cause = String::new();
        let mut invariant = String::new();
        let mut rejected_alternatives = Vec::new();
        let mut verification = String::new();
        let mut in_rejected = false;

        for raw_line in block.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line
                .strip_prefix("Root Cause:")
                .or_else(|| line.strip_prefix("Root cause:"))
            {
                in_rejected = false;
                root_cause = collapse_single_line(rest);
            } else if let Some(rest) = line
                .strip_prefix("Invariant:")
                .or_else(|| line.strip_prefix("invariant:"))
            {
                in_rejected = false;
                invariant = collapse_single_line(rest);
            } else if let Some(rest) = line
                .strip_prefix("Rejected Alternatives:")
                .or_else(|| line.strip_prefix("Rejected alternatives:"))
            {
                in_rejected = true;
                for part in split_all_outside_backticks(rest.trim(), ";")
                    .into_iter()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    rejected_alternatives.push(parse_rejected_entry_str(part));
                }
            } else if let Some(rest) = line
                .strip_prefix("Verification:")
                .or_else(|| line.strip_prefix("verification:"))
            {
                in_rejected = false;
                verification = collapse_single_line(rest);
            } else if in_rejected && (line.starts_with('-') || line.starts_with('*')) {
                rejected_alternatives.push(parse_rejected_entry_str(line));
            }
        }

        if root_cause.is_empty()
            && invariant.is_empty()
            && rejected_alternatives.is_empty()
            && verification.is_empty()
        {
            return None;
        }
        Some(Self {
            root_cause,
            invariant,
            rejected_alternatives,
            verification,
        })
    }

    /// Extract optional Decision-Why fields from JSON arguments merged with inline content.
    pub fn from_args_or_content(raw: &Value, content: &str) -> Option<Self> {
        let sub = raw
            .get("decision_why")
            .or_else(|| raw.get("decisionWhy"))
            .filter(|v| v.is_object());
        let from_content = Self::parse_from_content(content);

        let get_field = |snake: &str, camel: &str, fallback: Option<&String>| -> String {
            sub.and_then(|s| s.get(snake).or_else(|| s.get(camel)))
                .or_else(|| raw.get(snake).or_else(|| raw.get(camel)))
                .and_then(Value::as_str)
                .map(collapse_single_line)
                .filter(|s| !s.is_empty())
                .or_else(|| fallback.filter(|s| !s.is_empty()).cloned())
                .unwrap_or_default()
        };

        let root_cause = get_field(
            "root_cause",
            "rootCause",
            from_content.as_ref().map(|c| &c.root_cause),
        );
        let invariant = get_field(
            "invariant",
            "invariant",
            from_content.as_ref().map(|c| &c.invariant),
        );
        let verification = get_field(
            "verification",
            "verification",
            from_content.as_ref().map(|c| &c.verification),
        );

        let mut rejected_alternatives = sub
            .and_then(|s| {
                s.get("rejected_alternatives")
                    .or_else(|| s.get("rejectedAlternatives"))
            })
            .or_else(|| {
                raw.get("rejected_alternatives")
                    .or_else(|| raw.get("rejectedAlternatives"))
            })
            .map_or_default(parse_rejected_value);
        if rejected_alternatives.is_empty()
            && let Some(ref parsed) = from_content
        {
            rejected_alternatives.clone_from(&parsed.rejected_alternatives);
        }

        if root_cause.is_empty()
            && invariant.is_empty()
            && rejected_alternatives.is_empty()
            && verification.is_empty()
        {
            return None;
        }
        Some(Self {
            root_cause,
            invariant,
            rejected_alternatives,
            verification,
        })
    }

    fn is_substantive_clause(s: &str, min_alnum_chars: usize, min_alnum_words: usize) -> bool {
        let trimmed = s.trim();
        trimmed.chars().filter(|c| c.is_alphanumeric()).count() >= min_alnum_chars
            && trimmed
                .split_whitespace()
                .filter(|w| w.chars().any(char::is_alphanumeric))
                .count()
                >= min_alnum_words
    }

    fn is_substantive_verification(s: &str) -> bool {
        let trimmed = s.trim();
        let alnum_chars = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
        if alnum_chars < 6 {
            return false;
        }
        let alnum_words = trimmed
            .split_whitespace()
            .filter(|w| w.chars().any(char::is_alphanumeric))
            .count();
        let has_punct = trimmed
            .chars()
            .any(|c| matches!(c, ':' | '/' | '_' | '-' | '.' | '`'));
        alnum_words >= 2 || (alnum_chars >= 8 && has_punct)
    }

    pub fn validate_required(raw: &Value, content: &str) -> Result<Self, Vec<&'static str>> {
        Self::validate_required_ext(raw, content, false)
    }

    pub fn validate_required_ext(
        raw: &Value,
        content: &str,
        require_code_alt: bool,
    ) -> Result<Self, Vec<&'static str>> {
        let candidate = Self::from_args_or_content(raw, content).unwrap_or(Self {
            root_cause: String::new(),
            invariant: String::new(),
            rejected_alternatives: Vec::new(),
            verification: String::new(),
        });
        let mut errors = Vec::new();
        if !Self::is_substantive_clause(&candidate.root_cause, 8, 2) {
            errors.push("MISSING_DECISION_WHY_ROOT_CAUSE");
        }
        if !Self::is_substantive_clause(&candidate.invariant, 8, 2) {
            errors.push("MISSING_DECISION_WHY_INVARIANT");
        }
        let has_code_identifier = |alt: &str| -> bool {
            !extract_backticked_tokens(alt).is_empty()
                || alt
                    .chars()
                    .any(|c| matches!(c, '`' | '_' | ':' | '/' | '.' | '(' | ')'))
                || alt.split_whitespace().count() >= 2
        };
        let valid_rejected = !candidate.rejected_alternatives.is_empty()
            && candidate.rejected_alternatives.iter().all(|r| {
                r.alternative
                    .trim()
                    .chars()
                    .filter(|c| c.is_alphanumeric())
                    .count()
                    >= 2
                    && Self::is_substantive_clause(&r.why_rejected, 8, 2)
                    && !r
                        .alternative
                        .trim()
                        .eq_ignore_ascii_case(r.why_rejected.trim())
            })
            && (!require_code_alt
                || candidate
                    .rejected_alternatives
                    .iter()
                    .any(|r| has_code_identifier(&r.alternative)));
        if !valid_rejected {
            errors.push("MISSING_DECISION_WHY_REJECTED_ALTERNATIVES");
        }
        if !Self::is_substantive_verification(&candidate.verification) {
            errors.push("MISSING_DECISION_WHY_VERIFICATION");
        }
        if errors.is_empty() {
            Ok(candidate)
        } else {
            Err(errors)
        }
    }

    pub fn render_canonical_block(&self) -> String {
        let mut lines = Vec::with_capacity(5 + self.rejected_alternatives.len());
        lines.push(DECISION_WHY_HEADER.to_string());
        lines.push(format!(
            "Root Cause: {}",
            collapse_single_line(&self.root_cause)
        ));
        lines.push(format!(
            "Invariant: {}",
            collapse_single_line(&self.invariant)
        ));
        lines.push("Rejected Alternatives:".to_string());
        for item in &self.rejected_alternatives {
            lines.push(format!(
                "- {} => REJECTED: {}",
                collapse_single_line(&item.alternative),
                collapse_single_line(&item.why_rejected)
            ));
        }
        lines.push(format!(
            "Verification: {}",
            collapse_single_line(&self.verification)
        ));
        lines.join("\n")
    }

    pub fn embed_into_content(&self, base_content: &str) -> String {
        let prefix = base_content
            .split_once(DECISION_WHY_HEADER)
            .map_or(base_content, |(before, _)| before)
            .trim_end();
        let block = self.render_canonical_block();
        if prefix.is_empty() {
            block
        } else {
            format!("{prefix}\n\n{block}")
        }
    }

    pub fn rejected_tokens(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for item in &self.rejected_alternatives {
            let mut found_for_item = false;
            for tok in extract_backticked_tokens(&item.alternative) {
                found_for_item = true;
                if !out.iter().any(|(existing, _)| existing == &tok) {
                    out.push((tok, item.why_rejected.clone()));
                }
            }
            if !found_for_item
                && let Some(plain_tok) = extract_plain_code_alternative(&item.alternative)
                && !out.iter().any(|(existing, _)| existing == &plain_tok)
            {
                out.push((plain_tok, item.why_rejected.clone()));
            }
        }
        out
    }

    pub fn index_tags(&self) -> Vec<String> {
        let mut tags = vec![HAS_DECISION_WHY_TAG.to_string()];
        for (tok, _) in self.rejected_tokens() {
            let tag = format!("{REJECTED_ALT_TAG_PREFIX}{tok}");
            if !tags.contains(&tag) && tags.len() < 16 {
                tags.push(tag);
            }
        }
        tags
    }

    pub fn compact_guard_summary(&self) -> String {
        let rejected_str = self
            .rejected_alternatives
            .iter()
            .take(3)
            .map(|r| format!("{} (rejected: {})", r.alternative, r.why_rejected))
            .collect::<Vec<_>>()
            .join("; ");
        format!("Invariant: {} | Rejected: {rejected_str}", self.invariant)
    }

    /// Check whether `new_text` introduces a rejected code token that was NOT already
    /// present in executable code in `old_text`.
    /// Comments and string literals are stripped via [`strip_executable_code_only`] on
    /// **both** `old_text` and `new_text`, eliminating comment/string false positives AND
    /// closing the comment-to-code promotion security bypass.
    pub fn check_counterfactual_violation(
        &self,
        old_text: Option<&str>,
        new_text: &str,
    ) -> Option<(String, String)> {
        let lexed_new = strip_executable_code_only(new_text);
        if lexed_new.trim().is_empty() {
            return None;
        }
        let canon_new = canonicalize_code_spacing(&lexed_new);
        let untyped_new = canonicalize_code_untyped(&lexed_new);
        let lexed_old = old_text.map(strip_executable_code_only);
        let canon_old = lexed_old.as_deref().map(canonicalize_code_spacing);
        let untyped_old = lexed_old.as_deref().map(canonicalize_code_untyped);

        let matches_token = |raw_code: &str, canon_code: &str, untyped_code: &str, tok: &str| {
            if is_ident_only(tok) {
                contains_ident_bounded(raw_code, tok)
            } else {
                let canon_tok = canonicalize_code_spacing(tok);
                let untyped_tok = canonicalize_code_untyped(tok);
                raw_code.contains(tok)
                    || (!canon_tok.is_empty() && canon_code.contains(&canon_tok))
                    || (!untyped_tok.is_empty()
                        && untyped_tok.contains('=')
                        && untyped_code.contains(&untyped_tok))
            }
        };

        for (tok, why) in self.rejected_tokens() {
            let in_new = matches_token(&lexed_new, &canon_new, &untyped_new, &tok);
            let in_old = lexed_old
                .as_deref()
                .zip(canon_old.as_deref())
                .zip(untyped_old.as_deref())
                .is_some_and(|((ro, co), uo)| matches_token(ro, co, uo, &tok));
            if in_new && !in_old {
                return Some((tok, why));
            }
        }
        None
    }

    /// Shell-write counterfactual check (`sed -i '...'`, `python -c "..."`, heredocs, `tee`, `patch`):
    /// inspects the full command text INCLUDING text inside quotes because shell writers carry
    /// replacement code inside quoted arguments.
    pub fn check_counterfactual_violation_including_quotes(
        &self,
        old_file_text: Option<&str>,
        shell_cmd: &str,
    ) -> Option<(String, String)> {
        if shell_cmd.trim().is_empty() {
            return None;
        }
        let canon_new = canonicalize_code_spacing(shell_cmd);
        let untyped_new = canonicalize_code_untyped(shell_cmd);
        let lexed_old = old_file_text.map(strip_executable_code_only);
        let canon_old = lexed_old.as_deref().map(canonicalize_code_spacing);
        let untyped_old = lexed_old.as_deref().map(canonicalize_code_untyped);

        let matches_token = |raw_text: &str, canon_text: &str, untyped_text: &str, tok: &str| {
            if is_ident_only(tok) {
                contains_ident_bounded(raw_text, tok)
            } else {
                let canon_tok = canonicalize_code_spacing(tok);
                let untyped_tok = canonicalize_code_untyped(tok);
                raw_text.contains(tok)
                    || (!canon_tok.is_empty() && canon_text.contains(&canon_tok))
                    || (!untyped_tok.is_empty()
                        && untyped_tok.contains('=')
                        && untyped_text.contains(&untyped_tok))
            }
        };

        for (tok, why) in self.rejected_tokens() {
            let in_new = matches_token(shell_cmd, &canon_new, &untyped_new, &tok);
            let in_old = lexed_old
                .as_deref()
                .zip(canon_old.as_deref())
                .zip(untyped_old.as_deref())
                .is_some_and(|((ro, co), uo)| matches_token(ro, co, uo, &tok));
            if in_new && !in_old {
                return Some((tok, why));
            }
        }
        None
    }
}

fn is_plain_code_like_token(tok: &str) -> bool {
    let t = tok.trim();
    if t.chars().count() < 2 {
        return false;
    }
    if t.starts_with("--")
        || t.contains('_')
        || t.contains("::")
        || t.contains("->")
        || t.contains("=>")
        || t.contains('/')
        || t.ends_with("()")
        || (t.contains('(') && t.ends_with(')'))
        || (t.contains('.') && !t.ends_with('.'))
    {
        return true;
    }
    // camelCase or PascalCase code identifier
    let has_upper = t.bytes().any(|b| b.is_ascii_uppercase());
    let has_lower = t.bytes().any(|b| b.is_ascii_lowercase());
    has_upper && has_lower && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn extract_plain_code_alternative(alt: &str) -> Option<String> {
    let trimmed = alt.trim();
    if trimmed.len() < 2 || trimmed.len() > 160 {
        return None;
    }
    // Assignment / declaration expression like `MAX_RETRIES = 5` or `port: 8080`
    if let Some((lhs, rhs)) = trimmed.split_once('=').or_else(|| trimmed.split_once(':')) {
        let lhs_t = lhs.trim();
        let rhs_t = rhs.trim();
        let lhs_word_count = lhs_t.split_whitespace().count();
        if (1..=2).contains(&lhs_word_count)
            && !lhs_t.is_empty()
            && !rhs_t.is_empty()
            && (is_plain_code_like_token(lhs_t)
                || rhs_t.bytes().any(|b| b.is_ascii_digit())
                || rhs_t.starts_with('"')
                || rhs_t.starts_with('\''))
        {
            return Some(trimmed.to_string());
        }
    }
    if !trimmed.contains(char::is_whitespace) && is_plain_code_like_token(trimmed) {
        return Some(trimmed.to_string());
    }
    None
}
