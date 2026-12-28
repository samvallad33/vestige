use super::{
    BRACE_LOOKAHEAD, CALL_LEAD_KEYWORDS, DEFINITION_KEYWORDS, LexedLine, MAX_SPAN_LINES,
    is_ident_char, lex_source_lines,
};

pub(super) fn contains_symbol(haystack: &str, needle: &str) -> bool {
    symbol_offsets(haystack, needle).next().is_some()
}

pub(super) fn symbol_offsets<'a>(
    haystack: &'a str,
    needle: &'a str,
) -> impl Iterator<Item = usize> + 'a {
    haystack.match_indices(needle).filter_map(move |(at, _)| {
        let before_ok = haystack
            .get(..at)
            .unwrap_or("")
            .chars()
            .next_back()
            .is_none_or(|c| !is_ident_char(c));
        let after_ok = haystack
            .get(at + needle.len()..)
            .unwrap_or("")
            .chars()
            .next()
            .is_none_or(|c| !is_ident_char(c));
        (before_ok && after_ok).then_some(at)
    })
}

pub(super) fn line_defines_symbol(code_line: &str, symbol: &str) -> bool {
    if code_line.trim().is_empty() {
        return false;
    }
    let Some(at) = symbol_offsets(code_line, symbol).next() else {
        return false;
    };
    let prefix = code_line.get(..at).unwrap_or("");
    if !prefix.contains('=')
        && prefix
            .split(|c: char| !is_ident_char(c))
            .any(|word| DEFINITION_KEYWORDS.contains(&word))
    {
        return true;
    }

    let prefix_trimmed = prefix.trim();
    if prefix_trimmed.starts_with(['.', '(', '[']) || prefix_trimmed.ends_with('.') {
        return false;
    }

    let rest = code_line
        .get(at + symbol.len()..)
        .unwrap_or("")
        .trim_start();
    if rest.starts_with(['=', ':', '<', '{']) {
        return true;
    }
    if !rest.starts_with('(') {
        return false;
    }

    let last_word = prefix_trimmed
        .rsplit(|c: char| !is_ident_char(c))
        .next()
        .unwrap_or("");
    !last_word.is_empty()
        && prefix_trimmed.ends_with(is_ident_char)
        && !CALL_LEAD_KEYWORDS.contains(&last_word)
}

/// First 1-based executable code line defining `symbol` (immune to doc comments, block comments,
/// raw strings, and multiline string literals).
pub fn find_symbol_definition(source: &str, symbol: &str) -> Option<u32> {
    let lines: Vec<&str> = source.lines().collect();
    let lexed = lex_source_lines(&lines);
    lexed
        .iter()
        .enumerate()
        .find(|(_, lx)| line_defines_symbol(&lx.code, symbol))
        .map(|(idx, _)| u32::try_from(idx + 1).unwrap_or(u32::MAX))
}

/// First 1-based line mentioning `symbol` anywhere as an identifier (prefers executable code lines,
/// falling back to raw text only if absent from executable code).
pub fn find_symbol_anywhere(source: &str, symbol: &str) -> Option<u32> {
    let lines: Vec<&str> = source.lines().collect();
    let lexed = lex_source_lines(&lines);
    if let Some(code_hit) = lexed
        .iter()
        .enumerate()
        .find(|(_, lx)| contains_symbol(&lx.code, symbol))
        .map(|(idx, _)| u32::try_from(idx + 1).unwrap_or(u32::MAX))
    {
        return Some(code_hit);
    }
    lines
        .iter()
        .enumerate()
        .find(|(_, line)| contains_symbol(line, symbol))
        .map(|(idx, _)| u32::try_from(idx + 1).unwrap_or(u32::MAX))
}

pub(super) fn indent_width(line: &str) -> usize {
    line.len() - line.trim_start().len()
}

/// True if the definition starting at `def_idx` is a Python colon-header (`def ...:` / `class ...:`),
/// whose block extent is governed by indentation rather than `{ ... }` dict literals inside the body.
pub(super) fn is_python_colon_block(lexed: &[LexedLine], def_idx: usize) -> bool {
    let Some(first) = lexed.get(def_idx) else {
        return false;
    };
    let trimmed = first.code.trim_start();
    let is_py_kw = trimmed.starts_with("def ")
        || trimmed.starts_with("async def ")
        || trimmed.starts_with("class ");
    if !is_py_kw {
        return false;
    }
    let mut paren_depth: i32 = 0;
    for lx in lexed
        .iter()
        .skip(def_idx)
        .take(BRACE_LOOKAHEAD.min(lexed.len().saturating_sub(def_idx)))
    {
        for b in lx.code.bytes() {
            match b {
                b'(' | b'[' => paren_depth += 1,
                b')' | b']' => paren_depth = (paren_depth - 1).max(0),
                b'{' if paren_depth == 0 => return false,
                _ => {}
            }
        }
        if paren_depth == 0 && lx.code.trim_end().ends_with(':') {
            return true;
        }
    }
    false
}

/// Find the last line (1-based, inclusive) of the block that starts at `def_line`, using
/// file-wide `lexed` lines so multiline `/* ... */` comments, Rust `r#"..."#` raw strings,
/// JS/TS template literals, Python `def`/`class` indentation blocks (even when containing dict
/// literals or col-0 multiline strings), and TypeScript `{ ... }` parameter/return type annotations
/// never truncate or corrupt block boundaries.
pub(super) fn block_end_lexed(lines: &[&str], lexed: &[LexedLine], def_line: u32) -> u32 {
    let def_idx = usize::try_from(def_line)
        .unwrap_or(usize::MAX)
        .saturating_sub(1);
    if def_idx >= lines.len() || def_idx >= lexed.len() {
        return def_line;
    }
    let hard_cap = (def_idx + MAX_SPAN_LINES).min(lines.len()).min(lexed.len());

    // 1. Python `def` / `class` colon-header blocks: use indentation (ignoring blank/comment-only
    //    lines and unindented continuation lines of multiline `"""..."""` strings).
    if is_python_colon_block(lexed, def_idx) {
        let base = lines.get(def_idx).map_or(0, |line| indent_width(line));
        let mut paren_depth: i32 = 0;
        let mut header_end = def_idx;
        for (offset, lx) in lexed
            .get(def_idx..hard_cap)
            .unwrap_or(&[])
            .iter()
            .enumerate()
        {
            for b in lx.code.bytes() {
                match b {
                    b'(' | b'[' | b'{' => paren_depth += 1,
                    b')' | b']' | b'}' => paren_depth = (paren_depth - 1).max(0),
                    _ => {}
                }
            }
            header_end = def_idx + offset;
            if paren_depth == 0 && lx.code.trim_end().ends_with(':') {
                break;
            }
        }
        let mut end = header_end;
        for idx in (header_end + 1)..hard_cap {
            let raw_line = lines.get(idx).copied().unwrap_or("");
            let Some(lx) = lexed.get(idx) else {
                break;
            };
            if raw_line.trim().is_empty() {
                continue;
            }
            if lx.started_in_multiline_literal_or_comment {
                end = idx;
                continue;
            }
            if lx.code.trim().is_empty() {
                // Comment-only line: keep scanning if indented, without breaking the block.
                if indent_width(raw_line) > base {
                    end = idx;
                }
                continue;
            }
            if indent_width(raw_line) > base {
                end = idx;
            } else {
                break;
            }
        }
        return u32::try_from(end + 1).unwrap_or(u32::MAX);
    }

    // 2. Brace-delimited blocks (Rust, TypeScript/JS, Go, C/C++, Java):
    //    Track `(...)` signature parameter parentheses and skip inline `{ ... }` type annotations
    //    inside `(...)` or return-type `: { ... }` before the real body `{` opens!
    let lookahead_end = (def_idx + BRACE_LOOKAHEAD).min(hard_cap);
    let mut paren_depth: i32 = 0;
    let mut sig_type_brace_depth: i32 = 0;
    let mut after_return_colon = false;
    let mut body_opened = false;
    let mut body_depth: i32 = 0;

    for idx in def_idx..hard_cap {
        if !body_opened && idx >= lookahead_end {
            break;
        }
        let code_bytes = lexed.get(idx).map_or(&[][..], |lx| lx.code.as_bytes());
        let mut bi = 0usize;
        while bi < code_bytes.len() {
            let b = code_bytes.get(bi).copied().unwrap_or(0);
            if !body_opened {
                if sig_type_brace_depth > 0 {
                    if b == b'{' {
                        sig_type_brace_depth += 1;
                    } else if b == b'}' {
                        sig_type_brace_depth -= 1;
                        if sig_type_brace_depth == 0 {
                            after_return_colon = false;
                        }
                    }
                    bi += 1;
                    continue;
                }
                match b {
                    b'(' => {
                        paren_depth += 1;
                    }
                    b')' => {
                        paren_depth = (paren_depth - 1).max(0);
                    }
                    b':' if paren_depth == 0 => {
                        let is_path_sep = code_bytes.get(bi + 1) == Some(&b':')
                            || (bi > 0 && code_bytes.get(bi - 1) == Some(&b':'));
                        if !is_path_sep {
                            after_return_colon = true;
                        }
                    }
                    b';' if paren_depth == 0 => {
                        // Trait method declaration / type alias ending in `;` without a body.
                        return u32::try_from(idx + 1).unwrap_or(u32::MAX);
                    }
                    b'{' => {
                        if paren_depth > 0 {
                            // Inline object type inside parameter list: `fn f(opts: { a: number })`.
                            sig_type_brace_depth = 1;
                        } else if after_return_colon && has_following_body_open(lexed, idx, bi) {
                            // TypeScript object return type `: { ok: boolean } {` before body `{`.
                            sig_type_brace_depth = 1;
                        } else {
                            body_opened = true;
                            body_depth = 1;
                        }
                    }
                    _ => {}
                }
            } else if b == b'{' {
                body_depth = body_depth.saturating_add(1);
            } else if b == b'}' {
                body_depth = body_depth.saturating_sub(1);
                if body_depth <= 0 {
                    return u32::try_from(idx + 1).unwrap_or(u32::MAX);
                }
            }
            bi += 1;
        }
    }

    // 3. Indentation fallback (Ruby / YAML / braceless definitions).
    let base = lines.get(def_idx).map_or(0, |line| indent_width(line));
    let mut end = def_idx;
    for idx in (def_idx + 1)..hard_cap {
        let line = lines.get(idx).copied().unwrap_or("");
        if line.trim().is_empty() {
            continue;
        }
        if indent_width(line) > base {
            end = idx;
        } else {
            break;
        }
    }
    u32::try_from(end + 1).unwrap_or(u32::MAX)
}

/// Checks whether a `{ ... }` starting after a `:` at `(start_line_idx, open_brace_col)` is
/// followed by another `{` or `=>` (making it a TypeScript return-type object literal rather than
/// the function body itself).
pub(super) fn has_following_body_open(
    lexed: &[LexedLine],
    start_line_idx: usize,
    open_col: usize,
) -> bool {
    let end_line = (start_line_idx + 6).min(lexed.len());
    let mut depth: i32 = 0;
    let mut closed = false;
    for (offset, lx) in lexed
        .get(start_line_idx..end_line)
        .unwrap_or(&[])
        .iter()
        .enumerate()
    {
        let bytes = lx.code.as_bytes();
        let from = if offset == 0 { open_col } else { 0 };
        let mut j = from;
        while j < bytes.len() {
            let b = bytes.get(j).copied().unwrap_or(0);
            if !closed {
                if b == b'{' {
                    depth += 1;
                } else if b == b'}' {
                    depth -= 1;
                    if depth == 0 {
                        closed = true;
                    }
                }
            } else if !b.is_ascii_whitespace() {
                if b == b'{' {
                    return true;
                }
                if b == b'=' && bytes.get(j + 1) == Some(&b'>') {
                    return true;
                }
                // Union/intersection type continuation `: { a: number } | { b: number } {`
                if matches!(b, b'|' | b'&') {
                    closed = false;
                } else {
                    return false;
                }
            }
            j += 1;
        }
    }
    false
}
