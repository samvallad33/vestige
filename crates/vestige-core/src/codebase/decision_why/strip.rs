use super::{is_ascii_ident_byte, strip_invisible_format_chars};

/// Checks whether a `'` at `quote_idx` opens a single-quoted char/string literal (`'x'`, `'\n'`,
/// `'reqwest'`, `'do not use foo'`) rather than a Rust lifetime (`&'a str`, `<'a, 'b>`).
pub(super) fn find_single_quote_literal_end(bytes: &[u8], quote_idx: usize) -> Option<usize> {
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
pub(super) fn match_rust_raw_string_open(bytes: &[u8], idx: usize) -> Option<(usize, usize)> {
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
