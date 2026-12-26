use super::{ANCHOR_HASH_DOMAIN, ANCHOR_HASH_LEN, ANCHOR_HASH_PREFIX, FileLexState, LexedLine};

pub(super) fn normalize(source: &str) -> Vec<(u32, &str)> {
    source
        .lines()
        .enumerate()
        .map(|(i, line)| (u32::try_from(i + 1).unwrap_or(u32::MAX), line))
        .collect()
}

pub(super) fn hash_normalized(lines: &[&str]) -> String {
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

/// Hash the normalized form of an arbitrary source span.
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

pub(super) fn is_ident_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '$'
}

pub(super) fn is_ascii_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

pub(super) fn match_raw_string_open(bytes: &[u8], idx: usize) -> Option<(usize, usize)> {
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

pub(super) fn single_quote_literal_end(bytes: &[u8], quote_idx: usize) -> Option<usize> {
    if quote_idx > 0
        && bytes
            .get(quote_idx - 1)
            .is_some_and(|&b| is_ascii_ident_byte(b))
    {
        return None;
    }
    let mut j = quote_idx + 1;
    if bytes.get(j) == Some(&b'\'') {
        return Some(j + 1);
    }
    while let Some(&b) = bytes.get(j) {
        if b == b'\\' {
            j += 2;
            continue;
        }
        if b == b'\'' {
            if !bytes.get(j + 1).copied().is_some_and(is_ascii_ident_byte) {
                return Some(j + 1);
            }
            return None;
        }
        j += 1;
    }
    None
}

pub(super) fn lex_line(line: &str, st: &mut FileLexState) -> LexedLine {
    let started_multi = st.in_block_comment
        || st.raw_string_hashes.is_some()
        || st.triple_quote.is_some()
        || st.in_template_text;

    let bytes = line.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes.get(i).copied().unwrap_or(0);
        let next = bytes.get(i + 1).copied().unwrap_or(0);

        if st.in_block_comment {
            out.push(b' ');
            if b == b'*' && next == b'/' {
                st.in_block_comment = false;
                out.push(b' ');
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }

        if let Some(hashes) = st.raw_string_hashes {
            out.push(b' ');
            if b == b'"' {
                let mut matched = 0usize;
                while matched < hashes && bytes.get(i + 1 + matched) == Some(&b'#') {
                    matched += 1;
                }
                if matched == hashes {
                    st.raw_string_hashes = None;
                    out.extend(std::iter::repeat_n(b' ', hashes));
                    i += 1 + hashes;
                    continue;
                }
            }
            i += 1;
            continue;
        }

        if let Some(tq) = st.triple_quote {
            out.push(b' ');
            if b == b'\\' {
                out.push(b' ');
                i = (i + 2).min(bytes.len());
                continue;
            }
            if b == tq && bytes.get(i + 1) == Some(&tq) && bytes.get(i + 2) == Some(&tq) {
                st.triple_quote = None;
                out.push(b' ');
                out.push(b' ');
                i += 3;
                continue;
            }
            i += 1;
            continue;
        }

        if st.in_template_text {
            out.push(b' ');
            if b == b'\\' {
                out.push(b' ');
                i = (i + 2).min(bytes.len());
                continue;
            }
            if b == b'$' && next == b'{' {
                st.in_template_text = false;
                st.template_expr_brace_stack.push(1);
                out.push(b' ');
                i += 2;
                continue;
            }
            if b == b'`' {
                st.in_template_text = false;
                i += 1;
                continue;
            }
            i += 1;
            continue;
        }

        // `//` line comments (including `///` and `//!` doc comments).
        if b == b'/' && next == b'/' {
            break;
        }

        // `/* ... */` block comments.
        if b == b'/' && next == b'*' {
            st.in_block_comment = true;
            out.push(b' ');
            out.push(b' ');
            i += 2;
            continue;
        }

        // Rust raw strings `r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`.
        if let Some((body_start, hashes)) = match_raw_string_open(bytes, i) {
            st.raw_string_hashes = Some(hashes);
            out.extend(std::iter::repeat_n(b' ', body_start.saturating_sub(i)));
            i = body_start;
            continue;
        }

        // Python/shell `#` comment (keep Rust `#[...]` and `#![...]` attributes).
        if b == b'#' {
            let is_rust_attr = next == b'[' || (next == b'!' && bytes.get(i + 2) == Some(&b'['));
            let prev_ok = i == 0
                || bytes.get(i - 1).is_some_and(|&p| {
                    p.is_ascii_whitespace() || matches!(p, b';' | b')' | b']' | b'}' | b',')
                });
            if !is_rust_attr && prev_ok {
                break;
            }
        }

        // Python triple-quoted string `"""..."""` or `'''...'''`.
        if (b == b'"' || b == b'\'') && bytes.get(i + 1) == Some(&b) && bytes.get(i + 2) == Some(&b)
        {
            st.triple_quote = Some(b);
            out.push(b' ');
            out.push(b' ');
            out.push(b' ');
            i += 3;
            continue;
        }

        // Single-line double-quoted string `"..."`.
        if b == b'"' {
            out.push(b' ');
            i += 1;
            while let Some(&sb) = bytes.get(i) {
                out.push(b' ');
                if sb == b'\\' {
                    i = (i + 2).min(bytes.len());
                    continue;
                }
                if sb == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }

        // Single-quoted literal `'...'` (preserving Rust lifetimes `'a`).
        if b == b'\''
            && let Some(end_idx) = single_quote_literal_end(bytes, i)
        {
            out.extend(std::iter::repeat_n(b' ', end_idx.saturating_sub(i)));
            i = end_idx;
            continue;
        }

        // JS/TS template literal `` `...` ``.
        if b == b'`' {
            st.in_template_text = true;
            out.push(b' ');
            i += 1;
            continue;
        }

        if let Some(depth) = st.template_expr_brace_stack.last_mut() {
            if b == b'{' {
                *depth = depth.saturating_add(1);
            } else if b == b'}' {
                *depth = depth.saturating_sub(1);
                if *depth == 0 {
                    st.template_expr_brace_stack.pop();
                    st.in_template_text = true;
                    out.push(b' ');
                    i += 1;
                    continue;
                }
            }
        }

        out.push(b);
        i += 1;
    }

    LexedLine {
        code: String::from_utf8(out).unwrap_or_default(),
        started_in_multiline_literal_or_comment: started_multi,
    }
}

pub(super) fn lex_source_lines(lines: &[&str]) -> Vec<LexedLine> {
    let mut state = FileLexState::default();
    lines
        .iter()
        .map(|line| lex_line(line, &mut state))
        .collect()
}
