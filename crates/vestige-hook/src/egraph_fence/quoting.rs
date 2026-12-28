pub(super) fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

pub(super) fn is_positional_ident(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

pub(super) fn ends_with_array_assign_prefix(cur: &str) -> bool {
    let trimmed = cur.trim_end();
    if trimmed.len() != cur.len() {
        return false;
    }
    let last_word = cur
        .rsplit_once(char::is_whitespace)
        .map_or(cur, |(_, tail)| tail);
    let lhs = last_word
        .strip_suffix("+=")
        .or_else(|| last_word.strip_suffix('='));
    lhs.is_some_and(is_valid_ident)
}

pub(super) fn decode_ansi_c_quoted(
    chars: &[char],
    start_after_open_quote: usize,
) -> (String, usize) {
    let mut bytes_acc: Vec<u8> = Vec::new();
    let mut out = String::new();
    let flush_bytes = |bytes_acc: &mut Vec<u8>, out: &mut String| {
        if !bytes_acc.is_empty() {
            out.push_str(&String::from_utf8_lossy(bytes_acc));
            bytes_acc.clear();
        }
    };
    let mut i = start_after_open_quote;
    while let Some(&ch) = chars.get(i) {
        if ch == '\'' {
            flush_bytes(&mut bytes_acc, &mut out);
            return (out, i + 1);
        }
        if ch != '\\' {
            flush_bytes(&mut bytes_acc, &mut out);
            out.push(ch);
            i += 1;
            continue;
        }
        let Some(&esc) = chars.get(i + 1) else {
            flush_bytes(&mut bytes_acc, &mut out);
            out.push('\\');
            return (out, i + 1);
        };
        match esc {
            'n' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\n');
                i += 2;
            }
            'r' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\r');
                i += 2;
            }
            't' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\t');
                i += 2;
            }
            'a' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\x07');
                i += 2;
            }
            'b' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\x08');
                i += 2;
            }
            'e' | 'E' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\x1B');
                i += 2;
            }
            'f' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\x0C');
                i += 2;
            }
            'v' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\x0B');
                i += 2;
            }
            '\\' | '\'' | '"' | '?' => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push(esc);
                i += 2;
            }
            'x' => {
                let mut hex = String::new();
                let mut k = i + 2;
                while hex.len() < 2
                    && let Some(&hc) = chars.get(k)
                    && hc.is_ascii_hexdigit()
                {
                    hex.push(hc);
                    k += 1;
                }
                if let Ok(b) = u8::from_str_radix(&hex, 16)
                    && !hex.is_empty()
                {
                    bytes_acc.push(b);
                    i = k;
                } else {
                    flush_bytes(&mut bytes_acc, &mut out);
                    out.push_str("\\x");
                    i += 2;
                }
            }
            '0'..='7' => {
                let mut oct = String::new();
                let mut k = i + 1;
                while oct.len() < 3
                    && let Some(&oc) = chars.get(k)
                    && ('0'..='7').contains(&oc)
                {
                    oct.push(oc);
                    k += 1;
                }
                if let Ok(val) = u16::from_str_radix(&oct, 8) {
                    bytes_acc.push(u8::try_from(val & 0xFF).unwrap_or(0));
                }
                i = k;
            }
            'u' | 'U' => {
                flush_bytes(&mut bytes_acc, &mut out);
                let max_d = if esc == 'u' { 4 } else { 8 };
                let mut hex = String::new();
                let mut k = i + 2;
                while hex.len() < max_d
                    && let Some(&hc) = chars.get(k)
                    && hc.is_ascii_hexdigit()
                {
                    hex.push(hc);
                    k += 1;
                }
                if !hex.is_empty()
                    && let Ok(cp) = u32::from_str_radix(&hex, 16)
                    && let Some(decoded_ch) = char::from_u32(cp)
                {
                    out.push(decoded_ch);
                    i = k;
                } else {
                    out.push('\\');
                    out.push(esc);
                    i += 2;
                }
            }
            other => {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\\');
                out.push(other);
                i += 2;
            }
        }
    }
    flush_bytes(&mut bytes_acc, &mut out);
    (out, i)
}

/// Extracts `$(...)` and `` `...` `` command substitutions inside unquoted or double-quoted text.
pub(super) fn extract_command_substitutions(input: &str) -> Vec<String> {
    let chars: Vec<char> = input.chars().collect();
    let mut subs = Vec::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0_usize;
    while let Some(&ch) = chars.get(i) {
        if ch == '\\' && !in_single {
            i += 2;
            continue;
        }
        if !in_single && !in_double && ch == '$' && chars.get(i + 1) == Some(&'\'') {
            let (_, next_i) = decode_ansi_c_quoted(&chars, i + 2);
            i = next_i;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            i += 1;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            i += 1;
            continue;
        }
        if !in_single && ch == '$' && chars.get(i + 1) == Some(&'(') {
            if chars.get(i + 2) == Some(&'(') {
                i += 3;
                continue;
            }
            let mut depth = 1_usize;
            let mut sq = false;
            let mut dq = false;
            let mut j = i + 2;
            let mut inner = String::new();
            while let Some(&c) = chars.get(j) {
                if c == '\\'
                    && !sq
                    && let Some(&nx) = chars.get(j + 1)
                {
                    inner.push(c);
                    inner.push(nx);
                    j += 2;
                    continue;
                }
                if c == '\'' && !dq {
                    sq = !sq;
                } else if c == '"' && !sq {
                    dq = !dq;
                } else if !sq && !dq {
                    if c == '(' {
                        depth += 1;
                    } else if c == ')' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                }
                inner.push(c);
                j += 1;
            }
            if !inner.trim().is_empty() {
                subs.push(inner.trim().to_string());
            }
            i = j + 1;
            continue;
        }
        if !in_single && ch == '`' {
            // Skip PowerShell escape sequences inside double quotes (`n, `r, `t, `", `$, etc.)
            // that terminate a quoted literal or precede another backtick escape.
            let is_ps_escape_at_quote_end = in_double
                && chars.get(i.saturating_add(1)).is_some_and(|nx| {
                    matches!(
                        nx.to_ascii_lowercase(),
                        'n' | 'r' | 't' | '0' | 'a' | 'b' | 'f' | 'v' | '"' | '\'' | '$'
                    )
                })
                && chars
                    .get(i.saturating_add(2))
                    .is_none_or(|after| matches!(*after, '"' | '`'));
            if is_ps_escape_at_quote_end {
                i = i.saturating_add(2);
                continue;
            }
            let mut j = i.saturating_add(1);
            let mut inner = String::new();
            let mut found_close = false;
            while let Some(&c) = chars.get(j) {
                if c == '\\'
                    && let Some(&nx) = chars.get(j.saturating_add(1))
                {
                    if matches!(nx, '`' | '\\' | '$') {
                        inner.push(nx);
                    } else {
                        inner.push(c);
                        inner.push(nx);
                    }
                    j = j.saturating_add(2);
                    continue;
                }
                if c == '`' {
                    found_close = true;
                    break;
                }
                inner.push(c);
                j = j.saturating_add(1);
            }
            if found_close {
                if !inner.trim().is_empty() {
                    subs.push(inner.trim().to_string());
                }
                i = j.saturating_add(1);
            } else {
                i = i.saturating_add(1);
            }
            continue;
        }
        i += 1;
    }
    subs
}
