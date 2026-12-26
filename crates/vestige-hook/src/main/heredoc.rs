use super::PreparedHeredocs;

pub(super) fn parse_heredoc_delimiters_in_line(line: &str) -> Vec<(String, bool, bool)> {
    let chars: Vec<char> = line.chars().collect();
    let mut out = Vec::new();
    let (mut sq, mut dq, mut arith_depth, mut param_depth, mut legacy_arith, mut i) =
        (false, false, 0usize, 0usize, 0usize, 0usize);
    while let Some(&c) = chars.get(i) {
        if c == '\\' && !sq {
            i += 2;
            continue;
        }
        if !sq && !dq && c == '$' && chars.get(i + 1) == Some(&'\'') {
            i += 2;
            while let Some(&ac) = chars.get(i) {
                if ac == '\\' && i + 1 < chars.len() {
                    i += 2;
                    continue;
                }
                i += 1;
                if ac == '\'' {
                    break;
                }
            }
            continue;
        }
        if c == '\'' && !dq {
            sq = !sq;
            i += 1;
            continue;
        }
        if c == '"' && !sq {
            dq = !dq;
            i += 1;
            continue;
        }
        if !sq && c == '$' && chars.get(i + 1) == Some(&'{') {
            param_depth = param_depth.saturating_add(1);
            i += 2;
            continue;
        }
        if !sq && param_depth > 0 && c == '}' {
            param_depth -= 1;
            i += 1;
            continue;
        }
        if !sq && c == '$' && chars.get(i + 1) == Some(&'[') {
            legacy_arith = legacy_arith.saturating_add(1);
            i += 2;
            continue;
        }
        if !sq && legacy_arith > 0 && c == ']' {
            legacy_arith -= 1;
            i += 1;
            continue;
        }
        if !sq && !dq && c == '(' && chars.get(i + 1) == Some(&'(') {
            arith_depth = arith_depth.saturating_add(1);
            i += 2;
            continue;
        }
        if !sq && !dq && arith_depth > 0 && c == ')' && chars.get(i + 1) == Some(&')') {
            arith_depth -= 1;
            i += 2;
            continue;
        }
        if !sq && !dq && c == '#' && (i == 0 || chars.get(i - 1).is_some_and(|p| p.is_whitespace()))
        {
            break;
        }
        if !sq
            && !dq
            && arith_depth == 0
            && param_depth == 0
            && legacy_arith == 0
            && c == '<'
            && chars.get(i + 1) == Some(&'<')
        {
            if chars.get(i + 2) == Some(&'<') {
                // Here-string `<<<`, not a multiline heredoc.
                i += 3;
                continue;
            }
            let mut j = i + 2;
            let strip_tabs = if chars.get(j) == Some(&'-') {
                j += 1;
                true
            } else {
                false
            };
            while chars.get(j).is_some_and(|ch| matches!(*ch, ' ' | '\t')) {
                j += 1;
            }
            let mut delim = String::new();
            let mut quoted_delim = false;
            let mut d_sq = false;
            let mut d_dq = false;
            while let Some(&dc) = chars.get(j) {
                if !d_sq && !d_dq {
                    if dc.is_whitespace() || matches!(dc, ';' | '&' | '|' | '>' | '<' | ')') {
                        break;
                    }
                    if dc == '\\'
                        && let Some(&nx) = chars.get(j + 1)
                    {
                        quoted_delim = true;
                        delim.push(nx);
                        j += 2;
                        continue;
                    }
                    if dc == '$' && chars.get(j + 1) == Some(&'\'') {
                        quoted_delim = true;
                        let (decoded, next_j) = decode_ansi_c_escape(&chars, j + 2);
                        delim.push_str(&decoded);
                        j = next_j;
                        continue;
                    }
                    if dc == '\'' {
                        quoted_delim = true;
                        d_sq = true;
                        j += 1;
                        continue;
                    }
                    if dc == '"' {
                        quoted_delim = true;
                        d_dq = true;
                        j += 1;
                        continue;
                    }
                } else if d_sq && dc == '\'' {
                    d_sq = false;
                    j += 1;
                    continue;
                } else if d_dq && dc == '"' {
                    d_dq = false;
                    j += 1;
                    continue;
                }
                delim.push(dc);
                j += 1;
            }
            if !delim.is_empty() {
                out.push((delim, strip_tabs, quoted_delim));
            }
            i = j;
            continue;
        }
        i += 1;
    }
    out
}

/// Consumes `<< 'EOF'` / `<<EOF` / `<<-EOF` heredoc bodies BEFORE segment splitting (`FP-26`)
/// so Python/JSON heredocs with nested `{ ... }` or `sleep = 0.5` never split into fake shell segments!
pub(super) fn consume_heredocs(cmd: &str) -> PreparedHeredocs {
    let mut shell_lines = Vec::new();
    let mut unquoted_bodies = Vec::new();
    let mut all_bodies = Vec::new();
    let mut pending: Vec<(String, bool, bool, String)> = Vec::new();

    for raw_line in cmd.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if let Some((delim, strip_tabs, quoted, mut acc)) = pending.first().cloned() {
            let check_line = if strip_tabs {
                line.trim_start_matches('\t')
            } else {
                line
            };
            if check_line == delim {
                pending.remove(0);
                if !quoted && !acc.is_empty() {
                    unquoted_bodies.push(acc.clone());
                }
                if !acc.is_empty() {
                    all_bodies.push(acc);
                }
            } else {
                acc.push_str(line);
                acc.push('\n');
                if let Some(slot) = pending.first_mut() {
                    slot.3 = acc;
                }
            }
            continue;
        }

        let found = parse_heredoc_delimiters_in_line(line);
        for (delim, strip_tabs, quoted) in found {
            pending.push((delim, strip_tabs, quoted, String::new()));
        }
        shell_lines.push(line);
    }

    let unterminated = !pending.is_empty();
    for (_, _, quoted, acc) in pending {
        if !quoted && !acc.is_empty() {
            unquoted_bodies.push(acc.clone());
        }
        if !acc.is_empty() {
            all_bodies.push(acc);
        }
    }

    PreparedHeredocs {
        stripped_shell: shell_lines.join("\n"),
        unquoted: unquoted_bodies,
        all: all_bodies,
        unterminated,
    }
}

pub(super) fn decode_ansi_c_escape(
    chars: &[char],
    start_after_open_quote: usize,
) -> (String, usize) {
    let mut bytes_acc = Vec::new();
    let mut out = String::new();
    let mut truncated = false;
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
            if !truncated {
                if ch == '\0' {
                    flush_bytes(&mut bytes_acc, &mut out);
                    truncated = true;
                } else {
                    flush_bytes(&mut bytes_acc, &mut out);
                    out.push(ch);
                }
            }
            i += 1;
            continue;
        }
        let Some(&esc) = chars.get(i + 1) else {
            if !truncated {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\\');
            }
            return (out, i + 1);
        };
        match esc {
            'n' => {
                if !truncated {
                    flush_bytes(&mut bytes_acc, &mut out);
                    out.push('\n');
                }
                i += 2;
            }
            'r' => {
                if !truncated {
                    flush_bytes(&mut bytes_acc, &mut out);
                    out.push('\r');
                }
                i += 2;
            }
            't' => {
                if !truncated {
                    flush_bytes(&mut bytes_acc, &mut out);
                    out.push('\t');
                }
                i += 2;
            }
            '\\' | '\'' | '"' => {
                if !truncated {
                    flush_bytes(&mut bytes_acc, &mut out);
                    out.push(esc);
                }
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
                if !hex.is_empty()
                    && let Ok(b) = u8::from_str_radix(&hex, 16)
                {
                    if !truncated {
                        if b == 0 {
                            flush_bytes(&mut bytes_acc, &mut out);
                            truncated = true;
                        } else {
                            bytes_acc.push(b);
                        }
                    }
                    i = k;
                } else {
                    if !truncated {
                        flush_bytes(&mut bytes_acc, &mut out);
                        out.push_str("\\x");
                    }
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
                if let Ok(val) = u16::from_str_radix(&oct, 8)
                    && !truncated
                {
                    let b = u8::try_from(val & 0xFF).unwrap_or(0);
                    if b == 0 {
                        flush_bytes(&mut bytes_acc, &mut out);
                        truncated = true;
                    } else {
                        bytes_acc.push(b);
                    }
                }
                i = k;
            }
            'u' | 'U' => {
                if !truncated {
                    flush_bytes(&mut bytes_acc, &mut out);
                }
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
                    && let Some(c) = char::from_u32(cp)
                {
                    if !truncated {
                        if cp == 0 {
                            truncated = true;
                        } else {
                            out.push(c);
                        }
                    }
                    i = k;
                } else {
                    if !truncated {
                        out.push('\\');
                        out.push(esc);
                    }
                    i += 2;
                }
            }
            other => {
                if !truncated {
                    flush_bytes(&mut bytes_acc, &mut out);
                    out.push('\\');
                    out.push(other);
                }
                i += 2;
            }
        }
    }
    flush_bytes(&mut bytes_acc, &mut out);
    (out, i)
}
