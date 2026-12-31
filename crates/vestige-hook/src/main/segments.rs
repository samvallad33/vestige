use super::{SepOp, is_command_head_position};

pub(super) fn rm_has_recursive_and_force(toks: &[String]) -> bool {
    let (mut has_r, mut has_f) = (false, false);
    for tok in toks {
        if tok == "--" {
            break;
        }
        let low = tok.to_ascii_lowercase();
        if low == "--recursive" {
            has_r = true;
        } else if low == "--force" {
            has_f = true;
        } else if let Some(short) = tok
            .strip_prefix('-')
            .filter(|s| !s.starts_with('-') && !s.is_empty())
        {
            has_r |= short.contains('r') || short.contains('R');
            has_f |= short.contains('f');
        }
    }
    has_r && has_f
}

pub(super) fn decode_ps_encoded_command(raw: &str) -> Option<String> {
    let cleaned: String = raw
        .trim()
        .trim_matches(['"', '\''])
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    if cleaned.is_empty() {
        return None;
    }
    let mut bytes = Vec::with_capacity(cleaned.len() * 3 / 4);
    let (mut buf, mut bits) = (0u32, 0u8);
    for b in cleaned.bytes() {
        if b == b'=' {
            break;
        }
        let val: u8 = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        };
        buf = (buf << 6) + u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes.push(u8::try_from((buf >> bits) & 0xFF).unwrap_or(0));
        }
    }
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let units: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&chunk| u16::from_le_bytes(chunk))
        .collect();
    String::from_utf16(&units)
        .ok()
        .filter(|s| !s.trim().is_empty())
}

pub(super) fn is_ps_encoded_flag(flag_lower: &str) -> bool {
    let rest = flag_lower
        .strip_prefix("--")
        .or_else(|| flag_lower.strip_prefix(['-', '/']))
        .unwrap_or("");
    !rest.is_empty() && (rest == "ec" || "encodedcommand".starts_with(rest))
}

pub(super) fn split_top_level_segments_with_ops(cmd: &str) -> Vec<(String, Option<SepOp>)> {
    let (mut out, saw_escaped_dquote) = split_top_level_segments_inner(cmd, true);
    if saw_escaped_dquote {
        // Differential check: also parse under non-escaping `\"` semantics so
        // quote-backslash breakout injections (`echo "safe\" ; rm -rf ...`)
        // cannot hide post-breakout commands inside quotes.
        let (alt, _) = split_top_level_segments_inner(cmd, false);
        if alt.len() > out.len() {
            for (seg, op) in alt {
                if !out.iter().any(|(existing, _)| existing == &seg) {
                    out.push((seg, op));
                }
            }
        }
    }
    out
}

pub(super) fn split_top_level_segments_inner(
    cmd: &str,
    escape_dquote_in_double: bool,
) -> (Vec<(String, Option<SepOp>)>, bool) {
    let (mut out, mut cur) = (Vec::new(), String::new());
    let (mut in_single, mut in_double) = (false, false);
    let (mut paren_depth, mut brace_depth, mut case_depth) = (0usize, 0usize, 0usize);
    let mut saw_escaped_dquote = false;
    let chars: Vec<char> = cmd.chars().collect();
    let mut i = 0;
    let flush_cur =
        |out: &mut Vec<(String, Option<SepOp>)>, cur: &mut String, op: Option<SepOp>| {
            let t = cur.trim();
            if !t.is_empty() {
                out.push((t.to_string(), op));
            }
            cur.clear();
        };
    while let Some(&c) = chars.get(i) {
        if c == '\\'
            && !in_single
            && let Some(&next_ch) = chars.get(i + 1)
        {
            if in_double && next_ch == '"' {
                saw_escaped_dquote = true;
                if !escape_dquote_in_double {
                    cur.push(c);
                    i += 1;
                    continue;
                }
            }
            cur.push(c);
            cur.push(next_ch);
            i += 2;
            continue;
        }
        if !in_single && !in_double && c == '$' && chars.get(i + 1) == Some(&'\'') {
            cur.push('$');
            cur.push('\'');
            let mut j = i + 2;
            while let Some(&ac) = chars.get(j) {
                cur.push(ac);
                if ac == '\\'
                    && let Some(&nx) = chars.get(j + 1)
                {
                    cur.push(nx);
                    j += 2;
                    continue;
                }
                j += 1;
                if ac == '\'' {
                    break;
                }
            }
            i = j;
            continue;
        }
        if c == '\'' && !in_double {
            in_single = !in_single;
        } else if c == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double {
            if c.is_ascii_alphabetic() || c == '_' {
                let is_word_start = i == 0
                    || chars
                        .get(i - 1)
                        .is_some_and(|p| p.is_whitespace() || matches!(*p, ';' | '&' | '|' | '('));
                if is_word_start {
                    let mut end = i;
                    while chars
                        .get(end)
                        .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_')
                    {
                        end += 1;
                    }
                    let word: String = chars.get(i..end).unwrap_or_default().iter().collect(); // SILENT-OK: the range is always inside the text
                    if word == "case" {
                        case_depth = case_depth.saturating_add(1);
                    } else if word == "esac" && case_depth > 0 {
                        case_depth -= 1;
                    }
                }
            }
            match c {
                '(' => paren_depth += 1,
                ')' if case_depth > 0 && paren_depth == 0 && brace_depth == 0 => {
                    flush_cur(&mut out, &mut cur, Some(SepOp::Semi));
                    i += 1;
                    continue;
                }
                ')' if case_depth > 0 && paren_depth == 1 => {
                    cur.push(c);
                    i += 1;
                    continue;
                }
                ')' if paren_depth > 0 => paren_depth -= 1,
                '{' if is_command_head_position(&chars, i) || brace_depth > 0 => brace_depth += 1,
                '}' if brace_depth > 0 => brace_depth -= 1,
                _ if paren_depth == 0 && brace_depth == 0 => {
                    let next = chars.get(i + 1).copied();
                    // Keep `2>&1`, `>&2`, `<&0`, `>|`, `&>file`, `&>>file` redirections intact!
                    if (c == '>' || c == '<') && next == Some('&') {
                        cur.push(c);
                        cur.push('&');
                        i += 2;
                        continue;
                    }
                    if c == '>' && next == Some('|') {
                        cur.push('>');
                        cur.push('|');
                        i += 2;
                        continue;
                    }
                    if c == '&' && next == Some('>') {
                        cur.push('&');
                        cur.push('>');
                        if chars.get(i + 2) == Some(&'>') {
                            cur.push('>');
                            i += 3;
                        } else {
                            i += 2;
                        }
                        continue;
                    }
                    if c == '&' && next == Some('&') {
                        flush_cur(&mut out, &mut cur, Some(SepOp::AndThen));
                        i += 2;
                        continue;
                    }
                    if c == '|' && next == Some('|') {
                        flush_cur(&mut out, &mut cur, Some(SepOp::OrElse));
                        i += 2;
                        continue;
                    }
                    if c == '|' && next == Some('&') {
                        flush_cur(&mut out, &mut cur, Some(SepOp::Pipe));
                        i += 2;
                        continue;
                    }
                    if matches!(c, '\n' | '\r' | ';' | '|' | '&') {
                        let op = match c {
                            '|' => SepOp::Pipe,
                            '&' => SepOp::Background,
                            ';' => SepOp::Semi,
                            _ => SepOp::Newline,
                        };
                        flush_cur(&mut out, &mut cur, Some(op));
                        i += 1;
                        continue;
                    }
                }
                _ => {}
            }
        }
        cur.push(c);
        i += 1;
    }
    flush_cur(&mut out, &mut cur, None);
    (out, saw_escaped_dquote)
}
