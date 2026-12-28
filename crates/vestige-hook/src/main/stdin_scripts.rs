use super::{ParsedSeg, SepOp};

fn names_stdin(word: &str) -> bool {
    matches!(word, "-" | "/dev/stdin" | "/dev/fd/0" | "/proc/self/fd/0")
}

fn seg_reads_shell_stdin(seg: &ParsedSeg) -> bool {
    let exe = seg.exe.as_str();
    let args = &seg.args;
    if matches!(exe, "pwsh" | "powershell") {
        for (i, arg) in args.iter().enumerate() {
            let low = arg.to_ascii_lowercase();
            if matches!(low.as_str(), "-h" | "-help" | "--help" | "-?" | "--version")
                || std::path::Path::new(arg)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("ps1"))
            {
                return false;
            }
            let Some(flag) = low.strip_prefix(['-', '/']).filter(|f| !f.is_empty()) else {
                continue;
            };
            if "command".starts_with(flag) || "file".starts_with(flag) {
                return args.get(i + 1).is_none_or(|v| v == "-");
            }
            if flag == "ec" || "encodedcommand".starts_with(flag) {
                return false;
            }
        }
        return true;
    }
    if matches!(exe, "source" | ".") {
        return args.first().is_some_and(|f| names_stdin(f));
    }
    if !matches!(exe, "sh" | "bash" | "zsh" | "dash" | "ksh" | "ash" | "fish") {
        return false;
    }
    let mut i = 0usize;
    while let Some(arg) = args.get(i) {
        if arg == "<<<" {
            i += 2;
            continue;
        }
        if arg.starts_with("<<<") {
            i += 1;
            continue;
        }
        match arg.as_str() {
            "--help" | "--version" => return false,
            "--rcfile" | "--init-file" => i += 2,
            "--" | "-" => return args.get(i + 1).is_none_or(|f| names_stdin(f)),
            long if long.starts_with("--") => i += 1,
            flags if flags.len() > 1 && flags.starts_with(['-', '+']) => {
                if flags.starts_with('-') && flags.contains('c') {
                    return false;
                }
                if flags.starts_with('-') && flags.contains('s') {
                    return true;
                }
                i += if flags.ends_with(['o', 'O']) { 2 } else { 1 };
            }
            script_file => return names_stdin(script_file) || script_file.starts_with('<'),
        }
    }
    true
}

fn extract_herestring_payload(raw: &str) -> Option<String> {
    let chars: Vec<char> = raw.chars().collect();
    let (mut sq, mut dq, mut i) = (false, false, 0usize);
    while let Some(&c) = chars.get(i) {
        if c == '\\' && !sq {
            i += 2;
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
        if !sq
            && !dq
            && c == '<'
            && chars.get(i + 1) == Some(&'<')
            && chars.get(i + 2) == Some(&'<')
        {
            let mut j = i + 3;
            while chars.get(j).is_some_and(|ch| matches!(*ch, ' ' | '\t')) {
                j += 1;
            }
            let mut out = String::new();
            let (mut w_sq, mut w_dq) = (false, false);
            while let Some(&ch) = chars.get(j) {
                if !w_sq && !w_dq {
                    if ch.is_whitespace() || matches!(ch, ';' | '&' | '|' | '>' | '<' | ')') {
                        break;
                    }
                    if ch == '\\'
                        && let Some(&nx) = chars.get(j + 1)
                    {
                        out.push(nx);
                        j += 2;
                        continue;
                    }
                    if ch == '\'' {
                        w_sq = true;
                        j += 1;
                        continue;
                    }
                    if ch == '"' {
                        w_dq = true;
                        j += 1;
                        continue;
                    }
                } else if w_sq && ch == '\'' {
                    w_sq = false;
                    j += 1;
                    continue;
                } else if w_dq
                    && ch == '\\'
                    && let Some(&nx) = chars.get(j + 1)
                {
                    if matches!(nx, '$' | '`' | '"' | '\\' | '\n') {
                        out.push(nx);
                    } else {
                        out.push('\\');
                        out.push(nx);
                    }
                    j += 2;
                    continue;
                } else if w_dq && ch == '"' {
                    w_dq = false;
                    j += 1;
                    continue;
                }
                out.push(ch);
                j += 1;
            }
            return (!out.trim().is_empty()).then_some(out);
        }
        i += 1;
    }
    None
}

fn decode_basic_escapes(text: &str, decode_percent: bool) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.peek().copied() {
                Some('n') => {
                    chars.next();
                    out.push('\n');
                }
                Some('r') => {
                    chars.next();
                    out.push('\r');
                }
                Some('t') => {
                    chars.next();
                    out.push('\t');
                }
                Some('\\') => {
                    chars.next();
                    out.push('\\');
                }
                _ => out.push('\\'),
            }
        } else if decode_percent && ch == '%' && chars.peek() == Some(&'%') {
            chars.next();
            out.push('%');
        } else {
            out.push(ch);
        }
    }
    out
}

fn extract_literal_pipe_payload(seg: &ParsedSeg) -> Option<String> {
    match seg.exe.as_str() {
        "echo" => {
            let mut idx = 0usize;
            let mut interpret_escapes = false;
            while let Some(arg) = seg.args.get(idx) {
                let is_flag = arg.len() > 1
                    && arg.starts_with('-')
                    && arg.chars().skip(1).all(|c| matches!(c, 'n' | 'e' | 'E'));
                if !is_flag {
                    break;
                }
                if arg.contains('e') && !arg.contains('E') {
                    interpret_escapes = true;
                } else if arg.contains('E') {
                    interpret_escapes = false;
                }
                idx += 1;
            }
            let joined = seg.args.get(idx..).unwrap_or(&[]).join(" ");
            let text = if interpret_escapes {
                decode_basic_escapes(&joined, false)
            } else {
                joined
            };
            (!text.trim().is_empty()).then_some(text)
        }
        "printf" => match seg.args.as_slice() {
            [fmt] => {
                let mut chars = fmt.chars();
                while let Some(ch) = chars.next() {
                    if ch == '%' && chars.next() != Some('%') {
                        return None;
                    }
                }
                let text = decode_basic_escapes(fmt, true);
                (!text.trim().is_empty()).then_some(text)
            }
            [fmt, val] if matches!(fmt.as_str(), "%s" | "%s\\n" | "%s\n") => {
                (!val.trim().is_empty()).then(|| val.clone())
            }
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn extract_stdin_script_fragments(segs: &[ParsedSeg]) -> Vec<String> {
    let mut out = Vec::new();
    for (idx, seg) in segs.iter().enumerate() {
        if seg_reads_shell_stdin(seg)
            && let Some(payload) = extract_herestring_payload(&seg.raw)
        {
            out.push(payload);
        }
        if seg.next_op == Some(SepOp::Pipe)
            && let Some(next_seg) = segs.get(idx + 1)
            && seg_reads_shell_stdin(next_seg)
            && let Some(payload) = extract_literal_pipe_payload(seg)
        {
            out.push(payload);
        }
    }
    out
}
