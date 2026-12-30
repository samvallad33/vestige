use super::{
    HashMap, ParsedSeg, decode_ansi_c_escape, parse_shell_commands_for_dialect,
    strip_shell_wrappers, tokenize_shell_segment,
};

pub(super) fn resolve_static_echo_cmdsub(seg: &str) -> Option<String> {
    let chars: Vec<char> = seg.chars().collect();
    let (mut out, mut in_single, mut in_double, mut changed, mut i) = (
        String::with_capacity(seg.len()),
        false,
        false,
        false,
        0usize,
    );
    while let Some(&c) = chars.get(i) {
        if c == '\\'
            && !in_single
            && let Some(&nx) = chars.get(i + 1)
        {
            out.push(c);
            out.push(nx);
            i += 2;
            continue;
        }
        if c == '\'' && !in_double {
            in_single = !in_single;
            out.push(c);
            i += 1;
            continue;
        }
        if c == '"' && !in_single {
            in_double = !in_double;
            out.push(c);
            i += 1;
            continue;
        }
        if !in_single && !in_double {
            let is_dollar = c == '$' && chars.get(i + 1) == Some(&'(');
            let is_bt = c == '`';
            if is_dollar || is_bt {
                let start = if is_dollar { i + 2 } else { i + 1 };
                let close_ch = if is_dollar { ')' } else { '`' };
                if let Some(rel_end) = chars
                    .get(start..)
                    .and_then(|rest| rest.iter().position(|&ch| ch == close_ch))
                {
                    let inner: String = chars
                        .get(start..start + rel_end)
                        .unwrap_or_default()
                        .iter()
                        .collect();
                    let inner_t = inner.trim();
                    if let Some(payload) = inner_t
                        .strip_prefix("echo ")
                        .or_else(|| inner_t.strip_prefix("echo\t"))
                        .map(str::trim)
                        .filter(|p| {
                            !p.is_empty()
                                && !p.chars().any(|ch| {
                                    matches!(
                                        ch,
                                        ';' | '|'
                                            | '&'
                                            | '<'
                                            | '>'
                                            | '('
                                            | ')'
                                            | '$'
                                            | '`'
                                            | '\''
                                            | '"'
                                            | '\n'
                                            | '\r'
                                    )
                                })
                        })
                    {
                        out.push_str(payload);
                        changed = true;
                        i = start + rel_end + 1;
                        continue;
                    }
                }
            }
        }
        out.push(c);
        i += 1;
    }
    changed.then_some(out)
}

pub(super) fn expand_cmd_var_indirection(segs: &[ParsedSeg], is_ps: bool) -> Vec<ParsedSeg> {
    let mut bindings: HashMap<String, Option<String>> = HashMap::new();
    for seg in segs {
        let trimmed = seg.raw.trim();
        let posix_body = trimmed
            .strip_prefix("export ")
            .or_else(|| trimmed.strip_prefix("local "))
            .unwrap_or(trimmed);
        let Some((lhs, rhs)) = posix_body.split_once('=') else {
            continue;
        };
        let name = lhs.trim().trim_start_matches('$').to_ascii_lowercase();
        if name.is_empty()
            || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || matches!(
                name.as_str(),
                "home"
                    | "userprofile"
                    | "root"
                    | "pwd"
                    | "path"
                    | "shell"
                    | "tmpdir"
                    | "temp"
                    | "tmp"
            )
        {
            continue;
        }
        let val = rhs.trim();
        let unquoted = val
            .strip_prefix('\'')
            .and_then(|s| s.strip_suffix('\''))
            .or_else(|| val.strip_prefix('"').and_then(|s| s.strip_suffix('"')))
            .unwrap_or(val);
        let safe = !unquoted.is_empty()
            && !unquoted
                .chars()
                .any(|c| matches!(c, '$' | '`' | '\n' | '\r'));
        match bindings.get_mut(&name) {
            None => {
                bindings.insert(name, safe.then(|| unquoted.to_string()));
            }
            Some(Some(prev)) if safe && prev == unquoted => {}
            Some(slot) => *slot = None,
        }
    }
    let mut extra = Vec::new();
    for seg in segs {
        let toks = strip_shell_wrappers(&seg.raw_toks);
        let Some(head) = toks.first() else {
            continue;
        };
        if toks.get(1).map(String::as_str) == Some("=") {
            continue;
        }
        let var_name = head
            .strip_prefix("${")
            .and_then(|s| s.strip_suffix('}'))
            .or_else(|| head.strip_prefix('$'))
            .filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'))
            .map(str::to_ascii_lowercase);
        if let Some(vn) = var_name
            && let Some(Some(val)) = bindings.get(&vn)
        {
            let tail = toks.get(1..).unwrap_or(&[]).join(" ");
            let expanded = if tail.is_empty() {
                val.clone()
            } else {
                format!("{val} {tail}")
            };
            extra.extend(parse_shell_commands_for_dialect(&expanded, is_ps));
        }
    }
    extra
}

pub(super) fn extract_xargs_target(args: &[String]) -> &[String] {
    let mut idx = 0usize;
    while let Some(arg) = args.get(idx) {
        if arg == "--" {
            idx += 1;
            break;
        }
        if !arg.starts_with('-') || arg == "-" {
            break;
        }
        let takes_val = matches!(
            arg.as_str(),
            "-n" | "-L"
                | "-P"
                | "-I"
                | "-J"
                | "-E"
                | "-e"
                | "-d"
                | "-a"
                | "-s"
                | "--max-args"
                | "--max-lines"
                | "--max-procs"
                | "--replace"
                | "--eof"
                | "--delimiter"
                | "--arg-file"
                | "--max-chars"
        );
        idx += if takes_val { 2 } else { 1 };
    }
    args.get(idx..).unwrap_or(&[])
}

pub(super) fn sed_script_uses_exec(script: &str) -> Option<&'static str> {
    let chars: Vec<char> = script.chars().collect();
    let mut i = 0usize;
    let skip_delimited = |chars: &[char], start: usize, delim: char| -> Option<usize> {
        let mut k = start;
        while let Some(&ch) = chars.get(k) {
            if ch == '\\' {
                k += 2;
                continue;
            }
            if ch == delim {
                return Some(k + 1);
            }
            k += 1;
        }
        None
    };
    while i < chars.len() {
        while chars
            .get(i)
            .is_some_and(|c| c.is_whitespace() || matches!(*c, ';' | '{' | '}' | ':' | '!'))
        {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        if chars.get(i) == Some(&'#') {
            while chars.get(i).is_some_and(|c| *c != '\n') {
                i += 1;
            }
            continue;
        }
        // Skip sed address specifiers (digits, $, ,, +, ~, !, whitespace, /regex/, \cregexc).
        loop {
            while chars.get(i).is_some_and(|c| {
                c.is_whitespace() || matches!(*c, '0'..='9' | '$' | ',' | '+' | '~' | '!')
            }) {
                i += 1;
            }
            if chars.get(i) == Some(&'/') {
                i = skip_delimited(&chars, i + 1, '/').unwrap_or(chars.len());
                continue;
            }
            if chars.get(i) == Some(&'\\')
                && let Some(&delim) = chars.get(i + 1)
            {
                i = skip_delimited(&chars, i + 2, delim).unwrap_or(chars.len());
                continue;
            }
            break;
        }
        let Some(&cmd) = chars.get(i) else {
            break;
        };
        if cmd == 'e' {
            return Some(
                "GNU sed `e` command arbitrary shell execution is blocked fail-closed (OP-002).",
            );
        }
        if cmd == 's'
            && let Some(&delim) = chars.get(i + 1)
            && !delim.is_whitespace()
            && !delim.is_ascii_alphanumeric()
        {
            let after_pat = skip_delimited(&chars, i + 2, delim).unwrap_or(chars.len());
            let after_rep = skip_delimited(&chars, after_pat, delim).unwrap_or(chars.len());
            let mut f = after_rep;
            while let Some(&fc) = chars.get(f) {
                if !fc.is_ascii_alphanumeric() {
                    break;
                }
                if fc == 'e' {
                    return Some(
                        "GNU sed `s///e` arbitrary shell execution is blocked fail-closed (OP-002).",
                    );
                }
                f += 1;
            }
            i = f;
            continue;
        }
        if cmd == 'y'
            && let Some(&delim) = chars.get(i + 1)
            && !delim.is_whitespace()
            && !delim.is_ascii_alphanumeric()
        {
            let after_src = skip_delimited(&chars, i + 2, delim).unwrap_or(chars.len());
            i = skip_delimited(&chars, after_src, delim).unwrap_or(chars.len());
            continue;
        }
        if matches!(
            cmd,
            'a' | 'i' | 'c' | 'b' | 't' | 'T' | 'r' | 'R' | 'w' | 'W'
        ) {
            while chars.get(i).is_some_and(|c| !matches!(*c, '\n' | ';')) {
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    None
}

pub(super) fn check_sed_exec_flag(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        if !matches!(seg.exe.as_str(), "sed" | "gsed") {
            continue;
        }
        let mut scripts: Vec<&str> = Vec::new();
        let mut has_script_or_file = false;
        let mut positionals: Vec<&str> = Vec::new();
        let mut after_dd = false;
        let mut idx = 0usize;
        while let Some(arg) = seg.args.get(idx).map(String::as_str) {
            if after_dd {
                positionals.push(arg);
                idx += 1;
                continue;
            }
            if arg == "--" {
                after_dd = true;
                idx += 1;
                continue;
            }
            if arg == "-e" || arg == "--expression" {
                has_script_or_file = true;
                if let Some(s) = seg.args.get(idx + 1) {
                    scripts.push(s.as_str());
                }
                idx += 2;
                continue;
            }
            if let Some(s) = arg.strip_prefix("--expression=") {
                has_script_or_file = true;
                scripts.push(s);
                idx += 1;
                continue;
            }
            if let Some(s) = arg.strip_prefix("-e").filter(|r| !r.is_empty()) {
                has_script_or_file = true;
                scripts.push(s);
                idx += 1;
                continue;
            }
            if arg == "-f" || arg == "--file" {
                has_script_or_file = true;
                idx += 2;
                continue;
            }
            if arg.starts_with("--file=") || (arg.starts_with("-f") && arg.len() > 2) {
                has_script_or_file = true;
                idx += 1;
                continue;
            }
            if matches!(arg, "-i" | "--in-place" | "-l" | "--line-length") {
                idx += 1;
                continue;
            }
            if arg.starts_with('-') && arg != "-" {
                idx += 1;
                continue;
            }
            positionals.push(arg);
            idx += 1;
        }
        if !has_script_or_file && let Some(&first_pos) = positionals.first() {
            scripts.push(first_pos);
        }
        for s in scripts {
            if let Some(reason) = sed_script_uses_exec(s) {
                return Some(reason.into());
            }
        }
    }
    None
}

pub(super) fn extract_input_redirection_targets(raw_seg: &str) -> Vec<String> {
    let chars: Vec<char> = raw_seg.chars().collect();
    let mut targets = Vec::new();
    let (mut sq, mut dq, mut i) = (false, false, 0usize);
    while let Some(&c) = chars.get(i) {
        if c == '\\' && !sq {
            i += 2;
            continue;
        }
        if !sq && !dq && c == '$' && chars.get(i + 1) == Some(&'\'') {
            let (_, next_i) = decode_ansi_c_escape(&chars, i + 2);
            i = next_i;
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
        if !sq && !dq && c == '<' {
            if matches!(chars.get(i + 1), Some('<' | '&' | '(')) {
                i += 2;
                continue;
            }
            let tail: String = chars.get(i + 1..).unwrap_or(&[]).iter().collect();
            if let Some(first_tok) = tokenize_shell_segment(&tail).into_iter().next() {
                targets.push(first_tok);
            }
        }
        i += 1;
    }
    targets
}
