use super::{
    decode_ps_encoded_command, extract_embedded_native_shell_fragments, is_ps_encoded_flag,
    is_temp_path_arg, native_base_exe_name, strip_native_shell_wrappers,
};

pub(super) fn tokenize_native_shell_segment(seg: &str) -> Vec<String> {
    let mut toks = Vec::new();
    let mut cur = String::new();
    let (mut in_single, mut in_double) = (false, false);
    let chars: Vec<char> = seg.chars().collect();
    let mut i = 0;
    while let Some(&c) = chars.get(i) {
        if c == '\\'
            && !in_single
            && let Some(&next_ch) = chars.get(i + 1)
            && (!in_double || matches!(next_ch, '"' | '\\' | '$' | '`'))
        {
            cur.push(next_ch);
            i += 2;
            continue;
        }
        if c == '\'' && !in_double {
            in_single = !in_single;
            i += 1;
            continue;
        }
        if c == '"' && !in_single {
            in_double = !in_double;
            i += 1;
            continue;
        }
        if c.is_whitespace() && !in_single && !in_double {
            if !cur.is_empty() {
                toks.push(std::mem::take(&mut cur));
            }
            i += 1;
            continue;
        }
        cur.push(c);
        i += 1;
    }
    if !cur.is_empty() {
        toks.push(cur);
    }
    toks
}

pub(super) fn split_native_shell_segments(cmd: &str) -> Vec<String> {
    split_native_shell_segments_depth(cmd, 0)
}

pub(super) fn split_native_shell_segments_depth(cmd: &str, depth: u8) -> Vec<String> {
    const MAX_EXPANDED_SEGMENTS: usize = 256;
    let mut out = Vec::new();
    let mut cur = String::new();
    let (mut in_single, mut in_double) = (false, false);
    let (mut paren_depth, mut brace_depth) = (0_usize, 0_usize);
    let mut saw_escaped_dquote = false;
    let chars: Vec<char> = cmd.chars().collect();
    let mut i = 0;
    while let Some(&c) = chars.get(i) {
        if c == '\\'
            && !in_single
            && let Some(&next_ch) = chars.get(i + 1)
        {
            if in_double && next_ch == '"' {
                saw_escaped_dquote = true;
            }
            cur.push(c);
            cur.push(next_ch);
            i += 2;
            continue;
        }
        if c == '\'' && !in_double {
            in_single = !in_single;
            cur.push(c);
            i += 1;
            continue;
        }
        if c == '"' && !in_single {
            in_double = !in_double;
            cur.push(c);
            i += 1;
            continue;
        }
        if !in_single && !in_double {
            match c {
                '(' => {
                    paren_depth += 1;
                    cur.push(c);
                    i += 1;
                    continue;
                }
                ')' if paren_depth > 0 => {
                    paren_depth -= 1;
                    cur.push(c);
                    i += 1;
                    continue;
                }
                '{' => {
                    brace_depth += 1;
                    cur.push(c);
                    i += 1;
                    continue;
                }
                '}' if brace_depth > 0 => {
                    brace_depth -= 1;
                    cur.push(c);
                    i += 1;
                    continue;
                }
                _ => {}
            }
            if paren_depth == 0 && brace_depth == 0 && matches!(c, '\n' | '\r' | ';' | '&' | '|') {
                if !cur.trim().is_empty() {
                    out.push(cur.trim().to_string());
                }
                cur.clear();
                let doubled = (c == '&' && chars.get(i + 1) == Some(&'&'))
                    || (c == '|' && chars.get(i + 1) == Some(&'|'));
                i += if doubled { 2 } else { 1 };
                continue;
            }
        }
        cur.push(c);
        i += 1;
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    if depth == 0 && (in_single || in_double || saw_escaped_dquote) {
        let mut alt_cur = String::new();
        let (mut alt_single, mut alt_double) = (false, false);
        let push_uniq = |vec: &mut Vec<String>, s: &str| {
            let t = s.trim();
            if !t.is_empty() && !vec.iter().any(|existing| existing == t) {
                vec.push(t.to_string());
            }
        };
        for &c in &chars {
            if c == '\'' && !alt_double {
                alt_single = !alt_single;
                alt_cur.push(c);
            } else if c == '"' && !alt_single {
                alt_double = !alt_double;
                alt_cur.push(c);
            } else if !alt_single && !alt_double && matches!(c, '\n' | '\r' | ';' | '&' | '|') {
                push_uniq(&mut out, &alt_cur);
                alt_cur.clear();
            } else {
                alt_cur.push(c);
            }
        }
        push_uniq(&mut out, &alt_cur);
        if in_single || in_double || alt_single || alt_double {
            for raw_seg in cmd.split(['\n', '\r', ';', '&', '|']) {
                push_uniq(&mut out, raw_seg);
            }
        }
    }

    let mut expanded = Vec::new();
    let extend_sub = |expanded: &mut Vec<String>, inner: &str| {
        for sub in split_native_shell_segments_depth(inner, depth + 1) {
            if expanded.len() >= MAX_EXPANDED_SEGMENTS {
                break;
            }
            expanded.push(sub);
        }
    };
    for seg in out {
        if expanded.len() >= MAX_EXPANDED_SEGMENTS {
            break;
        }
        expanded.push(seg.clone());
        if depth >= 4 {
            continue;
        }
        for frag in extract_embedded_native_shell_fragments(&seg) {
            if expanded.len() >= MAX_EXPANDED_SEGMENTS {
                break;
            }
            if frag != seg {
                extend_sub(&mut expanded, &frag);
            }
        }
        let raw_toks = tokenize_native_shell_segment(&seg);
        if let Some(first) = raw_toks.first()
            && native_base_exe_name(first) == "env"
        {
            for idx in 1..raw_toks.len().saturating_sub(1) {
                if raw_toks
                    .get(idx)
                    .is_some_and(|a| a == "-S" || a == "--split-string")
                {
                    extend_sub(
                        &mut expanded,
                        &raw_toks.get(idx + 1..).unwrap_or(&[]).join(" "),
                    );
                    break;
                }
            }
        }
        let toks = strip_native_shell_wrappers(&raw_toks);
        if let Some(tok0) = toks.first() {
            let bin = native_base_exe_name(tok0);
            if bin == "eval" && toks.len() >= 2 {
                extend_sub(&mut expanded, &toks.get(1..).unwrap_or(&[]).join(" "));
            } else if toks.len() >= 2
                && matches!(
                    bin.as_str(),
                    "bash" | "sh" | "zsh" | "dash" | "pwsh" | "powershell" | "cmd"
                )
            {
                for idx in 1..toks.len() {
                    let Some(tok_i) = toks.get(idx) else { break };
                    let flag = tok_i.to_ascii_lowercase();
                    if matches!(bin.as_str(), "pwsh" | "powershell") && is_ps_encoded_flag(&flag) {
                        let payload = toks.get(idx + 1).map_or("", String::as_str);
                        if let Some(decoded) = decode_ps_encoded_command(payload) {
                            extend_sub(&mut expanded, &decoded);
                        } else if expanded.len() < MAX_EXPANDED_SEGMENTS {
                            expanded.push("__vestige_unparseable_encoded_command__".to_string());
                        }
                        break;
                    }
                    if idx + 1 < toks.len()
                        && matches!(
                            flag.as_str(),
                            "-c" | "/c" | "-command" | "-lc" | "-ic" | "-xc"
                        )
                    {
                        extend_sub(&mut expanded, &toks.get(idx + 1..).unwrap_or(&[]).join(" "));
                        break;
                    }
                }
            }
        }
    }
    expanded
}

pub(super) fn native_rm_has_recursive_and_force(toks: &[String]) -> bool {
    let (mut has_r, mut has_f) = (false, false);
    for tok in toks {
        let lower = tok.to_ascii_lowercase();
        if lower == "--recursive" {
            has_r = true;
        } else if lower == "--force" {
            has_f = true;
        } else if let Some(short) = lower
            .strip_prefix('-')
            .filter(|s| !s.starts_with('-') && !s.is_empty())
        {
            has_r |= short.contains('r');
            has_f |= short.contains('f');
        }
    }
    has_r && has_f
}

pub(super) fn native_all_delete_targets_in_temp(args_tail: &[String]) -> bool {
    let mut targets = Vec::new();
    let mut skip_next = false;
    for tok in args_tail {
        if skip_next {
            skip_next = false;
            continue;
        }
        let low = tok.to_ascii_lowercase();
        if matches!(low.as_str(), "--" | "-path" | "-literalpath") {
            continue;
        }
        if matches!(low.as_str(), "-exclude" | "-include" | "-filter") {
            skip_next = true;
            continue;
        }
        if low.starts_with('-') || (low.starts_with('/') && low.len() == 2) {
            continue;
        }
        let cleaned = tok.trim_matches(['"', '\'']);
        if !cleaned.is_empty() {
            targets.push(cleaned);
        }
    }
    !targets.is_empty() && targets.iter().all(|t| is_temp_path_arg(t))
}
