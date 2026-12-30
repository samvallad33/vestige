use super::{
    ParsedSeg, SepOp, decode_ansi_c_escape, decode_ps_encoded_command,
    extract_embedded_shell_fragments, extract_xargs_target, is_ps_encoded_flag,
    split_top_level_segments_with_ops, strip_mcp_prefix, strip_shell_wrappers,
};

pub(super) fn split_shell_segments_with_ops_depth(
    cmd: &str,
    depth: u8,
) -> Vec<(String, Option<SepOp>)> {
    const MAX_EXPANDED_SEGMENTS: usize = 256;
    let out = split_top_level_segments_with_ops(cmd);
    let (mut expanded, mut limit_exceeded) = (Vec::new(), false);
    let push_sub = |expanded: &mut Vec<(String, Option<SepOp>)>,
                    limit_exceeded: &mut bool,
                    item: (String, Option<SepOp>)| {
        if expanded.len() >= MAX_EXPANDED_SEGMENTS {
            *limit_exceeded = true;
        } else {
            expanded.push(item);
        }
    };

    for (seg, next_op) in out {
        push_sub(&mut expanded, &mut limit_exceeded, (seg.clone(), next_op));
        if limit_exceeded {
            break;
        }
        let frags = extract_embedded_shell_fragments(&seg, false);
        let raw_toks = tokenize_shell_segment(&seg);
        let toks = strip_shell_wrappers(&raw_toks);
        let is_shell_bin = |b: &str| {
            matches!(
                b,
                "bash" | "sh" | "zsh" | "dash" | "pwsh" | "powershell" | "cmd"
            )
        };
        let has_nested_exec = toks.first().is_some_and(|tok0| {
            let b = base_exe_name(tok0);
            toks.len() >= 2 && (b == "eval" || is_shell_bin(&b))
        });
        if depth >= 4 {
            if frags.iter().any(|f| f != &seg) || has_nested_exec {
                limit_exceeded = true;
                break;
            }
            continue;
        }
        for frag in frags {
            if frag != seg {
                for sub in split_shell_segments_with_ops_depth(&frag, depth + 1) {
                    push_sub(&mut expanded, &mut limit_exceeded, sub);
                }
            }
        }
        if raw_toks.first().is_some_and(|f| base_exe_name(f) == "env")
            && let Some(idx) = (1..raw_toks.len().saturating_sub(1)).find(|&k| {
                raw_toks
                    .get(k)
                    .is_some_and(|a| a == "-S" || a == "--split-string")
            })
        {
            let inner = raw_toks.get(idx + 1..).unwrap_or(&[]).join(" ");
            for sub in split_shell_segments_with_ops_depth(&inner, depth + 1) {
                push_sub(&mut expanded, &mut limit_exceeded, sub);
            }
        }
        if let Some(tok0) = toks.first() {
            let bin = base_exe_name(tok0);
            if bin == "git" && toks.len() >= 3 {
                let is_difftool = toks.iter().skip(1).any(|t| {
                    t.eq_ignore_ascii_case("difftool") || t.eq_ignore_ascii_case("mergetool")
                });
                if is_difftool {
                    for idx in 1..toks.len() {
                        let Some(tok_i) = toks.get(idx) else {
                            break;
                        };
                        let low = tok_i.to_ascii_lowercase();
                        let ext_cmd = if matches!(low.as_str(), "-x" | "--extcmd") {
                            toks.get(idx + 1).map(String::as_str)
                        } else if let Some(rest) = tok_i.strip_prefix("--extcmd=") {
                            Some(rest)
                        } else {
                            tok_i.strip_prefix("-x").filter(|r| !r.is_empty())
                        };
                        if let Some(cmd_inner) = ext_cmd.filter(|s| !s.trim().is_empty()) {
                            for sub in split_shell_segments_with_ops_depth(cmd_inner, depth + 1) {
                                push_sub(&mut expanded, &mut limit_exceeded, sub);
                            }
                        }
                    }
                }
            }
            let is_shell_var = matches!(
                tok0.trim().to_ascii_lowercase().as_str(),
                "$shell" | "${shell}" | "$comspec" | "${comspec}" | "$0"
            );
            if bin == "eval" && toks.len() >= 2 {
                let inner = toks.get(1..).unwrap_or(&[]).join(" ");
                for sub in split_shell_segments_with_ops_depth(&inner, depth + 1) {
                    push_sub(&mut expanded, &mut limit_exceeded, sub);
                }
            } else if toks.len() >= 2 && (is_shell_bin(&bin) || is_shell_var) {
                let is_posix_shell = is_shell_var
                    || matches!(bin.as_str(), "sh" | "bash" | "zsh" | "dash" | "ash" | "ksh");
                let is_ps_shell = matches!(bin.as_str(), "pwsh" | "powershell");
                let mut idx = 1usize;
                while idx < toks.len() {
                    let Some(tok_i) = toks.get(idx) else {
                        break;
                    };
                    let tok_s = tok_i.as_str();
                    let (flag_head, attached_val) = tok_s
                        .split_once([':', '='])
                        .map_or((tok_s, None), |(h, v)| (h, Some(v)));
                    let flag = flag_head.to_ascii_lowercase();
                    if is_ps_shell {
                        if matches!(
                            flag.as_str(),
                            "-executionpolicy"
                                | "-ep"
                                | "-windowstyle"
                                | "-w"
                                | "-inputformat"
                                | "-outputformat"
                                | "-workingdirectory"
                                | "-configurationname"
                                | "-settingsfile"
                        ) {
                            idx += if attached_val.is_some() { 1 } else { 2 };
                            continue;
                        }
                        if is_ps_encoded_flag(&flag) {
                            let payload = attached_val
                                .unwrap_or_else(|| toks.get(idx + 1).map_or("", String::as_str));
                            if payload.starts_with('$') {
                                push_sub(
                                    &mut expanded,
                                    &mut limit_exceeded,
                                    ("__vestige_unparseable_encoded_command__".into(), None),
                                );
                                break;
                            }
                            if let Some(decoded) = decode_ps_encoded_command(payload) {
                                for sub in split_shell_segments_with_ops_depth(&decoded, depth + 1)
                                {
                                    push_sub(&mut expanded, &mut limit_exceeded, sub);
                                }
                            } else {
                                push_sub(
                                    &mut expanded,
                                    &mut limit_exceeded,
                                    ("__vestige_unparseable_encoded_command__".into(), None),
                                );
                            }
                            break;
                        }
                    }
                    let attached_prefix_len = if is_posix_shell {
                        if flag.starts_with("-c") && flag.len() > 2 {
                            Some(2usize)
                        } else if (flag.starts_with("-lc")
                            || flag.starts_with("-ec")
                            || flag.starts_with("-ic")
                            || flag.starts_with("-xc"))
                            && flag.len() > 3
                        {
                            Some(3usize)
                        } else {
                            None
                        }
                    } else if bin == "cmd"
                        && (flag.starts_with("/c")
                            || flag.starts_with("/k")
                            || flag.starts_with("/r"))
                        && flag.len() > 2
                    {
                        Some(2usize)
                    } else {
                        None
                    };
                    if let Some(plen) = attached_prefix_len {
                        let inner_raw = tok_s.get(plen..).unwrap_or("").trim_matches(['"', '\'']);
                        if !inner_raw.is_empty() {
                            for sub in split_shell_segments_with_ops_depth(inner_raw, depth + 1) {
                                push_sub(&mut expanded, &mut limit_exceeded, sub);
                            }
                            break;
                        }
                    }
                    let is_combined_c = is_posix_shell
                        && flag.starts_with('-')
                        && !flag.starts_with("--")
                        && flag.len() > 2
                        && flag[1..].bytes().all(|b| b.is_ascii_alphabetic())
                        && flag[1..].contains('c');
                    if idx + 1 < toks.len()
                        && (matches!(
                            flag.as_str(),
                            "-c" | "/c" | "/k" | "/r" | "-command" | "-lc" | "-ic" | "-xc" | "-ec"
                        ) || is_combined_c)
                    {
                        let inner = if is_posix_shell {
                            toks.get(idx + 1).cloned().unwrap_or_default()
                        } else {
                            toks.get(idx + 1..).unwrap_or(&[]).join(" ")
                        };
                        for sub in split_shell_segments_with_ops_depth(&inner, depth + 1) {
                            push_sub(&mut expanded, &mut limit_exceeded, sub);
                        }
                        break;
                    }
                    idx += 1;
                }
            }
            if bin == "xargs" && toks.len() >= 2 {
                let target = extract_xargs_target(toks.get(1..).unwrap_or(&[]));
                if !target.is_empty() {
                    let inner = target.join(" ");
                    for sub in split_shell_segments_with_ops_depth(&inner, depth + 1) {
                        push_sub(&mut expanded, &mut limit_exceeded, sub);
                    }
                }
            }
            if bin == "find" && toks.len() >= 3 {
                let mut f_idx = 1usize;
                while let Some(tok_i) = toks.get(f_idx) {
                    if matches!(tok_i.as_str(), "-exec" | "-execdir" | "-ok" | "-okdir") {
                        let mut exec_toks: Vec<&str> = Vec::new();
                        let mut e_idx = f_idx + 1;
                        while let Some(et) = toks.get(e_idx) {
                            if matches!(et.as_str(), ";" | "\\;" | "+") {
                                break;
                            }
                            exec_toks.push(et.as_str());
                            e_idx += 1;
                        }
                        if let Some(first_exec) = exec_toks.first() {
                            let e_bin = base_exe_name(first_exec);
                            let mut unwrapped_script = false;
                            if is_shell_bin(&e_bin) {
                                for (s_idx, tok) in exec_toks.iter().enumerate().skip(1) {
                                    let fl = tok.to_ascii_lowercase();
                                    if let Some(script) = exec_toks.get(s_idx + 1)
                                        && matches!(
                                            fl.as_str(),
                                            "-c" | "/c"
                                                | "/k"
                                                | "/r"
                                                | "-command"
                                                | "-lc"
                                                | "-ic"
                                                | "-xc"
                                                | "-ec"
                                        )
                                    {
                                        for sub in
                                            split_shell_segments_with_ops_depth(script, depth + 1)
                                        {
                                            push_sub(&mut expanded, &mut limit_exceeded, sub);
                                        }
                                        unwrapped_script = true;
                                        break;
                                    }
                                }
                            }
                            if !unwrapped_script {
                                let inner = exec_toks.join(" ");
                                for sub in split_shell_segments_with_ops_depth(&inner, depth + 1) {
                                    push_sub(&mut expanded, &mut limit_exceeded, sub);
                                }
                            }
                        }
                        f_idx = e_idx + 1;
                        continue;
                    }
                    f_idx += 1;
                }
            }
        }
        if limit_exceeded {
            break;
        }
    }
    if limit_exceeded {
        expanded.push(("__vestige_segment_limit_exceeded__".into(), None));
    }
    expanded
}

pub(super) fn has_drive_prefix(s: &str) -> bool {
    s.as_bytes().first().is_some_and(u8::is_ascii_alphabetic) && s.as_bytes().get(1) == Some(&b':')
}

pub(super) fn is_powershell_tool(tool: &str) -> bool {
    matches!(
        strip_mcp_prefix(tool).to_ascii_lowercase().as_str(),
        "powershell" | "pwsh"
    )
}

pub(super) fn tokenize_shell_segment(seg: &str) -> Vec<String> {
    tokenize_shell_segment_for_dialect(seg, false)
}

pub(super) fn tokenize_shell_segment_for_dialect(seg: &str, is_ps: bool) -> Vec<String> {
    let (mut toks, mut cur) = (Vec::new(), String::new());
    let (mut in_single, mut in_double) = (false, false);
    let chars: Vec<char> = seg.chars().collect();
    let mut i = 0;
    while let Some(&c) = chars.get(i) {
        if is_ps
            && c == '`'
            && !in_single
            && let Some(&next_ch) = chars.get(i + 1)
        {
            cur.push(next_ch);
            i += 2;
            continue;
        }
        let win_path = is_ps
            || (!in_double
                && !in_single
                && (has_drive_prefix(&cur) || (cur.is_empty() && chars.get(i + 1) == Some(&'\\'))));
        if c == '\\'
            && !in_single
            && !win_path
            && let Some(&next_ch) = chars.get(i + 1)
            && (!in_double || matches!(next_ch, '"' | '\\' | '$' | '`'))
        {
            cur.push(next_ch);
            i += 2;
            continue;
        }
        if !in_single && !in_double && c == '$' && chars.get(i + 1) == Some(&'"') {
            in_double = true;
            i += 2;
            continue;
        }
        if !in_single && !in_double && c == '$' && chars.get(i + 1) == Some(&'\'') {
            let (decoded, next_i) = decode_ansi_c_escape(&chars, i + 2);
            cur.push_str(&decoded);
            i = next_i;
            continue;
        }
        if !in_single && !in_double && c == '$' {
            let ifs_len = if chars.get(i + 1..i + 6) == Some(&['{', 'I', 'F', 'S', '}']) {
                Some(6)
            } else if chars.get(i + 1..i + 4) == Some(&['I', 'F', 'S'])
                && chars
                    .get(i + 4)
                    .is_none_or(|nx| !(nx.is_ascii_alphanumeric() || *nx == '_'))
            {
                Some(4)
            } else {
                None
            };
            if let Some(skip) = ifs_len {
                if !cur.is_empty() {
                    toks.push(std::mem::take(&mut cur));
                }
                i += skip;
                continue;
            }
        }
        if c == '\'' && !in_double {
            in_single = !in_single;
        } else if c == '"' && !in_single {
            in_double = !in_double;
        } else if c.is_whitespace() && !in_single && !in_double {
            if !cur.is_empty() {
                toks.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(c);
        }
        i += 1;
    }
    if !cur.is_empty() {
        toks.push(cur);
    }
    toks
}

pub(super) fn parse_shell_commands(stripped: &str) -> Vec<ParsedSeg> {
    parse_shell_commands_for_dialect(stripped, false)
}

pub(super) fn parse_shell_commands_for_dialect(stripped: &str, is_ps: bool) -> Vec<ParsedSeg> {
    split_shell_segments_with_ops_depth(stripped, 0)
        .into_iter()
        .map(|(raw, next_op)| {
            let raw_toks = tokenize_shell_segment_for_dialect(&raw, is_ps);
            let toks = strip_shell_wrappers(&raw_toks);
            let exe = toks.first().map_or_default(|t| base_exe_name(t));
            let args = toks.get(1..).unwrap_or(&[]).to_vec();
            ParsedSeg {
                raw,
                raw_toks,
                exe,
                args,
                next_op,
            }
        })
        .collect()
}

pub(super) fn base_exe_name(tok: &str) -> String {
    let trimmed = tok.trim_matches(['"', '\'', '`']);
    let base = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(trimmed)
        .to_ascii_lowercase();
    base.strip_suffix(".exe").unwrap_or(&base).to_string()
}

pub(super) fn is_env_assignment_tok(tok: &str) -> bool {
    tok.to_ascii_lowercase().starts_with("$env:")
        || tok.split_once('=').is_some_and(|(k, _)| {
            !k.is_empty()
                && !k.starts_with('-')
                && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        })
}

pub(super) fn is_protected_git_branch(branch_raw: &str) -> bool {
    let b = branch_raw
        .trim_start_matches('+')
        .strip_prefix("refs/heads/")
        .unwrap_or_else(|| branch_raw.trim_start_matches('+'));
    matches!(b, "main" | "master" | "production")
}

pub(super) fn is_dangerous_git_config_kv(key_raw: &str, val_raw: &str) -> Option<&'static str> {
    let key = key_raw.trim().to_ascii_lowercase();
    let val = val_raw.trim().trim_matches(['"', '\'']).trim();
    if matches!(
        key.as_str(),
        "core.hookspath"
            | "core.fsmonitor"
            | "core.sshcommand"
            | "core.askpass"
            | "diff.external"
            | "credential.helper"
            | "core.editor"
            | "sequence.editor"
            | "merge.tool"
            | "diff.tool"
    ) || key.starts_with("filter.")
        || key.starts_with("fsmonitor.")
        || key.starts_with("difftool.")
        || key.starts_with("mergetool.")
    {
        return Some(
            "Git config/argument injection blocked (OP-004): overriding hook, fsmonitor, filter, editor, or external command config keys is forbidden.",
        );
    }
    if key == "core.pager"
        && !matches!(
            val.to_ascii_lowercase().as_str(),
            "" | "cat" | "less" | "more"
        )
    {
        return Some(
            "Git config/argument injection blocked (OP-004): `core.pager` only allows empty, `cat`, `less`, or `more`.",
        );
    }
    if key.starts_with("alias.") && val.starts_with('!') {
        return Some(
            "Git shell alias execution blocked (OP-004): `alias.*=!...` runs arbitrary shell commands.",
        );
    }
    None
}
