fn is_semantic_dry_run_flag(tok: &str) -> bool {
    let low = tok.to_ascii_lowercase();
    matches!(
        low.as_str(),
        "--dry-run" | "--dryrun" | "--dry_run" | "--check" | "--what-if"
    ) || low.starts_with("--dry-run=")
        || low.starts_with("--dryrun=")
        || low.starts_with("--dry_run=")
}

pub(super) fn strip_option_flags(segment: &str) -> Option<String> {
    let mut kept = Vec::new();
    for (idx, tok) in segment.split_whitespace().enumerate() {
        if idx > 0
            && tok.starts_with('-')
            && tok != "-"
            && tok != "--"
            && !is_semantic_dry_run_flag(tok)
        {
            continue;
        }
        kept.push(tok);
    }
    if kept.is_empty() {
        None
    } else {
        Some(kept.join(" "))
    }
}

fn exe_basename_lower(raw: &str) -> String {
    let norm = raw.replace('\\', "/");
    let leaf = norm
        .rsplit('/')
        .next()
        .unwrap_or(&norm)
        .to_ascii_lowercase();
    leaf.strip_suffix(".exe").unwrap_or(&leaf).to_string()
}

fn is_shell_interpreter_base(base: &str) -> bool {
    matches!(
        base,
        "sh" | "bash" | "zsh" | "dash" | "ksh" | "ash" | "pwsh" | "powershell" | "cmd"
    )
}

fn flag_requests_shell_script(base: &str, flag: &str) -> bool {
    let low = flag.to_ascii_lowercase();
    if matches!(base, "pwsh" | "powershell") {
        return matches!(
            low.as_str(),
            "-c" | "-command" | "/c" | "-encodedcommand" | "-enc" | "-ec" | "-e"
        );
    }
    if base == "cmd" {
        return matches!(low.as_str(), "/c" | "/k" | "/r");
    }
    if low == "-c" {
        return true;
    }
    low.starts_with('-')
        && !low.starts_with("--")
        && low.len() > 1
        && low[1..].bytes().all(|b| b.is_ascii_alphabetic())
        && low[1..].contains('c')
}

/// Unwraps leading `env` / `command` / `exec` / `nice` / `nohup` / `timeout` argv elements
/// and returns `Some(script_arg)` ONLY when the target program is an actual shell interpreter
/// invoked with a `-c` / `-Command` / `/c` script string.
pub(super) fn extract_shell_interpreter_script<'a>(
    program: &'a str,
    argv: &'a [String],
) -> Option<&'a str> {
    let head_prog = if argv.is_empty() {
        program
    } else {
        let b_prog = exe_basename_lower(program);
        if is_shell_interpreter_base(&b_prog)
            || matches!(
                b_prog.as_str(),
                "env" | "nice" | "nohup" | "timeout" | "command" | "exec"
            )
        {
            program
        } else {
            argv.first().map_or(program, String::as_str)
        }
    };

    let mut cur_base = exe_basename_lower(head_prog);
    let mut idx = 1_usize;
    while idx <= argv.len() {
        if matches!(
            cur_base.as_str(),
            "env" | "command" | "exec" | "nohup" | "nice"
        ) {
            while let Some(arg) = argv.get(idx) {
                if arg == "--" {
                    idx += 1;
                    break;
                }
                if cur_base == "env" && arg.contains('=') && !arg.starts_with('-') {
                    idx += 1;
                    continue;
                }
                if !arg.starts_with('-') || arg == "-" {
                    break;
                }
                if cur_base == "env"
                    && let Some(split_spec) = arg.strip_prefix("--split-string=")
                {
                    return Some(split_spec);
                }
                if cur_base == "env" && matches!(arg.as_str(), "-S" | "--split-string") {
                    return argv.get(idx + 1).map(String::as_str);
                }
                if (cur_base == "env"
                    && matches!(arg.as_str(), "-C" | "-u" | "--chdir" | "--unset"))
                    || (cur_base == "nice" && arg == "-n")
                {
                    idx += 2;
                } else {
                    idx += 1;
                }
            }
            let next_prog = argv.get(idx)?;
            cur_base = exe_basename_lower(next_prog);
            idx += 1;
            continue;
        }
        if cur_base == "timeout" {
            while let Some(arg) = argv.get(idx) {
                if !arg.starts_with('-') {
                    idx += 1; // consume duration
                    break;
                }
                idx += if matches!(arg.as_str(), "-k" | "-s" | "--kill-after" | "--signal") {
                    2
                } else {
                    1
                };
            }
            let next_prog = argv.get(idx)?;
            cur_base = exe_basename_lower(next_prog);
            idx += 1;
            continue;
        }
        break;
    }

    if !is_shell_interpreter_base(&cur_base) {
        return None;
    }
    while let Some(arg) = argv.get(idx) {
        if arg == "--" || (!arg.starts_with('-') && !arg.starts_with('/')) {
            break;
        }
        let low = arg.to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "-o" | "+o" | "-O" | "--rcfile" | "--init-file"
        ) || (matches!(cur_base.as_str(), "pwsh" | "powershell")
            && matches!(
                low.as_str(),
                "-executionpolicy"
                    | "-ep"
                    | "-windowstyle"
                    | "-w"
                    | "-inputformat"
                    | "-outputformat"
                    | "-workingdirectory"
                    | "-configurationname"
                    | "-settingsfile"
            ))
        {
            idx += 2;
            continue;
        }
        let attached_len = if matches!(cur_base.as_str(), "cmd") {
            ((low.starts_with("/c") || low.starts_with("/k") || low.starts_with("/r"))
                && arg.len() > 2)
                .then_some(2usize)
        } else if !matches!(cur_base.as_str(), "pwsh" | "powershell") {
            if low.starts_with("-c") && arg.len() > 2 {
                Some(2usize)
            } else if (low.starts_with("-lc")
                || low.starts_with("-ec")
                || low.starts_with("-ic")
                || low.starts_with("-xc"))
                && arg.len() > 3
            {
                Some(3usize)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(plen) = attached_len
            && let Some(rest) = arg.get(plen..)
        {
            return Some(rest.trim_matches(['"', '\'']));
        }
        if flag_requests_shell_script(&cur_base, arg) {
            return argv.get(idx + 1).map(String::as_str);
        }
        idx += 1;
    }
    None
}

pub(super) fn direct_exec_canonical_line(program: &str, argv: &[String]) -> String {
    let head_raw = if program.is_empty() {
        argv.first().map_or("", String::as_str)
    } else {
        program
    };
    let head_norm = head_raw.replace('\\', "/");
    let head = if head_norm.starts_with("./") || head_norm.starts_with("../") {
        head_norm
    } else {
        exe_basename_lower(head_raw)
    };
    let mut parts = vec![head];
    for arg in argv.iter().skip(1) {
        parts.push(arg.clone());
    }
    parts.join(" ")
}

pub(super) fn direct_exec_stripped_flags_line(program: &str, argv: &[String]) -> String {
    let head_raw = if program.is_empty() {
        argv.first().map_or("", String::as_str)
    } else {
        program
    };
    let head_norm = head_raw.replace('\\', "/");
    let head = if head_norm.starts_with("./") || head_norm.starts_with("../") {
        head_norm
    } else {
        exe_basename_lower(head_raw)
    };
    let mut parts = vec![head];
    for arg in argv.iter().skip(1) {
        if arg.starts_with('-') && arg != "-" && arg != "--" && !is_semantic_dry_run_flag(arg) {
            continue;
        }
        parts.push(arg.clone());
    }
    parts.join(" ")
}

pub(super) fn direct_word_digest(line: &str) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"vestige:slotted-egraph:v1");
    hasher.update(line.as_bytes());
    *hasher.finalize().as_bytes()
}
