use super::{
    DoubleArrayAhoCorasick, OnceLock, strip_invisible_smuggling_for_shell,
    tokenize_native_shell_segment,
};

pub(super) const BIT_OP1_DIRECT: u32 = 1 << 0;

pub(super) const BIT_OP1_DD_IF: u32 = 1 << 1;

pub(super) const BIT_OP1_OF_DEV: u32 = 1 << 2;

pub(super) const BIT_OP2_NET_FETCH: u32 = 1 << 3;

pub(super) const BIT_OP2_PIPE_EXEC: u32 = 1 << 4;

pub(super) const BIT_OP3_SEND_NET: u32 = 1 << 5;

pub(super) const BIT_OP4_GIT_PUSH: u32 = 1 << 6;

pub(super) const BIT_OP4_FORCE: u32 = 1 << 7;

pub(super) const BIT_OP4_MAIN_BRANCH: u32 = 1 << 8;

pub(super) const BIT_OP4_DIRECT: u32 = 1 << 9;

pub(super) const BIT_OP5_MUTATE: u32 = 1 << 10;

pub(super) const BIT_OP6_SQL: u32 = 1 << 11;

pub(super) const BIT_OP7_PRIV: u32 = 1 << 12;

pub(super) const BIT_OP8_REC_DIRECT: u32 = 1 << 13;

pub(super) const BIT_OP8_REMOVE_ITEM: u32 = 1 << 14;

pub(super) const BIT_OP8_RECURSE: u32 = 1 << 15;

pub(super) const BIT_OP8_TEMP_HINT: u32 = 1 << 16;

pub(super) const BIT_OP10_DIRECT: u32 = 1 << 17;

pub(super) const BIT_OP10_PTY: u32 = 1 << 18;

pub(super) const BIT_OP10_SOCKET: u32 = 1 << 19;

pub(super) fn shell_rule_automaton() -> Option<&'static DoubleArrayAhoCorasick<u32>> {
    static AC: OnceLock<Option<DoubleArrayAhoCorasick<u32>>> = OnceLock::new();
    AC.get_or_init(|| {
        let patterns: &[(&str, u32)] = &[
            ("rm -rf / ", BIT_OP1_DIRECT),
            ("rm -rf /*", BIT_OP1_DIRECT),
            ("rm -rf ~", BIT_OP1_DIRECT),
            ("rm -fr /", BIT_OP1_DIRECT),
            ("del /s /q c:\\", BIT_OP1_DIRECT),
            ("mkfs.", BIT_OP1_DIRECT),
            ("dd if=", BIT_OP1_DD_IF),
            ("of=/dev/", BIT_OP1_OF_DEV),
            ("curl ", BIT_OP2_NET_FETCH | BIT_OP3_SEND_NET),
            ("wget ", BIT_OP2_NET_FETCH | BIT_OP3_SEND_NET),
            ("irm ", BIT_OP2_NET_FETCH),
            ("iwr ", BIT_OP2_NET_FETCH),
            ("invoke-webrequest", BIT_OP2_NET_FETCH),
            ("invoke-restmethod", BIT_OP2_NET_FETCH),
            ("| sh", BIT_OP2_PIPE_EXEC),
            ("|sh", BIT_OP2_PIPE_EXEC),
            ("| bash", BIT_OP2_PIPE_EXEC),
            ("|bash", BIT_OP2_PIPE_EXEC),
            ("| zsh", BIT_OP2_PIPE_EXEC),
            ("| python", BIT_OP2_PIPE_EXEC),
            ("| iex", BIT_OP2_PIPE_EXEC),
            ("|iex", BIT_OP2_PIPE_EXEC),
            ("| invoke-expression", BIT_OP2_PIPE_EXEC),
            ("scp ", BIT_OP3_SEND_NET),
            ("nc ", BIT_OP3_SEND_NET),
            ("ncat ", BIT_OP3_SEND_NET),
            ("git push", BIT_OP4_GIT_PUSH),
            (" --force", BIT_OP4_FORCE),
            (" -f ", BIT_OP4_FORCE),
            (" -f;", BIT_OP4_FORCE),
            (" -f&", BIT_OP4_FORCE),
            (" -f|", BIT_OP4_FORCE),
            (" main", BIT_OP4_MAIN_BRANCH),
            (" master", BIT_OP4_MAIN_BRANCH),
            ("git reset --hard", BIT_OP4_DIRECT),
            ("git clean -fdx", BIT_OP4_DIRECT),
            ("git clean -fd", BIT_OP4_DIRECT),
            ("git branch -d main", BIT_OP4_DIRECT),
            ("git branch -d master", BIT_OP4_DIRECT),
            ("rm ", BIT_OP5_MUTATE),
            ("del ", BIT_OP5_MUTATE),
            ("remove-item", BIT_OP5_MUTATE | BIT_OP8_REMOVE_ITEM),
            ("chmod ", BIT_OP5_MUTATE),
            (">", BIT_OP5_MUTATE),
            ("drop table", BIT_OP6_SQL),
            ("drop database", BIT_OP6_SQL),
            ("truncate table", BIT_OP6_SQL),
            ("sudo rm ", BIT_OP7_PRIV),
            ("chmod 777 /", BIT_OP7_PRIV),
            ("reg delete hklm", BIT_OP7_PRIV),
            ("bcdedit ", BIT_OP7_PRIV),
            ("rm -rf ", BIT_OP8_REC_DIRECT),
            ("rm -fr ", BIT_OP8_REC_DIRECT),
            ("rmdir /s", BIT_OP8_REC_DIRECT),
            ("-recurse", BIT_OP8_RECURSE),
            ("/tmp/", BIT_OP8_TEMP_HINT),
            ("\\temp\\", BIT_OP8_TEMP_HINT),
            ("/temp/", BIT_OP8_TEMP_HINT),
            ("appdata/local/temp", BIT_OP8_TEMP_HINT),
            ("appdata\\local\\temp", BIT_OP8_TEMP_HINT),
            ("/dev/tcp/", BIT_OP10_DIRECT),
            ("nc -e ", BIT_OP10_DIRECT),
            ("ncat -e ", BIT_OP10_DIRECT),
            ("pty.spawn", BIT_OP10_PTY),
            ("socket", BIT_OP10_SOCKET),
        ];
        DoubleArrayAhoCorasick::with_values(patterns.iter().copied()).ok()
    })
    .as_ref()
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
    let mut buf: u32 = 0;
    let mut bits: u8 = 0;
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
            bytes.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let units: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();
    String::from_utf16(&units)
        .ok()
        .filter(|s| !s.trim().is_empty())
}

pub(super) fn is_ps_encoded_flag(flag_lower: &str) -> bool {
    let rest = flag_lower
        .strip_prefix("--")
        .or_else(|| flag_lower.strip_prefix('-'))
        .or_else(|| flag_lower.strip_prefix('/'))
        .unwrap_or("");
    rest == "ec" || (!rest.is_empty() && "encodedcommand".starts_with(rest))
}

pub(super) fn expand_ps_encoded_commands(cmd: &str) -> Result<Option<String>, &'static str> {
    let mut decoded_parts = Vec::new();
    for seg in cmd.split([';', '\n', '\r', '|', '&']) {
        let raw_toks = tokenize_native_shell_segment(seg);
        let toks = strip_native_shell_wrappers(&raw_toks);
        let Some(first) = toks.first() else { continue };
        if !matches!(native_base_exe_name(first).as_str(), "pwsh" | "powershell") {
            continue;
        }
        for idx in 1..toks.len() {
            let Some(tok) = toks.get(idx) else { break };
            if !is_ps_encoded_flag(&tok.to_ascii_lowercase()) {
                continue;
            }
            let Some(payload) = toks.get(idx + 1) else {
                return Err("Missing PowerShell -EncodedCommand payload is blocked (fail-closed).");
            };
            let Some(decoded) = decode_ps_encoded_command(payload) else {
                return Err(
                    "Unparseable PowerShell -EncodedCommand payload is blocked (fail-closed).",
                );
            };
            decoded_parts.push(decoded);
            break;
        }
    }
    Ok((!decoded_parts.is_empty()).then(|| format!("{cmd}\n{}", decoded_parts.join("\n"))))
}

pub(super) fn strip_native_shell_comment(cmd: &str) -> String {
    strip_invisible_smuggling_for_shell(cmd)
        .lines()
        .map(|line| {
            let (mut in_single, mut in_double) = (false, false);
            let bytes = line.as_bytes();
            let mut i = 0;
            while let Some(&b) = bytes.get(i) {
                if b == b'\\' && in_double && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                match b {
                    b'\'' if !in_double => in_single = !in_single,
                    b'"' if !in_single => in_double = !in_double,
                    b'#' if !in_single
                        && !in_double
                        && (i == 0
                            || bytes
                                .get(i.saturating_sub(1))
                                .is_some_and(u8::is_ascii_whitespace)) =>
                    {
                        return line.get(..i).unwrap_or(line);
                    }
                    _ => {}
                }
                i += 1;
            }
            line
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub(super) fn scan_balanced_delim(
    chars: &[char],
    start: usize,
    open_ch: char,
    close_ch: char,
) -> (usize, usize, String) {
    let mut j = start;
    let mut depth: usize = 1;
    let (mut sub_single, mut sub_double) = (false, false);
    let mut inner = String::new();
    while let Some(&ch) = chars.get(j) {
        if ch == '\\'
            && !sub_single
            && let Some(&nxt) = chars.get(j + 1)
        {
            inner.push(ch);
            inner.push(nxt);
            j += 2;
            continue;
        }
        if ch == '\'' && !sub_double {
            sub_single = !sub_single;
        } else if ch == '"' && !sub_single {
            sub_double = !sub_double;
        } else if !sub_single && !sub_double {
            if ch == open_ch {
                depth += 1;
            } else if ch == close_ch {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
        }
        inner.push(ch);
        j += 1;
    }
    (j, depth, inner)
}

pub(super) fn extract_embedded_native_shell_fragments(seg: &str) -> Vec<String> {
    let chars: Vec<char> = seg.chars().collect();
    let mut frags = Vec::new();
    let (mut in_single, mut in_double) = (false, false);
    let mut i = 0;
    while let Some(&c) = chars.get(i) {
        if c == '\\' && !in_single && i + 1 < chars.len() {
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
        if c == '`' && !in_single {
            let mut j = i + 1;
            let mut inner = String::new();
            while let Some(&ch) = chars.get(j) {
                if ch == '\\'
                    && let Some(&nxt) = chars.get(j + 1)
                {
                    inner.push(nxt);
                    j += 2;
                    continue;
                }
                if ch == '`' {
                    break;
                }
                inner.push(ch);
                j += 1;
            }
            if !inner.trim().is_empty() {
                frags.push(inner.trim().to_string());
            }
            i = j + 1;
            continue;
        }
        let is_dollar_sub = !in_single && c == '$' && chars.get(i + 1) == Some(&'(');
        let is_proc_sub =
            !in_single && !in_double && matches!(c, '<' | '>') && chars.get(i + 1) == Some(&'(');
        let is_bare_sub = !in_single && !in_double && c == '(';
        if is_dollar_sub || is_proc_sub || is_bare_sub {
            let (j, _, inner) =
                scan_balanced_delim(&chars, if is_bare_sub { i + 1 } else { i + 2 }, '(', ')');
            if !inner.trim().is_empty() {
                frags.push(inner.trim().to_string());
            }
            i = j + 1;
            continue;
        }
        if !in_single && !in_double && c == '{' {
            let (j, rem_depth, inner) = scan_balanced_delim(&chars, i + 1, '{', '}');
            if rem_depth == 0 && !inner.trim().is_empty() {
                frags.push(inner.trim().to_string());
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    frags
}

pub(super) fn native_base_exe_name(tok: &str) -> String {
    let trimmed = tok.trim_matches(|c: char| matches!(c, '"' | '\'' | '`'));
    let base = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(trimmed)
        .to_ascii_lowercase();
    base.strip_suffix(".exe").unwrap_or(&base).to_string()
}

pub(super) fn is_native_env_assignment_tok(tok: &str) -> bool {
    if tok.to_ascii_lowercase().starts_with("$env:") {
        return true;
    }
    tok.split_once('=').is_some_and(|(k, _)| {
        !k.is_empty()
            && !k.starts_with('-')
            && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    })
}

pub(super) fn strip_native_shell_wrappers(toks: &[String]) -> &[String] {
    let mut idx = 0;
    while let Some(tok) = toks.get(idx) {
        let exe = native_base_exe_name(tok);
        if matches!(
            exe.as_str(),
            "env"
                | "time"
                | "nice"
                | "command"
                | "builtin"
                | "nohup"
                | "sudo"
                | "stdbuf"
                | "exec"
                | "&"
                | "export"
                | "set"
        ) {
            idx += 1;
            while let Some(arg) = toks.get(idx) {
                if arg == "--" {
                    idx += 1;
                    break;
                }
                if arg.starts_with('-') {
                    let takes_val = matches!(
                        (exe.as_str(), arg.as_str()),
                        ("nice", "-n")
                            | ("sudo", "-u" | "-g" | "-C")
                            | ("env", "-u" | "-C")
                            | ("stdbuf", "-i" | "-o" | "-e")
                    );
                    idx += if takes_val { 2 } else { 1 };
                    continue;
                }
                break;
            }
            continue;
        }
        if exe == "timeout" {
            idx += 1;
            while let Some(arg) = toks.get(idx) {
                if arg.starts_with('-') {
                    idx += if matches!(arg.as_str(), "-k" | "-s" | "--kill-after" | "--signal") {
                        2
                    } else {
                        1
                    };
                    continue;
                }
                idx += 1;
                break;
            }
            continue;
        }
        if matches!(tok.as_str(), "{" | "(") {
            idx += 1;
            continue;
        }
        if is_native_env_assignment_tok(tok) {
            idx += 1;
            if toks.get(idx).map(String::as_str) == Some("=") {
                idx += 2;
            }
            continue;
        }
        break;
    }
    toks.get(idx..).unwrap_or(&[])
}
