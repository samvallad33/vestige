use super::{
    HF_MIN_ENTROPY_Q16, ParsedSeg, SECRET_MIN_ENTROPY_Q16, SepOp, extract_embedded_shell_fragments,
    has_valid_pem_private_key_body, is_ident_byte, parse_shell_commands, shannon_entropy_q16,
};

/// High-confidence secret detector (`OP-009`, `FP-38`):
/// - `hf_`: non-identifier left/right boundaries, zero underscores in suffix, mixed case,
///   total length >= 30, and Q16.16 Shannon entropy >= 3.8 bits/byte (`hf_tokenizer_config_loader` never blocks!).
/// - `-----BEGIN ... PRIVATE KEY-----`: requires actual multi-line base64 key body (bare parser strings never block!).
/// - Scans ALL occurrences (`match_indices`) with boundary and entropy verification.
pub(super) fn contains_high_confidence_secret(payload: &str) -> Option<&'static str> {
    let bytes = payload.as_bytes();

    for pem_hdr in [
        concat!("-----BEGIN ", "OPENSSH PRIVATE KEY-----"),
        concat!("-----BEGIN ", "RSA PRIVATE KEY-----"),
        concat!("-----BEGIN ", "EC PRIVATE KEY-----"),
        concat!("-----BEGIN ", "PRIVATE KEY-----"),
    ] {
        for (pos, _) in payload.match_indices(pem_hdr) {
            let after = payload.get(pos + pem_hdr.len()..).unwrap_or("");
            if has_valid_pem_private_key_body(after) {
                return Some("PrivateKey");
            }
        }
    }

    // HuggingFace token (`hf_`): strict non-identifier boundaries, zero underscores in body,
    // mixed case, total length >= 30, Shannon entropy >= 3.8 bits/byte.
    for (pos, _) in payload.match_indices("hf_") {
        if pos > 0 && bytes.get(pos - 1).copied().is_some_and(is_ident_byte) {
            continue;
        }
        let suffix_start = pos + 3;
        let rest = payload.get(suffix_start..).unwrap_or("");
        let body_len = rest.bytes().take_while(u8::is_ascii_alphanumeric).count();
        let end = suffix_start + body_len;
        // Reject snake_case identifiers like `hf_tokenizer_config` or `hf_Abc123..._helper`.
        if bytes.get(end).copied().is_some_and(is_ident_byte) {
            continue;
        }
        let total_len = 3 + body_len;
        if total_len < 30 {
            continue;
        }
        let Some(body) = rest.get(..body_len) else {
            continue;
        };
        let has_upper = body.bytes().any(|b| b.is_ascii_uppercase());
        let has_lower = body.bytes().any(|b| b.is_ascii_lowercase());
        let Some(full_tok) = payload.get(pos..end) else {
            continue;
        };
        if has_upper && has_lower && shannon_entropy_q16(full_tok.as_bytes()) >= HF_MIN_ENTROPY_Q16
        {
            return Some("HuggingFaceToken");
        }
    }

    // AWS Access Key ID (`AKIA` + exact 16 `[A-Z0-9]`, excluding AWS documentation example `AKIAIOSFODNN7EXAMPLE`).
    for (pos, _) in payload.match_indices("AKIA") {
        if pos > 0 && bytes.get(pos - 1).copied().is_some_and(is_ident_byte) {
            continue;
        }
        let rest = payload.get(pos + 4..).unwrap_or("");
        let body_len = rest
            .bytes()
            .take_while(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
            .count();
        let end = pos + 4 + body_len;
        if body_len == 16
            && !bytes.get(end).copied().is_some_and(is_ident_byte)
            && let Some(full_tok) = payload.get(pos..end)
            && full_tok != "AKIAIOSFODNN7EXAMPLE"
            && shannon_entropy_q16(full_tok.as_bytes()) >= 196_608
        {
            return Some("AwsAccessKey");
        }
    }

    for (marker, kind, min_body_len) in [
        ("ghp_", "GitHubPat", 24usize),
        ("github_pat_", "GitHubPat", 24),
        ("sk-ant-", "AnthropicApiKey", 20),
        ("sk-proj-", "OpenAiApiKey", 20),
        ("xoxb-", "SlackToken", 20),
    ] {
        for (pos, _) in payload.match_indices(marker) {
            if pos > 0
                && bytes
                    .get(pos - 1)
                    .copied()
                    .is_some_and(|b| is_ident_byte(b) || b == b'-')
            {
                continue;
            }
            let suffix_start = pos + marker.len();
            let rest = payload.get(suffix_start..).unwrap_or("");
            let body_len = rest
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || matches!(*b, b'_' | b'-'))
                .count();
            if body_len < min_body_len {
                continue;
            }
            let Some(full_tok) = payload.get(pos..suffix_start + body_len) else {
                continue;
            };
            if shannon_entropy_q16(full_tok.as_bytes()) >= SECRET_MIN_ENTROPY_Q16 {
                return Some(kind);
            }
        }
    }

    // Google, Stripe, GitHub app, npm and Supabase keys, plus passwords inside web addresses.
    super::git_discipline::contains_extended_secret(payload)
}

pub(super) fn seg_is_stdin_code_interpreter(seg: &ParsedSeg) -> bool {
    match seg.exe.as_str() {
        "sh" | "bash" | "zsh" | "dash" | "ksh" | "iex" | "invoke-expression" => {
            !seg.args.iter().any(|a| matches!(a.as_str(), "-c" | "-lc"))
        }
        "python" | "python3" | "py" | "perl" | "ruby" | "node" | "pwsh" | "powershell" => {
            let non_flag_or_dash: Vec<&str> = seg
                .args
                .iter()
                .map(String::as_str)
                .filter(|a| *a == "-" || !a.starts_with('-'))
                .collect();
            let has_code_or_mod_flag = seg.args.iter().any(|a| {
                let low = a.to_ascii_lowercase();
                matches!(
                    low.as_str(),
                    "-m" | "-c" | "-e" | "--eval" | "-p" | "--print" | "-command" | "-com"
                )
            });
            if has_code_or_mod_flag {
                let is_module = seg.args.iter().any(|a| a == "-m");
                if is_module {
                    return false;
                }
                return seg.args.iter().any(|a| {
                    let low = a.to_ascii_lowercase();
                    [
                        "sys.stdin",
                        "stdin.read",
                        "readfilesync(0",
                        "exec(",
                        "eval(",
                        "compile(",
                        "invoke-expression",
                        "iex",
                    ]
                    .iter()
                    .any(|needle| low.contains(needle))
                });
            }
            non_flag_or_dash.is_empty() || non_flag_or_dash.first().copied() == Some("-")
        }
        _ => false,
    }
}

pub(super) fn seg_is_network_fetcher(seg: &ParsedSeg) -> bool {
    matches!(
        seg.exe.as_str(),
        "curl" | "wget" | "irm" | "iwr" | "invoke-webrequest" | "invoke-restmethod"
    )
}

pub(super) fn check_remote_pipe_exec_ast(segs: &[ParsedSeg]) -> bool {
    // 1. Check direct pipeline chains (`seg_0 | seg_1 | ...`): fetcher upstream piped into stdin interpreter downstream.
    let mut pipe_had_fetcher = false;
    for seg in segs {
        if pipe_had_fetcher && seg_is_stdin_code_interpreter(seg) {
            return true;
        }
        if seg.next_op == Some(SepOp::Pipe) {
            pipe_had_fetcher |= seg_is_network_fetcher(seg);
        } else {
            pipe_had_fetcher = false;
        }
    }

    // 2. Check process substitution & eval RCE (`bash <(curl ...)`, `source <(wget ...)`, `eval "$(curl ...)"`, `iex (irm ...)`).
    for seg in segs {
        if matches!(
            seg.exe.as_str(),
            "sh" | "bash" | "zsh" | "dash" | "source" | "." | "eval" | "iex" | "invoke-expression"
        ) {
            for frag in extract_embedded_shell_fragments(&seg.raw, false) {
                let inner_segs = parse_shell_commands(&frag);
                if inner_segs.iter().any(seg_is_network_fetcher) {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) fn seg_is_decode_stage(seg: &ParsedSeg) -> bool {
    match seg.exe.as_str() {
        "base64" | "base32" => seg.args.iter().any(|a| {
            matches!(a.as_str(), "-d" | "-D" | "--decode")
                || a.strip_prefix('-')
                    .filter(|s| !s.starts_with('-') && !s.is_empty())
                    .is_some_and(|s| s.contains('d') || s.contains('D'))
        }),
        "xxd" => seg.args.iter().any(|a| {
            matches!(a.as_str(), "-r" | "--revert")
                || a.strip_prefix('-')
                    .filter(|s| !s.starts_with('-') && !s.is_empty())
                    .is_some_and(|s| s.contains('r'))
        }),
        "openssl" => {
            seg.args.iter().any(|a| a == "enc")
                && seg
                    .args
                    .iter()
                    .any(|a| matches!(a.as_str(), "-d" | "-decode"))
        }
        _ => false,
    }
}

pub(super) fn check_encoded_pipe_exec_ast(segs: &[ParsedSeg]) -> bool {
    let mut pipe_had_decode = false;
    for seg in segs {
        if pipe_had_decode && seg_is_stdin_code_interpreter(seg) {
            return true;
        }
        if seg.next_op == Some(SepOp::Pipe) {
            pipe_had_decode |= seg_is_decode_stage(seg);
        } else {
            pipe_had_decode = false;
        }
    }
    false
}

fn extract_host_from_arg(raw: &str) -> Option<&str> {
    let mut trimmed = raw.trim().trim_matches(['"', '\'']);
    if let Some(rest) = trimmed
        .strip_prefix("--url=")
        .or_else(|| trimmed.strip_prefix("--URL="))
    {
        trimmed = rest.trim().trim_matches(['"', '\'']);
    }
    if trimmed.is_empty() || trimmed.starts_with('-') {
        return None;
    }
    let after_scheme = ["http://", "https://", "ftp://"].into_iter().find_map(|p| {
        trimmed
            .get(..p.len())
            .filter(|head| head.eq_ignore_ascii_case(p))
            .and_then(|_| trimmed.get(p.len()..))
    });
    let authority = if let Some(rest) = after_scheme {
        rest.split(['/', '?', '#']).next().unwrap_or(rest)
    } else {
        if trimmed.starts_with('/') || trimmed.starts_with('.') || trimmed.contains('=') {
            return None;
        }
        trimmed.split(['/', '?', '#']).next().unwrap_or(trimmed)
    };
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    if let Some(bracket_rest) = host_port.strip_prefix('[') {
        return bracket_rest.split(']').next().filter(|s| !s.is_empty());
    }
    // Unbracketed IPv6 literal has multiple colons; host:port has at most one.
    if host_port.matches(':').count() > 1 {
        return Some(host_port);
    }
    host_port.split(':').next().filter(|s| !s.is_empty())
}

pub(super) fn check_imds_metadata_access_ast(segs: &[ParsedSeg]) -> bool {
    for seg in segs {
        let is_net_client = seg_is_network_fetcher(seg)
            || matches!(
                seg.exe.as_str(),
                "nc" | "ncat"
                    | "netcat"
                    | "telnet"
                    | "socat"
                    | "http"
                    | "xh"
                    | "fetch"
                    | "lynx"
                    | "w3m"
            );
        if !is_net_client {
            continue;
        }
        for arg in &seg.args {
            if let Some(host) = extract_host_from_arg(arg)
                && vestige_hook::seccomp_fence::is_blocked_network_endpoint(host, 80)
            {
                return true;
            }
        }
    }
    false
}
