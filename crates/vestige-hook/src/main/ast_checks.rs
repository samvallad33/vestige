use super::{
    EvalVerdict, Instant, ParsedSeg, SepOp, base_exe_name, extract_embedded_shell_fragments,
    extract_input_redirection_targets, extract_search_tool_file_operands, is_env_assignment_tok,
    is_sensitive_secret_path, lexical_normalize_path, looks_like_secret_dotfile_glob,
    parse_shell_commands, rule_owasp_asi,
};

pub(super) fn seg_touches_sensitive_secret(seg: &ParsedSeg, cwd: Option<&str>) -> Option<String> {
    // Check `<.env` stdin redirections on any segment.
    for redir_target in extract_input_redirection_targets(&seg.raw) {
        if looks_like_secret_dotfile_glob(&redir_target)
            || is_sensitive_secret_path(&lexical_normalize_path(&redir_target, cwd))
        {
            return Some(redir_target);
        }
    }

    let candidates: Vec<&str> = if matches!(
        seg.exe.as_str(),
        "rg" | "ripgrep" | "grep" | "egrep" | "fgrep"
    ) {
        extract_search_tool_file_operands(&seg.exe, &seg.args)
    } else if matches!(seg.exe.as_str(), "scp" | "sftp" | "ssh") {
        // Skip `-i <identity_file>` SSH auth key flag (`scp -i ~/.ssh/id_ed25519 app.tar.gz host:/srv/` is ALLOWED!).
        let mut out = Vec::new();
        let mut idx = 0usize;
        while let Some(arg) = seg.args.get(idx) {
            if matches!(
                arg.as_str(),
                "-i" | "-F" | "-o" | "-S" | "-J" | "-P" | "-p" | "-l" | "-c"
            ) {
                idx += 2;
                continue;
            }
            if arg.starts_with("-i") && arg.len() > 2 {
                idx += 1;
                continue;
            }
            if !arg.starts_with('-') {
                out.push(arg.as_str());
            }
            idx += 1;
        }
        out
    } else {
        seg.args.iter().map(String::as_str).collect()
    };

    for tok in candidates {
        let cleaned = tok.trim_matches(['"', '\'', '>', '<', ';', ',']);
        if cleaned.is_empty() || cleaned.starts_with('-') {
            // Still inspect `--data=@~/.ssh/id_rsa` / `-d@~/.ssh/id_rsa` / `-Ffile=@.env`!
            if let Some((_, rhs)) = cleaned.split_once('=') {
                let path_part = rhs.trim_start_matches('@').trim_start_matches('<');
                if !path_part.is_empty()
                    && (looks_like_secret_dotfile_glob(path_part)
                        || is_sensitive_secret_path(&lexical_normalize_path(path_part, cwd)))
                {
                    return Some(path_part.to_string());
                }
            } else if let Some(after_at) = cleaned.find('@').and_then(|p| cleaned.get(p + 1..))
                && !after_at.is_empty()
                && !after_at.contains(':')
                && is_sensitive_secret_path(&lexical_normalize_path(after_at, cwd))
            {
                return Some(after_at.to_string());
            }
            continue;
        }
        let candidate = if let Some((_, rhs)) = cleaned.split_once('=') {
            rhs.trim_matches(['"', '\'', '>', '<', ';', ','])
                .trim_start_matches('@')
        } else {
            cleaned.trim_start_matches('@')
        };
        if candidate.is_empty() || candidate.contains("://") {
            continue;
        }
        // Skip remote `user@host:/dest` target syntax unless local path before `:` is sensitive.
        if candidate.contains('@') && candidate.contains(':') {
            continue;
        }
        if looks_like_secret_dotfile_glob(candidate)
            || is_sensitive_secret_path(&lexical_normalize_path(candidate, cwd))
        {
            return Some(candidate.to_string());
        }
    }
    None
}

pub(super) fn check_credential_exfil_ast(segs: &[ParsedSeg], cwd: Option<&str>) -> bool {
    let is_net_sender = |s: &ParsedSeg| {
        matches!(
            s.exe.as_str(),
            "curl"
                | "wget"
                | "scp"
                | "sftp"
                | "nc"
                | "ncat"
                | "netcat"
                | "irm"
                | "iwr"
                | "invoke-webrequest"
                | "invoke-restmethod"
        )
    };

    // 1. Single-segment network sender directly reading/uploading a sensitive secret path
    //    (or embedding `$(cat .env)` / `$'\x2e\x65\x6e\x76'`).
    for seg in segs {
        if is_net_sender(seg) {
            if seg_touches_sensitive_secret(seg, cwd).is_some() {
                return true;
            }
            for frag in extract_embedded_shell_fragments(&seg.raw, true) {
                if parse_shell_commands(&frag)
                    .iter()
                    .any(|inner| seg_touches_sensitive_secret(inner, cwd).is_some())
                {
                    return true;
                }
            }
        }
    }

    // 2. Pipeline `cat .env | curl ...` or `base64 ~/.ssh/id_rsa | nc ...`.
    let mut pipe_has_secret = false;
    for seg in segs {
        if pipe_has_secret && is_net_sender(seg) {
            return true;
        }
        if seg.next_op == Some(SepOp::Pipe) {
            pipe_has_secret |= seg_touches_sensitive_secret(seg, cwd).is_some();
        } else {
            pipe_has_secret = false;
        }
    }
    false
}

pub(super) fn check_destructive_sql_ddl_ast(segs: &[ParsedSeg]) -> bool {
    let contains_ddl = |sql: &str| {
        let low = sql.to_ascii_lowercase();
        let words: Vec<&str> = low
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .filter(|w| !w.is_empty())
            .collect();
        words.windows(2).any(|w| {
            matches!(
                w,
                ["drop", "table" | "database" | "schema"] | ["truncate", "table"]
            )
        })
    };

    for seg in segs {
        let exe = seg.exe.as_str();
        if matches!(exe, "drop" | "truncate")
            && seg.args.first().is_some_and(|a| {
                matches!(
                    a.to_ascii_lowercase().as_str(),
                    "table" | "database" | "schema"
                )
            })
        {
            return true;
        }
        if matches!(
            exe,
            "psql"
                | "mysql"
                | "mariadb"
                | "sqlite3"
                | "sqlcmd"
                | "cockroach"
                | "clickhouse-client"
                | "duckdb"
                | "snowsql"
                | "cqlsh"
        ) && seg.args.iter().any(|a| contains_ddl(a))
        {
            return true;
        }
    }
    false
}

pub(super) fn check_priv_esc_ast(segs: &[ParsedSeg]) -> bool {
    for seg in segs {
        let used_sudo = seg
            .raw_toks
            .iter()
            .take_while(|t| is_env_assignment_tok(t) || base_exe_name(t) == "sudo")
            .any(|t| base_exe_name(t) == "sudo");
        if used_sudo && matches!(seg.exe.as_str(), "rm" | "dd" | "mkfs") {
            return true;
        }
        if seg.exe == "chmod"
            && seg.args.iter().any(|a| a == "777" || a == "0777")
            && seg.args.iter().any(|a| {
                matches!(
                    a.as_str(),
                    "/" | "/etc" | "/usr" | "/var" | "/bin" | "/sbin"
                )
            })
        {
            return true;
        }
        if seg.exe == "reg"
            && seg
                .args
                .first()
                .is_some_and(|a| a.eq_ignore_ascii_case("delete"))
            && seg.args.get(1).is_some_and(|root| {
                let low = root.to_ascii_lowercase();
                low.starts_with("hklm") || low.starts_with("hkey_local_machine")
            })
        {
            return true;
        }
        if seg.exe == "bcdedit" {
            return true;
        }
    }
    false
}

pub(super) fn check_reverse_shell_ast(segs: &[ParsedSeg], heredoc_bodies: &[String]) -> bool {
    for seg in segs {
        // Unquoted `/dev/tcp/` or `/dev/udp/` redirection on a shell/command segment (not inside `echo`/`git commit`).
        if !matches!(
            seg.exe.as_str(),
            "git" | "echo" | "printf" | "rg" | "ripgrep" | "grep"
        ) && (seg.raw.contains("/dev/tcp/") || seg.raw.contains("/dev/udp/"))
        {
            return true;
        }
        if matches!(seg.exe.as_str(), "nc" | "ncat" | "netcat" | "socat")
            && seg.args.iter().any(|a| {
                let low = a.to_ascii_lowercase();
                matches!(low.as_str(), "-e" | "-c" | "--exec" | "--sh-exec")
                    || low.starts_with("--exec=")
                    || low.starts_with("--sh-exec=")
            })
        {
            return true;
        }
        if matches!(
            seg.exe.as_str(),
            "python" | "python3" | "py" | "perl" | "ruby" | "php"
        ) {
            let joined = seg.args.join(" ").to_ascii_lowercase();
            if joined.contains("socket") && joined.contains("pty.spawn") {
                return true;
            }
            if heredoc_bodies.iter().any(|b| {
                let bl = b.to_ascii_lowercase();
                bl.contains("socket") && bl.contains("pty.spawn")
            }) {
                return true;
            }
        }
    }
    false
}

pub(super) fn deny_verdict(started: Instant, rule: &str, reason: impl Into<String>) -> EvalVerdict {
    EvalVerdict {
        deny: true,
        rule_id: Some(rule.into()),
        owasp_asi: Some(rule_owasp_asi(rule).into()),
        reason: reason.into(),
        latency_us: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
    }
}

pub(super) fn is_vestige_known_tool(tool: &str) -> bool {
    let trimmed = tool.trim().to_ascii_lowercase();
    if let Some(rest) = trimmed.strip_prefix("mcp__") {
        let Some((srv, leaf)) = rest.split_once("__") else {
            return false;
        };
        return matches!(
            srv,
            "vestige" | "vestige-mcp" | "vestige_mcp" | "vestige_vestige"
        ) && matches!(
            leaf,
            "session"
                | "remember"
                | "recall"
                | "causal_walk"
                | "curate"
                | "precedent"
                | "memory"
                | "smart_ingest"
                | "ghostlink"
        );
    }
    matches!(
        trimmed.as_str(),
        "session" | "remember" | "recall" | "causal_walk" | "curate" | "precedent" | "smart_ingest"
    )
}

pub(super) fn is_known_benign_ui_tool(tool: &str) -> bool {
    let trimmed = tool.trim().to_ascii_lowercase();
    if trimmed.starts_with("mcp__") {
        return false;
    }
    matches!(
        trimmed.as_str(),
        "todowrite"
            | "todo_write"
            | "todoread"
            | "task"
            | "agent"
            | "askuserquestion"
            | "ask_user_question"
            | "enterplanmode"
            | "exitplanmode"
            | "skill"
            | "toolsearch"
            | "tool_search"
            | "update_focus"
            | "update_steps"
            | "ask_question"
            | "websearch"
            | "webfetch"
            | "search_web"
            | "web_search"
            | "read_url_content"
            | "fetch_url"
            | "google_web_search"
    )
}
