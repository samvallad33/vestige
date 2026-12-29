use super::{HANG_TIMEOUT_SECS, LOOP_CAP_MARKERS, ParsedSeg, unwrap_js_package_runner};

pub(super) fn is_unbounded_loop_header(code: &str, ext: &str) -> bool {
    let compact: String = code.chars().filter(|c| !c.is_whitespace()).collect();
    match ext {
        "py" => compact.starts_with("whileTrue:") || compact.starts_with("while1:"),
        "rs" => compact.contains("loop{"),
        "sh" => {
            let low = code.to_ascii_lowercase();
            let tokens: Vec<&str> = low
                .split([';', ' ', '\t'])
                .filter(|s| !s.is_empty())
                .collect();
            tokens.starts_with(&["while", "true", "do"])
        }
        "go" => compact == "for{" || compact.starts_with("for{"),
        _ => compact.contains("while(true)") || compact.contains("for(;;)"),
    }
}

pub(super) fn extract_loop_body(
    lines: &[&str],
    start: usize,
    ext: &str,
    strip_fn: fn(&str) -> &str,
) -> String {
    let mut body = String::new();
    let end = (start + 200).min(lines.len());
    if ext == "py" {
        let base_indent = lines
            .get(start)
            .map_or(0, |l| l.len() - l.trim_start().len());
        for line in lines.get(start + 1..end).unwrap_or(&[]) {
            if line.trim().is_empty() {
                continue;
            }
            if line.len() - line.trim_start().len() <= base_indent {
                break;
            }
            body.push_str(line.split('#').next().unwrap_or(line));
            body.push('\n');
        }
    } else if ext == "sh" {
        let mut depth = 1isize;
        for line in lines.get(start + 1..end).unwrap_or(&[]) {
            let code = line.split('#').next().unwrap_or(line);
            for tok in code.split([';', ' ', '\t']) {
                if tok == "do" {
                    depth += 1;
                } else if tok == "done" {
                    depth -= 1;
                }
            }
            if depth <= 0 {
                break;
            }
            body.push_str(code);
            body.push('\n');
        }
    } else {
        let mut depth = 0isize;
        let mut opened = false;
        for line in lines.get(start..end).unwrap_or(&[]) {
            let code = strip_fn(line);
            for ch in code.chars() {
                if ch == '{' {
                    depth += 1;
                    opened = true;
                } else if ch == '}' {
                    depth -= 1;
                }
            }
            body.push_str(code);
            body.push('\n');
            if opened && depth <= 0 {
                break;
            }
        }
    }
    body
}

pub(super) fn body_has_cap_marker(body_low: &str) -> bool {
    if LOOP_CAP_MARKERS.iter().any(|m| body_low.contains(m)) {
        return true;
    }
    let has_cmp = |s: &str| {
        s.contains(">=")
            || s.contains("<=")
            || s.contains("==")
            || s.contains("!=")
            || s.contains('>')
            || s.contains('<')
    };
    let lines: Vec<&str> = body_low.lines().collect();
    lines.iter().enumerate().any(|(i, l)| {
        l.contains("break")
            && (has_cmp(l)
                || i.checked_sub(1)
                    .and_then(|p| lines.get(p))
                    .is_some_and(|p| has_cmp(p)))
    })
}

pub(super) fn has_short_flag(args: &[String], ch: char) -> bool {
    args.iter().any(|a| {
        a.strip_prefix('-')
            .filter(|s| !s.is_empty() && !s.starts_with('-'))
            .is_some_and(|s| s.chars().all(|c| c.is_ascii_alphabetic()) && s.contains(ch))
    })
}

pub(super) fn parse_sleep_secs(args: &[String]) -> Option<f64> {
    let mut total = 0.0_f64;
    let mut parsed_any = false;
    for arg in args {
        if arg.starts_with('-') {
            continue;
        }
        if matches!(arg.to_ascii_lowercase().as_str(), "infinity" | "inf") {
            return Some(f64::INFINITY);
        }
        let (num_str, mult) = match arg.chars().last() {
            Some('s') => (arg.get(..arg.len() - 1).unwrap_or(arg), 1.0),
            Some('m') => (arg.get(..arg.len() - 1).unwrap_or(arg), 60.0),
            Some('h') => (arg.get(..arg.len() - 1).unwrap_or(arg), 3_600.0),
            Some('d') => (arg.get(..arg.len() - 1).unwrap_or(arg), 86_400.0),
            _ => (arg.as_str(), 1.0),
        };
        if let Ok(v) = num_str.parse::<f64>() {
            total += v * mult;
            parsed_any = true;
        }
    }
    parsed_any.then_some(total)
}

pub(super) fn check_hang_cmd(seg: &ParsedSeg) -> Option<String> {
    let (exe, args) = unwrap_js_package_runner(seg);
    if args
        .iter()
        .any(|a| matches!(a.as_str(), "--help" | "-h" | "--version" | "-V"))
    {
        return None;
    }
    let has_follow = args
        .iter()
        .any(|a| a == "--follow" || a.starts_with("--follow="))
        || has_short_flag(args, 'f');
    let first_pos = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .map(String::as_str);

    match exe {
        "tail" if has_follow || has_short_flag(args, 'F') => Some(
            "Infinite foreground `tail -f` blocked; wrap in `timeout` or run with `-n`.".into(),
        ),
        "docker" | "kubectl" if first_pos == Some("logs") && has_follow => Some(format!(
            "Infinite foreground `{exe} logs -f` blocked; wrap in `timeout`."
        )),
        "journalctl" if has_follow => {
            Some("Infinite foreground `journalctl -f` blocked; wrap in `timeout`.".into())
        }
        "watch" | "nodemon" | "watchexec" => Some(format!(
            "Blocking foreground watcher `{exe}` blocked; wrap in `timeout` or background it."
        )),
        "cargo" if first_pos == Some("watch") => Some(
            "Blocking foreground `cargo watch` blocked; wrap in `timeout` or background it.".into(),
        ),
        "npm" | "pnpm" | "yarn" | "bun"
            if (args.first().map(String::as_str) == Some("run")
                && matches!(args.get(1).map(String::as_str), Some("dev" | "serve")))
                || matches!(args.first().map(String::as_str), Some("dev" | "serve")) =>
        {
            let sub = if args.first().map(String::as_str) == Some("run") {
                args.get(1).map_or("dev", String::as_str)
            } else {
                args.first().map_or("dev", String::as_str)
            };
            Some(format!(
                "Foreground dev server `{exe} {sub}` blocked; background it or wrap in `timeout`."
            ))
        }
        "vite" if !matches!(first_pos, Some("build" | "preview" | "optimize")) => {
            Some("Foreground `vite` dev server blocked; background it or wrap in `timeout`.".into())
        }
        "next" if first_pos == Some("dev") => {
            Some("Foreground `next dev` server blocked; background it or wrap in `timeout`.".into())
        }
        "vitest"
            if !args
                .iter()
                .any(|a| matches!(a.as_str(), "run" | "--run" | "--watch=false")) =>
        {
            Some(
                "Interactive `vitest` watch mode blocked; use `vitest run` or `--watch=false`."
                    .into(),
            )
        }
        "jest"
            if args
                .iter()
                .any(|a| matches!(a.as_str(), "--watch" | "--watchAll")) =>
        {
            Some(
                "Interactive `jest --watch` blocked; remove `--watch` for one-shot execution."
                    .into(),
            )
        }
        "tsc"
            if args
                .iter()
                .any(|a| a == "--watch" || a.starts_with("--watch="))
                || has_short_flag(args, 'w') =>
        {
            Some("Blocking `tsc --watch/-w` blocked; run one-shot `tsc --noEmit`.".into())
        }
        "ping" | "ping6"
            if !args.iter().any(|a| {
                a == "--count"
                    || a.starts_with("--count=")
                    || a.starts_with("-c")
                    || a.starts_with("-n")
            }) =>
        {
            Some(format!(
                "Unbounded `{exe}` without `-c`/`-n`/`--count` blocked."
            ))
        }
        "top" if !(has_short_flag(args, 'b') && args.iter().any(|a| a.starts_with("-n"))) => {
            Some("Interactive `top` blocked; use batch mode `top -b -n 1`.".into())
        }
        "htop" | "less" | "more" | "vim" | "nano" => Some(format!(
            "Interactive TUI command `{exe}` blocked in non-interactive hook."
        )),
        "sleep" if parse_sleep_secs(args).is_some_and(|s| s > HANG_TIMEOUT_SECS) => {
            Some("Foreground `sleep` > 300s blocked; shorten duration or background it.".into())
        }
        _ => None,
    }
}
