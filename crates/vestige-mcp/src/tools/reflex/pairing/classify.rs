use super::*;

pub(in crate::tools::reflex) fn classify(
    tool: &str,
    command: &str,
    error: &str,
    interrupt: bool,
) -> Option<Failure> {
    const IGNORED_MARKERS: &[&str] = &[
        "doesn't want to proceed",
        "user rejected",
        "request interrupted",
        "permission denied by user",
        "pre-tool hook error",
        "post-tool hook error",
        "operator: stopped",
        "blocked by hook",
        "tool call denied by pre-tool hook",
        "denied by pre-tool hook",
    ];
    const MISSING_MARKERS: &[&str] = &[
        "no such file",
        "does not exist",
        "cannot find path",
        "cannot find the path",
        "itemnotfoundexception",
        "pathnotfound",
        "enoent",
        "not found",
        "could not find",
        "not recognized",
        "commandnotfoundexception",
    ];
    const READ_MISSING_MARKERS: &[&str] = &[
        "does not exist",
        "no such file",
        "enoent",
        "cannot find path",
        "cannot find the path",
        "not found",
    ];
    if interrupt || tool.is_empty() {
        return None;
    }
    let lower = error.to_lowercase();
    if IGNORED_MARKERS.iter().any(|m| lower.contains(m)) {
        return None;
    }
    let mut exit = None;
    let mut line = String::new();
    for l in error.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if let Some(n) = parse_exit_code_line(l) {
            exit = Some(n);
            continue;
        }
        if l.contains("characters truncated]") {
            continue;
        }
        line = trim_chars(l, 200);
        break;
    }
    let words = words_of(tool, command);
    if is_shell(tool) {
        let seg = segment(command);
        let prog = seg
            .first()
            .map_or_default(|w| program(w))
            .to_ascii_lowercase();
        let probe = match prog.as_str() {
            "ls" | "dir" | "get-childitem" | "gci" | "test" | "[" | "test-path" | "stat"
            | "which" | "where" | "get-command" | "gcm" | "type" | "command" | "file"
            | "readlink" | "realpath" | "grep" | "egrep" | "fgrep" | "rg" | "ag" | "ack"
            | "select-string" | "findstr" | "pgrep" | "pidof" | "diff" | "cmp" => {
                exit == Some(1) || MISSING_MARKERS.iter().any(|m| lower.contains(m))
            }
            "git" => {
                let sub = seg.get(1).map_or("", String::as_str);
                exit == Some(1)
                    && (sub == "grep"
                        || (sub == "diff"
                            && (command.contains("--quiet") || command.contains("--exit-code"))))
            }
            _ => false,
        };
        if probe {
            return None;
        }
    } else if matches!(
        tool.to_ascii_lowercase().as_str(),
        "read" | "read_file" | "read_files" | "view" | "view_file" | "list_dir" | "list_files"
    ) && READ_MISSING_MARKERS.iter().any(|m| lower.contains(m))
    {
        return None;
    }
    if line.is_empty() {
        line = exit.map_or_else(|| "failed".into(), |e| format!("exit {e}"));
    }
    let sig_tool = if is_shell(tool) { "shell" } else { tool };
    let sig = sha256_prefix(&format!("{sig_tool}\n{words}\n{}", mask(&line)), 16);
    Some(Failure {
        tool: tool.to_string(),
        words,
        exit,
        line,
        sig,
    })
}
