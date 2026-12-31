pub(super) fn is_vestige_control_tool(tool_name: &str) -> bool {
    let trimmed = tool_name.trim().to_ascii_lowercase();
    if let Some(rest) = trimmed.strip_prefix("mcp__") {
        return rest
            .split("__")
            .next()
            .is_some_and(|s| matches!(s, "vestige" | "vestige-mcp" | "vestige_mcp"));
    }
    let tail = trimmed
        .strip_prefix("vestige:")
        .or_else(|| trimmed.strip_prefix("vestige."))
        .unwrap_or(&trimmed);
    matches!(
        tail,
        "session" | "fossilize" | "exhume" | "retrotrace" | "curate" | "precedent"
    )
}

pub(super) fn is_cli_help_inspection(tool_name: &str, command: Option<&str>) -> bool {
    if canonical_tool_family(tool_name) != "shell" {
        return false;
    }
    let Some(cmd) = command.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    if cmd.contains([';', '|', '&', '>', '<', '`', '\n', '\r']) || cmd.contains("$(") {
        return false;
    }
    let toks: Vec<&str> = cmd.split_whitespace().collect();
    toks.len() <= 3
        && toks
            .get(1..)
            .is_some_and(|tail| tail.iter().any(|t| matches!(*t, "--help" | "-h" | "help")))
}

fn normalize_tool_token(raw: &str) -> String {
    let s = raw.trim().to_ascii_lowercase().replace('-', "_");
    s.strip_prefix("mcp__")
        .and_then(|rest| rest.split_once("__").map(|(_, tail)| tail.to_string()))
        .unwrap_or(s)
}

/// Single shared shell tool list used across `vestige-hook` and `vestige-mcp`.
/// True when an unknown tool's own name says it only reads (`read_text_file`, `getDiagnostics`).
pub fn is_reader_tool(raw: &str) -> bool {
    let low = raw.trim().to_ascii_lowercase();
    let leaf = low.rsplit("__").next().unwrap_or(&low);
    [
        "read", "get", "list", "search", "find", "fetch", "view", "query", "describe", "browser",
    ]
    .iter()
    .any(|p| leaf.starts_with(p))
        && !["write", "edit", "delete", "update", "create", "replace"]
            .iter()
            .any(|p| leaf.contains(p))
}

/// Every string argument of an unknown tool that could name a file, whatever its key is called.
/// Prose (titles, bodies, labels) is skipped: it mentions files without touching them.
pub fn unknown_tool_paths(input: &serde_json::Value) -> Vec<String> {
    fn walk(key: &str, v: &serde_json::Value, depth: u8, out: &mut Vec<String>) {
        match v {
            serde_json::Value::String(raw) => {
                let t = raw.trim();
                let t = t.strip_prefix("file://").unwrap_or(t);
                let path_key = ["path", "file", "uri", "dest", "source", "target", "dir"]
                    .iter()
                    .any(|k| key.contains(k));
                let prose_key = matches!(
                    key,
                    "title"
                        | "body"
                        | "label"
                        | "labels"
                        | "description"
                        | "message"
                        | "text"
                        | "content"
                        | "contents"
                        | "comment"
                        | "summary"
                        | "query"
                        | "prompt"
                );
                if !t.is_empty()
                    && t.len() <= 1024
                    && !t.contains(['\n', '\r'])
                    && !t.contains("://")
                    && t.contains(['/', '\\', '.'])
                    && (path_key || (!prose_key && !t.contains(char::is_whitespace)))
                    && out.len() < 256
                    && !out.iter().any(|p| p == t)
                {
                    out.push(t.to_string());
                }
            }
            serde_json::Value::Array(items) if depth < 8 => {
                for i in items {
                    walk(key, i, depth + 1, out);
                }
            }
            serde_json::Value::Object(map) if depth < 8 => {
                for (k, i) in map {
                    walk(&k.to_ascii_lowercase(), i, depth + 1, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    walk("", input, 0, &mut out);
    out
}

/// Script text an unknown tool would run (`script`, or `chars` typed into a shell).
pub fn unknown_tool_script(input: &serde_json::Value) -> Option<&str> {
    ["script", "chars", "command"]
        .iter()
        .find_map(|k| input.get(*k).and_then(serde_json::Value::as_str))
        .filter(|s| !s.trim().is_empty())
}

/// Built-in tools of the supported hosts that never write a project file or run a command.
pub fn is_known_host_tool(raw: &str) -> bool {
    let name = raw.trim().to_ascii_lowercase();
    matches!(
        name.as_str(),
        "toolsearch"
            | "tool_search"
            | "ls"
            | "lsp"
            | "bashoutput"
            | "killshell"
            | "killbash"
            | "taskcreate"
            | "taskupdate"
            | "tasklist"
            | "taskget"
            | "taskstop"
            | "taskoutput"
            | "sendmessage"
            | "listmcpresourcestool"
            | "readmcpresourcetool"
            | "readmcpresourcedirtool"
            | "structuredoutput"
            | "pushnotification"
            | "reportfindings"
            | "croncreate"
            | "cronlist"
            | "crondelete"
            | "schedulewakeup"
            | "enterworktree"
            | "exitworktree"
            | "command_status"
            | "task_boundary"
            | "notify_user"
            | "manage_task"
            | "schedule"
            | "list_resources"
            | "read_resource"
            | "invoke_subagent"
            | "define_subagent"
            | "manage_subagents"
            | "send_message"
            | "browser_subagent"
            | "generate_image"
            | "update_plan"
            | "view_image"
            | "spawn_agent"
            | "wait_agent"
            | "close_agent"
            | "resume_agent"
            | "send_input"
            | "request_user_input"
            | "semanticsearch"
            | "codebase_search"
            | "readlints"
            | "read_lints"
            | "todowrite"
            | "todoread"
            | "ask_followup_question"
            | "attempt_completion"
            | "plan_mode_respond"
            | "question"
            | "task"
    )
}

pub fn is_shell_tool_name(raw: &str) -> bool {
    matches!(
        normalize_tool_token(raw).as_str(),
        "bash"
            | "shell"
            | "shell_command"
            | "local_shell"
            | "exec"
            | "exec_command"
            | "execute"
            | "execute_command"
            | "execute_bash"
            | "container.exec"
            | "run_shell_command"
            | "run_command"
            | "run_commands"
            | "send_command_input"
            | "terminal"
            | "run_terminal_cmd"
            | "powershell"
            | "pwsh"
            | "monitor"
    )
}

pub(super) fn canonical_tool_family(raw: &str) -> &'static str {
    if is_shell_tool_name(raw) {
        return "shell";
    }
    match normalize_tool_token(raw).as_str() {
        "grep" | "grep_search" | "ripgrep" | "search" | "search_files" | "find_in_files" => "grep",
        "glob" | "find_by_name" | "list_dir" | "list_files" | "list_resources" => "glob",
        "read" | "read_file" | "read_files" | "read_resource" | "view" | "view_file"
        | "view_file_outline" | "view_code_item" | "cat" => "read",
        "edit"
        | "edit_file"
        | "editfile"
        | "multiedit"
        | "multi_edit"
        | "replace"
        | "replace_in_file"
        | "replace_file_content"
        | "multi_replace_file_content"
        | "search_and_replace"
        | "insert_content"
        | "str_replace_editor"
        | "apply_patch"
        | "apply_diff" => "edit",
        "write" | "write_file" | "writefile" | "write_to_file" | "create" | "create_file"
        | "notebookedit" | "notebook_edit" => "write",
        "retrotrace" | "prove" => "retrotrace",
        "session" | "session_start" => "session",
        "exhume" | "smart_recall" => "exhume",
        "curate" => "curate",
        "precedent" => "precedent",
        "fossilize" => "fossilize",
        _ => "",
    }
}

pub(super) fn tool_matches_spec(actual_tool: &str, spec: &str) -> bool {
    let (na, ns) = (
        normalize_tool_token(actual_tool),
        normalize_tool_token(spec),
    );
    !na.is_empty()
        && (na == ns || {
            let fa = canonical_tool_family(actual_tool);
            !fa.is_empty() && fa == canonical_tool_family(spec)
        })
}

pub(super) fn exact_slice_for_lower_span<'a>(
    exact: &'a str,
    lower: &str,
    lower_start: usize,
    lower_end: usize,
) -> Option<&'a str> {
    if exact.len() == lower.len() {
        return exact.get(lower_start..lower_end);
    }
    let (mut low_pos, mut start_exact, mut end_exact) = (0usize, None, None);
    for (ex_idx, ch) in exact.char_indices() {
        if low_pos == lower_start {
            start_exact = Some(ex_idx);
        }
        low_pos += ch.to_lowercase().map(char::len_utf8).sum::<usize>();
        if low_pos >= lower_end {
            end_exact = Some(ex_idx + ch.len_utf8());
            break;
        }
    }
    exact.get(start_exact?..end_exact?)
}
