use super::{
    Map, NativeInitFileChange, Path, PathBuf, RuntimeSpec, SystemTime, UNIX_EPOCH, Value, Write, fs,
};

/// Strip JSONC `//` line comments, `/* ... */` block comments, and trailing commas
/// before `}` or `]` while preserving all string literal contents verbatim.
pub fn strip_jsonc(raw: &str) -> String {
    let mut no_comments = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    let mut in_str = false;
    let mut esc = false;

    while let Some(c) = chars.next() {
        if in_str {
            no_comments.push(c);
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
            }
            continue;
        }
        if c == '"' {
            in_str = true;
            no_comments.push(c);
            continue;
        }
        if c == '/' {
            if chars.peek() == Some(&'/') {
                let _ = chars.next();
                for nc in chars.by_ref() {
                    if nc == '\n' {
                        no_comments.push('\n');
                        break;
                    }
                }
                continue;
            }
            if chars.peek() == Some(&'*') {
                let _ = chars.next();
                let mut closed = false;
                while let Some(nc) = chars.next() {
                    if nc == '\n' {
                        no_comments.push('\n');
                    } else if nc == '*' && chars.peek() == Some(&'/') {
                        let _ = chars.next();
                        closed = true;
                        break;
                    }
                }
                if !closed {
                    // Preserve unclosed token so malformed syntax fails JSON parse cleanly.
                    no_comments.push_str("/*");
                }
                continue;
            }
        }
        no_comments.push(c);
    }

    // Second pass: drop trailing commas followed only by whitespace before `}` or `]`.
    let mut out = String::with_capacity(no_comments.len());
    let mut p2 = no_comments.chars().peekable();
    let mut in_str2 = false;
    let mut esc2 = false;
    while let Some(c) = p2.next() {
        if in_str2 {
            out.push(c);
            if esc2 {
                esc2 = false;
            } else if c == '\\' {
                esc2 = true;
            } else if c == '"' {
                in_str2 = false;
            }
            continue;
        }
        if c == '"' {
            in_str2 = true;
            out.push(c);
            continue;
        }
        if c == ',' {
            let mut ws_buf = String::new();
            while let Some(&nc) = p2.peek() {
                if nc.is_whitespace() {
                    ws_buf.push(nc);
                    let _ = p2.next();
                } else {
                    break;
                }
            }
            if matches!(p2.peek(), Some('}' | ']')) {
                out.push_str(&ws_buf);
                continue;
            }
            out.push(',');
            out.push_str(&ws_buf);
            continue;
        }
        out.push(c);
    }
    out
}

pub(super) fn normalize_runtime_id(raw: &str) -> &str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "claude" | "claude-code" => "claude-code",
        "gemini" | "gemini-cli" => "gemini-cli",
        "agy" | "antigravity" => "antigravity",
        "code" | "vs-code" | "vscode" => "vscode",
        "factory" | "droid" | "factory-droid" => "factory-droid",
        "roo" | "roo-code" => "roo-code",
        "kilo" | "kilo-code" => "kilo-code",
        "q" | "amazon-q" => "amazon-q",
        "xcode" | "xcode-26" => "xcode",
        _ => raw.trim(),
    }
}

pub(super) fn runtime_is_detected(rt: &RuntimeSpec, home: &Path) -> bool {
    rt.mcp_file.exists()
        || rt.hook_file.as_ref().is_some_and(|hf| hf.exists())
        || rt.marker_rel.is_some_and(|m| home.join(m).exists())
        || rt.alt_marker_path.as_ref().is_some_and(|p| p.exists())
}

pub(super) fn set_executable_if_unix(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(path) {
            let mut perms = meta.permissions();
            perms.set_mode(0o755);
            let _ = fs::set_permissions(path, perms);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

pub(super) fn backup_and_write_atomic(
    path: &Path,
    new_contents: &str,
    dry_run: bool,
) -> Result<(bool, Option<String>), String> {
    let existed = path.exists();
    if existed
        && let Ok(prev) = fs::read_to_string(path)
        && prev == new_contents
    {
        return Ok((false, None));
    }
    if dry_run {
        return Ok((true, None));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let backup = if existed {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis());
        let bpath = PathBuf::from(format!(
            "{}.vestige-backup-{ts}-{}",
            path.display(),
            std::process::id()
        ));
        fs::copy(path, &bpath).map_err(|e| format!("failed to back up {}: {e}", path.display()))?;
        Some(bpath.display().to_string())
    } else {
        None
    };
    let tmp = PathBuf::from(format!(
        "{}.vestige-tmp-{}",
        path.display(),
        std::process::id()
    ));
    fs::write(&tmp, new_contents).map_err(|e| format!("failed to write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("failed to rename {}: {e}", path.display())
    })?;
    Ok((true, backup))
}

pub(super) fn remove_file_if_present(
    path: &Path,
    runtime_id: &str,
    action: &str,
    dry_run: bool,
    changes: &mut Vec<NativeInitFileChange>,
) -> Result<(), String> {
    if !path.is_file() {
        return Ok(());
    }
    if !dry_run {
        fs::remove_file(path).map_err(|e| format!("failed to remove {}: {e}", path.display()))?;
    }
    changes.push(NativeInitFileChange {
        runtime_id: runtime_id.into(),
        file: path.display().to_string(),
        action: action.into(),
        backup: None,
    });
    Ok(())
}

pub(super) fn read_json_object_or_empty(path: &Path) -> Result<Map<String, Value>, String> {
    if !path.is_file() {
        return Ok(Map::new());
    }
    let raw =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let cleaned = strip_jsonc(raw.strip_prefix('\u{feff}').unwrap_or(&raw));
    if cleaned.trim().is_empty() {
        Ok(Map::new())
    } else {
        serde_json::from_str::<Map<String, Value>>(&cleaned)
            .map_err(|e| format!("{} must contain a JSON object: {e}", path.display()))
    }
}

pub(super) fn write_json_doc(
    path: &Path,
    doc: Map<String, Value>,
    runtime_id: &str,
    action: &str,
    dry_run: bool,
    changes: &mut Vec<NativeInitFileChange>,
) -> Result<(), String> {
    if dry_run {
        preview_hooks(path, &doc)?;
    }
    let rendered =
        serde_json::to_string_pretty(&Value::Object(doc)).map_err(|e| e.to_string())? + "\n";
    let (changed, backup) = backup_and_write_atomic(path, &rendered, dry_run)?;
    if changed {
        changes.push(NativeInitFileChange {
            runtime_id: runtime_id.into(),
            file: path.display().to_string(),
            action: action.into(),
            backup,
        });
    }
    Ok(())
}

/// Show on stderr the hooks a dry run would leave in `path`. Only the `hooks`
/// block is printed, never `env` or server settings, which can hold tokens.
pub(super) fn preview_hooks(path: &Path, doc: &Map<String, Value>) -> Result<(), String> {
    let Some(hooks) = doc.get("hooks") else {
        return Ok(());
    };
    let rendered = serde_json::to_string_pretty(hooks).map_err(|e| e.to_string())?;
    writeln!(
        std::io::stderr(),
        "hooks after install, {}:\n{rendered}",
        path.display()
    )
    .map_err(|e| e.to_string())
}

pub(super) fn write_text_file(
    path: &Path,
    contents: &str,
    executable: bool,
    runtime_id: &str,
    action: &str,
    dry_run: bool,
    changes: &mut Vec<NativeInitFileChange>,
) -> Result<(), String> {
    let (changed, backup) = backup_and_write_atomic(path, contents, dry_run)?;
    if !dry_run && executable && path.is_file() {
        set_executable_if_unix(path);
    }
    if changed {
        changes.push(NativeInitFileChange {
            runtime_id: runtime_id.into(),
            file: path.display().to_string(),
            action: action.into(),
            backup,
        });
    }
    Ok(())
}

pub(super) fn ensure_obj_field<'a>(
    parent: &'a mut Map<String, Value>,
    key: &str,
) -> Option<&'a mut Map<String, Value>> {
    if !parent.get(key).is_some_and(Value::is_object) {
        parent.insert(key.to_string(), Value::Object(Map::new()));
    }
    parent.get_mut(key).and_then(Value::as_object_mut)
}

pub(super) fn ensure_arr_field<'a>(
    parent: &'a mut Map<String, Value>,
    key: &str,
) -> Option<&'a mut Vec<Value>> {
    if !parent.get(key).is_some_and(Value::is_array) {
        parent.insert(key.to_string(), Value::Array(Vec::new()));
    }
    parent.get_mut(key).and_then(Value::as_array_mut)
}

pub(super) fn push_unique_hook(arr: &mut Vec<Value>, candidate: Value, hook_cmd_marker: &str) {
    let mut replaced = false;
    let mut next = Vec::with_capacity(arr.len() + 1);
    for existing in std::mem::take(arr) {
        let matches = existing == candidate
            || serde_json::to_string(&existing).is_ok_and(|s| s.contains(hook_cmd_marker));
        if matches {
            if !replaced {
                next.push(candidate.clone());
                replaced = true;
            }
        } else {
            next.push(existing);
        }
    }
    if !replaced {
        next.push(candidate);
    }
    *arr = next;
}

pub(super) fn push_event_hook(
    hooks_obj: &mut Map<String, Value>,
    ev: &str,
    candidate: Value,
    marker: &str,
) {
    if let Some(arr) = ensure_arr_field(hooks_obj, ev) {
        push_unique_hook(arr, candidate, marker);
    }
}

pub(super) fn is_vestige_hook_command_text(cmd: &str) -> bool {
    let lower = cmd.to_ascii_lowercase();
    lower.contains("vestige-hook")
        || lower.contains("vestige-bridge")
        || lower.contains("agy-bridge")
        || lower.contains("operator-stop-memory")
        || lower.contains("vestige capsule")
        || (lower.contains("vestige") && lower.contains("capsule --data-dir"))
        || lower.contains("vestige hook ")
        || lower.contains("vestige gate ")
}

/// Vestige hook shapes written by older installers that a 7.2 server refuses
/// or that read the wrong store: `mcp_tool` calls, the `.cjs` shims and a
/// session capsule without `--data-dir`.
pub(super) fn is_legacy_vestige_hook(val: &Value) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    if obj.get("type").and_then(Value::as_str) == Some("mcp_tool") {
        return obj.get("server").and_then(Value::as_str) == Some("vestige");
    }
    obj.get("command")
        .and_then(Value::as_str)
        .is_some_and(|command| {
            let text = command
                .to_ascii_lowercase()
                .replace('\\', "/")
                .replace(['"', '\''], "")
                .replace(".exe", "");
            text.contains("/.vestige/memory/hooks/")
                || (text.contains("vestige")
                    && (text.contains("guard.cjs")
                        || text.contains("memory.cjs")
                        || text.contains("synthesis-")))
                || (text.contains("vestige capsule") && !text.contains("--data-dir"))
        })
}
