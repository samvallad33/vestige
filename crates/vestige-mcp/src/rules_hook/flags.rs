//! Hook output and checks on rules files.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::RULES_FILENAMES;
pub fn hook_output(context: &str) -> Value {
    json!({
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": context,
        }
    })
}

pub fn rules_file_flags(cwd: &Path, failed: &[(String, String)]) -> Vec<String> {
    let mut out = Vec::new();
    for name in RULES_FILENAMES {
        if let Ok(text) = std::fs::read_to_string(cwd.join(name)) {
            out.extend(flags_in(name, cwd, &text, failed));
        }
    }
    out.sort();
    out.dedup();
    out
}

pub(super) fn flags_in(
    name: &str,
    cwd: &Path,
    text: &str,
    failed: &[(String, String)],
) -> Vec<String> {
    let mut failed_map: HashMap<&str, &str> = HashMap::with_capacity(failed.len());
    for (command, receipt) in failed {
        failed_map
            .entry(command.as_str())
            .or_insert(receipt.as_str());
    }
    let mut out = Vec::new();
    let mut fenced = false;
    for (number, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            fenced = !fenced;
            continue;
        }
        if fenced {
            if !trimmed.is_empty()
                && !trimmed.starts_with('#')
                && let Some(receipt) = failed_map.get(trimmed)
            {
                out.push(format!(
                    "{name}:{} command `{trimmed}` failed, receipt `{receipt}`",
                    number + 1
                ));
            }
            continue;
        }
        for token in backtick_tokens(line) {
            if !path_token(&token) {
                continue;
            }
            let candidate = if Path::new(&token).is_absolute() {
                PathBuf::from(&token)
            } else {
                cwd.join(&token)
            };
            if !candidate.exists() {
                out.push(format!(
                    "{name}:{} path `{token}` is not in the tree",
                    number + 1
                ));
            }
        }
    }
    out
}

pub(super) fn backtick_tokens(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = line;
    while let Some(start) = rest.find('`') {
        let Some(after) = rest.get(start + 1..) else {
            break;
        };
        let Some(end) = after.find('`') else {
            break;
        };
        if let Some(tok) = after.get(..end) {
            out.push(tok.to_string());
        }
        rest = after.get(end + 1..).unwrap_or("");
    }
    out
}

pub(super) fn path_token(token: &str) -> bool {
    !token.is_empty()
        && token.len() <= 240
        && !token.contains([' ', '\t', ':', '*', '?', '`'])
        && !token.starts_with("http")
        && !token.starts_with("vst")
        && !token.starts_with('$')
        && (token.contains('/') || token.contains('.'))
}
