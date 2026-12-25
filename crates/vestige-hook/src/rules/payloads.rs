//! Text a shell command would write or copy, so phrase rules can check it.

use std::fs;
use std::path::Path;

use super::store::MAX_READ_BODY_FILE_BYTES;
use super::{RuleSurface, is_public_copy_path_in_cwd};
pub(super) fn find_subcommand_after<'a>(
    tokens: &'a [String],
    bin: &str,
    arg_flags: &[&str],
) -> Option<(&'a str, Option<&'a str>)> {
    let head = tokens.first()?;
    if base_name(head) != bin {
        return None;
    }
    let mut iter = tokens.iter().skip(1);
    while let Some(arg) = iter.next() {
        if arg_flags.contains(&arg.as_str()) {
            let _ = iter.next(); // SILENT-OK: skips the flag value
        } else if !arg.starts_with('-') {
            return Some((arg.as_str(), iter.next().map(String::as_str)));
        }
    }
    None
}

pub fn extract_shell_copy_payloads(cmd: &str, cwd: Option<&Path>) -> Vec<(RuleSurface, String)> {
    let mut payloads = extract_shell_file_write_payloads(cmd, cwd);
    let tokens = tokenize_shell(cmd.trim());
    if tokens.is_empty() {
        return payloads;
    }
    let is_gh_publish = find_subcommand_after(&tokens, "gh", &["-R", "--repo", "--hostname"])
        .is_some_and(|(res, act)| {
            matches!(
                res.to_ascii_lowercase().as_str(),
                "issue" | "pr" | "release"
            ) && act.is_some_and(|a| {
                matches!(
                    a.to_ascii_lowercase().as_str(),
                    "create" | "edit" | "comment" | "close"
                )
            })
        });
    let is_git_commit =
        find_subcommand_after(&tokens, "git", &["-C", "-c", "--git-dir", "--work-tree"])
            .is_some_and(|(sub, _)| sub.eq_ignore_ascii_case("commit"));
    if !is_gh_publish && !is_git_commit {
        return payloads;
    }

    let mut i = 0usize;
    while let Some(tok) = tokens.get(i) {
        let low = tok.to_ascii_lowercase();
        let is_git_combined_m = is_git_commit
            && low
                .strip_prefix('-')
                .is_some_and(|s| s.ends_with('m') && s.chars().all(|c| c.is_ascii_alphabetic()));
        if (matches!(
            low.as_str(),
            "--body" | "-b" | "--title" | "-t" | "-m" | "--message" | "--notes" | "--subject"
        ) || is_git_combined_m)
            && let Some(val) = tokens.get(i + 1)
        {
            payloads.push((RuleSurface::PublicCopy, val.clone()));
            i += 2;
            continue;
        }
        if let Some(val) = [
            "--body=",
            "--title=",
            "--message=",
            "--notes=",
            "--subject=",
            "-m=",
        ]
        .into_iter()
        .find_map(|p| tok.strip_prefix(p))
        {
            payloads.push((RuleSurface::PublicCopy, val.to_string()));
        } else if (tok == "-F" || matches!(low.as_str(), "--body-file" | "--notes-file" | "--file"))
            && let Some(path_str) = tokens.get(i + 1)
        {
            if let Some(contents) = read_bounded_payload_file(path_str, cwd) {
                payloads.push((RuleSurface::PublicCopy, contents));
            }
            i += 2;
            continue;
        } else if let Some(path_str) = ["--body-file=", "--notes-file=", "--file="]
            .into_iter()
            .find_map(|p| tok.strip_prefix(p))
            && let Some(contents) = read_bounded_payload_file(path_str, cwd)
        {
            payloads.push((RuleSurface::PublicCopy, contents));
        }
        i += 1;
    }
    payloads
}

pub(super) fn extract_shell_file_write_payloads(
    cmd: &str,
    cwd: Option<&Path>,
) -> Vec<(RuleSurface, String)> {
    let mut out = Vec::new();
    // 1. Capture inline heredoc bodies routed to a file (`<<EOF > path` or `<<'EOF' > path`).
    if let Some(hd_pos) = cmd.find("<<")
        && let Some(after_hd) = cmd.get(hd_pos + 2..)
    {
        let header_end = after_hd.find('\n').unwrap_or(after_hd.len());
        let header = after_hd.get(..header_end).unwrap_or("");
        let body = after_hd.get(header_end..).unwrap_or("").trim();
        if !body.is_empty()
            && let Some(target) = extract_redirect_target(header)
        {
            push_file_copy_surfaces(&mut out, &target, body, cwd);
        }
    }
    // 2. Capture shell echo/printf/cat/tee/Set-Content redirections (`echo '...' > README.md`).
    let tokens = tokenize_shell_preserving_redirs(cmd);
    let mut i = 0usize;
    let mut redirect_target: Option<String> = None;
    let mut cmd_text_parts: Vec<String> = Vec::new();
    while let Some(tok) = tokens.get(i) {
        if matches!(tok.as_str(), ">" | ">>" | "1>" | "1>>" | ">|")
            && let Some(nxt) = tokens.get(i + 1)
        {
            redirect_target = Some(nxt.clone());
            i += 2;
            continue;
        }
        if let Some(rest) = tok
            .strip_prefix(">>")
            .or_else(|| tok.strip_prefix("1>>"))
            .or_else(|| tok.strip_prefix(">|"))
            .or_else(|| tok.strip_prefix("1>"))
            .or_else(|| tok.strip_prefix('>'))
            && !rest.is_empty()
        {
            redirect_target = Some(rest.to_string());
            i += 1;
            continue;
        }
        let low = tok.to_ascii_lowercase();
        if matches!(low.as_str(), "tee" | "out-file")
            && let Some(nxt) = tokens.get(i + 1)
            && !nxt.starts_with('-')
        {
            redirect_target = Some(nxt.clone());
        } else if matches!(low.as_str(), "set-content" | "add-content")
            && let Some(nxt) = tokens.get(i + 1)
        {
            if !nxt.starts_with('-') {
                redirect_target = Some(nxt.clone());
            } else if matches!(nxt.to_ascii_lowercase().as_str(), "-path" | "-literalpath")
                && let Some(p) = tokens.get(i + 2)
            {
                redirect_target = Some(p.clone());
            }
        } else if !matches!(
            low.as_str(),
            "echo" | "printf" | "-n" | "-e" | "|" | ";" | "&&" | "||" | "-value"
        ) {
            cmd_text_parts.push(tok.clone());
        }
        i += 1;
    }
    if let Some(target) = redirect_target
        && !cmd_text_parts.is_empty()
    {
        let joined = cmd_text_parts.join(" ");
        push_file_copy_surfaces(&mut out, &target, &joined, cwd);
    }
    out
}

pub(super) fn push_file_copy_surfaces(
    out: &mut Vec<(RuleSurface, String)>,
    target: &str,
    payload: &str,
    cwd: Option<&Path>,
) {
    if is_public_copy_path_in_cwd(target, cwd) {
        out.push((RuleSurface::PublicCopy, payload.to_string()));
    }
    out.push((RuleSurface::ToolFileWrite, payload.to_string()));
}

pub(super) fn extract_redirect_target(header: &str) -> Option<String> {
    let toks = tokenize_shell_preserving_redirs(header);
    for (idx, tok) in toks.iter().enumerate() {
        if matches!(tok.as_str(), ">" | ">>" | "1>" | ">|")
            && let Some(t) = toks.get(idx + 1)
        {
            return Some(t.clone());
        }
        if let Some(rest) = tok.strip_prefix(">>").or_else(|| tok.strip_prefix('>'))
            && !rest.is_empty()
        {
            return Some(rest.to_string());
        }
    }
    None
}

pub(super) fn tokenize_shell_preserving_redirs(cmd: &str) -> Vec<String> {
    let (mut out, mut cur) = (Vec::new(), String::new());
    let (mut in_single, mut in_double, mut escape) = (false, false, false);
    for ch in cmd.chars() {
        if escape {
            cur.push(ch);
            escape = false;
        } else if ch == '\\' && in_double {
            escape = true;
        } else if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double && (ch.is_whitespace() || ch == ';') {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else if !in_single
            && !in_double
            && matches!(ch, '>' | '|')
            && !cur.is_empty()
            && !cur.ends_with(['>', '1', '2'])
        {
            out.push(std::mem::take(&mut cur));
            cur.push(ch);
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

pub(super) fn read_bounded_payload_file(raw_path: &str, cwd: Option<&Path>) -> Option<String> {
    if raw_path == "-" {
        return None;
    }
    let candidate = Path::new(raw_path);
    let resolved = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        cwd.map_or_else(|| candidate.to_path_buf(), |base| base.join(candidate))
    };
    let meta = fs::metadata(&resolved).ok()?; // SILENT-OK: an unreadable file has no text to check
    (meta.is_file()
        && usize::try_from(meta.len()).unwrap_or(usize::MAX) <= MAX_READ_BODY_FILE_BYTES)
        .then(|| fs::read_to_string(&resolved).ok()) // SILENT-OK: an unreadable file has no text to check
        .flatten()
}

pub(super) fn base_name(tok: &str) -> String {
    let norm = tok.replace('\\', "/");
    let base = norm.rsplit('/').next().unwrap_or(&norm);
    base.strip_suffix(".exe")
        .unwrap_or(base)
        .to_ascii_lowercase()
}

pub(super) fn tokenize_shell(cmd: &str) -> Vec<String> {
    let (mut out, mut cur) = (Vec::new(), String::new());
    let (mut in_single, mut in_double, mut escape) = (false, false, false);
    for ch in cmd.chars() {
        if escape {
            cur.push(ch);
            escape = false;
        } else if ch == '\\' && in_double {
            escape = true;
        } else if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double && ch.is_whitespace() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}
