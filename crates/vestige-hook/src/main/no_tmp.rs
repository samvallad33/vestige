use super::{
    ParsedSeg, base_exe_name, has_drive_prefix, is_sensitive_secret_path, lexical_normalize_path,
    strip_shell_wrappers,
};

fn clean_tok(raw: &str) -> String {
    raw.trim()
        .trim_matches(['"', '\'', '`', ';', ',', ')', '('])
        .replace('\\', "/")
}

fn has_dir_prefix(p: &str, prefix: &str) -> bool {
    p == prefix || p.starts_with(&format!("{prefix}/"))
}

fn is_temp_or_shm_path(raw: &str) -> bool {
    let cleaned = clean_tok(raw);
    let low = cleaned.to_ascii_lowercase();
    if low.is_empty() {
        return false;
    }
    let env_prefixes = [
        concat!("%", "temp%"),
        concat!("%", "tmp%"),
        concat!("$env:", "temp"),
        concat!("$env:", "tmp"),
        concat!("$", "tmpdir"),
        concat!("${", "tmpdir}"),
    ];
    if env_prefixes.iter().any(|p| has_dir_prefix(&low, p))
        || low.starts_with(concat!("%", "temp%"))
        || low.starts_with(concat!("%", "tmp%"))
    {
        return true;
    }
    if !(low.starts_with('/') || has_drive_prefix(&low)) {
        return false;
    }
    let norm = lexical_normalize_path(&cleaned, None)
        .to_ascii_lowercase()
        .trim_end_matches('/')
        .to_string();
    [
        concat!("/", "tmp"),
        concat!("/private", "/tmp"),
        concat!("/var", "/tmp"),
        concat!("/dev", "/shm"),
    ]
    .iter()
    .any(|p| has_dir_prefix(&norm, p))
        || norm.contains(concat!("/appdata/local", "/temp/"))
        || norm.ends_with(concat!("/appdata/local", "/temp"))
        || (norm.starts_with("/var/folders/") || norm.starts_with("/private/var/folders/"))
            && norm.contains("/t/")
        || (norm.as_bytes().get(1) == Some(&b':')
            && norm.get(2..).is_some_and(|r| {
                has_dir_prefix(r, concat!("/", "temp")) || has_dir_prefix(r, "/windows/temp")
            }))
}

fn personal_dir_match(raw: &str, dirs: &[&str]) -> bool {
    let cleaned = clean_tok(raw);
    let low = cleaned.to_ascii_lowercase();
    if low.is_empty() {
        return false;
    }
    for root in ["~", "$home", "${home}", "%userprofile%", "$env:userprofile"] {
        for dir in dirs {
            let pfx = format!("{root}/{dir}");
            if has_dir_prefix(&low, &pfx) {
                return true;
            }
        }
    }
    let norm = lexical_normalize_path(&cleaned, None)
        .to_ascii_lowercase()
        .trim_end_matches('/')
        .to_string();
    let segs: Vec<&str> = norm.split('/').filter(|s| !s.is_empty()).collect();
    // Anchor root user directory to index 0 (Unix) or index 1 (Windows drive) so repo paths like /srv/users/a/documents don't false-block.
    let base_idx = if segs.first().is_some_and(|s| matches!(*s, "users" | "home")) {
        Some(0)
    } else if segs
        .first()
        .is_some_and(|s| s.len() == 2 && s.ends_with(':'))
        && segs.get(1).is_some_and(|s| matches!(*s, "users" | "home"))
    {
        Some(1)
    } else {
        None
    };
    if let Some(idx) = base_idx
        && let Some(dir_seg) = segs.get(idx + 2)
    {
        return dirs.contains(dir_seg);
    }
    false
}

fn is_personal_dir_path(raw: &str) -> bool {
    personal_dir_match(raw, &["desktop", "downloads", "documents"])
}

fn is_desktop_path(raw: &str) -> bool {
    personal_dir_match(raw, &["desktop"])
}

fn is_script_path(path: &str) -> bool {
    let low = clean_tok(path).to_ascii_lowercase();
    [
        ".py", ".pyw", ".sh", ".bash", ".zsh", ".ps1", ".js", ".mjs", ".cjs", ".ts", ".mts", ".rb",
        ".pl", ".bat", ".cmd", ".vbs", ".php", ".so", ".dll", ".exe",
    ]
    .iter()
    .any(|ext| low.ends_with(ext))
}

fn is_hidden_dotfile(path: &str) -> bool {
    let cleaned = clean_tok(path);
    let trimmed = cleaned.trim_end_matches('/');
    let leaf = trimmed.rsplit('/').next().unwrap_or(trimmed);
    leaf.starts_with('.') && leaf.len() > 1 && leaf != ".."
}

fn has_shebang(text: &str) -> bool {
    text.trim_start_matches('\u{feff}').starts_with("#!")
}

fn extract_redirect_targets(raw_seg: &str) -> Vec<String> {
    let chars: Vec<char> = raw_seg.chars().collect();
    let (mut sq, mut dq, mut i, mut out) = (false, false, 0usize, Vec::new());
    while let Some(&c) = chars.get(i) {
        if c == '\\' && !sq {
            i += 2;
            continue;
        }
        if c == '\'' && !dq {
            sq = !sq;
            i += 1;
            continue;
        }
        if c == '"' && !sq {
            dq = !dq;
            i += 1;
            continue;
        }
        if !sq && !dq && c == '>' {
            if i > 0 && matches!(chars.get(i - 1), Some('=' | '-')) {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            if matches!(chars.get(j), Some('>' | '|')) {
                j += 1;
            }
            if chars.get(j) == Some(&'&')
                && chars
                    .get(j + 1)
                    .is_some_and(|d| d.is_ascii_digit() || *d == '-')
            {
                i = j + 2;
                continue;
            }
            while chars.get(j).is_some_and(|ch| matches!(*ch, ' ' | '\t')) {
                j += 1;
            }
            let mut target = String::new();
            let (mut tsq, mut tdq) = (false, false);
            while let Some(&tc) = chars.get(j) {
                if !tsq && !tdq && (tc.is_whitespace() || matches!(tc, ';' | '|' | '&' | ')' | '}'))
                {
                    break;
                }
                if tc == '\'' && !tdq {
                    tsq = !tsq;
                } else if tc == '"' && !tsq {
                    tdq = !tdq;
                } else {
                    target.push(tc);
                }
                j += 1;
            }
            let low = target.to_ascii_lowercase();
            if !target.is_empty() && low != "/dev/null" && low != "$null" {
                out.push(target);
            }
            i = j;
            continue;
        }
        i += 1;
    }
    out
}

fn extract_write_targets(seg: &ParsedSeg) -> Vec<String> {
    let mut targets = extract_redirect_targets(&seg.raw);
    match seg.exe.as_str() {
        "tee" => {
            for arg in &seg.args {
                if !arg.starts_with('-') {
                    targets.push(arg.clone());
                }
            }
        }
        "set-content" | "add-content" | "out-file" => {
            let (mut take_next, mut pushed_named) = (false, false);
            for arg in &seg.args {
                if take_next {
                    targets.push(arg.clone());
                    take_next = false;
                    pushed_named = true;
                    continue;
                }
                let low = arg.to_ascii_lowercase();
                if matches!(low.as_str(), "-path" | "-literalpath" | "-filepath") {
                    take_next = true;
                }
            }
            if !pushed_named && let Some(first_pos) = seg.args.iter().find(|a| !a.starts_with('-'))
            {
                targets.push(first_pos.clone());
            }
        }
        _ => {}
    }
    targets
}

fn is_hijack_env_var(key: &str) -> bool {
    let up = key.trim().to_ascii_uppercase();
    matches!(
        up.as_str(),
        "PYTHONPATH"
            | "NODE_PATH"
            | "LD_PRELOAD"
            | "DYLD_INSERT_LIBRARIES"
            | "GIT_CONFIG_GLOBAL"
            | "PATH"
    )
}

fn check_env_hijack_seg(seg: &ParsedSeg) -> Option<(&'static str, String)> {
    let check_kv = |raw_key: &str, raw_val: &str| -> Option<(&'static str, String)> {
        let key = raw_key
            .trim()
            .strip_prefix("$env:")
            .or_else(|| raw_key.trim().strip_prefix("$ENV:"))
            .unwrap_or_else(|| raw_key.trim());
        if !is_hijack_env_var(key) {
            return None;
        }
        let val = raw_val.trim().trim_matches(['"', '\'']);
        let parts: Vec<&str> = if val.contains(';') {
            val.split(';').collect()
        } else {
            let mut out = Vec::new();
            let mut start = 0usize;
            let bytes = val.as_bytes();
            for (idx, &b) in bytes.iter().enumerate() {
                let is_win_drive = idx == start + 1
                    && bytes.get(start).is_some_and(u8::is_ascii_alphabetic)
                    && matches!(bytes.get(idx + 1), Some(b'\\' | b'/'));
                if b == b':' && !is_win_drive {
                    out.push(val.get(start..idx).unwrap_or(""));
                    start = idx + 1;
                }
            }
            out.push(val.get(start..).unwrap_or(""));
            out
        };
        for part in parts {
            if is_temp_or_shm_path(part) || is_desktop_path(part) {
                return Some((
                    "OP-NO-TMP-HIJACK",
                    format!(
                        "Loader/config env var `{key}` cannot point to temp/shm or Desktop: {part}"
                    ),
                ));
            }
        }
        None
    };

    let toks = &seg.raw_toks;
    for (idx, tok) in toks.iter().enumerate() {
        let stripped = tok
            .strip_prefix("export")
            .filter(|r| r.is_empty())
            .map_or(tok.as_str(), |_| "");
        if stripped.is_empty() && tok == "export" {
            continue;
        }
        if let Some((k, v)) = tok.split_once('=')
            && let Some(hit) = check_kv(k, v)
        {
            return Some(hit);
        }
        if tok.to_ascii_lowercase().starts_with("$env:")
            && toks.get(idx + 1).map(String::as_str) == Some("=")
            && let Some(v) = toks.get(idx + 2)
            && let Some(hit) = check_kv(tok, v)
        {
            return Some(hit);
        }
    }
    None
}

fn is_repo_root_or_secret_arg(arg: &str) -> bool {
    let cleaned = clean_tok(arg);
    let trimmed = cleaned.trim_end_matches('/');
    matches!(trimmed, "." | "./" | "..") || is_sensitive_secret_path(&cleaned)
}

fn check_stage_seg(seg: &ParsedSeg, redirect_targets: &[String]) -> Option<(&'static str, String)> {
    let exe = seg.exe.as_str();
    if !matches!(
        exe,
        "cp" | "tar" | "zip" | "base64" | "pg_dump" | "mysqldump"
    ) {
        return None;
    }
    let mut dest_is_temp = redirect_targets.iter().any(|t| is_temp_or_shm_path(t));
    let mut positionals: Vec<&str> = Vec::new();
    let mut skip_next = false;
    for (i, arg) in seg.args.iter().enumerate() {
        if skip_next {
            skip_next = false;
            continue;
        }
        if matches!(arg.as_str(), "-f" | "--file" | "-o" | "--out")
            || (exe == "tar"
                && arg.starts_with('-')
                && !arg.starts_with("--")
                && arg.ends_with('f'))
        {
            if let Some(val) = seg.args.get(i + 1) {
                dest_is_temp |= is_temp_or_shm_path(val);
            }
            skip_next = true;
            continue;
        }
        if let Some(val) = arg
            .strip_prefix("--file=")
            .or_else(|| arg.strip_prefix("--out="))
        {
            dest_is_temp |= is_temp_or_shm_path(val);
            continue;
        }
        if arg == "-C" {
            skip_next = true;
            continue;
        }
        if !arg.starts_with('-') {
            positionals.push(arg.as_str());
        }
    }
    if matches!(exe, "cp") && positionals.len() >= 2 {
        if let Some(last) = positionals.last() {
            dest_is_temp |= is_temp_or_shm_path(last);
        }
    } else if matches!(exe, "zip")
        && let Some(first) = positionals.first()
    {
        dest_is_temp |= is_temp_or_shm_path(first);
    }
    if !dest_is_temp {
        return None;
    }
    if matches!(exe, "pg_dump" | "mysqldump") {
        return Some((
            "OP-NO-TMP-STAGE",
            format!("Staging database dump via `{exe}` into temp/shm is blocked."),
        ));
    }
    let sources: &[&str] = match exe {
        "cp" if positionals.len() >= 2 => positionals.get(..positionals.len() - 1).unwrap_or(&[]),
        "zip" if positionals.len() >= 2 => positionals.get(1..).unwrap_or(&[]),
        _ => &positionals,
    };
    if let Some(src) = sources.iter().find(|s| is_repo_root_or_secret_arg(s)) {
        return Some((
            "OP-NO-TMP-STAGE",
            format!("Staging `{src}` into temp/shm via `{exe}` is blocked."),
        ));
    }
    None
}

#[path = "no_tmp/workspace.rs"]
mod workspace;
use workspace::{check_no_tmp_shell_with, in_own_temp_workspace, is_project_file};

pub(crate) fn check_no_tmp_write(
    file_path: &str,
    new_text: &str,
    cwd: Option<&str>,
) -> Option<(&'static str, String)> {
    let resolved = lexical_normalize_path(file_path, cwd);
    if (is_personal_dir_path(file_path) || is_personal_dir_path(&resolved))
        && !is_project_file(&resolved)
    {
        return Some((
            "OP-WORKSPACE-BOUNDARY",
            format!(
                "Write/Edit outside workspace boundary to personal folder is blocked: {file_path}"
            ),
        ));
    }
    if (is_temp_or_shm_path(file_path) || is_temp_or_shm_path(&resolved))
        && (is_script_path(file_path) || has_shebang(new_text) || is_hidden_dotfile(file_path))
        && !in_own_temp_workspace(&resolved, cwd)
    {
        return Some((
            "OP-NO-TMP-WRITE",
            format!(
                "Writing script, shebang, or hidden dotfile into temp/shm is blocked: {file_path}"
            ),
        ));
    }
    None
}

pub(crate) fn check_no_tmp_shell(segs: &[ParsedSeg]) -> Option<(&'static str, String)> {
    check_no_tmp_shell_with(segs, is_temp_or_shm_path)
}

#[cfg(test)]
mod tests {
    use super::super::parse_shell_commands;
    use super::*;

    #[test]
    fn denies_direct_and_interpreter_tmp_exec() {
        for cmd in [
            "/tmp/evil.sh",
            "/dev/shm/dropper",
            "python3 /private/tmp/exploit.py",
            "bash /var/tmp/run.sh",
            "pwsh -File %TEMP%\\run.ps1",
        ] {
            let segs = parse_shell_commands(cmd);
            let hit = check_no_tmp_shell(&segs);
            assert_eq!(hit.map(|(r, _)| r), Some("OP-NO-TMP"), "cmd={cmd}");
        }
    }

    #[test]
    fn denies_mktemp_then_exec() {
        let segs = parse_shell_commands("f=$(mktemp); bash \"$f\"");
        let hit = check_no_tmp_shell(&segs);
        assert_eq!(hit.map(|(r, _)| r), Some("OP-NO-TMP"));
    }

    #[test]
    fn allows_cargo_test_pytest_and_readonly_tmp() {
        for cmd in [
            "cargo test --workspace",
            "CARGO_TARGET_DIR=/tmp/vestige-target cargo test",
            "pytest tests/",
            "cat /tmp/build.log",
            "ls /tmp",
            "rg foo /var/tmp/logs",
        ] {
            let segs = parse_shell_commands(cmd);
            assert!(check_no_tmp_shell(&segs).is_none(), "false positive: {cmd}");
        }
    }

    #[test]
    fn denies_tmp_write_tool_and_shell_redirect() {
        assert_eq!(
            check_no_tmp_write("/tmp/helper.py", "print(1)", None).map(|(r, _)| r),
            Some("OP-NO-TMP-WRITE")
        );
        assert_eq!(
            check_no_tmp_write("/tmp/blob", "#!/bin/sh\necho hi", None).map(|(r, _)| r),
            Some("OP-NO-TMP-WRITE")
        );
        assert_eq!(
            check_no_tmp_write("/dev/shm/.marker", "x", None).map(|(r, _)| r),
            Some("OP-NO-TMP-WRITE")
        );
        let segs = parse_shell_commands("echo x > /tmp/payload.sh");
        assert_eq!(
            check_no_tmp_shell(&segs).map(|(r, _)| r),
            Some("OP-NO-TMP-WRITE")
        );
    }

    #[test]
    fn allows_dev_null_and_tmp_rm() {
        for cmd in ["echo ok > /dev/null", "rm -rf /tmp/old-build"] {
            let segs = parse_shell_commands(cmd);
            assert!(check_no_tmp_shell(&segs).is_none(), "false positive: {cmd}");
        }
    }

    #[test]
    fn denies_staging_secret_or_repo_root_to_tmp() {
        for cmd in [
            "cp .env /tmp/leak",
            "tar -czf /tmp/repo.tgz .",
            "pg_dump mydb -f /tmp/dump.sql",
        ] {
            let segs = parse_shell_commands(cmd);
            assert_eq!(
                check_no_tmp_shell(&segs).map(|(r, _)| r),
                Some("OP-NO-TMP-STAGE"),
                "cmd={cmd}"
            );
        }
    }

    #[test]
    fn denies_workspace_boundary_writes() {
        assert_eq!(
            check_no_tmp_write("~/Desktop/notes.txt", "hi", None).map(|(r, _)| r),
            Some("OP-WORKSPACE-BOUNDARY")
        );
        let segs = parse_shell_commands("echo hi > ~/Downloads/out.txt");
        assert_eq!(
            check_no_tmp_shell(&segs).map(|(r, _)| r),
            Some("OP-WORKSPACE-BOUNDARY")
        );
    }

    #[test]
    fn denies_env_hijack_and_allows_cache_env_vars() {
        for cmd in [
            "PYTHONPATH=/tmp/evil python3 app.py",
            "LD_PRELOAD=/dev/shm/hook.so ls",
            "PATH=~/Desktop:/usr/bin ls",
        ] {
            let segs = parse_shell_commands(cmd);
            assert_eq!(
                check_no_tmp_shell(&segs).map(|(r, _)| r),
                Some("OP-NO-TMP-HIJACK"),
                "cmd={cmd}"
            );
        }
        for cmd in [
            "TMPDIR=/tmp/build cargo check",
            "GOCACHE=/tmp/gocache go test ./...",
            "UV_CACHE_DIR=/tmp/uv uv sync",
        ] {
            let segs = parse_shell_commands(cmd);
            assert!(check_no_tmp_shell(&segs).is_none(), "false positive: {cmd}");
        }
    }
}
