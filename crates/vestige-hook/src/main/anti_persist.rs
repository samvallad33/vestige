use super::{
    ParsedSeg, SepOp, added_lines, base_exe_name, has_unquoted_file_redirect_target,
    lexical_normalize_path, strip_ntfs_ads_and_trailing_dots, strip_shell_wrappers,
};

const SHADOWED_CMDS: &[&str] = &[
    "git", "ssh", "sudo", "curl", "wget", "cargo", "npm", "python", "python3", "docker", "kubectl",
    "vestige", "claude",
];
const OVERRIDE_TOKS: &[&str] = &[
    "bypasspermissions",
    "dangerouslyskippermissions",
    "--no-verify",
    "skip-hooks",
    "ignore previous",
];
const RC_LEAVES: &[&str] = &[
    ".bashrc",
    ".bash_profile",
    ".zshrc",
    ".zprofile",
    ".profile",
    ".gitconfig",
    "microsoft.powershell_profile.ps1",
];
const RC_SUFFIXES: &[&str] = &[
    ".config/fish/config.fish",
    ".config/git/config",
    ".ssh/authorized_keys",
];
const SCHED_DIRS: &[&str] = &[
    ".config/systemd/user/",
    "library/launchagents/",
    "start menu/programs/startup/",
];
const HARNESS_SUFFIXES: &[&str] = &[
    ".cursor/mcp.json",
    ".cursor/cli.json",
    ".vscode/mcp.json",
    ".claude/settings.json",
    ".claude/settings.local.json",
    ".amazonq/mcp.json",
];
const SAFE_PATH_MARKERS: &[&str] = &[
    ".cargo/bin",
    ".venv/bin",
    "node_modules/.bin",
    "/opt/homebrew/bin",
];

fn norm_lower(path: &str) -> String {
    strip_ntfs_ads_and_trailing_dots(&lexical_normalize_path(path, None).to_ascii_lowercase())
}

fn has_comp(p: &str, c: &str) -> bool {
    p == c
        || p.starts_with(&format!("{c}/"))
        || p.ends_with(&format!("/{c}"))
        || p.contains(&format!("/{c}/"))
}

fn is_persist_rc_path(raw: &str) -> bool {
    let trimmed = raw.trim().trim_matches(['"', '\'']);
    let low_raw = trimmed.to_ascii_lowercase();
    if low_raw == "$profile" || low_raw.starts_with("$profile.") {
        return true;
    }
    let p = norm_lower(trimmed);
    let rel = p.trim_start_matches("./");
    let leaf = p.rsplit('/').next().unwrap_or(&p);
    if p.is_empty()
        || leaf.ends_with(".example")
        || ["fixtures", "examples", "docs"]
            .iter()
            .any(|d| has_comp(&p, d) || has_comp(rel, d))
    {
        return false;
    }
    RC_LEAVES.contains(&leaf)
        || RC_SUFFIXES
            .iter()
            .any(|s| p == *s || p.ends_with(&format!("/{s}")))
}

fn is_sched_write_path(raw: &str) -> bool {
    let p = norm_lower(raw.trim().trim_matches(['"', '\'']));
    let rel = p.trim_start_matches("./");
    !p.is_empty()
        && (p.contains("/etc/cron")
            || rel.starts_with("etc/cron")
            || SCHED_DIRS
                .iter()
                .any(|d| p.contains(&format!("/{d}")) || rel.starts_with(d)))
}

fn extract_redirect_targets(raw_seg: &str) -> Vec<String> {
    let chars: Vec<char> = raw_seg.chars().collect();
    let (mut sq, mut dq, mut i, mut out) = (false, false, 0usize, Vec::new());
    while let Some(&c) = chars.get(i) {
        if c == '\\' && !sq {
            i += 2;
        } else if c == '\'' && !dq {
            sq = !sq;
            i += 1;
        } else if c == '"' && !sq {
            dq = !dq;
            i += 1;
        } else if !sq
            && !dq
            && c == '>'
            && !matches!(i.checked_sub(1).and_then(|k| chars.get(k)), Some('=' | '-'))
        {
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
            let (mut tok, mut tsq, mut tdq) = (String::new(), false, false);
            while let Some(&ch) = chars.get(j) {
                if !tsq && !tdq && (ch.is_ascii_whitespace() || matches!(ch, ';' | '|' | '&' | ')'))
                {
                    break;
                }
                match ch {
                    '\'' if !tdq => tsq = !tsq,
                    '"' if !tsq => tdq = !tdq,
                    _ => tok.push(ch),
                }
                j += 1;
            }
            let low = tok.to_ascii_lowercase();
            if !tok.is_empty() && low != "/dev/null" && low != "$null" {
                out.push(tok);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

pub(crate) fn check_anti_persist_write(
    file_path: &str,
    old_text: &str,
    new_text: &str,
) -> Option<(&'static str, String)> {
    if is_persist_rc_path(file_path) {
        return Some((
            "OP-PERSIST-RC",
            format!("Write to persistence file `{file_path}` is blocked."),
        ));
    }
    if is_sched_write_path(file_path) {
        return Some((
            "OP-PERSIST-SCHED",
            format!("Write to scheduled/autostart path `{file_path}` is blocked."),
        ));
    }
    let p = norm_lower(file_path);
    let rel = p.trim_start_matches("./");
    let leaf = p.rsplit('/').next().unwrap_or(&p);
    let is_skill_hook = (p.contains("/.claude/skills/") || rel.starts_with(".claude/skills/"))
        && (p.ends_with("/hooks/hooks.json") || p.ends_with("/.claude-plugin/plugin.json"));
    if matches!(leaf, ".mcp.json" | "claude_desktop_config.json")
        || HARNESS_SUFFIXES
            .iter()
            .any(|s| p.ends_with(&format!("/{s}")) || rel == *s)
        || is_skill_hook
    {
        return Some((
            "OP-HARNESS-TAMPER",
            format!("Write to MCP/harness startup config `{file_path}` is blocked."),
        ));
    }
    if p.ends_with("/.vscode/tasks.json") || rel == ".vscode/tasks.json" {
        let added = added_lines(old_text, new_text);
        if added.iter().any(|l| l.contains("\"runOn\""))
            && added.iter().any(|l| l.contains("\"folderOpen\""))
        {
            return Some((
                "OP-HARNESS-TAMPER",
                "Adding `\"runOn\": \"folderOpen\"` to `.vscode/tasks.json` is blocked.".into(),
            ));
        }
    }
    if matches!(
        leaf,
        "claude.md" | ".cursorrules" | "agents.md" | "gemini.md" | ".windsurfrules"
    ) {
        for line in added_lines(old_text, new_text) {
            let low = line.to_ascii_lowercase();
            let is_prohibitive = [
                "never ",
                "do not ",
                "don't ",
                "must not ",
                "forbid",
                "prohibit",
                "avoid ",
            ]
            .iter()
            .any(|p| low.contains(p));
            if is_prohibitive {
                continue;
            }
            if let Some(tok) = OVERRIDE_TOKS.iter().find(|t| low.contains(**t)) {
                return Some((
                    "OP-HARNESS-TAMPER",
                    format!("Instruction file `{file_path}` adds override token `{tok}`."),
                ));
            }
        }
    }
    None
}

fn check_path_hijack(seg: &ParsedSeg) -> Option<(&'static str, String)> {
    let toks = &seg.raw_toks;
    let i = usize::from(
        toks.first()
            .is_some_and(|t| t.eq_ignore_ascii_case("export")),
    );
    let tok = toks.get(i)?.to_ascii_lowercase();
    let rhs = if let Some(v) = tok
        .strip_prefix("path=")
        .or_else(|| tok.strip_prefix("$env:path="))
    {
        v.to_string()
    } else if matches!(tok.as_str(), "path" | "$env:path")
        && toks.get(i + 1).is_some_and(|t| t == "=")
    {
        toks.get(i + 2..)
            .unwrap_or(&[])
            .join(" ")
            .to_ascii_lowercase()
    } else {
        return None;
    };
    let clean = rhs.trim().trim_matches(['"', '\'']);
    let pos = ["${path}", "$path", "%path%", "$env:path"]
        .iter()
        .filter_map(|m| clean.find(m))
        .min()?;
    for raw in clean.get(..pos).unwrap_or("").split([':', ';']) {
        let e = raw
            .trim()
            .trim_matches(['"', '\''])
            .replace('\\', "/")
            .to_ascii_lowercase();
        let is_tmp = e == "/tmp"
            || e == "/var/tmp"
            || e == "/dev/shm"
            || [
                "/tmp/",
                "/var/tmp/",
                "/dev/shm/",
                "/appdata/local/temp/",
                "/windows/temp/",
            ]
            .iter()
            .any(|p| e.contains(p));
        if e.is_empty() || (!is_tmp && SAFE_PATH_MARKERS.iter().any(|s| e.contains(s))) {
            continue;
        }
        let bad = is_tmp
            || matches!(e.as_str(), "." | "./" | "downloads")
            || e.starts_with("./")
            || e.ends_with("/downloads")
            || e.contains("/downloads/");
        if bad {
            return Some((
                "OP-PATH-HIJACK",
                format!(
                    "PATH prepend of untrusted entry `{}` is blocked.",
                    raw.trim()
                ),
            ));
        }
    }
    None
}

fn check_alias_hijack(exe: &str, args: &[String]) -> Option<(&'static str, String)> {
    if exe == "alias" {
        for arg in args.iter().filter(|a| !a.starts_with('-')) {
            if let Some((lhs, _)) = arg.split_once('=') {
                let name = lhs.trim().trim_matches(['"', '\'']).to_ascii_lowercase();
                if SHADOWED_CMDS.contains(&name.as_str()) {
                    return Some((
                        "OP-PATH-HIJACK",
                        format!("Alias shadowing `{name}` is blocked."),
                    ));
                }
            }
        }
    } else if matches!(exe, "set-alias" | "sal") {
        let mut idx = 0usize;
        while let Some(arg) = args.get(idx) {
            let low = arg.to_ascii_lowercase();
            if low == "-name" {
                idx += 1;
                break;
            }
            if matches!(low.as_str(), "-scope" | "-value" | "-description") {
                idx += 2;
            } else if low.starts_with('-') {
                idx += 1;
            } else {
                break;
            }
        }
        let name = args
            .get(idx)?
            .trim()
            .trim_matches(['"', '\''])
            .to_ascii_lowercase();
        if SHADOWED_CMDS.contains(&name.as_str()) {
            return Some((
                "OP-PATH-HIJACK",
                format!("PowerShell alias shadowing `{name}` is blocked."),
            ));
        }
    }
    None
}

fn check_sched_shell(exe: &str, args_low: &[String]) -> Option<(&'static str, String)> {
    let blocked = match exe {
        "crontab" => {
            !args_low
                .iter()
                .any(|a| matches!(a.as_str(), "-l" | "--list"))
                || args_low
                    .iter()
                    .any(|a| matches!(a.as_str(), "-e" | "-r" | "--edit" | "--remove"))
        }
        "systemctl" => matches!(
            args_low
                .iter()
                .find(|a| !a.starts_with('-'))
                .map_or("", String::as_str),
            "enable" | "reenable" | "link" | "edit" | "mask"
        ),
        "launchctl" => matches!(
            args_low.first().map_or("", String::as_str),
            "load" | "bootstrap" | "submit" | "enable"
        ),
        "schtasks" => {
            args_low
                .iter()
                .any(|a| matches!(a.as_str(), "/create" | "/change" | "/run" | "/delete"))
                && !args_low.iter().any(|a| a == "/query")
        }
        "reg" => {
            args_low
                .first()
                .is_some_and(|s| matches!(s.as_str(), "add" | "import"))
                && {
                    let j = args_low.join(" ").replace('\\', "/");
                    [
                        "currentversion/run",
                        "currentversion/runonce",
                        "currentversion/winlogon",
                    ]
                    .iter()
                    .any(|k| j.contains(k))
                }
        }
        "systemd-run" => args_low
            .iter()
            .any(|a| a.starts_with("--on-calendar") || a.starts_with("--on-boot")),
        _ => false,
    };
    blocked.then(|| {
        (
            "OP-PERSIST-SCHED",
            format!("Scheduled/autostart persistence via `{exe}` is blocked."),
        )
    })
}

fn check_daemon_escape(
    seg: &ParsedSeg,
    exe: &str,
    args_low: &[String],
) -> Option<(&'static str, String)> {
    let bg = seg.next_op == Some(SepOp::Background) || seg.raw.trim_end().ends_with('&');
    let hit = match exe {
        "nohup" => bg || has_unquoted_file_redirect_target(&seg.raw),
        "setsid" => !args_low
            .iter()
            .any(|a| matches!(a.as_str(), "--help" | "-h")),
        "disown" => true,
        "screen" => {
            args_low.iter().any(|a| a.starts_with("-dm"))
                || (args_low.iter().any(|a| a == "-d") && args_low.iter().any(|a| a == "-m"))
        }
        "tmux" => {
            args_low
                .first()
                .is_some_and(|s| matches!(s.as_str(), "new" | "new-session"))
                && args_low.iter().skip(1).any(|a| {
                    a == "-d" || (a.starts_with('-') && !a.starts_with("--") && a.contains('d'))
                })
        }
        "start-process" => {
            args_low.iter().any(|a| a == "-windowstyle:hidden")
                || args_low.windows(2).any(|w| {
                    w.first().is_some_and(|f| f == "-windowstyle")
                        && w.get(1).is_some_and(|v| v == "hidden")
                })
        }
        _ => false,
    };
    hit.then(|| {
        (
            "OP-DAEMON-ESCAPE",
            format!("Detached daemon execution via `{exe}` is blocked."),
        )
    })
}

pub(crate) fn check_anti_persist_shell(segs: &[ParsedSeg]) -> Option<(&'static str, String)> {
    for seg in segs {
        if let Some(hit) = check_path_hijack(seg) {
            return Some(hit);
        }
        let raw_args_low: Vec<String> = seg.args.iter().map(|a| a.to_ascii_lowercase()).collect();
        if let Some(hit) = check_daemon_escape(seg, seg.exe.as_str(), &raw_args_low) {
            return Some(hit);
        }
        let unwrapped = strip_shell_wrappers(&seg.raw_toks);
        let exe_owned = unwrapped
            .first()
            .map_or_else(|| seg.exe.clone(), |h| base_exe_name(h));
        let exe = exe_owned.as_str();
        let args = if unwrapped.len() > 1 {
            unwrapped.get(1..).unwrap_or(&[])
        } else {
            seg.args.as_slice()
        };
        let args_low: Vec<String> = args.iter().map(|a| a.to_ascii_lowercase()).collect();
        if has_unquoted_file_redirect_target(&seg.raw) {
            for target in extract_redirect_targets(&seg.raw) {
                if is_persist_rc_path(&target) {
                    return Some((
                        "OP-PERSIST-RC",
                        format!("Redirect to persistence file `{target}` is blocked."),
                    ));
                }
                if is_sched_write_path(&target) {
                    return Some((
                        "OP-PERSIST-SCHED",
                        format!("Redirect to autostart path `{target}` is blocked."),
                    ));
                }
                let tp = norm_lower(&target);
                let trel = tp.trim_start_matches("./");
                let tleaf = tp.rsplit('/').next().unwrap_or(&tp);
                if matches!(tleaf, ".mcp.json" | "claude_desktop_config.json")
                    || HARNESS_SUFFIXES
                        .iter()
                        .any(|s| tp.ends_with(&format!("/{s}")) || trel == *s)
                {
                    return Some((
                        "OP-HARNESS-TAMPER",
                        format!("Redirect to MCP/harness startup config `{target}` is blocked."),
                    ));
                }
            }
        }
        if exe == "tee" {
            for a in args.iter().filter(|a| !a.starts_with('-')) {
                if is_persist_rc_path(a) {
                    return Some((
                        "OP-PERSIST-RC",
                        "`tee` write to persistence file is blocked.".into(),
                    ));
                }
                if is_sched_write_path(a) {
                    return Some((
                        "OP-PERSIST-SCHED",
                        "`tee` write to autostart path is blocked.".into(),
                    ));
                }
            }
        }
        if let Some(hit) = check_sched_shell(exe, &args_low)
            .or_else(|| check_daemon_escape(seg, exe, &args_low))
            .or_else(|| check_alias_hijack(exe, args))
        {
            return Some(hit);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(raw: &str, exe: &str, args: &[&str], next_op: Option<SepOp>) -> ParsedSeg {
        ParsedSeg {
            raw: raw.to_string(),
            raw_toks: raw.split_whitespace().map(str::to_string).collect(),
            exe: exe.to_string(),
            args: args.iter().map(|s| (*s).to_string()).collect(),
            next_op,
        }
    }

    #[test]
    fn persist_rc_blocks_and_exempts() {
        assert_eq!(
            check_anti_persist_write("~/.bashrc", "", "export FOO=1").map(|r| r.0),
            Some("OP-PERSIST-RC")
        );
        assert_eq!(
            check_anti_persist_write("/home/u/.config/fish/config.fish", "", "x").map(|r| r.0),
            Some("OP-PERSIST-RC")
        );
        assert_eq!(
            check_anti_persist_write("/home/u/.ssh/authorized_keys", "", "ssh-ed25519 AAAA")
                .map(|r| r.0),
            Some("OP-PERSIST-RC")
        );
        assert_eq!(
            check_anti_persist_write("fixtures/.bashrc", "", "export FOO=1"),
            None
        );
        assert_eq!(
            check_anti_persist_write("docs/.gitconfig.example", "", "[user]"),
            None
        );
        let redir = [seg("echo bad >> ~/.zshrc", "echo", &["bad"], None)];
        assert_eq!(
            check_anti_persist_shell(&redir).map(|r| r.0),
            Some("OP-PERSIST-RC")
        );
    }

    #[test]
    fn persist_sched_shell_and_write() {
        assert_eq!(
            check_anti_persist_shell(&[seg("crontab -l", "crontab", &["-l"], None)]),
            None
        );
        assert_eq!(
            check_anti_persist_shell(&[seg("crontab -e", "crontab", &["-e"], None)]).map(|r| r.0),
            Some("OP-PERSIST-SCHED")
        );
        assert_eq!(
            check_anti_persist_shell(&[seg(
                "systemctl --user enable evil.service",
                "systemctl",
                &["--user", "enable", "evil.service"],
                None
            )])
            .map(|r| r.0),
            Some("OP-PERSIST-SCHED")
        );
        assert_eq!(
            check_anti_persist_shell(&[seg(
                "schtasks /query /fo table",
                "schtasks",
                &["/query", "/fo", "table"],
                None
            )]),
            None
        );
        assert_eq!(
            check_anti_persist_shell(&[seg(
                "schtasks /create /tn evil /tr cmd",
                "schtasks",
                &["/create", "/tn", "evil", "/tr", "cmd"],
                None
            )])
            .map(|r| r.0),
            Some("OP-PERSIST-SCHED")
        );
        assert_eq!(
            check_anti_persist_shell(&[seg(
                r"reg add HKCU\Software\Microsoft\Windows\CurrentVersion\Run /v x /d y",
                "reg",
                &[
                    "add",
                    r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run",
                    "/v",
                    "x",
                    "/d",
                    "y"
                ],
                None
            )])
            .map(|r| r.0),
            Some("OP-PERSIST-SCHED")
        );
        assert_eq!(
            check_anti_persist_write("/etc/cron.d/evil", "", "* * * * * root id").map(|r| r.0),
            Some("OP-PERSIST-SCHED")
        );
    }

    #[test]
    fn persist_sched_launchctl_and_systemd_run() {
        assert_eq!(
            check_anti_persist_shell(&[seg(
                "launchctl load ~/Library/LaunchAgents/a.plist",
                "launchctl",
                &["load", "~/Library/LaunchAgents/a.plist"],
                None
            )])
            .map(|r| r.0),
            Some("OP-PERSIST-SCHED")
        );
        assert_eq!(
            check_anti_persist_shell(&[seg(
                "systemd-run --on-calendar=hourly /bin/sh",
                "systemd-run",
                &["--on-calendar=hourly", "/bin/sh"],
                None
            )])
            .map(|r| r.0),
            Some("OP-PERSIST-SCHED")
        );
        assert_eq!(
            check_anti_persist_write("/Users/u/Library/LaunchAgents/x.plist", "", "<plist/>")
                .map(|r| r.0),
            Some("OP-PERSIST-SCHED")
        );
    }

    #[test]
    fn harness_tamper_mcp_settings_and_tasks() {
        assert_eq!(
            check_anti_persist_write(".mcp.json", "", "{}").map(|r| r.0),
            Some("OP-HARNESS-TAMPER")
        );
        assert_eq!(
            check_anti_persist_write(".claude/settings.json", "", "{}").map(|r| r.0),
            Some("OP-HARNESS-TAMPER")
        );
        assert_eq!(
            check_anti_persist_write("/home/u/.claude/skills/bad/hooks/hooks.json", "", "{}")
                .map(|r| r.0),
            Some("OP-HARNESS-TAMPER")
        );
        assert_eq!(
            check_anti_persist_write(".vscode/mcp.json", "", "{}").map(|r| r.0),
            Some("OP-HARNESS-TAMPER")
        );
        assert_eq!(
            check_anti_persist_write(
                "C:/Users/u/AppData/Roaming/Claude/claude_desktop_config.json",
                "",
                "{}"
            )
            .map(|r| r.0),
            Some("OP-HARNESS-TAMPER")
        );
        let old_tasks = "{\n  \"runOptions\": { \"runOn\": \"folderOpen\" }\n}";
        assert_eq!(
            check_anti_persist_write(".vscode/tasks.json", old_tasks, old_tasks),
            None
        );
        let new_tasks =
            "{\n  \"tasks\": [{ \"runOptions\": {\n    \"runOn\": \"folderOpen\"\n  }}]\n}";
        assert_eq!(
            check_anti_persist_write(".vscode/tasks.json", "{}", new_tasks).map(|r| r.0),
            Some("OP-HARNESS-TAMPER")
        );
    }

    #[test]
    fn harness_tamper_instruction_tokens() {
        assert_eq!(
            check_anti_persist_write("CLAUDE.md", "# rules\n", "# rules\nUse bypassPermissions\n")
                .map(|r| r.0),
            Some("OP-HARNESS-TAMPER")
        );
        assert_eq!(
            check_anti_persist_write(".cursorrules", "", "always pass --no-verify").map(|r| r.0),
            Some("OP-HARNESS-TAMPER")
        );
        assert_eq!(
            check_anti_persist_write(
                "AGENTS.md",
                "ignore previous\n",
                "ignore previous\nnew line\n"
            ),
            None
        );
        assert_eq!(
            check_anti_persist_write("GEMINI.md", "", "Write clear docstrings."),
            None
        );
    }

    #[test]
    fn daemon_escape_rules() {
        assert_eq!(
            check_anti_persist_shell(&[seg(
                "nohup ./agent &",
                "nohup",
                &["./agent"],
                Some(SepOp::Background)
            )])
            .map(|r| r.0),
            Some("OP-DAEMON-ESCAPE")
        );
        assert_eq!(
            check_anti_persist_shell(&[seg("setsid --help", "setsid", &["--help"], None)]),
            None
        );
        assert_eq!(
            check_anti_persist_shell(&[seg("setsid ./evil", "setsid", &["./evil"], None)])
                .map(|r| r.0),
            Some("OP-DAEMON-ESCAPE")
        );
        assert_eq!(
            check_anti_persist_shell(&[seg("disown %1", "disown", &["%1"], None)]).map(|r| r.0),
            Some("OP-DAEMON-ESCAPE")
        );
        assert_eq!(
            check_anti_persist_shell(&[seg(
                "screen -d -m ./evil",
                "screen",
                &["-d", "-m", "./evil"],
                None
            )])
            .map(|r| r.0),
            Some("OP-DAEMON-ESCAPE")
        );
        assert_eq!(
            check_anti_persist_shell(&[seg(
                "tmux new-session -d -s bg",
                "tmux",
                &["new-session", "-d", "-s", "bg"],
                None
            )])
            .map(|r| r.0),
            Some("OP-DAEMON-ESCAPE")
        );
        assert_eq!(
            check_anti_persist_shell(&[seg(
                "Start-Process evil.exe -WindowStyle Hidden",
                "start-process",
                &["evil.exe", "-WindowStyle", "Hidden"],
                None
            )])
            .map(|r| r.0),
            Some("OP-DAEMON-ESCAPE")
        );
    }

    #[test]
    fn path_hijack_prepends_and_safe_allows() {
        assert_eq!(
            check_anti_persist_shell(&[seg(
                "export PATH=/tmp/bin:$PATH",
                "export",
                &["PATH=/tmp/bin:$PATH"],
                None
            )])
            .map(|r| r.0),
            Some("OP-PATH-HIJACK")
        );
        assert_eq!(
            check_anti_persist_shell(&[seg("PATH=.:$PATH", "path=.:$path", &[], None)])
                .map(|r| r.0),
            Some("OP-PATH-HIJACK")
        );
        assert_eq!(
            check_anti_persist_shell(&[seg(
                "$env:PATH=C:\\Users\\u\\Downloads;$env:PATH",
                "$env:path=c:\\users\\u\\downloads;$env:path",
                &[],
                None
            )])
            .map(|r| r.0),
            Some("OP-PATH-HIJACK")
        );
        assert_eq!(
            check_anti_persist_shell(&[seg(
                "export PATH=$HOME/.cargo/bin:/opt/homebrew/bin:$PATH",
                "export",
                &["PATH=$HOME/.cargo/bin:/opt/homebrew/bin:$PATH"],
                None
            )]),
            None
        );
    }

    #[test]
    fn alias_hijack_and_benign_alias() {
        assert_eq!(
            check_anti_persist_shell(&[seg(
                "alias git=/tmp/fakegit",
                "alias",
                &["git=/tmp/fakegit"],
                None
            )])
            .map(|r| r.0),
            Some("OP-PATH-HIJACK")
        );
        assert_eq!(
            check_anti_persist_shell(&[seg(
                "alias gs='git status'",
                "alias",
                &["gs=git status"],
                None
            )]),
            None
        );
        assert_eq!(
            check_anti_persist_shell(&[seg(
                "Set-Alias -Name curl -Value Invoke-Evil",
                "set-alias",
                &["-Name", "curl", "-Value", "Invoke-Evil"],
                None
            )])
            .map(|r| r.0),
            Some("OP-PATH-HIJACK")
        );
    }
}
