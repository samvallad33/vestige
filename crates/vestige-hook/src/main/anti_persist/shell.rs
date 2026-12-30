use super::{
    HARNESS_SUFFIXES, ParsedSeg, SAFE_PATH_MARKERS, SHADOWED_CMDS, SepOp, base_exe_name,
    extract_redirect_targets, has_unquoted_file_redirect_target, is_persist_rc_path,
    is_sched_write_path, norm_lower, strip_shell_wrappers,
};

pub(super) fn check_path_hijack(seg: &ParsedSeg) -> Option<(&'static str, String)> {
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

pub(super) fn check_alias_hijack(exe: &str, args: &[String]) -> Option<(&'static str, String)> {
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

pub(super) fn check_sched_shell(exe: &str, args_low: &[String]) -> Option<(&'static str, String)> {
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

pub(super) fn check_daemon_escape(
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
