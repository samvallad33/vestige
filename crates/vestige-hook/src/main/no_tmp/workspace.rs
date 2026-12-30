use super::{
    ParsedSeg, base_exe_name, check_env_hijack_seg, check_stage_seg, extract_redirect_targets,
    extract_write_targets, has_dir_prefix, is_hidden_dotfile, is_personal_dir_path, is_script_path,
    lexical_normalize_path, strip_shell_wrappers,
};

pub(super) fn var_ref_name(tok: &str) -> Option<String> {
    let cleaned = tok.trim().trim_matches(['"', '\'']);
    let body = cleaned
        .strip_prefix("${")
        .and_then(|s| s.strip_suffix('}'))
        .or_else(|| cleaned.strip_prefix('$'))?;
    (!body.is_empty() && body.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'))
        .then(|| body.to_ascii_lowercase())
}

pub(super) fn record_mktemp_var(seg: &ParsedSeg, mktemp_vars: &mut Vec<String>) {
    for tok in &seg.raw_toks {
        if let Some((lhs, rhs)) = tok.split_once('=')
            && rhs.to_ascii_lowercase().contains("mktemp")
        {
            let name = lhs.trim().trim_start_matches('$').to_ascii_lowercase();
            if !name.is_empty() && !mktemp_vars.contains(&name) {
                mktemp_vars.push(name);
            }
        }
    }
}

pub(super) fn is_project_file(resolved: &str) -> bool {
    std::path::Path::new(resolved)
        .ancestors()
        .skip(1)
        .take(24)
        .any(|dir| {
            if !dir.join(".git").exists() {
                return false;
            }
            let dir_norm =
                lexical_normalize_path(&dir.to_string_lossy(), None).to_ascii_lowercase();
            let segs: Vec<&str> = dir_norm.split('/').filter(|s| !s.is_empty()).collect();
            segs.iter()
                .position(|s| matches!(*s, "users" | "home"))
                .is_some_and(|i| segs.len() > i + 3)
        })
}

pub(super) fn in_own_temp_workspace(resolved: &str, cwd: Option<&str>) -> bool {
    let Some(cwd) = cwd.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let fold_darwin = |p: &str| {
        let low = p.to_ascii_lowercase();
        if let Some(rest) = low.strip_prefix("/private/var/folders/") {
            format!("/var/folders/{rest}")
        } else {
            low
        }
    };
    let cwd_norm = fold_darwin(&lexical_normalize_path(cwd, Some(cwd)));
    let target = fold_darwin(resolved);
    if (cwd_norm.starts_with("/var/folders/") || target.starts_with("/var/folders/"))
        && let Some(t_idx) = cwd_norm.find("/t/")
    {
        let start = t_idx + "/t/".len();
        if let Some(rest) = cwd_norm.get(start..).filter(|r| !r.is_empty())
            && let Some(own) = cwd_norm.get(..start + rest.find('/').unwrap_or(rest.len()))
        {
            return has_dir_prefix(&target, own);
        }
    }
    [
        "/appdata/local/temp/",
        "/var/tmp/",
        "/dev/shm/",
        "/tmp/",
        ":/temp/",
    ]
    .iter()
    .find_map(|marker| {
        let start = cwd_norm.find(marker)? + marker.len();
        let rest = cwd_norm.get(start..).filter(|r| !r.is_empty())?;
        cwd_norm.get(..start + rest.find('/').unwrap_or(rest.len()))
    })
    .is_some_and(|own| has_dir_prefix(&target, own))
}

pub(super) fn check_no_tmp_shell_with(
    segs: &[ParsedSeg],
    is_tmp_fn: fn(&str) -> bool,
) -> Option<(&'static str, String)> {
    let mut mktemp_vars: Vec<String> = Vec::new();
    let is_target = |tok: &str, vars: &[String]| {
        is_tmp_fn(tok) || var_ref_name(tok).is_some_and(|v| vars.contains(&v))
    };
    for seg in segs {
        if let Some(hit) = check_env_hijack_seg(seg) {
            return Some(hit);
        }
        let redirect_targets = extract_redirect_targets(&seg.raw);
        for target in extract_write_targets(seg) {
            if is_personal_dir_path(&target)
                && !is_project_file(&lexical_normalize_path(&target, None))
            {
                return Some((
                    "OP-WORKSPACE-BOUNDARY",
                    format!("Shell write/redirect to personal folder is blocked: {target}"),
                ));
            }
            if is_tmp_fn(&target)
                && (is_script_path(&target) || is_hidden_dotfile(&target) || seg.raw.contains("#!"))
            {
                return Some((
                    "OP-NO-TMP-WRITE",
                    format!(
                        "Shell write/redirect of script, shebang, or dotfile into temp/shm is blocked: {target}"
                    ),
                ));
            }
        }
        if let Some(hit) = check_stage_seg(seg, &redirect_targets) {
            return Some(hit);
        }
        let is_ps_assign = seg
            .raw
            .trim_start()
            .split_once('=')
            .is_some_and(|(lhs, _)| {
                let l = lhs.trim();
                l.starts_with('$') && !l.chars().any(char::is_whitespace)
            });
        let toks = strip_shell_wrappers(&seg.raw_toks);
        if !is_ps_assign
            && let Some(head) = toks.first()
            && is_target(head, &mktemp_vars)
        {
            return Some((
                "OP-NO-TMP",
                format!("Executing script/binary from temp/shm is blocked: {head}"),
            ));
        }
        let exe = toks
            .first()
            .map_or_else(|| seg.exe.clone(), |t| base_exe_name(t));
        if matches!(
            exe.as_str(),
            "sh" | "bash"
                | "zsh"
                | "dash"
                | "ksh"
                | "python"
                | "python3"
                | "py"
                | "node"
                | "deno"
                | "bun"
                | "ruby"
                | "perl"
                | "pwsh"
                | "powershell"
                | "source"
                | "."
        ) {
            let mut skip_next = false;
            for arg in toks.get(1..).unwrap_or(&[]) {
                if skip_next {
                    skip_next = false;
                    continue;
                }
                let is_posix_sh = matches!(exe.as_str(), "sh" | "bash" | "zsh" | "dash" | "ksh");
                if matches!(
                    arg.as_str(),
                    "-c" | "-lc" | "--eval" | "-m" | "-Command" | "-command"
                ) || (!is_posix_sh && arg == "-e")
                {
                    skip_next = true;
                    continue;
                }
                if arg.eq_ignore_ascii_case("-file") || arg.starts_with('-') {
                    continue;
                }
                if is_target(arg, &mktemp_vars) {
                    return Some((
                        "OP-NO-TMP",
                        format!("Running `{exe}` on script in temp/shm is blocked: {arg}"),
                    ));
                }
            }
        }
        record_mktemp_var(seg, &mut mktemp_vars);
    }
    None
}
