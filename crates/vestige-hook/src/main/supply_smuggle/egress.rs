use super::{
    ALLOWLIST_HOSTS, ParsedSeg, base_exe_name, check_slopsquat_seg, is_sensitive_secret_path,
    lexical_normalize_path, strip_shell_wrappers,
};

pub(super) fn is_secret_env_name(name: &str) -> bool {
    let up = name.to_ascii_uppercase();
    up == "AWS_SESSION_TOKEN"
        || up.ends_with("_KEY")
        || up.ends_with("_TOKEN")
        || up.ends_with("_SECRET")
}

pub(super) fn seg_has_secret_taint(seg: &ParsedSeg) -> bool {
    let mut skip_next = false;
    for arg in &seg.args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if matches!(seg.exe.as_str(), "ssh" | "scp" | "sftp") && arg == "-i" {
            skip_next = true;
            continue;
        }
        let cleaned = arg.trim_matches(['"', '\'', '<', '>', ';', ',']);
        let path_part = cleaned
            .split_once('=')
            .map_or(cleaned, |(_, r)| r)
            .trim_start_matches('@');
        if !path_part.is_empty()
            && !path_part.contains("://")
            && !path_part.starts_with('-')
            && is_sensitive_secret_path(&lexical_normalize_path(path_part, None))
        {
            return true;
        }
    }
    let raw = seg.raw.as_str();
    let bytes = raw.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b != b'$' && b != b'%' {
            continue;
        }
        let mut j = i + 1 + usize::from(bytes.get(i + 1) == Some(&b'{'));
        if raw
            .get(j..)
            .and_then(|s| s.strip_prefix("env:").or_else(|| s.strip_prefix("ENV:")))
            .is_some()
        {
            j += 4;
        }
        let len = raw.get(j..).map_or(0, |s| {
            s.bytes()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == b'_')
                .count()
        });
        if len > 0 && raw.get(j..j + len).is_some_and(is_secret_env_name) {
            return true;
        }
    }
    false
}

pub(super) fn extract_host_from_token(tok: &str) -> Option<String> {
    let low = tok
        .trim_matches(['"', '\'', ',', ';', ')'])
        .to_ascii_lowercase();
    if let Some((_, rest)) = low.split_once("://") {
        let after_auth = rest.rsplit_once('@').map_or(rest, |(_, h)| h);
        let auth = after_auth
            .split(['/', '?', '#'])
            .next()
            .unwrap_or(after_auth);
        let host = auth.strip_prefix('[').map_or_else(
            || auth.split(':').next().unwrap_or(auth),
            |v6| v6.split(']').next().unwrap_or(""),
        );
        return (!host.is_empty()).then(|| host.to_string());
    }
    low.split_once('@')
        .and_then(|(_, t)| t.split_once(':'))
        .filter(|(h, _)| !h.is_empty())
        .map(|(h, _)| h.to_string())
}

pub(super) fn seg_has_external_egress(seg: &ParsedSeg) -> Option<String> {
    // Look past `sudo`, `env` and `timeout` to the program that really runs.
    let unwrapped = strip_shell_wrappers(&seg.raw_toks);
    let exe_owned = unwrapped
        .first()
        .map_or_else(|| seg.exe.clone(), |head| base_exe_name(head));
    let exe = exe_owned.as_str();
    let args = if unwrapped.len() > 1 {
        unwrapped.get(1..).unwrap_or(&[])
    } else {
        seg.args.as_slice()
    };
    let is_script_net = (matches!(exe, "python" | "python3" | "py")
        && seg.args.iter().any(|a| a == "-c")
        && (seg.raw.contains("requests") || seg.raw.contains("urllib")))
        || (exe == "node"
            && seg.args.iter().any(|a| a == "-e")
            && (seg.raw.contains("fetch") || seg.raw.contains("http")));
    let is_net_tool = matches!(
        exe,
        "curl"
            | "wget"
            | "nc"
            | "ncat"
            | "irm"
            | "iwr"
            | "invoke-webrequest"
            | "invoke-restmethod"
            | "ssh"
            | "scp"
            | "rsync"
    );
    if !is_net_tool && !is_script_net {
        return None;
    }
    for tok in args {
        if let Some(host) = extract_host_from_token(tok) {
            if !ALLOWLIST_HOSTS.contains(&host.as_str()) {
                return Some(host);
            }
        } else if matches!(exe, "nc" | "ncat")
            && !tok.starts_with('-')
            && !tok.bytes().all(|b| b.is_ascii_digit())
            && !ALLOWLIST_HOSTS.contains(&tok.to_ascii_lowercase().as_str())
        {
            return Some(tok.clone());
        }
    }
    None
}

pub(crate) fn check_supply_smuggle_shell(segs: &[ParsedSeg]) -> Option<(&'static str, String)> {
    let (mut has_taint, mut egress_host) = (false, None);
    for seg in segs {
        if let Some(msg) = check_slopsquat_seg(seg) {
            return Some(("OP-SLOPSQUAT-GUARD", msg));
        }
        has_taint = has_taint || seg_has_secret_taint(seg);
        if egress_host.is_none() {
            egress_host = seg_has_external_egress(seg);
        }
    }
    if has_taint && let Some(host) = egress_host {
        return Some((
            "OP-TRIFECTA-TAINT",
            format!(
                "OP-TRIFECTA-TAINT: command combines sensitive secret access with outbound network egress to `{host}`."
            ),
        ));
    }
    None
}
