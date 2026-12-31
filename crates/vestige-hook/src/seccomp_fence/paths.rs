fn is_env_template_file(seg_low: &str) -> bool {
    matches!(
        seg_low,
        ".env.example" | ".env.sample" | ".env.template" | ".env.dist"
    )
}

fn is_secret_env_or_control_segment(seg_low: &str) -> bool {
    if is_env_template_file(seg_low) {
        return false;
    }
    seg_low == ".env"
        || seg_low.starts_with(".env.")
        || seg_low == ".vestige"
        || seg_low == ".operator"
}

fn has_windows_drive_root(path: &str) -> bool {
    path.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
        && path.as_bytes().get(1) == Some(&b':')
        && path.as_bytes().get(2).is_none_or(|&b| b == b'/')
}

pub(super) enum OpenAtResolution {
    WorkspaceBeneath(String),
    ReadonlySystemAllow,
}

fn normalize_absolute_posix(raw: &str) -> Option<String> {
    let mut expanded = raw.trim().replace('\\', "/");
    if expanded == "~" || expanded.starts_with("~/") {
        let home = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.replace('\\', "/"))?;
        expanded = if let Some(rest) = expanded.strip_prefix("~/") {
            format!("{}/{rest}", home.trim_end_matches('/'))
        } else {
            home
        };
    }
    if !expanded.starts_with('/') {
        return None;
    }
    let mut stack: Vec<&str> = Vec::new();
    for seg in expanded.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            stack.pop()?;
            continue;
        }
        stack.push(seg);
    }
    Some(format!("/{}", stack.join("/")))
}

fn is_allowed_readonly_system_path(abs_norm: &str) -> bool {
    let low = abs_norm.to_ascii_lowercase();
    if low.split('/').any(is_secret_env_or_control_segment)
        || ["/etc/shadow", "/.ssh/", "/.aws/", "/.gnupg/", "/.kube/"]
            .iter()
            .any(|s| low.contains(s))
    {
        return false;
    }
    [
        "/lib/",
        "/lib64/",
        "/lib32/",
        "/usr/",
        "/tmp/",
        "/private/tmp/",
        "/var/tmp/",
        "/dev/null",
        "/dev/urandom",
        "/dev/zero",
        "/etc/ld.so",
        "/etc/resolv.conf",
        "/etc/ssl/",
        "/etc/pki/",
        "/proc/self/stat",
        "/proc/self/status",
        "/proc/self/exe",
        "/proc/self/maps",
    ]
    .iter()
    .any(|p| low == p.trim_end_matches('/') || low.starts_with(p))
        || low.contains("/.cargo/")
        || low.ends_with("/.cargo")
        || low.contains("/.rustup/")
        || low.ends_with("/.rustup")
}

/// Confines `raw_path` lexically beneath `root` (allowing `O_RDONLY` system/toolchain/template reads
/// and POSIX `:` filenames while blocking `..` escapes and secret/hook tamper).
pub(super) fn resolve_openat_target(
    root: &str,
    raw_path: &str,
    is_readonly: bool,
) -> Result<OpenAtResolution, &'static str> {
    let norm_root = root.replace('\\', "/");
    let root_trimmed = norm_root.trim_end_matches('/');
    if root_trimmed.is_empty() {
        return Err("openat_invalid_workspace_root");
    }
    let norm_raw = raw_path.trim().replace('\\', "/");
    if norm_raw.is_empty() {
        return Err("openat_empty_path");
    }
    // Reject UNC network shares (`//server/share`) and Windows device paths (`//./`, `//?/`).
    if norm_raw.starts_with("//") {
        return Err("openat_outside_workspace_root");
    }
    if has_windows_drive_root(&norm_raw) {
        if !has_windows_drive_root(root_trimmed) {
            return Err("openat_outside_workspace_root");
        }
        let raw_drive = norm_raw.as_bytes().first().map(u8::to_ascii_lowercase);
        let root_drive = root_trimmed.as_bytes().first().map(u8::to_ascii_lowercase);
        if raw_drive != root_drive {
            return Err("openat_outside_workspace_root");
        }
    }

    if (norm_raw.starts_with('/') || norm_raw.starts_with("~/") || norm_raw == "~")
        && norm_raw != root_trimmed
        && !norm_raw.starts_with(&format!("{root_trimmed}/"))
    {
        if is_readonly
            && let Some(abs_norm) = normalize_absolute_posix(&norm_raw)
            && is_allowed_readonly_system_path(&abs_norm)
        {
            return Ok(OpenAtResolution::ReadonlySystemAllow);
        }
        return Err("openat_outside_workspace_root");
    }

    let candidate_rel = if norm_raw == root_trimmed {
        String::new()
    } else if norm_raw.starts_with('/') {
        let with_slash = format!("{root_trimmed}/");
        if let Some(stripped) = norm_raw.strip_prefix(&with_slash) {
            stripped.to_string()
        } else {
            return Err("openat_outside_workspace_root");
        }
    } else {
        norm_raw
    };

    let mut stack: Vec<&str> = Vec::new();
    for seg in candidate_rel.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            if stack.pop().is_none() {
                return Err("openat_resolve_beneath_escape");
            }
            continue;
        }
        stack.push(seg);
    }

    let touches_secret_or_control = stack
        .iter()
        .any(|seg| is_secret_env_or_control_segment(&seg.to_ascii_lowercase()));
    let touches_git_hooks = !is_readonly
        && stack.windows(2).any(|win| {
            win.first().is_some_and(|s| s.eq_ignore_ascii_case(".git"))
                && win.get(1).is_some_and(|s| s.eq_ignore_ascii_case("hooks"))
        });
    if touches_secret_or_control || touches_git_hooks {
        return Err("openat_protected_secret_or_control_path");
    }

    if stack.is_empty() {
        Ok(OpenAtResolution::WorkspaceBeneath(root_trimmed.to_string()))
    } else {
        Ok(OpenAtResolution::WorkspaceBeneath(format!(
            "{root_trimmed}/{}",
            stack.join("/")
        )))
    }
}
