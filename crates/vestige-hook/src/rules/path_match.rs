use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Anchors `ForbidPathPrefix` strictly to the repo-relative root (or canonical absolute root if
/// `path_fragment` is absolute), so `"build"` matches `"build/Form.tsx"` and symlink escapes into
/// `"build/..."`, while NEVER false-blocking mid-path `"src/components/build/Form.tsx"`.
pub(super) fn path_matches_anchored_prefix(
    fp: &str,
    path_fragment: &str,
    cwd: Option<&Path>,
) -> bool {
    let raw_frag = path_fragment.trim().replace('\\', "/");
    let frag_clean = raw_frag
        .trim_start_matches("./")
        .trim_end_matches('/')
        .to_ascii_lowercase();
    if frag_clean.is_empty() {
        return false;
    }

    let norm_fp = lexical_normalize_path(fp, cwd).to_ascii_lowercase();
    let frag_is_abs = raw_frag.starts_with('/') || has_drive_prefix(&raw_frag);
    if frag_is_abs {
        let norm_frag = lexical_normalize_path(&raw_frag, cwd)
            .trim_end_matches('/')
            .to_ascii_lowercase();
        return !norm_frag.is_empty()
            && (norm_fp == norm_frag || norm_fp.starts_with(&format!("{norm_frag}/")));
    }

    let mut bases: Vec<String> = Vec::new();
    let mut push_base = |dir: &Path| {
        let b = lexical_normalize_path(&dir.to_string_lossy(), None)
            .trim_end_matches('/')
            .to_ascii_lowercase();
        if !b.is_empty() && !bases.contains(&b) {
            bases.push(b);
        }
    };
    if let Some(base) = cwd {
        push_base(base);
        if let Some(root) = find_git_root_for_path(base) {
            push_base(&root);
        }
    }
    if let Some(fp_parent) = Path::new(&norm_fp).parent()
        && let Some(root) = find_git_root_for_path(fp_parent)
    {
        push_base(&root);
    }

    if bases.is_empty() {
        let repo_rel = lexical_normalize_path(fp, None)
            .trim_start_matches("./")
            .trim_start_matches('/')
            .to_ascii_lowercase();
        return repo_rel == frag_clean || repo_rel.starts_with(&format!("{frag_clean}/"));
    }

    for norm_base in bases {
        let repo_rel = if let Some(stripped) = norm_fp.strip_prefix(&format!("{norm_base}/")) {
            stripped
        } else if norm_fp == norm_base {
            ""
        } else {
            continue;
        };
        if repo_rel == frag_clean || repo_rel.starts_with(&format!("{frag_clean}/")) {
            return true;
        }
    }
    false
}

pub(super) fn added_lines_only(
    old_content: Option<&str>,
    new_body: &str,
    file_path: Option<&str>,
    cwd: Option<&Path>,
) -> String {
    let baseline_owned: Option<String> = if let Some(old) = old_content {
        Some(old.to_string())
    } else if let Some(fp) = file_path {
        let norm = lexical_normalize_path(fp, cwd);
        let p = Path::new(&norm);
        match std::fs::metadata(p) {
            Ok(meta) if meta.is_file() && meta.len() <= 256 * 1024 => {
                std::fs::read_to_string(p).ok() // SILENT-OK: an unreadable file has no text to check
            }
            _ => None,
        }
    } else {
        None
    };
    let Some(baseline) = baseline_owned else {
        return new_body.to_string();
    };
    if baseline.is_empty() {
        return new_body.to_string();
    }
    let mut old_counts: HashMap<&str, usize> = HashMap::new();
    for line in baseline.lines() {
        let key = line.trim_end_matches('\r');
        *old_counts.entry(key).or_insert(0) += 1;
    }
    let mut added: Vec<&str> = Vec::new();
    for line in new_body.lines() {
        let key = line.trim_end_matches('\r');
        if let Some(cnt) = old_counts.get_mut(key)
            && *cnt > 0
        {
            *cnt -= 1;
            continue;
        }
        added.push(key);
    }
    added.join("\n")
}

fn find_git_root_for_path(start: &Path) -> Option<PathBuf> {
    let abs = if start.exists() {
        std::fs::canonicalize(start).unwrap_or_else(|_| start.to_path_buf())
    } else {
        let mut probe = start;
        let mut ancestor = None;
        for _ in 0..32 {
            if probe.exists() {
                ancestor = Some(probe);
                break;
            }
            let Some(p) = probe.parent() else {
                break;
            };
            probe = p;
        }
        ancestor.map_or_else(
            || start.to_path_buf(),
            |p| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()),
        )
    };
    let mut cur = abs.as_path();
    for _ in 0..32 {
        if cur.join(".git").exists() {
            let s = cur.to_string_lossy().replace('\\', "/");
            let clean = s.strip_prefix("//?/").unwrap_or(&s);
            return Some(PathBuf::from(clean));
        }
        let Some(parent) = cur.parent() else {
            break;
        };
        cur = parent;
    }
    None
}

pub(crate) fn is_public_copy_path_in_cwd(fp: &str, cwd: Option<&Path>) -> bool {
    let norm_full = lexical_normalize_path(fp, cwd).to_ascii_lowercase();
    let base = norm_full.rsplit('/').next().unwrap_or(&norm_full);
    if [
        "/.gemini/antigravity/brain/",
        "/.vestige/",
        "/.claude/",
        "/.cursor/",
        "/.opencode/",
    ]
    .iter()
    .any(|frag| norm_full.contains(frag))
        || matches!(
            base,
            "agents.md"
                | "claude.md"
                | "gemini.md"
                | "handoff.md"
                | "plan.md"
                | "notes.md"
                | "experiment_log.md"
                | "skeptic_audit.md"
        )
        || base.ends_with("_plan.md")
        || base.ends_with("-plan.md")
    {
        return false;
    }

    let git_root = Path::new(&norm_full)
        .parent()
        .and_then(find_git_root_for_path)
        .or_else(|| cwd.and_then(find_git_root_for_path));
    let rel_for_folder_check = if let Some(root) = git_root {
        let nr = lexical_normalize_path(&root.to_string_lossy(), None)
            .trim_end_matches('/')
            .to_ascii_lowercase();
        if let Some(stripped) = norm_full.strip_prefix(&format!("{nr}/")) {
            format!("/{stripped}")
        } else {
            norm_full.clone()
        }
    } else if let Some(c) = cwd {
        let nc = lexical_normalize_path(&c.to_string_lossy(), None)
            .trim_end_matches('/')
            .to_ascii_lowercase();
        if let Some(stripped) = norm_full.strip_prefix(&format!("{nc}/")) {
            format!("/{stripped}")
        } else {
            norm_full.clone()
        }
    } else {
        norm_full.clone()
    };

    if ["/scratch/", "/appdata/local/temp/", "/tmp/"]
        .iter()
        .any(|frag| rel_for_folder_check.contains(frag))
    {
        return false;
    }
    Path::new(base).extension().is_some_and(|ext| {
        ["md", "mdx", "txt", "rst", "adoc"]
            .iter()
            .any(|e| ext.eq_ignore_ascii_case(e))
    }) || base.starts_with("readme")
        || base.starts_with("changelog")
        || rel_for_folder_check.contains("/docs/")
        || rel_for_folder_check.contains("/drafts/")
}

#[cfg_attr(not(test), allow(dead_code, reason = "short form used only by tests"))]
pub(super) fn is_public_copy_path(fp: &str) -> bool {
    let low = fp.replace('\\', "/").to_ascii_lowercase();
    let base = low.rsplit('/').next().unwrap_or(&low);
    // Internal scratch plans, agent-brain artifacts, temp files, and agent meta-rules are NOT public copy.
    if [
        "/.gemini/antigravity/brain/",
        "/.vestige/",
        "/.claude/",
        "/.cursor/",
        "/.opencode/",
        "/scratch/",
        "/appdata/local/temp/",
        "/tmp/",
    ]
    .iter()
    .any(|frag| low.contains(frag))
        || matches!(
            base,
            "agents.md"
                | "claude.md"
                | "gemini.md"
                | "handoff.md"
                | "plan.md"
                | "notes.md"
                | "experiment_log.md"
                | "skeptic_audit.md"
        )
        || base.ends_with("_plan.md")
        || base.ends_with("-plan.md")
    {
        return false;
    }
    Path::new(base).extension().is_some_and(|ext| {
        ["md", "mdx", "txt", "rst", "adoc"]
            .iter()
            .any(|e| ext.eq_ignore_ascii_case(e))
    }) || base.starts_with("readme")
        || base.starts_with("changelog")
        || low.contains("/docs/")
        || low.contains("/drafts/")
}

fn has_drive_prefix(s: &str) -> bool {
    s.as_bytes().first().is_some_and(u8::is_ascii_alphabetic) && s.as_bytes().get(1) == Some(&b':')
}

fn lexical_normalize_path(raw: &str, cwd: Option<&Path>) -> String {
    let raw_fwd = raw.trim().replace('\\', "/");
    let trimmed = raw_fwd.strip_prefix("//?/").unwrap_or(&raw_fwd).to_string();
    let combined = if trimmed.starts_with(['/', '~']) || has_drive_prefix(&trimmed) {
        trimmed
    } else if let Some(base) = cwd {
        let base_fwd = base.to_string_lossy().replace('\\', "/");
        let base_clean = base_fwd.strip_prefix("//?/").unwrap_or(&base_fwd);
        format!("{}/{}", base_clean.trim_end_matches('/'), trimmed)
    } else {
        trimmed
    };
    let leading_slash = combined.starts_with('/');
    let has_drive = has_drive_prefix(&combined);
    let mut parts: Vec<&str> = Vec::new();
    for seg in combined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.len() > usize::from(has_drive) && parts.last().copied() != Some("..") {
                    parts.pop();
                } else if !leading_slash && !has_drive {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    let lex = if leading_slash {
        format!("/{}", parts.join("/"))
    } else {
        parts.join("/")
    };
    if cwd.is_some() || leading_slash || has_drive {
        let mut probe = Path::new(&lex);
        let mut suffix = Vec::new();
        while !probe.exists() {
            let (Some(name), Some(parent)) = (probe.file_name(), probe.parent()) else {
                break;
            };
            suffix.push(name);
            probe = parent;
        }
        if probe.exists()
            && let Ok(mut canon) = std::fs::canonicalize(probe)
        {
            for comp in suffix.into_iter().rev() {
                canon.push(comp);
            }
            let s = canon.to_string_lossy().replace('\\', "/");
            return s.strip_prefix("//?/").unwrap_or(&s).to_string();
        }
    }
    lex.strip_prefix("//?/").unwrap_or(&lex).to_string()
}
