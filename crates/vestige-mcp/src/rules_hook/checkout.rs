//! Which repo a folder belongs to.

use std::path::{Path, PathBuf};
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Checkout {
    pub(super) toplevel: PathBuf,
    common_dir: Option<PathBuf>,
}

pub(super) fn find_checkout(cwd: &Path) -> Option<Checkout> {
    for dir in cwd.ancestors() {
        let dot_git = dir.join(".git");
        if dot_git.is_dir() {
            return Some(Checkout {
                toplevel: dir.to_path_buf(),
                common_dir: Some(dot_git),
            });
        }
        if dot_git.is_file() {
            return Some(Checkout {
                toplevel: dir.to_path_buf(),
                common_dir: linked_common_dir(dir, &dot_git),
            });
        }
    }
    None
}

pub(super) fn linked_common_dir(toplevel: &Path, dot_git_file: &Path) -> Option<PathBuf> {
    let text = std::fs::read_to_string(dot_git_file).ok()?;
    let gitdir = text
        .lines()
        .find_map(|line| line.trim().strip_prefix("gitdir:"))?
        .trim();
    let gitdir = toplevel.join(gitdir);
    Some(match std::fs::read_to_string(gitdir.join("commondir")) {
        Ok(common) => gitdir.join(common.trim()),
        Err(_) => gitdir,
    })
}

pub(super) fn repo_name(cwd: &Path, checkout: Option<&Checkout>) -> Option<String> {
    let Some(checkout) = checkout else {
        return folder_name(cwd);
    };
    if let Some(common) = &checkout.common_dir {
        if let Some(name) = origin_name(&common.join("config")) {
            return Some(name);
        }
        let common = normalize(common);
        if common.file_name().is_some_and(|name| name == ".git")
            && let Some(name) = common.parent().and_then(folder_name)
        {
            return Some(name);
        }
    }
    folder_name(&checkout.toplevel)
}

pub(super) fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            other => out.push(other),
        }
    }
    out
}

pub(super) fn folder_name(path: &Path) -> Option<String> {
    path.file_name()
        .and_then(|name| name.to_str())
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_string)
}

pub(super) fn origin_name(config: &Path) -> Option<String> {
    let text = std::fs::read_to_string(config).ok()?;
    let mut in_origin = false;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            in_origin = line == "[remote \"origin\"]";
            continue;
        }
        if !in_origin {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim() != "url" {
            continue;
        }
        let url = value.trim().trim_end_matches('/');
        let last = url.rsplit(['/', ':', '\\']).next()?;
        let name = last.strip_suffix(".git").unwrap_or(last).trim();
        if !name.is_empty() {
            return Some(name.to_string());
        }
    }
    None
}
