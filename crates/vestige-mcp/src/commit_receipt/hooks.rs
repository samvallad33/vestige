use super::{
    DIFF_CACHED_FLAGS, HOOK_MARK, Path, ReceiptStore, git, git_hex_rev, open_stops, prefix_str,
    staged_added_lines_checked, staged_is_docs_only,
};

pub fn pre_commit(
    store: Option<&ReceiptStore>,
    data_dir: &Path,
    repo: &Path,
    window: &str,
) -> Vec<String> {
    let mut problems = Vec::new();
    let mut diff_failed = false;
    match staged_added_lines_checked(repo) {
        Ok(added) => {
            for (path, text) in added {
                let mut kinds: Vec<&'static str> = Vec::new();
                for f in vestige_core::scan_secrets(&text) {
                    if f.blocks_ingestion() && !kinds.contains(&f.kind.as_str()) {
                        kinds.push(f.kind.as_str());
                    }
                }
                for kind in kinds {
                    problems.push(format!("secret scan: a {kind} is staged in {path}"));
                }
            }
        }
        Err(err) => {
            diff_failed = true;
            problems.push(format!("staged diff check failed (fail-closed): {err}"));
        }
    }
    for stop in open_stops(repo, window) {
        problems.push(format!("open Operator stop: {stop}"));
    }
    match git(repo, DIFF_CACHED_FLAGS) {
        Some(staged_diff) if !staged_diff.trim().is_empty() => {
            let (_, zombies) =
                crate::tools::causal_frontier::git_native_zombie_matches(repo, &staged_diff);
            for z in zombies {
                let rev = z
                    .get("reverted_commit")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("?");
                let by = z
                    .get("reverted_by_commit")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("?");
                problems.push(format!(
                    "zombie regression: staged diff matches canonical git patch-id of reverted commit {} (reverted by {})",
                    prefix_str(rev, 8),
                    prefix_str(by, 8)
                ));
            }
        }
        None if !diff_failed => {
            problems.push(
                "staged diff check failed (fail-closed): git diff --cached returned an error"
                    .to_string(),
            );
        }
        Some(_) | None => {}
    }
    let cfg = crate::tools::reflex::config_for(data_dir, Some(repo));
    if !cfg.commands.is_empty() && !staged_is_docs_only(repo) {
        let tree = git_hex_rev(repo, &["write-tree"]);
        let witnessed = match (store, tree.as_deref()) {
            (Some(store), Some(t)) => !store.tag_ids(&format!("tree-{t}")).is_empty(),
            _ => false,
        };
        if !witnessed {
            problems.push(format!(
                "no prove witness for the staged tree {}: run one of [{}] on exactly this change first",
                tree.as_deref().unwrap_or("?"),
                cfg.commands.join(", ")
            ));
        }
    }
    problems
}

pub(super) fn is_rfc822_git_trailer(line: &str) -> bool {
    let Some((key, val)) = line.split_once(':') else {
        return false;
    };
    !key.is_empty()
        && !val.trim().is_empty()
        && key.contains('-')
        && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

pub fn commit_msg_problems(msg_file: &Path) -> Vec<String> {
    let Ok(raw) = std::fs::read_to_string(msg_file) else {
        return vec![format!(
            "cannot read commit message file `{}`",
            msg_file.display()
        )];
    };
    let mut trimmed_lines: Vec<&str> = Vec::new();
    for raw_line in raw.lines() {
        let t = raw_line.trim();
        if t.starts_with("# ------------------------ >8 ------------------------") {
            break;
        }
        if !t.is_empty() && !t.starts_with('#') {
            trimmed_lines.push(t);
        }
    }
    // Strip trailing RFC-822 git trailers only from lines after line 0 so single-line
    // subjects like `ENG-1423: fix race` or `vestige-mcp: fix` are NEVER stripped.
    while trimmed_lines.len() > 1
        && trimmed_lines
            .last()
            .is_some_and(|l| is_rfc822_git_trailer(l))
    {
        trimmed_lines.pop();
    }
    let Some(&subject) = trimmed_lines.first() else {
        return vec!["empty commit message: explain what changed and why".to_string()];
    };
    if !subject.chars().any(char::is_alphanumeric) {
        return vec!["empty commit message: subject must contain alphanumeric text".to_string()];
    }
    let is_merge_amend = msg_file.parent().is_some_and(|git_dir| {
        std::process::Command::new("git")
            .arg("--git-dir")
            .arg(git_dir)
            .args(["rev-list", "--parents", "-n", "1", "HEAD"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .is_some_and(|o| String::from_utf8_lossy(&o.stdout).split_whitespace().count() >= 3)
    });
    let is_real_merge = msg_file
        .parent()
        .is_some_and(|p| p.join("MERGE_HEAD").exists())
        || is_merge_amend;
    if !is_real_merge && subject.starts_with("Merge ") {
        return vec!["fake merge commit message rejected: no MERGE_HEAD present".to_string()];
    }
    let word_count: usize = trimmed_lines
        .iter()
        .map(|l| l.split_whitespace().count())
        .sum();
    if !is_real_merge && word_count < 2 {
        return vec!["commit message too brief: explain what changed and why (at least 2 words after stripping trailers/scissors)".to_string()];
    }
    Vec::new()
}

pub(super) fn hook_script(kind: &str, exe: &Path, data_dir: Option<&Path>) -> String {
    let exe = exe
        .display()
        .to_string()
        .replace('\\', "/")
        .replace('\'', "'\\''");
    let data_dir_line = data_dir.map_or_default(|d| {
        let escaped = d
            .display()
            .to_string()
            .replace('\\', "/")
            .replace('\'', "'\\''");
        format!("VESTIGE_HOOK_DATA_DIR='{escaped}'\n")
    });
    let data_dir_flag = if data_dir.is_some() {
        " --data-dir \"$VESTIGE_HOOK_DATA_DIR\""
    } else {
        ""
    };
    let chain_pre_vestige = format!(
        "PRE_VESTIGE=\"$(dirname \"$0\")/{kind}.pre-vestige\"\n\
         if [ -x \"$PRE_VESTIGE\" ]; then\n\
         \x20 \"$PRE_VESTIGE\" \"$@\" || exit $?\n\
         elif [ -f \"$PRE_VESTIGE\" ]; then\n\
         \x20 sh \"$PRE_VESTIGE\" \"$@\" || exit $?\n\
         fi\n"
    );
    let tail = match kind {
        "pre-commit" => format!(
            "if [ ! -x \"$VESTIGE_BIN\" ] && [ ! -f \"$VESTIGE_BIN\" ]; then\n  echo \"vestige pre-commit: $VESTIGE_BIN not found; commit refused\" >&2\n  exit 1\nfi\nexec \"$VESTIGE_BIN\"{data_dir_flag} hook pre-commit --repo \"$(git rev-parse --show-toplevel)\"\n"
        ),
        "commit-msg" | "applypatch-msg" => format!(
            "if [ ! -x \"$VESTIGE_BIN\" ] && [ ! -f \"$VESTIGE_BIN\" ]; then\n  echo \"vestige commit-msg: $VESTIGE_BIN not found; commit refused\" >&2\n  exit 1\nfi\nexec \"$VESTIGE_BIN\"{data_dir_flag} hook commit-msg --file \"$1\" --repo \"$(git rev-parse --show-toplevel)\"\n"
        ),
        "pre-push" => format!(
            "REPO_ROOT=\"$(git rev-parse --show-toplevel)\"\n\
if [ -f \"$REPO_ROOT/.vestige/trusted-keys\" ]; then\n\
  if [ ! -x \"$VESTIGE_BIN\" ] && [ ! -f \"$VESTIGE_BIN\" ]; then\n    echo \"vestige pre-push: $VESTIGE_BIN not found; push refused\" >&2\n    exit 1\n  fi\n\
  exec \"$VESTIGE_BIN\"{data_dir_flag} verify-proof --repo \"$REPO_ROOT\" --trust-file \"$REPO_ROOT/.vestige/trusted-keys\"\n\
fi\n\
exit 0\n"
        ),
        _ => format!(
            "[ -x \"$VESTIGE_BIN\" ] || [ -f \"$VESTIGE_BIN\" ] || exit 0\n\"$VESTIGE_BIN\"{data_dir_flag} hook post-commit --repo \"$(git rev-parse --show-toplevel)\" || true\n"
        ),
    };
    format!(
        "#!/bin/sh\n{HOOK_MARK} ({kind}), installed by `vestige init --git-hooks`.\n{chain_pre_vestige}VESTIGE_BIN='{exe}'\n{data_dir_line}{tail}"
    )
}

pub(super) fn current_install_data_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("VESTIGE_DATA_DIR")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(vestige_core::data_dir::default_data_dir)
}

pub fn install_git_hooks(repo: &Path, exe: &Path, force: bool) -> Result<Vec<String>, String> {
    let data_dir = current_install_data_dir();
    install_git_hooks_for_data_dir(repo, exe, data_dir.as_deref(), force)
}

pub fn install_git_hooks_for_data_dir(
    repo: &Path,
    exe: &Path,
    data_dir: Option<&Path>,
    _force: bool,
) -> Result<Vec<String>, String> {
    let hooks = git(repo, &["rev-parse", "--git-path", "hooks"])
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .ok_or_else(|| format!("{} is not a git repository", repo.display()))?;
    let hooks = if Path::new(&hooks).is_absolute() {
        std::path::PathBuf::from(hooks)
    } else {
        repo.join(hooks)
    };
    std::fs::create_dir_all(&hooks).map_err(|e| e.to_string())?;
    let mut done = Vec::new();
    for kind in [
        "pre-commit",
        "commit-msg",
        "applypatch-msg",
        "post-commit",
        "post-rewrite",
        "pre-push",
    ] {
        let path = hooks.join(kind);
        let backup = hooks.join(format!("{kind}.pre-vestige"));
        let body = hook_script(kind, exe, data_dir);
        if let Ok(existing) = std::fs::read_to_string(&path) {
            if existing == body {
                done.push(format!("{} unchanged", path.display()));
                continue;
            }
            if !existing.contains(HOOK_MARK) && !backup.exists() {
                std::fs::rename(&path, &backup).map_err(|e| e.to_string())?;
            }
        }
        std::fs::write(&path, &body).map_err(|e| e.to_string())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
                .map_err(|e| e.to_string())?;
        }
        done.push(format!("{} installed", path.display()));
    }
    Ok(done)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hook_script_hard_pins_data_dir_without_env_override() {
        let exe = Path::new(r"C:\Users\Sam\.cargo\bin\vestige.exe");
        let default_dir = vestige_core::data_dir::default_data_dir()
            .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Users\Sam\.vestige\store"));
        let script = hook_script("post-commit", exe, Some(&default_dir));
        let expected_dir = default_dir.display().to_string().replace('\\', "/");
        assert!(
            script.contains(&format!("VESTIGE_HOOK_DATA_DIR='{expected_dir}'")),
            "expected hard-pinned VESTIGE_HOOK_DATA_DIR, got:\n{script}"
        );
        assert!(
            script.contains(" --data-dir \"$VESTIGE_HOOK_DATA_DIR\""),
            "expected unconditional --data-dir flag, got:\n{script}"
        );
        assert!(
            !script.contains("VESTIGE_DATA_DIR:-"),
            "must not allow VESTIGE_DATA_DIR env fallback, got:\n{script}"
        );
    }
}
