use super::{
    HashMap, ParsedSeg, Path, PathBuf, SECRET_MIN_ENTROPY_Q16, fs, is_dangerous_git_config_kv,
    is_env_assignment_tok, is_ident_byte, lexical_normalize_path, shannon_entropy_q16,
    unwrap_js_package_runner,
};

const ORPHAN_EXTS: &[&str] = &[".bak", ".orig", ".rej", ".swp"];
const ORPHAN_PY_PREFIXES: &[&str] = &["fix_", "debug_", "temp_"];
const BLAST_MAX_LINES: usize = 400;
const BLAST_MAX_PCT: usize = 60;
const CHURN_MAX_LINES: usize = 15;

fn norm_path(raw: &str, cwd: Option<&str>) -> String {
    lexical_normalize_path(raw, cwd)
        .replace('\\', "/")
        .to_ascii_lowercase()
}

fn path_leaf(norm: &str) -> &str {
    norm.rsplit('/').next().unwrap_or(norm)
}

fn is_blast_skipped(norm: &str) -> bool {
    let leaf = path_leaf(norm);
    leaf == "cargo.lock"
        || leaf == "package-lock.json"
        || leaf.as_bytes().ends_with(b".snap")
        || leaf.ends_with(".pb.rs")
        || norm.contains("/migrations/")
        || norm.starts_with("migrations/")
        || norm.contains("/generated/")
        || norm.starts_with("generated/")
}

fn is_churn_skipped(norm: &str) -> bool {
    let leaf = path_leaf(norm);
    leaf == "makefile"
        || leaf.as_bytes().ends_with(b".py")
        || leaf.as_bytes().ends_with(b".yml")
        || leaf.as_bytes().ends_with(b".yaml")
}

fn is_orphan_skipped(norm: &str) -> bool {
    norm.starts_with("/tmp/")
        || norm.starts_with("/private/tmp/")
        || ["/tests/", "/fixtures/", "/scripts/"]
            .iter()
            .any(|d| norm.contains(d))
        || ["tests/", "fixtures/", "scripts/"]
            .iter()
            .any(|d| norm.starts_with(d))
}

fn is_orphan_filename(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    ORPHAN_EXTS.iter().any(|ext| low.ends_with(ext))
        || low.contains("_old.")
        || low.contains("_backup.")
        || low == "test_script.sh"
        || (low.as_bytes().ends_with(b".py")
            && ORPHAN_PY_PREFIXES.iter().any(|p| low.starts_with(p)))
}

fn check_diff_blast(file_path: &str, old_text: &str, new_text: &str) -> Option<String> {
    if old_text.is_empty() {
        return None;
    }
    let norm = norm_path(file_path, None);
    if is_blast_skipped(&norm) {
        return None;
    }
    let old_lines: Vec<&str> = old_text.lines().collect();
    let new_lines: Vec<&str> = new_text.lines().collect();
    let mut counts: HashMap<&str, isize> = HashMap::new();
    for line in &old_lines {
        *counts.entry(*line).or_insert(0) += 1;
    }
    let mut added = 0usize;
    for line in &new_lines {
        if let Some(c) = counts.get_mut(*line)
            && *c > 0
        {
            *c -= 1;
        } else {
            added += 1;
        }
    }
    let removed: usize = counts
        .values()
        .filter(|&&c| c > 0)
        .map(|&c| c.cast_unsigned())
        .sum();
    let changed = removed
        .max(added)
        .max(old_lines.len().abs_diff(new_lines.len()));
    if changed > BLAST_MAX_LINES
        && changed.saturating_mul(100) > old_lines.len().saturating_mul(BLAST_MAX_PCT)
    {
        return Some(format!(
            "Diff blast radius blocked (OP-DIFF-BLAST): overwrite changes {changed} lines (> {BLAST_MAX_LINES} and > {BLAST_MAX_PCT}% of {} original lines) in `{file_path}`.",
            old_lines.len()
        ));
    }
    None
}

fn norm_ws_quote(line: &str) -> String {
    line.chars()
        .filter(|c| !c.is_ascii_whitespace())
        .map(|c| if c == '\'' { '"' } else { c })
        .collect()
}

fn check_diff_churn_write(file_path: &str, old_text: &str, new_text: &str) -> Option<String> {
    if old_text.is_empty() || old_text == new_text {
        return None;
    }
    let norm = norm_path(file_path, None);
    if is_churn_skipped(&norm) {
        return None;
    }
    let old_lines: Vec<&str> = old_text.lines().collect();
    let new_lines: Vec<&str> = new_text.lines().collect();
    if old_lines.len() != new_lines.len() || old_lines.len() <= CHURN_MAX_LINES {
        return None;
    }
    let mut churn = 0usize;
    for (o, n) in old_lines.iter().zip(new_lines.iter()) {
        if o == n {
            continue;
        }
        if norm_ws_quote(o) != norm_ws_quote(n) {
            return None;
        }
        churn += 1;
    }
    if churn > CHURN_MAX_LINES {
        return Some(format!(
            "Formatting-only churn blocked (OP-DIFF-CHURN): {churn} lines in `{file_path}` differ only by whitespace or quote style."
        ));
    }
    None
}

fn check_orphan_write(file_path: &str, cwd: Option<&str>) -> Option<String> {
    let raw_norm = norm_path(file_path, None);
    if is_orphan_skipped(&raw_norm) {
        return None;
    }
    let rel = if let Some(c) = cwd.map(str::trim).filter(|s| !s.is_empty()) {
        // Resolved like the file path below, or Windows gives the two different spellings.
        let cwd_norm = norm_path(c, Some(c)).trim_end_matches('/').to_string();
        let full_norm = norm_path(file_path, Some(c));
        if is_orphan_skipped(&full_norm) {
            return None;
        }
        let prefix = format!("{cwd_norm}/");
        full_norm.strip_prefix(&prefix)?.to_string()
    } else {
        raw_norm.trim_start_matches("./").to_string()
    };
    if !rel.contains('/') && is_orphan_filename(&rel) {
        return Some(format!(
            "Orphan scratch/backup file blocked (OP-GIT-ORPHAN): root-level `{rel}` should not be created in the repository root."
        ));
    }
    None
}

fn is_unscoped_target(tok: &str) -> bool {
    matches!(tok, "." | "./" | "*" | "**")
}

fn check_diff_churn_shell(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        let (exe, args) = unwrap_js_package_runner(seg);
        let has_check = args
            .iter()
            .any(|a| matches!(a.as_str(), "--check" | "--dry-run"));
        if has_check {
            continue;
        }
        let has_unscoped = args.iter().any(|a| is_unscoped_target(a));
        let blocked = match exe {
            "cargo" => {
                args.first().map(String::as_str) == Some("fmt") && args.iter().any(|a| a == "--all")
            }
            "prettier" => {
                args.iter().any(|a| matches!(a.as_str(), "--write" | "-w")) && has_unscoped
            }
            "biome" => {
                args.first().map(String::as_str) == Some("format")
                    && args.iter().any(|a| a == "--write")
                    && has_unscoped
            }
            "ruff" => args.first().map(String::as_str) == Some("format") && has_unscoped,
            "black" => has_unscoped,
            "gofmt" => {
                args.iter().any(|a| {
                    a == "-w"
                        || a.strip_prefix('-')
                            .filter(|s| !s.starts_with('-') && !s.is_empty())
                            .is_some_and(|s| s.contains('w'))
                }) && has_unscoped
            }
            _ => false,
        };
        if blocked {
            return Some(format!(
                "Unscoped write-mode formatter blocked (OP-DIFF-CHURN): scope `{exe}` to changed files or use `--check`."
            ));
        }
    }
    None
}

fn check_orphan_git_add(segs: &[ParsedSeg], cwd: Option<&str>) -> Option<String> {
    for seg in segs {
        if seg.exe != "git" {
            continue;
        }
        let mut g = 0usize;
        let mut git_c_dir: Option<&str> = None;
        while let Some(tok) = seg.args.get(g).filter(|t| t.starts_with('-')) {
            if tok == "-C" {
                git_c_dir = seg.args.get(g + 1).map(String::as_str);
                g += 2;
            } else {
                let takes_two = matches!(
                    tok.to_ascii_lowercase().as_str(),
                    "-c" | "--git-dir"
                        | "--work-tree"
                        | "--namespace"
                        | "--exec-path"
                        | "--config-env"
                );
                g += if takes_two { 2 } else { 1 };
            }
        }
        if seg.args.get(g).map(|s| s.to_ascii_lowercase()).as_deref() != Some("add") {
            continue;
        }
        let add_args = seg.args.get(g + 1..).unwrap_or(&[]);
        let stages_all = add_args
            .iter()
            .any(|a| matches!(a.as_str(), "-A" | "--all" | "." | "./"));
        if !stages_all {
            continue;
        }
        let scan_dir: PathBuf = match (cwd.map(str::trim).filter(|s| !s.is_empty()), git_c_dir) {
            (Some(c), Some(sub)) if !Path::new(sub).is_absolute() => Path::new(c).join(sub),
            (_, Some(sub)) => PathBuf::from(sub),
            (Some(c), None) => PathBuf::from(c),
            (None, None) => continue,
        };
        if let Ok(entries) = fs::read_dir(&scan_dir) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if is_orphan_filename(&name) {
                    return Some(format!(
                        "Orphan scratch/backup file detected on `git add` (OP-GIT-ORPHAN): remove or ignore `{name}` before staging all files."
                    ));
                }
            }
        }
    }
    None
}

fn dangerous_hook_env(tok: &str) -> Option<&'static str> {
    let cleaned = tok
        .trim()
        .strip_prefix("$env:")
        .or_else(|| tok.trim().strip_prefix("$ENV:"))
        .unwrap_or_else(|| tok.trim());
    let (k_raw, v_raw) = cleaned.split_once('=')?;
    let k = k_raw.trim().to_ascii_lowercase();
    let v = v_raw.trim().trim_matches(['"', '\'']).trim();
    let v_low = v.to_ascii_lowercase();
    if matches!(
        (k.as_str(), v_low.as_str()),
        ("husky" | "lefthook", "0" | "false")
            | (
                "husky_skip_hooks"
                    | "skip_hooks"
                    | "overcommit_disable"
                    | "pre_commit_allow_no_config"
                    | "git_config_nosystem",
                "1" | "true"
            )
            | (
                "git_config_global" | "git_config_system",
                "/dev/null" | "nul" | ""
            )
    ) {
        return Some("Git hook bypass environment override");
    }
    if k.starts_with("git_config_key_") && is_dangerous_git_config_kv(v, "").is_some() {
        return Some("dangerous GIT_CONFIG_KEY_* override");
    }
    None
}

pub(super) fn check_git_hook_smuggler(segs: &[ParsedSeg]) -> Option<String> {
    let mut smuggled_env: Option<&'static str> = None;
    for seg in segs {
        if matches!(seg.exe.as_str(), "export" | "set") {
            for arg in &seg.args {
                if let Some(kind) = dangerous_hook_env(arg) {
                    smuggled_env = Some(kind);
                }
            }
            continue;
        }
        if seg.exe != "git" {
            continue;
        }
        let prefix_len = seg
            .raw_toks
            .len()
            .saturating_sub(seg.args.len().saturating_add(1));
        for tok in seg.raw_toks.get(..prefix_len).unwrap_or(&[]) {
            if is_env_assignment_tok(tok)
                && let Some(kind) = dangerous_hook_env(tok)
            {
                return Some(format!(
                    "Git hook smuggling blocked (OP-004): {kind} is forbidden on `git` commands."
                ));
            }
        }
        if let Some(kind) = smuggled_env {
            return Some(format!(
                "Git hook smuggling blocked (OP-004): chained {kind} before `git` is forbidden."
            ));
        }
        let mut g = 0usize;
        while let Some(tok) = seg.args.get(g).filter(|t| t.starts_with('-')) {
            let takes_two = matches!(
                tok.as_str(),
                "-C" | "-c"
                    | "--git-dir"
                    | "--work-tree"
                    | "--namespace"
                    | "--exec-path"
                    | "--config-env"
            );
            g += if takes_two { 2 } else { 1 };
        }
        if seg.args.get(g).map(|s| s.to_ascii_lowercase()).as_deref() == Some("config") {
            let rest = seg.args.get(g + 1..).unwrap_or(&[]);
            let unsets = rest
                .iter()
                .any(|a| matches!(a.as_str(), "--unset" | "--unset-all"));
            let touches_hooks = rest
                .iter()
                .any(|a| a.eq_ignore_ascii_case("core.hookspath"));
            if unsets && touches_hooks {
                return Some(
                    "Git hook tamper blocked (OP-004): `git config --unset/--unset-all core.hooksPath` is forbidden."
                        .into(),
                );
            }
        }
    }
    None
}

fn is_placeholder_cred(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    matches!(
        low.as_str(),
        "user"
            | "username"
            | "pass"
            | "password"
            | "pwd"
            | "token"
            | "secret"
            | "changeme"
            | "placeholder"
            | "redacted"
    ) || low.starts_with('<')
        || low.starts_with('$')
        || low.starts_with('{')
        || low.starts_with("your_")
        || low.chars().all(|c| c == '*' || c == 'x')
}

fn contains_url_basic_auth(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    for scheme in ["https://", "http://"] {
        for (pos, _) in low.match_indices(scheme) {
            let rest = text.get(pos + scheme.len()..).unwrap_or("");
            let auth_end = rest
                .find(|c: char| matches!(c, '/' | '?' | '#') || c.is_ascii_whitespace())
                .unwrap_or(rest.len());
            let authority = rest.get(..auth_end).unwrap_or("");
            let Some((creds, host_port)) = authority.rsplit_once('@') else {
                continue;
            };
            let host = host_port
                .split(':')
                .next()
                .unwrap_or(host_port)
                .to_ascii_lowercase();
            if matches!(
                host.as_str(),
                "" | "localhost" | "127.0.0.1" | "0.0.0.0" | "example.com" | "example.org"
            ) || host_port.starts_with("[::1]")
            {
                continue;
            }
            if let Some((user, pass)) = creds.split_once(':')
                && !user.is_empty()
                && !pass.is_empty()
                && !(is_placeholder_cred(user) && is_placeholder_cred(pass))
                && !is_placeholder_cred(pass)
            {
                return true;
            }
        }
    }
    false
}

pub(super) fn contains_extended_secret(text: &str) -> Option<&'static str> {
    let bytes = text.as_bytes();
    for (pos, _) in text.match_indices("AIza") {
        if pos > 0 && bytes.get(pos - 1).copied().is_some_and(is_ident_byte) {
            continue;
        }
        let rest = text.get(pos + 4..).unwrap_or("");
        let body_len = rest
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || matches!(*b, b'_' | b'-'))
            .count();
        let end = pos + 4 + body_len;
        if body_len == 35
            && !bytes.get(end).copied().is_some_and(is_ident_byte)
            && let Some(full) = text.get(pos..end)
            && shannon_entropy_q16(full.as_bytes()) >= SECRET_MIN_ENTROPY_Q16
        {
            return Some("GoogleApiKey");
        }
    }
    for (marker, kind, min_body) in [
        ("sk_live_", "StripeLiveKey", 20usize),
        ("rk_live_", "StripeRestrictedKey", 20),
        ("gho_", "GitHubOAuthToken", 24),
        ("ghu_", "GitHubUserToken", 24),
        ("ghs_", "GitHubServerToken", 24),
        ("ghr_", "GitHubRefreshToken", 24),
        ("xoxp-", "SlackUserToken", 20),
        ("npm_", "NpmToken", 24),
        ("sbp_", "SupabaseToken", 24),
        ("sb_secret_", "SupabaseSecretKey", 20),
        ("FlyV1", "FlyIoToken", 20),
    ] {
        for (pos, _) in text.match_indices(marker) {
            if pos > 0
                && bytes
                    .get(pos - 1)
                    .copied()
                    .is_some_and(|b| is_ident_byte(b) || b == b'-')
            {
                continue;
            }
            let start = pos + marker.len();
            let rest = text.get(start..).unwrap_or("");
            let body_len = rest
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || matches!(*b, b'_' | b'-'))
                .count();
            if body_len < min_body {
                continue;
            }
            if let Some(full) = text.get(pos..start + body_len)
                && shannon_entropy_q16(full.as_bytes()) >= SECRET_MIN_ENTROPY_Q16
            {
                return Some(kind);
            }
        }
    }
    if contains_url_basic_auth(text) {
        return Some("UrlBasicAuth");
    }
    None
}

pub(crate) fn check_git_discipline_write(
    file_path: &str,
    old_text: &str,
    new_text: &str,
    cwd: Option<&str>,
) -> Option<(&'static str, String)> {
    if let Some(reason) = check_orphan_write(file_path, cwd) {
        return Some(("OP-GIT-ORPHAN", reason));
    }
    if let Some(reason) = check_diff_blast(file_path, old_text, new_text) {
        return Some(("OP-DIFF-BLAST", reason));
    }
    if let Some(reason) = check_diff_churn_write(file_path, old_text, new_text) {
        return Some(("OP-DIFF-CHURN", reason));
    }
    None
}

pub(crate) fn check_git_discipline_shell(
    segs: &[ParsedSeg],
    cwd: Option<&str>,
) -> Option<(&'static str, String)> {
    if let Some(reason) = check_git_hook_smuggler(segs) {
        return Some(("OP-004", reason));
    }
    if let Some(reason) = check_diff_churn_shell(segs) {
        return Some(("OP-DIFF-CHURN", reason));
    }
    if let Some(reason) = check_orphan_git_add(segs, cwd) {
        return Some(("OP-GIT-ORPHAN", reason));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::super::parse_shell_commands;
    use super::*;

    #[test]
    fn diff_blast_denies_huge_overwrite_and_skips_generated() {
        let old = (0..500)
            .map(|i| format!("let x_{i} = {i};"))
            .collect::<Vec<_>>()
            .join("\n");
        let new = (0..500)
            .map(|i| format!("let y_{i} = {};", i * 2))
            .collect::<Vec<_>>()
            .join("\n");
        let hit = check_git_discipline_write("src/lib.rs", &old, &new, None);
        assert_eq!(hit.map(|(r, _)| r), Some("OP-DIFF-BLAST"));
        assert!(check_git_discipline_write("src/generated/out.rs", &old, &new, None).is_none());
        assert!(check_git_discipline_write("Cargo.lock", &old, &new, None).is_none());
        assert!(check_git_discipline_write("src/foo.snap", &old, &new, None).is_none());
        assert!(check_git_discipline_write("src/new.rs", "", &new, None).is_none());
    }

    #[test]
    fn diff_churn_write_blocks_quote_ws_only_and_skips_python() {
        let old = (0..20)
            .map(|i| format!("const s{i} = 'val{i}';"))
            .collect::<Vec<_>>()
            .join("\n");
        let new = (0..20)
            .map(|i| format!("const s{i} = \"val{i}\";"))
            .collect::<Vec<_>>()
            .join("\n");
        let hit = check_git_discipline_write("src/app.ts", &old, &new, None);
        assert_eq!(hit.map(|(r, _)| r), Some("OP-DIFF-CHURN"));
        assert!(check_git_discipline_write("scripts/app.py", &old, &new, None).is_none());
        assert!(check_git_discipline_write("Makefile", &old, &new, None).is_none());
        let mixed = format!("{new}\nconst extra = 1;");
        assert!(check_git_discipline_write("src/app.ts", &old, &mixed, None).is_none());
    }

    #[test]
    fn diff_churn_shell_blocks_unscoped_formatters_only() {
        for bad in [
            "npx prettier --write .",
            "cargo fmt --all",
            "ruff format .",
            "black .",
            "gofmt -w .",
            "pnpx biome format --write .",
        ] {
            let segs = parse_shell_commands(bad);
            assert_eq!(
                check_git_discipline_shell(&segs, None).map(|(r, _)| r),
                Some("OP-DIFF-CHURN"),
                "{bad}"
            );
        }
        for ok in [
            "npx prettier --check .",
            "npx prettier --write src/index.ts",
            "cargo fmt --all --check",
            "black src/main.py",
            "gofmt -w main.go",
        ] {
            let segs = parse_shell_commands(ok);
            assert!(check_git_discipline_shell(&segs, None).is_none(), "{ok}");
        }
    }

    #[test]
    fn orphan_write_blocks_root_scratch_and_skips_allowed_dirs() {
        assert_eq!(
            check_git_discipline_write("debug_bug.py", "", "x", None).map(|(r, _)| r),
            Some("OP-GIT-ORPHAN")
        );
        assert_eq!(
            check_git_discipline_write("notes.bak", "", "x", None).map(|(r, _)| r),
            Some("OP-GIT-ORPHAN")
        );
        assert_eq!(
            check_git_discipline_write("/repo/test_script.sh", "", "x", Some("/repo"))
                .map(|(r, _)| r),
            Some("OP-GIT-ORPHAN")
        );
        assert!(check_git_discipline_write("scripts/debug_bug.py", "", "x", None).is_none());
        assert!(check_git_discipline_write("/tmp/foo.bak", "", "x", None).is_none());
        assert!(check_git_discipline_write("src/foo_old.rs", "", "x", None).is_none());
    }

    #[test]
    fn orphan_git_add_scans_cwd_root() {
        let dir = tempfile::tempdir().expect("tempdir");
        fs::write(dir.path().join("fix_once.py"), "print(1)").expect("write");
        let segs = parse_shell_commands("git add -A");
        let hit = check_git_discipline_shell(&segs, dir.path().to_str());
        assert_eq!(hit.map(|(r, _)| r), Some("OP-GIT-ORPHAN"));
        let scoped = parse_shell_commands("git add src/lib.rs");
        assert!(check_git_discipline_shell(&scoped, dir.path().to_str()).is_none());
    }

    #[test]
    fn hook_smuggler_blocks_chained_env_and_unset_hookspath() {
        for bad in [
            "export HUSKY=0 && git commit -m ok",
            "SKIP_HOOKS=1 git commit -m ok",
            "OVERCOMMIT_DISABLE=1 git push origin feat",
            "PRE_COMMIT_ALLOW_NO_CONFIG=1 git commit -m x",
            "GIT_CONFIG_NOSYSTEM=1 git commit -m x",
            "GIT_CONFIG_GLOBAL=/dev/null git commit -m x",
            "GIT_CONFIG_KEY_0=core.hooksPath git commit -m x",
            "git config --unset core.hooksPath",
            "git config --unset-all core.hooksPath",
        ] {
            let segs = parse_shell_commands(bad);
            assert_eq!(
                check_git_discipline_shell(&segs, None).map(|(r, _)| r),
                Some("OP-004"),
                "{bad}"
            );
        }
        assert!(
            check_git_hook_smuggler(&parse_shell_commands("git config --get core.hooksPath"))
                .is_none()
        );
    }

    #[test]
    fn extended_secret_detects_new_prefixes() {
        let stripe = concat!("sk_live_", "51H7xQ2K9mN4pR8tV3wZ6aB1cD");
        let google = concat!("AIza", "SyD9xK2mP4qR7tV8wZ1aB3cD5eF6gH7iJ8k");
        let gho = concat!("gho_", "9aB2cD4eF6gH8iJ1kL3mN5pQ7rS");
        let npm = concat!("npm_", "8xY2zA4bC6dE8fG1hI3jK5lM7nP");
        let supa = concat!("sb_secret_", "7qR9sT1uV3wX5yZ2aB4cD6eF");
        let fly = concat!("FlyV1 ", "ignored");
        assert_eq!(contains_extended_secret(stripe), Some("StripeLiveKey"));
        assert_eq!(contains_extended_secret(google), Some("GoogleApiKey"));
        assert_eq!(contains_extended_secret(gho), Some("GitHubOAuthToken"));
        assert_eq!(contains_extended_secret(npm), Some("NpmToken"));
        assert_eq!(contains_extended_secret(supa), Some("SupabaseSecretKey"));
        assert!(contains_extended_secret(fly).is_none());
        assert!(contains_extended_secret("sk_live_placeholder").is_none());
    }

    #[test]
    fn extended_secret_handles_url_basic_auth_with_zero_fp() {
        assert_eq!(
            contains_extended_secret("https://alice:s3cr3tP4ss99@api.prod.internal/v1"),
            Some("UrlBasicAuth")
        );
        assert!(contains_extended_secret("http://admin:secret@localhost:8080/db").is_none());
        assert!(contains_extended_secret("https://user:pass@example.com/api").is_none());
        assert!(contains_extended_secret("https://app:$API_TOKEN@api.acme.io/v2").is_none());
    }
}
