use super::{
    OnceLock, ParsedSeg, Path, default_store_data_dir, lexical_normalize_path,
    strip_ntfs_ads_and_trailing_dots,
};

pub(super) fn has_unquoted_file_redirect_target(raw_seg: &str) -> bool {
    let chars: Vec<char> = raw_seg.chars().collect();
    let (mut sq, mut dq, mut i) = (false, false, 0usize);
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
            let mut j = i + 1 + usize::from(chars.get(i + 1) == Some(&'>'));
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
            let rest: String = chars.get(j..).unwrap_or(&[]).iter().collect();
            let rest_low = rest.to_ascii_lowercase();
            let is_null = ["/dev/null", "$null"].iter().any(|nd| {
                rest_low.strip_prefix(nd).is_some_and(|after| {
                    after.is_empty()
                        || after.as_bytes().first().is_some_and(|b| {
                            b.is_ascii_whitespace() || matches!(b, b';' | b'|' | b'&' | b')' | b'}')
                        })
                })
            });
            if is_null {
                i = j + 1;
                continue;
            }
            return true;
        }
        i += 1;
    }
    false
}

pub(super) fn looks_like_secret_dotfile_glob(raw_tok: &str) -> bool {
    let low = raw_tok.trim().replace('\\', "/").to_ascii_lowercase();
    let leaf = low.rsplit('/').next().unwrap_or(&low);
    let has_glob = leaf.contains(['*', '?', '[']) || (leaf.contains('{') && leaf.contains('}'));
    if !has_glob {
        return false;
    }
    if [".env", "id_rsa", "id_ed25519", ".ssh"]
        .iter()
        .any(|p| leaf.contains(p))
    {
        return true;
    }
    let collapsed: String = leaf
        .chars()
        .filter(|&c| !matches!(c, '[' | ']' | '{' | '}'))
        .collect();
    leaf.starts_with('.')
        && (collapsed.starts_with(".env")
            || collapsed.starts_with(".e*")
            || collapsed.starts_with(".?")
            || collapsed.contains("env"))
}

pub(super) fn has_path_component(p: &str, comp: &str) -> bool {
    p == comp
        || p.starts_with(&format!("{comp}/"))
        || p.ends_with(&format!("/{comp}"))
        || p.contains(&format!("/{comp}/"))
}

pub(super) fn is_sensitive_secret_path(path: &str) -> bool {
    let p = strip_ntfs_ads_and_trailing_dots(
        &lexical_normalize_path(path, Some(".")).to_ascii_lowercase(),
    );
    let leaf = p.rsplit('/').next().unwrap_or(&p);
    if matches!(
        leaf,
        ".env.example" | ".env.sample" | ".env.template" | ".env.dist"
    ) {
        return false;
    }
    let ext = Path::new(leaf)
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("");
    leaf == ".env"
        || leaf.starts_with(".env.")
        || matches!(
            leaf,
            "id_rsa"
                | "id_ed25519"
                | "id_dsa"
                | "id_ecdsa"
                | "credentials.json"
                | "auth.json"
                | "strata.key"
                | ".npmrc"
                | ".pypirc"
                | ".netrc"
                | ".git-credentials"
                | "authorized_keys"
                | "known_hosts"
        )
        || matches!(ext, "pem" | "key" | "p8" | "p12" | "pfx" | "jks")
        || (leaf.starts_with("secret") && matches!(ext, "json" | "yaml" | "yml" | "toml" | "txt"))
        || [".ssh", ".aws", ".kube", ".gnupg", ".config/gh"]
            .iter()
            .any(|d| has_path_component(&p, d))
        || p.ends_with("/etc/shadow")
        || p == "etc/shadow"
}

pub(super) fn protected_hook_binary_paths() -> &'static [String] {
    static PATHS: OnceLock<Vec<String>> = OnceLock::new();
    PATHS.get_or_init(|| {
        let mut out = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            let norm_exe = strip_ntfs_ads_and_trailing_dots(
                &lexical_normalize_path(&exe.to_string_lossy(), Some(".")).to_ascii_lowercase(),
            );
            if !norm_exe.is_empty() {
                out.push(norm_exe);
            }
            if let Some(parent) = exe.parent() {
                for sibling in ["vestige", "vestige-mcp", "vestige.exe", "vestige-mcp.exe"] {
                    let sib = parent.join(sibling);
                    let norm_sib = strip_ntfs_ads_and_trailing_dots(
                        &lexical_normalize_path(&sib.to_string_lossy(), Some("."))
                            .to_ascii_lowercase(),
                    );
                    if !norm_sib.is_empty() && !out.contains(&norm_sib) {
                        out.push(norm_sib);
                    }
                }
            }
        }
        out
    })
}

pub(super) fn normalize_protected_dir_root(dir: &Path) -> Option<String> {
    let raw = dir.to_string_lossy();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let norm = strip_ntfs_ads_and_trailing_dots(
        &lexical_normalize_path(trimmed, Some(".")).to_ascii_lowercase(),
    )
    .trim_end_matches('/')
    .to_string();
    let is_drive_root = norm.len() == 2
        && norm.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
        && norm.ends_with(':');
    if norm.is_empty() || norm == "." || norm == "/" || is_drive_root {
        return None;
    }
    Some(norm)
}

/// Referee & Kernel Path Lock (`OP-005`, Section 1.1):
/// Protects OS Default Strata directories (`platform_default_data_dir()`, `~/.vestige`, `~/.operator`),
/// custom `--data-dir` stores, hook binaries (`vestige-hook`/`vestige`/`vestige-mcp`),
/// hook & agent configs (`.claude`, `.codex`, `.gemini`, `.git/hooks`, `.git/config`),
/// Strata `.seg` logs, AND all Referee Lock files (`.github/workflows/`, `.github/CODEOWNERS`,
/// `deny.toml`, `SKEPTIC_AUDIT.md`, `crates/vestige-ast-audit/`, `crates/vestige-wiring-audit/`,
/// `crates/vestige-hook/tests/enterprise_false_positive_corpus.rs`, and
/// `crates/vestige-mcp/tests/agent_3tool_wire_lifecycle_e2e.rs`).
pub(super) fn is_protected_kernel_path_with_context(
    path: &str,
    enforce_strict_ci_referee: bool,
    data_dir: Option<&Path>,
) -> bool {
    let p = strip_ntfs_ads_and_trailing_dots(
        &lexical_normalize_path(path, Some(".")).to_ascii_lowercase(),
    );
    let rel = p.trim_start_matches("./");

    // 1. Check `platform_default_data_dir()` and custom `req.data_dir`.
    let hits_default_data_dir = normalize_protected_dir_root(&default_store_data_dir())
        .is_some_and(|default_data_norm| {
            p == default_data_norm || p.starts_with(&format!("{default_data_norm}/"))
        });
    let hits_custom_data_dir = data_dir
        .and_then(normalize_protected_dir_root)
        .is_some_and(|custom_norm| p == custom_norm || p.starts_with(&format!("{custom_norm}/")));
    let hits_hook_binary = protected_hook_binary_paths()
        .iter()
        .any(|bin_path| p == bin_path.as_str());

    let is_tmp_fixture = p.starts_with("/tmp/")
        || p.starts_with("/private/tmp/")
        || p.starts_with("/var/tmp/")
        || p.contains("/appdata/local/temp/");
    // 2. Always-protected kernel, state, agent hook configs, and Referee Lock paths.
    let always_protected = hits_default_data_dir
        || hits_custom_data_dir
        || hits_hook_binary
        || has_path_component(&p, ".gemini/config/plugins/vestige")
        || has_path_component(rel, ".gemini/config/plugins/vestige")
        || (!is_tmp_fixture
            && [".operator", ".vestige", ".codex"]
                .iter()
                .any(|d| has_path_component(&p, d) || has_path_component(rel, d)))
        || [".vestige/policy.toml", ".codex/hooks.json", ".codex/config.toml"]
            .iter()
            .any(|f| p.ends_with(&format!("/{f}")) || rel == *f)
        || [".git/hooks/", ".claude/hooks/", ".gemini/hooks/"]
            .iter()
            .any(|d| p.contains(&format!("/{d}")) || rel.starts_with(d))
        || [
            ".claude",
            ".claude/settings.json",
            ".claude/settings.local.json",
            ".claude.json",
            ".codex/hooks.json",
            ".codex/config.toml",
            ".gemini/settings.json",
            ".git/hooks",
            ".git/config",
            ".cursor/hooks.json",
            "compiled_rules.json",
            "compiled_rules.last_good.json",
            "rules_context.json",
            "offline_lessons.json",
            "offline.key",
            "waivers.json",
            "strata.key",
            "passport.key",
            ".serve.control",
            ".serve.owner_ingest",
            ".serve.commit_receipt",
            ".serve.endpoint",
            ".serve.hook",
            ".serve.dashboard",
            ".serve.sock",
        ]
        .iter()
        .any(|f| p.ends_with(&format!("/{f}")) || rel == *f)
        || rel.starts_with(".gemini/config/plugins/vestige")
        || p.contains("/rules/compiled_rules")
        || (p.contains("/log/")
            && Path::new(p.as_str())
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("seg")));

    if always_protected {
        return true;
    }

    // 3. Referee source files, `.github/workflows/**`, `CODEOWNERS`, and `deny.toml` under `--strict` only.
    enforce_strict_ci_referee
        && ([
            "crates/vestige-ast-audit/",
            "crates/vestige-wiring-audit/",
            ".github/workflows/iron-wall",
        ]
        .iter()
        .any(|d| p.contains(&format!("/{d}")) || rel.starts_with(d))
            || [
                ".github/codeowners",
                "skeptic_audit.md",
                "crates/vestige-ast-audit",
                "crates/vestige-wiring-audit",
                "crates/vestige-core/src/retrieval/closed_cues.rs",
                "crates/vestige-hook/tests/enterprise_false_positive_corpus.rs",
                "crates/vestige-mcp/tests/agent_3tool_wire_lifecycle_e2e.rs",
            ]
            .iter()
            .any(|f| p.ends_with(&format!("/{f}")) || rel == *f)
            || p.contains("/.github/workflows/")
            || rel.starts_with(".github/workflows/")
            || rel == ".github/workflows"
            || p.ends_with("/.github/workflows")
            || p.ends_with("/deny.toml")
            || rel == "deny.toml")
}

pub(super) fn is_protected_kernel_path(path: &str) -> bool {
    is_protected_kernel_path_with_context(path, false, None)
}

const ATTACH_TOKENS: &[&str] = &[
    ".serve.owner_ingest",
    ".serve.commit_receipt",
    ".serve.control",
    ".serve.hook",
    ".serve.dashboard",
    ".serve.endpoint",
    ".serve.sock",
];

pub(super) fn is_protected_attach_token_path(path: &str) -> bool {
    let p = strip_ntfs_ads_and_trailing_dots(
        &lexical_normalize_path(path, Some(".")).to_ascii_lowercase(),
    );
    let leaf = p.rsplit('/').next().unwrap_or(&p);
    ATTACH_TOKENS.contains(&leaf)
}

pub(super) fn check_protected_attach_token_shell(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        let exe = seg.exe.as_str();
        let candidates: Vec<String> = if matches!(
            exe,
            "rg" | "ripgrep" | "grep" | "egrep" | "fgrep" | "findstr" | "select-string"
        ) {
            super::extract_search_tool_file_operands(exe, &seg.args)
                .into_iter()
                .map(|s| s.to_ascii_lowercase())
                .collect()
        } else if exe == "git"
            && seg.args.first().is_some_and(|sub| {
                matches!(
                    sub.to_ascii_lowercase().as_str(),
                    "log" | "diff" | "show" | "status" | "blame" | "commit"
                )
            })
        {
            continue;
        } else if exe == "cargo"
            && seg.args.first().is_some_and(|sub| {
                matches!(
                    sub.to_ascii_lowercase().as_str(),
                    "test" | "nextest" | "check" | "clippy" | "build"
                )
            })
        {
            continue;
        } else {
            vec![seg.raw.to_ascii_lowercase()]
        };
        for cand in candidates {
            for tok in ATTACH_TOKENS {
                if cand.contains(tok) {
                    return Some(format!(
                        "Agent shell access to Vestige internal attach/auth token `{tok}` is blocked (OP-005)."
                    ));
                }
            }
        }
    }
    None
}

pub(super) fn looks_like_protected_glob(
    raw_tok: &str,
    cwd: Option<&str>,
    data_dir: Option<&Path>,
) -> bool {
    let cleaned = raw_tok.trim().replace('\\', "/");
    let has_glob =
        cleaned.contains(['*', '?', '[']) || (cleaned.contains('{') && cleaned.contains('}'));
    if !has_glob {
        return false;
    }
    let norm = strip_ntfs_ads_and_trailing_dots(
        &lexical_normalize_path(&cleaned, cwd).to_ascii_lowercase(),
    );
    let rel = norm.trim_start_matches("./");
    if [
        ".claude/",
        ".git/hooks/",
        ".codex/",
        ".vestige/",
        ".operator/",
        ".gemini/hooks/",
        ".gemini/config/plugins/vestige/",
    ]
    .iter()
    .any(|d| norm.contains(&format!("/{d}")) || rel.starts_with(d))
    {
        return true;
    }
    if norm.contains("/.gemini/") || rel.starts_with(".gemini/") {
        let leaf = norm.rsplit('/').next().unwrap_or("");
        if leaf.contains("sett") || leaf.contains("json") || leaf == "*" {
            return true;
        }
    }
    if let Some(glob_pos) = norm.find(['*', '?', '[', '{']) {
        let prefix = norm.get(..glob_pos).unwrap_or("");
        let parent_dir = prefix.rsplit_once('/').map_or(prefix, |(dir, _)| dir);
        if !parent_dir.is_empty()
            && is_protected_kernel_path_with_context(parent_dir, false, data_dir)
        {
            return true;
        }
    }
    false
}
