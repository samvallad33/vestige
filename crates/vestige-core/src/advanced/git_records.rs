//! Commit records — parse `git log -p` output into structured `git-commit` memory records.

use super::retroactive_backfill::is_version_token;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write as _;

use chrono::{DateTime, Utc};

pub const COMMIT_TAG: &str = "git-commit";
pub const SOURCE_SYSTEM: &str = "git";
pub const GIT_LOG_PRETTY: &str = "%x1e%H%x1f%aI%x1f%P%x1f%s%x1f%b%x1d";

const RECORD_SEP: char = '\u{1e}';
const UNIT_SEP: char = '\u{1f}';
const MAX_FILES: usize = 50;
const MAX_SYMBOLS: usize = 40;
const MAX_FIXES: usize = 16;
const MAX_LOCK_BUMPS: usize = 200;
const MAX_HUNKS: usize = 200;
const MAX_HUNK_LINE: usize = 400;
const MAX_IMPORTS: usize = 40;

/// One `@@ -a[,b] +c[,d] @@` hunk span on the new side.
#[derive(Debug, Clone, PartialEq)]
pub struct HunkSpan {
    pub file: String,
    pub start: u32,
    pub len: u32,
    pub symbol: Option<String>,
}

/// Parsed commit record extracted from `git log -p`.
#[derive(Debug, Clone, PartialEq)]
pub struct GitCommit {
    pub sha: String,
    pub time: DateTime<Utc>,
    pub subject: String,
    pub files: Vec<String>,
    pub extra_files: usize,
    pub symbols: Vec<String>,
    pub hunks: Vec<HunkSpan>,
    pub extra_hunks: usize,
    pub imports: Vec<(String, String, bool)>,
    pub parents: Vec<String>,
    pub reverts: Option<String>,
    pub cherry_picked_from: Option<String>,
    pub fixes: Vec<String>,
    pub extra_fixes: usize,
    pub lock_bumps: Vec<LockBump>,
    pub extra_lock_bumps: usize,
}

/// Package whose lockfile entry moved from `old_version` to `new_version` in one commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockBump {
    pub ecosystem: String,
    pub package: String,
    pub old_version: String,
    pub new_version: String,
}

/// Dangling anchor identifier for a resolved package version (`pkg:<ecosystem>:<name>@<version>`).
pub fn package_anchor_id(ecosystem: &str, name: &str, version: &str) -> String {
    format!("pkg:{ecosystem}:{name}@{version}")
}

/// Extract `(ecosystem, package_name, version)` from a registry or vendor path.
pub fn registry_package(path: &str) -> Option<(String, String, String)> {
    let path = path.trim().replace('\\', "/");
    let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() < 2 {
        return None;
    }
    let ecosystem = registry_ecosystem(&parts)?;
    let dirs = parts.get(..parts.len() - 1)?;
    if ecosystem == "go" {
        return go_module_from_path(dirs).map(|(name, ver)| ("go".into(), name, ver));
    }
    dirs.iter()
        .rev()
        .find_map(|c| split_name_version(c).map(|(name, ver)| (ecosystem.into(), name, ver)))
}

fn registry_ecosystem(parts: &[&str]) -> Option<&'static str> {
    if parts.windows(2).any(|pair| pair == ["pkg", "mod"]) {
        return Some("go");
    }
    if parts.contains(&"node_modules") {
        return Some("npm");
    }
    let joined = parts.join("/");
    (parts.contains(&"vendor")
        || joined.contains(".cargo/")
        || joined.contains("/registry/src/")
        || joined.contains(".cargo/registry"))
    .then_some("cargo")
}

fn go_module_from_path(dirs: &[&str]) -> Option<(String, String)> {
    let mod_at = dirs.iter().position(|&p| p == "mod")?;
    let rest = dirs.get(mod_at + 1..)?;
    let at = rest.iter().position(|p| p.contains("@v"))?;
    let (leaf, version) = split_go_version(rest.get(at).copied()?)?;
    let mut name: Vec<&str> = rest.get(..=at)?.to_vec();
    if let Some(slot) = name.get_mut(at) {
        *slot = leaf;
    }
    let name = name.join("/");
    (!name.is_empty()).then_some((name, version))
}

fn split_go_version(component: &str) -> Option<(&str, String)> {
    let (name, version) = component.rsplit_once("@v")?;
    (!name.is_empty() && is_semver(version)).then(|| (name, version.to_string()))
}

fn split_name_version(component: &str) -> Option<(String, String)> {
    let mut start = component.len();
    while let Some(rel) = component.get(..start).and_then(|s| s.rfind('-')) {
        if rel > 0
            && let Some(version) = component.get(rel + 1..)
            && is_semver(version)
            && let Some(name) = component.get(..rel)
        {
            return Some((name.to_string(), version.to_string()));
        }
        if rel == 0 {
            break;
        }
        start = rel;
    }
    None
}

fn is_semver(version: &str) -> bool {
    let core = if let Some((core, pre)) = version.split_once('-') {
        if pre.is_empty()
            || !pre
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')
        {
            return false;
        }
        core
    } else {
        version
    };
    let mut parts = core.split('.');
    let (Some(major), Some(minor), Some(patch), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    numeric_id(major) && numeric_id(minor) && numeric_id(patch)
}

fn numeric_id(part: &str) -> bool {
    !part.is_empty()
        && part.chars().all(|c| c.is_ascii_digit())
        && (part == "0" || !part.starts_with('0'))
}

fn lock_kind(path: &str) -> Option<&'static str> {
    match path.rsplit(['/', '\\']).next().unwrap_or(path) {
        "Cargo.lock" => Some("cargo"),
        "uv.lock" => Some("uv"),
        "poetry.lock" => Some("poetry"),
        "package-lock.json" => Some("npm"),
        "go.sum" => Some("go"),
        _ => None,
    }
}

/// Extract single-version package bumps from a `git log -p` diff.
pub fn lock_bumps_from_diff(diff: &str) -> Vec<LockBump> {
    let mut bumps = Vec::new();
    let mut ecosystem: Option<&str> = None;
    let mut removed: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut added: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut toml_name: Option<String> = None;
    let mut npm_name: Option<String> = None;

    let flush = |eco: Option<&str>,
                 removed: &mut BTreeMap<String, BTreeSet<String>>,
                 added: &mut BTreeMap<String, BTreeSet<String>>,
                 bumps: &mut Vec<LockBump>| {
        if let Some(eco) = eco {
            let names: BTreeSet<String> = removed.keys().chain(added.keys()).cloned().collect();
            for name in names {
                let old = removed
                    .get(&name)
                    .filter(|v| v.len() == 1)
                    .and_then(|v| v.iter().next());
                let new = added
                    .get(&name)
                    .filter(|v| v.len() == 1)
                    .and_then(|v| v.iter().next());
                if let (Some(old_v), Some(new_v)) = (old, new)
                    && !old_v.is_empty()
                    && old_v != new_v
                    && acceptable_package(&name)
                    && is_semver(old_v)
                    && is_semver(new_v)
                {
                    bumps.push(LockBump {
                        ecosystem: eco.to_string(),
                        package: name,
                        old_version: old_v.clone(),
                        new_version: new_v.clone(),
                    });
                }
            }
        }
        removed.clear();
        added.clear();
    };

    for line in diff.lines() {
        if let Some(rest) = line.strip_prefix("diff --git a/") {
            flush(ecosystem, &mut removed, &mut added, &mut bumps);
            toml_name = None;
            npm_name = None;
            ecosystem = rest
                .split_once(" b/")
                .map(|(_, path)| path.trim().trim_matches('"'))
                .and_then(lock_kind);
            continue;
        }
        let Some(eco_now) = ecosystem else { continue };
        let Some((marker, payload)) = diff_payload(line) else {
            continue;
        };

        let mut record_change = |name: String, version: String| {
            let slot = if marker == '+' {
                &mut added
            } else {
                &mut removed
            };
            slot.entry(name).or_default().insert(version);
        };

        match eco_now {
            "go" => {
                if marker != ' '
                    && let Some((module, version)) = go_sum_line(payload)
                {
                    record_change(module, version);
                }
            }
            "npm" => {
                if let Some(name) = npm_package_key(payload) {
                    npm_name = Some(name);
                }
                if marker != ' '
                    && let Some(version) = json_string_field(payload, "version")
                    && let Some(name) = npm_name.clone()
                {
                    record_change(name, version);
                }
            }
            _ => {
                if let Some(name) = toml_string_field(payload, "name") {
                    toml_name = Some(name);
                }
                if marker != ' '
                    && let Some(version) = toml_string_field(payload, "version")
                    && let Some(name) = toml_name.clone()
                {
                    record_change(name, version);
                }
            }
        }
    }
    flush(ecosystem, &mut removed, &mut added, &mut bumps);
    bumps
}

fn acceptable_package(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 200
        && !name.chars().any(|c| c.is_whitespace() || c.is_control())
        && !name.contains("..")
}

fn diff_payload(line: &str) -> Option<(char, &str)> {
    if line.is_empty()
        || [
            "diff ",
            "index ",
            "@@",
            "+++",
            "---",
            "new file",
            "deleted file",
            "similarity ",
            "rename ",
            "old mode",
            "new mode",
            "Binary ",
        ]
        .iter()
        .any(|prefix| line.starts_with(prefix))
    {
        return None;
    }
    let marker = *line.as_bytes().first()? as char;
    matches!(marker, '+' | '-' | ' ').then(|| (marker, line.get(1..).unwrap_or("")))
}

fn toml_string_field(line: &str, key: &str) -> Option<String> {
    let rest = line.trim().strip_prefix(key)?.trim_start();
    quoted(rest.strip_prefix('=')?.trim_start())
}

fn json_string_field(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let rest = line
        .trim()
        .trim_end_matches(',')
        .trim()
        .strip_prefix(&needle)?
        .trim_start();
    quoted(rest.strip_prefix(':')?.trim_start())
}

fn quoted(text: &str) -> Option<String> {
    let (value, _) = text.trim_start().strip_prefix('"')?.split_once('"')?;
    (!value.is_empty() && !value.chars().any(|c| c.is_control() || c == '\\'))
        .then(|| value.to_string())
}

fn npm_package_key(line: &str) -> Option<String> {
    let line = line
        .trim()
        .trim_end_matches('{')
        .trim()
        .trim_end_matches(',')
        .trim()
        .strip_suffix(':')?
        .trim();
    let key = quoted(line)?;
    if !key.starts_with("node_modules/") && !key.contains("/node_modules/") {
        return None;
    }
    let name = key
        .rsplit("/node_modules/")
        .next()
        .unwrap_or(&key)
        .trim_start_matches("node_modules/");
    acceptable_package(name).then(|| name.to_string())
}

fn go_sum_line(payload: &str) -> Option<(String, String)> {
    let mut parts = payload.split_whitespace();
    let (module, raw) = (parts.next()?, parts.next()?);
    let version = raw
        .strip_suffix("/go.mod")
        .unwrap_or(raw)
        .strip_prefix('v')?;
    (acceptable_package(module) && is_semver(version))
        .then(|| (module.to_string(), version.to_string()))
}

fn wrapped_sha_trailer(body: &str, prefix: &str, suffix: char) -> Option<String> {
    body.lines().find_map(|line| {
        let sha = line
            .trim_end_matches('\r')
            .trim()
            .strip_prefix(prefix)?
            .strip_suffix(suffix)?;
        is_full_sha(sha).then(|| sha.to_ascii_lowercase())
    })
}

/// Exact `This reverts commit <40-hex-sha>.` trailer line written by `git revert`.
pub fn revert_target(body: &str) -> Option<String> {
    wrapped_sha_trailer(body, "This reverts commit ", '.')
}

/// Exact `(cherry picked from commit <40-hex-sha>)` trailer line written by `git cherry-pick -x`.
pub fn cherry_picked_from(body: &str) -> Option<String> {
    wrapped_sha_trailer(body, "(cherry picked from commit ", ')')
}

/// Exact `Fixes: <40-hex-sha>` trailers in commit body.
pub fn fixes_targets(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in body.lines() {
        let Some(rest) = line.trim_end_matches('\r').trim().strip_prefix("Fixes:") else {
            continue;
        };
        let mut tokens = rest.split_whitespace();
        if let (Some(sha), None) = (tokens.next(), tokens.next())
            && is_full_sha(sha)
        {
            let sha = sha.to_ascii_lowercase();
            if !out.contains(&sha) {
                out.push(sha);
            }
        }
    }
    out
}

fn is_full_sha(s: &str) -> bool {
    s.len() == 40 && s.chars().all(|c| c.is_ascii_hexdigit())
}

fn parent_shas(field: &str) -> Vec<String> {
    field
        .split_whitespace()
        .filter(|sha| is_full_sha(sha))
        .map(str::to_ascii_lowercase)
        .collect()
}

fn split_log_chunk(chunk: &str) -> (&str, &str, bool) {
    if let Some((header, diff)) = chunk.split_once('\u{1d}') {
        (header, diff, true)
    } else if let Some((head, diff)) = chunk.split_once('\n') {
        (head, diff, false)
    } else {
        (chunk, "", false)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ImportKind {
    Rust,
    Dotted,
    Include,
}

/// Parse `git log -p` output produced with [`GIT_LOG_PRETTY`] (and legacy 3-field format).
pub fn parse_git_log(raw: &str) -> Vec<GitCommit> {
    let mut out: Vec<GitCommit> = Vec::new();
    for chunk in raw.split(RECORD_SEP).filter(|c| !c.is_empty()) {
        let (head, body, new_format) = split_log_chunk(chunk);
        let mut fields = head.splitn(5, UNIT_SEP);
        let sha = fields.next().unwrap_or("").trim().to_string();
        if !is_full_sha(&sha) {
            continue;
        }
        let time = fields
            .next()
            .unwrap_or("")
            .trim()
            .parse::<DateTime<Utc>>()
            .unwrap_or_default();
        let (parents, subject, reverts, cherry_picked_from, mut fixes) = if new_format {
            let parents = parent_shas(fields.next().unwrap_or(""));
            let subject = fields.next().unwrap_or("").trim().to_string();
            let message = fields.next().unwrap_or("");
            (
                parents,
                subject,
                revert_target(message),
                cherry_picked_from(message),
                fixes_targets(message),
            )
        } else {
            let subject = fields.next().unwrap_or("").trim().to_string();
            (Vec::new(), subject, None, None, Vec::new())
        };

        let mut files: Vec<String> = Vec::new();
        let mut extra_files = 0usize;
        let mut files_capped = false;
        let mut symbols: BTreeSet<String> = BTreeSet::new();
        let mut hunks: Vec<HunkSpan> = Vec::new();
        let mut extra_hunks = 0usize;
        let mut raw_imports: BTreeSet<(String, String, ImportKind)> = BTreeSet::new();

        for line in body.lines() {
            if let Some(rest) = line.strip_prefix("diff --git a/") {
                if let Some((_, b)) = rest.split_once(" b/")
                    && !b.contains('"')
                {
                    push_file(&mut files, b.trim(), &mut extra_files, &mut files_capped);
                }
            } else if let Some(rest) = line.strip_prefix("+++ b/") {
                let b = rest.trim().trim_matches('"');
                if !b.is_empty() && b != "/dev/null" {
                    push_file(&mut files, b, &mut extra_files, &mut files_capped);
                }
            } else if line.starts_with("@@") {
                let mut parts = line.split("@@");
                parts.next();
                let ranges = parts.next().unwrap_or("");
                let sym = leading_identifier(parts.next().unwrap_or(""));
                if let Some(file) = files.last().filter(|_| !files_capped) {
                    if let Some(sym) = sym.as_ref()
                        && symbols.len() < MAX_SYMBOLS
                    {
                        symbols.insert(format!("{file}/{sym}"));
                    }
                    if let Some((start, len)) = parse_new_side(ranges) {
                        if hunks.len() < MAX_HUNKS {
                            hunks.push(HunkSpan {
                                file: file.clone(),
                                start,
                                len,
                                symbol: sym,
                            });
                        } else {
                            extra_hunks += 1;
                        }
                    }
                }
            } else if (line.starts_with('+') || line.starts_with('-'))
                && raw_imports.len() < MAX_IMPORTS
                && let Some(file) = files.last().filter(|_| !files_capped)
                && let Some((target, kind)) = import_target(line.trim_start_matches(['+', '-']))
            {
                raw_imports.insert((file.clone(), target, kind));
            }
        }

        let imports: Vec<(String, String, bool)> = raw_imports
            .into_iter()
            .take(MAX_IMPORTS)
            .map(
                |(file, target, kind)| match resolve_import(&target, kind, &files) {
                    Some(path) => (file, path, true),
                    None => (file, target, false),
                },
            )
            .collect();

        let mut lock_bumps = lock_bumps_from_diff(body);
        let extra_lock_bumps = lock_bumps.len().saturating_sub(MAX_LOCK_BUMPS);
        lock_bumps.truncate(MAX_LOCK_BUMPS);
        let extra_fixes = fixes.len().saturating_sub(MAX_FIXES);
        fixes.truncate(MAX_FIXES);

        out.push(GitCommit {
            sha,
            time,
            subject,
            files,
            extra_files,
            symbols: symbols.into_iter().collect(),
            hunks,
            extra_hunks,
            imports,
            parents,
            reverts,
            cherry_picked_from,
            fixes,
            extra_fixes,
            lock_bumps,
            extra_lock_bumps,
        });
    }
    out
}

fn push_file(
    files: &mut Vec<String>,
    path: &str,
    extra_files: &mut usize,
    files_capped: &mut bool,
) {
    if path.is_empty() || files.iter().any(|x| x == path) {
        return;
    }
    if files.len() < MAX_FILES {
        files.push(path.to_string());
    } else {
        *files_capped = true;
        *extra_files += 1;
    }
}

fn parse_new_side(ranges: &str) -> Option<(u32, u32)> {
    let plus = ranges
        .split_whitespace()
        .find_map(|t| t.strip_prefix('+'))?;
    let mut it = plus.splitn(2, ',');
    let start = it.next()?.parse().ok()?;
    let len = match it.next() {
        Some(l) => l.parse().ok()?,
        None => 1,
    };
    Some((start, len))
}

fn import_target(text: &str) -> Option<(String, ImportKind)> {
    let t = text.trim();
    if let Some(rest) = t.strip_prefix("use ") {
        let path = rest
            .split(['{', ';'])
            .next()
            .unwrap_or_default()
            .split(" as ")
            .next()
            .unwrap_or_default()
            .trim()
            .trim_end_matches(':')
            .trim();
        return rust_like(path).then(|| (path.to_string(), ImportKind::Rust));
    }
    if let Some(rest) = t.strip_prefix("from ") {
        let (module, _) = rest.split_once(" import ")?;
        let module = module.trim();
        return dotted_like(module).then(|| (module.to_string(), ImportKind::Dotted));
    }
    if let Some(rest) = t.strip_prefix("import ") {
        let path = rest
            .split(';')
            .next()
            .unwrap_or_default()
            .split(" as ")
            .next()
            .unwrap_or_default()
            .trim();
        return (dotted_like(path) && path.trim_start_matches('.').contains('.'))
            .then(|| (path.to_string(), ImportKind::Dotted));
    }
    if let Some(rest) = t.strip_prefix("#include") {
        let r = rest.trim();
        let inner = r
            .strip_prefix('<')
            .and_then(|x| x.strip_suffix('>'))
            .or_else(|| r.strip_prefix('"').and_then(|x| x.strip_suffix('"')))?;
        return (!inner.is_empty()).then(|| (inner.to_string(), ImportKind::Include));
    }
    None
}

fn rust_like(path: &str) -> bool {
    let p = path.trim();
    !p.is_empty()
        && p.split("::")
            .all(|seg| !seg.is_empty() && seg.chars().all(|c| c.is_alphanumeric() || c == '_'))
}

fn dotted_like(path: &str) -> bool {
    let stripped = path.trim().trim_start_matches('.');
    !stripped.is_empty()
        && stripped
            .split('.')
            .all(|seg| !seg.is_empty() && seg.chars().all(|c| c.is_alphanumeric() || c == '_'))
}

fn resolve_import(target: &str, kind: ImportKind, files: &[String]) -> Option<String> {
    let mut file_cands: Vec<String> = Vec::new();
    let mut dir_cands: Vec<String> = Vec::new();
    match kind {
        ImportKind::Rust => {
            let mut segs: Vec<&str> = target.split("::").collect();
            if let Some(first) = segs.first_mut()
                && *first == "crate"
            {
                *first = "src";
            }
            let joined = segs.join("/");
            if segs.len() >= 2 {
                let module = segs.get(..segs.len() - 1).unwrap_or(&[]).join("/");
                if module == "src" {
                    file_cands.push("src/lib.rs".into());
                    file_cands.push("src/main.rs".into());
                } else {
                    file_cands.push(format!("{module}.rs"));
                    file_cands.push(format!("{module}/mod.rs"));
                    dir_cands.push(module);
                }
                file_cands.push(format!("{joined}.rs"));
                file_cands.push(format!("{joined}/mod.rs"));
                dir_cands.push(joined);
            } else {
                file_cands.push(format!("{joined}.rs"));
            }
        }
        ImportKind::Dotted => {
            let segs: Vec<&str> = target.trim_start_matches('.').split('.').collect();
            for n in (1..=segs.len()).rev() {
                let p = segs.get(..n).unwrap_or(&[]).join("/");
                file_cands.push(format!("{p}.py"));
                file_cands.push(format!("{p}/__init__.py"));
                dir_cands.push(p);
            }
        }
        ImportKind::Include => file_cands.push(target.to_string()),
    }
    if let Some(found) = file_cands
        .iter()
        .find_map(|cand| files.iter().find(|&f| f == cand))
    {
        return Some(found.clone());
    }
    dir_cands.into_iter().find(|cand| {
        files
            .iter()
            .any(|f| f.rsplit_once('/').is_some_and(|(d, _)| d == cand))
    })
}

fn leading_identifier(ctx: &str) -> Option<String> {
    // hardcode-scan: protocol (programming-language keywords)
    const KEYWORDS: &[&str] = &[
        "fn",
        "def",
        "function",
        "func",
        "method",
        "class",
        "struct",
        "impl",
        "public",
        "private",
        "protected",
        "static",
        "async",
        "const",
        "let",
        "var",
        "extern",
        "unsafe",
        "pub",
        "export",
        "return",
        "type",
        "interface",
        "enum",
        "trait",
        "virtual",
        "template",
        "override",
        "final",
    ];
    // hardcode-scan: protocol (programming-language literals)
    const JUNK: &[&str] = &[
        "none",
        "some",
        "ok",
        "err",
        "true",
        "false",
        "self",
        "super",
        "null",
        "nil",
        "undefined",
        "return",
    ];
    for raw in ctx.split_whitespace() {
        let word = raw.trim_start_matches('&');
        if word.is_empty() || KEYWORDS.contains(&word) {
            continue;
        }
        let ident: String = word
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        let lower = ident.to_lowercase();
        return (!ident.is_empty()
            && ident.chars().any(|c| !c.is_ascii_digit())
            && !JUNK.contains(&lower.as_str()))
        .then_some(ident);
    }
    None
}

/// Format structured content body for a `git-commit` memory record.
pub fn record_content(c: &GitCommit) -> String {
    let mut s = format!("commit {} {}", c.sha, c.subject);
    if !c.files.is_empty() {
        s.push_str("\nfiles: ");
        s.push_str(&c.files.join(", "));
        if c.extra_files > 0 {
            let _ = write!(s, " (+{} more)", c.extra_files);
        }
    }
    let modules: BTreeSet<String> = c
        .files
        .iter()
        .filter_map(|f| f.rsplit_once('/').map(|(d, _)| d.to_string()))
        .filter(|d| d.contains('/'))
        .collect();
    if !modules.is_empty() {
        s.push_str("\nmodules: ");
        s.push_str(&modules.into_iter().collect::<Vec<_>>().join(", "));
    }
    if !c.symbols.is_empty() {
        s.push_str("\nsymbols: ");
        s.push_str(&c.symbols.join(", "));
    }
    if !c.hunks.is_empty() {
        s.push_str("\nhunks: ");
        let items: Vec<String> = c
            .hunks
            .iter()
            .map(|h| format!("{}:{}+{}", h.file, h.start, h.len))
            .collect();
        let mut shown = items.len();
        while shown > 1 && items.get(..shown).unwrap_or(&[]).join(", ").len() > MAX_HUNK_LINE {
            shown -= 1;
        }
        s.push_str(&items.get(..shown).unwrap_or(&[]).join(", "));
        let hidden = c.hunks.len() - shown + c.extra_hunks;
        if hidden > 0 {
            let _ = write!(s, " (+{hidden} more)");
        }
    }
    if !c.imports.is_empty() {
        s.push_str("\nimports: ");
        let pairs: Vec<String> = c
            .imports
            .iter()
            .map(|(file, target, resolved)| {
                if *resolved {
                    format!("{file}->{target}")
                } else {
                    format!("{file}->?{target}")
                }
            })
            .collect();
        s.push_str(&pairs.join(", "));
    }
    s
}

/// Extract `X.Y` / `X.Y.Z` version tokens (<= 3 digits per segment) from prose.
pub fn extract_versions(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut tok = String::new();
    let flush = |tok: &mut String, out: &mut Vec<String>| {
        if is_version_token(tok) && !out.iter().any(|v| v == tok) {
            out.push(tok.clone());
        }
        tok.clear();
    };
    for c in text.chars() {
        if c.is_ascii_digit() || c == '.' {
            tok.push(c);
        } else {
            flush(&mut tok, &mut out);
        }
    }
    flush(&mut tok, &mut out);
    out
}

fn parse_version(ver: &str) -> Vec<u64> {
    ver.split('.').map(|seg| seg.parse().unwrap_or(0)).collect()
}

fn cmp_version(lhs_ver: &str, rhs_ver: &str) -> std::cmp::Ordering {
    let (lhs_parts, rhs_parts) = (parse_version(lhs_ver), parse_version(rhs_ver));
    for idx in 0..lhs_parts.len().max(rhs_parts.len()) {
        let lhs_num = lhs_parts.get(idx).copied().unwrap_or(0);
        let rhs_num = rhs_parts.get(idx).copied().unwrap_or(0);
        if lhs_num != rhs_num {
            return lhs_num.cmp(&rhs_num);
        }
    }
    std::cmp::Ordering::Equal
}

/// Match git tag names embedding one of `versions`, sorted ascending by version.
pub fn match_version_tags(tags: &[&str], versions: &[String]) -> Vec<String> {
    let mut matched: Vec<String> = tags
        .iter()
        .filter(|t| {
            versions.iter().any(|v| {
                t.rsplit(['v', '-', '_'])
                    .any(|seg| extract_versions(seg).iter().any(|ev| ev == v))
            })
        })
        .map(|&s| s.to_string())
        .collect();
    matched.sort_by(|a, b| cmp_version(a, b));
    matched
}

/// `(worked_in, broke_in)` version bounds when at least two distinct versions matched.
pub fn version_range(matched_tags: &[String]) -> Option<(String, String)> {
    let mut versions: Vec<String> = matched_tags
        .iter()
        .filter_map(|t| extract_versions(t).into_iter().next_back())
        .collect();
    versions.sort_by(|a, b| cmp_version(a, b));
    versions.dedup();
    (versions.len() >= 2)
        .then(|| versions.first().cloned().zip(versions.last().cloned()))
        .flatten()
}

/// Lowercased SHAs from `git rev-list A..B` output.
pub fn parse_rev_list(raw: &str) -> HashSet<String> {
    raw.lines()
        .map(|l| l.trim().to_ascii_lowercase())
        .filter(|l| !l.is_empty())
        .collect()
}
