//! # Commit records
//!
//! Turn `git log -p` output into memory records so Backfill can join a failure
//! to the change that caused it, not only to another description of it. Each
//! commit becomes one record tagged `git-commit`; its files, modules, hunk
//! spans (new-side line ranges, the anchors blame needs) and import edges ride
//! in the content alongside the hunk-header symbols, so the query-time entity
//! extractor picks them up as join keys with no schema change.

use chrono::{DateTime, Utc};
use std::collections::{BTreeMap, BTreeSet};

/// Tag marking a commit record. Deliberately not identifier-shaped, so it
/// never becomes a causal join key itself.
pub const COMMIT_TAG: &str = "git-commit";
/// `source_system` key for the idempotent source upsert.
pub const SOURCE_SYSTEM: &str = "git";

/// One `@@ -a[,b] +c[,d] @@` hunk span on the new side — where the changed
/// lines live in the post-commit file, so blame can anchor onto it.
#[derive(Debug, Clone, PartialEq)]
pub struct HunkSpan {
    /// File the hunk belongs to (the b/ side name, like `files`).
    pub file: String,
    /// New-side start line (`+c`).
    pub start: u32,
    /// New-side line count (`,d`); an omitted count means a single line.
    pub len: u32,
    /// Symbol from the hunk-header trailing context, when one parses.
    pub symbol: Option<String>,
}

/// One parsed commit.
#[derive(Debug, Clone, PartialEq)]
pub struct GitCommit {
    pub sha: String,
    pub time: DateTime<Utc>,
    pub subject: String,
    pub files: Vec<String>,
    /// Files the diff contained beyond [`MAX_FILES`] (recorded as a count, not
    /// names, so the content can say "+N more" instead of truncating silently).
    pub extra_files: usize,
    /// Symbols from diff hunk headers, path-qualified (`<file>/<symbol>`) so
    /// they pass the entity shape test; a bare lowercase `fn_name` would not.
    pub symbols: Vec<String>,
    /// Hunk spans (new-side line ranges) per file, bounded by [`MAX_HUNKS`].
    pub hunks: Vec<HunkSpan>,
    /// Hunks beyond [`MAX_HUNKS`] (recorded as a count, not spans, so the
    /// content can say "+N more" instead of truncating silently).
    pub extra_hunks: usize,
    /// Import edges harvested from changed lines, sorted by (file, target):
    /// (file in this commit, target path, resolved). A resolved target is the
    /// repo-relative path that exactly matched this commit's files or their
    /// module dirs; an unresolved target keeps the module path as written —
    /// never a guess.
    pub imports: Vec<(String, String, bool)>,
    /// Parent SHAs, in `git log %P` order. Empty when the log format did not
    /// carry parents.
    pub parents: Vec<String>,
    /// The 40-hex SHA from a `This reverts commit <sha>.` line git revert
    /// writes. Anything else in the message is not a revert.
    pub reverts: Option<String>,
    /// The 40-hex SHA from a `(cherry picked from commit <sha>)` line.
    /// Anything else in the message is not a cherry-pick.
    pub cherry_picked_from: Option<String>,
    /// `Fixes: <sha>` trailers, lowercase, exactly 40 hex digits, as written.
    /// A short prefix is not a trailer and is never expanded.
    pub fixes: Vec<String>,
    /// Valid trailers beyond [`MAX_FIXES`] (recorded as a count, so a commit
    /// cannot turn its message into unbounded git lookups).
    pub extra_fixes: usize,
    /// Lockfile version changes in this commit's diff. A package is included
    /// only when it loses exactly one version and gains exactly one other.
    pub lock_bumps: Vec<LockBump>,
    /// Bumps beyond [`MAX_LOCK_BUMPS`] (recorded as a count, not edges, so a
    /// lockfile churn cannot turn one commit into unbounded writes).
    pub extra_lock_bumps: usize,
}

/// One package whose lockfile entry moved from `old_version` to `new_version`
/// in a single commit. Parsed from the lockfile diff, not from the message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockBump {
    /// `cargo`, `uv`, `poetry`, `npm`, or `go`.
    pub ecosystem: String,
    pub package: String,
    pub old_version: String,
    pub new_version: String,
}

/// Dangling anchor for one resolved package version.
/// `pkg:<ecosystem>:<name>@<version>`. The name may itself contain `@`
/// (`@scope/pkg`); the version is the span after the last `@`.
pub fn package_anchor_id(ecosystem: &str, name: &str, version: &str) -> String {
    format!("pkg:{ecosystem}:{name}@{version}")
}

/// `ecosystem`, package name, version from a registry or vendor path.
///
/// `.../.cargo/registry/.../tokio-1.39.0/src/lib.rs` is
/// `(cargo, tokio, 1.39.0)`. A source path with no registry, vendor,
/// `node_modules`, or `pkg/mod` marker is not a package path.
pub fn registry_package(path: &str) -> Option<(String, String, String)> {
    let path = path.trim().replace('\\', "/");
    let parts: Vec<&str> = path.split('/').filter(|part| !part.is_empty()).collect();
    if parts.len() < 2 {
        return None;
    }
    let ecosystem = registry_ecosystem(&parts)?;
    let dirs = parts.get(..parts.len() - 1)?;
    if ecosystem == "go" {
        return go_module_from_path(dirs).map(|(name, version)| ("go".into(), name, version));
    }
    for component in dirs.iter().rev() {
        if let Some((name, version)) = split_name_version(component) {
            return Some((ecosystem.into(), name, version));
        }
    }
    None
}

fn registry_ecosystem(parts: &[&str]) -> Option<&'static str> {
    if parts.windows(2).any(|pair| pair == ["pkg", "mod"]) {
        return Some("go");
    }
    if parts.contains(&"node_modules") {
        return Some("npm");
    }
    let joined = parts.join("/");
    if parts.contains(&"vendor")
        || joined.contains(".cargo/")
        || joined.contains("/registry/src/")
        || joined.contains(".cargo/registry")
    {
        return Some("cargo");
    }
    None
}

/// `github.com/stretchr/testify@v1.8.0` under `pkg/mod`.
fn go_module_from_path(dirs: &[&str]) -> Option<(String, String)> {
    let mod_at = dirs.iter().position(|part| *part == "mod")?;
    let rest = dirs.get(mod_at + 1..)?;
    let at = rest.iter().position(|part| part.contains("@v"))?;
    let (leaf, version) = split_go_version(rest.get(at).copied()?)?;
    let mut name: Vec<&str> = rest.get(..=at)?.to_vec();
    if let Some(slot) = name.get_mut(at) {
        *slot = leaf;
    }
    let name = name.join("/");
    if name.is_empty() {
        return None;
    }
    Some((name, version))
}

fn split_go_version(component: &str) -> Option<(&str, String)> {
    let (name, version) = component.rsplit_once("@v")?;
    if name.is_empty() || !is_semver(version) {
        return None;
    }
    Some((name, version.to_string()))
}

/// `{name}-{semver}`, with `name` allowed to contain hyphens.
/// `tokio-util-0.7.10` → (`tokio-util`, `0.7.10`).
/// `tokio-1.39.0-alpha.1` → (`tokio`, `1.39.0-alpha.1`).
fn split_name_version(component: &str) -> Option<(String, String)> {
    let mut start = component.len();
    while let Some(rel) = component[..start].rfind('-') {
        let version = &component[rel + 1..];
        if rel > 0 && is_semver(version) {
            return Some((component[..rel].to_string(), version.to_string()));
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
    let Some(major) = parts.next() else {
        return false;
    };
    let Some(minor) = parts.next() else {
        return false;
    };
    let Some(patch) = parts.next() else {
        return false;
    };
    if parts.next().is_some() {
        return false;
    }
    numeric_id(major) && numeric_id(minor) && numeric_id(patch)
}

fn numeric_id(part: &str) -> bool {
    !part.is_empty()
        && part.chars().all(|c| c.is_ascii_digit())
        && (part == "0" || !part.starts_with('0'))
}

fn lock_kind(path: &str) -> Option<&'static str> {
    let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
    match name {
        "Cargo.lock" => Some("cargo"),
        "uv.lock" => Some("uv"),
        "poetry.lock" => Some("poetry"),
        "package-lock.json" => Some("npm"),
        "go.sum" => Some("go"),
        _ => None,
    }
}

/// Version moves in a `git log -p` diff. A package counts only when the diff
/// removes exactly one of its versions and adds exactly one different version.
pub fn lock_bumps_from_diff(diff: &str) -> Vec<LockBump> {
    let mut bumps = Vec::new();
    let mut ecosystem: Option<&str> = None;
    let mut removed: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut added: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut toml_name: Option<String> = None;
    let mut npm_name: Option<String> = None;

    let flush = |ecosystem: Option<&str>,
                 removed: &mut BTreeMap<String, BTreeSet<String>>,
                 added: &mut BTreeMap<String, BTreeSet<String>>,
                 bumps: &mut Vec<LockBump>| {
        let Some(ecosystem) = ecosystem else {
            removed.clear();
            added.clear();
            return;
        };
        let mut names: BTreeSet<String> = BTreeSet::new();
        names.extend(removed.keys().cloned());
        names.extend(added.keys().cloned());
        for name in names {
            let old = removed.get(&name).filter(|versions| versions.len() == 1);
            let new = added.get(&name).filter(|versions| versions.len() == 1);
            if let (Some(old), Some(new)) = (old, new) {
                let old_version = old.iter().next().map_or("", String::as_str);
                let new_version = new.iter().next().map_or("", String::as_str);
                if !old_version.is_empty()
                    && old_version != new_version
                    && acceptable_package(&name)
                    && is_semver(old_version)
                    && is_semver(new_version)
                {
                    bumps.push(LockBump {
                        ecosystem: ecosystem.to_string(),
                        package: name,
                        old_version: old_version.to_string(),
                        new_version: new_version.to_string(),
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
        let Some(ecosystem_now) = ecosystem else {
            continue;
        };
        let Some((marker, payload)) = diff_payload(line) else {
            continue;
        };
        if ecosystem_now == "go" {
            if marker == ' ' {
                continue;
            }
            if let Some((module, version)) = go_sum_line(payload) {
                let slot = if marker == '+' {
                    &mut added
                } else {
                    &mut removed
                };
                slot.entry(module).or_default().insert(version);
            }
            continue;
        }
        if ecosystem_now == "npm" {
            if let Some(name) = npm_package_key(payload) {
                npm_name = Some(name);
            }
            if marker != ' '
                && let Some(version) = json_string_field(payload, "version")
                && let Some(name) = npm_name.clone()
            {
                let slot = if marker == '+' {
                    &mut added
                } else {
                    &mut removed
                };
                slot.entry(name).or_default().insert(version);
            }
            continue;
        }
        if let Some(name) = toml_string_field(payload, "name") {
            toml_name = Some(name);
        }
        if marker != ' '
            && let Some(version) = toml_string_field(payload, "version")
            && let Some(name) = toml_name.clone()
        {
            let slot = if marker == '+' {
                &mut added
            } else {
                &mut removed
            };
            slot.entry(name).or_default().insert(version);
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
        || line.starts_with("diff ")
        || line.starts_with("index ")
        || line.starts_with("@@")
        || line.starts_with("+++")
        || line.starts_with("---")
        || line.starts_with("new file")
        || line.starts_with("deleted file")
        || line.starts_with("similarity ")
        || line.starts_with("rename ")
        || line.starts_with("old mode")
        || line.starts_with("new mode")
        || line.starts_with("Binary ")
    {
        return None;
    }
    let &first = line.as_bytes().first()?;
    let marker = first as char;
    if marker == '+' || marker == '-' || marker == ' ' {
        Some((marker, line.get(1..).unwrap_or("")))
    } else {
        None
    }
}

fn toml_string_field(line: &str, key: &str) -> Option<String> {
    let line = line.trim();
    let rest = line.strip_prefix(key)?.trim_start();
    let rest = rest.strip_prefix('=')?.trim_start();
    quoted(rest)
}

fn json_string_field(line: &str, key: &str) -> Option<String> {
    let line = line.trim().trim_end_matches(',').trim();
    let needle = format!("\"{key}\"");
    let rest = line.strip_prefix(&needle)?.trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    quoted(rest)
}

fn quoted(text: &str) -> Option<String> {
    let rest = text.trim_start().strip_prefix('"')?;
    let (value, _) = rest.split_once('"')?;
    if value.is_empty() || value.chars().any(|c| c.is_control() || c == '\\') {
        return None;
    }
    Some(value.to_string())
}

fn npm_package_key(line: &str) -> Option<String> {
    let line = line
        .trim()
        .trim_end_matches('{')
        .trim()
        .trim_end_matches(',')
        .trim();
    let line = line.strip_suffix(':')?.trim();
    let key = quoted(line)?;
    if !key.starts_with("node_modules/") && !key.contains("/node_modules/") {
        return None;
    }
    let name = key.rsplit("/node_modules/").next().unwrap_or(key.as_str());
    let name = name.trim_start_matches("node_modules/");
    acceptable_package(name).then(|| name.to_string())
}

fn go_sum_line(payload: &str) -> Option<(String, String)> {
    let mut parts = payload.split_whitespace();
    let module = parts.next()?;
    let raw = parts.next()?;
    let raw = raw.strip_suffix("/go.mod").unwrap_or(raw);
    let version = raw.strip_prefix('v')?;
    if !acceptable_package(module) || !is_semver(version) {
        return None;
    }
    Some((module.to_string(), version.to_string()))
}

/// `git log --pretty=format:` that carries parents and the body (where the
/// revert trailer lives) and ends the header before the diff.
pub const GIT_LOG_PRETTY: &str = "%x1e%H%x1f%aI%x1f%P%x1f%s%x1f%b%x1d";

/// The exact trailer line `git revert` writes. The SHA is 40 hex digits and
/// the line ends with a period. No other wording counts.
pub fn revert_target(body: &str) -> Option<String> {
    for line in body.lines() {
        let line = line.trim_end_matches('\r').trim();
        let Some(rest) = line.strip_prefix("This reverts commit ") else {
            continue;
        };
        let Some(sha) = rest.strip_suffix('.') else {
            continue;
        };
        if is_full_sha(sha) {
            return Some(sha.to_ascii_lowercase());
        }
    }
    None
}

/// The exact trailer line `git cherry-pick -x` writes. The SHA is 40 hex
/// digits and the parentheses are part of the line. No other wording counts.
pub fn cherry_picked_from(body: &str) -> Option<String> {
    for line in body.lines() {
        let line = line.trim_end_matches('\r').trim();
        let Some(rest) = line.strip_prefix("(cherry picked from commit ") else {
            continue;
        };
        let Some(sha) = rest.strip_suffix(')') else {
            continue;
        };
        if is_full_sha(sha) {
            return Some(sha.to_ascii_lowercase());
        }
    }
    None
}

/// `Fixes: <sha>` when the token is a full 40-hex commit id and the only
/// thing on the line after the prefix. A 7–39 hex prefix, `fixes:`, and a
/// SHA inside a sentence are not trailers. Nothing here asks git to expand
/// a prefix.
pub fn fixes_targets(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in body.lines() {
        let line = line.trim_end_matches('\r').trim();
        let Some(rest) = line.strip_prefix("Fixes:") else {
            continue;
        };
        let rest = rest.trim();
        let mut tokens = rest.split_whitespace();
        let Some(sha) = tokens.next() else {
            continue;
        };
        if tokens.next().is_some() {
            continue;
        }
        if is_full_sha(sha) {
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

/// `(header, diff, new_format)`. New format ends the header at `\x1d` so the
/// body can contain newlines. The older format is one header line, then the diff.
fn split_log_chunk(chunk: &str) -> (&str, &str, bool) {
    if let Some((header, diff)) = chunk.split_once('\u{1d}') {
        (header, diff, true)
    } else if let Some((head, diff)) = chunk.split_once('\n') {
        (head, diff, false)
    } else {
        (chunk, "", false)
    }
}

const RECORD_SEP: char = '\u{1e}';
const UNIT_SEP: char = '\u{1f}';
const MAX_FILES: usize = 50;
const MAX_SYMBOLS: usize = 40;
/// Valid `Fixes:` trailers kept per commit; the overflow is counted, not
/// resolved, so a message cannot name unbounded git lookups.
const MAX_FIXES: usize = 16;
/// Lockfile bumps kept per commit; the overflow is counted, not written.
const MAX_LOCK_BUMPS: usize = 200;
/// Hunk spans kept per commit; overflow is counted in `extra_hunks`.
const MAX_HUNKS: usize = 200;
/// Upper bound for the comma-joined span list on the `hunks:` content line.
const MAX_HUNK_LINE: usize = 400;
/// Import edges kept per commit.
const MAX_IMPORTS: usize = 40;

/// Syntax family of a captured import statement — decides how the written
/// target maps onto candidate repo-relative paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ImportKind {
    /// `use a::b::Item;` — `::`-separated; a `crate` root maps to `src/`.
    Rust,
    /// `import x.y.z` / `from x.y import z` — `.`-separated module path.
    Dotted,
    /// `#include "p"` / `#include <p>` — path used verbatim.
    Include,
}

/// Parse `git log -p` output produced with [`GIT_LOG_PRETTY`].
///
/// Also accepts the older three-field header (`sha`, author time, subject)
/// so fixtures written before parents and the body were recorded still parse.
/// Files come from `diff --git a/X b/Y` lines (the b/ side wins, so renames
/// land under the new name); symbols from hunk-header trailing context.
pub fn parse_git_log(raw: &str) -> Vec<GitCommit> {
    let mut out: Vec<GitCommit> = Vec::new();
    for chunk in raw.split(RECORD_SEP) {
        if chunk.is_empty() {
            continue;
        }
        let (head, diff, new_format) = split_log_chunk(chunk);
        // Body is the remainder, so a unit separator inside a message cannot
        // shift the subject onto the next field.
        let mut fields = head.splitn(5, UNIT_SEP);
        let sha = fields.next().unwrap_or("").trim().to_string();
        // A full 40-hex sha or nothing: subjects are not sanitized for \x1e/\x1f,
        // so a control char in a message can fabricate a phantom record header.
        if !is_full_sha(&sha) {
            continue;
        }
        let time = fields
            .next()
            .unwrap_or("")
            .trim()
            .parse::<DateTime<Utc>>()
            .unwrap_or_default();
        let (parents, subject, reverts, cherry_picked_from, fixes) = if new_format {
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
        let body = diff;

        let mut files: Vec<String> = Vec::new();
        let mut extra_files = 0usize;
        // once the cap is hit, further hunks belong to files we never recorded;
        // attaching their symbols to files.last() would fabricate join keys
        let mut files_capped = false;
        let mut symbols: BTreeSet<String> = BTreeSet::new();
        let mut hunks: Vec<HunkSpan> = Vec::new();
        let mut extra_hunks = 0usize;
        // (file, written target, syntax) — resolution is deferred until the
        // whole commit is scanned and the file list is complete
        let mut raw_imports: BTreeSet<(String, String, ImportKind)> = BTreeSet::new();
        for line in body.lines() {
            if let Some(rest) = line.strip_prefix("diff --git a/") {
                match rest.split_once(" b/") {
                    // git C-quotes exotic paths; the +++ line below re-captures them
                    Some((_, b)) if !b.contains('"') => {
                        push_file(&mut files, b.trim(), &mut extra_files, &mut files_capped);
                    }
                    _ => {}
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
                let ctx = parts.next().unwrap_or("");
                let sym = leading_identifier(ctx);
                if let Some(file) = files.last().filter(|_| !files_capped) {
                    if let Some(sym) = sym.as_ref()
                        && symbols.len() < MAX_SYMBOLS
                    {
                        symbols.insert(format!("{file}/{sym}"));
                    }
                    // blame anchors: the +c[,d] side is where the new lines live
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
            } else if line.starts_with('+') || line.starts_with('-') {
                let text = line.trim_start_matches(['+', '-']);
                // import edges ride the changed lines. Identifier-shaped
                // names in the diff body are not copied onto the record:
                // a `mentions:` line would become an entity-name join key.
                if raw_imports.len() < MAX_IMPORTS
                    && let Some(file) = files.last().filter(|_| !files_capped)
                    && let Some((target, kind)) = import_target(text)
                {
                    raw_imports.insert((file.clone(), target, kind));
                }
            }
        }

        // resolve import edges against this commit's own file list — exact
        // module-segment matching only; anything else stays unresolved
        let mut imports: Vec<(String, String, bool)> = Vec::new();
        for (file, target, kind) in raw_imports {
            if imports.len() >= MAX_IMPORTS {
                break;
            }
            let resolved = resolve_import(&target, kind, &files);
            imports.push(match resolved {
                Some(path) => (file, path, true),
                None => (file, target, false),
            });
        }
        let mut lock_bumps = lock_bumps_from_diff(body);
        let extra_lock_bumps = lock_bumps.len().saturating_sub(MAX_LOCK_BUMPS);
        lock_bumps.truncate(MAX_LOCK_BUMPS);
        let extra_fixes = fixes.len().saturating_sub(MAX_FIXES);
        let mut fixes = fixes;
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

/// New side of an `@@` header's range list: the `+c[,d]` token, parsed as
/// (start, len). An omitted `,d` means a single-line hunk (len 1). A missing
/// or malformed `+` token yields `None` and the hunk is skipped.
fn parse_new_side(ranges: &str) -> Option<(u32, u32)> {
    let plus = ranges.split_whitespace().find(|t| t.starts_with('+'))?;
    let mut it = plus.strip_prefix('+')?.splitn(2, ',');
    let start = it.next()?.parse().ok()?;
    let len = match it.next() {
        Some(l) => l.parse().ok()?,
        None => 1,
    };
    Some((start, len))
}

/// If `text` (a changed diff line with its +/- markers stripped) is an
/// import/use statement, return its written target and syntax family.
/// Exact prefixes only: `use <path>::...`, `import x.y.z` (multi-segment, so
/// stdlib noise like `import os` is not an edge), `from x.y import z`, and
/// `#include "p"` / `#include <p>`.
fn import_target(text: &str) -> Option<(String, ImportKind)> {
    let t = text.trim();
    if let Some(rest) = t.strip_prefix("use ") {
        // `use a::b::{c, d};` / `use a::b as c;` — keep the path before the
        // group brace, the alias, or the semicolon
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
        let stripped = path.trim_start_matches('.');
        return (dotted_like(path) && stripped.contains('.'))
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

/// A `::`-separated path of identifier segments (`crate::store::Store`).
fn rust_like(path: &str) -> bool {
    let p = path.trim();
    !p.is_empty()
        && p.split("::")
            .all(|seg| !seg.is_empty() && seg.chars().all(|c| c.is_alphanumeric() || c == '_'))
}

/// A `.`-separated module path (`x.y.z`, `.relative.mod` allowed).
fn dotted_like(path: &str) -> bool {
    let stripped = path.trim().trim_start_matches('.');
    !stripped.is_empty()
        && stripped
            .split('.')
            .all(|seg| !seg.is_empty() && seg.chars().all(|c| c.is_alphanumeric() || c == '_'))
}

/// Resolve a written import target to a repo-relative path using ONLY the
/// same commit's file list: exact string/module-segment matching, no fuzzy
/// matching, no guessing. File candidates win over module-dir candidates and
/// the longest (most specific) module path is tried first.
fn resolve_import(target: &str, kind: ImportKind, files: &[String]) -> Option<String> {
    let mut file_cands: Vec<String> = Vec::new();
    let mut dir_cands: Vec<String> = Vec::new();
    match kind {
        ImportKind::Rust => {
            let mut segs: Vec<&str> = target.split("::").collect();
            // `crate` is the crate root and roots at src/; `self`/`super` and
            // external crates have no deterministic repo mapping and stay
            // unresolved unless their segments happen to match exactly
            if let Some(first) = segs.first_mut()
                && *first == "crate"
            {
                *first = "src";
            }
            let joined = segs.join("/");
            if segs.len() >= 2 {
                // `a::b::Item` — Item is an item in module a::b (the common
                // reading of a CamelCase tail) or a module itself
                let module = segs.get(..segs.len() - 1).unwrap_or(&[]).join("/");
                if module == "src" {
                    // item re-exported from the crate root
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
            // python-style: x/y/z.py before x/y.py before x.py, each with an
            // __init__.py variant; bare prefixes act as module dirs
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
    // pass 1: exact file hit
    for cand in &file_cands {
        if let Some(f) = files.iter().find(|f| *f == cand) {
            return Some(f.clone());
        }
    }
    // pass 2: a module dir of a committed file
    for cand in &dir_cands {
        if files
            .iter()
            .any(|f| f.rsplit_once('/').is_some_and(|(d, _)| d == cand))
        {
            return Some(cand.clone());
        }
    }
    None
}

/// Leading identifier of a hunk-header context, skipping language keywords:
/// `@@ -1,2 +3,4 @@ fn write_file(x: u8)` -> `write_file`,
/// `@@ ... @@ def save(self)` -> `save`.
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
    // value-taking keywords ("return None;", "return true") hand us a VALUE,
    // not a declaration name; language literals are never hunk symbols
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
    let mut ident = String::new();
    for raw in ctx.split_whitespace() {
        let word = raw.trim_start_matches('&');
        if word.is_empty() {
            continue;
        }
        if ident.is_empty() && KEYWORDS.contains(&word) {
            continue;
        }
        // cut at the first non-identifier char: "write_event(self," -> "write_event"
        ident = word
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        break;
    }
    let lower = ident.to_lowercase();
    (!ident.is_empty()
        && ident.chars().any(|c| !c.is_ascii_digit())
        && !JUNK.contains(&lower.as_str()))
    .then_some(ident)
}

/// Content for a commit record. Files, modules, symbols, hunks and import
/// edges are the handles the diff structure recorded. Changed-line
/// identifiers are not copied onto a `mentions:` line.
pub fn record_content(c: &GitCommit) -> String {
    use std::fmt::Write as _;
    let mut s = format!("commit {} {}", c.sha, c.subject);
    if !c.files.is_empty() {
        s.push_str("\nfiles: ");
        s.push_str(&c.files.join(", "));
        if c.extra_files > 0 {
            let _ = write!(s, " (+{} more)", c.extra_files);
        }
    }
    // Only multi-segment module paths pass the shape test; single-segment dirs
    // ("src") are already covered by the file entities beneath them.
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
        // keep the joined list bounded (~400 chars); dropped spans are counted
        // together with extra_hunks so truncation stays visible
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
                    // unresolved stays unresolved AND visible
                    format!("{file}->?{target}")
                }
            })
            .collect();
        s.push_str(&pairs.join(", "));
    }
    s
}

/// Extract X.Y / X.Y.Z version tokens from prose ("worked in 1.41.0, broke in 1.42.1").
/// Groups are capped at 3 digits so calendar strings ("2026.09") don't match.
pub fn extract_versions(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut tok = String::new();
    let flush = |tok: &mut String, out: &mut Vec<String>| {
        let groups: Vec<&str> = tok.split('.').collect();
        let ok = groups.len() >= 2
            && groups.len() <= 3
            && groups
                .iter()
                .all(|g| !g.is_empty() && g.len() <= 3 && g.chars().all(|c| c.is_ascii_digit()));
        if ok && !out.iter().any(|v| v == tok) {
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
    let max_len = lhs_parts.len().max(rhs_parts.len());
    for idx in 0..max_len {
        let (lhs_num, rhs_num) = (
            lhs_parts.get(idx).copied().unwrap_or(0),
            rhs_parts.get(idx).copied().unwrap_or(0),
        );
        if lhs_num != rhs_num {
            return lhs_num.cmp(&rhs_num);
        }
    }
    std::cmp::Ordering::Equal
}

/// Tags embedding one of `versions` ("v1.42.1", "release-1.42.1"). Returns the
/// matching tag names, sorted ascending by version.
pub fn match_version_tags(tags: &[&str], versions: &[String]) -> Vec<String> {
    let mut matched: Vec<String> = tags
        .iter()
        .filter(|t| {
            versions.iter().any(|v| {
                t.rsplit(['v', '-', '_'])
                    .any(|seg| extract_versions(seg).iter().any(|ev| ev == v))
            })
        })
        .map(ToString::to_string)
        .collect();
    matched.sort_by(|a, b| cmp_version(a, b));
    matched
}

/// (worked_in = lowest, broke_in = highest) when at least two distinct
/// versions matched — the "broke after upgrading" window.
pub fn version_range(matched_tags: &[String]) -> Option<(String, String)> {
    let mut versions: Vec<String> = matched_tags
        .iter()
        .filter_map(|t| extract_versions(t).into_iter().next_back())
        .collect();
    versions.sort_by(|a, b| cmp_version(a, b));
    versions.dedup();
    if versions.len() < 2 {
        return None;
    }
    versions.first().cloned().zip(versions.last().cloned())
}

/// SHAs from `git rev-list A..B` output, lowercased.
pub fn parse_rev_list(raw: &str) -> std::collections::HashSet<String> {
    raw.lines()
        .map(|l| l.trim().to_ascii_lowercase())
        .filter(|l| !l.is_empty())
        .collect()
}
