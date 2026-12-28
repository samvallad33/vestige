use super::*;

pub(super) fn wrapped_sha_trailer(body: &str, prefix: &str, suffix: char) -> Option<String> {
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

pub(super) fn is_full_sha(s: &str) -> bool {
    s.len() == 40 && s.chars().all(|c| c.is_ascii_hexdigit())
}

pub(super) fn parent_shas(field: &str) -> Vec<String> {
    field
        .split_whitespace()
        .filter(|sha| is_full_sha(sha))
        .map(str::to_ascii_lowercase)
        .collect()
}

pub(super) fn split_log_chunk(chunk: &str) -> (&str, &str, bool) {
    if let Some((header, diff)) = chunk.split_once('\u{1d}') {
        (header, diff, true)
    } else if let Some((head, diff)) = chunk.split_once('\n') {
        (head, diff, false)
    } else {
        (chunk, "", false)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ImportKind {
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

pub(super) fn push_file(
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

pub(super) fn parse_new_side(ranges: &str) -> Option<(u32, u32)> {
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

pub(super) fn import_target(text: &str) -> Option<(String, ImportKind)> {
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

pub(super) fn rust_like(path: &str) -> bool {
    let p = path.trim();
    !p.is_empty()
        && p.split("::")
            .all(|seg| !seg.is_empty() && seg.chars().all(|c| c.is_alphanumeric() || c == '_'))
}

pub(super) fn dotted_like(path: &str) -> bool {
    let stripped = path.trim().trim_start_matches('.');
    !stripped.is_empty()
        && stripped
            .split('.')
            .all(|seg| !seg.is_empty() && seg.chars().all(|c| c.is_alphanumeric() || c == '_'))
}

pub(super) fn resolve_import(target: &str, kind: ImportKind, files: &[String]) -> Option<String> {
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

pub(super) fn leading_identifier(ctx: &str) -> Option<String> {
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
