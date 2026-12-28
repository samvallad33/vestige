use super::*;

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

pub(super) fn parse_version(ver: &str) -> Vec<u64> {
    ver.split('.').map(|seg| seg.parse().unwrap_or(0)).collect()
}

pub(super) fn cmp_version(lhs_ver: &str, rhs_ver: &str) -> std::cmp::Ordering {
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
