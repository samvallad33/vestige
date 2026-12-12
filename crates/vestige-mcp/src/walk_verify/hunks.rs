//! A commit's changes as independently applicable units, and Zeller's ddmin
//! over them.

use std::cell::Cell;

use super::text::split_lines;

/// One independently applicable change of a commit: a hunk, or the whole
/// file diff for a file that is added, deleted, or has no hunks (binary,
/// mode change, pure rename).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Unit {
    pub file: String,
    /// The file's diff header, repeated before the hunks of one file. Empty
    /// for a whole-file unit, whose `body` carries its own header.
    pub header: Vec<u8>,
    pub body: Vec<u8>,
    /// First line of the hunk in the new file; 0 for a whole-file unit.
    pub start: u64,
    /// The lines the hunk adds, for display.
    pub added: Vec<String>,
}

/// Offsets of the lines of `text` that start with `prefix`.
fn line_starts_with(text: &[u8], prefix: &[u8]) -> Vec<usize> {
    let mut offsets = Vec::new();
    let mut start = 0;
    while let Some(rest) = text.get(start..) {
        if rest.is_empty() {
            break;
        }
        if rest.starts_with(prefix) {
            offsets.push(start);
        }
        match rest.iter().position(|byte| *byte == b'\n') {
            Some(newline) => start += newline + 1,
            None => break,
        }
    }
    offsets
}

/// The line that begins at `offset`, without its newline.
fn line_at(text: &[u8], offset: usize) -> &[u8] {
    let rest = text.get(offset..).unwrap_or_default();
    let end = rest
        .iter()
        .position(|byte| *byte == b'\n')
        .unwrap_or(rest.len());
    rest.get(..end).unwrap_or(rest)
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack
            .windows(needle.len())
            .any(|window| window == needle)
}

/// The path a file diff names in its header: `+++ b/<path>`, else
/// `--- a/<path>`, else the header's first line. git ends a name that holds
/// a space with a tab; that tab is not part of the name.
fn diff_path(header: &[u8]) -> String {
    for prefix in [&b"+++ b/"[..], &b"--- a/"[..]] {
        for offset in line_starts_with(header, prefix) {
            let line = line_at(header, offset);
            let rest = line.strip_prefix(prefix).unwrap_or_default();
            let rest = rest.strip_suffix(b"\t").unwrap_or(rest);
            if !rest.is_empty() {
                return String::from_utf8_lossy(rest).into_owned();
            }
        }
    }
    String::from_utf8_lossy(line_at(header, 0)).into_owned()
}

/// `N` of a hunk header `@@ -a[,b] +N[,d] @@`; 0 when it does not parse.
fn hunk_start(hunk: &[u8]) -> u64 {
    let line = String::from_utf8_lossy(line_at(hunk, 0)).into_owned();
    let parse = || -> Option<u64> {
        let rest = line.strip_prefix("@@ -")?;
        let rest = rest.trim_start_matches(|c: char| c.is_ascii_digit());
        let rest = match rest.strip_prefix(',') {
            Some(count) => count.trim_start_matches(|c: char| c.is_ascii_digit()),
            None => rest,
        };
        let rest = rest.strip_prefix(" +")?;
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        digits.parse().ok()
    };
    parse().unwrap_or(0)
}

/// Split a unified diff into units: one per hunk, or the whole file diff for
/// new, deleted and hunkless files.
pub(super) fn split_hunks(diff: &[u8]) -> Vec<Unit> {
    let mut units = Vec::new();
    let files = line_starts_with(diff, b"diff --git ");
    for (index, &begin) in files.iter().enumerate() {
        let end = files.get(index + 1).copied().unwrap_or(diff.len());
        let file_diff = diff.get(begin..end).unwrap_or_default();
        let hunks = line_starts_with(file_diff, b"@@ ");
        let header_end = hunks.first().copied().unwrap_or(file_diff.len());
        let header = file_diff.get(..header_end).unwrap_or(file_diff);
        let path = diff_path(header);
        let whole = hunks.is_empty()
            || contains(header, b"new file mode")
            || contains(header, b"deleted file mode");
        if whole {
            units.push(Unit {
                file: path,
                header: Vec::new(),
                body: file_diff.to_vec(),
                start: 0,
                added: Vec::new(),
            });
            continue;
        }
        for (position, &hunk_begin) in hunks.iter().enumerate() {
            let hunk_end = hunks.get(position + 1).copied().unwrap_or(file_diff.len());
            let hunk = file_diff.get(hunk_begin..hunk_end).unwrap_or_default();
            let text = String::from_utf8_lossy(hunk);
            let added = split_lines(&text)
                .into_iter()
                .skip(1)
                .filter_map(|line| line.strip_prefix('+'))
                .map(str::to_string)
                .collect();
            units.push(Unit {
                file: path.clone(),
                header: header.to_vec(),
                body: hunk.to_vec(),
                start: hunk_start(hunk),
                added,
            });
        }
    }
    units
}

/// The patch that applies exactly these units, in diff order: each file's
/// header once, then its hunks.
pub(super) fn patch_of(units: &[&Unit]) -> Vec<u8> {
    let mut patch = Vec::new();
    let mut last: Option<&[u8]> = None;
    for unit in units {
        if unit.header.is_empty() || last != Some(unit.header.as_slice()) {
            patch.extend_from_slice(&unit.header);
            last = Some(unit.header.as_slice());
        }
        patch.extend_from_slice(&unit.body);
    }
    patch
}

/// `file:line` of each unit, comma separated.
pub(super) fn names_of(units: &[&Unit]) -> String {
    units
        .iter()
        .map(|unit| format!("{}:{}", unit.file, unit.start))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Zeller's ddmin: shrink `items` to a 1-minimal subset for which `fails`
/// still holds. `fails` spends the budget; the search stops when it is used
/// up, and the subset returned then still fails but may shrink further.
pub(super) fn ddmin<T, F>(items: Vec<T>, budget: &Cell<i64>, mut fails: F) -> Vec<T>
where
    T: Clone + PartialEq,
    F: FnMut(&[T]) -> bool,
{
    let mut items = items;
    let mut n = 2usize;
    while items.len() >= 2 && budget.get() > 0 {
        let size = std::cmp::max(1, items.len() / n);
        let subsets: Vec<Vec<T>> = items.chunks(size).map(<[T]>::to_vec).collect();
        let mut moved = false;
        for subset in &subsets {
            if budget.get() <= 0 {
                break;
            }
            if fails(subset) {
                items.clone_from(subset);
                n = 2;
                moved = true;
                break;
            }
        }
        if !moved {
            for subset in &subsets {
                if budget.get() <= 0 || subsets.len() <= 2 {
                    break;
                }
                let complement: Vec<T> = items
                    .iter()
                    .filter(|item| !subset.contains(item))
                    .cloned()
                    .collect();
                if fails(&complement) {
                    items = complement;
                    n = std::cmp::max(n - 1, 2);
                    moved = true;
                    break;
                }
            }
        }
        if !moved {
            if n >= items.len() {
                break;
            }
            n = std::cmp::min(items.len(), n * 2);
        }
    }
    items
}
