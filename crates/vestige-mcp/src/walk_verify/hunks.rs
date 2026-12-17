//! A commit's changes as independently applicable units, and Zeller's ddmin over them.

use std::cell::Cell;

use super::text::split_lines;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Unit {
    pub file: String,
    pub header: Vec<u8>,
    pub body: Vec<u8>,
    pub start: u64,
    pub added: Vec<String>,
}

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
        match rest.iter().position(|&b| b == b'\n') {
            Some(nl) => start += nl + 1,
            None => break,
        }
    }
    offsets
}

fn line_at(text: &[u8], offset: usize) -> &[u8] {
    let rest = text.get(offset..).unwrap_or_default();
    let end = rest.iter().position(|&b| b == b'\n').unwrap_or(rest.len());
    rest.get(..end).unwrap_or(rest)
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

fn diff_path(header: &[u8]) -> String {
    for prefix in [b"+++ b/".as_slice(), b"--- a/".as_slice()] {
        for offset in line_starts_with(header, prefix) {
            let rest = line_at(header, offset)
                .strip_prefix(prefix)
                .unwrap_or_default();
            let rest = rest.strip_suffix(b"\t").unwrap_or(rest);
            if !rest.is_empty() {
                return String::from_utf8_lossy(rest).into_owned();
            }
        }
    }
    String::from_utf8_lossy(line_at(header, 0)).into_owned()
}

fn hunk_start(hunk: &[u8]) -> u64 {
    let line = String::from_utf8_lossy(line_at(hunk, 0));
    (|| -> Option<u64> {
        let rest = line
            .strip_prefix("@@ -")?
            .trim_start_matches(|c: char| c.is_ascii_digit());
        let rest = rest.strip_prefix(',').map_or(rest, |c| {
            c.trim_start_matches(|ch: char| ch.is_ascii_digit())
        });
        let digits: String = rest
            .strip_prefix(" +")?
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        digits.parse().ok()
    })()
    .unwrap_or(0)
}

fn parse_hunk_counts_bytes(line: &[u8]) -> Option<(u64, u64)> {
    let text = std::str::from_utf8(line).ok()?;
    let rest = text.strip_prefix("@@ ")?;
    let (hdr, _) = rest.split_once(" @@")?;
    let mut old_c = None;
    let mut new_c = None;
    for tok in hdr.split_whitespace() {
        if let Some(o) = tok.strip_prefix('-') {
            old_c = match o.split_once(',') {
                Some((_, c)) => c.parse::<u64>().ok(),
                None => o.parse::<u64>().ok().map(|_| 1),
            };
        } else if let Some(n) = tok.strip_prefix('+') {
            new_c = match n.split_once(',') {
                Some((_, c)) => c.parse::<u64>().ok(),
                None => n.parse::<u64>().ok().map(|_| 1),
            };
        }
    }
    Some((old_c?, new_c?))
}

fn find_true_hunk_offsets(file_diff: &[u8]) -> Vec<usize> {
    let mut offsets = Vec::new();
    let mut start = 0usize;
    let mut old_rem = 0u64;
    let mut new_rem = 0u64;
    while let Some(rest) = file_diff.get(start..) {
        if rest.is_empty() {
            break;
        }
        let line = line_at(file_diff, start);
        if old_rem > 0 || new_rem > 0 {
            match line.first().copied() {
                Some(b'\\') => {}
                Some(b'-') if old_rem > 0 => old_rem -= 1,
                Some(b'+') if new_rem > 0 => new_rem -= 1,
                Some(b' ') | None if old_rem > 0 && new_rem > 0 => {
                    old_rem -= 1;
                    new_rem -= 1;
                }
                _ => {
                    old_rem = 0;
                    new_rem = 0;
                    if let Some((o, n)) = parse_hunk_counts_bytes(line) {
                        offsets.push(start);
                        old_rem = o;
                        new_rem = n;
                    }
                }
            }
        } else if let Some((o, n)) = parse_hunk_counts_bytes(line) {
            offsets.push(start);
            old_rem = o;
            new_rem = n;
        }
        match rest.iter().position(|&b| b == b'\n') {
            Some(nl) => start += nl + 1,
            None => break,
        }
    }
    offsets
}

pub(super) fn split_hunks(diff: &[u8]) -> Vec<Unit> {
    let mut units = Vec::new();
    let files = line_starts_with(diff, b"diff --git ");
    for (index, &begin) in files.iter().enumerate() {
        let end = files.get(index + 1).copied().unwrap_or(diff.len());
        let file_diff = diff.get(begin..end).unwrap_or_default();
        let hunks = find_true_hunk_offsets(file_diff);
        let header_end = hunks.first().copied().unwrap_or(file_diff.len());
        let header = file_diff.get(..header_end).unwrap_or(file_diff);
        let path = diff_path(header);
        if hunks.is_empty()
            || contains(header, b"new file mode")
            || contains(header, b"deleted file mode")
        {
            units.push(Unit {
                file: path,
                header: Vec::new(),
                body: file_diff.to_vec(),
                start: 0,
                added: Vec::new(),
            });
            continue;
        }
        for (pos, &hunk_begin) in hunks.iter().enumerate() {
            let hunk_end = hunks.get(pos + 1).copied().unwrap_or(file_diff.len());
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

pub(super) fn names_of(units: &[&Unit]) -> String {
    units
        .iter()
        .map(|u| format!("{}:{}", u.file, u.start))
        .collect::<Vec<_>>()
        .join(", ")
}

pub(super) fn ddmin<T, F>(items: Vec<T>, budget: &Cell<i64>, mut fails: F) -> Vec<T>
where
    T: Clone + PartialEq,
    F: FnMut(&[T]) -> bool,
{
    let mut items = items;
    let mut n = 2usize;
    while items.len() >= 2 && budget.get() > 0 {
        let size = (items.len() / n).max(1);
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
        if !moved && subsets.len() > 2 {
            for subset in &subsets {
                if budget.get() <= 0 {
                    break;
                }
                let complement: Vec<T> = items
                    .iter()
                    .filter(|item| !subset.contains(item))
                    .cloned()
                    .collect();
                if fails(&complement) {
                    items = complement;
                    n = (n - 1).max(2);
                    moved = true;
                    break;
                }
            }
        }
        if !moved {
            if n >= items.len() {
                break;
            }
            n = items.len().min(n * 2);
        }
    }
    items
}
