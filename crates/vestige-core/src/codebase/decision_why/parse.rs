use super::{RejectedAlternative, Value};

pub(super) fn collapse_single_line(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Split `s` on the first occurrence of `sep` that lies strictly outside backticked code spans.
/// Preserves backticked Rust/TS types like `` `fn() -> Result<T, E>` `` and `` `Box<[u8; 32]>` ``.
pub(super) fn split_once_outside_backticks<'a>(
    s: &'a str,
    sep: &str,
) -> Option<(&'a str, &'a str)> {
    if sep.is_empty() || s.len() < sep.len() {
        return None;
    }
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut backtick_fence_len: usize = 0;

    while i < bytes.len() {
        if bytes.get(i) == Some(&b'`') {
            let mut run = 0usize;
            while bytes.get(i + run) == Some(&b'`') {
                run += 1;
            }
            if backtick_fence_len == 0 {
                backtick_fence_len = run;
            } else if run == backtick_fence_len {
                backtick_fence_len = 0;
            }
            i += run;
            continue;
        }
        if backtick_fence_len == 0
            && s.is_char_boundary(i)
            && s.get(i..).is_some_and(|tail| tail.starts_with(sep))
        {
            let lhs = s.get(..i)?;
            let rhs = s.get(i + sep.len()..)?;
            return Some((lhs, rhs));
        }
        i += 1;
    }
    None
}

/// Split `s` on every occurrence of `sep` that lies strictly outside backticked code spans.
pub(super) fn split_all_outside_backticks<'a>(s: &'a str, sep: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut rest = s;
    while let Some((head, tail)) = split_once_outside_backticks(rest, sep) {
        out.push(head);
        rest = tail;
    }
    out.push(rest);
    out
}

pub(super) fn parse_rejected_entry_str(raw: &str) -> RejectedAlternative {
    let trimmed = raw
        .trim()
        .trim_start_matches('-')
        .trim_start_matches('*')
        .trim();
    for sep in [
        "=> REJECTED:",
        "=> rejected:",
        "-> REJECTED:",
        "-> rejected:",
        " => ",
        " -> ",
        "=>",
        "->",
        " — ",
    ] {
        if let Some((alt, why)) = split_once_outside_backticks(trimmed, sep) {
            let clean_why = why
                .trim()
                .strip_prefix("REJECTED:")
                .or_else(|| why.trim().strip_prefix("rejected:"))
                .unwrap_or(why)
                .trim();
            return RejectedAlternative {
                alternative: collapse_single_line(alt),
                why_rejected: collapse_single_line(clean_why),
            };
        }
    }
    for sep in [" because ", ": "] {
        if let Some((alt, why)) = split_once_outside_backticks(trimmed, sep) {
            return RejectedAlternative {
                alternative: collapse_single_line(alt),
                why_rejected: collapse_single_line(why),
            };
        }
    }
    RejectedAlternative {
        alternative: collapse_single_line(trimmed),
        why_rejected: String::new(),
    }
}

pub(super) fn parse_rejected_value(val: &Value) -> Vec<RejectedAlternative> {
    let Some(arr) = val.as_array() else {
        return val
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(Vec::new, |s| {
                split_all_outside_backticks(s, ";")
                    .into_iter()
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                    .map(parse_rejected_entry_str)
                    .collect()
            });
    };
    let mut out = Vec::new();
    for item in arr {
        if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
            out.push(parse_rejected_entry_str(s));
        } else if let Some(obj) = item.as_object() {
            let pick = |keys: &[&str]| -> String {
                keys.iter()
                    .find_map(|k| obj.get(*k))
                    .and_then(Value::as_str)
                    .map_or_default(collapse_single_line)
            };
            let alternative = pick(&["alternative", "option", "approach", "name"]);
            let why_rejected = pick(&[
                "why_rejected",
                "whyRejected",
                "reason",
                "failure_reason",
                "why",
            ]);
            if !alternative.is_empty() || !why_rejected.is_empty() {
                out.push(RejectedAlternative {
                    alternative,
                    why_rejected,
                });
            }
        }
    }
    out
}

pub(super) fn is_invisible_or_bidi_format(c: char) -> bool {
    c == '\0'
        || matches!(
            u32::from(c),
            0x00AD
                | 0x061C
                | 0x180E
                | 0x200B..=0x200F
                | 0x202A..=0x202E
                | 0x2060..=0x206F
                | 0xFEFF
                | 0xFFF9..=0xFFFB
                | 0xE0000..=0xE007F
        )
}

pub(super) fn strip_invisible_format_chars(s: &str) -> String {
    if !s.chars().any(is_invisible_or_bidi_format) {
        return s.to_string();
    }
    s.chars()
        .filter(|&c| !is_invisible_or_bidi_format(c))
        .collect()
}

pub(super) fn is_ascii_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}
