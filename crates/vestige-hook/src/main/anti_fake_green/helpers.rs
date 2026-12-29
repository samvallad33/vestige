use super::{Path, TOL_KEYS};

pub(super) fn extract_sut_stem(file_path: &str) -> Option<String> {
    let stem = Path::new(file_path)
        .file_stem()?
        .to_str()?
        .to_ascii_lowercase();
    let stripped = stem
        .strip_prefix("test_")
        .or_else(|| stem.strip_suffix("_test"))
        .or_else(|| stem.strip_suffix(".test"))
        .or_else(|| stem.strip_suffix("_spec"))
        .or_else(|| stem.strip_suffix(".spec"))?;
    if stripped.is_empty() || matches!(stripped, "index" | "main" | "mod" | "tests" | "test") {
        None
    } else {
        Some(stripped.to_string())
    }
}

pub(super) fn first_quoted_str(s: &str) -> Option<&str> {
    let q_idx = s.find(['"', '\''])?;
    let quote = s.as_bytes().get(q_idx).copied()? as char;
    let rest = s.get(q_idx + 1..)?;
    let end = rest.find(quote)?;
    rest.get(..end)
}

pub(super) fn extract_named_tols(code: &str) -> Vec<(String, f64)> {
    let low = code.to_ascii_lowercase();
    let mut out = Vec::new();
    for key in TOL_KEYS {
        let mut rest = low.as_str();
        while let Some(pos) = rest.find(key) {
            let before_ok = pos == 0
                || rest
                    .as_bytes()
                    .get(pos - 1)
                    .is_some_and(|b| !b.is_ascii_alphanumeric() && *b != b'_');
            let after = rest.get(pos + key.len()..).unwrap_or("");
            if before_ok
                && let Some(eq_tail) = after.trim_start().strip_prefix('=')
                && let Some(num) = parse_leading_float(eq_tail.trim_start())
            {
                out.push((key.to_string(), num));
            }
            rest = after;
        }
    }
    out
}

pub(super) fn extract_sci_floats(code: &str) -> Vec<f64> {
    code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '+'))
        .filter(|tok| {
            (tok.contains("e-") || tok.contains("E-"))
                && tok.as_bytes().first().is_some_and(u8::is_ascii_digit)
        })
        .filter_map(|tok| tok.parse::<f64>().ok()) // SILENT-OK: non-float tokens are skipped during tolerance extraction
        .collect()
}

pub(super) fn parse_leading_float(s: &str) -> Option<f64> {
    let len = s
        .bytes()
        .take_while(|b| b.is_ascii_digit() || matches!(*b, b'.' | b'e' | b'E' | b'-' | b'+'))
        .count();
    let tok = s.get(..len)?;
    if tok.is_empty() {
        None
    } else {
        tok.parse::<f64>().ok() // SILENT-OK: non-numeric tolerance expression is ignored
    }
}

pub(super) fn extract_tier3_ident(code: &str) -> Option<&str> {
    for pat in ["assert_eq!(", "strictEqual("] {
        if let Some((_, tail)) = code.split_once(pat) {
            return first_ident(tail);
        }
    }
    if let Some((_, tail)) = code.split_once("expect(")
        && tail.contains(".toEqual(")
    {
        return first_ident(tail);
    }
    None
}

pub(super) fn extract_tier1_ident(code: &str) -> Option<&str> {
    if let Some((_, tail)) = code.split_once("assert!(")
        && (tail.contains("> 0")
            || tail.contains(">= 0")
            || tail.contains(".is_some()")
            || tail.contains(".is_ok()"))
    {
        return first_ident(tail);
    }
    if let Some((_, tail)) = code.split_once("expect(")
        && tail.contains(".toBeTruthy(")
    {
        return first_ident(tail);
    }
    None
}

pub(super) fn first_ident(s: &str) -> Option<&str> {
    let start = s
        .bytes()
        .position(|b| b.is_ascii_alphabetic() || b == b'_')?;
    let rest = s.get(start..)?;
    let len = rest
        .bytes()
        .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
        .count();
    let id = rest.get(..len)?;
    if matches!(
        id,
        "true" | "false" | "null" | "None" | "Some" | "Ok" | "Err"
    ) {
        None
    } else {
        Some(id)
    }
}
