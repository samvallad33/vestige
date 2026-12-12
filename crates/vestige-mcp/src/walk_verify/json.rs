//! Python's JSON forms, byte for byte, and the two hashes built on them.
//!
//! The probe chain and the frozen protocol are hashed over the text Python's
//! `json.dumps(value, sort_keys=True, separators=(",", ":"))` writes: keys
//! sorted, no spaces, every character outside printable ASCII escaped as
//! `\uXXXX` (UTF-16 surrogate pairs above the BMP), floats as `repr(float)`.
//! [`canonical_json`] is that form, so a chain written here verifies in the
//! reference tool and the other way round.

use std::fmt::Write as _;

use serde_json::{Map, Number, Value};
use sha2::{Digest, Sha256};

/// One probe-log entry, as it is hashed and as the report stores it.
pub(super) type Entry = Map<String, Value>;

/// The `prev` of the first entry of a chain.
pub(super) const ZERO_HASH: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// `json.dumps(value, sort_keys=True, separators=(",", ":"))`, byte for byte.
pub(super) fn canonical_json(value: &Value) -> String {
    let mut out = String::new();
    write_canonical(value, &mut out);
    out
}

fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(number) => write_number(number, out),
        Value::String(text) => write_string(text, out),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => write_object(map, &[], out),
    }
}

fn sorted_keys<'a>(map: &'a Map<String, Value>, skip: &[&str]) -> Vec<&'a String> {
    let mut keys: Vec<&String> = map
        .keys()
        .filter(|key| !skip.contains(&key.as_str()))
        .collect();
    // Byte order of UTF-8 is code point order, which is how Python sorts.
    keys.sort();
    keys
}

fn write_object(map: &Map<String, Value>, skip: &[&str], out: &mut String) {
    out.push('{');
    for (index, key) in sorted_keys(map, skip).into_iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        write_string(key, out);
        out.push(':');
        if let Some(value) = map.get(key) {
            write_canonical(value, out);
        }
    }
    out.push('}');
}

/// Python's `ensure_ascii` string form: printable ASCII as is, the short
/// escapes, and `\uXXXX` (lowercase hex, surrogate pairs) for the rest.
fn write_string(text: &str, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            _ => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
        }
    }
    out.push('"');
}

fn write_number(number: &Number, out: &mut String) {
    if let Some(value) = number.as_i64() {
        out.push_str(&value.to_string());
    } else if let Some(value) = number.as_u64() {
        out.push_str(&value.to_string());
    } else if let Some(value) = number.as_f64() {
        out.push_str(&float_repr(value));
    } else {
        out.push_str(&number.to_string());
    }
}

/// `repr(float)`: the shortest digits that round-trip, as a plain decimal
/// with at least one fractional digit, or with a signed two-digit exponent
/// below 1e-4 and from 1e16 up. A value that is not finite prints the way
/// `json.dumps` prints it; a JSON number never holds one.
pub(super) fn float_repr(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0"
        } else {
            "0.0"
        }
        .to_string();
    }
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", mantissa),
    };
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    if digits.is_empty() {
        return scientific;
    }
    if !(-4..16).contains(&exponent) {
        let (first, rest) = digits.split_at(1);
        let fraction = if rest.is_empty() {
            String::new()
        } else {
            format!(".{rest}")
        };
        let exponent_sign = if exponent < 0 { '-' } else { '+' };
        format!(
            "{sign}{first}{fraction}e{exponent_sign}{:02}",
            exponent.unsigned_abs()
        )
    } else if exponent < 0 {
        let zeros = "0".repeat(
            usize::try_from(exponent.unsigned_abs())
                .unwrap_or(0)
                .saturating_sub(1),
        );
        format!("{sign}0.{zeros}{digits}")
    } else {
        let whole = usize::try_from(exponent).unwrap_or(0) + 1;
        if digits.len() <= whole {
            let zeros = "0".repeat(whole - digits.len());
            format!("{sign}{digits}{zeros}.0")
        } else {
            let (integer, fraction) = digits.split_at(whole);
            format!("{sign}{integer}.{fraction}")
        }
    }
}

/// `json.dumps(value, indent=1, sort_keys=True)`: the layout of the report.
pub(super) fn pretty_json(value: &Value) -> String {
    let mut out = String::new();
    write_pretty(value, 0, &mut out);
    out
}

fn write_pretty(value: &Value, depth: usize, out: &mut String) {
    let line = |depth: usize, out: &mut String| {
        out.push('\n');
        out.push_str(&" ".repeat(depth));
    };
    match value {
        Value::Array(items) if !items.is_empty() => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                line(depth + 1, out);
                write_pretty(item, depth + 1, out);
            }
            line(depth, out);
            out.push(']');
        }
        Value::Object(map) if !map.is_empty() => {
            out.push('{');
            for (index, key) in sorted_keys(map, &[]).into_iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                line(depth + 1, out);
                write_string(key, out);
                out.push_str(": ");
                if let Some(value) = map.get(key) {
                    write_pretty(value, depth + 1, out);
                }
            }
            line(depth, out);
            out.push('}');
        }
        other => write_canonical(other, out),
    }
}

/// The hash of one entry: `sha256(prev + canonical JSON of the entry without
/// its "hash" field)`, hex.
pub(super) fn chain_hash(prev: &str, entry: &Entry) -> String {
    let mut body = String::from(prev);
    write_object(entry, &["hash"], &mut body);
    sha256_hex(body.as_bytes())
}

/// The hash of a frozen protocol: sha256 over the canonical JSON of its
/// fields, without the `sha256` and `memory` the report adds afterwards.
pub(super) fn protocol_hash(protocol: &Map<String, Value>) -> String {
    let mut body = String::new();
    write_object(protocol, &["sha256", "memory"], &mut body);
    sha256_hex(body.as_bytes())
}
