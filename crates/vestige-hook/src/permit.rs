//! Owner permit signatures. The command that grants a permit signs it here, and every gate that
//! consumes one verifies it here. A permit with no valid signature, or with no key to check it
//! against, allows nothing.

use std::fmt::Write as _;
use std::path::Path;

use serde_json::Value;
use sha2::{Digest, Sha256};

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut out, b| {
            let _ = write!(out, "{b:02x}"); // SILENT-OK: fmt::Write to String cannot fail
            out
        })
}

fn push_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32); // SILENT-OK: fmt::Write to String cannot fail
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_canonical_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => push_json_string(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_json(x, out);
            }
            out.push(']');
        }
        Value::Object(o) => {
            let mut keys: Vec<&String> = o.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if let Some(child) = o.get(k) {
                    if i > 0 {
                        out.push(',');
                    }
                    push_json_string(k, out);
                    out.push(':');
                    write_canonical_json(child, out);
                }
            }
            out.push('}');
        }
    }
}

fn push_digest_field(hasher: &mut Sha256, field: &str) {
    let len = u64::try_from(field.len()).unwrap_or(u64::MAX);
    hasher.update(len.to_le_bytes());
    hasher.update(field.as_bytes());
}

/// Shared v2 domain-separated 64-char SHA-256 action digest used by both `vestige-hook`
/// and `vestige-mcp` so granted single-use permits match across crates.
#[allow(
    clippy::too_many_arguments,
    reason = "canonical v2 permit digest binds every action field"
)]
pub fn compute_action_digest_v2(
    tool_name: &str,
    cwd: Option<&str>,
    command: Option<&str>,
    file_path: Option<&str>,
    extra_paths: &[String],
    old_text: Option<&str>,
    new_text: Option<&str>,
    tool_input: &Value,
) -> String {
    let cwd_norm = cwd.unwrap_or("").replace('\\', "/");
    let cmd = command.unwrap_or("");
    let file_norm = file_path.unwrap_or("").replace('\\', "/");
    let old_s = old_text.unwrap_or("");
    let new_s = new_text.unwrap_or("");
    let mut extras: Vec<String> = extra_paths
        .iter()
        .map(|p| p.replace('\\', "/"))
        .filter(|p| p != &file_norm)
        .collect();
    extras.sort();
    extras.dedup();
    let mut input_text = String::new();
    write_canonical_json(tool_input, &mut input_text);
    let input_sha = sha256_hex(input_text.as_bytes());

    let mut hasher = Sha256::new();
    hasher.update(b"vestige:permit-action-digest:v2\0");
    push_digest_field(&mut hasher, tool_name);
    push_digest_field(&mut hasher, &cwd_norm);
    push_digest_field(&mut hasher, cmd);
    push_digest_field(&mut hasher, &file_norm);
    let extra_count = u64::try_from(extras.len()).unwrap_or(u64::MAX);
    hasher.update(extra_count.to_le_bytes());
    for ex in &extras {
        push_digest_field(&mut hasher, ex);
    }
    push_digest_field(&mut hasher, old_s);
    push_digest_field(&mut hasher, new_s);
    push_digest_field(&mut hasher, &input_sha);

    hasher
        .finalize()
        .iter()
        .fold(String::with_capacity(64), |mut out, b| {
            let _ = write!(out, "{b:02x}"); // SILENT-OK: fmt::Write to String cannot fail
            out
        })
}

/// File name of the 32-byte signing key, under the Operator home (or a store data dir).
pub const KEY_FILE: &str = "permit.key";

fn mac(key: &[u8; 32], action_digest: &str, expires: i64) -> blake3::Hash {
    blake3::keyed_hash(key, format!("{action_digest}:{expires}").as_bytes())
}

/// The `sig` field of a permit for `action_digest` that expires at `expires` (Unix seconds).
pub fn sign(key: &[u8; 32], action_digest: &str, expires: i64) -> String {
    mac(key, action_digest, expires).to_hex().to_string()
}

/// The key in the file at `path`, or `None` when it is missing, unreadable or not 32 bytes.
pub fn load_key(path: &Path) -> Option<[u8; 32]> {
    let bytes = std::fs::read(path).ok()?; // SILENT-OK: no readable key refuses every permit
    <[u8; 32]>::try_from(bytes.as_slice()).ok() // SILENT-OK: a wrong-sized key refuses too
}

/// True only when the key at `key_path` is readable and 32 bytes long, and `permit` carries the
/// signature that key makes over `action_digest` and `expires`.
pub fn verify(key_path: &Path, action_digest: &str, expires: i64, permit: &Value) -> bool {
    let Some(key) = load_key(key_path) else {
        return false;
    };
    let Some(sig) = permit
        .get("sig")
        .or_else(|| permit.get("signature"))
        .and_then(Value::as_str)
    else {
        return false;
    };
    // `blake3::Hash` compares in constant time.
    blake3::Hash::from_hex(sig.trim()).is_ok_and(|given| given == mac(&key, action_digest, expires))
}

/// Domain tag for a `PERMIT_GRANTED` receipt line. Receipts are readable, and a permit file's
/// message begins with a hex action digest, so a line's signature never works as a permit file.
const RECEIPT_DOMAIN: &str = "vestige:permit-receipt:v1";

fn receipt_mac(
    key: &[u8; 32],
    action_digest: &str,
    expires: i64,
    session: &str,
    stop_receipt: &str,
) -> blake3::Hash {
    let fields = serde_json::json!([
        RECEIPT_DOMAIN,
        action_digest,
        expires,
        session,
        stop_receipt
    ]);
    blake3::keyed_hash(key, fields.to_string().as_bytes())
}

/// The `permit_sig` field of a `PERMIT_GRANTED` receipt line.
pub fn sign_receipt(
    key: &[u8; 32],
    action_digest: &str,
    expires: i64,
    session: &str,
    stop_receipt: &str,
) -> String {
    receipt_mac(key, action_digest, expires, session, stop_receipt)
        .to_hex()
        .to_string()
}

/// What a `PERMIT_GRANTED` receipt line grants, once its signature has checked out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReceiptGrant {
    pub expires: i64,
    pub sig: String,
}

fn text<'a>(line: &'a Value, field: &str) -> Option<&'a str> {
    line.get(field).and_then(Value::as_str)
}

/// `Some` only when `line` is signed by `key` over its action digest, expiry, session and stop.
/// An expired grant still verifies; the caller decides what a past grant may do.
pub fn verify_receipt(key: &[u8; 32], line: &Value) -> Option<ReceiptGrant> {
    let expires = line.get("permit_expires").and_then(Value::as_i64)?;
    let sig = text(line, "permit_sig")?;
    let expected = receipt_mac(
        key,
        text(line, "action_digest")?,
        expires,
        text(line, "session")?,
        text(line, "stop_receipt").unwrap_or(""),
    );
    let given = blake3::Hash::from_hex(sig).ok()?; // SILENT-OK: a malformed signature refuses
    (given == expected).then(|| ReceiptGrant {
        expires,
        sig: sig.to_ascii_lowercase(),
    })
}
