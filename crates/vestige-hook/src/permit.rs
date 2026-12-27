//! Owner permit signatures. The command that grants a permit signs it here, and every gate that
//! consumes one verifies it here. A permit with no valid signature, or with no key to check it
//! against, allows nothing.

use std::path::Path;

use serde_json::Value;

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
