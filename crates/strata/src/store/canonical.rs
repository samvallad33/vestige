//! Canonical content identity for the proof-carrying write path.
//!
//! Two submissions are the *same memory* when their canonical forms byte
//! compare equal, regardless of Unicode composition, zero-width joinery, or
//! whitespace run widths. Case is identity: `API_TIMEOUT` and `api_timeout`
//! are different text, the way `Vestige` and `vestige` are different tags. The pipeline is pure: a function of
//! the submitted bytes only — no clock, no randomness, no network, no
//! HashMap-iteration-order input. Same bytes in, same bytes out, forever:
//! [`CANONICAL_PIPELINE_VERSION`] pins the behavior, and every response that
//! names a canonical hash also names the pipeline so a reader can tell which
//! normalization produced it.
//!
//! Determinism law (spec INGEST V5): sort or compare by bytes, then ids.
//! Everything here walks `char`s in order and emits one canonical `String`.

use unicode_normalization::UnicodeNormalization;

/// Version stamp of the canonicalization pipeline. Change it only with a
/// pipeline change; digests are comparable only within one version.
pub const CANONICAL_PIPELINE_VERSION: &str = "nfc-zwstrip-wscollapse-v1";

/// `source.system` value that marks a duplicate-echo node. Echo nodes are
/// created by the reinforcer after a canonical duplicate was found; they are
/// never indexed as dedup targets, so a duplicate of a duplicate still points
/// at the original.
pub const DUPLICATE_SOURCE: &str = "duplicate";

/// Canonical form of `content`:
///
/// 1. Unicode NFC (compose combining marks),
/// 2. strip the zero-width/format characters `U+200B..=U+200D` and `U+FEFF`
///    (none of them are Unicode whitespace, hence the explicit pass),
/// 3. collapse every run of Unicode whitespace to a single ASCII space,
/// 4. trim leading/trailing whitespace.
///
/// Case is kept. Folding it would make two memories that differ only in the
/// case of an identifier, an environment variable or a path the same memory,
/// and the second would never be stored.
///
/// Steps run in exactly this order; the version constant above names them.
pub fn canonicalize(content: &str) -> String {
    // 1: NFC. 2: zero-width / BOM strip.
    let mut stripped = String::with_capacity(content.len());
    for ch in content.nfc() {
        if matches!(ch, '\u{200B}'..='\u{200D}' | '\u{FEFF}') {
            continue;
        }
        stripped.push(ch);
    }
    // 3: collapse whitespace runs. `char::is_whitespace` is the Unicode
    // White_Space property (space, tab, NBSP, ideographic space, ...).
    let mut collapsed = String::with_capacity(stripped.len());
    let mut in_run = false;
    for ch in stripped.chars() {
        if ch.is_whitespace() {
            if !in_run {
                collapsed.push(' ');
                in_run = true;
            }
        } else {
            collapsed.push(ch);
            in_run = false;
        }
    }
    // 4: after collapse only ASCII spaces can remain at the ends.
    collapsed.trim().to_string()
}

/// blake3 over the canonical form of `content`, as bytes.
pub fn canonical_hash(content: &str) -> [u8; 32] {
    *blake3::hash(canonicalize(content).as_bytes()).as_bytes()
}

/// Lowercase hex of [`canonical_hash`]. This is the `canonicalHash` response
/// field and the input to [`intent_digest`].
pub fn canonical_hash_hex(content: &str) -> String {
    hex_lower(&canonical_hash(content))
}

/// The v1 intent (idempotency) digest: lowercase hex of blake3 over the
/// canonical JSON object
/// `{"content":<canonical_hash_hex>,"source":<source>,"tags":[...]}` with
/// `tags` sorted and deduplicated first.
///
/// The digest is over the canonical content *hash*, never the content bytes,
/// so a store never has to keep the original submission to recompute it, and
/// over the sorted tag list, so tag order never leaks into identity. The
/// JSON here is hand-serialized in a fixed key order (the crate keeps its
/// dependency footprint at borsh + blake3 + the strata siblings); the
/// escaping is standard minimal JSON (RFC 8259), so any conformant
/// serializer produces identical bytes for these shapes.
pub fn intent_digest(canonical_hash_hex: &str, source: &str, tags: &[String]) -> String {
    let mut tags: Vec<&str> = tags.iter().map(String::as_str).collect();
    tags.sort_unstable();
    tags.dedup();
    let mut json = String::with_capacity(
        64 + source.len() + tags.iter().map(|tag| tag.len() + 2).sum::<usize>(),
    );
    json.push_str("{\"content\":\"");
    json.push_str(canonical_hash_hex);
    json.push_str("\",\"source\":");
    push_json_string(&mut json, source);
    json.push_str(",\"tags\":[");
    for (index, tag) in tags.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        push_json_string(&mut json, tag);
    }
    json.push_str("]}");
    hex_lower(blake3::hash(json.as_bytes()).as_bytes())
}

/// Append `value` as a minimal-escaped JSON string (with quotes).
fn push_json_string(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                const HEX: [u8; 16] = *b"0123456789abcdef";
                let cp = c as u32;
                out.push_str("\\u00");
                out.push(char::from(
                    HEX.get((cp >> 4) as usize & 0x0f).copied().unwrap_or(b'0'),
                ));
                out.push(char::from(
                    HEX.get((cp & 0x0f) as usize).copied().unwrap_or(b'0'),
                ));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Lowercase hex, fixed-width two digits per byte.
fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from(
            HEX.get(usize::from(byte >> 4)).copied().unwrap_or(b'0'),
        ));
        out.push(char::from(
            HEX.get(usize::from(byte & 0x0f)).copied().unwrap_or(b'0'),
        ));
    }
    out
}
