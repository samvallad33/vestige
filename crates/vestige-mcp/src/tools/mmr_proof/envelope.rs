use super::*;

// ============================================================================
// 3. RFC 8785 JCS DSSE + C2SP SIGNED-NOTE V1.1.0 (`verify_strict`)
// ============================================================================

/// DSSE Pre-Authentication Encoding (PAE) per spec:
/// `"DSSEv1 " + SP + LEN(type) + SP + type + SP + LEN(body) + SP + body`.
#[must_use]
pub fn dsse_pae(payload_type: &str, payload: &[u8]) -> Vec<u8> {
    let header = format!(
        "DSSEv1 {} {} {} ",
        payload_type.len(),
        payload_type,
        payload.len()
    );
    let mut out = Vec::with_capacity(header.len() + payload.len());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(payload);
    out
}

/// Canonical RFC 8785 JCS DSSE envelope signed with Ed25519.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JcsDsseEnvelope {
    pub payload_type: String,
    pub payload_b64: String,
    pub key_id: String,
    pub signature_b64: String,
}

/// Sign a JSON statement using RFC 8785 JSON Canonicalization Scheme (JCS) + DSSE PAE + Ed25519.
pub fn sign_jcs_dsse(
    statement: &Value,
    signing_key: &SigningKey,
    key_id: &str,
) -> Result<JcsDsseEnvelope, String> {
    let canonical = serde_json_canonicalizer::to_vec(statement)
        .map_err(|e| format!("RFC 8785 JCS canonicalization failed: {e}"))?;
    let pae = dsse_pae(DSSE_PAYLOAD_TYPE, &canonical);
    let sig = signing_key.sign(&pae);
    Ok(JcsDsseEnvelope {
        payload_type: DSSE_PAYLOAD_TYPE.to_string(),
        payload_b64: base64::engine::general_purpose::STANDARD.encode(&canonical),
        key_id: key_id.to_string(),
        signature_b64: base64::engine::general_purpose::STANDARD.encode(sig.to_bytes()),
    })
}

/// Verify a JCS DSSE envelope using `ed25519_dalek::VerifyingKey::verify_strict`
/// (rejecting non-canonical / malleable signatures!).
pub fn verify_jcs_dsse_strict(
    envelope: &JcsDsseEnvelope,
    verifying_key: &VerifyingKey,
) -> Result<Vec<u8>, String> {
    let payload = base64::engine::general_purpose::STANDARD
        .decode(&envelope.payload_b64)
        .map_err(|e| format!("invalid DSSE payload base64: {e}"))?;
    let sig_bytes = base64::engine::general_purpose::STANDARD
        .decode(&envelope.signature_b64)
        .map_err(|e| format!("invalid DSSE signature base64: {e}"))?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| "DSSE signature must be exactly 64 bytes".to_string())?;
    let sig = Signature::from_bytes(&sig_arr);
    let pae = dsse_pae(&envelope.payload_type, &payload);
    verifying_key
        .verify_strict(&pae, &sig)
        .map_err(|e| format!("strict Ed25519 DSSE verification failed: {e}"))?;
    Ok(payload)
}

/// Format a deterministic C2SP `signed-note` v1.1.0 artifact signing `note_body`
/// (must end with `\n`) using `ed25519-dalek` and a 4-byte BLAKE3 key hash prefix.
pub fn format_c2sp_signed_note(
    signer_name: &str,
    note_body: &str,
    signing_key: &SigningKey,
) -> Result<String, String> {
    if signer_name.is_empty() || signer_name.chars().any(|c| c.is_whitespace() || c == '+') {
        return Err("C2SP signer_name must be non-empty without whitespace or '+'".to_string());
    }
    let body = if note_body.ends_with('\n') {
        note_body.to_string()
    } else {
        format!("{note_body}\n")
    };
    let vk = signing_key.verifying_key();
    let key_hash = blake3::hash(vk.as_bytes());
    let sig = signing_key.sign(body.as_bytes());
    let mut sig_blob = [0u8; 68];
    if let Some(prefix) = sig_blob.get_mut(..4) {
        prefix.copy_from_slice(key_hash.as_bytes().get(..4).unwrap_or(&[0u8; 4]));
    }
    if let Some(rest) = sig_blob.get_mut(4..) {
        rest.copy_from_slice(&sig.to_bytes());
    }
    let sig_b64 = base64::engine::general_purpose::STANDARD.encode(sig_blob);
    Ok(format!("{body}\n\u{2014} {signer_name} {sig_b64}\n"))
}

/// Verify a C2SP `signed-note` v1.1.0 artifact using `ed25519_dalek::VerifyingKey::verify_strict`.
/// Returns the verified note body on success.
pub fn verify_c2sp_signed_note_strict(
    signed_note: &str,
    expected_signer: &str,
    verifying_key: &VerifyingKey,
) -> Result<String, String> {
    let sep = "\n\n\u{2014} ";
    let (body_no_nl, sig_section) = signed_note
        .split_once(sep)
        .ok_or_else(|| "invalid C2SP signed-note: missing signature separator".to_string())?;
    let body = format!("{body_no_nl}\n");
    let expected_key_prefix = *blake3::hash(verifying_key.as_bytes()).as_bytes();

    for raw_line in sig_section.lines() {
        let line = raw_line.trim_start_matches("\u{2014} ").trim();
        let Some((signer, sig_b64)) = line.split_once(' ') else {
            continue;
        };
        if signer != expected_signer {
            continue;
        }
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(sig_b64.trim())
            .map_err(|e| format!("invalid C2SP signature base64: {e}"))?;
        if decoded.len() != 68 {
            return Err(
                "C2SP signature blob must be 68 bytes (4-byte key id + 64-byte sig)".into(),
            );
        }
        if decoded.get(..4) != expected_key_prefix.get(..4) {
            return Err("C2SP signature key-id prefix mismatch".into());
        }
        let sig_arr: [u8; 64] = decoded
            .get(4..)
            .unwrap_or(&[])
            .try_into()
            .map_err(|_| "invalid Ed25519 signature slice".to_string())?;
        let sig = Signature::from_bytes(&sig_arr);
        verifying_key
            .verify_strict(body.as_bytes(), &sig)
            .map_err(|e| format!("strict C2SP Ed25519 signature verification failed: {e}"))?;
        return Ok(body);
    }

    Err(format!(
        "no valid C2SP signature found for signer '{expected_signer}'"
    ))
}

// ============================================================================
// 4. UUIDV7 RECEIPT IDS, CYCLE-GUARDED RESOLUTION & TOKEN-BOUNDARY REDACTION
// ============================================================================

/// Mint a chronologically sortable UUIDv7 receipt identifier (`rcpt_<uuidv7>`).
#[must_use]
pub fn new_receipt_id_v7() -> String {
    format!("rcpt_{}", uuid::Uuid::now_v7())
}

/// Cycle-guarded supersession chain resolver (guards against arbitrary cycles and caps hops
/// at `MAX_SUPERSESSION_HOPS = 64`). Returns `(terminal_id, cycle_detected)`.
#[must_use]
pub fn resolve_active_node(
    start_id: &str,
    supersession: &BTreeMap<String, String>,
) -> (String, bool) {
    let mut visited: BTreeSet<&str> = BTreeSet::new();
    let mut current = start_id;
    visited.insert(current);
    for _ in 0..MAX_SUPERSESSION_HOPS {
        let Some(next) = supersession.get(current).map(String::as_str) else {
            return (current.to_string(), false);
        };
        if !visited.insert(next) {
            return (current.to_string(), true);
        }
        current = next;
    }
    (current.to_string(), true)
}

/// Token-boundary keyed-BLAKE3 redactor for `mem-<16 hex>` memory identifiers.
/// Replaces matching IDs ONLY when bounded by non-identifier characters, producing
/// deterministic `mem-redacted-<12hex>` pseudonyms that preserve referential equality
/// within the same key without leaking raw memory handles or mangling substrings.
#[must_use]
pub fn redact_memory_ids(text: &str, key: &[u8; 32]) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;

    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';

    while i < bytes.len() {
        // Match `mem-` followed by exactly 16 lowercase/uppercase ASCII hex chars at token boundaries.
        let at_start_boundary = i == 0 || !bytes.get(i - 1).is_some_and(|&b| is_ident(b));
        if at_start_boundary
            && bytes.get(i..i + 4) == Some(b"mem-")
            && let Some(hex_part) = bytes.get(i + 4..i + 20)
            && hex_part.iter().all(u8::is_ascii_hexdigit)
            && !bytes.get(i + 20).is_some_and(|&b| is_ident(b))
        {
            let raw_id = &text[i..i + 20];
            let digest = blake3::keyed_hash(key, raw_id.as_bytes());
            let pseudo = hex_encode(digest.as_bytes());
            let short = pseudo.get(..12).unwrap_or(&pseudo);
            out.push_str("mem-redacted-");
            out.push_str(short);
            i += 20;
            continue;
        }
        if let Some(ch) = text.get(i..).and_then(|s| s.chars().next()) {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    out
}

#[must_use]
pub(super) fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(char::from(
            HEX.get(usize::from(b >> 4)).copied().unwrap_or(b'0'),
        ));
        out.push(char::from(
            HEX.get(usize::from(b & 0x0F)).copied().unwrap_or(b'0'),
        ));
    }
    out
}

#[must_use]
pub(super) fn hex_decode_32(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; 32];
    for (idx, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(*bytes.get(idx * 2)?)?;
        let lo = hex_nibble(*bytes.get(idx * 2 + 1)?)?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

#[must_use]
pub(super) fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
