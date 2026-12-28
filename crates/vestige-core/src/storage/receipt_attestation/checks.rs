use super::*;

pub(super) fn finish_unanchored(mut report: VerificationReport) -> VerificationReport {
    if !report.anchored {
        report.warn_once(VerificationWarning::UnanchoredChain);
    }
    report
}

pub(super) fn require_nonempty(field: &'static str, value: &str) -> Result<(), AttestationError> {
    if value.trim().is_empty() {
        Err(AttestationError::EmptyField(field))
    } else if contains_unicode_noncharacter(value) {
        Err(AttestationError::UnicodeNoncharacter(field))
    } else {
        Ok(())
    }
}

pub(super) fn require_bounded_nonempty(
    field: &'static str,
    value: &str,
    maximum: usize,
) -> Result<(), AttestationError> {
    require_nonempty(field, value)?;
    if value.len() > maximum {
        Err(AttestationError::FieldTooLong {
            field,
            actual: value.len(),
            maximum,
        })
    } else {
        Ok(())
    }
}

pub(super) fn validate_closed_code(
    field: &'static str,
    value: &str,
) -> Result<(), AttestationError> {
    require_bounded_nonempty(field, value, MAX_CLOSED_CODE_BYTES)?;
    if value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b':' | b'/'))
    {
        Ok(())
    } else {
        Err(AttestationError::InvalidClosedCode(field))
    }
}

/// Validate public signing-key identifiers before they enter a DSSE envelope or key registry.
pub fn validate_receipt_signing_key_id(key_id: &str) -> Result<(), AttestationError> {
    if key_id.is_empty() {
        return Err(AttestationError::EmptyKeyId);
    }
    if key_id.len() <= 128
        && key_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        Ok(())
    } else {
        Err(AttestationError::InvalidKeyId)
    }
}

pub(super) fn receipt_memory_ids(receipt: &Receipt) -> HashSet<&str> {
    let mut ids: HashSet<&str> = receipt
        .retrieved
        .iter()
        .map(String::as_str)
        .chain(receipt.suppressed.iter().map(|e| e.id.as_str()))
        .chain(receipt.mutations.iter().map(|m| m.id.as_str()))
        .collect();
    match receipt.evidence.as_ref() {
        Some(ReceiptEvidence::SynapticCapture(ev)) => {
            ids.insert(ev.trigger.memory_id.as_str());
            ids.extend(ev.candidates.iter().filter_map(|c| c.memory_id.as_deref()));
        }
        Some(ReceiptEvidence::Backfill {
            failure_id,
            path_ids,
            candidates,
            ..
        }) => {
            ids.insert(failure_id.as_str());
            ids.extend(path_ids.iter().map(String::as_str));
            ids.extend(candidates.iter().map(|c| c.memory_id.as_str()));
        }
        None | Some(ReceiptEvidence::CounterfactualReplay { .. }) => {}
    }
    ids
}

pub(super) fn validate_producer_code(
    field: &'static str,
    value: &str,
) -> Result<(), AttestationError> {
    require_bounded_nonempty(field, value, MAX_PRODUCER_FIELD_BYTES)?;
    if value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+'))
    {
        Ok(())
    } else {
        Err(AttestationError::InvalidClosedCode(field))
    }
}

pub(super) fn validate_opaque_v4_id(
    field: &'static str,
    value: &str,
    prefix: &str,
) -> Result<(), AttestationError> {
    let Some(encoded) = value.strip_prefix(prefix).and_then(|r| r.strip_prefix('_')) else {
        return Err(AttestationError::InvalidOpaqueId(field));
    };
    if encoded.len() == 32
        && encoded.bytes().all(|b| b.is_ascii_hexdigit())
        && Uuid::parse_str(encoded).ok().and_then(|u| u.get_version()) == Some(Version::Random)
    {
        Ok(())
    } else {
        Err(AttestationError::InvalidOpaqueId(field))
    }
}

pub(super) fn validate_digest(field: &'static str, value: &str) -> Result<(), AttestationError> {
    if is_digest(value) {
        Ok(())
    } else {
        Err(AttestationError::InvalidDigest(field))
    }
}

pub(super) fn is_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub(super) fn derive_digest(context: &str, parts: &[&[u8]]) -> String {
    let mut hasher = blake3::Hasher::new_derive_key(context);
    for part in parts {
        let len = u64::try_from(part.len()).unwrap_or(u64::MAX);
        hasher.update(&len.to_be_bytes());
        hasher.update(part);
    }
    hasher.finalize().to_hex().to_string()
}

pub(super) fn random_disclosure_nonce() -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_derive_key(DISCLOSURE_NONCE_CONTEXT);
    for _ in 0..4 {
        hasher.update(Uuid::new_v4().as_bytes());
    }
    let mut nonce = [0_u8; 32];
    hasher.finalize_xof().fill(&mut nonce);
    nonce
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Base64DecodeError {
    Malformed,
    TooLarge,
}

pub(super) fn decode_dsse_base64_bounded(
    encoded: &str,
    maximum_decoded_bytes: usize,
) -> Result<Vec<u8>, Base64DecodeError> {
    let maximum_encoded = maximum_decoded_bytes
        .checked_add(2)
        .and_then(|v| v.checked_div(3))
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_add(4))
        .ok_or(Base64DecodeError::TooLarge)?;
    if encoded.len() > maximum_encoded {
        return Err(Base64DecodeError::TooLarge);
    }
    let decoded = STANDARD
        .decode(encoded)
        .or_else(|_| STANDARD_NO_PAD.decode(encoded))
        .or_else(|_| URL_SAFE.decode(encoded))
        .or_else(|_| URL_SAFE_NO_PAD.decode(encoded))
        .map_err(|_| Base64DecodeError::Malformed)?;
    if decoded.len() > maximum_decoded_bytes {
        Err(Base64DecodeError::TooLarge)
    } else {
        Ok(decoded)
    }
}

pub(super) fn contains_unicode_noncharacter(value: &str) -> bool {
    value.chars().any(|ch| {
        let code = u32::from(ch);
        (0xFDD0..=0xFDEF).contains(&code) || code & 0xFFFF == 0xFFFE || code & 0xFFFF == 0xFFFF
    })
}

pub(super) fn parse_json_no_duplicates(bytes: &[u8]) -> Result<Value, String> {
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    let value = DuplicateCheckedValue::deserialize(&mut deserializer)
        .map_err(|e| e.to_string())?
        .0;
    deserializer.end().map_err(|e| e.to_string())?;
    Ok(value)
}

pub(super) struct DuplicateCheckedValue(pub(super) Value);

impl<'de> Deserialize<'de> for DuplicateCheckedValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(DuplicateCheckedVisitor)
    }
}

pub(super) struct DuplicateCheckedVisitor;

impl<'de> Visitor<'de> for DuplicateCheckedVisitor {
    type Value = DuplicateCheckedValue;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an I-JSON value without duplicate object keys")
    }

    fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
        Ok(DuplicateCheckedValue(Value::Bool(value)))
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Self::Value, E> {
        if value.unsigned_abs() > MAX_SAFE_CHAIN_SEQUENCE {
            return Err(de::Error::custom("integer exceeds the I-JSON safe range"));
        }
        Ok(DuplicateCheckedValue(Value::Number(Number::from(value))))
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Self::Value, E> {
        if value > MAX_SAFE_CHAIN_SEQUENCE {
            return Err(de::Error::custom("integer exceeds the I-JSON safe range"));
        }
        Ok(DuplicateCheckedValue(Value::Number(Number::from(value))))
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Self::Value, E> {
        #[allow(
            clippy::cast_precision_loss,
            reason = "MAX_SAFE_CHAIN_SEQUENCE (2^53-1) is exact in f64"
        )]
        let max_safe = MAX_SAFE_CHAIN_SEQUENCE as f64;
        if value.abs() > max_safe {
            return Err(E::custom("number exceeds the I-JSON safe range"));
        }
        let number = Number::from_f64(value)
            .ok_or_else(|| E::custom("non-finite JSON number is forbidden"))?;
        Ok(DuplicateCheckedValue(Value::Number(number)))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        self.visit_string(value.to_string())
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        if contains_unicode_noncharacter(&value) {
            return Err(de::Error::custom(
                "Unicode noncharacters are forbidden by policy",
            ));
        }
        Ok(DuplicateCheckedValue(Value::String(value)))
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(DuplicateCheckedValue(Value::Null))
    }
    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(DuplicateCheckedValue(Value::Null))
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        DuplicateCheckedValue::deserialize(deserializer)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Self::Value, A::Error> {
        let mut values = Vec::new();
        while let Some(value) = sequence.next_element::<DuplicateCheckedValue>()? {
            values.push(value.0);
        }
        Ok(DuplicateCheckedValue(Value::Array(values)))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut object: A) -> Result<Self::Value, A::Error> {
        let mut values = Map::new();
        while let Some(key) = object.next_key::<String>()? {
            if contains_unicode_noncharacter(&key) {
                return Err(de::Error::custom(
                    "Unicode noncharacters are forbidden in object keys",
                ));
            }
            if values.contains_key(&key) {
                return Err(de::Error::custom(format!("duplicate object key: {key}")));
            }
            values.insert(key, object.next_value::<DuplicateCheckedValue>()?.0);
        }
        Ok(DuplicateCheckedValue(Value::Object(values)))
    }
}
