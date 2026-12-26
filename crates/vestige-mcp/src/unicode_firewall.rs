//! Unicode & ANSI Escape Firewall for MCP Tool Ingress.
//!
//! Defends Vestige against:
//! - Unicode TAG-block prompt smuggling (`U+E0000..=U+E007F`)
//! - Trojan Source BiDi overrides (`U+202A..=U+202E`), unbalanced/multi-line BiDi isolates
//!   (`U+2066..=U+2069`), and stray formatting marks (`U+061C`, `U+200E`, `U+200F`)
//! - Stealth zero-width characters (`U+200B`, `U+2060`, mid-string `U+FEFF`,
//!   Sneaky Bits `U+2061..=U+2064`, Hangul fillers `U+115F`/`U+1160`/`U+3164`/`U+FFA0`)
//!   while stripping leading UTF-8 BOM `U+FEFF` and permitting RGI emojis (`emojis::get`),
//!   single-line balanced BiDi isolates, and UTS #39 ContextJ Indic/SE-Asian/Arabic/Persian joiners
//! - Variation selector smuggling (`U+FE00..=U+FE0F`, `U+E0100..=U+E01EF`) outside RGI emojis,
//!   1-selector symbol/math/emoji text-or-emoji presentation (`U+FE0E`/`U+FE0F`), and 1-selector
//!   `Script::Han` CJK IVS (`U+E0100..=U+E01EF`)
//! - Terminal ANSI/OSC/DCS/CSI escape sequence injection (via `anstyle_parse`), while
//!   stripping benign SGR/line-clear CSI (`ESC [ ... m`, `ESC [ ... K`) and `rustc`/`rg`
//!   OSC-8 clickable hyperlinks (`ESC ] 8 ; params ; uri (BEL | ESC \)`) and allowing `\x0C`.

use std::collections::HashSet;

use anstyle_parse::{Params, Parser, Perform};
use icu_properties::CodePointMapData;
use icu_properties::props::{
    BidiClass, CanonicalCombiningClass, GeneralCategory, JoiningType, Script,
};
use serde::Serialize;
use serde_json::{Map, Value};
use unicode_segmentation::UnicodeSegmentation;

#[path = "unicode_firewall/pipeline.rs"]
mod pipeline;
use pipeline::run_pipeline;

const MAX_HITS: usize = 32;
const MAX_JSON_DEPTH: usize = 64;

/// A single byte/char-offset concealment or terminal control finding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ConcealmentHit {
    pub kind: &'static str,
    pub codepoint: String,
    pub char_offset: usize,
}

/// True when `tool_name` is a read-only query tool whose terminal escape residue
/// must be scrubbed cleanly rather than failing with `ANSI_ESCAPE_INJECTION`.
pub fn is_read_only_query_tool(tool_name: &str) -> bool {
    matches!(
        tool_name,
        "recall"
            | "causal_walk"
            | "search"
            | "codebase"
            | "memory_status"
            | "receipt"
            | "prove"
            | "blast_radius"
            | "causal_frontier"
            | "timeline"
            | "contradictions"
            | "cross_reference"
            | "precedent"
            | "hygiene_stats"
            | "health"
    )
}

/// Opaque type-state proof that a `serde_json::Value` payload has passed the
/// centralized Unicode + ANSI escape firewall and had safe CSI/OSC-8 codes stripped.
#[derive(Debug, Clone)]
pub struct SanitizedArgs(Value);

impl SanitizedArgs {
    /// Validate and sanitize all strings and object keys recursively.
    pub fn parse(raw: Value) -> Result<Self, String> {
        let mut sanitized = raw;
        sanitize_value_recursive(&mut sanitized, "", 0, false)?;
        Ok(Self(sanitized))
    }

    /// Tool-aware sanitizer: scrubs terminal ANSI/control sequences without failing
    /// read-only queries (`recall`, `causal_walk`, etc.) on `ANSI_ESCAPE_INJECTION`.
    pub fn parse_for_tool(tool_name: &str, raw: Value) -> Result<Self, String> {
        let mut sanitized = raw;
        let allow_ansi_scrub = is_read_only_query_tool(tool_name);
        sanitize_value_recursive(&mut sanitized, "", 0, allow_ansi_scrub)?;
        Ok(Self(sanitized))
    }

    /// Borrow the validated JSON value.
    pub fn as_value(&self) -> &Value {
        &self.0
    }

    /// Unwrap the validated JSON value for tool dispatch.
    pub fn into_inner(self) -> Value {
        self.0
    }
}

struct AnsiScrubber {
    cleaned: String,
    ansi_hits: Vec<ConcealmentHit>,
    valid_csi_count: usize,
}

impl AnsiScrubber {
    fn new(capacity: usize) -> Self {
        Self {
            cleaned: String::with_capacity(capacity),
            ansi_hits: Vec::new(),
            valid_csi_count: 0,
        }
    }

    fn push_hit(&mut self, byte: u8) {
        if self.ansi_hits.len() < MAX_HITS {
            self.ansi_hits.push(ConcealmentHit {
                kind: "ANSI_ESCAPE_INJECTION",
                codepoint: format!("U+{:04X}", u32::from(byte)),
                char_offset: self.cleaned.chars().count(),
            });
        }
    }
}

impl Perform for AnsiScrubber {
    fn print(&mut self, c: char) {
        self.cleaned.push(c);
    }

    fn execute(&mut self, byte: u8) {
        match byte {
            b'\n' | b'\r' | b'\t' | 0x0C => self.cleaned.push(char::from(byte)),
            other => self.push_hit(other),
        }
    }

    fn hook(&mut self, _params: &Params, _intermediates: &[u8], _ignore: bool, action: u8) {
        self.push_hit(action);
    }

    fn put(&mut self, byte: u8) {
        self.push_hit(byte);
    }

    fn unhook(&mut self) {}

    fn osc_dispatch(&mut self, _params: &[&[u8]], _bell_terminated: bool) {
        self.push_hit(0x1B);
    }

    fn csi_dispatch(&mut self, _params: &Params, intermediates: &[u8], ignore: bool, action: u8) {
        if matches!(action, b'm' | b'K') && intermediates.is_empty() && !ignore {
            self.valid_csi_count += 1;
        } else {
            self.push_hit(action);
        }
    }

    fn esc_dispatch(&mut self, _intermediates: &[u8], _ignore: bool, byte: u8) {
        self.push_hit(byte);
    }
}

fn is_fast_printable_ascii(text: &str) -> bool {
    text.bytes()
        .all(|b| matches!(b, b'\n' | b'\r' | b'\t' | 0x0C | 0x20..=0x7E))
}

/// Strip well-formed `OSC 8` terminal hyperlinks (`\x1b]8;params;uri(\x07|\x1b\\)`)
/// emitted by `rustc`, `cargo`, and `rg --hyperlink-format` while leaving any
/// malformed, unterminated, or non-OSC-8 sequences untouched for `AnsiScrubber`
/// to flag.
fn strip_benign_osc8(text: &str) -> String {
    let bytes = text.as_bytes();
    if !bytes.contains(&0x1B) {
        return text.to_string();
    }
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes.get(i..i + 4) == Some(b"\x1b]8;") {
            let mut j = i + 4;
            let mut valid_payload = true;
            let mut end_after = None;
            while let Some(&b) = bytes.get(j) {
                if b == 0x07 {
                    end_after = Some(j + 1);
                    break;
                }
                if b == 0x1B && bytes.get(j + 1) == Some(&b'\\') {
                    end_after = Some(j + 2);
                    break;
                }
                if b < 0x20 || b == 0x7F {
                    valid_payload = false;
                    break;
                }
                j += 1;
            }
            if valid_payload
                && let Some(next_i) = end_after
                && bytes
                    .get(i + 4..j)
                    .is_some_and(|payload| payload.contains(&b';'))
            {
                i = next_i;
                continue;
            }
        }
        if let Some(&b) = bytes.get(i) {
            out.push(b);
        }
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| text.to_string())
}

fn is_rtl_bidi(bidi: BidiClass) -> bool {
    matches!(
        bidi,
        BidiClass::RightToLeft | BidiClass::ArabicLetter | BidiClass::ArabicNumber
    )
}

fn is_indic_or_se_asian(sc: Script) -> bool {
    matches!(
        sc,
        Script::Devanagari
            | Script::Bengali
            | Script::Gurmukhi
            | Script::Gujarati
            | Script::Oriya
            | Script::Tamil
            | Script::Telugu
            | Script::Kannada
            | Script::Malayalam
            | Script::Sinhala
            | Script::Thai
            | Script::Khmer
            | Script::Lao
            | Script::Myanmar
    )
}

fn is_variation_selector(ch: char) -> bool {
    matches!(ch as u32, 0xFE00..=0xFE0F | 0xE0100..=0xE01EF)
}

fn is_valid_single_variation_selector(
    prev: Option<char>,
    vs_cp: u32,
    gc: icu_properties::CodePointMapDataBorrowed<'_, GeneralCategory>,
    script: icu_properties::CodePointMapDataBorrowed<'_, Script>,
) -> bool {
    let Some(base) = prev else {
        return false;
    };
    if is_variation_selector(base) {
        return false;
    }
    let base_cp = base as u32;
    if base_cp <= 0x7F {
        return false;
    }
    match vs_cp {
        0xFE0E | 0xFE0F => {
            let cat = gc.get(base);
            matches!(
                cat,
                GeneralCategory::MathSymbol
                    | GeneralCategory::CurrencySymbol
                    | GeneralCategory::ModifierSymbol
                    | GeneralCategory::OtherSymbol
                    | GeneralCategory::OtherPunctuation
                    | GeneralCategory::DashPunctuation
                    | GeneralCategory::OtherNumber
            ) || script.get(base) == Script::Han
                || matches!(base_cp, 0x00A9 | 0x00AE | 0x203C | 0x2049 | 0x2122 | 0x2139)
        }
        0xE0100..=0xE01EF => script.get(base) == Script::Han,
        0xFE00..=0xFE0D => {
            gc.get(base) == GeneralCategory::MathSymbol || script.get(base) == Script::Han
        }
        _ => false,
    }
}

fn sanitize_and_scan_str_inner(
    text: &str,
    allow_ansi_scrub: bool,
) -> Result<String, ConcealmentHit> {
    let (cleaned, ansi_hits, unicode_hits) = run_pipeline(text);
    if !allow_ansi_scrub && let Some(hit) = ansi_hits.into_iter().next() {
        return Err(hit);
    }
    if let Some(hit) = unicode_hits.into_iter().next() {
        return Err(hit);
    }
    if allow_ansi_scrub {
        let scrubbed: String = cleaned
            .chars()
            .filter(|&c| {
                let cp = c as u32;
                matches!(cp, 0x0009 | 0x000A | 0x000C | 0x000D)
                    || !(matches!(cp, 0x0000..=0x001F | 0x007F..=0x009F))
            })
            .collect();
        return Ok(scrubbed);
    }
    Ok(cleaned)
}

/// Sanitize a single string (stripping leading BOM and benign CSI/OSC-8 codes)
/// or return the first concealed Unicode / escape hit.
pub fn sanitize_and_scan_str(text: &str) -> Result<String, ConcealmentHit> {
    sanitize_and_scan_str_inner(text, false)
}

/// Scrub all terminal ANSI escapes, control chars, and concealed Unicode codepoints
/// for safe quarantine/read-only logging without failing.
pub fn scrub_untrusted_text_lossy(text: &str) -> String {
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    let osc8_stripped = strip_benign_osc8(text);
    let mut parser = Parser::<anstyle_parse::Utf8Parser>::new();
    let mut scrubber = AnsiScrubber::new(osc8_stripped.len());
    for &byte in osc8_stripped.as_bytes() {
        parser.advance(&mut scrubber, byte);
    }
    scrubber
        .cleaned
        .chars()
        .filter(|&c| {
            let cp = c as u32;
            if matches!(cp, 0x0009 | 0x000A | 0x000C | 0x000D) {
                return true;
            }
            !matches!(
                cp,
                0x0000..=0x001F
                    | 0x007F..=0x009F
                    | 0x061C
                    | 0x115F
                    | 0x1160
                    | 0x200B..=0x200F
                    | 0x202A..=0x202E
                    | 0x2060..=0x2069
                    | 0x3164
                    | 0xFE00..=0xFE0F
                    | 0xFEFF
                    | 0xFFA0
                    | 0xE0000..=0xE01EF
            )
        })
        .collect()
}

/// Return all Unicode concealment and terminal escape findings in `text`.
pub fn scan_concealed_unicode(text: &str) -> Vec<ConcealmentHit> {
    let (_, mut ansi_hits, unicode_hits) = run_pipeline(text);
    ansi_hits.extend(unicode_hits);
    ansi_hits
}

/// Read-only recursive scan for callers holding an immutable `&Value`.
pub fn scan_value_for_concealed_unicode(val: &Value, path: &str) -> Result<(), String> {
    let mut cloned = val.clone();
    sanitize_value_recursive(&mut cloned, path, 0, false)
}

fn format_hit_error(hit: &ConcealmentHit, where_label: &str) -> String {
    format!(
        "UNICODE_CONCEALMENT_REJECTED: refused invisible {} ({}) in {where_label} at char offset {} — nothing was written to Strata.",
        hit.kind, hit.codepoint, hit.char_offset
    )
}

fn sanitize_value_recursive(
    val: &mut Value,
    path: &str,
    depth: usize,
    allow_ansi_scrub: bool,
) -> Result<(), String> {
    if depth > MAX_JSON_DEPTH {
        return Err(
            "UNICODE_CONCEALMENT_REJECTED: JSON nesting exceeded 64 levels — nothing was written to Strata."
                .to_string(),
        );
    }
    match val {
        Value::String(s) => {
            if is_fast_printable_ascii(s) {
                return Ok(());
            }
            let where_label = if path.is_empty() { "input" } else { path };
            let cleaned = sanitize_and_scan_str_inner(s, allow_ansi_scrub)
                .map_err(|hit| format_hit_error(&hit, where_label))?;
            *s = cleaned;
            Ok(())
        }
        Value::Array(arr) => {
            for (idx, item) in arr.iter_mut().enumerate() {
                let child = if path.is_empty() {
                    format!("[{idx}]")
                } else {
                    format!("{path}[{idx}]")
                };
                sanitize_value_recursive(item, &child, depth + 1, allow_ansi_scrub)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            let keys: Vec<String> = map.keys().cloned().collect();
            let mut key_renames: Vec<(String, String)> = Vec::new();
            let mut seen_cleaned: HashSet<String> = HashSet::with_capacity(keys.len());
            for k in &keys {
                let cleaned_key = sanitize_and_scan_str_inner(k, allow_ansi_scrub)
                    .map_err(|hit| format_hit_error(&hit, &format!("key '{k}'")))?;
                if !seen_cleaned.insert(cleaned_key.clone()) {
                    return Err(format!(
                        "UNICODE_CONCEALMENT_REJECTED: duplicate key '{cleaned_key}' after control-sequence stripping."
                    ));
                }
                if &cleaned_key != k {
                    key_renames.push((k.clone(), cleaned_key));
                }
            }
            if !key_renames.is_empty() {
                let mut rebuilt = Map::with_capacity(map.len());
                for (k, v) in std::mem::take(map) {
                    let final_key = key_renames
                        .iter()
                        .find_map(|(old, new)| (old == &k).then(|| new.clone()))
                        .unwrap_or(k);
                    rebuilt.insert(final_key, v);
                }
                *map = rebuilt;
            }
            for (k, v) in map.iter_mut() {
                let child = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                sanitize_value_recursive(v, &child, depth + 1, allow_ansi_scrub)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}
