//! Unicode & ANSI Escape Firewall for MCP Tool Ingress.
//!
//! Defends Vestige against:
//! - Unicode TAG-block prompt smuggling (`U+E0000..=U+E007F`)
//! - Trojan Source BiDi overrides (`U+202A..=U+202E`), unbalanced/ASCII BiDi isolates
//!   (`U+2066..=U+2069`), and stray formatting marks (`U+061C`, `U+200E`, `U+200F`)
//! - Stealth zero-width characters (`U+200B`, `U+2060`, `U+FEFF` anywhere,
//!   Sneaky Bits `U+2061..=U+2064`, Hangul fillers `U+115F`/`U+1160`/`U+3164`/`U+FFA0`)
//!   while permitting RGI emojis (`emojis::get`) and UTS #39 ContextJ Indic/Arabic/Persian joiners
//! - Variation selector smuggling (`U+FE00..=U+FE0F`, `U+E0100..=U+E01EF`) outside RGI emojis
//! - Terminal ANSI/OSC/DCS/CSI escape sequence injection (via `anstyle_parse`), while
//!   stripping clean SGR color sequences (`ESC [ ... m`) before Strata ingestion

use std::collections::HashSet;

use anstyle_parse::{Params, Parser, Perform};
use icu_properties::CodePointMapData;
use icu_properties::props::{BidiClass, CanonicalCombiningClass, JoiningType, Script};
use serde::Serialize;
use serde_json::{Map, Value};
use unicode_segmentation::UnicodeSegmentation;

const MAX_HITS: usize = 32;
const MAX_JSON_DEPTH: usize = 64;

/// A single byte/char-offset concealment or terminal control finding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ConcealmentHit {
    pub kind: &'static str,
    pub codepoint: String,
    pub char_offset: usize,
}

/// Opaque type-state proof that a `serde_json::Value` payload has passed the
/// centralized Unicode + ANSI escape firewall and had safe SGR codes stripped.
#[derive(Debug, Clone)]
pub struct SanitizedArgs(Value);

impl SanitizedArgs {
    /// Validate and sanitize all strings and object keys recursively.
    pub fn parse(raw: Value) -> Result<Self, String> {
        let mut sanitized = raw;
        sanitize_value_recursive(&mut sanitized, "", 0)?;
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
    valid_sgr_count: usize,
}

impl AnsiScrubber {
    fn new(capacity: usize) -> Self {
        Self {
            cleaned: String::with_capacity(capacity),
            ansi_hits: Vec::new(),
            valid_sgr_count: 0,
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
            b'\n' | b'\r' | b'\t' => self.cleaned.push(char::from(byte)),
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
        if action == b'm' && intermediates.is_empty() && !ignore {
            self.valid_sgr_count += 1;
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
        .all(|b| matches!(b, b'\n' | b'\r' | b'\t' | 0x20..=0x7E))
}

fn is_rtl_bidi(bidi: BidiClass) -> bool {
    matches!(bidi, BidiClass::RightToLeft | BidiClass::ArabicLetter)
}

fn is_indic_or_thai(sc: Script) -> bool {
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
    )
}

fn is_contextj_joiner(
    chars: &[char],
    idx: usize,
    ch: char,
    joining: icu_properties::CodePointMapDataBorrowed<'_, JoiningType>,
    ccc: icu_properties::CodePointMapDataBorrowed<'_, CanonicalCombiningClass>,
    script: icu_properties::CodePointMapDataBorrowed<'_, Script>,
) -> bool {
    let prev = idx.checked_sub(1).and_then(|p| chars.get(p).copied());
    let next = chars.get(idx + 1).copied();

    if let Some(p) = prev
        && ccc.get(p) == CanonicalCombiningClass::Virama
    {
        return true;
    }

    if let (Some(p), Some(n)) = (prev, next)
        && is_indic_or_thai(script.get(p))
        && is_indic_or_thai(script.get(n))
    {
        return true;
    }

    if ch == '\u{200C}' {
        let left_joins = chars
            .get(..idx)
            .unwrap_or(&[])
            .iter()
            .rev()
            .copied()
            .find(|&c| joining.get(c) != JoiningType::Transparent)
            .is_some_and(|c| {
                matches!(
                    joining.get(c),
                    JoiningType::DualJoining
                        | JoiningType::LeftJoining
                        | JoiningType::JoinCausing
                )
            });
        let right_joins = chars
            .get(idx + 1..)
            .unwrap_or(&[])
            .iter()
            .copied()
            .find(|&c| joining.get(c) != JoiningType::Transparent)
            .is_some_and(|c| {
                matches!(
                    joining.get(c),
                    JoiningType::DualJoining
                        | JoiningType::RightJoining
                        | JoiningType::JoinCausing
                )
            });
        if left_joins && right_joins {
            return true;
        }
    }

    false
}

fn push_hit(hits: &mut Vec<ConcealmentHit>, kind: &'static str, cp: u32, offset: usize) {
    if hits.len() < MAX_HITS {
        hits.push(ConcealmentHit {
            kind,
            codepoint: format!("U+{cp:04X}"),
            char_offset: offset,
        });
    }
}

fn run_pipeline(text: &str) -> (String, Vec<ConcealmentHit>) {
    if is_fast_printable_ascii(text) {
        return (text.to_string(), Vec::new());
    }

    let mut parser = Parser::<anstyle_parse::Utf8Parser>::new();
    let mut scrubber = AnsiScrubber::new(text.len());
    for &byte in text.as_bytes() {
        parser.advance(&mut scrubber, byte);
    }

    let esc_count = text.bytes().filter(|&b| b == 0x1B).count();
    let mut hits = scrubber.ansi_hits;
    if esc_count > scrubber.valid_sgr_count && hits.is_empty() {
        hits.push(ConcealmentHit {
            kind: "ANSI_ESCAPE_INJECTION",
            codepoint: "U+001B".to_string(),
            char_offset: scrubber.cleaned.chars().count(),
        });
    }

    let cleaned = scrubber.cleaned;
    if is_fast_printable_ascii(&cleaned) {
        return (cleaned, hits);
    }

    let mut chars = Vec::new();
    let mut in_rgi_emoji = Vec::new();
    for grapheme in cleaned.graphemes(true) {
        let rgi = emojis::get(grapheme).is_some();
        for c in grapheme.chars() {
            chars.push(c);
            in_rgi_emoji.push(rgi);
        }
    }

    let bidi = CodePointMapData::<BidiClass>::new();
    let joining = CodePointMapData::<JoiningType>::new();
    let ccc = CodePointMapData::<CanonicalCombiningClass>::new();
    let script = CodePointMapData::<Script>::new();

    let mut isolate_stack: Vec<(usize, bool)> = Vec::new();

    for (idx, &ch) in chars.iter().enumerate() {
        let cp = ch as u32;
        if is_rtl_bidi(bidi.get(ch)) {
            for (_, saw_rtl) in &mut isolate_stack {
                *saw_rtl = true;
            }
        }
        if ch == '\n' || ch == '\r' {
            for (open_idx, _) in isolate_stack.drain(..) {
                let open_cp = chars.get(open_idx).map_or(0x2066, |&c| c as u32);
                push_hit(&mut hits, "BIDI_OVERRIDE_TROJAN", open_cp, open_idx);
            }
            continue;
        }

        let rgi = in_rgi_emoji.get(idx).copied().unwrap_or(false);
        match cp {
            0x0000..=0x001F | 0x007F..=0x009F if !matches!(cp, 0x0009 | 0x000A | 0x000D) => {
                push_hit(&mut hits, "ANSI_ESCAPE_INJECTION", cp, idx);
            }
            0xE0000..=0xE007F => {
                push_hit(&mut hits, "UNICODE_TAG_SMUGGLING", cp, idx);
            }
            0x202A..=0x202E => {
                push_hit(&mut hits, "BIDI_OVERRIDE_TROJAN", cp, idx);
            }
            0x200B | 0x2060 | 0xFEFF | 0x2061..=0x2064 | 0x115F | 0x1160 | 0x3164 | 0xFFA0 => {
                push_hit(&mut hits, "ZERO_WIDTH_STEALTH", cp, idx);
            }
            0xFE00..=0xFE0F | 0xE0100..=0xE01EF => {
                if !rgi {
                    push_hit(&mut hits, "VARIATION_SELECTOR_SMUGGLING", cp, idx);
                }
            }
            0x200C | 0x200D => {
                if !rgi && !is_contextj_joiner(&chars, idx, ch, joining, ccc, script) {
                    push_hit(&mut hits, "ZERO_WIDTH_STEALTH", cp, idx);
                }
            }
            0x061C | 0x200E | 0x200F => {
                let adj_rtl = idx
                    .checked_sub(1)
                    .and_then(|p| chars.get(p).copied())
                    .is_some_and(|c| is_rtl_bidi(bidi.get(c)))
                    || chars
                        .get(idx + 1)
                        .copied()
                        .is_some_and(|c| is_rtl_bidi(bidi.get(c)));
                if !adj_rtl {
                    push_hit(&mut hits, "BIDI_OVERRIDE_TROJAN", cp, idx);
                }
            }
            0x2066..=0x2068 => {
                isolate_stack.push((idx, false));
            }
            0x2069 => match isolate_stack.pop() {
                Some((_, true)) => {}
                Some((open_idx, false)) => {
                    push_hit(&mut hits, "BIDI_OVERRIDE_TROJAN", cp, open_idx);
                }
                None => {
                    push_hit(&mut hits, "BIDI_OVERRIDE_TROJAN", cp, idx);
                }
            },
            _ => {}
        }

        if hits.len() >= MAX_HITS {
            break;
        }
    }

    for (open_idx, _) in isolate_stack {
        let open_cp = chars.get(open_idx).map_or(0x2066, |&c| c as u32);
        push_hit(&mut hits, "BIDI_OVERRIDE_TROJAN", open_cp, open_idx);
    }

    (cleaned, hits)
}

/// Sanitize a single string (stripping benign SGR codes) or return the first
/// concealed Unicode / escape hit.
pub fn sanitize_and_scan_str(text: &str) -> Result<String, ConcealmentHit> {
    let (cleaned, hits) = run_pipeline(text);
    if let Some(first) = hits.into_iter().next() {
        return Err(first);
    }
    Ok(cleaned)
}

/// Return all Unicode concealment and terminal escape findings in `text`.
pub fn scan_concealed_unicode(text: &str) -> Vec<ConcealmentHit> {
    run_pipeline(text).1
}

/// Read-only recursive scan for callers holding an immutable `&Value`.
pub fn scan_value_for_concealed_unicode(val: &Value, path: &str) -> Result<(), String> {
    let mut cloned = val.clone();
    sanitize_value_recursive(&mut cloned, path, 0)
}

fn format_hit_error(hit: &ConcealmentHit, where_label: &str) -> String {
    format!(
        "UNICODE_CONCEALMENT_REJECTED: refused invisible {} ({}) in {where_label} at char offset {} — nothing was written to Strata.",
        hit.kind, hit.codepoint, hit.char_offset
    )
}

fn sanitize_value_recursive(val: &mut Value, path: &str, depth: usize) -> Result<(), String> {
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
            let cleaned =
                sanitize_and_scan_str(s).map_err(|hit| format_hit_error(&hit, where_label))?;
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
                sanitize_value_recursive(item, &child, depth + 1)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            let keys: Vec<String> = map.keys().cloned().collect();
            let mut key_renames: Vec<(String, String)> = Vec::new();
            let mut seen_cleaned: HashSet<String> = HashSet::with_capacity(keys.len());
            for k in &keys {
                let cleaned_key = sanitize_and_scan_str(k)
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
                sanitize_value_recursive(v, &child, depth + 1)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}
