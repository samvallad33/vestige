use super::{
    AnsiScrubber, BidiClass, CanonicalCombiningClass, CodePointMapData, ConcealmentHit,
    GeneralCategory, JoiningType, MAX_HITS, Parser, Script, UnicodeSegmentation,
    is_fast_printable_ascii, is_indic_or_se_asian, is_rtl_bidi, is_valid_single_variation_selector,
};

pub(super) fn is_contextj_joiner(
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
        && is_indic_or_se_asian(script.get(p))
        && is_indic_or_se_asian(script.get(n))
    {
        return true;
    }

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
                JoiningType::DualJoining | JoiningType::LeftJoining | JoiningType::JoinCausing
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
                JoiningType::DualJoining | JoiningType::RightJoining | JoiningType::JoinCausing
            )
        });

    if ch == '\u{200C}' && left_joins && right_joins {
        return true;
    }
    if ch == '\u{200D}' && (left_joins || right_joins) {
        return true;
    }

    false
}

pub(super) fn has_nearby_rtl(
    chars: &[char],
    idx: usize,
    bidi: icu_properties::CodePointMapDataBorrowed<'_, BidiClass>,
) -> bool {
    let left_rtl = chars
        .get(..idx)
        .unwrap_or(&[])
        .iter()
        .rev()
        .take(4)
        .any(|&c| is_rtl_bidi(bidi.get(c)));
    let right_rtl = chars
        .get(idx + 1..)
        .unwrap_or(&[])
        .iter()
        .take(4)
        .any(|&c| is_rtl_bidi(bidi.get(c)));
    left_rtl || right_rtl
}

pub(super) fn push_hit(hits: &mut Vec<ConcealmentHit>, kind: &'static str, cp: u32, offset: usize) {
    if hits.len() < MAX_HITS {
        hits.push(ConcealmentHit {
            kind,
            codepoint: format!("U+{cp:04X}"),
            char_offset: offset,
        });
    }
}

pub(super) fn run_pipeline(text: &str) -> (String, Vec<ConcealmentHit>, Vec<ConcealmentHit>) {
    let mut unicode_hits = Vec::new();
    let text = if let Some(rest) = text.strip_prefix('\u{FEFF}') {
        push_hit(&mut unicode_hits, "ZERO_WIDTH_OR_BOM", 0xFEFF, 0);
        rest
    } else {
        text
    };
    if is_fast_printable_ascii(text) {
        return (text.to_string(), Vec::new(), unicode_hits);
    }

    let mut parser = Parser::<anstyle_parse::Utf8Parser>::new();
    let mut scrubber = AnsiScrubber::new(text.len());
    for &byte in text.as_bytes() {
        parser.advance(&mut scrubber, byte);
    }

    let esc_count = text.bytes().filter(|&b| b == 0x1B).count();
    let mut ansi_hits = scrubber.ansi_hits;
    if esc_count > scrubber.valid_csi_count && ansi_hits.is_empty() {
        ansi_hits.push(ConcealmentHit {
            kind: "ANSI_ESCAPE_INJECTION",
            codepoint: "U+001B".to_string(),
            char_offset: scrubber.cleaned.chars().count(),
        });
    }

    let cleaned = scrubber.cleaned;
    if is_fast_printable_ascii(&cleaned) {
        return (cleaned, ansi_hits, unicode_hits);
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
    let gc = CodePointMapData::<GeneralCategory>::new();
    let script = CodePointMapData::<Script>::new();

    let mut isolate_stack: Vec<usize> = Vec::new();

    for (idx, &ch) in chars.iter().enumerate() {
        let cp = ch as u32;
        if ch == '\n' || ch == '\r' {
            for open_idx in isolate_stack.drain(..) {
                let open_cp = chars.get(open_idx).map_or(0x2066, |&c| c as u32);
                push_hit(&mut unicode_hits, "BIDI_OVERRIDE_TROJAN", open_cp, open_idx);
            }
            continue;
        }

        let rgi = in_rgi_emoji.get(idx).copied().unwrap_or(false);
        match cp {
            0x0000..=0x001F | 0x007F..=0x009F
                if !matches!(cp, 0x0009 | 0x000A | 0x000C | 0x000D) =>
            {
                push_hit(&mut ansi_hits, "ANSI_ESCAPE_INJECTION", cp, idx);
            }
            0xE0000..=0xE007F => {
                push_hit(&mut unicode_hits, "UNICODE_TAG_SMUGGLING", cp, idx);
            }
            0x202A..=0x202E => {
                push_hit(&mut unicode_hits, "BIDI_OVERRIDE_TROJAN", cp, idx);
            }
            0x200B | 0x2060 | 0xFEFF | 0x2061..=0x2064 | 0x115F | 0x1160 | 0x3164 | 0xFFA0 => {
                push_hit(&mut unicode_hits, "ZERO_WIDTH_STEALTH", cp, idx);
            }
            0xFE00..=0xFE0F | 0xE0100..=0xE01EF => {
                let prev = idx.checked_sub(1).and_then(|p| chars.get(p).copied());
                if !rgi && !is_valid_single_variation_selector(prev, cp, gc, script) {
                    push_hit(&mut unicode_hits, "VARIATION_SELECTOR_SMUGGLING", cp, idx);
                }
            }
            0x200C | 0x200D => {
                if !rgi && !is_contextj_joiner(&chars, idx, ch, joining, ccc, script) {
                    push_hit(&mut unicode_hits, "ZERO_WIDTH_STEALTH", cp, idx);
                }
            }
            0x061C | 0x200E | 0x200F => {
                if !has_nearby_rtl(&chars, idx, bidi) {
                    push_hit(&mut unicode_hits, "BIDI_OVERRIDE_TROJAN", cp, idx);
                }
            }
            0x2066..=0x2068 => {
                isolate_stack.push(idx);
            }
            0x2069 if isolate_stack.pop().is_none() => {
                push_hit(&mut unicode_hits, "BIDI_OVERRIDE_TROJAN", cp, idx);
            }
            _ => {}
        }

        if unicode_hits.len() >= MAX_HITS {
            break;
        }
    }

    for open_idx in isolate_stack {
        let open_cp = chars.get(open_idx).map_or(0x2066, |&c| c as u32);
        push_hit(&mut unicode_hits, "BIDI_OVERRIDE_TROJAN", open_cp, open_idx);
    }

    (cleaned, ansi_hits, unicode_hits)
}
