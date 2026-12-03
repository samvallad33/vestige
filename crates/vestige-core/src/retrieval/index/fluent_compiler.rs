//! Event Calculus Fluent Ledger (`ECFL`) + ReVerb/MinIE Typed-Slot Compiler (`Q16.16`).
//!
//! Inspired by Kowalski & Sergot's Event Calculus (`Initiates`/`Terminates`/`Clipped`/`HoldsAt`),
//! Fader et al.'s ReVerb closed-class predicate frames, and Gashteovski et al.'s MinIE minimal
//! fact annotations. Extracts typed slot-value atoms across 9 closed-class value domains and
//! compiles deterministic mutual-exclusion slot-replacement transitions (`t_new -> t_old`) at ingest.

use crate::retrieval::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::retrieval) enum ValKind {
    Currency,
    Percent,
    Clock,
    Date,
    Duration,
    Rate,
    Count,
    CodeOrQuoted,
    ProperLocOrg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::retrieval) enum UnitClass {
    None,
    Millis,
    Seconds,
    Minutes,
    Hours,
    Days,
    Weeks,
    Months,
    Years,
    GenericCount,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::retrieval) enum EventRole {
    Assert,
    InitiatesReplace,
    InitiatesExtend,
    TerminatesNeg,
    HypotheticalOrMeta,
}

#[derive(Clone, Copy, Debug)]
pub(in crate::retrieval) struct FluentAtom {
    pub(in crate::retrieval) kind: ValKind,
    pub(in crate::retrieval) unit: UnitClass,
    pub(in crate::retrieval) norm_val_hash: u64,
    pub(in crate::retrieval) anchor_stems: [u32; 4],
    pub(in crate::retrieval) anchor_len: u8,
    pub(in crate::retrieval) role: EventRole,
}

#[derive(Clone, Copy, Debug)]
pub(in crate::retrieval) struct FluentTransition {
    pub(in crate::retrieval) from: usize,
    pub(in crate::retrieval) terminates: usize,
    pub(in crate::retrieval) kind: ValKind,
    pub(in crate::retrieval) explicit_replace: bool,
}

#[inline]
fn fnv1a_64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Closed-class month / weekday names for Date domain recognition.
/// hardcode-scan: closed-class (calendar month and weekday names)
fn is_calendar_word(w: &str) -> bool {
    matches!(
        w,
        "january"
            | "february"
            | "march"
            | "april"
            | "may"
            | "june"
            | "july"
            | "august"
            | "september"
            | "october"
            | "november"
            | "december"
            | "jan"
            | "feb"
            | "mar"
            | "apr"
            | "jun"
            | "jul"
            | "aug"
            | "sep"
            | "sept"
            | "oct"
            | "nov"
            | "dec"
            | "monday"
            | "tuesday"
            | "wednesday"
            | "thursday"
            | "friday"
            | "saturday"
            | "sunday"
    )
}

/// Closed-class temporal unit classification.
/// hardcode-scan: closed-class (standard SI and calendar duration units)
fn unit_class_of(w: &str) -> UnitClass {
    match w {
        "ms" | "millisecond" | "milliseconds" => UnitClass::Millis,
        "s" | "sec" | "secs" | "second" | "seconds" => UnitClass::Seconds,
        "min" | "mins" | "minute" | "minutes" => UnitClass::Minutes,
        "h" | "hr" | "hrs" | "hour" | "hours" => UnitClass::Hours,
        "day" | "days" => UnitClass::Days,
        "wk" | "wks" | "week" | "weeks" => UnitClass::Weeks,
        "mo" | "mos" | "month" | "months" => UnitClass::Months,
        "yr" | "yrs" | "year" | "years" => UnitClass::Years,
        _ => UnitClass::None,
    }
}

/// Closed-class event role classification within a clause.
/// hardcode-scan: closed-class (change-of-state, additive, negation, and hypothetical modals)
fn classify_clause_role(cl_low: &str, is_standing_policy: bool) -> (EventRole, i8) {
    if is_standing_policy
        || [
            "considering ",
            "thinking of ",
            "wondering if ",
            "might ",
            "could ",
            "would ",
            "maybe we can",
            "planning to ",
        ]
        .iter()
        .any(|p| cl_low.contains(p))
    {
        return (EventRole::HypotheticalOrMeta, 0);
    }
    if [
        "i've never",
        "i have never",
        "never actually",
        "no longer",
        "not anymore",
        "cancelled",
        "canceled",
        "stopped ",
    ]
    .iter()
    .any(|p| cl_low.contains(p))
    {
        return (EventRole::TerminatesNeg, -1);
    }
    if [
        "extended to",
        "been extended",
        "rescheduled",
        "moved to",
        "switched to",
        "changed to",
        "updated to",
        "improved from",
        "increased to",
        "decreased to",
        "reduced to",
        "shortened to",
        "adjusted to",
        "raised to",
        "lowered to",
        "migrated to",
        "replaced by",
        "replaced with",
        "now ",
        "new ",
        "finalized",
    ]
    .iter()
    .any(|p| cl_low.contains(p))
    {
        return (EventRole::InitiatesReplace, 1);
    }
    if ["also added", "add ", "added ", "plus ", "in addition"]
        .iter()
        .any(|p| cl_low.contains(p))
    {
        return (EventRole::InitiatesExtend, 1);
    }
    (EventRole::Assert, 1)
}

fn has_digit(s: &str) -> bool {
    s.bytes().any(|b| b.is_ascii_digit())
}

fn strip_punct(s: &str) -> &str {
    s.trim_matches(|c: char| {
        !c.is_ascii_alphanumeric()
            && c != '$'
            && c != '%'
            && c != '.'
            && c != ':'
            && c != '-'
            && c != '\''
            && c != '"'
    })
}

/// Extract typed `FluentAtom`s for a single turn using closed-class syntax & local anchor windows.
pub(in crate::retrieval) fn extract_turn_fluents(
    _turn_idx: usize,
    body: &str,
    is_standing_policy: bool,
    vocab: &Vocab,
) -> Vec<FluentAtom> {
    let mut atoms: Vec<FluentAtom> = Vec::new();
    for raw_cl in body.split(['.', ';', '!', '\n']) {
        let cl = raw_cl.trim();
        if cl.len() < 8 {
            continue;
        }
        let cl_low = cl.to_ascii_lowercase();
        let (role, _polarity) = classify_clause_role(&cl_low, is_standing_policy);
        let words: Vec<&str> = cl.split_whitespace().collect();
        let n = words.len();

        let collect_anchors = |pos: usize| -> ([u32; 4], u8) {
            let lo = pos.saturating_sub(6);
            let hi = (pos + 4).min(n);
            let mut ranked: Vec<(usize, u32)> = Vec::new();
            for j in lo..hi {
                if j == pos {
                    continue;
                }
                let clean = words[j]
                    .trim_matches(|c: char| !c.is_ascii_alphanumeric())
                    .to_ascii_lowercase();
                if clean.len() < 3
                    || !is_content(&clean)
                    || is_calendar_word(&clean)
                    || has_digit(&clean)
                {
                    continue;
                }
                let st = stem(&clean);
                let tid = vocab.get(&stem_term(&st)).or_else(|| vocab.get(&clean));
                if let Some(id) = tid
                    && !ranked.iter().any(|&(_, x)| x == id)
                {
                    ranked.push((j.abs_diff(pos), id));
                }
            }
            ranked.sort_by_key(|&(d, id)| (d, id));
            let mut arr = [0u32; 4];
            let mut len = 0u8;
            for &(_, id) in ranked.iter().take(4) {
                arr[len as usize] = id;
                len += 1;
            }
            (arr, len)
        };

        for i in 0..n {
            let tok = strip_punct(words[i]);
            if tok.is_empty() {
                continue;
            }
            let low = tok.to_ascii_lowercase();
            let next_low = words
                .get(i + 1)
                .map(|w| {
                    w.trim_matches(|c: char| !c.is_ascii_alphanumeric())
                        .to_ascii_lowercase()
                })
                .unwrap_or_default();
            let next2_low = words
                .get(i + 2)
                .map(|w| {
                    w.trim_matches(|c: char| !c.is_ascii_alphanumeric())
                        .to_ascii_lowercase()
                })
                .unwrap_or_default();

            let mut emit = |kind: ValKind, unit: UnitClass, val_str: &str| {
                let (anchors, alen) = collect_anchors(i);
                if alen == 0 {
                    return;
                }
                atoms.push(FluentAtom {
                    kind,
                    unit,
                    norm_val_hash: fnv1a_64(val_str),
                    anchor_stems: anchors,
                    anchor_len: alen,
                    role,
                });
            };

            // 1. Currency ($65, $12.99, $200,000)
            if (tok.starts_with('$') || tok.starts_with('€') || tok.starts_with('£'))
                && has_digit(tok)
            {
                emit(ValKind::Currency, UnitClass::None, &low);
                continue;
            }
            // 2. Percent (12%, 87.5%)
            if tok.ends_with('%') && has_digit(tok) {
                emit(ValKind::Percent, UnitClass::None, &low);
                continue;
            }
            // 3. Clock (5 PM, 9:30am, noon)
            if low == "noon"
                || low == "midnight"
                || (has_digit(tok)
                    && (low.ends_with("am")
                        || low.ends_with("pm")
                        || next_low == "am"
                        || next_low == "pm"))
            {
                let norm = if next_low == "am" || next_low == "pm" {
                    format!("{low}_{next_low}")
                } else {
                    low.clone()
                };
                emit(ValKind::Clock, UnitClass::None, &norm);
                continue;
            }
            // 4. Date (Month Day [Year] or Weekday)
            if is_calendar_word(&low) {
                let norm = if has_digit(&next_low) {
                    if has_digit(&next2_low) && next2_low.len() == 4 {
                        format!("{low}_{next_low}_{next2_low}")
                    } else {
                        format!("{low}_{next_low}")
                    }
                } else {
                    low.clone()
                };
                emit(ValKind::Date, UnitClass::None, &norm);
                continue;
            }
            // 5. Duration / Rate / Count with digits
            if has_digit(tok) && !low.starts_with('v') {
                // Inline suffix duration (`250ms`, `12h`, `30min`)
                let suf_unit = if low.ends_with("ms") {
                    UnitClass::Millis
                } else if low.ends_with("hr") || low.ends_with("hrs") || low.ends_with('h') {
                    UnitClass::Hours
                } else if low.ends_with("min") || low.ends_with("mins") {
                    UnitClass::Minutes
                } else {
                    unit_class_of(&next_low)
                };
                if suf_unit != UnitClass::None {
                    if next2_low == "per" || next2_low == "a" {
                        emit(ValKind::Rate, suf_unit, &format!("{low}_{next_low}"));
                    } else {
                        emit(ValKind::Duration, suf_unit, &format!("{low}_{next_low}"));
                    }
                } else if next_low == "dollars" || next_low == "usd" || next_low == "euros" {
                    emit(ValKind::Currency, UnitClass::None, &low);
                } else if !next_low.is_empty() && is_content(&next_low) {
                    if next2_low == "per" || next2_low == "a" {
                        emit(
                            ValKind::Rate,
                            UnitClass::GenericCount,
                            &format!("{low}_{next_low}"),
                        );
                    } else {
                        emit(
                            ValKind::Count,
                            UnitClass::GenericCount,
                            &format!("{low}_{next_low}"),
                        );
                    }
                }
                continue;
            }
            // 6. Code / Quoted literal (`"..."` or uppercase format `CSV`, `XLSX`, `2FA`)
            if (tok.starts_with('"') && tok.ends_with('"') && tok.len() >= 4)
                || (tok.len() >= 2
                    && tok.len() <= 8
                    && tok
                        .bytes()
                        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
                    && tok.bytes().any(|b| b.is_ascii_uppercase()))
            {
                emit(ValKind::CodeOrQuoted, UnitClass::None, &low);
                continue;
            }
            // 7. Proper location/org governed by closed-class spatial/role preposition
            if i > 0
                && tok.len() >= 3
                && tok.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                && matches!(
                    words[i - 1].to_ascii_lowercase().as_str(),
                    "at" | "in" | "to" | "from" | "with"
                )
            {
                emit(ValKind::ProperLocOrg, UnitClass::None, &low);
            }
        }
    }
    atoms.truncate(16);
    atoms
}

/// Compile Event Calculus `Clipped` / `HoldsAt` mutual-exclusion transitions across all user turns.
pub(in crate::retrieval) fn compile_fluent_transitions(
    turns: &[TurnIx],
    t_df: &DetHashMap<u32, u32>,
) -> Vec<FluentTransition> {
    let nt = turns.len();
    if nt < 2 {
        return Vec::new();
    }
    let max_anchor_df = ((nt / 4).max(40)) as u32;
    let rare_anchor_df = 25u32;

    // Bucket user non-hypothetical atoms by `(ValKind, UnitClass, anchor_stem)`.
    let mut buckets: DetHashMap<(ValKind, UnitClass, u32), Vec<(usize, usize)>> =
        DetHashMap::default();
    for (ti, tr) in turns.iter().enumerate() {
        if tr.field != 0 || tr.is_backchannel || tr.is_standing_policy {
            continue;
        }
        for (ai, atom) in tr.fluent_atoms.iter().enumerate() {
            if atom.role == EventRole::HypotheticalOrMeta {
                continue;
            }
            for k in 0..(atom.anchor_len as usize) {
                let st = atom.anchor_stems[k];
                let df = t_df.get(&st).copied().unwrap_or(1);
                if (1..=max_anchor_df).contains(&df) {
                    buckets
                        .entry((atom.kind, atom.unit, st))
                        .or_default()
                        .push((ti, ai));
                }
            }
        }
    }

    let mut seen_pairs: DetHashSet<(usize, usize)> = DetHashSet::default();
    let mut transitions: Vec<FluentTransition> = Vec::new();

    for ((kind, _unit, anchor), entries) in buckets {
        if entries.len() < 2 || entries.len() > 64 {
            continue;
        }
        let anchor_df = t_df.get(&anchor).copied().unwrap_or(1);
        for i in 0..entries.len() {
            let (t1, a1_idx) = entries[i];
            let a1 = turns[t1].fluent_atoms[a1_idx];
            for &(t2, a2_idx) in entries.iter().skip(i + 1) {
                if t2 <= t1 || seen_pairs.contains(&(t2, t1)) {
                    continue;
                }
                let a2 = turns[t2].fluent_atoms[a2_idx];
                if a1.norm_val_hash == a2.norm_val_hash {
                    continue;
                }
                // Count shared local slot anchor stems.
                let mut shared = 0u32;
                for x in 0..(a1.anchor_len as usize) {
                    for y in 0..(a2.anchor_len as usize) {
                        if a1.anchor_stems[x] == a2.anchor_stems[y] {
                            shared += 1;
                        }
                    }
                }
                let shared_ent = turns[t1].entities.iter().any(|e| {
                    turns[t2].entities.contains(e) || turns[t2].coref_entities.contains(e)
                });
                if a2.role == EventRole::InitiatesExtend {
                    continue;
                }
                let is_explicit_replace = a2.role == EventRole::InitiatesReplace;
                let is_scalar_slot = matches!(
                    kind,
                    ValKind::Currency
                        | ValKind::Percent
                        | ValKind::Rate
                        | ValKind::Clock
                        | ValKind::Duration
                );
                let qualifies = (is_explicit_replace
                    && (shared >= 1 && (anchor_df <= rare_anchor_df || shared >= 2 || shared_ent)))
                    || (is_scalar_slot && shared >= 2 && shared_ent);
                if !qualifies {
                    continue;
                }
                seen_pairs.insert((t2, t1));
                transitions.push(FluentTransition {
                    from: t2,
                    terminates: t1,
                    kind,
                    explicit_replace: is_explicit_replace,
                });
            }
        }
    }

    transitions
}
