//! Entity extraction for the ingest proof path (INGEST V5, Lane C).
//!
//! Pure function of bytes: no clocks, no RNG, no network, no storage, no
//! globals. Output is version-pinned by [`EXTRACTOR_VERSION`]; any change to
//! scanning behavior requires a new version string.
//!
//! [`extract_typed_spans`] runs six hand-rolled scanners over char
//! boundaries (byte offsets come from `char_indices`, so a span NEVER splits
//! a multibyte character):
//!
//! * **Url**: `https?://` then a run of non-whitespace, with trailing
//!   punctuation `.,);]}'">` trimmed. A Url suppresses every candidate span
//!   that falls inside it (kind wins over FilePath inside a Url).
//! * **Email**: RFC-lite `local@domain` — local = 1+ chars of
//!   `[A-Za-z0-9._%+-]`, domain = a run of `[A-Za-z0-9.-]` (a domain cannot
//!   end with `.`, trailing dots are trimmed before validation) that ends in
//!   `.` + a TLD of 2+ ASCII letters.
//! * **CommitSha**: a maximal hex run of 7..=40 chars, boundary-delimited
//!   (the chars on each side of a maximal run are not hex by construction),
//!   containing at least one a-f/A-F letter AND one digit (pure numbers and
//!   hex-spelled word fragments like `cceeded` or `feedbac` are rejected),
//!   not preceded by `#`, and not one of these (v2): the suffix of a Vestige
//!   handle (`mem-`, `eff-`, `wr_`), a group of a UUID (8-4-4-4-12), or a
//!   run named as a session id by the word before it (`session`,
//!   `session_id`, `session-id`, `sessionid`, then up to three of ` :=`).
//! * **IssueRef**: `[A-Z][A-Z0-9]{1,}-\d+` (e.g. `GH-42`), or `#\d+` where
//!   the `#` is not preceded by another `#` or an ASCII alnum, or
//!   `[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+#\d+` (`owner/repo#123`; leading `/`
//!   separators of the maximal run are trimmed, the run must contain a `/`
//!   and must not end with `/`).
//! * **Version**: `v?\d+\.\d+(\.\d+)*` with ASCII word boundaries on both
//!   ends (a word char is `[A-Za-z0-9_]`). Bare form only — no leading `@`.
//!   A bare two-part number followed by `%` or by a time unit (`2.3 s`,
//!   `1.5 seconds`, `12.5%`) is a measurement, not a Version (v2).
//! * **FilePath**: a whitespace-delimited token with byte length >= 3, no
//!   whitespace, containing `/` AND a `.` in the final (post-last-`/`)
//!   segment, and at least one ASCII letter (so a tally like `6/6.` or
//!   `11/11.` is not a path, v2), whose first char is an ASCII alnum or one
//!   of `.`, `~`, `/`;
//!   tokens that look like a Url (contain `://`) or like a whole-token
//!   Version are rejected (checker order Url > Email > CommitSha > IssueRef
//!   > Version > FilePath). Trailing punctuation is NOT trimmed from paths —
//!   > only the Url scanner trims.
//!
//! Selection: all candidates are merged and sorted by
//! `(byte_start asc, length desc, kind precedence asc)`, then swept
//! greedily so the kept spans are non-overlapping — leftmost wins, and at
//! the same start the longest span wins; kind precedence
//! `Url > Email > CommitSha > IssueRef > Version > FilePath` only breaks
//! exact same-start-and-length ties. The result is sorted by `byte_start`
//! and capped at 64 spans.

/// v2 (4.2.1): CommitSha needs a digit and skips Vestige handle suffixes,
/// UUID groups and named session ids; tallies are not paths; measurements
/// are not versions.
pub const EXTRACTOR_VERSION: &str = "hand-scanners-v2";

/// Prefixes of Vestige's own handles whose hex suffix is never a commit.
const HANDLE_PREFIXES: [&str; 3] = ["mem-", "eff-", "wr_"];

/// Words that name the hex run after them as a session id, lowercase.
const SESSION_WORDS: [&str; 4] = ["session", "session_id", "session-id", "sessionid"];

/// Units that make a bare two-part number a measurement, lowercase.
// hardcode-scan: closed-class (unit symbols)
const MEASURE_UNITS: [&str; 18] = [
    "ns", "us", "µs", "ms", "s", "sec", "secs", "second", "seconds", "min", "mins", "minute",
    "minutes", "h", "hr", "hrs", "hour", "hours",
];

/// Maximum number of spans [`extract_typed_spans`] may return.
const MAX_SPANS: usize = 64;

/// Trailing punctuation trimmed from Url spans (spec set `.,);]}'">`).
const URL_TRAILING_PUNCT: [char; 9] = ['.', ',', ')', ';', ']', '}', '\'', '"', '>'];

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EntityKind {
    CommitSha,
    Url,
    FilePath,
    IssueRef,
    Email,
    Version,
}

impl EntityKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            EntityKind::CommitSha => "CommitSha",
            EntityKind::Url => "Url",
            EntityKind::FilePath => "FilePath",
            EntityKind::IssueRef => "IssueRef",
            EntityKind::Email => "Email",
            EntityKind::Version => "Version",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntitySpan {
    pub kind: EntityKind,
    pub surface: String,
    pub byte_start: usize,
    pub byte_end: usize,
}

/// Extract typed entity spans from `content`.
///
/// Deterministic, pure, sorted by `byte_start`, non-overlapping
/// (longest-leftmost wins), capped at 64 spans. All byte offsets sit on
/// char boundaries.
pub fn extract_typed_spans(content: &str) -> Vec<EntitySpan> {
    let chars: Vec<(usize, char)> = content.char_indices().collect();

    let mut candidates: Vec<EntitySpan> = Vec::new();
    scan_urls(content, &chars, &mut candidates);
    scan_emails(content, &chars, &mut candidates);
    scan_commit_shas(content, &chars, &mut candidates);
    scan_issue_refs(content, &chars, &mut candidates);
    scan_versions(content, &chars, &mut candidates);
    scan_file_paths(content, &chars, &mut candidates);

    // Longest-leftmost merge: leftmost start first; at the same start the
    // longest candidate first; exact ties broken by kind precedence
    // (Url > Email > CommitSha > IssueRef > Version > FilePath).
    candidates.sort_by(|a, b| {
        a.byte_start
            .cmp(&b.byte_start)
            .then((b.byte_end - b.byte_start).cmp(&(a.byte_end - a.byte_start)))
            .then(kind_rank(&a.kind).cmp(&kind_rank(&b.kind)))
    });

    // Greedy sweep: because candidates are ordered by start, a candidate
    // only ever conflicts with the last kept span (starts are monotone and
    // kept spans are pairwise non-overlapping).
    let mut selected: Vec<EntitySpan> = Vec::new();
    for span in candidates {
        if let Some(last) = selected.last()
            && span.byte_start < last.byte_end
        {
            continue; // overlaps an already-selected leftmost-longest span
        }
        selected.push(span);
        if selected.len() >= MAX_SPANS {
            break;
        }
    }
    // `selected` inherits the (byte_start asc) order of the sorted sweep.
    selected
}

/// Precedence rank, lower = stronger. Only breaks exact ties (same start,
/// same length): Url > Email > CommitSha > IssueRef > Version > FilePath.
fn kind_rank(k: &EntityKind) -> u8 {
    match k {
        EntityKind::Url => 0,
        EntityKind::Email => 1,
        EntityKind::CommitSha => 2,
        EntityKind::IssueRef => 3,
        EntityKind::Version => 4,
        EntityKind::FilePath => 5,
    }
}

/// Byte offset just past the char at index `idx - 1` (i.e. `idx` chars in).
fn char_end(chars: &[(usize, char)], idx: usize) -> usize {
    idx.checked_sub(1)
        .and_then(|k| chars.get(k))
        .map_or(0, |&(offset, c)| offset + c.len_utf8())
}

fn push_span(
    out: &mut Vec<EntitySpan>,
    kind: EntityKind,
    content: &str,
    byte_start: usize,
    byte_end: usize,
) {
    out.push(EntitySpan {
        kind,
        surface: content[byte_start..byte_end].to_string(),
        byte_start,
        byte_end,
    });
}

fn is_ascii_hex(c: char) -> bool {
    c.is_ascii_hexdigit()
}

/// Word char for Version boundary checks: `[A-Za-z0-9_]` (ASCII, regex \w).
fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Local-part class for the RFC-lite Email scanner.
fn is_local_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '%' | '+' | '-')
}

/// Domain class for the RFC-lite Email scanner.
fn is_domain_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '.' || c == '-'
}

/// Key class for IssueRef form 1: `[A-Z0-9]`.
fn is_issue_key_char(c: char) -> bool {
    c.is_ascii_uppercase() || c.is_ascii_digit()
}

/// Segment class for IssueRef form 3: `[A-Za-z0-9_.-]` plus the bridging
/// `/` separator itself, so the maximal run can span `owner/repo`.
fn is_slash_class_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-' | '/')
}

/// Url scanner: `https?://` + non-whitespace run, trailing punctuation
/// (spec set) trimmed. The scan resumes after the untrimmed run, so nothing
/// inside a Url can start another Url.
fn scan_urls(content: &str, chars: &[(usize, char)], out: &mut Vec<EntitySpan>) {
    let mut i = 0;
    while let Some(&(start, c)) = chars.get(i) {
        if c == 'h' {
            let rest = &content[start..];
            let scheme_chars = if rest.starts_with("https://") {
                8
            } else if rest.starts_with("http://") {
                7
            } else {
                i += 1;
                continue;
            };
            // Non-whitespace run (over char boundaries).
            let mut j = i + scheme_chars;
            while chars.get(j).is_some_and(|&(_, ch)| !ch.is_whitespace()) {
                j += 1;
            }
            // Trim trailing punctuation, never below the scheme itself.
            let mut end_idx = j;
            while end_idx > i + scheme_chars
                && end_idx
                    .checked_sub(1)
                    .and_then(|k| chars.get(k))
                    .is_some_and(|&(_, ch)| URL_TRAILING_PUNCT.contains(&ch))
            {
                end_idx -= 1;
            }
            let byte_end = char_end(chars, end_idx);
            push_span(out, EntityKind::Url, content, start, byte_end);
            i = j;
        } else {
            i += 1;
        }
    }
}

/// Email scanner, anchored on each `@`: maximal local run to the left,
/// maximal domain run to the right, then RFC-lite validation of the domain.
fn scan_emails(content: &str, chars: &[(usize, char)], out: &mut Vec<EntitySpan>) {
    for (i, &(_, ch)) in chars.iter().enumerate() {
        if ch != '@' {
            continue;
        }
        // Local part: maximal run of local-class chars to the left.
        let mut s = i;
        while s > 0
            && s.checked_sub(1)
                .and_then(|k| chars.get(k))
                .is_some_and(|&(_, c)| is_local_char(c))
        {
            s -= 1;
        }
        if s == i {
            continue; // empty local part
        }
        // Domain: maximal run of domain-class chars to the right.
        let mut e = i + 1;
        while chars.get(e).is_some_and(|&(_, c)| is_domain_char(c)) {
            e += 1;
        }
        // A domain cannot end with '.'; trim trailing dots before validating.
        while e > i + 1
            && e.checked_sub(1)
                .and_then(|k| chars.get(k))
                .is_some_and(|&(_, c)| c == '.')
        {
            e -= 1;
        }
        if e == i + 1 {
            continue; // empty domain
        }
        let Some(&(dom_start, _)) = chars.get(i + 1) else {
            continue;
        };
        let dom_end = char_end(chars, e);
        let domain = &content[dom_start..dom_end];
        let valid_tld = match domain.rfind('.') {
            Some(dot) => {
                let tld = &domain[dot + 1..];
                tld.chars().count() >= 2 && tld.chars().all(|c| c.is_ascii_alphabetic())
            }
            None => false,
        };
        if !valid_tld {
            continue;
        }
        if let Some(&(email_start, _)) = chars.get(s) {
            push_span(out, EntityKind::Email, content, email_start, dom_end);
        }
    }
}

/// CommitSha scanner: maximal hex runs, 7..=40 long, containing at least one
/// a-f/A-F letter and one digit, not immediately preceded by `#`, and not a
/// Vestige handle suffix, a UUID group or a named session id.
fn scan_commit_shas(content: &str, chars: &[(usize, char)], out: &mut Vec<EntitySpan>) {
    let mut i = 0;
    while let Some(&(start_byte, ch)) = chars.get(i) {
        if !is_ascii_hex(ch) {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while chars.get(j).is_some_and(|&(_, c)| is_ascii_hex(c)) {
            j += 1;
        }
        // Maximal hex run occupies char indices [i, j).
        let len = j - i;
        let prev_is_hash = i > 0
            && i.checked_sub(1)
                .and_then(|k| chars.get(k))
                .is_some_and(|&(_, c)| c == '#');
        let slice = chars.get(i..j).unwrap_or(&[]);
        let has_hex_letter = slice.iter().any(|&(_, c)| c.is_ascii_alphabetic());
        let has_digit = slice.iter().any(|&(_, c)| c.is_ascii_digit());
        if (7..=40).contains(&len)
            && has_hex_letter
            && has_digit
            && !prev_is_hash
            && !is_handle_suffix(content, start_byte)
            && !in_uuid(chars, i, j)
            && !named_as_session(chars, i)
        {
            push_span(
                out,
                EntityKind::CommitSha,
                content,
                start_byte,
                char_end(chars, j),
            );
        }
        i = j;
    }
}

/// The hex run starting at byte `start` is the suffix of one of Vestige's
/// own handles (`mem-…`, `eff-…`, `wr_…`).
fn is_handle_suffix(content: &str, start: usize) -> bool {
    let before = &content[..start];
    HANDLE_PREFIXES
        .iter()
        .any(|prefix| before.ends_with(prefix))
}

/// The hex run `[i, j)` is a group of an 8-4-4-4-12 UUID, including one
/// written next to a hyphen (`run-<uuid>`, `<uuid>-retry`).
fn in_uuid(chars: &[(usize, char)], i: usize, j: usize) -> bool {
    // A UUID is 36 characters, so nothing further away can decide it. Looking
    // no further keeps the scan linear on a long hyphenated run.
    const UUID_LEN: usize = 36;
    let joined = |c: char| is_ascii_hex(c) || c == '-';
    let mut s = i;
    while s > 0
        && i - s < UUID_LEN
        && s.checked_sub(1)
            .and_then(|k| chars.get(k))
            .is_some_and(|&(_, c)| joined(c))
    {
        s -= 1;
    }
    let mut e = j;
    while e - j < UUID_LEN && chars.get(e).is_some_and(|&(_, c)| joined(c)) {
        e += 1;
    }
    // A group the window cut off is not a whole group.
    let cut_left = s > 0
        && s.checked_sub(1)
            .and_then(|k| chars.get(k))
            .is_some_and(|&(_, c)| joined(c));
    let cut_right = chars.get(e).is_some_and(|&(_, c)| joined(c));
    let run: String = chars
        .get(s..e)
        .unwrap_or(&[])
        .iter()
        .map(|&(_, c)| c)
        .collect();
    let groups: Vec<&str> = run.split('-').collect();
    let first = usize::from(cut_left);
    let last = groups.len().saturating_sub(usize::from(cut_right));
    // The group [i, j) is the one after this many hyphens of the window.
    let at = chars
        .get(s..i)
        .unwrap_or(&[])
        .iter()
        .filter(|&&(_, c)| c == '-')
        .count();
    (at.saturating_sub(4)..=at).any(|w| {
        w >= first
            && w + 5 <= last
            && groups.get(w..w + 5).is_some_and(|win| {
                win.iter()
                    .zip([8, 4, 4, 4, 12])
                    .all(|(group, len)| group.len() == len)
            })
    })
}

/// The word just before the hex run at char `i` (across up to three of
/// ` :=`) names it as a session id.
fn named_as_session(chars: &[(usize, char)], i: usize) -> bool {
    let mut k = i;
    let mut skipped = 0;
    while k > 0
        && skipped < 3
        && k.checked_sub(1)
            .and_then(|p| chars.get(p))
            .is_some_and(|&(_, c)| matches!(c, ' ' | '\t' | ':' | '='))
    {
        k -= 1;
        skipped += 1;
    }
    let end = k;
    // No session word is longer than this, so a longer word is not one; not
    // reading further keeps the scan linear on a long hyphenated run.
    let longest = SESSION_WORDS.iter().map(|w| w.len()).max().unwrap_or(0);
    while k > 0
        && end - k <= longest
        && k.checked_sub(1)
            .and_then(|p| chars.get(p))
            .is_some_and(|&(_, c)| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
    {
        k -= 1;
    }
    if k == end || end - k > longest {
        return false;
    }
    let word: String = chars
        .get(k..end)
        .unwrap_or(&[])
        .iter()
        .map(|&(_, c)| c.to_ascii_lowercase())
        .collect();
    SESSION_WORDS.contains(&word.as_str())
}

/// IssueRef scanner: form 1 (`[A-Z][A-Z0-9]{1,}-\d+`, anchored on `-`) and
/// forms 2+3 (`#\d+` and `owner/repo#\d+`, anchored on `#`).
fn scan_issue_refs(content: &str, chars: &[(usize, char)], out: &mut Vec<EntitySpan>) {
    // Form 1: uppercase-key + '-' + digits.
    for (i, &(dash_byte, ch)) in chars.iter().enumerate() {
        if ch != '-' {
            continue;
        }
        // Maximal [A-Z0-9] run ending just before the '-'.
        let mut s = i;
        while s > 0
            && s.checked_sub(1)
                .and_then(|p| chars.get(p))
                .is_some_and(|&(_, c)| is_issue_key_char(c))
        {
            s -= 1;
        }
        if s == i {
            continue;
        }
        // The pattern starts at the first uppercase letter of the run (a
        // leading digit run like "12PROJ" still yields "PROJ-...").
        let mut k = s;
        while k < i && chars.get(k).is_some_and(|&(_, c)| !c.is_ascii_uppercase()) {
            k += 1;
        }
        if k == i || i - k < 2 {
            continue; // no leading [A-Z], or key shorter than [A-Z][A-Z0-9]{1,}
        }
        let mut d = i + 1;
        while chars.get(d).is_some_and(|&(_, c)| c.is_ascii_digit()) {
            d += 1;
        }
        if d == i + 1 {
            continue; // no digits
        }
        let _ = dash_byte;
        if let Some(&(k_byte, _)) = chars.get(k) {
            push_span(
                out,
                EntityKind::IssueRef,
                content,
                k_byte,
                char_end(chars, d),
            );
        }
    }

    // Forms 2 and 3, anchored on '#'.
    for (i, &(hash_byte, ch)) in chars.iter().enumerate() {
        if ch != '#' {
            continue;
        }
        let mut d = i + 1;
        while chars.get(d).is_some_and(|&(_, c)| c.is_ascii_digit()) {
            d += 1;
        }
        if d == i + 1 {
            continue; // '#' not followed by digits
        }
        // Maximal [A-Za-z0-9_.-] run immediately before the '#'.
        let mut s = i;
        while s > 0
            && s.checked_sub(1)
                .and_then(|p| chars.get(p))
                .is_some_and(|&(_, c)| is_slash_class_char(c))
        {
            s -= 1;
        }
        let Some(&(s_byte, _)) = chars.get(s) else {
            continue;
        };
        let left = &content[s_byte..hash_byte];
        let trimmed = left.trim_start_matches('/');
        if trimmed.contains('/') && !trimmed.ends_with('/') {
            // Form 3: owner/repo#123 — span starts after leading '/' chars.
            let byte_start = hash_byte - trimmed.len();
            push_span(
                out,
                EntityKind::IssueRef,
                content,
                byte_start,
                char_end(chars, d),
            );
        } else {
            // Form 2: bare #123 — '#' must not be preceded by '#' or alnum.
            let prev_ok = i
                .checked_sub(1)
                .and_then(|p| chars.get(p))
                .is_none_or(|&(_, c)| c != '#' && !c.is_ascii_alphanumeric());
            if prev_ok {
                push_span(
                    out,
                    EntityKind::IssueRef,
                    content,
                    hash_byte,
                    char_end(chars, d),
                );
            }
        }
    }
}

/// Version scanner: `v?\d+\.\d+(\.\d+)*` with ASCII word boundaries on both
/// ends. Bare only (no leading `@` form).
fn scan_versions(content: &str, chars: &[(usize, char)], out: &mut Vec<EntitySpan>) {
    for (i, &(start_byte, c)) in chars.iter().enumerate() {
        let v_start = c == 'v';
        if !(v_start || c.is_ascii_digit()) {
            continue;
        }
        if v_start && chars.get(i + 1).is_none_or(|&(_, ch)| !ch.is_ascii_digit()) {
            continue; // a leading 'v' must be followed by a digit
        }
        if i > 0
            && i.checked_sub(1)
                .and_then(|p| chars.get(p))
                .is_some_and(|&(_, ch)| is_word_char(ch))
        {
            continue; // leading word boundary
        }
        let mut j = i;
        if chars.get(j).is_some_and(|&(_, ch)| ch == 'v') {
            j += 1;
        }
        while chars.get(j).is_some_and(|&(_, ch)| ch.is_ascii_digit()) {
            j += 1;
        }
        if chars.get(j).is_none_or(|&(_, ch)| ch != '.') {
            continue;
        }
        j += 1;
        let second = j;
        while chars.get(j).is_some_and(|&(_, ch)| ch.is_ascii_digit()) {
            j += 1;
        }
        if j == second {
            continue; // '\d+\.' needs digits after the first dot
        }
        // Optional further '.' digits groups; a trailing '.' without digits
        // is left outside the span and still satisfies the boundary.
        while chars.get(j).is_some_and(|&(_, ch)| ch == '.') {
            let mut k = j + 1;
            while chars.get(k).is_some_and(|&(_, ch)| ch.is_ascii_digit()) {
                k += 1;
            }
            if k > j + 1 {
                j = k;
            } else {
                break;
            }
        }
        if chars.get(j).is_some_and(|&(_, ch)| is_word_char(ch)) {
            continue; // trailing word boundary
        }
        let dots = chars
            .get(i..j)
            .unwrap_or(&[])
            .iter()
            .filter(|&&(_, ch)| ch == '.')
            .count();
        if !v_start && dots == 1 && followed_by_measure(chars, j) {
            continue; // `2.3 s`, `12.5%`: a measurement, not a version
        }
        push_span(
            out,
            EntityKind::Version,
            content,
            start_byte,
            char_end(chars, j),
        );
    }
}

/// After char `j`: `%`, or one optional space then a time unit word that
/// ends at a non-word char (or the end).
fn followed_by_measure(chars: &[(usize, char)], j: usize) -> bool {
    let mut k = j;
    if chars.get(k).is_some_and(|&(_, ch)| ch == ' ') {
        k += 1;
    }
    if chars.get(k).is_some_and(|&(_, ch)| ch == '%') {
        return true;
    }
    let start = k;
    while chars.get(k).is_some_and(|&(_, ch)| ch.is_alphabetic()) {
        k += 1;
    }
    if k == start || chars.get(k).is_some_and(|&(_, ch)| is_word_char(ch)) {
        return false;
    }
    let unit: String = chars
        .get(start..k)
        .unwrap_or(&[])
        .iter()
        .flat_map(|&(_, c)| c.to_lowercase())
        .collect();
    MEASURE_UNITS.contains(&unit.as_str())
}

/// FilePath scanner: whitespace-delimited tokens passing the path rules.
fn scan_file_paths(content: &str, chars: &[(usize, char)], out: &mut Vec<EntitySpan>) {
    let mut i = 0;
    while let Some(&(byte_start, ch)) = chars.get(i) {
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        let mut j = i;
        while chars.get(j).is_some_and(|&(_, c)| !c.is_whitespace()) {
            j += 1;
        }
        let byte_end = char_end(chars, j);
        let token = &content[byte_start..byte_end];
        if is_file_path_token(token) {
            push_span(out, EntityKind::FilePath, content, byte_start, byte_end);
        }
        i = j;
    }
}

/// FilePath token rules (checker order Url > Email > CommitSha > IssueRef >
/// Version > FilePath is applied per token: a token that looks like a Url or
/// a whole-token Version is rejected here; the other kinds are separated by
/// the longest-leftmost merge in [`extract_typed_spans`]).
fn is_file_path_token(token: &str) -> bool {
    // Byte length >= 3 (Rust `str::len` semantics; ASCII paths unaffected).
    if token.len() < 3 {
        return false;
    }
    let Some(first) = token.chars().next() else {
        return false;
    };
    if !(first.is_ascii_alphanumeric() || first == '.' || first == '~' || first == '/') {
        return false;
    }
    // Reject tokens that look like a Url.
    if token.contains("://") {
        return false;
    }
    // A path names something: `6/6.` and `11/11.` are tallies (v2).
    if !token.bytes().any(|b| b.is_ascii_alphabetic()) {
        return false;
    }
    // Reject tokens that are exactly a Version.
    if is_version_token(token) {
        return false;
    }
    let Some(last_slash) = token.rfind('/') else {
        return false; // must contain '/'
    };
    // '.' must appear in the final segment.
    token[last_slash + 1..].contains('.')
}

/// Whole-token check against the Version shape `v?\d+\.\d+(\.\d+)*`.
fn is_version_token(token: &str) -> bool {
    let body = token.strip_prefix('v').unwrap_or(token);
    let mut parts = body.split('.');
    let first = parts.next().unwrap_or("");
    if first.is_empty() || !first.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    let mut count = 1usize;
    for part in parts {
        if part.is_empty() || !part.chars().all(|c| c.is_ascii_digit()) {
            return false;
        }
        count += 1;
    }
    count >= 2
}
