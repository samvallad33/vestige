//! Pure, version-pinned entity extraction for the ingest proof path (INGEST V5, Lane C).
//!
//! Six char-boundary scanners (`Url`, `Email`, `CommitSha`, `IssueRef`, `Version`, `FilePath`)
//! merged by longest-leftmost greedy sweep with kind precedence breaking exact ties, capped at 64 spans.

pub const EXTRACTOR_VERSION: &str = "hand-scanners-v2";

const HANDLE_PREFIXES: [&str; 3] = ["mem-", "eff-", "wr_"];
const SESSION_WORDS: [&str; 4] = ["session", "session_id", "session-id", "sessionid"];
// hardcode-scan: closed-class (unit symbols)
const MEASURE_UNITS: [&str; 18] = [
    "ns", "us", "µs", "ms", "s", "sec", "secs", "second", "seconds", "min", "mins", "minute",
    "minutes", "h", "hr", "hrs", "hour", "hours",
];
const MAX_SPANS: usize = 64;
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

pub fn extract_typed_spans(content: &str) -> Vec<EntitySpan> {
    let chars: Vec<(usize, char)> = content.char_indices().collect();

    let mut candidates: Vec<EntitySpan> = Vec::new();
    scan_urls(content, &chars, &mut candidates);
    scan_emails(content, &chars, &mut candidates);
    scan_commit_shas(content, &chars, &mut candidates);
    scan_issue_refs(content, &chars, &mut candidates);
    scan_versions(content, &chars, &mut candidates);
    scan_file_paths(content, &chars, &mut candidates);

    candidates.sort_by(|a, b| {
        a.byte_start
            .cmp(&b.byte_start)
            .then((b.byte_end - b.byte_start).cmp(&(a.byte_end - a.byte_start)))
            .then(kind_rank(&a.kind).cmp(&kind_rank(&b.kind)))
    });

    let mut selected: Vec<EntitySpan> = Vec::new();
    for span in candidates {
        if selected
            .last()
            .is_some_and(|last| span.byte_start < last.byte_end)
        {
            continue;
        }
        selected.push(span);
        if selected.len() >= MAX_SPANS {
            break;
        }
    }
    selected
}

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

fn char_at(chars: &[(usize, char)], idx: usize) -> Option<char> {
    chars.get(idx).map(|&(_, c)| c)
}

fn prev_char(chars: &[(usize, char)], idx: usize) -> Option<char> {
    idx.checked_sub(1).and_then(|k| char_at(chars, k))
}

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
    if let Some(surface) = content.get(byte_start..byte_end) {
        out.push(EntitySpan {
            kind,
            surface: surface.to_string(),
            byte_start,
            byte_end,
        });
    }
}

fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn scan_urls(content: &str, chars: &[(usize, char)], out: &mut Vec<EntitySpan>) {
    let mut i = 0;
    while let Some(&(start, c)) = chars.get(i) {
        if c != 'h' {
            i += 1;
            continue;
        }
        let rest = content.get(start..).unwrap_or("");
        let scheme_chars = if rest.starts_with("https://") {
            8
        } else if rest.starts_with("http://") {
            7
        } else {
            i += 1;
            continue;
        };
        let mut j = i + scheme_chars;
        while char_at(chars, j).is_some_and(|ch| !ch.is_whitespace()) {
            j += 1;
        }
        let mut end_idx = j;
        while end_idx > i + scheme_chars
            && prev_char(chars, end_idx).is_some_and(|ch| URL_TRAILING_PUNCT.contains(&ch))
        {
            end_idx -= 1;
        }
        push_span(
            out,
            EntityKind::Url,
            content,
            start,
            char_end(chars, end_idx),
        );
        i = j;
    }
}

fn scan_emails(content: &str, chars: &[(usize, char)], out: &mut Vec<EntitySpan>) {
    for (i, &(_, ch)) in chars.iter().enumerate() {
        if ch != '@' {
            continue;
        }
        let mut s = i;
        while prev_char(chars, s)
            .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '%' | '+' | '-'))
        {
            s -= 1;
        }
        if s == i {
            continue;
        }
        let mut e = i + 1;
        while char_at(chars, e).is_some_and(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-') {
            e += 1;
        }
        while e > i + 1 && prev_char(chars, e) == Some('.') {
            e -= 1;
        }
        if e == i + 1 {
            continue;
        }
        let Some(&(dom_start, _)) = chars.get(i + 1) else {
            continue;
        };
        let dom_end = char_end(chars, e);
        let Some(domain) = content.get(dom_start..dom_end) else {
            continue;
        };
        let valid_tld = domain
            .rfind('.')
            .and_then(|dot| domain.get(dot + 1..))
            .is_some_and(|tld| {
                tld.chars().count() >= 2 && tld.chars().all(|c| c.is_ascii_alphabetic())
            });
        if valid_tld && let Some(&(email_start, _)) = chars.get(s) {
            push_span(out, EntityKind::Email, content, email_start, dom_end);
        }
    }
}

fn scan_commit_shas(content: &str, chars: &[(usize, char)], out: &mut Vec<EntitySpan>) {
    let mut i = 0;
    while let Some(&(start_byte, ch)) = chars.get(i) {
        if !ch.is_ascii_hexdigit() {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while char_at(chars, j).is_some_and(|c| c.is_ascii_hexdigit()) {
            j += 1;
        }
        let len = j - i;
        let slice = chars.get(i..j).unwrap_or(&[]);
        if (7..=40).contains(&len)
            && slice.iter().any(|&(_, c)| c.is_ascii_alphabetic())
            && slice.iter().any(|&(_, c)| c.is_ascii_digit())
            && prev_char(chars, i) != Some('#')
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

fn is_handle_suffix(content: &str, start: usize) -> bool {
    let before = content.get(..start).unwrap_or("");
    HANDLE_PREFIXES
        .iter()
        .any(|prefix| before.ends_with(prefix))
}

fn in_uuid(chars: &[(usize, char)], i: usize, j: usize) -> bool {
    const UUID_LEN: usize = 36;
    let joined = |c: char| c.is_ascii_hexdigit() || c == '-';
    let mut s = i;
    while i - s < UUID_LEN && prev_char(chars, s).is_some_and(joined) {
        s -= 1;
    }
    let mut e = j;
    while e - j < UUID_LEN && char_at(chars, e).is_some_and(joined) {
        e += 1;
    }
    let cut_left = prev_char(chars, s).is_some_and(joined);
    let cut_right = char_at(chars, e).is_some_and(joined);
    let run: String = chars
        .get(s..e)
        .unwrap_or(&[])
        .iter()
        .map(|&(_, c)| c)
        .collect();
    let groups: Vec<&str> = run.split('-').collect();
    let first = usize::from(cut_left);
    let last = groups.len().saturating_sub(usize::from(cut_right));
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

fn named_as_session(chars: &[(usize, char)], i: usize) -> bool {
    let mut k = i;
    let mut skipped = 0;
    while skipped < 3 && prev_char(chars, k).is_some_and(|c| matches!(c, ' ' | '\t' | ':' | '=')) {
        k -= 1;
        skipped += 1;
    }
    let end = k;
    let longest = SESSION_WORDS.iter().map(|w| w.len()).max().unwrap_or(0);
    while end - k <= longest
        && prev_char(chars, k).is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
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

fn scan_issue_refs(content: &str, chars: &[(usize, char)], out: &mut Vec<EntitySpan>) {
    for (i, &(_, ch)) in chars.iter().enumerate() {
        if ch == '-' {
            let mut s = i;
            while prev_char(chars, s).is_some_and(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
            {
                s -= 1;
            }
            let mut k = s;
            while k < i && char_at(chars, k).is_some_and(|c| !c.is_ascii_uppercase()) {
                k += 1;
            }
            if k == i || i - k < 2 {
                continue;
            }
            let mut d = i + 1;
            while char_at(chars, d).is_some_and(|c| c.is_ascii_digit()) {
                d += 1;
            }
            if d > i + 1
                && let Some(&(k_byte, _)) = chars.get(k)
            {
                push_span(
                    out,
                    EntityKind::IssueRef,
                    content,
                    k_byte,
                    char_end(chars, d),
                );
            }
        } else if ch == '#' {
            let mut d = i + 1;
            while char_at(chars, d).is_some_and(|c| c.is_ascii_digit()) {
                d += 1;
            }
            if d == i + 1 {
                continue;
            }
            let Some(&(hash_byte, _)) = chars.get(i) else {
                continue;
            };
            let mut s = i;
            while prev_char(chars, s)
                .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-' | '/'))
            {
                s -= 1;
            }
            let Some(&(s_byte, _)) = chars.get(s) else {
                continue;
            };
            let left = content.get(s_byte..hash_byte).unwrap_or("");
            let trimmed = left.trim_start_matches('/');
            if trimmed.contains('/') && !trimmed.ends_with('/') {
                push_span(
                    out,
                    EntityKind::IssueRef,
                    content,
                    hash_byte - trimmed.len(),
                    char_end(chars, d),
                );
            } else if prev_char(chars, i).is_none_or(|c| c != '#' && !c.is_ascii_alphanumeric()) {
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

fn scan_versions(content: &str, chars: &[(usize, char)], out: &mut Vec<EntitySpan>) {
    for (i, &(start_byte, c)) in chars.iter().enumerate() {
        let v_start = c == 'v';
        if !(v_start || c.is_ascii_digit())
            || (v_start && !char_at(chars, i + 1).is_some_and(|ch| ch.is_ascii_digit()))
            || prev_char(chars, i).is_some_and(is_word_char)
        {
            continue;
        }
        let mut j = i + usize::from(v_start);
        while char_at(chars, j).is_some_and(|ch| ch.is_ascii_digit()) {
            j += 1;
        }
        if char_at(chars, j) != Some('.') {
            continue;
        }
        j += 1;
        let second = j;
        while char_at(chars, j).is_some_and(|ch| ch.is_ascii_digit()) {
            j += 1;
        }
        if j == second {
            continue;
        }
        while char_at(chars, j) == Some('.') {
            let mut k = j + 1;
            while char_at(chars, k).is_some_and(|ch| ch.is_ascii_digit()) {
                k += 1;
            }
            if k > j + 1 {
                j = k;
            } else {
                break;
            }
        }
        if char_at(chars, j).is_some_and(is_word_char) {
            continue;
        }
        let dots = chars
            .get(i..j)
            .unwrap_or(&[])
            .iter()
            .filter(|&&(_, ch)| ch == '.')
            .count();
        if !v_start && dots == 1 && followed_by_measure(chars, j) {
            continue;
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

fn followed_by_measure(chars: &[(usize, char)], j: usize) -> bool {
    let mut k = j + usize::from(char_at(chars, j) == Some(' '));
    if char_at(chars, k) == Some('%') {
        return true;
    }
    let start = k;
    while char_at(chars, k).is_some_and(char::is_alphabetic) {
        k += 1;
    }
    if k == start || char_at(chars, k).is_some_and(is_word_char) {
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

fn scan_file_paths(content: &str, chars: &[(usize, char)], out: &mut Vec<EntitySpan>) {
    let mut i = 0;
    while let Some(&(byte_start, ch)) = chars.get(i) {
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        let mut j = i;
        while char_at(chars, j).is_some_and(|c| !c.is_whitespace()) {
            j += 1;
        }
        let byte_end = char_end(chars, j);
        if content
            .get(byte_start..byte_end)
            .is_some_and(is_file_path_token)
        {
            push_span(out, EntityKind::FilePath, content, byte_start, byte_end);
        }
        i = j;
    }
}

fn is_file_path_token(token: &str) -> bool {
    if token.len() < 3
        || token.contains("://")
        || !token.bytes().any(|b| b.is_ascii_alphabetic())
        || is_version_token(token)
    {
        return false;
    }
    let Some(first) = token.chars().next() else {
        return false;
    };
    if !(first.is_ascii_alphanumeric() || matches!(first, '.' | '~' | '/')) {
        return false;
    }
    token
        .rfind('/')
        .and_then(|last_slash| token.get(last_slash + 1..))
        .is_some_and(|seg| seg.contains('.'))
}

fn is_version_token(token: &str) -> bool {
    let body = token.strip_prefix('v').unwrap_or(token);
    let mut count = 0usize;
    for part in body.split('.') {
        if part.is_empty() || !part.chars().all(|c| c.is_ascii_digit()) {
            return false;
        }
        count += 1;
    }
    count >= 2
}
