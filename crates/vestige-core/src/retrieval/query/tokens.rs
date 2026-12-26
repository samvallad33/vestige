//! Tokenization, stemming, UK/US normalization, proper-entity tokens and date/deictic compilers.
//! Split out of the former single-file `retrieval.rs` with no logic change.

use crate::retrieval::*;

#[path = "tokens/spans.rs"]
mod spans;
pub(in crate::retrieval) use spans::*;

// LEXICONS (fixed, deterministic, domain-general)

/// Closed-class function words only.
pub(in crate::retrieval) const STOPWORDS: &[&str] = &[
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "all",
    "am",
    "an",
    "and",
    "any",
    "are",
    "arent",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "can",
    "cant",
    "could",
    "couldnt",
    "did",
    "didnt",
    "do",
    "does",
    "doesnt",
    "doing",
    "dont",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "had",
    "hadnt",
    "has",
    "hasnt",
    "have",
    "havent",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "i",
    "id",
    "if",
    "ill",
    "im",
    "in",
    "into",
    "is",
    "isnt",
    "it",
    "its",
    "itself",
    "ive",
    "just",
    "me",
    "more",
    "most",
    "my",
    "myself",
    "no",
    "nor",
    "not",
    "now",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "same",
    "she",
    "should",
    "shouldnt",
    "so",
    "some",
    "such",
    "than",
    "that",
    "thats",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "theyre",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "was",
    "wasnt",
    "we",
    "were",
    "werent",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "wont",
    "would",
    "wouldnt",
    "you",
    "your",
    "youre",
    "yours",
    "yourself",
    "yourselves",
    "also",
    "may",
    "might",
    "must",
    "shall",
    "us",
    "let",
];

pub(in crate::retrieval) const ANAPHORS: &[&str] = &[
    "it", "that", "they", "them", "he", "she", "him", "her", "there", "one", "this", "those",
    "these", "its", "their",
];

pub(in crate::retrieval) const MONTHS: [&str; 12] = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
];
pub(in crate::retrieval) const WEEKDAYS: [&str; 7] = [
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
];

pub(in crate::retrieval) fn stopwords() -> &'static DetHashSet<&'static str> {
    static S: OnceLock<DetHashSet<&'static str>> = OnceLock::new();
    S.get_or_init(|| STOPWORDS.iter().copied().collect())
}

pub(crate) fn is_closed_class_stopword(word: &str) -> bool {
    let low = word.trim().to_ascii_lowercase();
    stopwords().contains(low.as_str()) || STARTER_STOP.contains(&low.as_str())
}

/// Corpus frequency, not a word list.
pub(in crate::retrieval) fn corpus_frame(n_docs: usize, df: u32) -> bool {
    n_docs >= 32 && (df as usize) * 2 >= n_docs
}

// TOKENISATION + PROPER ENTITIES + DETERMINISTIC STEMMER

pub(in crate::retrieval) fn clean_contraction(raw_lower: &str) -> &str {
    let trimmed = raw_lower.trim_matches(|c: char| c == '\'' || c == '’');
    if let Some(stem_part) = trimmed
        .strip_suffix("'s")
        .or_else(|| trimmed.strip_suffix("’s"))
    {
        return stem_part;
    }
    if let Some(stem_part) = trimmed
        .strip_suffix("'ve")
        .or_else(|| trimmed.strip_suffix("’ve"))
    {
        return stem_part;
    }
    if let Some(stem_part) = trimmed
        .strip_suffix("'re")
        .or_else(|| trimmed.strip_suffix("’re"))
    {
        return stem_part;
    }
    if let Some(stem_part) = trimmed
        .strip_suffix("'ll")
        .or_else(|| trimmed.strip_suffix("’ll"))
    {
        return stem_part;
    }
    if let Some(stem_part) = trimmed
        .strip_suffix("'m")
        .or_else(|| trimmed.strip_suffix("’m"))
    {
        return stem_part;
    }
    if let Some(stem_part) = trimmed
        .strip_suffix("'d")
        .or_else(|| trimmed.strip_suffix("’d"))
    {
        return stem_part;
    }
    trimmed
}

pub(in crate::retrieval) fn collapse_thousands_commas(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    for (i, ch) in text.char_indices() {
        if ch == ','
            && i > 0
            && bytes[i - 1].is_ascii_digit()
            && i + 3 < bytes.len()
            && bytes[i + 1].is_ascii_digit()
            && bytes[i + 2].is_ascii_digit()
            && bytes[i + 3].is_ascii_digit()
            && (i + 4 == bytes.len() || !bytes[i + 4].is_ascii_digit())
        {
            continue;
        }
        out.push(ch);
    }
    out
}

/// Strip an ASCII `v` only when it introduces a dotted version (`v5.3.0` -> `5.3.0`, `(v2.1)` -> `(2.1)`).
pub(in crate::retrieval) fn strip_dotted_version_v(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut prev_non_alnum = true;
    for (i, ch) in text.char_indices() {
        if ch == 'v' && prev_non_alnum {
            let rest = &bytes[i + 1..];
            let mut j = 0;
            while j < rest.len() && rest[j].is_ascii_digit() {
                j += 1;
            }
            if j > 0 && j + 1 < rest.len() && rest[j] == b'.' && rest[j + 1].is_ascii_digit() {
                continue;
            }
        }
        out.push(ch);
        prev_non_alnum = !ch.is_alphanumeric();
    }
    out
}

pub(in crate::retrieval) fn emit_token(out: &mut Vec<String>, tok: &str) {
    out.push(tok.to_string());
}

pub(in crate::retrieval) fn raw_tokens(text: &str) -> Vec<String> {
    let lower = strip_dotted_version_v(&collapse_thousands_commas(&text.to_lowercase()));
    let mut out = Vec::new();
    for piece in lower.split(|c: char| !c.is_alphanumeric() && c != '\'' && c != '’') {
        if piece.is_empty() {
            continue;
        }
        let cleaned = clean_contraction(piece);
        if cleaned.contains('\'') || cleaned.contains('’') {
            if cleaned.ends_with("n't") || cleaned.ends_with("n’t") {
                let joined: String = cleaned.chars().filter(|&c| c != '\'' && c != '’').collect();
                if !joined.is_empty() {
                    emit_token(&mut out, &joined);
                }
            } else {
                for sub in cleaned.split(|c: char| c == '\'' || c == '’') {
                    if !sub.is_empty() {
                        emit_token(&mut out, sub);
                    }
                }
            }
        } else if !cleaned.is_empty() {
            emit_token(&mut out, cleaned);
        }
    }
    // Preserve compact single-digit ratio / meeting tokens (`1:1`, `2:1`, `3:2`) that would otherwise split into 1-char digits dropped by `is_content`.
    for ws in lower.split_whitespace() {
        let trimmed = ws.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != ':');
        let bytes = trimmed.as_bytes();
        if bytes.len() == 3
            && bytes[0].is_ascii_digit()
            && bytes[1] == b':'
            && bytes[2].is_ascii_digit()
        {
            emit_token(&mut out, trimmed);
        }
    }
    out
}

pub(in crate::retrieval) fn is_content(w: &str) -> bool {
    w.chars().count() > 1 && !stopwords().contains(w)
}

/// Extracts an inline `scope:<id>` or `[scope:<id>]` tag from text if present.
pub(in crate::retrieval) fn extract_inline_scope_tag(text: &str) -> Option<&str> {
    for raw in text.split_whitespace() {
        let trimmed = raw.trim_matches(|c: char| matches!(c, '[' | ']' | '(' | ')' | ',' | ';'));
        if let Some(rest) = trimmed.strip_prefix("scope:") {
            let clean = rest.trim_matches(|c: char| {
                !c.is_ascii_alphanumeric() && !matches!(c, '-' | '_' | '/' | '.')
            });
            if !clean.is_empty() {
                return Some(clean);
            }
        }
    }
    None
}

/// Structural & WordNet-computing-taxonomy detector for code/CLI/repo queries (`FP-68`).
/// Zero domain wordlists: relies strictly on repository scope, programming punctuation/identifier
/// morphology (`::`, `->`, `=>`, `--`, backticks, snake_case, CamelCase, file paths/extensions),
/// and Princeton WordNet 3.1's official computing synset hierarchy.
pub(in crate::retrieval) fn is_technical_code_query(q_text: &str, scope: &str) -> bool {
    if !scope.is_empty()
        && !scope.eq_ignore_ascii_case("user")
        && !scope.eq_ignore_ascii_case("default")
        && !scope.eq_ignore_ascii_case("global")
    {
        return true;
    }
    if q_text.contains("::")
        || q_text.contains("->")
        || q_text.contains("=>")
        || q_text.contains('`')
        || q_text.contains("()")
        || q_text.contains("[]")
    {
        return true;
    }
    if !extract_exact_technical_handles(q_text).is_empty() {
        return true;
    }
    for ws in q_text.split_whitespace() {
        if ws.starts_with("--")
            && ws.len() >= 4
            && ws.as_bytes().get(2).is_some_and(u8::is_ascii_alphabetic)
        {
            return true;
        }
        let clean =
            ws.trim_matches(|c: char| !c.is_ascii_alphanumeric() && !matches!(c, '_' | '.' | '/'));
        if clean.contains('_')
            && clean.split('_').filter(|p| !p.is_empty()).count() >= 2
            && clean.bytes().any(|b| b.is_ascii_alphabetic())
        {
            return true;
        }
        if let Some((stem_p, ext)) = clean.rsplit_once('.')
            && !stem_p.is_empty()
            && (1..=5).contains(&ext.len())
            && ext.bytes().all(|b| b.is_ascii_lowercase())
            && matches!(
                ext,
                "rs" | "ts"
                    | "tsx"
                    | "js"
                    | "jsx"
                    | "py"
                    | "go"
                    | "java"
                    | "toml"
                    | "json"
                    | "yaml"
                    | "yml"
                    | "cpp"
                    | "cc"
                    | "c"
                    | "h"
                    | "hpp"
                    | "sql"
                    | "sh"
                    | "lock"
            )
        {
            return true;
        }
        let alpha_only = ws.trim_matches(|c: char| !c.is_ascii_alphanumeric());
        if alpha_only.len() >= 4 && !camel_case_parts(alpha_only).is_empty() {
            return true;
        }
    }
    for w in raw_tokens(q_text) {
        if is_content(&w) && crate::wordnet::is_computing_lexicon_term(&w) {
            return true;
        }
    }
    false
}
