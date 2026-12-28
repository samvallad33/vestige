use super::HashSet;

/// True when `tok` has an identifier shape usable as a causal join key.
pub fn is_identifier_shaped(tok: &str) -> bool {
    identifier_tier(tok).is_some()
}

/// Structural specificity tier for shared-entity evidence weighting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentifierTier {
    Path,
    Code,
    Version,
    Word,
}

impl IdentifierTier {
    pub const fn weight(self) -> f64 {
        match self {
            Self::Path => 1.0,
            Self::Code => 0.9,
            Self::Version => 0.6,
            Self::Word => 0.3,
        }
    }
}

pub(in crate::advanced) fn is_version_token(tok: &str) -> bool {
    let segs: Vec<&str> = tok.split('.').collect();
    (2..=3).contains(&segs.len())
        && segs
            .iter()
            .all(|g| !g.is_empty() && g.len() <= 3 && g.chars().all(|c| c.is_ascii_digit()))
}

pub(super) fn is_camel_token(tok: &str) -> bool {
    tok.chars().all(|c| c.is_ascii_alphabetic())
        && tok.chars().any(|c| c.is_ascii_lowercase())
        && tok.chars().any(|c| c.is_ascii_uppercase())
        && tok
            .chars()
            .zip(tok.chars().skip(1))
            .any(|(a, b)| a.is_ascii_lowercase() && b.is_ascii_uppercase())
}

pub(super) fn camel_to_snake(tok: &str) -> String {
    let mut out = String::with_capacity(tok.len() + 4);
    for (i, c) in tok.chars().enumerate() {
        if c.is_ascii_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}

pub fn identifier_tier(tok: &str) -> Option<IdentifierTier> {
    if tok.len() < 3 {
        return None;
    }
    if !tok.contains('/') && is_version_token(tok) {
        return Some(IdentifierTier::Version);
    }
    if tok.contains('/') || tok.contains('.') {
        let segs: Vec<&str> = tok.split(['/', '.']).filter(|x| !x.is_empty()).collect();
        return (segs.len() >= 2
            && segs.iter().any(|x| x.len() >= 3)
            && tok.chars().any(|c| c.is_ascii_alphabetic()))
        .then_some(IdentifierTier::Path);
    }
    let is_env = tok.contains('_')
        && tok
            .chars()
            .all(|c| c.is_ascii_uppercase() || c == '_' || c.is_ascii_digit())
        && tok.chars().any(|c| c.is_ascii_uppercase());
    let is_snake = tok.contains('_')
        && tok
            .chars()
            .all(|c| c.is_ascii_lowercase() || c == '_' || c.is_ascii_digit())
        && tok.chars().any(|c| c.is_ascii_lowercase());
    if is_env || is_snake || is_camel_token(tok) {
        return Some(IdentifierTier::Code);
    }
    (tok.chars().all(|c| c.is_ascii_alphabetic())
        && tok.len() >= 4
        && !crate::retrieval::is_closed_class_stopword(tok))
    .then_some(IdentifierTier::Word)
}

/// Tier of an already-normalized (lowercased, snake) entity string.
pub fn normalized_tier(entity: &str) -> IdentifierTier {
    if entity.contains('/') {
        IdentifierTier::Path
    } else if is_version_token(entity) {
        IdentifierTier::Version
    } else if entity.contains('.') {
        IdentifierTier::Path
    } else if entity.contains('_') {
        IdentifierTier::Code
    } else {
        IdentifierTier::Word
    }
}

pub(super) fn normalize_entity_token(tok: &str) -> Option<String> {
    is_identifier_shaped(tok).then(|| {
        if is_camel_token(tok) {
            camel_to_snake(tok)
        } else {
            tok.to_lowercase()
        }
    })
}

pub fn extract_entities(content: &str, tags: &[String]) -> Vec<String> {
    let mut set: HashSet<String> = tags
        .iter()
        .filter_map(|t| normalize_entity_token(t.trim()))
        .collect();
    for raw in content.split(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '.' | '/' | '-')))
    {
        if let Some(norm) = normalize_entity_token(raw.trim_matches(['.', '/', '-'])) {
            set.insert(norm);
        }
    }
    set.into_iter().collect()
}

/// True if `tags` carries an explicit `failure` or `failure:<detail>` label.
pub fn looks_like_failure(_content: &str, tags: &[String]) -> bool {
    tags.iter().any(|t| {
        let t = t.trim();
        t.eq_ignore_ascii_case("failure")
            || t.get(..8)
                .is_some_and(|p| p.eq_ignore_ascii_case("failure:"))
    })
}
