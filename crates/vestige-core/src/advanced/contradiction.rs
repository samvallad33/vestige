//! Shared symmetric contradiction detection for write and retrieval paths.

use std::collections::HashSet;

/// How the caller established that two texts refer to the same subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubjectIdentity {
    /// Subject identity must be inferred from shared substantive vocabulary.
    FromTextOverlap,
    /// Caller has already established shared subject identity upstream.
    AlreadyEstablished,
}

impl SubjectIdentity {
    fn min_shared_words(self) -> usize {
        match self {
            Self::FromTextOverlap => 4,
            Self::AlreadyEstablished => 0,
        }
    }
}

fn substantive_words(lowered: &str) -> HashSet<&str> {
    lowered.split_whitespace().filter(|w| w.len() > 3).collect()
}

fn divergence_tokens(lowered: &str) -> HashSet<String> {
    lowered
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
        .filter(|w| !w.is_empty() && (w.len() > 3 || w.chars().any(|c| c.is_ascii_digit())))
        .collect()
}

/// Symmetric divergence check distinguishing same-slot conflict from elaboration.
pub fn appears_contradictory(a: &str, b: &str, identity: SubjectIdentity) -> bool {
    let a_lower = a.to_lowercase();
    let b_lower = b.to_lowercase();

    let a_words = substantive_words(&a_lower);
    let b_words = substantive_words(&b_lower);
    if a_words.intersection(&b_words).count() < identity.min_shared_words() {
        return false;
    }

    let a_tokens = divergence_tokens(&a_lower);
    let b_tokens = divergence_tokens(&b_lower);
    let shared = a_tokens.intersection(&b_tokens).count();
    let union = a_tokens.union(&b_tokens).count();
    if union == 0 {
        return false;
    }
    let overlap = f32::from(u16::try_from(shared).unwrap_or(u16::MAX))
        / f32::from(u16::try_from(union).unwrap_or(u16::MAX));
    let a_only = a_tokens.difference(&b_tokens).count();
    let b_only = b_tokens.difference(&a_tokens).count();
    overlap >= 0.6 && a_only > 0 && b_only > 0 && (a_only + b_only) <= shared
}
