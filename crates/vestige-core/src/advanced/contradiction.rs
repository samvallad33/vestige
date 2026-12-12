//! Shared contradiction detection for the write path and the retrieval path.
//!
//! This module exists because the two paths had *separate* implementations of
//! the same concept and they drifted. The retrieval side (`cross_reference`)
//! grew negation symmetry, antonym pairs and a divergence test; the write side
//! (`prediction_error`) kept a single directional negation scan. The result was
//! that `smart_ingest` could not see a correction that retrieval could see
//! perfectly well — and the write path is the one that decides whether the
//! dissenting memory is *stored at all*. Retrieval-side protection cannot
//! protect a memory that was destroyed one stage earlier.
//!
//! There is now one implementation. The only legitimate difference between the
//! two call sites is how each establishes that the two texts are *about the
//! same subject*, which [`SubjectIdentity`] names explicitly.

/// How the caller has established that two texts are about the same subject.
///
/// This is the *only* thing that legitimately differs between the write path
/// and the retrieval path, so it is a parameter rather than a second copy of
/// the detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubjectIdentity {
    /// Nothing is known beyond the text itself, so subject identity must be
    /// inferred from shared substantive vocabulary. Used at retrieval time,
    /// where a pair is drawn from thousands of unrelated memories and a false
    /// positive is expensive.
    FromTextOverlap,
    /// The caller has already proven the two texts are about the same subject
    /// by other means — at write time the candidate arrives from an embedding
    /// similarity gate, so requiring lexical overlap *as well* would discard
    /// exactly the corrections that are short and reworded.
    AlreadyEstablished,
}

impl SubjectIdentity {
    /// Shared substantive words required before any shape is considered.
    fn min_shared_words(self) -> usize {
        match self {
            Self::FromTextOverlap => 4,
            Self::AlreadyEstablished => 0,
        }
    }
}

fn substantive_words(lowered: &str) -> std::collections::HashSet<&str> {
    lowered.split_whitespace().filter(|w| w.len() > 3).collect()
}

/// Tokens used for the divergence test.
///
/// Unlike [`substantive_words`], short tokens containing a digit are kept. A
/// version conflict ("PostgreSQL 14" against "PostgreSQL 16") puts the entire
/// discriminating signal in a two-character token, so a length filter alone
/// makes the two texts look identical and the conflict invisible.
fn divergence_tokens(lowered: &str) -> std::collections::HashSet<String> {
    lowered
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
        .filter(|w| w.len() > 3 || w.chars().any(|c| c.is_ascii_digit()))
        .filter(|w| !w.is_empty())
        .collect()
}

/// Do these two texts appear to assert incompatible things?
///
/// Symmetric in `a` and `b`: a correction is a correction regardless of which
/// side arrived first. The write path previously tested only "is the NEW text
/// the negative one", so ingesting "Always use X" over a stored "Never use X"
/// was read as agreement and *strengthened the claim being corrected*.
pub fn appears_contradictory(a: &str, b: &str, identity: SubjectIdentity) -> bool {
    let a_lower = a.to_lowercase();
    let b_lower = b.to_lowercase();

    let a_words = substantive_words(&a_lower);
    let b_words = substantive_words(&b_lower);
    let shared_words = a_words.intersection(&b_words).count();

    if shared_words < identity.min_shared_words() {
        return false;
    }

    // Mutually exclusive VALUES for the same attribute. The signal is token
    // divergence of the two texts, not an antonym or negation list.
    // real-world contradiction, which neither test above can see. "Priya holds
    // a Bachelor degree" against "Priya holds a Master of Science degree"
    // contains no negation and no antonym, yet both cannot be true.
    //
    // The distinguishing signal is DIVERGENCE versus ELABORATION. If the texts
    // overlap heavily but NEITHER's vocabulary is a subset of the other's, they
    // are asserting different things in the same slot. If one IS a subset, it
    // is an elaboration ("works in Leeds" versus "works in Leeds and London")
    // and must not be flagged.
    let a_tokens = divergence_tokens(&a_lower);
    let b_tokens = divergence_tokens(&b_lower);
    let shared = a_tokens.intersection(&b_tokens).count();
    let union = a_tokens.union(&b_tokens).count();
    let shared_u16 = u16::try_from(shared).unwrap_or(u16::MAX);
    let union_u16 = u16::try_from(union).unwrap_or(u16::MAX);
    let overlap = if union == 0 {
        0.0
    } else {
        f32::from(shared_u16) / f32::from(union_u16)
    };
    {
        let a_only = a_tokens.difference(&b_tokens).count();
        let b_only = b_tokens.difference(&a_tokens).count();
        // Both sides distinctive => divergence, not elaboration.
        let diverges = a_only > 0 && b_only > 0;
        // Keep the divergence small relative to the shared core: two memories
        // that merely touch the same topic diverge in many terms, whereas a
        // same-attribute conflict differs in only a few.
        let small_divergence = (a_only + b_only) <= shared;
        if overlap >= 0.6 && diverges && small_divergence {
            return true;
        }
    }

    false
}
