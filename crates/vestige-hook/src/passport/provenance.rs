use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::push_len_prefixed;
use super::verify::SubagentPassport;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChildTrailEdge {
    pub passport_id: String,
    pub from_injected_handle: String,
    pub produced_handle: String,
    pub edge_hash: String,
}

pub fn fold_child_trail(
    passport: &SubagentPassport,
    produced_handles: &[String],
) -> Vec<ChildTrailEdge> {
    let mut edges = Vec::new();
    for src in &passport.injected_handles {
        for dst in produced_handles {
            let mut buf = Vec::new();
            for s in [passport.passport_id.as_str(), src.as_str(), dst.as_str()] {
                push_len_prefixed(&mut buf, s);
            }
            let mut h = blake3::Hasher::new();
            h.update(b"vestige.child_trail_edge.v1\0");
            h.update(&buf);
            edges.push(ChildTrailEdge {
                passport_id: passport.passport_id.clone(),
                from_injected_handle: src.clone(),
                produced_handle: dst.clone(),
                edge_hash: h.finalize().to_hex().to_string(),
            });
        }
    }
    edges
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum VoiceRole {
    Owner,
    Agent,
    TaintedSession,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceRecord {
    pub memory_id: String,
    pub actor_id: String,
    pub voice: VoiceRole,
    pub corroborating_actors: BTreeSet<String>,
}

impl ProvenanceRecord {
    pub fn new(
        memory_id: impl Into<String>,
        actor_id: impl Into<String>,
        voice: VoiceRole,
    ) -> Self {
        let aid = actor_id.into();
        let mut corroborating_actors = BTreeSet::new();
        if voice != VoiceRole::TaintedSession {
            corroborating_actors.insert(aid.clone());
        }
        Self {
            memory_id: memory_id.into(),
            actor_id: aid,
            voice,
            corroborating_actors,
        }
    }

    pub fn reinforce(&mut self, reinforcing_actor: &str, voice: VoiceRole) -> bool {
        voice != VoiceRole::TaintedSession
            && reinforcing_actor != self.actor_id
            && self
                .corroborating_actors
                .insert(reinforcing_actor.to_string())
    }
}

pub fn verify_supersession(
    existing: &ProvenanceRecord,
    challenger_voice: VoiceRole,
    owner_approved: bool,
) -> Result<(), &'static str> {
    if challenger_voice == VoiceRole::TaintedSession {
        return Err("TaintedSessionCannotSupersede");
    }
    if existing.voice == VoiceRole::Owner && challenger_voice != VoiceRole::Owner && !owner_approved
    {
        return Err("AgentCannotSupersedeOwnerWithoutApproval");
    }
    Ok(())
}

pub fn verify_completion_claim(
    claim_text: &str,
    execution_receipt_hash: Option<&[u8; 32]>,
) -> Result<bool, &'static str> {
    let low = claim_text.to_ascii_lowercase();
    let claims_done = low.split(|c: char| !c.is_ascii_alphabetic()).any(|w| {
        matches!(
            w,
            "completed" | "fixed" | "deployed" | "merged" | "executed" | "resolved"
        )
    });
    if claims_done && execution_receipt_hash.is_none() {
        return Err("ForgedReasoningMissingExecutionReceipt");
    }
    Ok(claims_done)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaleAnchorAlert {
    pub decision_id: String,
    pub file_path: String,
    pub pinned_blake3: [u8; 32],
    pub observed_blake3: [u8; 32],
}

#[derive(Debug, Default, Clone)]
pub struct AnchorWatchRegistry {
    watches: BTreeMap<String, Vec<(String, [u8; 32])>>,
}

impl AnchorWatchRegistry {
    pub fn watch(
        &mut self,
        decision_id: impl Into<String>,
        file_path: impl Into<String>,
        content: &[u8],
    ) {
        self.watches
            .entry(file_path.into().replace('\\', "/"))
            .or_default()
            .push((decision_id.into(), *blake3::hash(content).as_bytes()));
    }

    pub fn on_file_changed(&self, file_path: &str, new_content: &[u8]) -> Vec<StaleAnchorAlert> {
        let norm = file_path.replace('\\', "/");
        let observed = *blake3::hash(new_content).as_bytes();
        self.watches.get(&norm).map_or_default(|entries| {
            entries
                .iter()
                .filter(|(_, pinned)| *pinned != observed)
                .map(|(decision_id, pinned)| StaleAnchorAlert {
                    decision_id: decision_id.clone(),
                    file_path: norm.clone(),
                    pinned_blake3: *pinned,
                    observed_blake3: observed,
                })
                .collect()
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GuardVerdictKind {
    Allow,
    Contradicted,
    Unproven,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuardVerdict {
    pub verdict: GuardVerdictKind,
    pub cited_memories: Vec<String>,
    pub receipt_blake3: String,
}

pub fn check_claim_against_memories(
    claim: &str,
    active_facts: &[(String, String)],
    forbid_phrases: &[(String, String)],
) -> GuardVerdict {
    let low = claim.to_ascii_lowercase();
    let hits = |pairs: &[(String, String)]| -> Vec<String> {
        pairs
            .iter()
            .filter(|(_, pat)| !pat.is_empty() && low.contains(&pat.to_ascii_lowercase()))
            .map(|(id, _)| id.clone())
            .collect()
    };
    let contradicted = hits(forbid_phrases);
    let (verdict, cited) = if contradicted.is_empty() {
        let supporting = hits(active_facts);
        if supporting.is_empty() {
            (GuardVerdictKind::Unproven, Vec::new())
        } else {
            (GuardVerdictKind::Allow, supporting)
        }
    } else {
        (GuardVerdictKind::Contradicted, contradicted)
    };
    let mut transcript = Vec::new();
    push_len_prefixed(&mut transcript, claim);
    push_len_prefixed(&mut transcript, &format!("{verdict:?}"));
    let count = u32::try_from(cited.len()).unwrap_or(u32::MAX);
    transcript.extend_from_slice(&count.to_le_bytes());
    for c in &cited {
        push_len_prefixed(&mut transcript, c);
    }
    let mut h = blake3::Hasher::new();
    h.update(b"vestige.guard_verdict.v1\0");
    h.update(&transcript);
    GuardVerdict {
        verdict,
        cited_memories: cited,
        receipt_blake3: h.finalize().to_hex().to_string(),
    }
}
