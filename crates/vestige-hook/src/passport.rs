//! Offline-attenuable HMAC-BLAKE3 Subagent Passports, actor provenance,
//! anchor staleness watch, and claim verification.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

pub const PASSPORT_ENV_VAR: &str = "VESTIGE_PASSPORT";

pub fn derive_store_passport_secret(data_dir: &Path) -> [u8; 32] {
    let canonical = std::fs::canonicalize(data_dir).unwrap_or_else(|_| data_dir.to_path_buf());
    let mut h = blake3::Hasher::new();
    h.update(b"vestige-subagent-passport-root-v1:");
    h.update(canonical.to_string_lossy().as_bytes());
    if let Ok(bytes) = std::fs::read(canonical.join("actor.key"))
        .or_else(|_| std::fs::read(canonical.join("receipt-signing.key")))
    {
        h.update(&bytes);
    }
    *h.finalize().as_bytes()
}

fn tool_leaf_lower(raw: &str) -> String {
    let low = raw.trim().to_ascii_lowercase();
    let leaf = low
        .strip_prefix("mcp__")
        .map_or(&*low, |r| r.split_once("__").map_or(r, |(_, t)| t));
    leaf.replace('-', "_")
}

fn lowercase_drive_prefix(s: &mut str) {
    if s.as_bytes().get(1) == Some(&b':')
        && let Some(first) = s.get_mut(..1)
    {
        first.make_ascii_lowercase();
    }
}

fn resolve_symlink_aware_path(raw: &str, cwd: Option<&Path>) -> Option<String> {
    let norm_raw = raw.trim().replace('\\', "/");
    if norm_raw.is_empty() || norm_raw.split('/').any(|seg| seg == "..") {
        return None;
    }
    let candidate = Path::new(&norm_raw);
    let joined: PathBuf = if candidate.is_absolute() || norm_raw.as_bytes().get(1) == Some(&b':') {
        candidate.to_path_buf()
    } else {
        cwd.map_or_else(|| candidate.to_path_buf(), |base| base.join(candidate))
    };

    let mut probe: &Path = &joined;
    let mut tail_rev: Vec<String> = Vec::new();
    let resolved = loop {
        if let Ok(mut full) = std::fs::canonicalize(probe) {
            for seg in tail_rev.iter().rev() {
                full.push(seg);
            }
            break full;
        }
        match (probe.file_name(), probe.parent()) {
            (Some(name), Some(parent)) if parent != probe => {
                tail_rev.push(name.to_string_lossy().into_owned());
                probe = parent;
            }
            _ => break joined.clone(),
        }
    };

    let mut clean_parts: Vec<String> = Vec::new();
    let mut has_root = false;
    for comp in resolved.components() {
        match comp {
            Component::Prefix(pref) => {
                let raw_p = pref.as_os_str().to_string_lossy().replace('\\', "/");
                let mut s = raw_p.strip_prefix("//?/").unwrap_or(&raw_p).to_string();
                lowercase_drive_prefix(&mut s);
                clean_parts.push(s);
            }
            Component::RootDir => has_root = true,
            Component::CurDir => {}
            Component::ParentDir => return None,
            Component::Normal(seg) => clean_parts.push(seg.to_string_lossy().into_owned()),
        }
    }
    let mut out = if has_root && clean_parts.first().is_none_or(|p| !p.ends_with(':')) {
        format!("/{}", clean_parts.join("/"))
    } else {
        clean_parts.join("/")
    };
    lowercase_drive_prefix(&mut out);
    Some(out)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Caveat {
    AllowTools(BTreeSet<String>),
    AllowPathPrefixes(BTreeSet<String>),
    AllowNamespacePrefix(String),
    ExpiresAtMs(u64),
    ReadOnly,
}

impl Caveat {
    fn canonical_bytes(&self) -> Vec<u8> {
        serde_json::to_vec(self).unwrap_or_default()
    }
}

#[derive(Debug, Clone)]
pub struct CapabilityContext {
    pub tool_name: String,
    pub target_path: Option<String>,
    pub p2p_namespace: Option<String>,
    pub now_ms: u64,
    pub is_mutation: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubagentPassport {
    pub passport_id: String,
    pub parent_session_id: String,
    pub child_agent_id: String,
    pub injected_handles: Vec<String>,
    pub caveats: Vec<Caveat>,
    pub signature_tag: [u8; 32],
}

fn keyed_chain_step(key: &[u8; 32], msg: &[u8]) -> [u8; 32] {
    *blake3::keyed_hash(key, msg).as_bytes()
}

fn push_len_prefixed(buf: &mut Vec<u8>, field: &str) {
    let len = u32::try_from(field.len()).unwrap_or(u32::MAX);
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(field.as_bytes());
}

fn passport_header_bytes(
    passport_id: &str,
    parent_session_id: &str,
    child_agent_id: &str,
    injected_handles: &[String],
) -> Vec<u8> {
    let mut header = Vec::new();
    for f in [passport_id, parent_session_id, child_agent_id] {
        push_len_prefixed(&mut header, f);
    }
    let count = u32::try_from(injected_handles.len()).unwrap_or(u32::MAX);
    header.extend_from_slice(&count.to_le_bytes());
    for h in injected_handles {
        push_len_prefixed(&mut header, h);
    }
    header
}

impl SubagentPassport {
    pub fn issue(
        root_secret: &[u8; 32],
        passport_id: impl Into<String>,
        parent_session_id: impl Into<String>,
        child_agent_id: impl Into<String>,
        injected_handles: Vec<String>,
    ) -> Self {
        let (passport_id, parent_session_id, child_agent_id) = (
            passport_id.into(),
            parent_session_id.into(),
            child_agent_id.into(),
        );
        let header = passport_header_bytes(
            &passport_id,
            &parent_session_id,
            &child_agent_id,
            &injected_handles,
        );
        Self {
            passport_id,
            parent_session_id,
            child_agent_id,
            injected_handles,
            caveats: Vec::new(),
            signature_tag: keyed_chain_step(root_secret, &header),
        }
    }

    #[must_use]
    pub fn attenuate(&self, caveat: Caveat) -> Self {
        let mut next = self.clone();
        next.signature_tag = keyed_chain_step(&self.signature_tag, &caveat.canonical_bytes());
        next.caveats.push(caveat);
        next
    }

    pub fn verify(
        &self,
        root_secret: &[u8; 32],
        ctx: &CapabilityContext,
    ) -> Result<(), &'static str> {
        self.verify_in_cwd(root_secret, ctx, None, &[])
    }

    pub fn encode_token(&self) -> String {
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        let mut out = String::with_capacity(4 + bytes.len() * 2);
        out.push_str("vp1:");
        for b in bytes {
            let _ = write!(out, "{b:02x}");
        }
        out
    }

    pub fn decode_token(raw: &str) -> Result<Self, &'static str> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("EmptyPassportToken");
        }
        if let Some(hex_body) = trimmed.strip_prefix("vp1:") {
            let (pairs, rem) = hex_body.as_bytes().as_chunks::<2>();
            if pairs.is_empty() || !rem.is_empty() {
                return Err("MalformedPassportToken");
            }
            let nibble = |c: u8| match c {
                b'0'..=b'9' => Some(c - b'0'),
                b'a'..=b'f' => Some(c - b'a' + 10),
                b'A'..=b'F' => Some(c - b'A' + 10),
                _ => None,
            };
            let mut bytes = Vec::with_capacity(pairs.len());
            for &[hi, lo] in pairs {
                let (Some(h), Some(l)) = (nibble(hi), nibble(lo)) else {
                    return Err("MalformedPassportToken");
                };
                bytes.push((h << 4) | l);
            }
            serde_json::from_slice(&bytes).map_err(|_| "MalformedPassportToken")
        } else {
            serde_json::from_str(trimmed).map_err(|_| "MalformedPassportToken")
        }
    }

    pub fn verify_in_cwd(
        &self,
        root_secret: &[u8; 32],
        ctx: &CapabilityContext,
        cwd: Option<&Path>,
        extra_paths: &[String],
    ) -> Result<(), &'static str> {
        let header = passport_header_bytes(
            &self.passport_id,
            &self.parent_session_id,
            &self.child_agent_id,
            &self.injected_handles,
        );
        let tag = self
            .caveats
            .iter()
            .fold(keyed_chain_step(root_secret, &header), |acc, cav| {
                keyed_chain_step(&acc, &cav.canonical_bytes())
            });
        if blake3::Hash::from(tag) != blake3::Hash::from(self.signature_tag) {
            return Err("PassportSignatureMismatch");
        }
        self.verify_caveats_with_paths(ctx, cwd, extra_paths)
    }

    fn verify_caveats_with_paths(
        &self,
        ctx: &CapabilityContext,
        cwd: Option<&Path>,
        extra_paths: &[String],
    ) -> Result<(), &'static str> {
        let ctx_leaf = tool_leaf_lower(&ctx.tool_name);
        for cav in &self.caveats {
            match cav {
                Caveat::AllowTools(allowed) => {
                    if !allowed.contains(&ctx.tool_name)
                        && !allowed.iter().any(|a| tool_leaf_lower(a) == ctx_leaf)
                    {
                        return Err("ToolDeniedByCaveat");
                    }
                }
                Caveat::AllowPathPrefixes(prefixes) => {
                    let all_paths: Vec<&str> = ctx
                        .target_path
                        .as_deref()
                        .into_iter()
                        .chain(extra_paths.iter().map(String::as_str))
                        .filter(|p| !p.trim().is_empty())
                        .collect();
                    if all_paths.is_empty() {
                        return Err("PathDeniedByCaveat");
                    }
                    let norm_prefixes: Vec<String> = prefixes
                        .iter()
                        .filter_map(|p| resolve_symlink_aware_path(p, cwd))
                        .collect();
                    for raw_target in all_paths {
                        let Some(norm_cmp) = resolve_symlink_aware_path(raw_target, cwd) else {
                            return Err("PathDeniedByCaveat");
                        };
                        let allowed = norm_prefixes.iter().any(|p| {
                            if p == "/" {
                                norm_cmp.starts_with('/')
                            } else {
                                !p.is_empty()
                                    && (norm_cmp == *p || norm_cmp.starts_with(&format!("{p}/")))
                            }
                        });
                        if !allowed {
                            return Err("PathDeniedByCaveat");
                        }
                    }
                }
                Caveat::AllowNamespacePrefix(ns_prefix) => {
                    if ctx
                        .p2p_namespace
                        .as_ref()
                        .is_some_and(|ns| !ns.starts_with(ns_prefix))
                    {
                        return Err("NamespaceDeniedByCaveat");
                    }
                }
                Caveat::ExpiresAtMs(exp) if ctx.now_ms > *exp => return Err("PassportExpired"),
                Caveat::ReadOnly if ctx.is_mutation => {
                    return Err("MutationDeniedByReadOnlyCaveat");
                }
                Caveat::ExpiresAtMs(_) | Caveat::ReadOnly => {}
            }
        }
        Ok(())
    }
}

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
    let claims_done = [
        "completed",
        "fixed",
        "deployed",
        "merged",
        "executed",
        "resolved",
    ]
    .iter()
    .any(|kw| low.contains(kw));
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
