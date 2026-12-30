use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::keys::try_is_passport_revoked;
use super::push_len_prefixed;

fn tool_leaf_lower(raw: &str) -> String {
    let low = raw.trim().to_ascii_lowercase();
    let leaf = low
        .strip_prefix("mcp__")
        .map_or(&*low, |r| r.split_once("__").map_or(r, |(_, t)| t));
    leaf.replace('-', "_")
}

fn is_non_filesystem_memory_tool(leaf: &str) -> bool {
    let clean = leaf
        .strip_prefix("vestige:")
        .or_else(|| leaf.strip_prefix("vestige."))
        .unwrap_or(leaf);
    matches!(
        clean,
        "recall"
            | "smart_recall"
            | "remember"
            | "causal_walk"
            | "prove"
            | "session"
            | "precedent"
            | "curate"
    )
}

fn lowercase_drive_prefix(s: &mut str) {
    if s.as_bytes().get(1) == Some(&b':')
        && let Some(first) = s.get_mut(..1)
    {
        first.make_ascii_lowercase();
    }
}

fn fold_lexical_components(path: &Path) -> Option<PathBuf> {
    let mut prefix: Option<String> = None;
    let mut has_root = false;
    let mut stack: Vec<String> = Vec::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(pref) => {
                let raw_p = pref.as_os_str().to_string_lossy().replace('\\', "/");
                let mut s = raw_p.strip_prefix("//?/").unwrap_or(&raw_p).to_string();
                lowercase_drive_prefix(&mut s);
                prefix = Some(s);
            }
            Component::RootDir => has_root = true,
            Component::CurDir => {}
            Component::ParentDir => {
                stack.pop()?;
            }
            Component::Normal(seg) => stack.push(seg.to_string_lossy().into_owned()),
        }
    }
    let mut out = if let Some(p) = prefix {
        if has_root {
            PathBuf::from(format!("{p}/"))
        } else {
            PathBuf::from(p)
        }
    } else if has_root {
        PathBuf::from("/")
    } else {
        PathBuf::new()
    };
    for part in stack {
        out.push(part);
    }
    Some(out)
}

fn format_canonical_path(resolved: &Path) -> Option<String> {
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
            Component::ParentDir => {
                clean_parts.pop()?;
            }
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

/// Joins `cwd` BEFORE lexical `..` folding (supporting monorepo `../shared/schema.ts`),
/// then canonicalizes the deepest existing ancestor identically across prefixes and targets
/// (supporting `/private/var/folders`, git worktrees, and pnpm symlinks while catching symlink escapes).
fn resolve_symlink_aware_path(raw: &str, cwd: Option<&Path>) -> Option<String> {
    let norm_raw = raw.trim().replace('\\', "/");
    if norm_raw.is_empty() {
        return None;
    }
    let candidate = Path::new(&norm_raw);
    let joined: PathBuf = if candidate.is_absolute() || norm_raw.as_bytes().get(1) == Some(&b':') {
        candidate.to_path_buf()
    } else if let Some(base) = cwd {
        let canon_base = match fs::canonicalize(base) {
            Ok(c) => c,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => base.to_path_buf(),
            Err(_) => {
                return None;
            }
        };
        canon_base.join(candidate)
    } else {
        candidate.to_path_buf()
    };

    let folded = fold_lexical_components(&joined)?;
    let mut probe: &Path = &folded;
    let mut tail_rev: Vec<String> = Vec::new();
    let resolved = loop {
        match fs::canonicalize(probe) {
            Ok(mut full) => {
                for seg in tail_rev.iter().rev() {
                    full.push(seg);
                }
                break full;
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                match (probe.file_name(), probe.parent()) {
                    (Some(name), Some(parent)) if parent != probe => {
                        tail_rev.push(name.to_string_lossy().into_owned());
                        probe = parent;
                    }
                    _ => break folded.clone(),
                }
            }
            Err(_) => {
                return None;
            }
        }
    };

    let refolded = fold_lexical_components(&resolved)?;
    format_canonical_path(&refolded)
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
        match serde_json::to_vec(self) {
            Ok(bytes) => bytes,
            Err(err) => format!("canonical-err:{err}").into_bytes(),
        }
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

    pub fn verify_with_revocation(
        &self,
        data_dir: &Path,
        root_secret: &[u8; 32],
        ctx: &CapabilityContext,
        cwd: Option<&Path>,
        extra_paths: &[String],
    ) -> Result<(), &'static str> {
        match try_is_passport_revoked(data_dir, &self.passport_id) {
            Ok(true) => return Err("PassportRevoked"),
            Ok(false) => {}
            Err(_) => return Err("PassportRevocationLedgerError"),
        }
        self.verify_in_cwd(root_secret, ctx, cwd, extra_paths)
    }

    pub fn encode_token(&self) -> String {
        let Ok(bytes) = serde_json::to_vec(self) else {
            return String::new();
        };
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
                    let mut norm_prefixes: Vec<String> = Vec::with_capacity(prefixes.len());
                    for p in prefixes {
                        let Some(resolved) = resolve_symlink_aware_path(p, cwd) else {
                            return Err("PathDeniedByCaveat");
                        };
                        norm_prefixes.push(resolved);
                    }
                    if norm_prefixes.is_empty() {
                        return Err("PathDeniedByCaveat");
                    }
                    let is_allowed_norm = |norm_cmp: &str| -> bool {
                        norm_prefixes.iter().any(|p| {
                            if p == "/" {
                                norm_cmp.starts_with('/')
                            } else {
                                !p.is_empty()
                                    && (norm_cmp == *p || norm_cmp.starts_with(&format!("{p}/")))
                            }
                        })
                    };

                    let all_paths: Vec<&str> = ctx
                        .target_path
                        .as_deref()
                        .into_iter()
                        .chain(extra_paths.iter().map(String::as_str))
                        .filter(|p| !p.trim().is_empty())
                        .collect();
                    if all_paths.is_empty() {
                        if is_non_filesystem_memory_tool(&ctx_leaf) {
                            continue;
                        }
                        let Some(cwd_path) = cwd else {
                            return Err("PathDeniedByCaveat");
                        };
                        let Some(norm_cwd) =
                            resolve_symlink_aware_path(&cwd_path.to_string_lossy(), None)
                        else {
                            return Err("PathDeniedByCaveat");
                        };
                        if !is_allowed_norm(&norm_cwd) {
                            return Err("PathDeniedByCaveat");
                        }
                        continue;
                    }
                    for raw_target in all_paths {
                        let Some(norm_cmp) = resolve_symlink_aware_path(raw_target, cwd) else {
                            return Err("PathDeniedByCaveat");
                        };
                        if !is_allowed_norm(&norm_cmp) {
                            return Err("PathDeniedByCaveat");
                        }
                    }
                }
                Caveat::AllowNamespacePrefix(ns_prefix) => {
                    let Some(ns) = ctx.p2p_namespace.as_deref().filter(|s| !s.is_empty()) else {
                        return Err("NamespaceDeniedByCaveat");
                    };
                    if !ns.starts_with(ns_prefix) {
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
