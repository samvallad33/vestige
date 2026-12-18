//! Offline-attenuable HMAC-BLAKE3 Subagent Passports, CSPRNG store key provisioning,
//! linearizable live revocation ledger, actor provenance, anchor staleness watch, and claim verification.

use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
#[cfg(unix)]
use std::io::Read;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const PASSPORT_ENV_VAR: &str = "VESTIGE_PASSPORT";

fn generate_os_csprng_32() -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"vestige-csprng-seed-v2:");
    #[cfg(unix)]
    {
        let mut urandom_buf = [0_u8; 32];
        if let Ok(mut f) = File::open("/dev/urandom")
            && f.read_exact(&mut urandom_buf).is_ok()
        {
            h.update(&urandom_buf);
        }
    }
    // Mix 512 bits of OS-CSPRNG-seeded stdlib SipHash keys (BCryptGenRandom / arc4random / getrandom).
    for idx in 0_u64..8 {
        let rs = RandomState::new();
        let mut sh = rs.build_hasher();
        sh.write_u64(idx ^ u64::from(std::process::id()));
        h.update(&sh.finish().to_le_bytes());
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0_u128, |d| d.as_nanos());
    h.update(&nanos.to_le_bytes());
    *h.finalize().as_bytes()
}

fn ephemeral_fallback_secret() -> [u8; 32] {
    static EPHEMERAL: OnceLock<[u8; 32]> = OnceLock::new();
    *EPHEMERAL.get_or_init(generate_os_csprng_32)
}

fn derive_from_raw_key_material(raw: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"vestige-subagent-passport-root-v2:");
    h.update(raw);
    *h.finalize().as_bytes()
}

/// Loads or atomically provisions a 32-byte CSPRNG root secret inside `data_dir` on first boot.
/// Never falls back to hashing the predictable `data_dir` path string.
pub fn derive_store_passport_secret(data_dir: &Path) -> [u8; 32] {
    let base = fs::canonicalize(data_dir).unwrap_or_else(|_| data_dir.to_path_buf());
    for existing_name in ["passport.key", "actor.key", "receipt-signing.key"] {
        if let Ok(bytes) = fs::read(base.join(existing_name))
            && bytes.len() >= 32
        {
            return derive_from_raw_key_material(&bytes);
        }
    }

    if fs::create_dir_all(&base).is_err() {
        return ephemeral_fallback_secret();
    }
    let base = fs::canonicalize(&base).unwrap_or(base);
    let key_path = base.join("passport.key");
    if let Ok(bytes) = fs::read(&key_path)
        && bytes.len() >= 32
    {
        return derive_from_raw_key_material(&bytes);
    }

    let fresh = generate_os_csprng_32();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let tmp_path = base.join(format!(".passport.key.tmp.{}.{nanos}", std::process::id()));

    let write_tmp_ok = {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        opts.open(&tmp_path).and_then(|mut f| {
            f.write_all(&fresh)?;
            f.sync_all()
        })
    };

    if write_tmp_ok.is_ok() {
        // Atomic link ensures concurrent first-boot readers never observe a 0-byte key file.
        if fs::hard_link(&tmp_path, &key_path).is_err() && !key_path.exists() {
            let _ = fs::rename(&tmp_path, &key_path);
        }
        let _ = fs::remove_file(&tmp_path);
    }

    if let Ok(bytes) = fs::read(&key_path)
        && bytes.len() >= 32
    {
        return derive_from_raw_key_material(&bytes);
    }
    ephemeral_fallback_secret()
}

fn revocation_lock_path(data_dir: &Path) -> PathBuf {
    data_dir.join("reflex").join(".revocation.lock")
}

fn revocation_ledger_path(data_dir: &Path) -> PathBuf {
    data_dir.join("reflex").join("revoked-passports.json")
}

fn read_revoked_set_unlocked(data_dir: &Path) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    if let Ok(raw) = fs::read_to_string(revocation_ledger_path(data_dir))
        && let Ok(parsed) = serde_json::from_str::<BTreeSet<String>>(&raw)
    {
        set.extend(parsed);
    }
    if let Ok(rt_raw) = fs::read_to_string(data_dir.join("reflex/kernel-runtime.json"))
        && let Ok(val) = serde_json::from_str::<Value>(&rt_raw)
    {
        for key in ["revoked_passports", "revokedPassports"] {
            if let Some(arr) = val.get(key).and_then(Value::as_array) {
                for item in arr.iter().filter_map(Value::as_str) {
                    set.insert(item.to_string());
                }
            } else if let Some(obj) = val.get(key).and_then(Value::as_object) {
                for k in obj.keys() {
                    set.insert(k.clone());
                }
            }
        }
    }
    set
}

/// Atomically and linearizably records `passport_id` in `<data_dir>/reflex/revoked-passports.json`.
/// Returns `Ok(true)` if newly revoked, or `Ok(false)` if already present in the revocation ledger.
pub fn revoke_passport(data_dir: &Path, passport_id: &str) -> Result<bool, String> {
    let trimmed = passport_id.trim();
    if trimmed.is_empty() {
        return Err("empty passport_id".to_string());
    }
    let reflex_dir = data_dir.join("reflex");
    fs::create_dir_all(&reflex_dir).map_err(|e| format!("create reflex dir failed: {e}"))?;
    let lock_file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(revocation_lock_path(data_dir))
        .map_err(|e| format!("open revocation lock failed: {e}"))?;
    lock_file
        .lock()
        .map_err(|e| format!("acquire revocation lock failed: {e}"))?;

    let mut set = read_revoked_set_unlocked(data_dir);
    let newly_inserted = set.insert(trimmed.to_string());
    let json =
        serde_json::to_vec(&set).map_err(|e| format!("serialize revocation ledger failed: {e}"))?;
    let ledger_path = revocation_ledger_path(data_dir);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let tmp = reflex_dir.join(format!(
        ".revoked-passports.json.tmp.{}.{nanos}",
        std::process::id()
    ));
    {
        let mut f = File::create(&tmp).map_err(|e| format!("create temp ledger failed: {e}"))?;
        f.write_all(&json)
            .map_err(|e| format!("write temp ledger failed: {e}"))?;
        let _ = f.sync_all();
    }
    fs::rename(&tmp, &ledger_path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename revocation ledger failed: {e}")
    })?;
    let _ = lock_file.unlock();
    Ok(newly_inserted)
}

/// Fail-closed check: returns `true` when `passport_id` is revoked OR when an existing
/// `revoked-passports.json` ledger is corrupt/unreadable (preventing silent resurrection).
fn is_revoked_or_corrupt_unlocked(data_dir: &Path, passport_id: &str) -> bool {
    let ledger = revocation_ledger_path(data_dir);
    if ledger.exists() {
        let Ok(raw) = fs::read_to_string(&ledger) else {
            return true;
        };
        let Ok(parsed) = serde_json::from_str::<BTreeSet<String>>(&raw) else {
            return true;
        };
        if parsed.contains(passport_id) {
            return true;
        }
    }
    read_revoked_set_unlocked(data_dir).contains(passport_id)
}

/// Checks the live revocation ledger under shared file lock so concurrent revocations linearize cleanly.
pub fn is_passport_revoked(data_dir: &Path, passport_id: &str) -> bool {
    let trimmed = passport_id.trim();
    if trimmed.is_empty() {
        return true;
    }
    let lock_path = revocation_lock_path(data_dir);
    if lock_path.exists()
        && let Ok(lock_file) = OpenOptions::new().read(true).open(&lock_path)
    {
        let _ = lock_file.lock_shared();
        let res = is_revoked_or_corrupt_unlocked(data_dir, trimmed);
        let _ = lock_file.unlock();
        return res;
    }
    is_revoked_or_corrupt_unlocked(data_dir, trimmed)
}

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
        let canon_base = fs::canonicalize(base).unwrap_or_else(|_| base.to_path_buf());
        canon_base.join(candidate)
    } else {
        candidate.to_path_buf()
    };

    let folded = fold_lexical_components(&joined)?;
    let mut probe: &Path = &folded;
    let mut tail_rev: Vec<String> = Vec::new();
    let resolved = loop {
        if let Ok(mut full) = fs::canonicalize(probe) {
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
            _ => break folded.clone(),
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

    pub fn verify_with_revocation(
        &self,
        data_dir: &Path,
        root_secret: &[u8; 32],
        ctx: &CapabilityContext,
        cwd: Option<&Path>,
        extra_paths: &[String],
    ) -> Result<(), &'static str> {
        if is_passport_revoked(data_dir, &self.passport_id) {
            return Err("PassportRevoked");
        }
        self.verify_in_cwd(root_secret, ctx, cwd, extra_paths)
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
                    let norm_prefixes: Vec<String> = prefixes
                        .iter()
                        .filter_map(|p| resolve_symlink_aware_path(p, cwd))
                        .collect();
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
