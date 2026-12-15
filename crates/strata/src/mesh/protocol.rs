//! Chain export packing, verification, durable replication acks, and admission.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use strata::store::{
    AdmissionContext, ChainManifest, ImportReport, StoreError, StrataStore, mesh_grant_context,
};
use thiserror::Error;

use crate::mesh::transport::MeshTransport;

const KEY_FILE: &str = "strata.key";

/// Why a mesh exchange stopped.
#[derive(Debug, Error)]
pub enum MeshError {
    #[error("store: {0}")]
    Store(#[from] StoreError),
    #[error("transport: {0}")]
    Transport(String),
    #[error("export: {0}")]
    Export(String),
    #[error("peer export contained strata.key; the replica did not read it")]
    SigningSeed,
}

/// What one side admitted.
#[derive(Debug)]
pub struct ImportSide {
    pub report: ImportReport,
    pub acks: Vec<(u64, [u8; 32])>,
}

/// Both sides after one direct exchange.
#[derive(Debug)]
pub struct SyncReport {
    pub local: ImportSide,
    pub remote: ImportSide,
}

/// Exchange the two stores' chains directly (in-process test helper).
pub fn exchange(
    local: &mut StrataStore,
    remote: &mut StrataStore,
) -> Result<SyncReport, MeshError> {
    let local_bytes = pack_export(local)?;
    let remote_bytes = pack_export(remote)?;
    Ok(SyncReport {
        local: apply_export(local, &remote_bytes, None, true)?,
        remote: apply_export(remote, &local_bytes, None, true)?,
    })
}

/// Send this store's export and admit the peer's export.
pub fn sync_over<T: MeshTransport>(
    store: &mut StrataStore,
    transport: &mut T,
    ack_log: Option<&Path>,
) -> Result<ImportSide, MeshError> {
    let request = pack_export(store)?;
    let response = transport
        .roundtrip(&request)
        .map_err(MeshError::Transport)?;
    apply_export(store, &response, ack_log, false)
}

/// Serve one request: admit the caller's export, answer with ours.
pub fn serve(
    store: &mut StrataStore,
    request: &[u8],
    ack_log: Option<&Path>,
) -> Result<Vec<u8>, MeshError> {
    let _ = apply_export(store, request, ack_log, false)?;
    pack_export(store)
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Bytes of this store's chain export (`strata.key` is never included).
pub fn pack_export(store: &StrataStore) -> Result<Vec<u8>, MeshError> {
    let guard = TempDirGuard(tempfile_dir("pack")?);
    store.export_chain(&guard.0)?;
    if guard.0.join(KEY_FILE).exists() {
        return Err(MeshError::SigningSeed);
    }
    pack_dir(&guard.0)
}

/// Replicate `bytes` one durable frame at a time, then admit the range.
pub fn apply_export(
    store: &mut StrataStore,
    bytes: &[u8],
    ack_log: Option<&Path>,
    grant: bool,
) -> Result<ImportSide, MeshError> {
    let guard = TempDirGuard(tempfile_dir("apply")?);
    let dir = &guard.0;
    unpack_dir(bytes, dir)?;
    if dir.join(KEY_FILE).exists() {
        return Err(MeshError::SigningSeed);
    }
    let manifest: ChainManifest = borsh::from_slice(&fs::read(dir.join("chain.manifest"))?)
        .map_err(|err| MeshError::Export(err.to_string()))?;
    let ctx = if grant {
        mesh_grant_context()
    } else {
        AdmissionContext::default()
    };
    if manifest.policy_hash != store.policy().policy_hash() {
        return Ok(ImportSide {
            report: store.import_chain(dir, &ctx)?,
            acks: Vec::new(),
        });
    }
    let mut acks = Vec::new();
    while let Some((seq, frame_hash)) = store.replicate_frame(manifest.verifying_key, dir)? {
        acks.push((seq, frame_hash));
        if let Some(path) = ack_log {
            append_ack(path, seq, &frame_hash)?;
        }
        pace();
    }
    let report = store.import_chain(dir, &ctx)?;
    Ok(ImportSide { report, acks })
}

fn append_ack(path: &Path, seq: u64, frame_hash: &[u8; 32]) -> Result<(), MeshError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(
        file,
        "{seq} {}",
        blake3::Hash::from_bytes(*frame_hash).to_hex()
    )?;
    file.sync_all()?;
    Ok(())
}

fn pace() {
    if let Ok(raw) = std::env::var("VESTIGE_MESH_PACE_MS")
        && let Ok(ms) = raw.parse::<u64>()
        && ms > 0
    {
        std::thread::sleep(Duration::from_millis(ms));
    }
}

fn pack_dir(dir: &Path) -> Result<Vec<u8>, MeshError> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_string();
        if name == KEY_FILE {
            return Err(MeshError::SigningSeed);
        }
        if is_allowed_export_filename(&name) {
            files.push((name, fs::read(&path)?));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    borsh::to_vec(&files).map_err(|err| MeshError::Export(err.to_string()))
}

fn is_allowed_export_filename(name: &str) -> bool {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name == KEY_FILE
        || name.contains("..")
        || name.contains('/')
        || name.contains('\\')
    {
        return false;
    }
    Path::new(name).extension().is_some_and(|ext| ext == "seg")
        || matches!(
            name,
            "chain.manifest" | "writer.pub" | "head.state" | "head.sig"
        )
}

fn read_u32_le(bytes: &[u8], off: usize, label: &str) -> Result<usize, MeshError> {
    let arr: [u8; 4] = bytes
        .get(off..off.saturating_add(4))
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| MeshError::Export(format!("truncated {label}")))?;
    Ok(usize::try_from(u32::from_le_bytes(arr)).unwrap_or(usize::MAX))
}

fn unpack_dir(bytes: &[u8], dir: &Path) -> Result<(), MeshError> {
    const MAX_EXPORT_ENTRIES: usize = 65_536;
    fs::create_dir_all(dir)?;
    let count = read_u32_le(bytes, 0, "export archive header")?;
    if count > MAX_EXPORT_ENTRIES || count.saturating_mul(8) > bytes.len().saturating_sub(4) {
        return Err(MeshError::Export(format!(
            "export archive entry count {count} exceeds wire bounds"
        )));
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut off = 4usize;
    for _ in 0..count {
        let nlen = read_u32_le(bytes, off, "entry filename length")?;
        off += 4;
        if nlen > 255 || nlen > bytes.len().saturating_sub(off) {
            return Err(MeshError::Export("invalid entry filename length".into()));
        }
        let name = std::str::from_utf8(bytes.get(off..off + nlen).unwrap_or(&[]))
            .map_err(|_| MeshError::Export("non-utf8 entry filename".into()))?;
        off += nlen;
        if name == KEY_FILE || name.contains("..") || name.contains('/') || name.contains('\\') {
            return Err(MeshError::SigningSeed);
        }
        if !is_allowed_export_filename(name) {
            return Err(MeshError::Export(format!(
                "disallowed export archive entry {name}"
            )));
        }
        if !seen.insert(name.to_string()) {
            return Err(MeshError::Export(format!(
                "duplicate export archive entry {name}"
            )));
        }
        let clen = read_u32_le(bytes, off, "entry payload length")?;
        off += 4;
        let content = bytes
            .get(off..off.saturating_add(clen))
            .ok_or_else(|| MeshError::Export("entry payload length exceeds archive".into()))?;
        off += clen;
        let mut file = fs::File::create(dir.join(name))?;
        file.write_all(content)?;
        file.sync_all()?;
    }
    if off != bytes.len() {
        return Err(MeshError::Export("trailing bytes in export archive".into()));
    }
    crate::sync::sync_dir(dir)?;
    Ok(())
}

fn tempfile_dir(label: &str) -> Result<PathBuf, MeshError> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "strata-mesh-{label}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

impl From<std::io::Error> for MeshError {
    fn from(err: std::io::Error) -> Self {
        MeshError::Export(err.to_string())
    }
}
