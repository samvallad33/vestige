//! Lock-free read-only `.git/index` DIRC snapshot and domain-separated BLAKE3 tree digests
//! for cryptographic `OP-STALE-GREEN` verification without ever touching `.git/index.lock`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(
    clippy::struct_field_names,
    reason = "explicit hash suffix distinguishes digest kinds at call sites"
)]
pub(in crate::tools::reflex) struct WorkspaceTreeDigests {
    pub raw_tree_hash: String,
    pub semantic_code_hash: String,
    pub test_tree_hash: String,
}

fn is_doc_only_path(rel_low: &str) -> bool {
    let leaf = rel_low.rsplit('/').next().unwrap_or(rel_low);
    Path::new(rel_low).extension().is_some_and(|ext| {
        ext.eq_ignore_ascii_case("md")
            || ext.eq_ignore_ascii_case("txt")
            || ext.eq_ignore_ascii_case("rst")
    }) || rel_low.starts_with("docs/")
        || leaf.starts_with("changelog")
        || leaf.starts_with("license")
        || leaf.starts_with("readme")
}

fn is_test_or_config_path(rel_low: &str) -> bool {
    let leaf = rel_low.rsplit('/').next().unwrap_or(rel_low);
    let segs: Vec<&str> = rel_low.split('/').collect();
    segs.iter()
        .take(segs.len().saturating_sub(1))
        .any(|s| matches!(*s, "tests" | "test" | "__tests__"))
        || leaf.starts_with("test_")
        || leaf.ends_with("_test.rs")
        || leaf.ends_with("_tests.rs")
        || leaf.ends_with(".test.ts")
        || leaf.ends_with(".spec.ts")
        || matches!(
            leaf,
            "cargo.lock" | "cargo.toml" | "pytest.ini" | "conftest.py" | "nextest.toml"
        )
}

fn resolve_git_dir(repo_root: &Path) -> Option<PathBuf> {
    let dot_git = repo_root.join(".git");
    if dot_git.is_dir() {
        return Some(dot_git);
    }
    if dot_git.is_file() {
        let raw = fs::read_to_string(&dot_git).ok()?; // SILENT-OK: non-git fallback returns None cleanly
        let gitdir = raw.trim().strip_prefix("gitdir:")?.trim();
        let p = PathBuf::from(gitdir);
        return Some(if p.is_absolute() {
            p
        } else {
            repo_root.join(p)
        });
    }
    None
}

fn read_u32_be(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice: [u8; 4] = bytes.get(offset..offset + 4)?.try_into().ok()?; // SILENT-OK: truncated DIRC returns None
    Some(u32::from_be_bytes(slice))
}

fn read_u16_be(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice: [u8; 2] = bytes.get(offset..offset + 2)?.try_into().ok()?; // SILENT-OK: truncated DIRC returns None
    Some(u16::from_be_bytes(slice))
}

/// Computes `raw_tree_hash`, `semantic_code_hash`, and `test_tree_hash` strictly read-only
/// from `.git/index` (DIRC v2/v3/v4, SHA-1 and SHA-256) plus stat/content checks on working-tree files.
pub(in crate::tools::reflex) fn compute_workspace_digests(
    repo_root: &Path,
) -> Option<WorkspaceTreeDigests> {
    let git_dir = resolve_git_dir(repo_root)?;
    let index_bytes = fs::read(git_dir.join("index")).ok()?; // SILENT-OK: missing index skips DIRC digest
    if index_bytes.get(..4) != Some(b"DIRC") {
        return None;
    }
    let version = read_u32_be(&index_bytes, 4)?;
    if !matches!(version, 2..=4) {
        return None;
    }
    let entry_count = read_u32_be(&index_bytes, 8)? as usize;

    let is_sha256 = fs::read_to_string(git_dir.join("config")).is_ok_and(|cfg| {
        // SILENT-OK: absent config defaults to SHA-1 object format
        // SILENT-OK: absent config defaults to SHA-1 object format
        cfg.lines().any(|line| {
            let low = line.trim().to_ascii_lowercase();
            if let Some((k, v)) = low.split_once('=') {
                k.trim() == "objectformat" && v.trim() == "sha256"
            } else {
                false
            }
        })
    });
    let oid_len = if is_sha256 { 32usize } else { 20usize };

    let mut raw_h = blake3::Hasher::new_derive_key("vestige:raw-tree:v1");
    let mut code_h = blake3::Hasher::new_derive_key("vestige:semantic-code:v1");
    let mut test_h = blake3::Hasher::new_derive_key("vestige:test-tree:v1");

    let head_bytes = fs::read(git_dir.join("HEAD")).unwrap_or_default(); // SILENT-OK: HEAD absence still hashes tracked files
    raw_h.update(&head_bytes);

    let mut pos = 12usize;
    let mut prev_path = String::new();
    for _ in 0..entry_count {
        let entry_start = pos;
        let mtime_sec = read_u32_be(&index_bytes, pos + 8)?;
        let mtime_nsec = read_u32_be(&index_bytes, pos + 12)?;
        let index_size = read_u32_be(&index_bytes, pos + 36)?;
        let oid = index_bytes.get(pos + 40..pos + 40 + oid_len)?;
        let flags_off = pos + 40 + oid_len;
        let flags = read_u16_be(&index_bytes, flags_off)?;
        let mut name_off = flags_off + 2;
        if version >= 3 && (flags & 0x4000) != 0 {
            name_off += 2;
        }
        let rel = if version == 4 {
            let mut b = *index_bytes.get(name_off)?;
            name_off += 1;
            let mut strip_len = (b & 0x7f) as usize;
            while (b & 0x80) != 0 {
                b = *index_bytes.get(name_off)?;
                name_off += 1;
                strip_len = strip_len.checked_add(1)?.checked_shl(7)? | (b & 0x7f) as usize;
            }
            let nul_rel = index_bytes
                .get(name_off..)?
                .iter()
                .position(|&byte| byte == 0)?;
            let suffix = String::from_utf8_lossy(index_bytes.get(name_off..name_off + nul_rel)?);
            let keep = prev_path.len().saturating_sub(strip_len);
            let mut full_rel = String::with_capacity(keep + suffix.len());
            full_rel.push_str(prev_path.get(..prev_path.floor_char_boundary(keep))?);
            full_rel.push_str(&suffix);
            prev_path.clone_from(&full_rel);
            pos = name_off + nul_rel + 1;
            full_rel.replace('\\', "/")
        } else {
            let nul_rel = index_bytes
                .get(name_off..)?
                .iter()
                .position(|&byte| byte == 0)?;
            let path_bytes = index_bytes.get(name_off..name_off + nul_rel)?;
            // DIRC v2/v3 pads each entry to an 8-byte boundary.
            let consumed = (name_off + nul_rel + 1).saturating_sub(entry_start);
            pos = entry_start + ((consumed + 7) & !7);
            String::from_utf8_lossy(path_bytes).replace('\\', "/")
        };
        let rel_low = rel.to_ascii_lowercase();

        let full = repo_root.join(&rel);
        let file_digest = match fs::metadata(&full) {
            Ok(meta) if meta.is_file() => {
                let len_ok = u32::try_from(meta.len()).ok() == Some(index_size); // SILENT-OK: oversized files force direct re-hash
                let mtime_match = meta
                    .modified()
                    .ok() // SILENT-OK: missing mtime forces direct re-hash
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok()) // SILENT-OK: pre-epoch mtime forces direct re-hash
                    .is_some_and(|d| {
                        u32::try_from(d.as_secs()).ok() == Some(mtime_sec) // SILENT-OK: overflowing mtime forces direct re-hash
                            && d.subsec_nanos() == mtime_nsec
                    });
                if len_ok && mtime_match {
                    *blake3::hash(oid).as_bytes()
                } else {
                    match fs::read(&full) {
                        Ok(data) => *blake3::hash(&data).as_bytes(),
                        Err(_) => [0xEE; 32],
                    }
                }
            }
            _ => [0xDD; 32],
        };

        raw_h.update(rel.as_bytes());
        raw_h.update(&[0]);
        raw_h.update(&file_digest);
        if !is_doc_only_path(&rel_low) {
            code_h.update(rel.as_bytes());
            code_h.update(&[0]);
            code_h.update(&file_digest);
        }
        if is_test_or_config_path(&rel_low) {
            test_h.update(rel.as_bytes());
            test_h.update(&[0]);
            test_h.update(&file_digest);
        }
    }

    Some(WorkspaceTreeDigests {
        raw_tree_hash: raw_h.finalize().to_hex().to_string(),
        semantic_code_hash: code_h.finalize().to_hex().to_string(),
        test_tree_hash: test_h.finalize().to_hex().to_string(),
    })
}
