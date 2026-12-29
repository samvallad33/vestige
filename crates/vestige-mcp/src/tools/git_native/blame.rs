use super::*;

// ============================================================================
// 2. PURE-RUST ORDER-INDEPENDENT `git patch-id --stable`
// ============================================================================

/// Compute an order-independent stable patch ID for a unified diff in pure Rust
/// (zero `git patch-id` subprocess!).
///
/// Mirrors `git patch-id --stable` semantics:
/// - Strips volatile commit headers, `index ...`, line-number `@@ ... @@` ranges,
///   and ASCII whitespace inside diff lines so line-shift or whitespace changes keep
///   the same fingerprint.
/// - Hashes each file's canonical diff body separately and combines per-file digests
///   via wrapping little-endian 256-bit addition (strictly commutative & associative,
///   so file reordering yields the exact same stable patch ID!).
#[must_use]
pub fn stable_patch_id_native(diff_text: &str) -> Option<String> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    if diff_text.trim().is_empty() {
        return None;
    }

    let mut file_digests: Vec<[u8; 32]> = Vec::new();
    let mut cur_hasher = blake3::Hasher::new();
    let mut cur_has_body = false;

    let flush_file = |hasher: &mut blake3::Hasher, has_body: &mut bool, out: &mut Vec<[u8; 32]>| {
        if *has_body {
            let digest = *hasher.finalize().as_bytes();
            out.push(digest);
            *hasher = blake3::Hasher::new();
            *has_body = false;
        }
    };

    for raw_line in diff_text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.starts_with("diff --git ") {
            flush_file(&mut cur_hasher, &mut cur_has_body, &mut file_digests);
            cur_hasher.update(b"vestige:patch-id:v1\0");
            for b in line.bytes().filter(|b| !b.is_ascii_whitespace()) {
                cur_hasher.update(&[b]);
            }
            cur_hasher.update(b"\n");
            continue;
        }
        // Skip volatile headers (`index`, `old mode`, `new mode`, `@@ ... @@`).
        if line.starts_with("index ")
            || line.starts_with("@@ ")
            || line.starts_with("--- ")
            || line.starts_with("+++ ")
            || line.starts_with("old mode ")
            || line.starts_with("new mode ")
            || line.starts_with("similarity index ")
            || line.starts_with("deleted file mode ")
            || line.starts_with("new file mode ")
        {
            continue;
        }
        if line.starts_with('+') || line.starts_with('-') || line.starts_with(' ') {
            // Strip ASCII whitespace inside hunk lines (exact `git patch-id` invariant).
            let stripped: Vec<u8> = line.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
            if stripped.len() > 1 {
                cur_hasher.update(&stripped);
                cur_hasher.update(b"\n");
                cur_has_body = true;
            }
        }
    }
    flush_file(&mut cur_hasher, &mut cur_has_body, &mut file_digests);

    if file_digests.is_empty() {
        return None;
    }

    // Commutative wrapping addition over 4 x u64 lanes (exact order-independent combiner).
    let mut acc = [0u64; 4];
    for digest in &file_digests {
        let (chunks, _) = digest.as_chunks::<8>();
        for (lane, chunk) in acc.iter_mut().zip(chunks) {
            *lane = lane.wrapping_add(u64::from_le_bytes(*chunk));
        }
    }
    let mut combined = [0u8; 32];
    for (i, lane) in acc.iter().enumerate() {
        if let Some(slot) = combined.get_mut(i * 8..(i + 1) * 8) {
            slot.copy_from_slice(&lane.to_le_bytes());
        }
    }
    // Emit 40-char lowercase hex prefix (matching git patch-id digest width).
    let mut hex = String::with_capacity(40);
    for &b in combined.get(..20).unwrap_or(&[]) {
        hex.push(char::from(
            HEX.get(usize::from(b >> 4)).copied().unwrap_or(b'0'),
        ));
        hex.push(char::from(
            HEX.get(usize::from(b & 0x0F)).copied().unwrap_or(b'0'),
        ));
    }
    Some(hex)
}

// ============================================================================
// 3. PURE-RUST `gix` IN-PROCESS BLAME WITH EXPLICIT-EXIT-CODE FALLBACK
// ============================================================================

/// Aggregated blame summary for one commit touching the target line range.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeBlameCommit {
    pub sha: String,
    pub author: String,
    pub lines_blamed: usize,
    /// `"gix"` when served in-process via pure-Rust gitoxide, `"git-fallback"` if
    /// repository uses an unsupported format (e.g. SHA-256 / reftable).
    pub engine: String,
}

/// Blame `rel_path` (optional 1-based inclusive `[start_line, end_line]`) at `rev_spec`
/// using pure-Rust `gix` in-process first, falling back to `git blame --porcelain`
/// with explicit `ExitStatus::code()` checking only if `gix` cannot open/blame the repo.
pub fn blame_lines_native(
    repo_root: &Path,
    rev_spec: &str,
    rel_path: &str,
    start_line: Option<u32>,
    end_line: Option<u32>,
) -> Result<Vec<NativeBlameCommit>, String> {
    let clean_rev = rev_spec.trim();
    if clean_rev.is_empty()
        || clean_rev.starts_with('-')
        || clean_rev
            .bytes()
            .any(|b| b == 0 || b == b'\n' || b == b'\r')
    {
        return Err(format!("invalid git blame revision spec: `{rev_spec}`"));
    }
    let clean_root = canonical_repo_path(repo_root)?;
    let norm_path = unquote_git_c_path(rel_path).replace('\\', "/");
    let clean_rel = norm_path.strip_prefix("./").unwrap_or(&norm_path);

    #[cfg(feature = "git-gix")]
    if let Ok(result) = blame_via_gix(&clean_root, clean_rev, clean_rel, start_line, end_line) {
        return Ok(result);
    }

    blame_via_git_fallback(&clean_root, clean_rev, clean_rel, start_line, end_line)
}

#[cfg(feature = "git-gix")]
pub(super) fn blame_via_gix(
    repo_root: &Path,
    rev_spec: &str,
    rel_path: &str,
    start_line: Option<u32>,
    end_line: Option<u32>,
) -> Result<Vec<NativeBlameCommit>, String> {
    let repo = gix::open(repo_root).map_err(|e| format!("gix open failed: {e}"))?;
    let spec = repo
        .rev_parse_single(rev_spec)
        .map_err(|e| format!("gix rev_parse failed: {e}"))?;
    let commit = spec
        .object()
        .map_err(|e| format!("gix object lookup failed: {e}"))?
        .peel_to_commit()
        .map_err(|e| format!("gix peel_to_commit failed: {e}"))?;
    let commit_id = commit.id;

    let ranges = match (start_line, end_line) {
        (Some(s), Some(e)) if s >= 1 && e >= s => {
            gix::blame::BlameRanges::from_one_based_inclusive_range(s..=e)
                .map_err(|err| format!("invalid blame range: {err}"))?
        }
        (Some(s), None) if s >= 1 => gix::blame::BlameRanges::from_one_based_inclusive_range(s..=s)
            .map_err(|err| format!("invalid blame range: {err}"))?,
        _ => gix::blame::BlameRanges::default(),
    };
    let opts = gix::repository::blame_file::Options {
        ranges,
        ..Default::default()
    };

    let outcome = repo
        .blame_file(rel_path.into(), commit_id, opts)
        .map_err(|e| format!("gix blame_file failed: {e}"))?;

    let mut counts: BTreeMap<String, (String, usize)> = BTreeMap::new();
    for entry in &outcome.entries {
        let sha = entry.commit_id.to_hex().to_string();
        let line_count = usize::try_from(entry.len.get()).unwrap_or(1);
        let author = if let Some((existing_author, _)) = counts.get(&sha) {
            existing_author.clone()
        } else {
            repo.find_commit(entry.commit_id)
                .ok()
                .and_then(|c| c.author().ok().map(|sig| sig.name.to_string()))
                .unwrap_or_default()
        };
        let slot = counts.entry(sha).or_insert((author, 0));
        slot.1 = slot.1.saturating_add(line_count);
    }

    let mut out: Vec<NativeBlameCommit> = counts
        .into_iter()
        .map(|(sha, (author, lines_blamed))| NativeBlameCommit {
            sha,
            author,
            lines_blamed,
            engine: "gix".to_string(),
        })
        .collect();
    out.sort_by(|a, b| {
        b.lines_blamed
            .cmp(&a.lines_blamed)
            .then_with(|| a.sha.cmp(&b.sha))
    });
    Ok(out)
}

pub(super) fn blame_via_git_fallback(
    repo_root: &Path,
    rev_spec: &str,
    rel_path: &str,
    start_line: Option<u32>,
    end_line: Option<u32>,
) -> Result<Vec<NativeBlameCommit>, String> {
    let clean_rev = rev_spec.trim();
    if clean_rev.is_empty()
        || clean_rev.starts_with('-')
        || clean_rev
            .bytes()
            .any(|b| b == 0 || b == b'\n' || b == b'\r')
    {
        return Err(format!("invalid git blame revision spec: `{rev_spec}`"));
    }
    let mut cmd = Command::new("git");
    cmd.arg("-C")
        .arg(repo_root)
        .args(["-c", "core.fsmonitor=false", "-c", "color.ui=false"])
        .args(["blame", "--porcelain"]);
    if let Some(s) = start_line {
        let e = end_line.unwrap_or(s).max(s);
        cmd.args(["-L", &format!("{s},{e}")]);
    }
    cmd.arg(clean_rev).arg("--").arg(rel_path);
    cmd.stdin(Stdio::null());

    let output = cmd
        .output()
        .map_err(|e| format!("git blame fallback spawn failed: {e}"))?;
    match output.status.code() {
        Some(0) => {}
        Some(code) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "git blame fallback exited with code {code}: {}",
                stderr.trim()
            ));
        }
        None => {
            return Err("git blame fallback terminated by signal".to_string());
        }
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut counts: BTreeMap<String, (String, usize)> = BTreeMap::new();
    let mut cur_sha: Option<String> = None;

    for line in stdout.lines() {
        if let Some(first) = line.split_whitespace().next()
            && first.len() >= 40
            && first.bytes().all(|b| b.is_ascii_hexdigit())
            && !first.bytes().all(|b| b == b'0')
        {
            cur_sha = Some(first.to_ascii_lowercase());
            let entry = counts
                .entry(first.to_ascii_lowercase())
                .or_insert_with(|| (String::new(), 0));
            entry.1 = entry.1.saturating_add(1);
        } else if let Some(author) = line.strip_prefix("author ")
            && let Some(sha) = cur_sha.as_ref()
            && let Some(entry) = counts.get_mut(sha)
            && entry.0.is_empty()
        {
            entry.0 = author.trim().to_string();
        }
    }

    let mut out: Vec<NativeBlameCommit> = counts
        .into_iter()
        .map(|(sha, (author, lines_blamed))| NativeBlameCommit {
            sha,
            author,
            lines_blamed,
            engine: "git-fallback".to_string(),
        })
        .collect();
    out.sort_by(|a, b| {
        b.lines_blamed
            .cmp(&a.lines_blamed)
            .then_with(|| a.sha.cmp(&b.sha))
    });
    Ok(out)
}
