use super::{
    ANCHOR_HASH_PREFIX, AnchorDraft, AnchorStatus, AnchorVerification, CodeAnchor,
    MAX_ANCHORED_FILE_BYTES, MAX_RELOCATION_WINDOWS, MAX_SPAN_LINES, Path, PathBuf,
    RELOCATION_BUDGET_MS, Utc, Uuid, block_end_lexed, find_symbol_anywhere, find_symbol_definition,
    hash_normalized, hash_span, lex_source_lines, line_defines_symbol, normalize,
};

pub(super) fn resolve_span(source: &str, draft: &AnchorDraft) -> Option<(u32, u32)> {
    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return None;
    }
    let total = u32::try_from(lines.len()).unwrap_or(u32::MAX);

    if let Some(start) = draft.start_line {
        if start < 1 || start > total {
            return None;
        }
        let max_span = u32::try_from(MAX_SPAN_LINES).unwrap_or(u32::MAX);
        let end = draft
            .end_line
            .unwrap_or(start)
            .clamp(start, total)
            .min(start.saturating_add(max_span.saturating_sub(1)));
        return Some((start, end));
    }

    let lexed = lex_source_lines(&lines);
    let symbol = draft.symbol.as_deref()?;
    let def_line = lexed
        .iter()
        .enumerate()
        .find(|(_, lx)| line_defines_symbol(&lx.code, symbol))
        .map(|(idx, _)| u32::try_from(idx + 1).unwrap_or(u32::MAX))?;
    Some((def_line, block_end_lexed(&lines, &lexed, def_line)))
}

// ============================================================================
// CAPTURE
// ============================================================================

/// Resolve and strictly confine `file_path` inside `repo_root` using `strict-path`.
/// Rejects `..` escapes, symlinks pointing outside `repo_root`, and out-of-repo absolute paths.
pub(super) fn confine_anchor_path(repo_root: &Path, file_path: &str) -> Result<PathBuf, String> {
    let boundary = strict_path::PathBoundary::<()>::try_new(repo_root)
        .map_err(|e| format!("repository root confinement failed: {e}"))?;
    let candidate = Path::new(file_path);
    let rel = if candidate.is_absolute() {
        let canon_root =
            std::fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
        if let Ok(stripped) = candidate.strip_prefix(repo_root) {
            stripped.to_path_buf()
        } else if let Ok(stripped) = candidate.strip_prefix(&canon_root) {
            stripped.to_path_buf()
        } else {
            return Err("anchor path escapes repository root".to_string());
        }
    } else {
        candidate.to_path_buf()
    };
    let confined = boundary
        .strict_join(&rel)
        .map_err(|e| format!("anchor path escapes repository root: {e}"))?;
    Ok(PathBuf::from(confined.interop_path()))
}

/// Read a confined file inside `repo_root` via `cap-std`, refusing symlinks,
/// non-regular files, files above `MAX_ANCHORED_FILE_BYTES`, or invalid UTF-8.
pub(super) fn read_confined_anchor_file(
    repo_root: &Path,
    file_path: &str,
) -> Result<String, String> {
    let confined = confine_anchor_path(repo_root, file_path)?;
    let canon_root = std::fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    let rel = confined
        .strip_prefix(&canon_root)
        .or_else(|_| confined.strip_prefix(repo_root))
        .map_err(|_| "anchor path escapes repository root".to_string())?;
    let dir = cap_std::fs::Dir::open_ambient_dir(&canon_root, cap_std::ambient_authority())
        .map_err(|e| format!("cannot open repository root: {e}"))?;
    let sym_meta = dir
        .symlink_metadata(rel)
        .map_err(|e| format!("cannot stat file: {e}"))?;
    if sym_meta.file_type().is_symlink() {
        return Err("anchored path must not be a symlink".to_string());
    }
    if !sym_meta.is_file() {
        return Err("path is not a regular file".to_string());
    }
    if sym_meta.len() > MAX_ANCHORED_FILE_BYTES {
        return Err(format!(
            "file is {} bytes, above the {} byte anchoring limit",
            sym_meta.len(),
            MAX_ANCHORED_FILE_BYTES
        ));
    }
    dir.read_to_string(rel)
        .map_err(|e| format!("cannot read file as UTF-8 text: {e}"))
}

/// Resolve and hash an [`AnchorDraft`] against `repo_root`, degrading gracefully when unverifiable.
pub fn capture_anchor(node_id: &str, repo_root: &Path, draft: &AnchorDraft) -> CodeAnchor {
    let mut anchor = CodeAnchor {
        id: format!("anchor-{}", Uuid::new_v4()),
        node_id: node_id.to_string(),
        file_path: draft.file_path.clone(),
        symbol: draft.symbol.clone(),
        symbol_kind: draft.symbol_kind.clone(),
        start_line: draft.start_line,
        end_line: draft.end_line,
        span_lines: None,
        content_hash: None,
        captured_at: Utc::now(),
        last_verified_at: None,
        last_status: None,
    };

    let Ok(source) = read_confined_anchor_file(repo_root, &draft.file_path) else {
        return anchor;
    };
    let Some((start, end)) = resolve_span(&source, draft) else {
        return anchor;
    };

    let lines: Vec<&str> = source.lines().collect();
    let slice = lines
        .get(
            usize::try_from(start).unwrap_or(1).saturating_sub(1)
                ..usize::try_from(end).unwrap_or(usize::MAX).min(lines.len()),
        )
        .unwrap_or(&[])
        .join("\n");
    if let Some((hash, first_rel, last_rel, count)) = hash_span(&slice) {
        anchor.start_line = Some(start + first_rel - 1);
        anchor.end_line = Some(start + last_rel - 1);
        anchor.span_lines = Some(count);
        anchor.content_hash = Some(hash);
    }
    anchor
}

pub(super) fn verdict(
    anchor: &CodeAnchor,
    status: AnchorStatus,
    detail: impl Into<String>,
    current_line: Option<u32>,
) -> AnchorVerification {
    AnchorVerification {
        anchor_id: anchor.id.clone(),
        node_id: anchor.node_id.clone(),
        file_path: anchor.file_path.clone(),
        symbol: anchor.symbol.clone(),
        status,
        detail: detail.into(),
        recorded_line: anchor.start_line,
        current_line,
        checked_at: Utc::now(),
    }
}

/// Check one [`CodeAnchor`] against `repo_root` as it exists now.
pub fn verify_anchor(anchor: &CodeAnchor, repo_root: &Path) -> AnchorVerification {
    if !repo_root.is_dir() {
        return verdict(
            anchor,
            AnchorStatus::Unverifiable,
            "Repository root is unavailable; no file absence can be inferred.",
            None,
        );
    }
    if let Some(hash) = &anchor.content_hash
        && !hash.starts_with(ANCHOR_HASH_PREFIX)
    {
        return verdict(
            anchor,
            AnchorStatus::Unverifiable,
            "Legacy or unknown anchor hash version; significant whitespace was not preserved. Re-anchor after reviewing the source.",
            None,
        );
    }
    let path = match confine_anchor_path(repo_root, &anchor.file_path) {
        Ok(p) => p,
        Err(reason) => {
            return verdict(
                anchor,
                AnchorStatus::Unverifiable,
                format!(
                    "`{}` rejected by repo confinement: {reason}.",
                    anchor.file_path
                ),
                None,
            );
        }
    };
    let Ok(exists) = path.try_exists() else {
        return verdict(
            anchor,
            AnchorStatus::Unverifiable,
            "Cannot determine whether the anchored path exists; source evidence is unavailable.",
            None,
        );
    };
    if !exists {
        return verdict(
            anchor,
            AnchorStatus::Missing,
            format!(
                "`{}` no longer exists under {}. Whatever this memory says about it cannot be checked against anything.",
                anchor.file_path,
                repo_root.display()
            ),
            None,
        );
    }

    let source = match read_confined_anchor_file(repo_root, &anchor.file_path) {
        Ok(text) => text,
        Err(reason) => {
            return verdict(
                anchor,
                AnchorStatus::Unverifiable,
                format!("`{}` exists but {reason}.", anchor.file_path),
                None,
            );
        }
    };

    if !anchor.is_verifiable() {
        let symbol_note = match anchor.symbol.as_deref() {
            Some(symbol) => match find_symbol_definition(&source, symbol)
                .or_else(|| find_symbol_anywhere(&source, symbol))
            {
                Some(line) => format!(" `{symbol}` is currently at line {line}."),
                None => format!(" `{symbol}` is not present in the file today."),
            },
            None => String::new(),
        };
        return verdict(
            anchor,
            AnchorStatus::Unverifiable,
            format!(
                "No content hash was recorded for this anchor, so it cannot be verified - it may well be correct.{symbol_note} Re-save this memory with an anchored symbol or line span to make it self-checking."
            ),
            None,
        );
    }

    let (Some(expected), Some(span_len_u32)) = (anchor.content_hash.as_deref(), anchor.span_lines)
    else {
        return verdict(
            anchor,
            AnchorStatus::Unverifiable,
            "Anchor is missing verification digest or span length.",
            None,
        );
    };
    let span_len = usize::try_from(span_len_u32).unwrap_or(usize::MAX);
    let normalized = normalize(&source);

    if normalized.len() >= span_len {
        let texts: Vec<&str> = normalized.iter().map(|(_, t)| *t).collect();

        if let Some(recorded) = anchor.start_line
            && let Some(idx) = normalized.iter().position(|(line, _)| *line == recorded)
            && let Some(window) = texts.get(idx..idx + span_len)
            && hash_normalized(window) == expected
        {
            return verdict(
                anchor,
                AnchorStatus::Verified,
                format!(
                    "Anchored content at `{}`{} still matches the v2 line-content fingerprint (not proof of the memory claim).",
                    anchor.file_path,
                    anchor
                        .symbol
                        .as_deref()
                        .map_or_else(String::new, |s| format!(" ({s})"))
                ),
                Some(recorded),
            );
        }

        // Tier 2: Direct symbol-definition jump (O(1) hash check before any scan).
        if let Some(symbol) = anchor.symbol.as_deref()
            && let Some(sym_line) = find_symbol_definition(&source, symbol)
            && let Some(idx) = normalized.iter().position(|(line, _)| *line == sym_line)
            && let Some(window) = texts.get(idx..idx + span_len)
            && hash_normalized(window) == expected
        {
            return verdict(
                anchor,
                AnchorStatus::Moved,
                format!(
                    "Anchored symbol `{symbol}` moved from line {} to line {sym_line} in `{}` with identical v2 content fingerprint.",
                    anchor
                        .start_line
                        .map_or_else(|| "?".to_string(), |l| l.to_string()),
                    anchor.file_path
                ),
                Some(sym_line),
            );
        }

        // Tier 3: Bounded relocation scan with strict 5ms wall-clock budget cap.
        let windows = texts.len() - span_len + 1;
        if windows <= MAX_RELOCATION_WINDOWS {
            let started = std::time::Instant::now();
            let budget = std::time::Duration::from_millis(RELOCATION_BUDGET_MS);
            for start in 0..windows {
                if start.trailing_zeros() >= 8 && started.elapsed() >= budget {
                    return verdict(
                        anchor,
                        AnchorStatus::Unverifiable,
                        format!(
                            "`{}` relocation scan exceeded {RELOCATION_BUDGET_MS}ms budget after {start}/{windows} windows; leaving anchor unverifiable.",
                            anchor.file_path
                        ),
                        None,
                    );
                }
                if texts
                    .get(start..start + span_len)
                    .is_some_and(|window| hash_normalized(window) == expected)
                {
                    let now_at = normalized.get(start).map_or(0, |(ln, _)| *ln);
                    return verdict(
                        anchor,
                        AnchorStatus::Moved,
                        format!(
                            "Anchored content is unchanged but moved from line {} to line {now_at} in `{}`. Only the recorded source span matches; this does not prove the memory claim.",
                            anchor
                                .start_line
                                .map_or_else(|| "?".to_string(), |l| l.to_string()),
                            anchor.file_path
                        ),
                        Some(now_at),
                    );
                }
            }
        } else {
            return verdict(
                anchor,
                AnchorStatus::Unverifiable,
                format!(
                    "`{}` has {} candidate positions, above the {MAX_RELOCATION_WINDOWS} scan limit, so relocation could not be ruled out. Not treating this as stale.",
                    anchor.file_path, windows
                ),
                None,
            );
        }
    }

    if let Some(symbol) = anchor.symbol.as_deref()
        && let Some(line) = find_symbol_definition(&source, symbol)
            .or_else(|| find_symbol_anywhere(&source, symbol))
    {
        return verdict(
            anchor,
            AnchorStatus::Drifted,
            format!(
                "`{symbol}` still exists in `{}` (now around line {line}) but its code has changed since this memory was written. Re-read the source before trusting this memory.",
                anchor.file_path
            ),
            Some(line),
        );
    }

    verdict(
        anchor,
        AnchorStatus::Missing,
        format!(
            "The code this memory was anchored to is no longer present in `{}`{}. Treat the memory as historical until it is re-checked.",
            anchor.file_path,
            anchor
                .symbol
                .as_deref()
                .map_or_else(String::new, |s| format!(", and `{s}` is gone too"))
        ),
        None,
    )
}
