use super::*;

/// The largest protected file the rejected-fix check reads. A larger one cannot be checked.
pub(super) const MAX_CHECK_BYTES: u64 = 16 * 1024 * 1024;

fn is_missing(err: &std::io::Error) -> bool {
    use std::io::ErrorKind::{InvalidFilename, NotADirectory, NotFound};
    matches!(err.kind(), NotFound | NotADirectory | InvalidFilename)
}

/// The bytes the check has to judge. `Ok(None)`: there is no file. `Err`: it cannot be checked.
pub(super) fn read_for_check(abs: &Path) -> Result<Option<Vec<u8>>, String> {
    use std::io::Read;
    match std::fs::metadata(abs) {
        Ok(meta) if !meta.is_file() => return Ok(None),
        Err(err) if is_missing(&err) => return Ok(None),
        Err(err) => return Err(err.to_string()),
        Ok(_) => {}
    }
    let mut bytes = Vec::new();
    std::fs::File::open(abs)
        .and_then(|file| file.take(MAX_CHECK_BYTES + 1).read_to_end(&mut bytes))
        .map_err(|err| err.to_string())?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_CHECK_BYTES {
        return Err(format!(
            "it is larger than the {} MiB the check reads",
            MAX_CHECK_BYTES / (1024 * 1024)
        ));
    }
    Ok(Some(bytes))
}

/// What a file that cannot be checked is remembered by, so that a change to it is still seen.
fn file_stamp(abs: &Path) -> String {
    let mut hasher = blake3::Hasher::new();
    match std::fs::File::open(abs).and_then(|mut file| std::io::copy(&mut file, &mut hasher)) {
        Ok(_) => hasher.finalize().to_hex().to_string(),
        Err(_) => "unreadable".to_string(),
    }
}

/// The hash and bytes a protected file is compared with after a call. `None`: there is no file.
pub(super) fn baseline_of(abs: &Path) -> Option<(String, Vec<u8>)> {
    match read_for_check(abs) {
        Ok(bytes) => bytes.map(|b| (blake3::hash(&b).to_hex().to_string(), b)),
        Err(_) => Some((file_stamp(abs), Vec::new())),
    }
}

/// A change to a protected file that cannot be checked holds Stop until it can be.
fn hold_unchecked(
    ledger: &mut TurnLedger,
    base: &str,
    rel: &str,
    why: &str,
    (file_len, file_mtime): (u64, Option<std::time::SystemTime>),
) -> Option<String> {
    let abs = Path::new(base).join(rel);
    let abs_key = canonical_abs_key(&abs);
    let stamp = file_stamp(&abs);
    // The last bytes that could be read stay, as the text a later version is compared with.
    let slot = ledger.effect_snapshots.entry(abs_key.clone()).or_default();
    let seen = std::mem::replace(&mut slot.blake3_hex, stamp.clone());
    rel.clone_into(&mut slot.rel_path);
    slot.abs_path.clone_from(&abs_key);
    slot.file_len = file_len;
    slot.file_mtime = file_mtime;
    if seen == stamp {
        return None;
    }
    if came_from_git(ledger, base, rel) {
        ledger.rejected_disk_debts.retain(|(k, _)| k != &abs_key);
        return None;
    }
    if !ledger
        .rejected_disk_debts
        .iter()
        .any(|(k, _)| k == &abs_key)
    {
        ledger.rejected_disk_debts.push((abs_key, rel.to_string()));
    }
    // First sight: no call to blame for it. The debt still holds Stop.
    if seen.is_empty() {
        return None;
    }
    push_unique(&mut ledger.edited, rel);
    Some(format!(
        "Vestige Effect Gate [OP-REJECTED-ALT]: `{rel}` changed and cannot be checked for a rejected value ({why}). Your file was not changed. Restore it or make it checkable before finishing."
    ))
}

/// The rejected-fix check on the file as the edit would leave it: the edit alone can hold too
/// little of a rejected fix to be recognized. A protected file that cannot be read is refused.
pub(super) fn check_file_after_edit(
    storage: &Storage,
    norm_file: &str,
    candidate: &str,
    file_cwd: &str,
    tool_input: &Value,
) -> Option<String> {
    let base = find_git_root_for(file_cwd).unwrap_or_else(|| file_cwd.to_string());
    if base.trim().is_empty() {
        return None;
    }
    let before = match read_for_check(&Path::new(&base).join(norm_file)) {
        Ok(bytes) => String::from_utf8_lossy(&bytes?).into_owned(),
        Err(why) => {
            let cand = candidate.trim().trim_start_matches("./").replace('\\', "/");
            let protected = compute_active_decision_why_files(storage, &RepoScope::new(file_cwd))
                .ok() // SILENT-OK: an unreadable list counts the file as protected
                .is_none_or(|files| files.iter().any(|f| f == norm_file || f == &cand));
            return protected.then(|| {
                format!(
                    "Vestige Counterfactual Gate [OP-REJECTED-ALT]: `{norm_file}` cannot be checked for a rejected value ({why}); failing closed."
                )
            });
        }
    };
    let after = file_after_edit(&before, tool_input)?;
    check_counterfactual_rejected_alternatives(
        storage,
        norm_file,
        candidate,
        Some(&before),
        Some(&after),
        file_cwd,
    )
}

pub(super) fn verify_effect_snapshots(
    ledger: &mut TurnLedger,
    storage: &Storage,
    cwd: &str,
    force_full_hash: bool,
) -> Vec<String> {
    let repo = RepoScope::new(cwd);
    let base = repo.raw_root().unwrap_or(cwd);
    if base.trim().is_empty() {
        return Vec::new();
    }
    let protected_files = match active_decision_why_cached_with_scope(storage, &repo) {
        Ok((files, _)) => files,
        Err(why) => return vec![why],
    };
    let mut retired_cache: Option<HashSet<String>> = None;
    let mut alerts = Vec::new();
    for rel in protected_files {
        let abs = Path::new(base).join(&rel);
        let meta = std::fs::metadata(&abs);
        if meta.as_ref().is_ok_and(|m| !m.is_file()) || meta.as_ref().is_err_and(is_missing) {
            continue;
        }
        let (file_len, file_mtime) = meta.map_or((0, None), |m| (m.len(), m.modified().ok())); // SILENT-OK: with no time the file is read again
        let fast_key = normalize_repo_tag_path(&abs.to_string_lossy());
        if !force_full_hash
            && file_mtime.is_some()
            && let Some(prev) = ledger.effect_snapshots.get(&fast_key)
            && prev.rel_path == rel
            && prev.file_len == file_len
            && prev.file_mtime == file_mtime
            && !ledger
                .rejected_disk_debts
                .iter()
                .any(|(k, _)| k == &prev.abs_path)
        {
            continue;
        }
        let cur_bytes = match read_for_check(&abs) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => continue,
            Err(why) => {
                let stat = (file_len, file_mtime);
                alerts.extend(hold_unchecked(ledger, base, &rel, &why, stat));
                continue;
            }
        };
        let abs_key = canonical_abs_key(&abs);
        let cur_hex = blake3::hash(&cur_bytes).to_hex().to_string();
        let has_disk_debt = ledger
            .rejected_disk_debts
            .iter()
            .any(|(k, _)| k == &abs_key);
        let retired_ref = if retired_cache.is_none() {
            retired_cache = storage.superseded_node_ids().ok();
            retired_cache.as_ref()
        } else {
            retired_cache.as_ref()
        };
        let Some(prev_snap) = ledger.effect_snapshots.get(&abs_key).cloned() else {
            let cur_s = String::from_utf8_lossy(&cur_bytes);
            if check_counterfactual_rejected_alternatives_with_scope(
                storage,
                &rel,
                &rel,
                None,
                cur_s.trim(),
                &repo,
                retired_ref,
            )
            .is_some()
                && !came_from_git(ledger, base, &rel)
            {
                if !has_disk_debt {
                    ledger
                        .rejected_disk_debts
                        .push((abs_key.clone(), rel.clone()));
                }
            } else {
                ledger.rejected_disk_debts.retain(|(k, _)| k != &abs_key);
            }
            ledger.effect_snapshots.insert(
                abs_key.clone(),
                FileEffectSnapshot {
                    rel_path: rel,
                    abs_path: abs_key,
                    blake3_hex: cur_hex,
                    bytes: cur_bytes,
                    file_len,
                    file_mtime,
                },
            );
            continue;
        };
        if prev_snap.abs_path != abs_key {
            continue;
        }
        if prev_snap.blake3_hex == cur_hex {
            if let Some(slot) = ledger.effect_snapshots.get_mut(&abs_key) {
                slot.file_len = file_len;
                slot.file_mtime = file_mtime;
            }
            if has_disk_debt {
                let cur_s = String::from_utf8_lossy(&cur_bytes);
                if check_counterfactual_rejected_alternatives_with_scope(
                    storage,
                    &rel,
                    &rel,
                    None,
                    cur_s.trim(),
                    &repo,
                    retired_ref,
                )
                .is_none()
                {
                    ledger.rejected_disk_debts.retain(|(k, _)| k != &abs_key);
                }
            }
            continue;
        }
        if came_from_git(ledger, base, &rel) {
            continue;
        }
        push_unique(&mut ledger.edited, &rel);
        ledger.note_edit_root(&rel, find_git_root_for(base));
        let old_s = String::from_utf8_lossy(&prev_snap.bytes);
        let new_s = String::from_utf8_lossy(&cur_bytes);
        if let Some(deny) = check_counterfactual_rejected_alternatives_with_scope(
            storage,
            &rel,
            &rel,
            Some(&old_s),
            new_s.trim(),
            &repo,
            retired_ref,
        ) {
            // Never write the user's file: the change may be their own work or a branch switch.
            // The debt holds Stop until the value is gone.
            if came_from_git(ledger, base, &rel) {
                ledger.rejected_disk_debts.retain(|(k, _)| k != &abs_key);
            } else {
                if !has_disk_debt {
                    ledger
                        .rejected_disk_debts
                        .push((abs_key.clone(), rel.clone()));
                }
                alerts.push(format!(
                    "Vestige Effect Gate [OP-REJECTED-ALT]: `{rel}` now contains a rejected value. Your file was not changed. Remove the value before finishing. {deny}"
                ));
            }
        } else if has_disk_debt
            && check_counterfactual_rejected_alternatives_with_scope(
                storage,
                &rel,
                &rel,
                None,
                new_s.trim(),
                &repo,
                retired_ref,
            )
            .is_none()
        {
            ledger.rejected_disk_debts.retain(|(k, _)| k != &abs_key);
        }
        ledger.effect_snapshots.insert(
            abs_key.clone(),
            FileEffectSnapshot {
                rel_path: rel,
                abs_path: abs_key,
                blake3_hex: cur_hex,
                bytes: cur_bytes,
                file_len,
                file_mtime,
            },
        );
    }
    alerts
}

pub(super) fn is_shell_path_boundary(b: u8) -> bool {
    b.is_ascii_whitespace()
        || matches!(
            b,
            b'\'' | b'"' | b';' | b'|' | b'&' | b'(' | b')' | b'>' | b'<' | b',' | b'='
        )
}

pub(super) fn is_known_script_or_file_writer_cmd(
    cmd: &super::super::shell_ast::ParsedCommand,
) -> bool {
    let Some(first) = cmd.words.first() else {
        return false;
    };
    let exe = super::super::shell_ast::exe_basename(first);
    match exe.as_str() {
        // `sed -n` and `sed 's/a/b/'` without `-i` only read/print to stdout; only `-i`/`--in-place` mutates files.
        "sed" => cmd.words.iter().skip(1).any(|a| {
            a == "-i" || a == "--in-place" || a.starts_with("-i") || a.starts_with("--in-place=")
        }),
        "perl" => cmd.words.iter().skip(1).any(|a| {
            a == "-i" || a == "-pi" || a.starts_with("-i") || a.starts_with("-pi") || a == "-e"
        }),
        "tee" | "patch" | "python" | "python3" | "py" | "node" | "ruby" | "set-content"
        | "out-file" | "add-content" | "pwsh" | "powershell" => true,
        _ => false,
    }
}

pub(super) fn extract_shell_write_candidates_fast(
    cmd: &str,
    cwd: &str,
    protected_files: &[String],
    matcher: Option<&daachorse::DoubleArrayAhoCorasick<u32>>,
    repo_opt: Option<&RepoScope>,
) -> (Vec<String>, bool) {
    let analysis = super::super::shell_ast::analyze_shell(cmd);
    let mut targets = super::super::shell_ast::write_targets_from_analysis(&analysis);
    let has_ast_writer = analysis
        .simple_commands
        .iter()
        .any(is_known_script_or_file_writer_cmd);
    let has_shell_writer = !targets.is_empty()
        || analysis.parse_failed
        || analysis.has_dynamic_write
        || has_ast_writer;
    let mut hidden_var = false;
    if has_shell_writer {
        // Detect redirection or sed/perl/PowerShell/tee target hidden in a variable (`> "$f"`, `>$f`, `-Path $f`, `sed -i ... $f`).
        let is_var_ref = |raw: &str| -> bool {
            let c = raw.trim_matches(['"', '\'', ';', ')', '(', ',']);
            c.starts_with('$') || c.starts_with("${")
        };
        let is_temp_or_log_var = |raw: &str| -> bool {
            let name = raw
                .trim_matches(['"', '\'', ';', ')', '(', ','])
                .trim_start_matches('$')
                .trim_matches(['{', '}'])
                .to_ascii_uppercase();
            matches!(
                name.as_str(),
                "TMP" | "TEMP" | "TMPDIR" | "TMPFILE" | "TEMPFILE" | "LOG" | "LOGFILE"
            ) || name.ends_with("_TMP")
                || name.ends_with("_TMPFILE")
                || name.ends_with("_LOG")
                || name.ends_with("_LOGFILE")
        };
        let is_suspicious_var = |raw: &str| is_var_ref(raw) && !is_temp_or_log_var(raw);
        let mut unquoted = String::with_capacity(cmd.len());
        let (mut in_s, mut in_d, mut esc) = (false, false, false);
        for ch in cmd.chars() {
            if esc {
                esc = false;
                if !in_s && !in_d {
                    unquoted.push(ch);
                }
                continue;
            }
            if ch == '\\' && !in_s {
                esc = true;
                if !in_d {
                    unquoted.push(ch);
                }
                continue;
            }
            if ch == '\'' && !in_d {
                in_s = !in_s;
                unquoted.push(' ');
                continue;
            }
            if ch == '"' && !in_s {
                in_d = !in_d;
                continue;
            }
            if !in_s {
                unquoted.push(ch);
            }
        }
        let toks: Vec<&str> = unquoted.split_whitespace().collect();
        for tok in &toks {
            if let Some(pos) = tok.find('>') {
                let rhs = tok
                    .get(pos + 1..)
                    .unwrap_or("")
                    .trim_start_matches(['>', '|', '&']);
                if !rhs.is_empty() && is_suspicious_var(rhs) {
                    hidden_var = true;
                }
            }
        }
        for w in toks.windows(2) {
            if let [op, arg] = w {
                let op_low = op.to_ascii_lowercase();
                if (matches!(
                    op_low.as_str(),
                    ">" | ">>" | ">|" | "1>" | "tee" | "-path" | "-literalpath" | "-filepath"
                ) || op.ends_with('>'))
                    && is_suspicious_var(arg)
                {
                    hidden_var = true;
                }
            }
        }
        for sc in &analysis.simple_commands {
            let Some(first) = sc.words.first() else {
                continue;
            };
            let exe = super::super::shell_ast::exe_basename(first);
            let is_inplace = match exe.as_str() {
                "sed" => sc.words.iter().skip(1).any(|a| {
                    a == "-i"
                        || a == "--in-place"
                        || a.starts_with("-i")
                        || a.starts_with("--in-place=")
                }),
                "perl" => sc.words.iter().skip(1).any(|a| {
                    a == "-i" || a == "-pi" || a.starts_with("-i") || a.starts_with("-pi")
                }),
                _ => false,
            };
            if is_inplace
                && let Some(last) = sc.words.iter().skip(1).rev().find(|w| !w.starts_with('-'))
                && is_var_ref(last)
            {
                hidden_var = true;
            }
        }
        if !protected_files.is_empty() {
            let cmd_slash = cmd.replace('\\', "/");
            let bytes = cmd_slash.as_bytes();
            let owned_matcher;
            let ac = if let Some(m) = matcher {
                Some(m)
            } else {
                owned_matcher = build_protected_files_matcher(protected_files);
                owned_matcher.as_deref()
            };
            if let Some(ac) = ac {
                for m in ac.find_overlapping_iter(&cmd_slash) {
                    let start = m.start();
                    let end = m.end();
                    let left_ok = start == 0
                        || bytes
                            .get(start.saturating_sub(1))
                            .is_some_and(|&b| is_shell_path_boundary(b) || b == b'/');
                    let right_ok = end == bytes.len()
                        || bytes.get(end).is_some_and(|&b| is_shell_path_boundary(b));
                    if left_ok
                        && right_ok
                        && let Some(pf) = protected_files.get(m.value() as usize)
                        && !targets.iter().any(|x| x == pf)
                    {
                        targets.push(pf.clone());
                    }
                }
            }
            // Match cwd-relative suffixes when running a script writer from a subdirectory.
            let subdir_prefix = if cwd.trim().is_empty() {
                None
            } else {
                find_git_root_for(&canonicalize_deepest_path(cwd)).and_then(|root| {
                    let cwd_canon = canonicalize_deepest_path(cwd);
                    strip_dir_prefix_rel(&cwd_canon, &root).filter(|r| !r.is_empty())
                })
            };
            if let Some(prefix) = subdir_prefix {
                let pfx = format!("{}/", prefix.trim_end_matches('/'));
                let sub_pairs: Vec<(String, String)> = protected_files
                    .iter()
                    .filter_map(|pf| {
                        pf.strip_prefix(&pfx)
                            .filter(|s| !s.is_empty())
                            .map(|s| (s.to_string(), pf.clone()))
                    })
                    .collect();
                if !sub_pairs.is_empty() {
                    let sub_names: Vec<String> = sub_pairs.iter().map(|(s, _)| s.clone()).collect();
                    if let Some(sub_ac) = build_protected_files_matcher(&sub_names) {
                        for m in sub_ac.find_overlapping_iter(&cmd_slash) {
                            let start = m.start();
                            let end = m.end();
                            let left_ok = start == 0
                                || bytes
                                    .get(start.saturating_sub(1))
                                    .is_some_and(|&b| is_shell_path_boundary(b) || b == b'/');
                            let right_ok = end == bytes.len()
                                || bytes.get(end).is_some_and(|&b| is_shell_path_boundary(b));
                            if left_ok
                                && right_ok
                                && let Some((_, full_pf)) = sub_pairs.get(m.value() as usize)
                                && !targets.iter().any(|x| x == full_pf)
                            {
                                targets.push(full_pf.clone());
                            }
                        }
                    }
                }
            }
            // Only resolve tokens containing `..` (e.g., `src/sub/../file.rs`) through the filesystem.
            if cmd_slash.contains("..") {
                let owned_repo;
                let repo = if let Some(r) = repo_opt {
                    r
                } else {
                    owned_repo = RepoScope::new(cwd);
                    &owned_repo
                };
                let resolved_dotdot: HashSet<String> = cmd_slash
                    .split(|c: char| {
                        c.is_ascii_whitespace() || (c.is_ascii() && is_shell_path_boundary(c as u8))
                    })
                    .filter(|t| t.contains(".."))
                    .map(|t| repo.normalize_path(t.trim_start_matches("./"), cwd))
                    .filter(|t| !t.is_empty())
                    .collect();
                if !resolved_dotdot.is_empty() {
                    for pf in protected_files {
                        if !targets.iter().any(|x| x == pf) && resolved_dotdot.contains(pf) {
                            targets.push(pf.clone());
                        }
                    }
                }
            }
        }
    }
    (targets, hidden_var)
}

#[cfg(test)]
#[path = "snapshots/tests.rs"]
mod tests;
