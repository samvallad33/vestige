use super::*;

pub(super) fn check_vestige_cli_tamper(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        if !matches!(seg.exe.as_str(), "vestige" | "vestige-mcp" | "vestige-cli") {
            continue;
        }
        let before_dd = seg
            .args
            .split(|a| a == "--")
            .next()
            .unwrap_or(seg.args.as_slice());
        let takes_global_val = |a: &str| {
            matches!(
                a.to_ascii_lowercase().as_str(),
                "--data-dir" | "-d" | "--config" | "-c" | "--color" | "--log-level" | "--format"
            )
        };
        let takes_sub_val = |a: &str| {
            matches!(
                a.to_ascii_lowercase().as_str(),
                "--data-dir"
                    | "-d"
                    | "--config"
                    | "-c"
                    | "--color"
                    | "--reason"
                    | "--note"
                    | "--format"
                    | "--scope"
                    | "--file"
                    | "--tags"
                    | "--source"
            )
        };
        let mut idx = 0usize;
        let mut saw_help = false;
        while let Some(arg) = before_dd.get(idx) {
            if matches!(arg.as_str(), "--help" | "-h") {
                saw_help = true;
                break;
            }
            if !arg.starts_with('-') {
                break;
            }
            idx += if takes_global_val(arg) && !arg.contains('=') {
                2
            } else {
                1
            };
        }
        if saw_help {
            continue;
        }
        let sub = before_dd
            .get(idx)
            .map_or_default(|s| s.to_ascii_lowercase());
        let rest = before_dd.get(idx + 1..).unwrap_or(&[]);
        let mut ridx = 0usize;
        let mut rest_has_help = false;
        while let Some(arg) = rest.get(ridx) {
            if matches!(arg.as_str(), "--help" | "-h") {
                rest_has_help = true;
                break;
            }
            ridx += if takes_sub_val(arg) && !arg.contains('=') {
                2
            } else {
                1
            };
        }
        if rest_has_help {
            continue;
        }
        if sub == "uninstall" {
            return Some(
                "Agent invocation of `vestige uninstall` is blocked (OP-005): removing Vestige hooks requires the owner."
                    .into(),
            );
        }
        if sub == "init"
            && rest.iter().any(|a| {
                matches!(
                    a.to_ascii_lowercase().as_str(),
                    "--uninstall" | "--remove" | "--disable"
                )
            })
        {
            return Some(
                "Agent invocation of `vestige init --uninstall` is blocked (OP-005): removing Vestige hooks requires the owner."
                    .into(),
            );
        }
        if sub == "ingest" || sub == "import" {
            return Some(format!(
                "Agent invocation of `vestige {sub}` is blocked (OP-005): direct store ingestion bypasses guarded MCP memory gates."
            ));
        }
        if sub == "lease" && rest.iter().any(|a| a.eq_ignore_ascii_case("clear")) {
            return Some(
                "Agent invocation of `vestige lease clear` is blocked (OP-005): clearing owner execution leases requires the owner."
                    .into(),
            );
        }
        if sub == "approve-rule" {
            return Some(
                "Agent invocation of `vestige approve-rule` is blocked (OP-005): only the owner can turn a proposed rule into an enforced one, in an interactive terminal."
                    .into(),
            );
        }
        if sub == "waive" {
            return Some(
                "Agent invocation of `vestige waive` is blocked (OP-005): waiving active Vestige debts requires the human owner in an interactive terminal."
                    .into(),
            );
        }
    }
    None
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub(super) struct OfflineRejectedAlt {
    pub(super) token: String,
    #[serde(default)]
    pub(super) why: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub(super) struct OfflineLesson {
    pub(super) id: String,
    pub(super) file: String,
    #[serde(default)]
    pub(super) invariant: String,
    #[serde(default)]
    pub(super) rejected: Vec<OfflineRejectedAlt>,
    #[serde(default)]
    pub(super) repo_roots: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub(super) struct OfflineLessonsFile {
    pub(super) version: u32,
    pub(super) mac_hex: String,
    pub(super) lessons: Vec<OfflineLesson>,
}

pub(super) fn load_verified_offline_lessons(
    data_dir: &Path,
) -> Result<Option<Vec<OfflineLesson>>, String> {
    let lessons_path = data_dir.join("rules").join("offline_lessons.json");
    let raw = match fs::read(&lessons_path) {
        Ok(b) => b,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(format!(
                "offline lessons file unreadable ({}): {err}",
                lessons_path.display()
            ));
        }
    };
    let key_path = data_dir.join("rules").join("offline.key");
    let key_bytes = fs::read(&key_path).map_err(|err| {
        format!(
            "offline lessons MAC key missing/unreadable ({}): {err}",
            key_path.display()
        )
    })?;
    let key_32: [u8; 32] = key_bytes.as_slice().try_into().map_err(|_| {
        format!(
            "offline lessons MAC key invalid length (expected 32 bytes, got {})",
            key_bytes.len()
        )
    })?;

    let raw_val: Value = serde_json::from_slice(&raw)
        .map_err(|err| format!("corrupt offline_lessons.json: {err}"))?;
    let parsed: OfflineLessonsFile = serde_json::from_slice(&raw)
        .map_err(|err| format!("invalid offline_lessons.json schema: {err}"))?;
    if parsed.version != 1 {
        return Err(format!(
            "unsupported offline_lessons.json version: {}",
            parsed.version
        ));
    }
    let mac_hex = parsed.mac_hex.trim();
    if mac_hex.len() != 64 || !mac_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("invalid offline_lessons.json mac_hex format".into());
    }
    let mac_lower = mac_hex.to_ascii_lowercase();

    let lessons_val = raw_val
        .get("lessons")
        .ok_or_else(|| "offline_lessons.json missing lessons field".to_string())?;
    let mut canonical_str = String::new();
    write_canonical_json(lessons_val, &mut canonical_str, false);
    let mac_canonical = blake3::keyed_hash(&key_32, canonical_str.as_bytes()).to_hex();
    let struct_bytes = serde_json::to_vec(&parsed.lessons)
        .map_err(|err| format!("serialize offline lessons failed: {err}"))?;
    let mac_struct = blake3::keyed_hash(&key_32, &struct_bytes).to_hex();

    if !ct_eq_hex_digest(mac_canonical.as_bytes(), mac_lower.as_bytes())
        && !ct_eq_hex_digest(mac_struct.as_bytes(), mac_lower.as_bytes())
    {
        return Err("offline_lessons.json BLAKE3 MAC verification failed (tampered)".into());
    }
    Ok(Some(parsed.lessons))
}

pub(super) fn find_git_root_dir(start: &Path) -> Option<PathBuf> {
    let mut cur = Some(start);
    for _ in 0..16 {
        let dir = cur?;
        if dir.join(".git").exists() {
            return Some(dir.to_path_buf());
        }
        cur = dir.parent();
    }
    None
}

pub(super) fn path_matches_lesson_file(
    candidate: &str,
    lesson_file: &str,
    cwd: Option<&str>,
    git_root: Option<&str>,
) -> bool {
    let lesson_norm = strip_windows_verbatim_prefix(&lesson_file.trim().replace('\\', "/"))
        .trim_start_matches("./")
        .trim_start_matches('/')
        .to_ascii_lowercase();
    if lesson_norm.is_empty() {
        return false;
    }
    let cand_full = lexical_normalize_path(candidate, cwd).to_ascii_lowercase();
    let cand_clean = cand_full.trim_start_matches("./");
    if cand_clean == lesson_norm || cand_clean.ends_with(&format!("/{lesson_norm}")) {
        return true;
    }
    if let Some(root) = git_root {
        let root_norm = lexical_normalize_path(root, Some("."))
            .trim_end_matches('/')
            .to_ascii_lowercase();
        if let Some(rel) = cand_full.strip_prefix(&format!("{root_norm}/"))
            && rel == lesson_norm
        {
            return true;
        }
    }
    if let Some(base) = cwd {
        let base_norm = lexical_normalize_path(base, Some("."))
            .trim_end_matches('/')
            .to_ascii_lowercase();
        if let Some(rel) = cand_full.strip_prefix(&format!("{base_norm}/"))
            && rel == lesson_norm
        {
            return true;
        }
    }
    false
}

fn strip_comments_for_lesson_scan(text: &str) -> String {
    let no_blocks = crate::owasp_testlock::strip_comments_for_test_scan(text);
    no_blocks
        .lines()
        .map(|line| {
            let no_slash = strip_slash_line_comment(line);
            let trimmed = no_slash.trim_start();
            if trimmed.starts_with('#')
                && !trimmed.starts_with("#[")
                && !trimmed.starts_with("#![")
            {
                ""
            } else {
                no_slash
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn contains_lesson_token_bounded(haystack: &str, needle: &str) -> bool {
    let is_ident_char = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '$';
    let is_ident_only = !needle.is_empty() && needle.chars().all(is_ident_char);
    if !is_ident_only {
        return haystack.contains(needle);
    }
    haystack.match_indices(needle).any(|(at, _)| {
        let before_ok = haystack
            .get(..at)
            .unwrap_or("")
            .chars()
            .next_back()
            .is_none_or(|c| !is_ident_char(c));
        let after_ok = haystack
            .get(at + needle.len()..)
            .unwrap_or("")
            .chars()
            .next()
            .is_none_or(|c| !is_ident_char(c));
        before_ok && after_ok
    })
}

fn is_non_mutating_or_staging_seg(seg: &ParsedSeg) -> bool {
    if matches!(
        seg.exe.as_str(),
        "cat" | "head" | "tail" | "grep" | "rg" | "ripgrep" | "ls" | "stat" | "wc" | "file"
            | "less" | "more" | "echo" | "printf"
    ) {
        return true;
    }
    if seg.exe == "git" {
        let sub = seg
            .args
            .iter()
            .find(|a| !a.starts_with('-'))
            .map(|s| s.to_ascii_lowercase());
        return matches!(
            sub.as_deref(),
            Some(
                "add"
                    | "status"
                    | "diff"
                    | "log"
                    | "show"
                    | "blame"
                    | "ls-files"
                    | "rev-parse"
                    | "cat-file"
                    | "grep"
            )
        );
    }
    false
}

pub(super) fn check_offline_lessons(
    req: &EvalReq,
    data_dir: &Path,
    is_write: bool,
    effective_is_shell: bool,
) -> Option<(&'static str, String)> {
    let is_mutating =
        is_mutating_hook_tool(&req.tool_name, req.command.as_deref(), req.cwd.as_deref());
    let lessons = match load_verified_offline_lessons(data_dir) {
        Ok(Some(items)) => items,
        Ok(None) => return None,
        Err(err) => {
            if is_mutating {
                return Some((
                    "OP-OFFLINE-CORRUPT",
                    format!("Offline lessons verification failed closed: {err}"),
                ));
            }
            return None;
        }
    };
    if !is_mutating || lessons.is_empty() {
        return None;
    }

    let git_root_owned = req
        .cwd
        .as_deref()
        .and_then(|c| find_git_root_dir(Path::new(c)))
        .map(|p| p.to_string_lossy().into_owned());
    let git_root = git_root_owned.as_deref();
    let cur_root_norm = git_root.or(req.cwd.as_deref()).map(|p| {
        let canon = fs::canonicalize(p)
            .map_or_else(|_| p.to_string(), |c| c.to_string_lossy().into_owned());
        let norm = strip_windows_verbatim_prefix(&lexical_normalize_path(&canon, Some(".")))
            .trim_end_matches('/')
            .to_string();
        if cfg!(windows) {
            norm.to_ascii_lowercase()
        } else {
            norm
        }
    });
    let lesson_matches_repo = |lesson: &OfflineLesson| -> bool {
        if lesson.repo_roots.is_empty() {
            return true;
        }
        let Some(ref cur) = cur_root_norm else {
            return true;
        };
        lesson.repo_roots.iter().any(|r| {
            let clean = strip_windows_verbatim_prefix(&r.trim().replace('\\', "/"));
            let norm = if cfg!(windows) {
                clean.trim_end_matches('/').to_ascii_lowercase()
            } else {
                clean.trim_end_matches('/').to_string()
            };
            norm == *cur
        })
    };

    if is_write {
        let new_text = req.new_text.as_deref().unwrap_or("");
        let old_text = req.old_text.as_deref().unwrap_or("");
        if !new_text.is_empty() {
            let new_code = strip_comments_for_lesson_scan(new_text);
            let old_code = strip_comments_for_lesson_scan(old_text);
            for cand_fp in req.all_paths() {
                for lesson in &lessons {
                    if !lesson_matches_repo(lesson)
                        || !path_matches_lesson_file(
                            cand_fp,
                            &lesson.file,
                            req.cwd.as_deref(),
                            git_root,
                        )
                    {
                        continue;
                    }
                    for alt in &lesson.rejected {
                        let tok = alt.token.as_str();
                        if tok.trim().is_empty() {
                            continue;
                        }
                        if contains_lesson_token_bounded(&new_code, tok)
                            && !contains_lesson_token_bounded(&old_code, tok)
                        {
                            let reason_txt = if alt.why.trim().is_empty() {
                                lesson.invariant.as_str()
                            } else {
                                alt.why.as_str()
                            };
                            return Some((
                                "OP-REJECTED-ALT",
                                format!(
                                    "Offline lesson {} blocked previously rejected value `{tok}` in `{}`. Avoid `{tok}` because: {reason_txt} (invariant: {})",
                                    lesson.id, lesson.file, lesson.invariant
                                ),
                            ));
                        }
                    }
                }
            }
        }
    }

    if effective_is_shell
        && let Some(raw_cmd) = req.command.as_deref()
        && !is_strictly_readonly_shell_in_cwd(raw_cmd, req.cwd.as_deref(), req.data_dir.as_deref())
    {
        let is_ps = is_powershell_tool(&req.tool_name);
        let stripped = strip_shell_comment_for_dialect(raw_cmd, is_ps);
        let segs = parse_shell_commands_for_dialect(&stripped, is_ps);
        let mut eff_cwd = req.cwd.clone();
        for seg in &segs {
            if matches!(seg.exe.as_str(), "cd" | "pushd" | "set-location" | "sl")
                && let Some(target) = seg
                    .args
                    .iter()
                    .find(|a| !a.starts_with('-') && !a.trim().is_empty())
            {
                eff_cwd = Some(lexical_normalize_path(target, eff_cwd.as_deref()));
                continue;
            }
            if is_non_mutating_or_staging_seg(seg) {
                continue;
            }
            let tokens = tokenize_shell_segment_for_dialect(&seg.raw, is_ps);
            for lesson in &lessons {
                if !lesson_matches_repo(lesson) {
                    continue;
                }
                let targets_lesson = tokens.iter().any(|tok| {
                    tok.split(|c: char| {
                        matches!(
                            c,
                            '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '=' | '`'
                        ) || c.is_whitespace()
                    })
                    .any(|sub| {
                        let cleaned = sub.trim_matches(['>', '<']);
                        !cleaned.is_empty()
                            && (path_matches_lesson_file(
                                cleaned,
                                &lesson.file,
                                eff_cwd.as_deref(),
                                git_root,
                            ) || path_matches_lesson_file(
                                cleaned,
                                &lesson.file,
                                req.cwd.as_deref(),
                                git_root,
                            ))
                    })
                });
                if !targets_lesson {
                    continue;
                }
                for alt in &lesson.rejected {
                    let tok = alt.token.as_str();
                    if tok.trim().is_empty() {
                        continue;
                    }
                    if contains_lesson_token_bounded(&seg.raw, tok) {
                        let reason_txt = if alt.why.trim().is_empty() {
                            lesson.invariant.as_str()
                        } else {
                            alt.why.as_str()
                        };
                        return Some((
                            "OP-REJECTED-ALT",
                            format!(
                                "Offline lesson {} blocked previously rejected value `{tok}` targeting `{}` via shell. Avoid `{tok}` because: {reason_txt} (invariant: {})",
                                lesson.id, lesson.file, lesson.invariant
                            ),
                        ));
                    }
                }
            }
        }
    }

    None
}
