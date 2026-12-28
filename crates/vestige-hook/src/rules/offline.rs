//! Signed offline copy of the rules, shown to agents when the server is down.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OfflineRuleContextItem {
    pub id: String,
    pub node_type: String,
    pub content: String,
    pub enforced: bool,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub repo_roots: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OfflineRulesContextEnvelope {
    pub version: u32,
    pub mac_hex: String,
    pub items: Vec<OfflineRuleContextItem>,
}

pub fn rules_context_path(data_dir: &Path) -> PathBuf {
    data_dir.join("rules").join("rules_context.json")
}

pub fn write_offline_rules_context_with_key(
    data_dir: &Path,
    key: &[u8; 32],
    items: &[OfflineRuleContextItem],
) -> Result<(), String> {
    let rules_dir = data_dir.join("rules");
    fs::create_dir_all(&rules_dir).map_err(|e| format!("create rules dir failed: {e}"))?;
    let canonical =
        serde_json::to_vec(items).map_err(|e| format!("serialize rules context failed: {e}"))?;
    let mac_hex = blake3::keyed_hash(key, &canonical).to_hex().to_string();
    let env = OfflineRulesContextEnvelope {
        version: 1,
        mac_hex,
        items: items.to_vec(),
    };
    let encoded = serde_json::to_vec_pretty(&env)
        .map_err(|e| format!("encode rules context envelope failed: {e}"))?;
    let dest = rules_context_path(data_dir);
    let tmp = rules_dir.join(format!("rules_context.json.tmp.{}", std::process::id()));
    fs::write(&tmp, encoded).map_err(|e| format!("write {} failed: {e}", tmp.display()))?;
    if fs::rename(&tmp, &dest).is_err() {
        let _ = fs::remove_file(&dest); // SILENT-OK: the rename right after reports the failure
        fs::rename(&tmp, &dest).map_err(|e| format!("rename {} failed: {e}", dest.display()))?;
    }
    Ok(())
}

pub fn load_offline_rules_context(data_dir: &Path) -> Result<Vec<OfflineRuleContextItem>, String> {
    let path = rules_context_path(data_dir);
    let raw = match fs::read(&path) {
        Ok(b) => b,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(format!(
                "OP-RULES-CORRUPT: read {} failed: {err}",
                path.display()
            ));
        }
    };
    let key_path = data_dir.join("rules").join("offline.key");
    let key_bytes = fs::read(&key_path).map_err(|e| {
        format!(
            "OP-RULES-CORRUPT: missing or unreadable {}: {e}",
            key_path.display()
        )
    })?;
    if key_bytes.len() != 32 {
        return Err(format!(
            "OP-RULES-CORRUPT: invalid offline.key length {} bytes",
            key_bytes.len()
        ));
    }
    let mut key_arr = [0u8; 32];
    key_arr.copy_from_slice(&key_bytes);
    let env: OfflineRulesContextEnvelope = serde_json::from_slice(&raw)
        .map_err(|e| format!("OP-RULES-CORRUPT: invalid {}: {e}", path.display()))?;
    let canonical = serde_json::to_vec(&env.items)
        .map_err(|e| format!("OP-RULES-CORRUPT: serialize items failed: {e}"))?;
    let expected_hex = blake3::keyed_hash(&key_arr, &canonical)
        .to_hex()
        .to_string();
    if env.mac_hex != expected_hex {
        return Err("OP-RULES-CORRUPT: rules_context.json MAC signature mismatch".to_string());
    }
    Ok(env.items)
}

pub(super) fn norm_repo_str(raw: &str) -> String {
    let mut s = raw.trim().replace('\\', "/");
    while let Some(rest) = s.strip_prefix("//?/") {
        s = rest.to_string();
    }
    while s.len() > 1 && s.ends_with('/') {
        s.pop();
    }
    s.to_ascii_lowercase()
}

pub(super) fn is_generic_ws_seg(seg: &str) -> bool {
    matches!(
        seg,
        "users"
            | "home"
            | "worktrees"
            | "documents"
            | "projects"
            | "repos"
            | "src"
            | "tmp"
            | "temp"
            | "desktop"
            | "downloads"
            | "bridge"
    )
}

pub(super) fn collect_ws_names_and_paths(cwd: &str) -> (Vec<String>, Vec<String>) {
    let mut names = Vec::new();
    let mut paths = Vec::new();
    let add_norm = |norm: &str, names: &mut Vec<String>, paths: &mut Vec<String>| {
        if norm.is_empty() {
            return;
        }
        let segs: Vec<&str> = norm.split('/').filter(|s| !s.is_empty()).collect();
        if segs.len() >= 2
            && segs
                .get(segs.len() - 2)
                .is_some_and(|p| *p == "users" || *p == "home")
        {
            return;
        }
        if !paths.iter().any(|p| p == norm) {
            paths.push(norm.to_string());
        }
        if let Some(&leaf) = segs.last()
            && leaf.len() >= 3
            && !is_generic_ws_seg(leaf)
            && !names.iter().any(|n| n == leaf)
        {
            names.push(leaf.to_string());
        }
    };
    let norm_cwd = norm_repo_str(cwd);
    add_norm(&norm_cwd, &mut names, &mut paths);
    let mut cur = Path::new(cwd);
    for _ in 0..16 {
        let dot_git = cur.join(".git");
        if dot_git.is_dir() {
            let root_norm = norm_repo_str(&cur.to_string_lossy());
            add_norm(&root_norm, &mut names, &mut paths);
            break;
        }
        if dot_git.is_file()
            && let Ok(text) = fs::read_to_string(&dot_git)
        {
            for line in text.lines() {
                if let Some(rest) = line.trim().strip_prefix("gitdir:") {
                    let norm_g = norm_repo_str(rest);
                    if let Some((repo_root, _)) = norm_g.split_once("/.git/worktrees/") {
                        add_norm(repo_root.trim_end_matches('/'), &mut names, &mut paths);
                    }
                }
            }
            break;
        }
        let Some(parent) = cur.parent() else {
            break;
        };
        cur = parent;
    }
    (names, paths)
}

pub fn offline_rule_matches_cwd(item: &OfflineRuleContextItem, cwd: Option<&str>) -> bool {
    let mut anchor_names: Vec<String> = Vec::new();
    let mut anchor_paths: Vec<String> = Vec::new();
    for root in &item.repo_roots {
        let norm = norm_repo_str(root);
        if !norm.is_empty() {
            anchor_paths.push(norm.clone());
            if let Some(leaf) = norm.rsplit('/').next()
                && leaf.len() >= 3
                && !is_generic_ws_seg(leaf)
            {
                anchor_names.push(leaf.to_string());
            }
        }
    }
    for tag in &item.tags {
        if let Some(v) = tag
            .strip_prefix("codebase:")
            .or_else(|| tag.strip_prefix("project:"))
        {
            let low = v.trim().to_ascii_lowercase();
            if low.len() >= 2 && !anchor_names.iter().any(|n| n == &low) {
                anchor_names.push(low);
            }
        } else if let Some(v) = tag
            .strip_prefix("git-root:")
            .or_else(|| tag.strip_prefix("repo:"))
        {
            let norm = norm_repo_str(v);
            if !norm.is_empty() {
                if !anchor_paths.iter().any(|p| p == &norm) {
                    anchor_paths.push(norm.clone());
                }
                if !norm.contains('/')
                    && norm.len() >= 2
                    && !anchor_names.iter().any(|n| n == &norm)
                {
                    anchor_names.push(norm);
                } else if let Some(leaf) = norm.rsplit('/').next()
                    && leaf.len() >= 3
                    && !is_generic_ws_seg(leaf)
                    && !anchor_names.iter().any(|n| n == leaf)
                {
                    anchor_names.push(leaf.to_string());
                }
            }
        }
    }
    if anchor_names.is_empty() && anchor_paths.is_empty() {
        return true;
    }
    let Some(cwd_str) = cwd.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    let (ws_names, ws_paths) = collect_ws_names_and_paths(cwd_str);
    if ws_names.is_empty() && ws_paths.is_empty() {
        return true;
    }
    anchor_paths.iter().any(|p| ws_paths.iter().any(|w| w == p))
        || anchor_names.iter().any(|n| ws_names.iter().any(|w| w == n))
}

pub fn render_authoritative_rules_block(
    items: &[OfflineRuleContextItem],
    header: &str,
    max_chars: usize,
) -> (String, Vec<String>) {
    if items.is_empty() || max_chars == 0 {
        return (String::new(), Vec::new());
    }
    let cap = max_chars.min(9_000);
    let mut sorted: Vec<&OfflineRuleContextItem> =
        items.iter().filter(|item| item.enforced).collect();
    if sorted.is_empty() {
        return (String::new(), Vec::new());
    }
    let is_auth = |item: &&OfflineRuleContextItem| {
        item.tags.iter().any(|t| crate::rules::is_authority_tag(t))
            || item.node_type.eq_ignore_ascii_case("rule")
    };
    sorted.sort_by(|a, b| is_auth(b).cmp(&is_auth(a)).then_with(|| a.id.cmp(&b.id)));

    let formatted: Vec<(&str, String)> = sorted
        .into_iter()
        .filter_map(|item| {
            let clean = item
                .content
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            if clean.is_empty() {
                return None;
            }
            Some((
                item.id.as_str(),
                format!("- {} [enforced] {}", item.id, clean),
            ))
        })
        .collect();
    if formatted.is_empty() {
        return (String::new(), Vec::new());
    }

    let mut full = String::from(header);
    for (_, line) in &formatted {
        full.push('\n');
        full.push_str(line);
    }
    if full.chars().count() <= cap {
        return (full, Vec::new());
    }

    let mut kept_indices: Vec<usize> = Vec::new();
    let mut used_chars = header.chars().count();
    let mut omitted_ids: Vec<String> = Vec::new();
    // Reserve modest space for the omitted footer while fitting whole lines; exact trim loop below guarantees <= cap.
    for (idx, (id, line)) in formatted.iter().enumerate() {
        let add = 1 + line.chars().count();
        let projected_omitted_count = formatted.len() - kept_indices.len() - 1;
        let est_footer = if projected_omitted_count == 0 {
            0
        } else {
            32 + projected_omitted_count * 22
        };
        if used_chars + add + est_footer <= cap {
            kept_indices.push(idx);
            used_chars += add;
        } else {
            omitted_ids.push((*id).to_string());
        }
    }

    let build_with_omitted = |kept: &[usize], omit: &[String]| -> String {
        let mut s = String::from(header);
        for &k in kept {
            if let Some((_, line)) = formatted.get(k) {
                s.push('\n');
                s.push_str(line);
            }
        }
        if !omit.is_empty() {
            s.push_str("\nOmitted rules (budget cap): ");
            s.push_str(&omit.join(", "));
        }
        s
    };

    let mut rendered = build_with_omitted(&kept_indices, &omitted_ids);
    while rendered.chars().count() > cap {
        if let Some(popped) = kept_indices.pop() {
            if let Some((id, _)) = formatted.get(popped) {
                omitted_ids.insert(0, (*id).to_string());
            }
            rendered = build_with_omitted(&kept_indices, &omitted_ids);
        } else {
            if rendered.chars().count() > cap {
                rendered = rendered.chars().take(cap).collect();
            }
            break;
        }
    }
    (rendered, omitted_ids)
}
