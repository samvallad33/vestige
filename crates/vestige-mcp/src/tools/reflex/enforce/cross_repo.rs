//! What one shared store may show across repos. A file's history stays inside the repo the file
//! sits in; only API route contracts cross over, and only between repos of the same org.

use super::*;
use crate::tools::retrotrace::{newest_original_node_id, recorded_backward_walk};

/// Routes looked up per tool call.
const CONTRACTS_PER_CALL: usize = 3;
/// Notes shown per route.
const NOTES_PER_CONTRACT: usize = 2;
/// Recorded causes shown per file.
const CAUSES_PER_FILE: usize = 3;

/// The path of the URL in `token`, or `token` itself when it holds no URL. Scheme, credentials,
/// host and port are cut off, so none of them can end up in a tag.
fn route_path(token: &str) -> &str {
    if token.starts_with('/') {
        return token;
    }
    let from_host = if let Some((before, rest)) = token.split_once("://") {
        // `--url=http://...` still names an `http` URL.
        let scheme = before
            .rsplit(|c: char| !c.is_ascii_alphanumeric())
            .next()
            .unwrap_or("");
        if !["http", "https", "ws", "wss"]
            .iter()
            .any(|known| scheme.eq_ignore_ascii_case(known))
        {
            return "";
        }
        rest
    } else {
        // `curl localhost:4173/api/fx/settle`
        let host = token.split('/').next().unwrap_or("");
        let names_port = host
            .rsplit_once(':')
            .is_some_and(|(_, port)| !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()));
        if !names_port && !host.eq_ignore_ascii_case("localhost") {
            return token;
        }
        token
    };
    from_host
        .find('/')
        .and_then(|at| from_host.get(at..))
        .unwrap_or("")
}

/// Extract shared cross-repo API route contract tags (e.g., `contract:/api/fx/settle`,
/// `contract:/v1/checkout`) from decision or edit text so RSB and Auto-Walk connect
/// backend and frontend repos automatically inside one global store. A full URL counts by its path,
/// so a backend's `/api/fx/settle` and a frontend's `http://localhost:4173/api/fx/settle` meet.
pub(crate) fn extract_contract_tags(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw_tok in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | ',' | ';'
            )
    }) {
        let no_query = raw_tok
            .split(['?', '#'])
            .next()
            .unwrap_or("")
            .trim_end_matches(['.', ':', '!']);
        let tok = match no_query.split_once('=') {
            Some((k, v)) if !k.contains(['/', ':']) && !v.is_empty() => v,
            _ => no_query,
        };
        let candidate = route_path(tok);
        let is_api_prefix = candidate.starts_with("/api/")
            || candidate.starts_with("/v1/")
            || candidate.starts_with("/v2/")
            || candidate.starts_with("/v3/")
            || candidate.starts_with("/graphql");
        if !is_api_prefix || candidate.len() < 5 || candidate.len() > 96 {
            continue;
        }
        let lower = candidate.to_ascii_lowercase();
        let norm = lower.trim_end_matches('/');
        if norm.len() < 5
            || norm.ends_with(".js")
            || norm.ends_with(".ts")
            || norm.ends_with(".css")
            || norm.ends_with(".png")
            || norm.ends_with(".svg")
            || !norm
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b':'))
        {
            continue;
        }
        let tag = format!("contract:{norm}");
        if !out.iter().any(|existing| existing == &tag) {
            out.push(tag);
            if out.len() >= 8 {
                break;
            }
        }
    }
    out
}

/// One line on what is recorded about a file, from memories of the file's own repo only. A `file:`
/// tag holds a path inside a repo, so `file:src/lib.rs` is shared by every repo with such a file.
pub(super) fn file_history_note(
    storage: &Arc<Storage>,
    norm: &str,
    repo_scope: &RepoScope,
) -> Result<Option<String>, String> {
    let handle = format!("file:{norm}");
    let is_here = |id: &str| {
        let Ok(Some(node)) = storage.get_node(id) else {
            return false;
        };
        repo_scope.matches(&node.tags)
    };
    let here: Vec<String> = storage
        .resolve_handle(&handle)
        .ids
        .into_iter()
        .filter(|id| is_here(id))
        .collect();
    // Walking from the tag would start at the newest memory of any repo.
    let Some(start) = newest_original_node_id(storage.as_ref(), &here, None) else {
        return Ok(None);
    };
    let walk = recorded_backward_walk(
        storage,
        Some(json!({ "from_handle": start, "scan_limit": 25, "detail_level": "brief" })),
    )?;
    // An edge may lead into another repo, so every cause is checked as well.
    let causes: Vec<String> = walk
        .get("causes")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|cause| {
            let id = cause
                .get("id")
                .and_then(Value::as_str)
                .filter(|id| is_here(id))?;
            let text = cause
                .get("summary")
                .or_else(|| cause.get("content"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let clipped = compact_trim(text, 140);
            (!clipped.is_empty()).then(|| format!("{id}: {clipped}"))
        })
        .take(CAUSES_PER_FILE)
        .collect();
    if causes.is_empty() {
        return Ok(direct_file_receipt_summary(
            storage.as_ref(),
            &handle,
            norm,
            repo_scope,
        ));
    }
    Ok(Some(format!(
        "Vestige Auto-Walk [file:{norm}]: {}",
        causes.join(" | ")
    )))
}

fn direct_file_receipt_summary(
    storage: &Storage,
    handle: &str,
    norm: &str,
    repo_scope: &RepoScope,
) -> Option<String> {
    let retired = match storage.superseded_node_ids() {
        Ok(set) => set,
        Err(err) => {
            tracing::warn!(error = %err, handle = %handle, "auto-walk direct lookup failed loading superseded ids");
            return None;
        }
    };
    let mut top = Vec::new();
    for id in storage.resolve_handle(handle).ids {
        if retired.contains(&id) {
            continue;
        }
        let Ok(Some(node)) = storage.get_node(&id) else {
            continue;
        };
        if node.suppression_count > 0
            || !node.is_currently_valid()
            || !repo_scope.matches(&node.tags)
        {
            continue;
        }
        if !matches!(
            node.node_type.as_str(),
            "decision" | "pattern" | "event" | "rule"
        ) {
            continue;
        }
        let clipped = compact_trim(&node.content, 140);
        if !clipped.is_empty() {
            top.push(format!("{}: {clipped}", node.id));
        }
        if top.len() >= 3 {
            break;
        }
    }
    (!top.is_empty()).then(|| format!("Vestige Auto-Walk [file:{norm}]: {}", top.join(" | ")))
}

/// Shows the newest notes that other repos of the same org saved about an API route this call
/// names. `here` is a folder in the repo the call works on.
pub(super) fn attach_cross_repo_contract_walk(
    inp: &Input,
    storage: &Storage,
    here: &str,
    d: &mut HostDecision,
) {
    let payload = extract_payload_text(
        &inp.tool_input,
        &[
            "content",
            "Content",
            "file_text",
            "new_string",
            "new_text",
            "new_str",
            "new_source",
            "CodeContent",
            "ReplacementContent",
            "command",
            "CommandLine",
        ],
        "ReplacementContent",
        &NEW_TEXT_KEYS,
    );
    let mut contracts = extract_contract_tags(&inp.command);
    if let Some(body) = payload.as_deref() {
        for tag in extract_contract_tags(body) {
            if !contracts.contains(&tag) && contracts.len() < 8 {
                contracts.push(tag);
            }
        }
    }
    if contracts.is_empty() {
        return;
    }
    let repo_scope = RepoScope::new(here);
    // Same org has to be known on both sides. A repo with no `origin` is shown nothing.
    let Some(org) = repo_scope.canonical_org() else {
        return;
    };
    let retired = match storage.superseded_node_ids() {
        Ok(ids) => ids,
        Err(err) => {
            tracing::warn!(error = %err, "cross-repo contract hint skipped: superseded ids unavailable");
            return;
        }
    };
    for contract in contracts.into_iter().take(CONTRACTS_PER_CALL) {
        let mut ranked = Vec::new();
        for id in storage.resolve_handle(&contract).ids {
            if retired.contains(&id) {
                continue;
            }
            let Ok(Some(node)) = storage.get_node(&id) else {
                continue;
            };
            if node.suppression_count > 0
                || !node.is_currently_valid()
                || repo_scope.matches(&node.tags)
                || !carries_org(&node.tags, org)
                || is_commit_receipt(&node.tags)
            {
                continue;
            }
            let origin_repo = node
                .tags
                .iter()
                .find_map(|t| t.strip_prefix("repo:"))
                .unwrap_or("other-repo")
                .to_string();
            let clipped = compact_trim(&node.content, 140);
            if !clipped.is_empty() {
                ranked.push((node.created_at, id, origin_repo, clipped));
            }
        }
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        let hits: Vec<String> = ranked
            .into_iter()
            .take(NOTES_PER_CONTRACT)
            .map(|(_, id, origin_repo, clipped)| format!("{id} [{origin_repo}]: {clipped}"))
            .collect();
        if !hits.is_empty() {
            d.rewrite_notes.push(format!(
                "Vestige Cross-Repo Contract [{contract}]: {}",
                hits.join(" | ")
            ));
        }
    }
}

fn carries_org(tags: &[String], org: &str) -> bool {
    tags.iter()
        .filter_map(|t| t.strip_prefix("org:"))
        .any(|o| o.trim().eq_ignore_ascii_case(org))
}

/// A hook-written receipt can quote a route from a commit subject or a test log. It is newer than
/// the decision it follows, so it would push that decision out of the hint.
fn is_commit_receipt(tags: &[String]) -> bool {
    tags.iter()
        .any(|t| t == crate::commit_receipt::AUTO_TAG || t == crate::commit_receipt::RECEIPT_TAG)
}

#[cfg(test)]
mod tests {
    use super::extract_contract_tags;

    #[test]
    fn a_full_url_counts_by_its_path() {
        for text in [
            "/api/fx/settle",
            "http://localhost:4173/api/fx/settle",
            "https://shop.example.com/api/fx/settle?dry=1#top",
            "HTTPS://Shop.Example.com:8443/api/FX/settle/",
            "https://token@shop.example.com/api/fx/settle",
            "wss://shop.example.com/api/fx/settle",
            "http://[::1]:4173/api/fx/settle",
            "curl -s localhost:4173/api/fx/settle",
            "curl --url=http://localhost:4173/api/fx/settle",
            "url=/api/fx/settle",
            r#"fetch("http://localhost:4173/api/fx/settle", { method: "POST" })"#,
            "See <http://localhost:4173/api/fx/settle>.",
            "See [settle](http://localhost:4173/api/fx/settle).",
            "/api/fx/settle is http://localhost:4173/api/fx/settle in development",
        ] {
            assert_eq!(
                extract_contract_tags(text),
                ["contract:/api/fx/settle"],
                "text={text}"
            );
        }
        let long_host = format!("https://{}.example.com/api/fx/settle", "a".repeat(90));
        assert_eq!(
            extract_contract_tags(&long_host),
            ["contract:/api/fx/settle"],
            "the length limit is on the route, not on the host"
        );
    }

    #[test]
    fn urls_and_paths_that_name_no_route_give_no_tag() {
        for text in [
            "http://localhost:4173",
            "https://shop.example.com/about",
            "https://shop.example.com/?next=/api/fx/settle",
            "https://cdn.example.com/api/bundle.js",
            "file:///api/fx/settle",
            "s3://bucket/v1/orders",
            "src/api/fx/settle.rs:12",
            "/home/me/api/fx/settle",
            "C:/api/fx/settle",
            "://",
        ] {
            assert_eq!(
                extract_contract_tags(text),
                Vec::<String>::new(),
                "text={text}"
            );
        }
    }
}
