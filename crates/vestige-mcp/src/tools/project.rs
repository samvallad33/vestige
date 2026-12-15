//! `project`: render the durable subset of a scope into a client rule file.
//!
//! Preview is the default and writes nothing. Write replaces only the fenced
//! region of the target file and needs `confirm: true`; the target must stay
//! inside `root` (the working directory unless given), so a projection can
//! never land outside the repository the agent is working in.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;
use serde_json::{Value, json};
use vestige_core::Storage;
use vestige_core::projection::{self, ProjectionFormat, ProjectionOptions};

/// Longest diff excerpt returned in a preview.
const DIFF_LINES: usize = 200;

/// Largest existing target file the tool will read. Rule files are small
/// text; anything bigger is not a projection target.
const MAX_TARGET_BYTES: u64 = 2 * 1024 * 1024;

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["preview", "write", "check"],
                "default": "preview",
                "description": "'preview' (default) renders and diffs, writes nothing. 'write' replaces the fenced region in 'path' (or every file in 'files'); needs confirm=true. 'check' compares the fenced block across the repository's rules files and flags a missing path or a command with a recorded failure."
            },
            "format": {
                "type": "string",
                "enum": ["claude-md", "memory-md"],
                "default": "claude-md",
                "description": "'claude-md': a grouped section for CLAUDE.md or AGENTS.md. 'memory-md': one line per memory for an index file."
            },
            "scope": { "type": "string", "description": "Project namespace to project (default 'user')." },
            "path": { "type": "string", "description": "Target file, relative to 'root'. Required for write; a preview diffs against it when given." },
            "files": {
                "type": "array",
                "items": { "type": "string" },
                "maxItems": 8,
                "description": "Rules files that receive the same fenced block on write. check compares these, or CLAUDE.md, AGENTS.md, GEMINI.md and .cursorrules when omitted."
            },
            "root": { "type": "string", "description": "Directory the target must stay inside (default: the server's working directory)." },
            "confirm": { "type": "boolean", "default": false, "description": "Required for write. Only the fenced region changes; the rest of the file is kept byte for byte." },
            "min_retention": { "type": "number", "default": 0.3, "minimum": 0, "maximum": 1, "description": "Leave out memories below this retention." },
            "max_items": { "type": "integer", "default": 60, "minimum": 1, "maximum": 500, "description": "At most this many memories." }
        }
    })
}

#[derive(Debug, Deserialize)]
struct ProjectArgs {
    #[serde(default = "default_action")]
    action: String,
    #[serde(default = "default_format")]
    format: String,
    scope: Option<String>,
    path: Option<String>,
    #[serde(default)]
    files: Option<Vec<String>>,
    root: Option<String>,
    #[serde(default)]
    confirm: bool,
    min_retention: Option<f64>,
    max_items: Option<usize>,
}

fn default_action() -> String {
    "preview".to_string()
}

fn default_format() -> String {
    "claude-md".to_string()
}

/// Resolve `path` under `root` and refuse anything that escapes it. The file
/// itself may not exist yet, so the check runs on its parent directory.
fn resolve_target(root: Option<&str>, path: &str) -> Result<PathBuf, String> {
    let root = match root {
        Some(dir) => PathBuf::from(dir),
        // One server process can serve several agents in different projects,
        // so its own working directory says nothing about the caller's.
        None if !Path::new(path).is_absolute() => {
            return Err(format!(
                "path '{path}' is relative and no root was given: pass root (the absolute directory \
                 the file belongs in) or an absolute path. A relative path would resolve against the \
                 memory server's working directory, which may be another project."
            ));
        }
        None => std::env::current_dir()
            .map_err(|e| format!("cannot read the working directory: {e}"))?,
    };
    let root = root
        .canonicalize()
        .map_err(|e| format!("root {} is not a readable directory: {e}", root.display()))?;
    if root.parent().is_none() {
        return Err(
            "root must not be the filesystem root; name the directory projections stay inside"
                .into(),
        );
    }
    let candidate = if Path::new(path).is_absolute() {
        PathBuf::from(path)
    } else {
        root.join(path)
    };
    let file_name = candidate
        .file_name()
        .ok_or_else(|| format!("{path} has no file name"))?
        .to_owned();
    let parent = candidate.parent().unwrap_or(&root);
    let parent = parent
        .canonicalize()
        .map_err(|e| format!("directory {} does not exist: {e}", parent.display()))?;
    if !parent.starts_with(&root) {
        return Err(format!(
            "{path} resolves outside {}; projections stay inside root",
            root.display()
        ));
    }
    let target = parent.join(file_name);
    if std::fs::symlink_metadata(&target).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err("projection target must not be a symlink".into());
    }
    Ok(target)
}

/// Read an existing target: a regular file no larger than `MAX_TARGET_BYTES`.
/// The type and size are checked on the opened handle, and the open does not
/// wait on a pipe, so a special file cannot stall or exhaust the call.
fn read_target(path: &Path) -> Result<String, String> {
    use std::io::Read;
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    let file = options
        .open(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!(
            "{} is not a regular file; projections only read regular files",
            path.display()
        ));
    }
    if meta.len() > MAX_TARGET_BYTES {
        return Err(format!(
            "{} is too large to project into (limit {MAX_TARGET_BYTES} bytes)",
            path.display()
        ));
    }
    let mut bytes = Vec::new();
    file.take(MAX_TARGET_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if bytes.len() as u64 > MAX_TARGET_BYTES {
        return Err(format!(
            "{} is too large to project into (limit {MAX_TARGET_BYTES} bytes)",
            path.display()
        ));
    }
    String::from_utf8(bytes).map_err(|_| format!("{} is not valid UTF-8 text", path.display()))
}

fn fence_body(text: &str) -> Option<String> {
    let start = text.find(projection::BEGIN_MARKER)?;
    let from = &text[start..];
    let end = from.find(projection::END_MARKER)? + projection::END_MARKER.len();
    Some(from[..end].to_string())
}

fn failed_runs(storage: &Storage) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut offset = 0i32;
    while let Ok(batch) = storage.get_all_nodes(200, offset) {
        if batch.is_empty() {
            break;
        }
        let len = i32::try_from(batch.len()).unwrap_or(i32::MAX);
        for node in batch {
            if node
                .tags
                .iter()
                .any(|tag| tag == crate::rulebook::RUN_FAILED_TAG)
            {
                out.push((node.content.trim().to_string(), node.id));
            }
        }
        if len < 200 {
            break;
        }
        offset += len;
    }
    out
}

fn check_rules(
    storage: &Storage,
    root_raw: Option<&str>,
    files: Option<&[String]>,
    region: &str,
) -> Result<Value, String> {
    let Some(root_str) = root_raw else {
        return Err("check needs root (the repository directory)".into());
    };
    let root = PathBuf::from(root_str)
        .canonicalize()
        .map_err(|e| format!("root is not a readable directory: {e}"))?;
    let paths: Vec<PathBuf> = match files {
        Some(files) => {
            let mut resolved = Vec::with_capacity(files.len());
            for file in files {
                resolved.push(resolve_target(Some(root_str), file)?);
            }
            resolved
        }
        None => crate::rules_hook::RULES_FILENAMES
            .iter()
            .map(|name| root.join(name))
            .filter(|path| path.is_file())
            .collect(),
    };
    let mut fences: Vec<(String, Option<String>)> = Vec::new();
    for path in &paths {
        if !path.is_file() {
            continue;
        }
        let text = read_target(path)?;
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("rules")
            .to_string();
        fences.push((name, fence_body(&text)));
    }
    let mut differ = Vec::new();
    if let Some((_, first)) = fences.iter().find(|(_, body)| body.is_some()) {
        for (name, body) in &fences {
            if body != first {
                differ.push(name.clone());
            }
        }
    }
    let flags = crate::rules_hook::rules_file_flags(&root, &failed_runs(storage));
    let ok = differ.is_empty() && flags.is_empty();
    Ok(json!({
        "action": "check",
        "ok": ok,
        "differ": differ,
        "flags": flags,
        "region": region,
        "files": fences.iter().map(|(name, _)| name).collect::<Vec<_>>(),
    }))
}

fn gate_refused(err: &str) -> bool {
    err.contains("gate_denied") || err.contains("gate_held")
}

fn items_json(items: &[projection::ProjectedItem]) -> Vec<Value> {
    items
        .iter()
        .map(|item| {
            json!({
                "id": item.id,
                "nodeType": item.node_type,
                "tags": item.tags,
                "retention": (item.retention * 100.0).round() / 100.0,
            })
        })
        .collect()
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let args: ProjectArgs = match args {
        Some(value) => {
            serde_json::from_value(value).map_err(|e| format!("Invalid arguments: {e}"))?
        }
        None => ProjectArgs {
            action: default_action(),
            format: default_format(),
            scope: None,
            path: None,
            files: None,
            root: None,
            confirm: false,
            min_retention: None,
            max_items: None,
        },
    };
    let format = ProjectionFormat::parse(&args.format).ok_or_else(|| {
        format!(
            "unknown format '{}'; use claude-md or memory-md",
            args.format
        )
    })?;
    let opts = ProjectionOptions {
        scope: args.scope.clone().unwrap_or_else(|| "user".to_string()),
        format,
        min_retention: args.min_retention.unwrap_or(0.3).clamp(0.0, 1.0),
        max_items: args.max_items.unwrap_or(60).clamp(1, 500),
    };
    let projection = projection::project(storage, &opts).map_err(|e| e.to_string())?;

    let target = match args.path.as_deref() {
        Some(path) => Some(resolve_target(args.root.as_deref(), path)?),
        None => None,
    };
    let existing = match &target {
        Some(path) if path.exists() => Some(read_target(path)?),
        _ => None,
    };
    let new_text = projection::splice(existing.as_deref().unwrap_or(""), &projection.region);
    let diff = projection::line_diff(existing.as_deref().unwrap_or(""), &new_text);
    let (added, removed) = projection::diff_summary(&diff);

    if args.action == "check" {
        return check_rules(
            storage.as_ref(),
            args.root.as_deref(),
            args.files.as_deref(),
            &projection.region,
        );
    }

    if args.action == "write" && args.files.as_ref().is_some_and(|f| !f.is_empty()) {
        if !args.confirm {
            return Err(
                "Preview first, then pass confirm=true to write. Only the fenced region changes."
                    .to_string(),
            );
        }
        let files = args.files.as_deref().unwrap_or(&[]);
        let mut written = Vec::new();
        for file in files {
            let path = resolve_target(args.root.as_deref(), file)?;
            let existing = if path.exists() {
                Some(read_target(&path)?)
            } else {
                None
            };
            let text = projection::splice(existing.as_deref().unwrap_or(""), &projection.region);
            // No-op check BEFORE disk write or Strata admission.
            if existing.as_deref() == Some(text.as_str()) {
                continue;
            }
            // Perform locked BLAKE3-CAS atomic write first; commit `admit_projection` LAST
            // so a failed/symlink/CAS disk write never leaves a phantom receipt in Strata.
            // If Strata refuses the projection, immediately restore the previous file state.
            projection::write_projection(&path, existing.as_deref(), &text)
                .map_err(|e| format!("cannot update projection: {e}"))?;
            if crate::strata_memory::is_strata_backend(storage.as_ref()) {
                let ids: Vec<String> = projection
                    .items
                    .iter()
                    .map(|item| item.id.clone())
                    .collect();
                match storage.admit_projection(
                    &ids,
                    &path.display().to_string(),
                    projection.region.as_bytes(),
                ) {
                    Ok(_) => {}
                    Err(err) if gate_refused(&err.to_string()) => {
                        match existing.as_deref() {
                            Some(prev) => {
                                let _ = projection::write_projection(&path, Some(&text), prev);
                            }
                            None => {
                                let _ = std::fs::remove_file(&path);
                            }
                        }
                        return Ok(json!({
                            "action": "write",
                            "written": false,
                            "refused": true,
                            "path": path.display().to_string(),
                            "note": "The gate refused this projection. The file was not changed.",
                        }));
                    }
                    Err(err) => {
                        match existing.as_deref() {
                            Some(prev) => {
                                let _ = projection::write_projection(&path, Some(&text), prev);
                            }
                            None => {
                                let _ = std::fs::remove_file(&path);
                            }
                        }
                        return Err(err.to_string());
                    }
                }
            }
            written.push(path.display().to_string());
        }
        return Ok(json!({
            "action": "write",
            "written": true,
            "files": written,
            "itemCount": projection.items.len(),
            "note": "The same fenced region was written to every named rules file.",
        }));
    }

    if args.action == "write"
        && args.files.as_ref().is_some_and(std::vec::Vec::is_empty)
        && args.path.is_none()
    {
        return Err("write needs path or non-empty files (a markdown file to update)".into());
    }

    match args.action.as_str() {
        "preview" => {
            let mut response = json!({
                "action": "preview",
                "format": format.label(),
                "scope": opts.scope,
                "itemCount": projection.items.len(),
                "items": items_json(&projection.items),
                "region": projection.region,
                "nextStep": "Call again with action='write', the same path, and confirm=true to apply. Only the fenced region changes.",
            });
            if let Some(path) = &target
                && let Some(obj) = response.as_object_mut()
            {
                obj.insert(
                    "target".to_string(),
                    json!({
                        "path": path.display().to_string(),
                        "exists": existing.is_some(),
                        "added": added,
                        "removed": removed,
                        "diff": projection::unified(&diff, DIFF_LINES),
                    }),
                );
            }
            Ok(response)
        }
        "write" => {
            let path = target.ok_or("write needs 'path'")?;
            if !args.confirm {
                return Err(
                    "Preview first, then pass confirm=true to write. Only the fenced region changes."
                        .to_string(),
                );
            }
            if added == 0 && removed == 0 {
                return Ok(json!({
                    "action": "write",
                    "written": false,
                    "path": path.display().to_string(),
                    "itemCount": projection.items.len(),
                    "added": 0,
                    "removed": 0,
                    "note": "The file already holds this projection; nothing to change.",
                }));
            }
            // Locked BLAKE3-CAS atomic write first; commit `admit_projection` LAST so a
            // failed disk write never leaves a phantom receipt in Strata. If Strata refuses
            // the projection, roll back the file cleanly.
            projection::write_projection(&path, existing.as_deref(), &new_text)
                .map_err(|e| format!("cannot update projection: {e}"))?;
            let receipt = if crate::strata_memory::is_strata_backend(storage.as_ref()) {
                let ids: Vec<String> = projection
                    .items
                    .iter()
                    .map(|item| item.id.clone())
                    .collect();
                match storage.admit_projection(
                    &ids,
                    &path.display().to_string(),
                    projection.region.as_bytes(),
                ) {
                    Ok((receipt_id, hash)) => Some(json!({
                        "receiptId": receipt_id,
                        "hash": hash,
                    })),
                    Err(err) if gate_refused(&err.to_string()) => {
                        match existing.as_deref() {
                            Some(prev) => {
                                let _ = projection::write_projection(&path, Some(&new_text), prev);
                            }
                            None => {
                                let _ = std::fs::remove_file(&path);
                            }
                        }
                        return Ok(json!({
                            "action": "write",
                            "written": false,
                            "refused": true,
                            "path": path.display().to_string(),
                            "note": "The gate refused this projection. The file was not changed.",
                        }));
                    }
                    Err(err) => {
                        match existing.as_deref() {
                            Some(prev) => {
                                let _ = projection::write_projection(&path, Some(&new_text), prev);
                            }
                            None => {
                                let _ = std::fs::remove_file(&path);
                            }
                        }
                        return Err(err.to_string());
                    }
                }
            } else {
                None
            };
            let mut response = json!({
                "action": "write",
                "written": true,
                "path": path.display().to_string(),
                "bytes": new_text.len(),
                "itemCount": projection.items.len(),
                "added": added,
                "removed": removed,
                "note": "Only the fenced region changed. Re-run preview any time; an unchanged store projects to an unchanged file.",
            });
            if let Some(receipt) = receipt
                && let Some(obj) = response.as_object_mut()
            {
                obj.insert("receipt".to_string(), receipt);
            }
            Ok(response)
        }
        other => Err(format!("unknown action '{other}'; use preview or write")),
    }
}
