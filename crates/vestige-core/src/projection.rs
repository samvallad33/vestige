//! Markdown projection of durable memories into fenced regions (`CLAUDE.md`, `MEMORY.md`).

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use crate::Storage;
use crate::storage::Result;

pub const BEGIN_MARKER: &str = "<!-- vestige:projection:begin";
pub const END_MARKER: &str = "<!-- vestige:projection:end -->";

const DURABLE_TYPES: [&str; 2] = ["decision", "pattern"];
const DURABLE_TAGS: [&str; 3] = ["rule", "preference", "convention"];
const CANDIDATE_LIMIT: i32 = 500;
const MAX_LINE_CHARS: usize = 400;
const MAX_DECISION_WHY_LINE_CHARS: usize = 2_400;

/// Target client Markdown format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProjectionFormat {
    ClaudeMd,
    MemoryMd,
}

impl ProjectionFormat {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "claude-md" | "claude_md" | "claude" | "agents-md" => Some(Self::ClaudeMd),
            "memory-md" | "memory_md" | "memory" | "index" => Some(Self::MemoryMd),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ClaudeMd => "claude-md",
            Self::MemoryMd => "memory-md",
        }
    }
}

/// Scope, format, and budget options for Markdown projection.
#[derive(Debug, Clone)]
pub struct ProjectionOptions {
    pub scope: String,
    pub format: ProjectionFormat,
    pub min_retention: f64,
    pub max_items: usize,
}

impl Default for ProjectionOptions {
    fn default() -> Self {
        Self {
            scope: "user".to_string(),
            format: ProjectionFormat::ClaudeMd,
            min_retention: 0.3,
            max_items: 60,
        }
    }
}

/// One projected memory retained alongside rendered Markdown.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProjectedItem {
    pub id: String,
    pub node_type: String,
    pub tags: Vec<String>,
    pub content: String,
    pub updated_at: DateTime<Utc>,
    pub retention: f64,
}

/// Rendered fenced region and backing projected items.
#[derive(Debug, Clone, Serialize)]
pub struct Projection {
    pub format: ProjectionFormat,
    pub scope: String,
    pub items: Vec<ProjectedItem>,
    pub region: String,
}

/// Select durable memories eligible for projection in `opts.scope`.
pub fn select_durable(
    storage: &Arc<Storage>,
    opts: &ProjectionOptions,
) -> Result<Vec<ProjectedItem>> {
    let now = Utc::now();
    let candidates =
        storage.projection_candidates(&opts.scope, opts.min_retention, CANDIDATE_LIMIT)?;

    let mut seen = HashSet::new();
    let mut items = Vec::new();
    for node in candidates {
        if !seen.insert(node.id.clone())
            || node.valid_until.is_some_and(|until| until <= now)
            || node.retention_strength < opts.min_retention
        {
            continue;
        }
        let tagged = node
            .tags
            .iter()
            .any(|tag| DURABLE_TAGS.contains(&tag.to_ascii_lowercase().as_str()));
        if !DURABLE_TYPES.contains(&node.node_type.as_str()) && !tagged {
            continue;
        }
        if !storage.node_is_in_scope(&node.id, &opts.scope)? {
            continue;
        }
        items.push(ProjectedItem {
            id: node.id,
            node_type: node.node_type,
            tags: node.tags,
            content: node.content,
            updated_at: node.updated_at,
            retention: node.retention_strength,
        });
    }

    items.sort_by(|a, b| {
        kind_rank(&a.node_type)
            .cmp(&kind_rank(&b.node_type))
            .then_with(|| b.updated_at.cmp(&a.updated_at))
            .then_with(|| a.id.cmp(&b.id))
    });
    items.truncate(opts.max_items);
    Ok(items)
}

fn kind_rank(node_type: &str) -> u8 {
    match node_type {
        "decision" => 0,
        "pattern" => 1,
        _ => 2,
    }
}

fn kind_heading(rank: u8) -> &'static str {
    match rank {
        0 => "Decisions",
        1 => "Patterns",
        _ => "Rules and preferences",
    }
}

fn render_line(item: &ProjectedItem) -> String {
    let collapsed = item
        .content
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace("<!--", "&lt;!--")
        .replace("-->", "--&gt;");
    let has_decision_why = item.content.contains(crate::codebase::DECISION_WHY_HEADER)
        || item
            .tags
            .iter()
            .any(|t| t == crate::codebase::HAS_DECISION_WHY_TAG);
    let budget = if has_decision_why {
        MAX_DECISION_WHY_LINE_CHARS
    } else {
        MAX_LINE_CHARS
    };
    let mut text: String = collapsed.chars().take(budget).collect();
    if collapsed.chars().count() > budget {
        text.push('…');
    }
    format!("- {text} <!-- vestige:{} -->", item.id)
}

/// Deterministically render the fenced Markdown projection region for `items`.
pub fn render(format: ProjectionFormat, scope: &str, items: &[ProjectedItem]) -> String {
    let scope = scope
        .trim()
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('`', "&#96;");
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{BEGIN_MARKER} scope={scope} format={} -->",
        format.label()
    );
    match format {
        ProjectionFormat::ClaudeMd => {
            out.push_str("## Vestige memory (projected)\n\n");
            let _ = writeln!(
                out,
                "{} durable memories from scope `{scope}`. Change them in Vestige, not here: the next projection replaces this block. The comment at the end of each line is the memory id.",
                items.len()
            );
            let mut current: Option<u8> = None;
            for item in items {
                let rank = kind_rank(&item.node_type);
                if current != Some(rank) {
                    let _ = writeln!(out, "\n### {}", kind_heading(rank));
                    current = Some(rank);
                }
                out.push_str(&render_line(item));
                out.push('\n');
            }
        }
        ProjectionFormat::MemoryMd => {
            out.push_str("# Memory index (projected by Vestige)\n\n");
            let _ = writeln!(
                out,
                "{} durable memories from scope `{scope}`; one line each, memory id at the end.\n",
                items.len()
            );
            for item in items {
                let line = render_line(item);
                out.push_str(&line.replacen("- ", &format!("- [{}] ", item.node_type), 1));
                out.push('\n');
            }
        }
    }
    out.push_str(END_MARKER);
    out.push('\n');
    out
}

/// Build the full bounded projection for `opts.scope`.
pub fn project(storage: &Arc<Storage>, opts: &ProjectionOptions) -> Result<Projection> {
    let mut items = select_durable(storage, opts)?;
    let mut region = render(opts.format, &opts.scope, &items);
    while region.len() > 10_000 && !items.is_empty() {
        items.pop();
        region = render(opts.format, &opts.scope, &items);
    }
    Ok(Projection {
        format: opts.format,
        scope: opts.scope.clone(),
        items,
        region,
    })
}

fn find_fence(text: &str) -> Option<(usize, usize)> {
    let mut code_fence: Option<(char, usize)> = None;
    let mut begin: Option<usize> = None;
    let mut offset = 0;
    for raw in text.split_inclusive('\n') {
        let line_start = offset;
        offset += raw.len();
        let line = raw.trim_end_matches(['\n', '\r']);
        let body = line.trim_start_matches(' ');
        let indent = line.len() - body.len();

        if indent <= 3
            && let Some(c) = body.chars().next().filter(|c| matches!(c, '`' | '~'))
        {
            let run = body.chars().take_while(|&x| x == c).count();
            let after_run = body.get(run..).unwrap_or("");
            match code_fence {
                None if run >= 3 && !(c == '`' && after_run.contains('`')) => {
                    code_fence = Some((c, run));
                    continue;
                }
                Some((open_c, open_run))
                    if c == open_c && run >= open_run && after_run.trim().is_empty() =>
                {
                    code_fence = None;
                    continue;
                }
                _ => {}
            }
        }
        if code_fence.is_some() {
            continue;
        }
        let is_begin = line.strip_prefix(BEGIN_MARKER).is_some_and(|rest| {
            rest.starts_with(char::is_whitespace) && line.trim_end().ends_with("-->")
        });
        if is_begin {
            begin = Some(line_start);
        } else if let Some(start) = begin
            && line.trim_end() == END_MARKER
        {
            return Some((start, offset));
        }
    }
    None
}

/// Replace the fenced region inside `existing` with `region`, or append if absent.
pub fn splice(existing: &str, region: &str) -> String {
    let region = region.strip_suffix('\n').unwrap_or(region);
    if let Some((start, end)) = find_fence(existing) {
        let mut out = String::with_capacity(existing.len() + region.len());
        out.push_str(existing.get(..start).unwrap_or(""));
        out.push_str(region);
        out.push('\n');
        out.push_str(existing.get(end..).unwrap_or(""));
        return out;
    }
    let mut out = existing.to_string();
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    if !out.is_empty() && !out.ends_with("\n\n") {
        out.push('\n');
    }
    out.push_str(region);
    out.push('\n');
    out
}

/// One line of a preview diff (`'+'`, `'-'`, or `' '`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DiffLine {
    pub kind: char,
    pub text: String,
}

/// Bounded LCS line diff.
pub fn line_diff(old: &str, new: &str) -> Vec<DiffLine> {
    const LCS_MAX_LINES: usize = 4_000;
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    if old_lines.len() > LCS_MAX_LINES || new_lines.len() > LCS_MAX_LINES {
        let mut out: Vec<DiffLine> = old_lines
            .iter()
            .map(|l| DiffLine {
                kind: '-',
                text: (*l).to_string(),
            })
            .collect();
        out.extend(new_lines.iter().map(|l| DiffLine {
            kind: '+',
            text: (*l).to_string(),
        }));
        return out;
    }

    let (rows, cols_count) = (old_lines.len(), new_lines.len());
    let stride = cols_count + 1;
    let mut table = vec![0u32; (rows + 1) * stride];
    for row in (0..rows).rev() {
        for col in (0..cols_count).rev() {
            let val = if old_lines.get(row) == new_lines.get(col) {
                table
                    .get((row + 1) * stride + col + 1)
                    .copied()
                    .unwrap_or(0)
                    + 1
            } else {
                let down = table.get((row + 1) * stride + col).copied().unwrap_or(0);
                let right = table.get(row * stride + col + 1).copied().unwrap_or(0);
                down.max(right)
            };
            if let Some(cell) = table.get_mut(row * stride + col) {
                *cell = val;
            }
        }
    }

    let (mut row, mut col) = (0, 0);
    let mut out = Vec::new();
    while let (Some(&left), Some(&right)) = (old_lines.get(row), new_lines.get(col)) {
        if left == right {
            out.push(DiffLine {
                kind: ' ',
                text: left.to_string(),
            });
            row += 1;
            col += 1;
        } else if table.get((row + 1) * stride + col).copied().unwrap_or(0)
            >= table.get(row * stride + col + 1).copied().unwrap_or(0)
        {
            out.push(DiffLine {
                kind: '-',
                text: left.to_string(),
            });
            row += 1;
        } else {
            out.push(DiffLine {
                kind: '+',
                text: right.to_string(),
            });
            col += 1;
        }
    }
    for &l in old_lines.get(row..).unwrap_or(&[]) {
        out.push(DiffLine {
            kind: '-',
            text: l.to_string(),
        });
    }
    for &l in new_lines.get(col..).unwrap_or(&[]) {
        out.push(DiffLine {
            kind: '+',
            text: l.to_string(),
        });
    }
    out
}

/// Counts of added and removed lines in a diff.
pub fn diff_summary(diff: &[DiffLine]) -> (usize, usize) {
    (
        diff.iter().filter(|l| l.kind == '+').count(),
        diff.iter().filter(|l| l.kind == '-').count(),
    )
}

/// Render changed lines with 1-line context and `...` elision.
pub fn unified(diff: &[DiffLine], max_lines: usize) -> String {
    let mut keep = vec![false; diff.len()];
    for (i, line) in diff.iter().enumerate() {
        if line.kind != ' ' {
            let lo = i.saturating_sub(1);
            let hi = (i + 1).min(diff.len().saturating_sub(1));
            if let Some(slice) = keep.get_mut(lo..=hi) {
                slice.fill(true);
            }
        }
    }
    let mut out = String::new();
    let mut emitted = 0usize;
    let mut eliding = false;
    for (i, line) in diff.iter().enumerate() {
        if !keep.get(i).copied().unwrap_or(false) {
            if !eliding {
                out.push_str("...\n");
                eliding = true;
            }
            continue;
        }
        eliding = false;
        if emitted >= max_lines {
            out.push_str("... (diff truncated)\n");
            break;
        }
        out.push(line.kind);
        out.push_str(&line.text);
        out.push('\n');
        emitted += 1;
    }
    out
}

/// Serialize Vestige writers via `fs4` lock, verify directory confinement and
/// non-symlink target via `cap-std`, enforce BLAKE3 CAS compare, and atomically
/// replace the target with `tempfile::NamedTempFile` + `sync_all` + `persist`.
pub fn write_projection(
    path: &Path,
    expected: Option<&str>,
    replacement: &str,
) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind, Write};

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| {
            Error::new(
                ErrorKind::InvalidInput,
                "projection target needs a parent directory",
            )
        })?;
    let file_name = path.file_name().ok_or_else(|| {
        Error::new(
            ErrorKind::InvalidInput,
            "projection target needs a file name",
        )
    })?;

    // Open confined parent directory handle via `cap-std` to defend against parent traversal/TOCTOU.
    let parent_dir = cap_std::fs::Dir::open_ambient_dir(parent, cap_std::ambient_authority())?;

    let expected_hash = expected.map(|s| blake3::hash(s.as_bytes()));
    let check_cas = || -> std::io::Result<bool> {
        match parent_dir.symlink_metadata(file_name) {
            Ok(meta) if meta.file_type().is_symlink() => Err(Error::new(
                ErrorKind::InvalidInput,
                "projection target must not be a symlink",
            )),
            Ok(_) => {
                let bytes = parent_dir.read(file_name)?;
                Ok(expected_hash.is_some_and(|eh| blake3::hash(&bytes) == eh))
            }
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(expected_hash.is_none()),
            Err(e) => Err(e),
        }
    };

    let lock_path = path.with_extension("vestige-projection.lock");
    if std::fs::symlink_metadata(&lock_path).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "projection lock must not be a symlink",
        ));
    }
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&lock_path)?;
    fs4::FileExt::lock(&lock)
        .map_err(|e| Error::other(format!("cannot lock projection writer: {e}")))?;

    if !check_cas()? {
        return Err(Error::other(
            "projection target changed (BLAKE3 CAS mismatch); retry with current content",
        ));
    }

    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    if let Ok(meta) = std::fs::metadata(path) {
        let _ = tmp.as_file().set_permissions(meta.permissions());
    }
    tmp.as_file_mut().write_all(replacement.as_bytes())?;
    tmp.as_file_mut().sync_all()?;

    if !check_cas()? {
        return Err(Error::other(
            "projection target changed during write (BLAKE3 CAS mismatch); retry",
        ));
    }

    tmp.persist(path).map_err(|e| e.error)?;
    Ok(())
}
