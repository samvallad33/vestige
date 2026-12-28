//! Real `vestige` binary against a Strata data directory: every subcommand
//! either runs on the log or refuses with `unavailable_in_4_0` /
//! `similarity_disabled` and names what works, and no refusal writes.

#![allow(
    clippy::pedantic,
    clippy::redundant_clone,
    clippy::nonminimal_bool,
    clippy::large_stack_arrays,
    clippy::format_collect,
    clippy::format_push_string,
    clippy::unused_async,
    clippy::unused_self,
    clippy::used_underscore_binding,
    clippy::case_sensitive_file_extension_comparisons,
    clippy::map_unwrap_or,
    clippy::redundant_closure,
    clippy::manual_assert,
    clippy::unnecessary_debug_formatting,
    clippy::unreadable_literal,
    clippy::needless_continue,
    clippy::overly_complex_bool_expr,
    dead_code,
    reason = "integration test suite style allowances"
)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::print_stderr,
    clippy::needless_pass_by_value,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "integration test harness helpers panic on assertion failure"
)]
use std::path::Path;
use std::process::{Command, Output};
use std::sync::Arc;

use serde_json::{Value, json};
use tempfile::TempDir;
use vestige_core::{IngestInput, Storage};

#[path = "cli_strata/exact_handles.rs"]
mod exact_handles;
#[path = "cli_strata/refusals_and_secrets.rs"]
mod refusals_and_secrets;
#[path = "cli_strata/scoped_restore.rs"]
mod scoped_restore;
#[path = "cli_strata/tag_connect.rs"]
mod tag_connect;
#[path = "cli_strata/walk_edges.rs"]
mod walk_edges;

struct Run {
    ok: bool,
    stdout: String,
    stderr: String,
}

impl Run {
    fn text(&self) -> String {
        format!("{}\n{}", self.stdout, self.stderr)
    }
}

fn vestige(data_dir: &Path, args: &[&str]) -> Run {
    let output: Output = Command::new(env!("CARGO_BIN_EXE_vestige"))
        .arg("--data-dir")
        .arg(data_dir)
        .args(args)
        .env("NO_COLOR", "1")
        .env("CLICOLOR", "0")
        .env_remove("VESTIGE_DATA_DIR")
        .output()
        .expect("spawn vestige");
    Run {
        ok: output.status.success(),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

fn path_arg(path: &Path) -> &str {
    path.to_str().expect("utf-8 temp path")
}

fn open(dir: &Path) -> Arc<Storage> {
    vestige_mcp::strata_memory::open(dir).expect("open strata log")
}

fn put(storage: &Arc<Storage>, content: &str, tags: &[&str]) -> String {
    storage
        .ingest_in_scope(
            IngestInput {
                content: content.to_string(),
                tags: tags.iter().map(std::string::ToString::to_string).collect(),
                ..Default::default()
            },
            "user",
        )
        .expect("ingest")
        .id
}

fn link(storage: &Arc<Storage>, source: &str, target: &str, link_type: &str) {
    let now = chrono::Utc::now();
    storage
        .save_connection(&vestige_core::ConnectionRecord {
            source_id: source.to_string(),
            target_id: target.to_string(),
            strength: 1.0,
            link_type: link_type.to_string(),
            created_at: now,
            last_activated: now,
            activation_count: 0,
        })
        .expect("save edge");
}

/// Three memories in `user`: alpha and beta carry the tag, alpha -> beta is
/// a recorded edge, gamma is unlinked.
struct Seeded {
    _dir: TempDir,
    alpha: String,
    beta: String,
    gamma: String,
}

impl Seeded {
    fn path(&self) -> &Path {
        self._dir.path()
    }
}

fn seed() -> Seeded {
    let dir = TempDir::new().expect("temp dir");
    let storage = open(dir.path());
    let alpha = put(
        &storage,
        "CLI_STRATA_ALPHA login handler failed",
        &["cli-tag"],
    );
    let beta = put(
        &storage,
        "CLI_STRATA_BETA auth timeout flipped",
        &["cli-tag"],
    );
    let gamma = put(&storage, "CLI_STRATA_GAMMA unrelated note", &[]);
    link(&storage, &alpha, &beta, "derived_from");
    drop(storage);
    Seeded {
        _dir: dir,
        alpha,
        beta,
        gamma,
    }
}

fn node_count(dir: &Path) -> usize {
    open(dir).get_stats().expect("stats").total_nodes as usize
}

fn edge_count(dir: &Path) -> usize {
    open(dir).get_all_connections().expect("edges").len()
}

fn walk(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            files.extend(walk(&path));
        } else {
            files.push(path);
        }
    }
    files
}
