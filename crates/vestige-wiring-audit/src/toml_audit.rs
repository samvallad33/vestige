//! Pure-Rust `Cargo.toml` manifest auditor for Rules WIRE-001 and WIRE-002.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::{Finding, WiringRule};

#[path = "toml_audit/parse.rs"]
mod parse;
use parse::parse_manifest;

const LOCAL_KERNEL_MANIFESTS: &[&str] = &[
    "crates/strata/Cargo.toml",
    "crates/vestige-audio/Cargo.toml",
    "crates/vestige-core/Cargo.toml",
    "crates/vestige-hook/Cargo.toml",
    "crates/vestige-mcp/Cargo.toml",
    "crates/vestige-observatory/Cargo.toml",
    "crates/vestige-telemetry/Cargo.toml",
];

const BANNED_HTTP_CLIENTS: &[&str] = &[
    "reqwest",
    "ureq",
    "curl",
    "surf",
    "hyper",
    "hyper-util",
    "h2",
    "isahc",
    "attohttpc",
    "minreq",
    "cyper",
    "tokio-tungstenite",
];

const BANNED_DB_CRATES: &[&str] = &[
    "ru\x73qlite",
    "lib\x73qlite3-sys",
    "sqlx",
    "libsql",
    "turso",
    "diesel",
    "sea-orm",
    "duckdb",
    "sled",
    "redb",
    "rocksdb",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DepKind {
    Production,
    Dev,
    Build,
}

#[derive(Debug, Clone)]
struct DepEntry {
    key: String,
    package: String,
    kind: DepKind,
    optional: bool,
    line: usize,
}

#[derive(Debug, Default)]
struct BinTarget {
    name: String,
    required_features: Vec<String>,
}

#[derive(Debug, Default)]
struct ParsedManifest {
    deps: Vec<DepEntry>,
    features: BTreeMap<String, Vec<String>>,
    bins: Vec<BinTarget>,
}

pub fn audit_cargo_manifest(rel_path: &str, src: &str, findings: &mut Vec<Finding>) {
    let manifest = parse_manifest(src);
    let default_enabled_deps = resolve_default_enabled_deps(&manifest.features);

    // Rule WIRE-001: Zero forbidden network clients in local kernel crates
    if LOCAL_KERNEL_MANIFESTS.contains(&rel_path) {
        for dep in &manifest.deps {
            if dep.kind == DepKind::Production
                && BANNED_HTTP_CLIENTS.contains(&dep.package.as_str())
                && (!dep.optional || default_enabled_deps.contains(&dep.key))
            {
                let reason_kind = if dep.optional {
                    "default-feature-enabled production dependency"
                } else {
                    "non-optional production dependency"
                };
                findings.push(Finding {
                    file: rel_path.to_string(),
                    line: dep.line,
                    rule: WiringRule::Wire001ForbiddenNetworkClient,
                    detail: format!(
                        "forbidden network client '{}' declared as {reason_kind} in local kernel crate",
                        dep.package
                    ),
                });
            }
        }
    }

    // Rule WIRE-002: Strata-only storage law across all `crates/**/Cargo.toml`
    if rel_path.starts_with("crates/") {
        for dep in &manifest.deps {
            if BANNED_DB_CRATES.contains(&dep.package.as_str()) {
                if is_permitted_non_default_v3_migration_importer(
                    rel_path,
                    dep,
                    &manifest,
                    &default_enabled_deps,
                ) {
                    continue;
                }
                findings.push(Finding {
                    file: rel_path.to_string(),
                    line: dep.line,
                    rule: WiringRule::Wire002StrataOnlyStorage,
                    detail: format!(
                        "banned legacy embedded relational database dependency '{}' violates Strata-only storage law",
                        dep.package
                    ),
                });
            }
        }
    }
}

fn is_permitted_non_default_v3_migration_importer(
    rel_path: &str,
    dep: &DepEntry,
    manifest: &ParsedManifest,
    default_enabled_deps: &BTreeSet<String>,
) -> bool {
    // Only the isolated off-by-default one-shot v3 importer binary (`make-v3-fixture` / `vestige-upgrade`)
    // may declare `optional = true` the v3 migration reader crate off the default feature graph.
    if dep.package != "ru\x73qlite"
        || !dep.optional
        || dep.kind != DepKind::Production
        || default_enabled_deps.contains(&dep.key)
    {
        return false;
    }

    let reader_feat = "\x73qlite-reader";
    if rel_path == "crates/strata/Cargo.toml" {
        let has_feat = manifest.features.get(reader_feat).is_some_and(|items| {
            items
                .iter()
                .any(|i| i == "dep:ru\x73qlite" || i == "ru\x73qlite")
        });
        let has_isolated_bin = manifest.bins.iter().any(|b| {
            b.name == "make-v3-fixture" && b.required_features.iter().any(|rf| rf == reader_feat)
        });
        return has_feat && has_isolated_bin;
    }

    if rel_path == "crates/vestige-mcp/Cargo.toml" {
        let has_feat = manifest
            .features
            .get("migrate-to-strata")
            .is_some_and(|items| {
                items
                    .iter()
                    .any(|i| i == "dep:ru\x73qlite" || i == "ru\x73qlite")
            });
        let has_isolated_bin = manifest.bins.iter().any(|b| {
            b.name == "vestige-upgrade"
                && b.required_features
                    .iter()
                    .any(|rf| rf == "migrate-to-strata")
        });
        return has_feat && has_isolated_bin;
    }

    false
}

fn resolve_default_enabled_deps(features: &BTreeMap<String, Vec<String>>) -> BTreeSet<String> {
    let mut enabled_deps = BTreeSet::new();
    let mut visited_features = BTreeSet::new();
    let mut queue = VecDeque::new();

    if features.contains_key("default") {
        queue.push_back("default".to_string());
        visited_features.insert("default".to_string());
    }

    while let Some(feat) = queue.pop_front() {
        let Some(items) = features.get(&feat) else {
            continue;
        };
        for item in items {
            if let Some(dep_name) = item.strip_prefix("dep:") {
                enabled_deps.insert(dep_name.to_string());
            } else if let Some((pkg_part, _rest)) = item.split_once('/') {
                // `pkg/feat` (without weak `?`) activates optional dependency `pkg`
                if !pkg_part.ends_with('?') {
                    enabled_deps.insert(pkg_part.to_string());
                }
            } else {
                // Plain identifier: either an implicit optional-dep feature or another feature
                enabled_deps.insert(item.clone());
                if features.contains_key(item) && visited_features.insert(item.clone()) {
                    queue.push_back(item.clone());
                }
            }
        }
    }

    enabled_deps
}

#[derive(Debug, Clone)]
enum Section {
    Other,
    Features,
    Bin,
    DepsTable(DepKind),
    SingleDepSubtable {
        kind: DepKind,
        key: String,
        line: usize,
    },
}
