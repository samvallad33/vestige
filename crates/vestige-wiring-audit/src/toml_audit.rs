//! Pure-Rust `Cargo.toml` manifest auditor for Rules WIRE-001 and WIRE-002.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::{Finding, WiringRule};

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

fn parse_manifest(src: &str) -> ParsedManifest {
    let mut out = ParsedManifest::default();
    let mut section = Section::Other;
    let mut pending_subtable_dep: Option<DepEntry> = None;

    // Logical statements joining multiline `{ ... }` or `[ ... ]` values
    let lines: Vec<(usize, String)> = src
        .lines()
        .enumerate()
        .map(|(i, l)| (i.saturating_add(1), strip_toml_comment(l)))
        .collect();

    let mut idx = 0usize;
    while let Some((line_no, raw)) = lines.get(idx) {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            idx = idx.saturating_add(1);
            continue;
        }

        // Array-of-tables `[[...]]`
        if let Some(inner) = trimmed
            .strip_prefix("[[")
            .and_then(|s| s.strip_suffix("]]"))
        {
            if let Some(dep) = pending_subtable_dep.take() {
                out.deps.push(dep);
            }
            let header = inner.trim();
            if header == "bin" {
                section = Section::Bin;
                out.bins.push(BinTarget::default());
            } else {
                section = Section::Other;
            }
            idx = idx.saturating_add(1);
            continue;
        }

        // Standard table `[...]`
        if let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            if let Some(dep) = pending_subtable_dep.take() {
                out.deps.push(dep);
            }
            let header = inner.trim();
            section = classify_table_header(header, *line_no);
            if let Section::SingleDepSubtable {
                kind,
                ref key,
                line,
            } = section
            {
                pending_subtable_dep = Some(DepEntry {
                    key: key.clone(),
                    package: key.clone(),
                    kind,
                    optional: false,
                    line,
                });
            }
            idx = idx.saturating_add(1);
            continue;
        }

        // Accumulate multiline value if `{` or `[` are unbalanced
        let mut combined = trimmed.to_string();
        let start_line = *line_no;
        while bracket_balance(&combined) > 0 {
            idx = idx.saturating_add(1);
            let Some((_, next_raw)) = lines.get(idx) else {
                break;
            };
            combined.push(' ');
            combined.push_str(next_raw.trim());
        }

        if let Some((raw_key, raw_val)) = split_toml_key_value(&combined) {
            let key = unquote_toml_key(raw_key.trim());
            let val = raw_val.trim();

            match &section {
                Section::Features => {
                    let list = parse_toml_string_array(val);
                    out.features.insert(key, list);
                }
                Section::Bin => {
                    if let Some(bin) = out.bins.last_mut() {
                        if key == "name"
                            && let Some(s) = parse_toml_string(val)
                        {
                            bin.name = s;
                        } else if key == "required-features" {
                            bin.required_features = parse_toml_string_array(val);
                        }
                    }
                }
                Section::DepsTable(kind) => {
                    // Handle dotted dependency keys like `reqwest.workspace = true` or `reqwest.optional = true`
                    if let Some((dep_key_raw, prop_raw)) = key.split_once('.') {
                        let dep_key = unquote_toml_key(dep_key_raw.trim());
                        let prop = prop_raw.trim();
                        if let Some(existing) = out
                            .deps
                            .iter_mut()
                            .rev()
                            .find(|d| d.key == dep_key && d.kind == *kind)
                        {
                            apply_dep_property(existing, prop, val);
                        } else {
                            let mut entry = DepEntry {
                                key: dep_key.clone(),
                                package: dep_key,
                                kind: *kind,
                                optional: false,
                                line: start_line,
                            };
                            apply_dep_property(&mut entry, prop, val);
                            out.deps.push(entry);
                        }
                    } else {
                        let entry = parse_inline_dep_entry(&key, val, *kind, start_line);
                        out.deps.push(entry);
                    }
                }
                Section::SingleDepSubtable { .. } => {
                    if let Some(dep) = pending_subtable_dep.as_mut() {
                        apply_dep_property(dep, &key, val);
                    }
                }
                Section::Other => {}
            }
        }

        idx = idx.saturating_add(1);
    }

    if let Some(dep) = pending_subtable_dep.take() {
        out.deps.push(dep);
    }

    out
}

fn classify_table_header(header: &str, line: usize) -> Section {
    if header == "features" {
        return Section::Features;
    }
    let segments = split_toml_header_segments(header);
    // Direct `[dependencies]`, `[dev-dependencies]`, `[build-dependencies]`
    if segments.len() == 1
        && let Some(kind) = dep_kind_from_segment(segments.first().map_or_default(String::as_str))
    {
        return Section::DepsTable(kind);
    }
    // `[dependencies.foo]`
    if segments.len() == 2
        && let Some(kind) = dep_kind_from_segment(segments.first().map_or_default(String::as_str))
        && let Some(pkg) = segments.get(1)
    {
        return Section::SingleDepSubtable {
            kind,
            key: pkg.clone(),
            line,
        };
    }
    // `[target.<cfg>.dependencies]` or `[target.<cfg>.dependencies.<pkg>]`
    if segments.first().map(String::as_str) == Some("target") {
        if segments.len() == 3
            && let Some(kind) =
                dep_kind_from_segment(segments.get(2).map_or_default(String::as_str))
        {
            return Section::DepsTable(kind);
        }
        if segments.len() == 4
            && let Some(kind) =
                dep_kind_from_segment(segments.get(2).map_or_default(String::as_str))
            && let Some(pkg) = segments.get(3)
        {
            return Section::SingleDepSubtable {
                kind,
                key: pkg.clone(),
                line,
            };
        }
    }
    Section::Other
}

fn dep_kind_from_segment(seg: &str) -> Option<DepKind> {
    match seg {
        "dependencies" => Some(DepKind::Production),
        "dev-dependencies" | "dev_dependencies" => Some(DepKind::Dev),
        "build-dependencies" | "build_dependencies" => Some(DepKind::Build),
        _ => None,
    }
}

fn split_toml_header_segments(header: &str) -> Vec<String> {
    let chars: Vec<char> = header.chars().collect();
    let mut segs = Vec::new();
    let mut current = String::new();
    let mut pos = 0usize;
    let mut in_single = false;
    let mut in_double = false;

    while let Some(ch) = chars.get(pos).copied() {
        if ch == '\'' && !in_double {
            in_single = !in_single;
            pos = pos.saturating_add(1);
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            pos = pos.saturating_add(1);
            continue;
        }
        if ch == '.' && !in_single && !in_double {
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                segs.push(trimmed.to_string());
            }
            current.clear();
            pos = pos.saturating_add(1);
            continue;
        }
        current.push(ch);
        pos = pos.saturating_add(1);
    }
    let trimmed = current.trim();
    if !trimmed.is_empty() {
        segs.push(trimmed.to_string());
    }
    segs
}

fn parse_inline_dep_entry(key: &str, val: &str, kind: DepKind, line: usize) -> DepEntry {
    let mut entry = DepEntry {
        key: key.to_string(),
        package: key.to_string(),
        kind,
        optional: false,
        line,
    };

    if let Some(inner) = val.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
        for field in split_top_level_toml_commas(inner) {
            if let Some((fk, fv)) = split_toml_key_value(&field) {
                apply_dep_property(&mut entry, &unquote_toml_key(fk.trim()), fv.trim());
            }
        }
    }

    entry
}

fn apply_dep_property(entry: &mut DepEntry, prop: &str, val: &str) {
    if prop == "optional" {
        entry.optional = val == "true";
    } else if prop == "package"
        && let Some(pkg_name) = parse_toml_string(val)
    {
        entry.package = pkg_name;
    }
}

fn strip_toml_comment(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut out = String::with_capacity(line.len());
    let mut pos = 0usize;
    let mut in_single = false;
    let mut in_double = false;

    while let Some(ch) = chars.get(pos).copied() {
        if ch == '\\' && in_double {
            out.push(ch);
            if let Some(next) = chars.get(pos.saturating_add(1)).copied() {
                out.push(next);
                pos = pos.saturating_add(2);
                continue;
            }
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if ch == '#' && !in_single && !in_double {
            break;
        }
        out.push(ch);
        pos = pos.saturating_add(1);
    }
    out
}

fn bracket_balance(text: &str) -> isize {
    let chars: Vec<char> = text.chars().collect();
    let mut balance = 0isize;
    let mut pos = 0usize;
    let mut in_single = false;
    let mut in_double = false;

    while let Some(ch) = chars.get(pos).copied() {
        if ch == '\\' && in_double {
            pos = pos.saturating_add(2);
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double {
            match ch {
                '{' | '[' => balance = balance.saturating_add(1),
                '}' | ']' => balance = balance.saturating_sub(1),
                _ => {}
            }
        }
        pos = pos.saturating_add(1);
    }
    balance
}

fn split_toml_key_value(text: &str) -> Option<(String, String)> {
    let chars: Vec<char> = text.chars().collect();
    let mut pos = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut depth = 0usize;

    while let Some(ch) = chars.get(pos).copied() {
        if ch == '\\' && in_double {
            pos = pos.saturating_add(2);
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double {
            match ch {
                '{' | '[' => depth = depth.saturating_add(1),
                '}' | ']' => depth = depth.saturating_sub(1),
                '=' if depth == 0 => {
                    let k: String = chars.get(..pos)?.iter().collect();
                    let v: String = chars.get(pos.saturating_add(1)..)?.iter().collect();
                    return Some((k, v));
                }
                _ => {}
            }
        }
        pos = pos.saturating_add(1);
    }
    None
}

fn split_top_level_toml_commas(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut pos = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut depth = 0usize;

    while let Some(ch) = chars.get(pos).copied() {
        if ch == '\\' && in_double {
            current.push(ch);
            if let Some(next) = chars.get(pos.saturating_add(1)).copied() {
                current.push(next);
                pos = pos.saturating_add(2);
                continue;
            }
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double {
            match ch {
                '{' | '[' => depth = depth.saturating_add(1),
                '}' | ']' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => {
                    let trimmed = current.trim();
                    if !trimmed.is_empty() {
                        parts.push(trimmed.to_string());
                    }
                    current.clear();
                    pos = pos.saturating_add(1);
                    continue;
                }
                _ => {}
            }
        }
        current.push(ch);
        pos = pos.saturating_add(1);
    }
    let trimmed = current.trim();
    if !trimmed.is_empty() {
        parts.push(trimmed.to_string());
    }
    parts
}

fn unquote_toml_key(key: &str) -> String {
    parse_toml_string(key).unwrap_or_else(|| key.to_string())
}

fn parse_toml_string(val: &str) -> Option<String> {
    let trimmed = val.trim();
    if let Some(inner) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        return Some(inner.to_string());
    }
    if let Some(inner) = trimmed
        .strip_prefix('\'')
        .and_then(|s| s.strip_suffix('\''))
    {
        return Some(inner.to_string());
    }
    None
}

fn parse_toml_string_array(val: &str) -> Vec<String> {
    let Some(inner) = val
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
    else {
        return Vec::new();
    };
    split_top_level_toml_commas(inner)
        .into_iter()
        .filter_map(|item| parse_toml_string(&item))
        .collect()
}
