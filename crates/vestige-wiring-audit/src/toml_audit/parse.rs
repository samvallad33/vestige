use super::{BinTarget, DepEntry, DepKind, ParsedManifest, Section};

pub(super) fn parse_manifest(src: &str) -> ParsedManifest {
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

pub(super) fn classify_table_header(header: &str, line: usize) -> Section {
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

pub(super) fn dep_kind_from_segment(seg: &str) -> Option<DepKind> {
    match seg {
        "dependencies" => Some(DepKind::Production),
        "dev-dependencies" | "dev_dependencies" => Some(DepKind::Dev),
        "build-dependencies" | "build_dependencies" => Some(DepKind::Build),
        _ => None,
    }
}

pub(super) fn split_toml_header_segments(header: &str) -> Vec<String> {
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

pub(super) fn parse_inline_dep_entry(key: &str, val: &str, kind: DepKind, line: usize) -> DepEntry {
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

pub(super) fn apply_dep_property(entry: &mut DepEntry, prop: &str, val: &str) {
    if prop == "optional" {
        entry.optional = val == "true";
    } else if prop == "package"
        && let Some(pkg_name) = parse_toml_string(val)
    {
        entry.package = pkg_name;
    }
}

pub(super) fn strip_toml_comment(line: &str) -> String {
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

pub(super) fn bracket_balance(text: &str) -> isize {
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

pub(super) fn split_toml_key_value(text: &str) -> Option<(String, String)> {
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

pub(super) fn split_top_level_toml_commas(text: &str) -> Vec<String> {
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

pub(super) fn unquote_toml_key(key: &str) -> String {
    parse_toml_string(key).unwrap_or_else(|| key.to_string())
}

pub(super) fn parse_toml_string(val: &str) -> Option<String> {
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

pub(super) fn parse_toml_string_array(val: &str) -> Vec<String> {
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
