use super::{BTreeMap, BTreeSet, LockBump};

/// Dangling anchor identifier for a resolved package version (`pkg:<ecosystem>:<name>@<version>`).
pub fn package_anchor_id(ecosystem: &str, name: &str, version: &str) -> String {
    format!("pkg:{ecosystem}:{name}@{version}")
}

/// Extract `(ecosystem, package_name, version)` from a registry or vendor path.
pub fn registry_package(path: &str) -> Option<(String, String, String)> {
    let path = path.trim().replace('\\', "/");
    let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() < 2 {
        return None;
    }
    let ecosystem = registry_ecosystem(&parts)?;
    let dirs = parts.get(..parts.len() - 1)?;
    if ecosystem == "go" {
        return go_module_from_path(dirs).map(|(name, ver)| ("go".into(), name, ver));
    }
    dirs.iter()
        .rev()
        .find_map(|c| split_name_version(c).map(|(name, ver)| (ecosystem.into(), name, ver)))
}

pub(super) fn registry_ecosystem(parts: &[&str]) -> Option<&'static str> {
    if parts.windows(2).any(|pair| pair == ["pkg", "mod"]) {
        return Some("go");
    }
    if parts.contains(&"node_modules") {
        return Some("npm");
    }
    let joined = parts.join("/");
    (parts.contains(&"vendor")
        || joined.contains(".cargo/")
        || joined.contains("/registry/src/")
        || joined.contains(".cargo/registry"))
    .then_some("cargo")
}

pub(super) fn go_module_from_path(dirs: &[&str]) -> Option<(String, String)> {
    let mod_at = dirs.iter().position(|&p| p == "mod")?;
    let rest = dirs.get(mod_at + 1..)?;
    let at = rest.iter().position(|p| p.contains("@v"))?;
    let (leaf, version) = split_go_version(rest.get(at).copied()?)?;
    let mut name: Vec<&str> = rest.get(..=at)?.to_vec();
    if let Some(slot) = name.get_mut(at) {
        *slot = leaf;
    }
    let name = name.join("/");
    (!name.is_empty()).then_some((name, version))
}

pub(super) fn split_go_version(component: &str) -> Option<(&str, String)> {
    let (name, version) = component.rsplit_once("@v")?;
    (!name.is_empty() && is_semver(version)).then(|| (name, version.to_string()))
}

pub(super) fn split_name_version(component: &str) -> Option<(String, String)> {
    let mut start = component.len();
    while let Some(rel) = component.get(..start).and_then(|s| s.rfind('-')) {
        if rel > 0
            && let Some(version) = component.get(rel + 1..)
            && is_semver(version)
            && let Some(name) = component.get(..rel)
        {
            return Some((name.to_string(), version.to_string()));
        }
        if rel == 0 {
            break;
        }
        start = rel;
    }
    None
}

pub(super) fn is_semver(version: &str) -> bool {
    let core = if let Some((core, pre)) = version.split_once('-') {
        if pre.is_empty()
            || !pre
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')
        {
            return false;
        }
        core
    } else {
        version
    };
    let mut parts = core.split('.');
    let (Some(major), Some(minor), Some(patch), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    numeric_id(major) && numeric_id(minor) && numeric_id(patch)
}

pub(super) fn numeric_id(part: &str) -> bool {
    !part.is_empty()
        && part.chars().all(|c| c.is_ascii_digit())
        && (part == "0" || !part.starts_with('0'))
}

pub(super) fn lock_kind(path: &str) -> Option<&'static str> {
    match path.rsplit(['/', '\\']).next().unwrap_or(path) {
        "Cargo.lock" => Some("cargo"),
        "uv.lock" => Some("uv"),
        "poetry.lock" => Some("poetry"),
        "package-lock.json" => Some("npm"),
        "go.sum" => Some("go"),
        _ => None,
    }
}

/// Extract single-version package bumps from a `git log -p` diff.
pub fn lock_bumps_from_diff(diff: &str) -> Vec<LockBump> {
    let mut bumps = Vec::new();
    let mut ecosystem: Option<&str> = None;
    let mut removed: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut added: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut toml_name: Option<String> = None;
    let mut npm_name: Option<String> = None;

    let flush = |eco: Option<&str>,
                 removed: &mut BTreeMap<String, BTreeSet<String>>,
                 added: &mut BTreeMap<String, BTreeSet<String>>,
                 bumps: &mut Vec<LockBump>| {
        if let Some(eco) = eco {
            let names: BTreeSet<String> = removed.keys().chain(added.keys()).cloned().collect();
            for name in names {
                let old = removed
                    .get(&name)
                    .filter(|v| v.len() == 1)
                    .and_then(|v| v.iter().next());
                let new = added
                    .get(&name)
                    .filter(|v| v.len() == 1)
                    .and_then(|v| v.iter().next());
                if let (Some(old_v), Some(new_v)) = (old, new)
                    && !old_v.is_empty()
                    && old_v != new_v
                    && acceptable_package(&name)
                    && is_semver(old_v)
                    && is_semver(new_v)
                {
                    bumps.push(LockBump {
                        ecosystem: eco.to_string(),
                        package: name,
                        old_version: old_v.clone(),
                        new_version: new_v.clone(),
                    });
                }
            }
        }
        removed.clear();
        added.clear();
    };

    for line in diff.lines() {
        if let Some(rest) = line.strip_prefix("diff --git a/") {
            flush(ecosystem, &mut removed, &mut added, &mut bumps);
            toml_name = None;
            npm_name = None;
            ecosystem = rest
                .split_once(" b/")
                .map(|(_, path)| path.trim().trim_matches('"'))
                .and_then(lock_kind);
            continue;
        }
        let Some(eco_now) = ecosystem else { continue };
        let Some((marker, payload)) = diff_payload(line) else {
            continue;
        };

        let mut record_change = |name: String, version: String| {
            let slot = if marker == '+' {
                &mut added
            } else {
                &mut removed
            };
            slot.entry(name).or_default().insert(version);
        };

        match eco_now {
            "go" => {
                if marker != ' '
                    && let Some((module, version)) = go_sum_line(payload)
                {
                    record_change(module, version);
                }
            }
            "npm" => {
                if let Some(name) = npm_package_key(payload) {
                    npm_name = Some(name);
                }
                if marker != ' '
                    && let Some(version) = json_string_field(payload, "version")
                    && let Some(name) = npm_name.clone()
                {
                    record_change(name, version);
                }
            }
            _ => {
                if let Some(name) = toml_string_field(payload, "name") {
                    toml_name = Some(name);
                }
                if marker != ' '
                    && let Some(version) = toml_string_field(payload, "version")
                    && let Some(name) = toml_name.clone()
                {
                    record_change(name, version);
                }
            }
        }
    }
    flush(ecosystem, &mut removed, &mut added, &mut bumps);
    bumps
}

pub(super) fn acceptable_package(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 200
        && !name.chars().any(|c| c.is_whitespace() || c.is_control())
        && !name.contains("..")
}

pub(super) fn diff_payload(line: &str) -> Option<(char, &str)> {
    if line.is_empty()
        || [
            "diff ",
            "index ",
            "@@",
            "+++",
            "---",
            "new file",
            "deleted file",
            "similarity ",
            "rename ",
            "old mode",
            "new mode",
            "Binary ",
        ]
        .iter()
        .any(|prefix| line.starts_with(prefix))
    {
        return None;
    }
    let marker = *line.as_bytes().first()? as char;
    matches!(marker, '+' | '-' | ' ').then(|| (marker, line.get(1..).unwrap_or("")))
}

pub(super) fn toml_string_field(line: &str, key: &str) -> Option<String> {
    let rest = line.trim().strip_prefix(key)?.trim_start();
    quoted(rest.strip_prefix('=')?.trim_start())
}

pub(super) fn json_string_field(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let rest = line
        .trim()
        .trim_end_matches(',')
        .trim()
        .strip_prefix(&needle)?
        .trim_start();
    quoted(rest.strip_prefix(':')?.trim_start())
}

pub(super) fn quoted(text: &str) -> Option<String> {
    let (value, _) = text.trim_start().strip_prefix('"')?.split_once('"')?;
    (!value.is_empty() && !value.chars().any(|c| c.is_control() || c == '\\'))
        .then(|| value.to_string())
}

pub(super) fn npm_package_key(line: &str) -> Option<String> {
    let line = line
        .trim()
        .trim_end_matches('{')
        .trim()
        .trim_end_matches(',')
        .trim()
        .strip_suffix(':')?
        .trim();
    let key = quoted(line)?;
    if !key.starts_with("node_modules/") && !key.contains("/node_modules/") {
        return None;
    }
    let name = key
        .rsplit("/node_modules/")
        .next()
        .unwrap_or(&key)
        .trim_start_matches("node_modules/");
    acceptable_package(name).then(|| name.to_string())
}

pub(super) fn go_sum_line(payload: &str) -> Option<(String, String)> {
    let mut parts = payload.split_whitespace();
    let (module, raw) = (parts.next()?, parts.next()?);
    let version = raw
        .strip_suffix("/go.mod")
        .unwrap_or(raw)
        .strip_prefix('v')?;
    (acceptable_package(module) && is_semver(version))
        .then(|| (module.to_string(), version.to_string()))
}
